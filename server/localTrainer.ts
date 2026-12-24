import fs from 'fs';
import path from 'path';
import { analyzeArecanutPixels } from './cvEngine.ts';
import type {
  CVAnalysisResult,
  DatasetAuditReport,
  EvaluationReport,
  GradeLabel,
  PerClassMetric,
  TrainingHistory,
} from '../src/types/areca.ts';

const ALL_GRADES: GradeLabel[] = ['Grade A', 'Grade B', 'Grade C', 'Rejected'];
const DATA_ROOT = path.resolve(process.cwd(), '.data');
const IMAGES_DIR = path.join(DATA_ROOT, 'dataset_images');
const LOCAL_MODEL_FILE = path.join(DATA_ROOT, 'local_model.json');

export interface LocalTrainedModel {
  trainedAt: string;
  architecture: string;
  isPrototypeSmallDataset: boolean;
  confidenceThreshold: number;
  trainedClasses: GradeLabel[];
  untrainedClasses: GradeLabel[];
  featureMean: number[];
  featureStd: number[];
  weights: number[][]; // [numClasses][numFeatures]
  biases: number[]; // [numClasses]
  trainingHistory: TrainingHistory;
  evaluationReport: EvaluationReport;
}

export function extractFeatureVector(cv: CVAnalysisResult): number[] {
  const p = cv.physicalMetrics;
  const s = cv.suitabilityMetrics;
  return [
    p.healthyBrownSurfacePct / 100,
    p.darkSpotsBruisingPct / 100,
    p.paleDiscolorationPct / 100,
    p.moldHuePct / 100,
    p.surfaceCrackDensityPct / 100,
    p.circularity,
    Math.min(2, p.aspectRatio) / 2,
    p.foregroundCoveragePct / 100,
    s.meanBrightness / 255,
    Math.min(100, s.contrastStd) / 100,
  ];
}

function softmax(logits: number[]): number[] {
  const maxLogit = Math.max(...logits);
  const exps = logits.map((v) => Math.exp(v - maxLogit));
  const sum = exps.reduce((a, b) => a + b, 0);
  return exps.map((e) => e / sum);
}

function deterministicShuffle<T>(items: T[], seed = 42): T[] {
  const arr = [...items];
  let s = seed;
  for (let i = arr.length - 1; i > 0; i--) {
    s = (s * 1664525 + 1013904223) >>> 0;
    const j = s % (i + 1);
    const tmp = arr[i];
    arr[i] = arr[j];
    arr[j] = tmp;
  }
  return arr;
}

export function getLocalTrainedModel(): LocalTrainedModel | null {
  if (!fs.existsSync(LOCAL_MODEL_FILE)) return null;
  try {
    return JSON.parse(fs.readFileSync(LOCAL_MODEL_FILE, 'utf-8')) as LocalTrainedModel;
  } catch {
    return null;
  }
}

export function clearLocalTrainedModel(): void {
  if (fs.existsSync(LOCAL_MODEL_FILE)) {
    fs.unlinkSync(LOCAL_MODEL_FILE);
  }
}

export async function trainLocalFeatureClassifier(
  audit: DatasetAuditReport
): Promise<LocalTrainedModel> {
  if (!audit.zipUploaded || audit.images.length === 0) {
    throw new Error(
      'No uploaded dataset images found on disk. Upload your dataset ZIP or labelled images in Dataset Management first.'
    );
  }

  const classBuckets = new Map<GradeLabel, typeof audit.images>();
  for (const grade of ALL_GRADES) {
    classBuckets.set(grade, []);
  }
  for (const img of audit.images) {
    if (img.label !== 'Unlabelled') {
      classBuckets.get(img.label)?.push(img);
    }
  }

  const trainedClasses = ALL_GRADES.filter((g) => (classBuckets.get(g)?.length ?? 0) >= 2);
  const untrainedClasses = ALL_GRADES.filter((g) => !trainedClasses.includes(g));

  if (trainedClasses.length < 2) {
    throw new Error(
      'At least 2 quality grades with 2 or more unique labelled images each are required to train a classifier.'
    );
  }

  const isPrototypeSmallDataset = trainedClasses.some(
    (g) => (classBuckets.get(g)?.length ?? 0) < 30
  );

  // Extract 10-D CV features for every image in trainable classes
  interface Sample {
    id: string;
    labelIdx: number;
    grade: GradeLabel;
    features: number[];
  }

  const trainSamples: Sample[] = [];
  const valSamples: Sample[] = [];
  const testSamples: Sample[] = [];

  for (let cIdx = 0; cIdx < trainedClasses.length; cIdx++) {
    const grade = trainedClasses[cIdx];
    const records = deterministicShuffle(classBuckets.get(grade) ?? [], 42 + cIdx);

    const extracted: Sample[] = [];
    for (const rec of records) {
      const filePath = path.join(IMAGES_DIR, `${rec.id}.jpg`);
      if (!fs.existsSync(filePath)) continue;
      const buf = fs.readFileSync(filePath);
      const cv = await analyzeArecanutPixels(buf);
      if (!cv.readable) continue;
      extracted.push({
        id: rec.id,
        labelIdx: cIdx,
        grade,
        features: extractFeatureVector(cv),
      });
    }

    if (extracted.length < 2) {
      throw new Error(`Class ${grade} has fewer than 2 readable images after decoding.`);
    }

    // Leakage-free stratified split
    if (extracted.length === 2) {
      trainSamples.push(extracted[0]);
      testSamples.push(extracted[1]);
    } else if (extracted.length === 3) {
      trainSamples.push(extracted[0]);
      valSamples.push(extracted[1]);
      testSamples.push(extracted[2]);
    } else {
      const testCount = Math.max(1, Math.round(extracted.length * 0.15));
      const valCount = Math.max(1, Math.round(extracted.length * 0.15));
      const trainCount = extracted.length - testCount - valCount;
      trainSamples.push(...extracted.slice(0, trainCount));
      valSamples.push(...extracted.slice(trainCount, trainCount + valCount));
      testSamples.push(...extracted.slice(trainCount + valCount));
    }
  }

  // Fallback if valSamples empty (all classes had size 2) -> evaluate val on held-out test cautiously
  const evalValSamples = valSamples.length > 0 ? valSamples : testSamples;

  const numFeatures = 10;
  const numClasses = trainedClasses.length;

  // Standardize strictly from training split (no leakage)
  const featureMean = new Array<number>(numFeatures).fill(0);
  const featureStd = new Array<number>(numFeatures).fill(1);
  for (const s of trainSamples) {
    for (let f = 0; f < numFeatures; f++) featureMean[f] += s.features[f];
  }
  for (let f = 0; f < numFeatures; f++) featureMean[f] /= trainSamples.length;

  const variance = new Array<number>(numFeatures).fill(0);
  for (const s of trainSamples) {
    for (let f = 0; f < numFeatures; f++) {
      const d = s.features[f] - featureMean[f];
      variance[f] += d * d;
    }
  }
  for (let f = 0; f < numFeatures; f++) {
    featureStd[f] = Math.max(0.05, Math.sqrt(variance[f] / trainSamples.length));
  }

  const normalize = (vec: number[]) =>
    vec.map((v, f) => (v - featureMean[f]) / featureStd[f]);

  const xTrain = trainSamples.map((s) => normalize(s.features));
  const yTrain = trainSamples.map((s) => s.labelIdx);
  const xVal = evalValSamples.map((s) => normalize(s.features));
  const yVal = evalValSamples.map((s) => s.labelIdx);
  const xTest = testSamples.map((s) => normalize(s.features));
  const yTest = testSamples.map((s) => s.labelIdx);

  // Balanced inverse-frequency class weights
  const classCountsTrain = new Array<number>(numClasses).fill(0);
  for (const y of yTrain) classCountsTrain[y]++;
  const classWeights = classCountsTrain.map((cnt) =>
    cnt > 0 ? trainSamples.length / (numClasses * cnt) : 1
  );

  // Initialize weights & biases
  const weights: number[][] = Array.from({ length: numClasses }, () =>
    new Array<number>(numFeatures).fill(0)
  );
  const biases = new Array<number>(numClasses).fill(0);

  const epochs = 50;
  const lr = 0.08;
  const l2 = 0.01;

  const history: TrainingHistory = {
    loss: [],
    val_loss: [],
    accuracy: [],
    val_accuracy: [],
    total_epochs: epochs,
  };

  const evaluateSplit = (xs: number[][], ys: number[]) => {
    let totalLoss = 0;
    let correct = 0;
    for (let i = 0; i < xs.length; i++) {
      const logits = weights.map((w, c) =>
        biases[c] + w.reduce((acc, wj, j) => acc + wj * xs[i][j], 0)
      );
      const probs = softmax(logits);
      const trueClass = ys[i];
      totalLoss += -Math.log(Math.max(1e-7, probs[trueClass]));
      const pred = probs.indexOf(Math.max(...probs));
      if (pred === trueClass) correct++;
    }
    return {
      loss: Number((totalLoss / Math.max(1, xs.length)).toFixed(4)),
      acc: Number((correct / Math.max(1, xs.length)).toFixed(4)),
    };
  };

  for (let epoch = 0; epoch < epochs; epoch++) {
    const gradW: number[][] = Array.from({ length: numClasses }, () =>
      new Array<number>(numFeatures).fill(0)
    );
    const gradB = new Array<number>(numClasses).fill(0);
    let totalWeight = 0;

    for (let i = 0; i < xTrain.length; i++) {
      const x = xTrain[i];
      const y = yTrain[i];
      const cw = classWeights[y];
      totalWeight += cw;

      const logits = weights.map((w, c) =>
        biases[c] + w.reduce((acc, wj, j) => acc + wj * x[j], 0)
      );
      const probs = softmax(logits);

      for (let c = 0; c < numClasses; c++) {
        const err = (probs[c] - (c === y ? 1 : 0)) * cw;
        gradB[c] += err;
        for (let j = 0; j < numFeatures; j++) {
          gradW[c][j] += err * x[j];
        }
      }
    }

    const scale = 1 / Math.max(1e-6, totalWeight);
    for (let c = 0; c < numClasses; c++) {
      biases[c] -= lr * gradB[c] * scale;
      for (let j = 0; j < numFeatures; j++) {
        weights[c][j] -= lr * (gradW[c][j] * scale + l2 * weights[c][j]);
      }
    }

    const trEval = evaluateSplit(xTrain, yTrain);
    const vaEval = evaluateSplit(xVal, yVal);
    history.loss.push(trEval.loss);
    history.accuracy.push(trEval.acc);
    history.val_loss.push(vaEval.loss);
    history.val_accuracy.push(vaEval.acc);
  }

  // Strict held-out test set evaluation
  const cm: number[][] = Array.from({ length: numClasses }, () =>
    new Array<number>(numClasses).fill(0)
  );
  let testCorrect = 0;
  for (let i = 0; i < xTest.length; i++) {
    const logits = weights.map((w, c) =>
      biases[c] + w.reduce((acc, wj, j) => acc + wj * xTest[i][j], 0)
    );
    const probs = softmax(logits);
    const pred = probs.indexOf(Math.max(...probs));
    const actual = yTest[i];
    cm[actual][pred]++;
    if (pred === actual) testCorrect++;
  }

  const perClass: PerClassMetric[] = [];
  let sumPrec = 0;
  let sumRec = 0;
  let sumF1 = 0;
  let wPrec = 0;
  let wRec = 0;
  let wF1 = 0;
  const totalTest = Math.max(1, xTest.length);

  for (let c = 0; c < numClasses; c++) {
    const tp = cm[c][c];
    const fp = cm.reduce((acc, row, r) => (r !== c ? acc + row[c] : acc), 0);
    const fn = cm[c].reduce((acc, val, col) => (col !== c ? acc + val : acc), 0);
    const support = cm[c].reduce((a, b) => a + b, 0);

    const prec = tp + fp > 0 ? tp / (tp + fp) : 0;
    const rec = tp + fn > 0 ? tp / (tp + fn) : 0;
    const f1 = prec + rec > 0 ? (2 * prec * rec) / (prec + rec) : 0;

    sumPrec += prec;
    sumRec += rec;
    sumF1 += f1;
    wPrec += prec * (support / totalTest);
    wRec += rec * (support / totalTest);
    wF1 += f1 * (support / totalTest);

    perClass.push({
      grade: trainedClasses[c],
      status: 'TRAINED',
      precision: Number(prec.toFixed(4)),
      recall: Number(rec.toFixed(4)),
      f1_score: Number(f1.toFixed(4)),
      support,
    });
  }

  for (const ug of untrainedClasses) {
    perClass.push({
      grade: ug,
      status: 'NOT TRAINED',
      precision: null,
      recall: null,
      f1_score: null,
      support: 0,
    });
  }

  const evaluationReport: EvaluationReport = {
    evaluation_split: 'held_out_test_set',
    test_sample_count: xTest.length,
    test_accuracy: Number((testCorrect / totalTest).toFixed(4)),
    macro_precision: Number((sumPrec / numClasses).toFixed(4)),
    macro_recall: Number((sumRec / numClasses).toFixed(4)),
    macro_f1: Number((sumF1 / numClasses).toFixed(4)),
    weighted_precision: Number(wPrec.toFixed(4)),
    weighted_recall: Number(wRec.toFixed(4)),
    weighted_f1: Number(wF1.toFixed(4)),
    confusion_matrix: {
      labels: trainedClasses,
      matrix: cm,
    },
    per_class: perClass,
  };

  const model: LocalTrainedModel = {
    trainedAt: new Date().toISOString(),
    architecture: isPrototypeSmallDataset
      ? '10-Feature CV Softmax Classifier (Small-Dataset Prototype)'
      : '10-Feature CV Softmax Classifier (Balanced)',
    isPrototypeSmallDataset,
    confidenceThreshold: 0.55,
    trainedClasses,
    untrainedClasses,
    featureMean,
    featureStd,
    weights,
    biases,
    trainingHistory: history,
    evaluationReport,
  };

  fs.mkdirSync(DATA_ROOT, { recursive: true });
  fs.writeFileSync(LOCAL_MODEL_FILE, JSON.stringify(model, null, 2), 'utf-8');
  return model;
}

export function predictWithLocalModel(
  model: LocalTrainedModel,
  cv: CVAnalysisResult
): {
  predictedGrade: GradeLabel | null;
  confidence: number;
  classProbabilities: Record<string, number | null>;
  meetsThreshold: boolean;
} {
  const raw = extractFeatureVector(cv);
  const norm = raw.map((v, i) => (v - model.featureMean[i]) / model.featureStd[i]);

  const logits = model.weights.map((w, c) =>
    model.biases[c] + w.reduce((acc, wj, j) => acc + wj * norm[j], 0)
  );
  const probs = softmax(logits);

  const classProbabilities: Record<string, number | null> = {};
  model.trainedClasses.forEach((cls, i) => {
    classProbabilities[cls] = Number(probs[i].toFixed(4));
  });
  for (const ug of model.untrainedClasses) {
    classProbabilities[ug] = null;
  }

  const bestIdx = probs.indexOf(Math.max(...probs));
  const bestConf = probs[bestIdx];
  const meetsThreshold = bestConf >= model.confidenceThreshold;

  return {
    predictedGrade: meetsThreshold ? model.trainedClasses[bestIdx] : null,
    confidence: Number(bestConf.toFixed(4)),
    classProbabilities,
    meetsThreshold,
  };
}
