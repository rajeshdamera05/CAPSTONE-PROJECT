import JSZip from 'jszip';
import type {
  AnalysisHistoryEntry,
  CorruptedFileEntry,
  CVAnalysisResult,
  DatasetAuditReport,
  DatasetCategory,
  DatasetImageRecord,
  DuplicateFileEntry,
  EvaluationReport,
  GradeLabel,
  MLBackendStatus,
  OverviewResponse,
  PerClassMetric,
  TrainingHistory,
} from '../types/areca';
import { ALL_GRADES, GRADE_DESCRIPTIONS } from '../types/areca';

const STORAGE_AUDIT_KEY = 'arecagrade_audit_v1';
const STORAGE_HISTORY_KEY = 'arecagrade_history_v1';
const STORAGE_MODEL_KEY = 'arecagrade_model_v1';
const STORAGE_ML_URL_KEY = 'arecagrade_ml_url_v1';

const SUPPORTED_EXTENSIONS = new Set(['.jpg', '.jpeg', '.png', '.webp', '.bmp']);
const MIN_SAMPLES_PER_CLASS = 30;
const RECOMMENDED_SAMPLES_PER_CLASS = 50;

interface BrowserTrainedModel {
  trainedAt: string;
  architecture: string;
  isPrototypeSmallDataset: boolean;
  confidenceThreshold: number;
  trainedClasses: GradeLabel[];
  untrainedClasses: GradeLabel[];
  featureMean: number[];
  featureStd: number[];
  weights: number[][];
  biases: number[];
  trainingHistory: TrainingHistory;
  evaluationReport: EvaluationReport;
}

const imageFeatureCache = new Map<string, number[]>();

function inferLabelFromPath(relPath: string): GradeLabel | null {
  const normalized = relPath.replace(/\\/g, '/').toLowerCase();
  const baseName = normalized.split('/').pop() || '';
  if (normalized.includes('__macosx') || baseName.startsWith('._')) {
    return null;
  }

  if (/(?:^|[/_-])grade[_\s-]?a(?:$|[/_.-])/.test(normalized)) return 'Grade A';
  if (/(?:^|[/_-])grade[_\s-]?b(?:$|[/_.-])/.test(normalized)) return 'Grade B';
  if (/(?:^|[/_-])grade[_\s-]?c(?:$|[/_.-])/.test(normalized)) return 'Grade C';
  if (/(?:^|[/_-])(rejected|reject|defective|spoiled)(?:$|[/_.-])/.test(normalized)) {
    return 'Rejected';
  }

  const folders = normalized.split('/').slice(0, -1);
  for (const folder of folders) {
    const cleaned = folder.replace(/[^a-z0-9]/g, '');
    if (cleaned === 'gradea' || cleaned === 'a' || cleaned === 'premium') return 'Grade A';
    if (cleaned === 'gradeb' || cleaned === 'b' || cleaned === 'medium') return 'Grade B';
    if (cleaned === 'gradec' || cleaned === 'c' || cleaned === 'low') return 'Grade C';
    if (
      cleaned === 'rejected' ||
      cleaned === 'reject' ||
      cleaned === 'damaged' ||
      cleaned === 'spoiled'
    ) {
      return 'Rejected';
    }
  }

  return null;
}

function buildLimitations(
  classCounts: Record<GradeLabel, number>,
  unlabelledCount: number,
  imbalanceRatio: number | null,
  zipUploaded: boolean
): string[] {
  const notes: string[] = [];
  if (!zipUploaded) {
    notes.push(
      'Showing initial baseline audit from your project specification (21 declared files). Upload your actual .zip dataset in Dataset Management to inspect pixel integrity, duplicates, and thumbnails.'
    );
  }
  for (const grade of ALL_GRADES) {
    const count = classCounts[grade];
    if (count === 0) {
      notes.push(`${grade}: 0 labelled images — marked NOT TRAINED.`);
    } else if (count < MIN_SAMPLES_PER_CLASS) {
      notes.push(
        `${grade}: ${count} labelled image(s) — below the minimum ${MIN_SAMPLES_PER_CLASS} required for leakage-free train/val/test splitting (marked NOT TRAINED).`
      );
    }
  }
  if (unlabelledCount > 0) {
    notes.push(
      `${unlabelledCount} unlabelled image(s) excluded from training; labels are never invented automatically.`
    );
  }
  if (imbalanceRatio !== null && imbalanceRatio >= 3) {
    notes.push(
      `Severe class imbalance (${imbalanceRatio}:1 max-to-min ratio). Collect additional minority-class samples and apply class weighting during training.`
    );
  }
  return notes;
}

function createBaselineAudit(): DatasetAuditReport {
  const classCounts: Record<GradeLabel, number> = {
    'Grade A': 2,
    'Grade B': 18,
    'Grade C': 0,
    Rejected: 0,
  };
  return {
    sourceMode: 'reported_baseline',
    zipUploaded: false,
    lastUpdated: new Date().toISOString(),
    totalFilesScanned: 21,
    validUniqueLabelled: 20,
    unlabelledCount: 1,
    unlabelledFiles: ['unlabelled_sample (declared in project brief — awaiting ZIP upload)'],
    corruptedCount: 0,
    corruptedFiles: [],
    duplicateCount: 0,
    duplicateFiles: [],
    classCounts,
    imbalanceRatio: 9.0,
    minSamplesPerClassRequired: MIN_SAMPLES_PER_CLASS,
    recommendedSamplesPerClass: RECOMMENDED_SAMPLES_PER_CLASS,
    trainableClasses: [],
    untrainedClasses: [...ALL_GRADES],
    canTrainModel: false,
    limitations: buildLimitations(classCounts, 1, 9.0, false),
    images: [],
  };
}

function recomputeAudit(
  images: DatasetImageRecord[],
  corruptedFiles: CorruptedFileEntry[],
  duplicateFiles: DuplicateFileEntry[],
  totalScanned: number,
  zipUploaded: boolean
): DatasetAuditReport {
  const classCounts: Record<GradeLabel, number> = {
    'Grade A': 0,
    'Grade B': 0,
    'Grade C': 0,
    Rejected: 0,
  };
  const unlabelledFiles: string[] = [];

  for (const img of images) {
    if (img.label === 'Unlabelled') {
      unlabelledFiles.push(img.relPath);
    } else {
      classCounts[img.label]++;
    }
  }

  const nonZero = Object.values(classCounts).filter((c) => c > 0);
  const imbalanceRatio =
    nonZero.length >= 2 ? Number((Math.max(...nonZero) / Math.min(...nonZero)).toFixed(2)) : null;

  const trainableClasses = ALL_GRADES.filter((g) => classCounts[g] >= MIN_SAMPLES_PER_CLASS);
  const untrainedClasses = ALL_GRADES.filter((g) => classCounts[g] < MIN_SAMPLES_PER_CLASS);

  return {
    sourceMode: zipUploaded ? 'uploaded_archive' : 'reported_baseline',
    zipUploaded,
    lastUpdated: new Date().toISOString(),
    totalFilesScanned: totalScanned,
    validUniqueLabelled: images.length - unlabelledFiles.length,
    unlabelledCount: unlabelledFiles.length,
    unlabelledFiles,
    corruptedCount: corruptedFiles.length,
    corruptedFiles,
    duplicateCount: duplicateFiles.length,
    duplicateFiles,
    classCounts,
    imbalanceRatio,
    minSamplesPerClassRequired: MIN_SAMPLES_PER_CLASS,
    recommendedSamplesPerClass: RECOMMENDED_SAMPLES_PER_CLASS,
    trainableClasses,
    untrainedClasses,
    canTrainModel: trainableClasses.length >= 2,
    limitations: buildLimitations(classCounts, unlabelledFiles.length, imbalanceRatio, zipUploaded),
    images,
  };
}

function saveAudit(audit: DatasetAuditReport): void {
  try {
    // Store metadata without massive thumbnails if localStorage quota is tight
    localStorage.setItem(STORAGE_AUDIT_KEY, JSON.stringify(audit));
  } catch {
    const slim: DatasetAuditReport = {
      ...audit,
      images: audit.images.map((i) => ({ ...i, previewDataUrl: undefined })),
    };
    try {
      localStorage.setItem(STORAGE_AUDIT_KEY, JSON.stringify(slim));
    } catch {
      // Ignore storage quota overflow
    }
  }
}

export function getBrowserAudit(): DatasetAuditReport {
  try {
    const raw = localStorage.getItem(STORAGE_AUDIT_KEY);
    if (raw) return JSON.parse(raw) as DatasetAuditReport;
  } catch {
    // ignore
  }
  const base = createBaselineAudit();
  saveAudit(base);
  return base;
}

export function getBrowserHistory(): AnalysisHistoryEntry[] {
  try {
    const raw = localStorage.getItem(STORAGE_HISTORY_KEY);
    return raw ? (JSON.parse(raw) as AnalysisHistoryEntry[]) : [];
  } catch {
    return [];
  }
}

function appendBrowserHistory(entry: AnalysisHistoryEntry): void {
  const next = [entry, ...getBrowserHistory()].slice(0, 20);
  try {
    localStorage.setItem(STORAGE_HISTORY_KEY, JSON.stringify(next));
  } catch {
    // ignore quota error
  }
}

function getBrowserModel(): BrowserTrainedModel | null {
  try {
    const raw = localStorage.getItem(STORAGE_MODEL_KEY);
    return raw ? (JSON.parse(raw) as BrowserTrainedModel) : null;
  } catch {
    return null;
  }
}

function clearBrowserModel(): void {
  localStorage.removeItem(STORAGE_MODEL_KEY);
}

async function computeSha256Hex(buffer: ArrayBuffer): Promise<string> {
  const hashBuf = await crypto.subtle.digest('SHA-256', buffer);
  return Array.from(new Uint8Array(hashBuf))
    .map((b) => b.toString(16).padStart(2, '0'))
    .join('');
}

function rgbToHsv(r: number, g: number, b: number): [number, number, number] {
  const rn = r / 255;
  const gn = g / 255;
  const bn = b / 255;
  const max = Math.max(rn, gn, bn);
  const min = Math.min(rn, gn, bn);
  const diff = max - min;

  let h = 0;
  if (diff !== 0) {
    if (max === rn) h = 60 * (((gn - bn) / diff) % 6);
    else if (max === gn) h = 60 * ((bn - rn) / diff + 2);
    else h = 60 * ((rn - gn) / diff + 4);
  }
  if (h < 0) h += 360;
  const s = max === 0 ? 0 : diff / max;
  return [h, s, max];
}

async function decodeImageFromBlob(blob: Blob): Promise<{
  width: number;
  height: number;
  dhash: string;
  thumbnailDataUrl: string;
  cv: CVAnalysisResult;
}> {
  const bitmap = await createImageBitmap(blob);
  const origW = bitmap.width;
  const origH = bitmap.height;

  if (origW < 32 || origH < 32) {
    bitmap.close();
    throw new Error(`Image resolution too small (${origW}x${origH}px)`);
  }

  // dHash 9x8
  const hashCanvas = document.createElement('canvas');
  hashCanvas.width = 9;
  hashCanvas.height = 8;
  const hashCtx = hashCanvas.getContext('2d')!;
  hashCtx.drawImage(bitmap, 0, 0, 9, 8);
  const hashPixels = hashCtx.getImageData(0, 0, 9, 8).data;
  let bits = '';
  for (let y = 0; y < 8; y++) {
    for (let x = 0; x < 8; x++) {
      const i1 = (y * 9 + x) * 4;
      const i2 = (y * 9 + x + 1) * 4;
      const g1 = 0.299 * hashPixels[i1] + 0.587 * hashPixels[i1 + 1] + 0.114 * hashPixels[i1 + 2];
      const g2 = 0.299 * hashPixels[i2] + 0.587 * hashPixels[i2 + 1] + 0.114 * hashPixels[i2 + 2];
      bits += g1 > g2 ? '1' : '0';
    }
  }
  const dhash = BigInt('0b' + bits).toString(16).padStart(16, '0');

  // Thumbnail data URL
  const scale = Math.min(1, 240 / Math.max(origW, origH));
  const tw = Math.max(1, Math.round(origW * scale));
  const th = Math.max(1, Math.round(origH * scale));
  const thumbCanvas = document.createElement('canvas');
  thumbCanvas.width = tw;
  thumbCanvas.height = th;
  thumbCanvas.getContext('2d')!.drawImage(bitmap, 0, 0, tw, th);
  const thumbnailDataUrl = thumbCanvas.toDataURL('image/jpeg', 0.8);

  // 224x224 pixel CV extraction
  const size = 224;
  const cvCanvas = document.createElement('canvas');
  cvCanvas.width = size;
  cvCanvas.height = size;
  const cvCtx = cvCanvas.getContext('2d')!;
  cvCtx.drawImage(bitmap, 0, 0, size, size);
  const rgba = cvCtx.getImageData(0, 0, size, size).data;
  bitmap.close();

  const totalPixels = size * size;
  const gray = new Float64Array(totalPixels);
  let sumGray = 0;
  for (let i = 0; i < totalPixels; i++) {
    const lum = 0.299 * rgba[i * 4] + 0.587 * rgba[i * 4 + 1] + 0.114 * rgba[i * 4 + 2];
    gray[i] = lum;
    sumGray += lum;
  }
  const meanBrightness = sumGray / totalPixels;
  let sumSq = 0;
  for (let i = 0; i < totalPixels; i++) {
    const d = gray[i] - meanBrightness;
    sumSq += d * d;
  }
  const contrastStd = Math.sqrt(sumSq / totalPixels);

  let lapSum = 0;
  let lapSqSum = 0;
  let lapCount = 0;
  for (let y = 1; y < size - 1; y++) {
    for (let x = 1; x < size - 1; x++) {
      const idx = y * size + x;
      const lap =
        gray[idx - size] + gray[idx + size] + gray[idx - 1] + gray[idx + 1] - 4 * gray[idx];
      lapSum += lap;
      lapSqSum += lap * lap;
      lapCount++;
    }
  }
  const lapMean = lapSum / lapCount;
  const laplacianVar = lapSqSum / lapCount - lapMean * lapMean;

  const blurPassed = laplacianVar >= 35;
  const brightnessPassed = meanBrightness >= 35 && meanBrightness <= 228;
  const resolutionPassed = origW >= 128 && origH >= 128;
  const suitableForAnalysis = blurPassed && brightnessPassed && resolutionPassed;

  let borderSum = 0;
  let borderCount = 0;
  for (let y = 0; y < size; y++) {
    for (let x = 0; x < size; x++) {
      if (x < 10 || x >= size - 10 || y < 10 || y >= size - 10) {
        borderSum += gray[y * size + x];
        borderCount++;
      }
    }
  }
  const borderMean = borderSum / Math.max(1, borderCount);
  const brightBg = borderMean > 135;

  const fgMask = new Uint8Array(totalPixels);
  let fgPixels = 0;
  let brownPixels = 0;
  let darkSpotPixels = 0;
  let palePixels = 0;
  let moldHuePixels = 0;
  let minX = size, maxX = 0, minY = size, maxY = 0;

  for (let y = 0; y < size; y++) {
    for (let x = 0; x < size; x++) {
      const i = y * size + x;
      const r = rgba[i * 4];
      const g = rgba[i * 4 + 1];
      const b = rgba[i * 4 + 2];
      const [h, s, v] = rgbToHsv(r, g, b);
      const lum = gray[i];
      const isFg = s > 0.14 || (brightBg ? lum < borderMean - 22 : lum > borderMean + 22);
      if (isFg) {
        fgMask[i] = 1;
        fgPixels++;
        if (x < minX) minX = x;
        if (x > maxX) maxX = x;
        if (y < minY) minY = y;
        if (y > maxY) maxY = y;
        if (h >= 6 && h <= 55 && s >= 0.14 && v >= 0.16) brownPixels++;
        if (v < 0.22) darkSpotPixels++;
        if (s < 0.18 && v > 0.58) palePixels++;
        if (h >= 70 && h <= 165 && s >= 0.15) moldHuePixels++;
      }
    }
  }

  const fgRatio = fgPixels / totalPixels;
  const brownRatio = fgPixels > 50 ? brownPixels / fgPixels : 0;
  const darkSpotRatio = fgPixels > 50 ? darkSpotPixels / fgPixels : 0;
  const paleRatio = fgPixels > 50 ? palePixels / fgPixels : 0;
  const moldRatio = fgPixels > 50 ? moldHuePixels / fgPixels : 0;

  let perimeter = 0;
  let crackEdges = 0;
  for (let y = 1; y < size - 1; y++) {
    for (let x = 1; x < size - 1; x++) {
      const idx = y * size + x;
      if (fgMask[idx] === 1) {
        if (
          fgMask[idx - 1] === 0 ||
          fgMask[idx + 1] === 0 ||
          fgMask[idx - size] === 0 ||
          fgMask[idx + size] === 0
        ) {
          perimeter++;
        }
        const gx =
          -gray[idx - size - 1] +
          gray[idx - size + 1] -
          2 * gray[idx - 1] +
          2 * gray[idx + 1] -
          gray[idx + size - 1] +
          gray[idx + size + 1];
        const gy =
          -gray[idx - size - 1] -
          2 * gray[idx - size] -
          gray[idx - size + 1] +
          gray[idx + size - 1] +
          2 * gray[idx + size] +
          gray[idx + size + 1];
        if (Math.sqrt(gx * gx + gy * gy) > 110) crackEdges++;
      }
    }
  }

  const circularity =
    perimeter > 0 ? Math.min(1, (4 * Math.PI * fgPixels) / (perimeter * perimeter)) : 0;
  const bw = Math.max(1, maxX - minX + 1);
  const bh = Math.max(1, maxY - minY + 1);
  const aspectRatio = fgPixels > 50 ? bw / bh : 1;
  const crackEdgeRatio = fgPixels > 50 ? crackEdges / fgPixels : 0;
  const containsArecanut =
    fgRatio >= 0.05 && fgRatio <= 0.95 && (brownRatio >= 0.16 || darkSpotRatio >= 0.24);

  const observations: string[] = [];
  if (!resolutionPassed) {
    observations.push(`Low image resolution (${origW}x${origH}px). Capture at least 224x224px.`);
  }
  if (!blurPassed) {
    observations.push(`Image sharpness below threshold (Laplacian ${laplacianVar.toFixed(1)} < 35.0).`);
  }
  if (!brightnessPassed) {
    observations.push(`Exposure outside optimal range (brightness ${meanBrightness.toFixed(1)}/255).`);
  }

  let provisionalSurfaceTier: GradeLabel | null = null;
  let provisionalSurfaceSummary =
    'No arecanut surface profile detected or image failed suitability checks.';

  if (containsArecanut) {
    observations.push(
      `Arecanut specimen candidate occupies ${(fgRatio * 100).toFixed(1)}% of frame (circularity ${circularity.toFixed(2)}, aspect ratio ${aspectRatio.toFixed(2)}).`
    );
    observations.push(
      `Natural brown/ochre/russet coloration covers ${(brownRatio * 100).toFixed(1)}% of segmented surface.`
    );
    if (darkSpotRatio > 0.18) {
      observations.push(
        `Dark spots or bruising detected across ${(darkSpotRatio * 100).toFixed(1)}% of surface.`
      );
    }
    if (paleRatio > 0.2) {
      observations.push(
        `Pale or sun-bleached regions detected (${(paleRatio * 100).toFixed(1)}%).`
      );
    }
    if (moldRatio > 0.08) {
      observations.push(
        `Possible greenish/olive mold discoloration detected (${(moldRatio * 100).toFixed(1)}%).`
      );
    }
    if (crackEdgeRatio > 0.14) {
      observations.push(
        `Elevated surface crack/texture gradient density (${(crackEdgeRatio * 100).toFixed(1)}%).`
      );
    }

    if (suitableForAnalysis) {
      if (moldRatio >= 0.08 || darkSpotRatio >= 0.38 || crackEdgeRatio >= 0.24) {
        provisionalSurfaceTier = 'Rejected';
        provisionalSurfaceSummary =
          'CV Surface Profile: Severe dark spotting, mold discoloration, or cracking detected (resembles Rejected criteria — requires trained model/manual confirmation).';
      } else if (darkSpotRatio >= 0.22 || paleRatio >= 0.28 || crackEdgeRatio >= 0.16) {
        provisionalSurfaceTier = 'Grade C';
        provisionalSurfaceSummary =
          'CV Surface Profile: Noticeable surface spots, pale discoloration, or cracks observed (resembles Grade C criteria — requires trained model/manual confirmation).';
      } else if (darkSpotRatio >= 0.1 || paleRatio >= 0.14 || brownRatio < 0.55) {
        provisionalSurfaceTier = 'Grade B';
        provisionalSurfaceSummary =
          'CV Surface Profile: Moderate surface imperfections or uneven coloration detected (resembles Grade B criteria — requires trained model/manual confirmation).';
      } else {
        provisionalSurfaceTier = 'Grade A';
        provisionalSurfaceSummary =
          'CV Surface Profile: Uniform brown/russet surface with minimal visible spotting or cracks (resembles Grade A criteria — requires trained model/manual confirmation).';
      }
    }
  } else {
    observations.push(
      'No distinct arecanut specimen detected in the foreground color and shape profile.'
    );
  }

  observations.push(
    'Inspection scope: External photograph analysis only. Internal kernel rot, hollow core, or moisture cannot be measured from an external photograph.'
  );

  return {
    width: origW,
    height: origH,
    dhash,
    thumbnailDataUrl,
    cv: {
      readable: true,
      dimensions: { width: origW, height: origH },
      suitableForAnalysis,
      containsArecanut,
      suitabilityMetrics: {
        blurLaplacianVariance: Number(laplacianVar.toFixed(2)),
        blurPassed,
        meanBrightness: Number(meanBrightness.toFixed(2)),
        brightnessPassed,
        contrastStd: Number(contrastStd.toFixed(2)),
        resolutionPassed,
      },
      physicalMetrics: {
        foregroundCoveragePct: Number((fgRatio * 100).toFixed(1)),
        circularity: Number(circularity.toFixed(3)),
        aspectRatio: Number(aspectRatio.toFixed(2)),
        healthyBrownSurfacePct: Number((brownRatio * 100).toFixed(1)),
        darkSpotsBruisingPct: Number((darkSpotRatio * 100).toFixed(1)),
        paleDiscolorationPct: Number((paleRatio * 100).toFixed(1)),
        moldHuePct: Number((moldRatio * 100).toFixed(1)),
        surfaceCrackDensityPct: Number((crackEdgeRatio * 100).toFixed(1)),
      },
      provisionalSurfaceTier,
      provisionalSurfaceSummary,
      observations,
    },
  };
}

function extractFeatures(cv: CVAnalysisResult): number[] {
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
  const m = Math.max(...logits);
  const exps = logits.map((v) => Math.exp(v - m));
  const sum = exps.reduce((a, b) => a + b, 0);
  return exps.map((e) => e / sum);
}

export function getBrowserOverview(): OverviewResponse {
  const audit = getBrowserAudit();
  return {
    audit,
    mlStatus: getBrowserMLStatus(audit),
    recentAnalyses: getBrowserHistory(),
  };
}

export function getBrowserMLStatus(audit?: DatasetAuditReport): MLBackendStatus {
  const a = audit ?? getBrowserAudit();
  const model = getBrowserModel();
  const savedUrl = localStorage.getItem(STORAGE_ML_URL_KEY) || '';
  if (model) {
    return {
      backendUrl: savedUrl,
      connected: false,
      lastChecked: new Date().toISOString(),
      modelTrained: true,
      isPrototypeSmallDataset: model.isPrototypeSmallDataset,
      architecture: model.architecture,
      trainedClasses: model.trainedClasses,
      untrainedClasses: model.untrainedClasses,
      trainingHistory: model.trainingHistory,
      evaluationReport: model.evaluationReport,
    };
  }
  return {
    backendUrl: savedUrl,
    connected: false,
    lastChecked: new Date().toISOString(),
    modelTrained: false,
    architecture: 'Browser CV Feature Classifier / External FastAPI MobileNetV2',
    trainedClasses: a.trainableClasses,
    untrainedClasses: a.untrainedClasses,
    trainingHistory: null,
    evaluationReport: null,
  };
}

export async function browserUploadZip(file: File): Promise<DatasetAuditReport> {
  clearBrowserModel();
  const zip = await JSZip.loadAsync(file);
  const seenSha = new Map<string, string>();
  const seenDhash = new Map<string, string>();
  const validImages: DatasetImageRecord[] = [];
  const corruptedFiles: CorruptedFileEntry[] = [];
  const duplicateFiles: DuplicateFileEntry[] = [];
  let totalScanned = 0;

  const entries = Object.values(zip.files).sort((a, b) => a.name.localeCompare(b.name));
  for (const entry of entries) {
    if (entry.dir) continue;
    const entryName = entry.name.replace(/\\/g, '/');
    const baseName = entryName.split('/').pop() || '';
    if (entryName.includes('__MACOSX') || baseName.startsWith('._')) continue;
    const dotIdx = baseName.lastIndexOf('.');
    const ext = dotIdx >= 0 ? baseName.slice(dotIdx).toLowerCase() : '';
    if (!SUPPORTED_EXTENSIONS.has(ext)) continue;

    totalScanned++;
    const ab = await entry.async('arraybuffer');
    const sha256 = await computeSha256Hex(ab);

    let decoded;
    try {
      decoded = await decodeImageFromBlob(new Blob([ab]));
    } catch (err) {
      corruptedFiles.push({
        path: entryName,
        reason: err instanceof Error ? err.message : 'Corrupted image',
      });
      continue;
    }

    if (seenSha.has(sha256)) {
      duplicateFiles.push({ path: entryName, duplicateOf: seenSha.get(sha256)!, type: 'exact_sha256' });
      continue;
    }
    seenSha.set(sha256, entryName);

    if (seenDhash.has(decoded.dhash)) {
      duplicateFiles.push({
        path: entryName,
        duplicateOf: seenDhash.get(decoded.dhash)!,
        type: 'perceptual_dhash',
      });
      continue;
    }
    seenDhash.set(decoded.dhash, entryName);

    const id = crypto.randomUUID();
    imageFeatureCache.set(id, extractFeatures(decoded.cv));
    validImages.push({
      id,
      filename: baseName,
      relPath: entryName,
      label: inferLabelFromPath(entryName) ?? 'Unlabelled',
      width: decoded.width,
      height: decoded.height,
      sizeBytes: ab.byteLength,
      sha256,
      dhash: decoded.dhash,
      uploadedAt: new Date().toISOString(),
      previewDataUrl: decoded.thumbnailDataUrl,
    });
  }

  const audit = recomputeAudit(validImages, corruptedFiles, duplicateFiles, totalScanned, true);
  saveAudit(audit);
  return audit;
}

export async function browserUploadImages(
  files: File[],
  assignedLabel: DatasetCategory
): Promise<{
  audit: DatasetAuditReport;
  addedCount: number;
  skippedDuplicates: DuplicateFileEntry[];
  skippedCorrupted: CorruptedFileEntry[];
}> {
  const current = getBrowserAudit();
  const existingImages = current.zipUploaded ? [...current.images] : [];
  const existingCorrupted = current.zipUploaded ? [...current.corruptedFiles] : [];
  const existingDuplicates = current.zipUploaded ? [...current.duplicateFiles] : [];
  let totalScanned = current.zipUploaded ? current.totalFilesScanned : 0;

  const seenSha = new Map<string, string>(existingImages.map((i) => [i.sha256, i.relPath]));
  const seenDhash = new Map<string, string>(existingImages.map((i) => [i.dhash, i.relPath]));
  let addedCount = 0;
  const skippedDuplicates: DuplicateFileEntry[] = [];
  const skippedCorrupted: CorruptedFileEntry[] = [];

  for (const f of files) {
    totalScanned++;
    const ab = await f.arrayBuffer();
    const sha256 = await computeSha256Hex(ab);
    let decoded;
    try {
      decoded = await decodeImageFromBlob(f);
    } catch (err) {
      const c = { path: f.name, reason: err instanceof Error ? err.message : 'Corrupted image' };
      skippedCorrupted.push(c);
      existingCorrupted.push(c);
      continue;
    }

    if (seenSha.has(sha256)) {
      const d: DuplicateFileEntry = {
        path: f.name,
        duplicateOf: seenSha.get(sha256)!,
        type: 'exact_sha256',
      };
      skippedDuplicates.push(d);
      existingDuplicates.push(d);
      continue;
    }
    if (seenDhash.has(decoded.dhash)) {
      const d: DuplicateFileEntry = {
        path: f.name,
        duplicateOf: seenDhash.get(decoded.dhash)!,
        type: 'perceptual_dhash',
      };
      skippedDuplicates.push(d);
      existingDuplicates.push(d);
      continue;
    }

    seenSha.set(sha256, f.name);
    seenDhash.set(decoded.dhash, f.name);

    const id = crypto.randomUUID();
    imageFeatureCache.set(id, extractFeatures(decoded.cv));
    existingImages.push({
      id,
      filename: f.name,
      relPath: `${assignedLabel}/${f.name}`,
      label: assignedLabel,
      width: decoded.width,
      height: decoded.height,
      sizeBytes: ab.byteLength,
      sha256,
      dhash: decoded.dhash,
      uploadedAt: new Date().toISOString(),
      previewDataUrl: decoded.thumbnailDataUrl,
    });
    addedCount++;
  }

  const next = recomputeAudit(
    existingImages,
    existingCorrupted,
    existingDuplicates,
    totalScanned,
    true
  );
  saveAudit(next);
  return { audit: next, addedCount, skippedDuplicates, skippedCorrupted };
}

export function browserRelabelImage(imageId: string, label: DatasetCategory): DatasetAuditReport {
  const current = getBrowserAudit();
  const target = current.images.find((i) => i.id === imageId);
  if (!target) throw new Error('Dataset image not found.');
  target.label = label;
  const next = recomputeAudit(
    current.images,
    current.corruptedFiles,
    current.duplicateFiles,
    current.totalFilesScanned,
    current.zipUploaded
  );
  saveAudit(next);
  return next;
}

export function browserResetDataset(): DatasetAuditReport {
  clearBrowserModel();
  imageFeatureCache.clear();
  const base = createBaselineAudit();
  saveAudit(base);
  return base;
}

export async function browserTrainModel(): Promise<MLBackendStatus> {
  const audit = getBrowserAudit();
  if (!audit.zipUploaded || audit.images.length === 0) {
    throw new Error('Upload dataset images in Dataset Management before training.');
  }

  const buckets = new Map<GradeLabel, DatasetImageRecord[]>();
  ALL_GRADES.forEach((g) => buckets.set(g, []));
  for (const img of audit.images) {
    if (img.label !== 'Unlabelled') buckets.get(img.label)?.push(img);
  }

  const trainedClasses = ALL_GRADES.filter((g) => (buckets.get(g)?.length ?? 0) >= 2);
  const untrainedClasses = ALL_GRADES.filter((g) => !trainedClasses.includes(g));
  if (trainedClasses.length < 2) {
    throw new Error('At least 2 quality grades with 2+ unique images each are required.');
  }

  // Ensure features exist for every image (extract from previewDataUrl if reloaded from storage)
  const trainSamples: Array<{ labelIdx: number; features: number[] }> = [];
  const valSamples: Array<{ labelIdx: number; features: number[] }> = [];
  const testSamples: Array<{ labelIdx: number; features: number[] }> = [];

  for (let cIdx = 0; cIdx < trainedClasses.length; cIdx++) {
    const records = buckets.get(trainedClasses[cIdx]) ?? [];
    const extracted: Array<{ labelIdx: number; features: number[] }> = [];
    for (const rec of records) {
      let vec = imageFeatureCache.get(rec.id);
      if (!vec && rec.previewDataUrl) {
        const blob = await (await fetch(rec.previewDataUrl)).blob();
        const decoded = await decodeImageFromBlob(blob);
        vec = extractFeatures(decoded.cv);
        imageFeatureCache.set(rec.id, vec);
      }
      if (vec) extracted.push({ labelIdx: cIdx, features: vec });
    }
    if (extracted.length < 2) continue;

    if (extracted.length === 2) {
      trainSamples.push(extracted[0]);
      testSamples.push(extracted[1]);
    } else if (extracted.length === 3) {
      trainSamples.push(extracted[0]);
      valSamples.push(extracted[1]);
      testSamples.push(extracted[2]);
    } else {
      const testN = Math.max(1, Math.round(extracted.length * 0.15));
      const valN = Math.max(1, Math.round(extracted.length * 0.15));
      const trainN = extracted.length - testN - valN;
      trainSamples.push(...extracted.slice(0, trainN));
      valSamples.push(...extracted.slice(trainN, trainN + valN));
      testSamples.push(...extracted.slice(trainN + valN));
    }
  }

  const evalVal = valSamples.length > 0 ? valSamples : testSamples;
  const numF = 10;
  const numC = trainedClasses.length;
  const mean = new Array<number>(numF).fill(0);
  const std = new Array<number>(numF).fill(1);
  trainSamples.forEach((s) => s.features.forEach((v, f) => (mean[f] += v)));
  for (let f = 0; f < numF; f++) mean[f] /= trainSamples.length;
  const vr = new Array<number>(numF).fill(0);
  trainSamples.forEach((s) => s.features.forEach((v, f) => (vr[f] += (v - mean[f]) ** 2)));
  for (let f = 0; f < numF; f++) std[f] = Math.max(0.05, Math.sqrt(vr[f] / trainSamples.length));

  const norm = (vec: number[]) => vec.map((v, f) => (v - mean[f]) / std[f]);
  const xTrain = trainSamples.map((s) => norm(s.features));
  const yTrain = trainSamples.map((s) => s.labelIdx);
  const xVal = evalVal.map((s) => norm(s.features));
  const yVal = evalVal.map((s) => s.labelIdx);
  const xTest = testSamples.map((s) => norm(s.features));
  const yTest = testSamples.map((s) => s.labelIdx);

  const counts = new Array<number>(numC).fill(0);
  yTrain.forEach((y) => counts[y]++);
  const cw = counts.map((c) => (c > 0 ? trainSamples.length / (numC * c) : 1));

  const weights = Array.from({ length: numC }, () => new Array<number>(numF).fill(0));
  const biases = new Array<number>(numC).fill(0);
  const history: TrainingHistory = { loss: [], val_loss: [], accuracy: [], val_accuracy: [], total_epochs: 50 };

  const evalSplit = (xs: number[][], ys: number[]) => {
    let loss = 0;
    let ok = 0;
    for (let i = 0; i < xs.length; i++) {
      const probs = softmax(
        weights.map((w, c) => biases[c] + w.reduce((acc, wj, j) => acc + wj * xs[i][j], 0))
      );
      loss += -Math.log(Math.max(1e-7, probs[ys[i]]));
      if (probs.indexOf(Math.max(...probs)) === ys[i]) ok++;
    }
    return {
      loss: Number((loss / Math.max(1, xs.length)).toFixed(4)),
      acc: Number((ok / Math.max(1, xs.length)).toFixed(4)),
    };
  };

  for (let ep = 0; ep < 50; ep++) {
    const gW = Array.from({ length: numC }, () => new Array<number>(numF).fill(0));
    const gB = new Array<number>(numC).fill(0);
    let totW = 0;
    for (let i = 0; i < xTrain.length; i++) {
      const probs = softmax(
        weights.map((w, c) => biases[c] + w.reduce((acc, wj, j) => acc + wj * xTrain[i][j], 0))
      );
      const w = cw[yTrain[i]];
      totW += w;
      for (let c = 0; c < numC; c++) {
        const err = (probs[c] - (c === yTrain[i] ? 1 : 0)) * w;
        gB[c] += err;
        for (let j = 0; j < numF; j++) gW[c][j] += err * xTrain[i][j];
      }
    }
    const sc = 1 / Math.max(1e-6, totW);
    for (let c = 0; c < numC; c++) {
      biases[c] -= 0.08 * gB[c] * sc;
      for (let j = 0; j < numF; j++) weights[c][j] -= 0.08 * (gW[c][j] * sc + 0.01 * weights[c][j]);
    }
    const tr = evalSplit(xTrain, yTrain);
    const va = evalSplit(xVal, yVal);
    history.loss.push(tr.loss);
    history.accuracy.push(tr.acc);
    history.val_loss.push(va.loss);
    history.val_accuracy.push(va.acc);
  }

  const cm = Array.from({ length: numC }, () => new Array<number>(numC).fill(0));
  let testCorrect = 0;
  for (let i = 0; i < xTest.length; i++) {
    const probs = softmax(
      weights.map((w, c) => biases[c] + w.reduce((acc, wj, j) => acc + wj * xTest[i][j], 0))
    );
    const pred = probs.indexOf(Math.max(...probs));
    cm[yTest[i]][pred]++;
    if (pred === yTest[i]) testCorrect++;
  }

  const perClass: PerClassMetric[] = [];
  let sumP = 0, sumR = 0, sumF = 0, wP = 0, wR = 0, wF = 0;
  const totalT = Math.max(1, xTest.length);
  for (let c = 0; c < numC; c++) {
    const tp = cm[c][c];
    const fp = cm.reduce((a, row, r) => (r !== c ? a + row[c] : a), 0);
    const fn = cm[c].reduce((a, v, col) => (col !== c ? a + v : a), 0);
    const sup = cm[c].reduce((a, b) => a + b, 0);
    const p = tp + fp > 0 ? tp / (tp + fp) : 0;
    const r = tp + fn > 0 ? tp / (tp + fn) : 0;
    const f1 = p + r > 0 ? (2 * p * r) / (p + r) : 0;
    sumP += p; sumR += r; sumF += f1;
    wP += p * (sup / totalT); wR += r * (sup / totalT); wF += f1 * (sup / totalT);
    perClass.push({
      grade: trainedClasses[c],
      status: 'TRAINED',
      precision: Number(p.toFixed(4)),
      recall: Number(r.toFixed(4)),
      f1_score: Number(f1.toFixed(4)),
      support: sup,
    });
  }
  untrainedClasses.forEach((ug) =>
    perClass.push({ grade: ug, status: 'NOT TRAINED', precision: null, recall: null, f1_score: null, support: 0 })
  );

  const isProto = trainedClasses.some((g) => (buckets.get(g)?.length ?? 0) < 30);
  const model: BrowserTrainedModel = {
    trainedAt: new Date().toISOString(),
    architecture: isProto
      ? '10-Feature CV Softmax Classifier (Small-Dataset Prototype)'
      : '10-Feature CV Softmax Classifier (Balanced)',
    isPrototypeSmallDataset: isProto,
    confidenceThreshold: 0.55,
    trainedClasses,
    untrainedClasses,
    featureMean: mean,
    featureStd: std,
    weights,
    biases,
    trainingHistory: history,
    evaluationReport: {
      evaluation_split: 'held_out_test_set',
      test_sample_count: xTest.length,
      test_accuracy: Number((testCorrect / totalT).toFixed(4)),
      macro_precision: Number((sumP / numC).toFixed(4)),
      macro_recall: Number((sumR / numC).toFixed(4)),
      macro_f1: Number((sumF / numC).toFixed(4)),
      weighted_precision: Number(wP.toFixed(4)),
      weighted_recall: Number(wR.toFixed(4)),
      weighted_f1: Number(wF.toFixed(4)),
      confusion_matrix: { labels: trainedClasses, matrix: cm },
      per_class: perClass,
    },
  };

  localStorage.setItem(STORAGE_MODEL_KEY, JSON.stringify(model));
  return getBrowserMLStatus(audit);
}

export async function browserAnalyzeImage(file: File): Promise<AnalysisHistoryEntry> {
  const decoded = await decodeImageFromBlob(file);
  const fallbackMsg =
    'Unable to determine quality reliably. Please upload a clearer image or obtain manual inspection.';

  // If external FastAPI URL is configured in browser mode, try calling it directly
  const externalUrl = localStorage.getItem(STORAGE_ML_URL_KEY) || '';
  if (externalUrl) {
    try {
      const form = new FormData();
      form.append('file', file, file.name);
      const res = await fetch(`${externalUrl}/analyze`, { method: 'POST', body: form });
      if (res.ok) {
        const mlData = await res.json();
        const entry: AnalysisHistoryEntry = {
          id: crypto.randomUUID(),
          timestamp: new Date().toISOString(),
          filename: file.name,
          thumbnailDataUrl: decoded.thumbnailDataUrl,
          detectedObject: mlData.detected_object ?? 'Arecanut',
          predictionStatus: mlData.prediction_status ?? 'NOT_TRAINED',
          predictedGrade: mlData.predicted_grade ?? null,
          confidence: typeof mlData.confidence === 'number' ? mlData.confidence : null,
          classProbabilities: mlData.class_probabilities ?? {},
          gradeDescription: mlData.grade_description ?? null,
          recommendation: mlData.recommendation ?? 'Verify classification against grading standards.',
          message: mlData.message ?? fallbackMsg,
          inferenceSource: 'fastapi_mobilenetv2',
          cvAnalysis: decoded.cv,
        };
        appendBrowserHistory(entry);
        return entry;
      }
    } catch {
      // fall through
    }
  }

  const model = getBrowserModel();
  if (model && decoded.cv.suitableForAnalysis && decoded.cv.containsArecanut) {
    const raw = extractFeatures(decoded.cv);
    const norm = raw.map((v, i) => (v - model.featureMean[i]) / model.featureStd[i]);
    const probs = softmax(
      model.weights.map((w, c) => model.biases[c] + w.reduce((acc, wj, j) => acc + wj * norm[j], 0))
    );
    const classProbabilities: Record<string, number | null> = {};
    model.trainedClasses.forEach((cls, i) => (classProbabilities[cls] = Number(probs[i].toFixed(4))));
    model.untrainedClasses.forEach((ug) => (classProbabilities[ug] = null));
    const bestIdx = probs.indexOf(Math.max(...probs));
    const conf = probs[bestIdx];
    const meets = conf >= model.confidenceThreshold;
    const grade = meets ? model.trainedClasses[bestIdx] : null;
    const recs: Record<GradeLabel, string> = {
      'Grade A': 'Suitable for premium packaging after standard moisture check.',
      'Grade B': 'Suitable for standard commercial sorting or medium-grade lots.',
      'Grade C': 'Segregate for lower-grade processing; do not mix with Grade A/B.',
      Rejected: 'Remove from commercial lot to prevent spoilage spread.',
    };

    const entry: AnalysisHistoryEntry = {
      id: crypto.randomUUID(),
      timestamp: new Date().toISOString(),
      filename: file.name,
      thumbnailDataUrl: decoded.thumbnailDataUrl,
      detectedObject: 'Arecanut',
      predictionStatus: meets ? 'PREDICTED' : 'LOW_CONFIDENCE',
      predictedGrade: grade,
      confidence: Number(conf.toFixed(4)),
      classProbabilities,
      gradeDescription: grade ? GRADE_DESCRIPTIONS[grade] : null,
      recommendation: grade ? recs[grade] : 'Confidence below threshold; inspect manually.',
      message: grade
        ? `Classified as ${grade} (${(conf * 100).toFixed(1)}% confidence) by trained feature classifier${model.isPrototypeSmallDataset ? ' [Small-Dataset Prototype]' : ''}.`
        : fallbackMsg,
      inferenceSource: 'local_cv_classifier',
      cvAnalysis: decoded.cv,
    };
    appendBrowserHistory(entry);
    return entry;
  }

  const entry: AnalysisHistoryEntry = {
    id: crypto.randomUUID(),
    timestamp: new Date().toISOString(),
    filename: file.name,
    thumbnailDataUrl: decoded.thumbnailDataUrl,
    detectedObject: decoded.cv.containsArecanut
      ? 'Arecanut (External Surface Profile)'
      : 'No clear arecanut detected',
    predictionStatus:
      !decoded.cv.suitableForAnalysis || !decoded.cv.containsArecanut
        ? 'REJECTED_PRECHECK'
        : 'NOT_TRAINED',
    predictedGrade: null,
    confidence: null,
    classProbabilities: { 'Grade A': null, 'Grade B': null, 'Grade C': null, Rejected: null },
    gradeDescription: null,
    recommendation:
      !decoded.cv.suitableForAnalysis || !decoded.cv.containsArecanut
        ? 'Capture a sharp, well-lit close-up photograph of a single arecanut.'
        : 'Upload your labelled dataset in Dataset Management and click Train Classifier, or connect a FastAPI MobileNetV2 backend.',
    message: fallbackMsg,
    inferenceSource: 'cv_prescreen_only',
    cvAnalysis: decoded.cv,
  };
  appendBrowserHistory(entry);
  return entry;
}

export async function browserSetMLConfig(backendUrl: string): Promise<MLBackendStatus> {
  const clean = backendUrl.trim().replace(/\/+$/, '');
  localStorage.setItem(STORAGE_ML_URL_KEY, clean);
  if (!clean) return getBrowserMLStatus();
  try {
    const res = await fetch(`${clean}/model/metrics`);
    if (!res.ok) throw new Error(`FastAPI returned HTTP ${res.status}`);
    const data = await res.json();
    return {
      backendUrl: clean,
      connected: true,
      lastChecked: new Date().toISOString(),
      modelTrained: Boolean(data.model_trained),
      architecture: data.class_metadata?.architecture ?? 'MobileNetV2 (ImageNet Transfer Learning)',
      trainedClasses: data.class_metadata?.trained_classes ?? [],
      untrainedClasses: data.class_metadata?.untrained_classes ?? [...ALL_GRADES],
      trainingHistory: data.training_history ?? null,
      evaluationReport: data.evaluation_report ?? null,
    };
  } catch (err) {
    const base = getBrowserMLStatus();
    return {
      ...base,
      backendUrl: clean,
      error: err instanceof Error ? err.message : 'Unable to reach FastAPI URL directly from browser',
    };
  }
}
