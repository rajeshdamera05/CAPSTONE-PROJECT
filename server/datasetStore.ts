import crypto from 'crypto';
import fs from 'fs';
import path from 'path';
import AdmZip from 'adm-zip';
import sharp from 'sharp';
import { computeImageDHash } from './cvEngine.ts';
import { clearLocalTrainedModel, getLocalTrainedModel } from './localTrainer.ts';
import type {
  AnalysisHistoryEntry,
  CorruptedFileEntry,
  DatasetAuditReport,
  DatasetCategory,
  DatasetImageRecord,
  DuplicateFileEntry,
  GradeLabel,
  MLBackendStatus,
} from '../src/types/areca.ts';

const DATA_ROOT = path.resolve(process.cwd(), '.data');
const IMAGES_DIR = path.join(DATA_ROOT, 'dataset_images');
const AUDIT_FILE = path.join(DATA_ROOT, 'dataset_audit.json');
const HISTORY_FILE = path.join(DATA_ROOT, 'analysis_history.json');
const ML_CONFIG_FILE = path.join(DATA_ROOT, 'ml_config.json');

const ALL_GRADES: GradeLabel[] = ['Grade A', 'Grade B', 'Grade C', 'Rejected'];
const MIN_SAMPLES_PER_CLASS = 30;
const RECOMMENDED_SAMPLES_PER_CLASS = 50;
const SUPPORTED_EXTENSIONS = new Set(['.jpg', '.jpeg', '.png', '.webp', '.bmp', '.tif', '.tiff']);

function ensureDirs(): void {
  fs.mkdirSync(DATA_ROOT, { recursive: true });
  fs.mkdirSync(IMAGES_DIR, { recursive: true });
}

export function inferLabelFromPath(relPath: string): GradeLabel | null {
  const normalized = relPath.replace(/\\/g, '/').toLowerCase();
  if (normalized.includes('__macosx') || path.basename(normalized).startsWith('._')) {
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

export function createBaselineAudit(): DatasetAuditReport {
  const classCounts: Record<GradeLabel, number> = {
    'Grade A': 2,
    'Grade B': 18,
    'Grade C': 0,
    Rejected: 0,
  };
  const imbalanceRatio = 9.0;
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
    imbalanceRatio,
    minSamplesPerClassRequired: MIN_SAMPLES_PER_CLASS,
    recommendedSamplesPerClass: RECOMMENDED_SAMPLES_PER_CLASS,
    trainableClasses: [],
    untrainedClasses: [...ALL_GRADES],
    canTrainModel: false,
    limitations: buildLimitations(classCounts, 1, imbalanceRatio, false),
    images: [],
  };
}

export function getDatasetAudit(): DatasetAuditReport {
  ensureDirs();
  if (!fs.existsSync(AUDIT_FILE)) {
    const baseline = createBaselineAudit();
    fs.writeFileSync(AUDIT_FILE, JSON.stringify(baseline, null, 2), 'utf-8');
    return baseline;
  }
  return JSON.parse(fs.readFileSync(AUDIT_FILE, 'utf-8')) as DatasetAuditReport;
}

function saveDatasetAudit(audit: DatasetAuditReport): void {
  ensureDirs();
  fs.writeFileSync(AUDIT_FILE, JSON.stringify(audit, null, 2), 'utf-8');
}

function recomputeAuditSummary(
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
  const canTrainModel = trainableClasses.length >= 2;
  const validUniqueLabelled = images.length - unlabelledFiles.length;

  return {
    sourceMode: zipUploaded ? 'uploaded_archive' : 'reported_baseline',
    zipUploaded,
    lastUpdated: new Date().toISOString(),
    totalFilesScanned: totalScanned,
    validUniqueLabelled,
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
    canTrainModel,
    limitations: buildLimitations(classCounts, unlabelledFiles.length, imbalanceRatio, zipUploaded),
    images,
  };
}

export async function processUploadedZipDataset(zipBuffer: Buffer): Promise<DatasetAuditReport> {
  ensureDirs();
  clearLocalTrainedModel();
  // Clear previous on-disk uploaded dataset images
  fs.rmSync(IMAGES_DIR, { recursive: true, force: true });
  fs.mkdirSync(IMAGES_DIR, { recursive: true });

  const zip = new AdmZip(zipBuffer);
  const entries = zip.getEntries();

  const seenSha = new Map<string, string>();
  const seenDhash = new Map<string, string>();
  const validImages: DatasetImageRecord[] = [];
  const corruptedFiles: CorruptedFileEntry[] = [];
  const duplicateFiles: DuplicateFileEntry[] = [];
  let totalScanned = 0;

  for (const entry of entries) {
    if (entry.isDirectory) continue;
    const entryName = entry.entryName.replace(/\\/g, '/');
    if (entryName.includes('..') || path.isAbsolute(entryName)) {
      continue;
    }
    const baseName = path.basename(entryName);
    if (entryName.includes('__MACOSX') || baseName.startsWith('._')) {
      continue;
    }
    const ext = path.extname(baseName).toLowerCase();
    if (!SUPPORTED_EXTENSIONS.has(ext)) {
      continue;
    }

    totalScanned++;
    const rawBuffer = entry.getData();
    const sha256 = crypto.createHash('sha256').update(rawBuffer).digest('hex');

    let dhash = '';
    let width = 0;
    let height = 0;
    try {
      const hashInfo = await computeImageDHash(rawBuffer);
      dhash = hashInfo.dhash;
      width = hashInfo.width;
      height = hashInfo.height;
    } catch (err) {
      corruptedFiles.push({
        path: entryName,
        reason: err instanceof Error ? err.message : 'Corrupted image file',
      });
      continue;
    }

    if (seenSha.has(sha256)) {
      duplicateFiles.push({
        path: entryName,
        duplicateOf: seenSha.get(sha256)!,
        type: 'exact_sha256',
      });
      continue;
    }
    seenSha.set(sha256, entryName);

    if (seenDhash.has(dhash)) {
      duplicateFiles.push({
        path: entryName,
        duplicateOf: seenDhash.get(dhash)!,
        type: 'perceptual_dhash',
      });
      continue;
    }
    seenDhash.set(dhash, entryName);

    const inferred = inferLabelFromPath(entryName);
    const label: DatasetCategory = inferred ?? 'Unlabelled';
    const id = crypto.randomUUID();

    // Normalize and store safe JPEG copy on disk keyed strictly by UUID
    const outPath = path.join(IMAGES_DIR, `${id}.jpg`);
    await sharp(rawBuffer).rotate().jpeg({ quality: 90 }).toFile(outPath);

    validImages.push({
      id,
      filename: baseName,
      relPath: entryName,
      label,
      width,
      height,
      sizeBytes: rawBuffer.length,
      sha256,
      dhash,
      uploadedAt: new Date().toISOString(),
    });
  }

  const audit = recomputeAuditSummary(
    validImages,
    corruptedFiles,
    duplicateFiles,
    totalScanned,
    true
  );
  saveDatasetAudit(audit);
  return audit;
}

export async function addLabelledImagesToDataset(
  files: Array<{ originalname: string; buffer: Buffer }>,
  assignedLabel: DatasetCategory
): Promise<{
  audit: DatasetAuditReport;
  addedCount: number;
  skippedDuplicates: DuplicateFileEntry[];
  skippedCorrupted: CorruptedFileEntry[];
}> {
  ensureDirs();
  const current = getDatasetAudit();

  // If moving from reported baseline into real uploaded images, start real image store cleanly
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
    const sha256 = crypto.createHash('sha256').update(f.buffer).digest('hex');

    let dhash = '';
    let width = 0;
    let height = 0;
    try {
      const info = await computeImageDHash(f.buffer);
      dhash = info.dhash;
      width = info.width;
      height = info.height;
    } catch (err) {
      const entry = {
        path: f.originalname,
        reason: err instanceof Error ? err.message : 'Corrupted image file',
      };
      skippedCorrupted.push(entry);
      existingCorrupted.push(entry);
      continue;
    }

    if (seenSha.has(sha256)) {
      const dup: DuplicateFileEntry = {
        path: f.originalname,
        duplicateOf: seenSha.get(sha256)!,
        type: 'exact_sha256',
      };
      skippedDuplicates.push(dup);
      existingDuplicates.push(dup);
      continue;
    }
    if (seenDhash.has(dhash)) {
      const dup: DuplicateFileEntry = {
        path: f.originalname,
        duplicateOf: seenDhash.get(dhash)!,
        type: 'perceptual_dhash',
      };
      skippedDuplicates.push(dup);
      existingDuplicates.push(dup);
      continue;
    }

    seenSha.set(sha256, f.originalname);
    seenDhash.set(dhash, f.originalname);

    const id = crypto.randomUUID();
    const outPath = path.join(IMAGES_DIR, `${id}.jpg`);
    await sharp(f.buffer).rotate().jpeg({ quality: 90 }).toFile(outPath);

    existingImages.push({
      id,
      filename: f.originalname,
      relPath: `${assignedLabel}/${f.originalname}`,
      label: assignedLabel,
      width,
      height,
      sizeBytes: f.buffer.length,
      sha256,
      dhash,
      uploadedAt: new Date().toISOString(),
    });
    addedCount++;
  }

  const nextAudit = recomputeAuditSummary(
    existingImages,
    existingCorrupted,
    existingDuplicates,
    totalScanned,
    true
  );
  saveDatasetAudit(nextAudit);
  return { audit: nextAudit, addedCount, skippedDuplicates, skippedCorrupted };
}

export function relabelDatasetImage(imageId: string, newLabel: DatasetCategory): DatasetAuditReport {
  const current = getDatasetAudit();
  const target = current.images.find((i) => i.id === imageId);
  if (!target) {
    throw new Error('Dataset image record not found.');
  }
  target.label = newLabel;
  const next = recomputeAuditSummary(
    current.images,
    current.corruptedFiles,
    current.duplicateFiles,
    current.totalFilesScanned,
    current.zipUploaded
  );
  saveDatasetAudit(next);
  return next;
}

export function resetDatasetToBaseline(): DatasetAuditReport {
  ensureDirs();
  clearLocalTrainedModel();
  fs.rmSync(IMAGES_DIR, { recursive: true, force: true });
  fs.mkdirSync(IMAGES_DIR, { recursive: true });
  const baseline = createBaselineAudit();
  saveDatasetAudit(baseline);
  return baseline;
}

export function getDatasetImageFilePath(imageId: string): string | null {
  if (!/^[a-f0-9-]+$/i.test(imageId)) return null;
  const audit = getDatasetAudit();
  const existsInManifest = audit.images.some((i) => i.id === imageId);
  if (!existsInManifest) return null;
  const fullPath = path.join(IMAGES_DIR, `${imageId}.jpg`);
  return fs.existsSync(fullPath) ? fullPath : null;
}

export function getAnalysisHistory(): AnalysisHistoryEntry[] {
  ensureDirs();
  if (!fs.existsSync(HISTORY_FILE)) return [];
  try {
    return JSON.parse(fs.readFileSync(HISTORY_FILE, 'utf-8')) as AnalysisHistoryEntry[];
  } catch {
    return [];
  }
}

export function appendAnalysisHistory(entry: AnalysisHistoryEntry): AnalysisHistoryEntry[] {
  ensureDirs();
  const current = getAnalysisHistory();
  const next = [entry, ...current].slice(0, 30);
  fs.writeFileSync(HISTORY_FILE, JSON.stringify(next, null, 2), 'utf-8');
  return next;
}

export function clearAnalysisHistory(): void {
  ensureDirs();
  fs.writeFileSync(HISTORY_FILE, JSON.stringify([], null, 2), 'utf-8');
}

export function getMLConfig(): { backendUrl: string } {
  ensureDirs();
  const envUrl = process.env.ML_BACKEND_URL?.trim() || '';
  if (!fs.existsSync(ML_CONFIG_FILE)) {
    return { backendUrl: envUrl };
  }
  try {
    const parsed = JSON.parse(fs.readFileSync(ML_CONFIG_FILE, 'utf-8')) as { backendUrl?: string };
    return { backendUrl: parsed.backendUrl || envUrl };
  } catch {
    return { backendUrl: envUrl };
  }
}

export function saveMLConfig(backendUrl: string): { backendUrl: string } {
  ensureDirs();
  const trimmed = backendUrl.trim().replace(/\/+$/, '');
  fs.writeFileSync(ML_CONFIG_FILE, JSON.stringify({ backendUrl: trimmed }, null, 2), 'utf-8');
  return { backendUrl: trimmed };
}

export async function fetchMLBackendStatus(audit: DatasetAuditReport): Promise<MLBackendStatus> {
  const { backendUrl } = getMLConfig();
  const localModel = getLocalTrainedModel();

  if (!backendUrl) {
    if (localModel) {
      return {
        backendUrl: '',
        connected: false,
        lastChecked: new Date().toISOString(),
        modelTrained: true,
        isPrototypeSmallDataset: localModel.isPrototypeSmallDataset,
        architecture: localModel.architecture,
        trainedClasses: localModel.trainedClasses,
        untrainedClasses: localModel.untrainedClasses,
        trainingHistory: localModel.trainingHistory,
        evaluationReport: localModel.evaluationReport,
      };
    }

    return {
      backendUrl: '',
      connected: false,
      lastChecked: new Date().toISOString(),
      modelTrained: false,
      architecture: 'MobileNetV2 (External FastAPI) / Built-in CV Feature Classifier',
      trainedClasses: audit.trainableClasses,
      untrainedClasses: audit.untrainedClasses,
      trainingHistory: null,
      evaluationReport: null,
    };
  }

  try {
    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), 4500);
    const res = await fetch(`${backendUrl}/model/metrics`, { signal: controller.signal });
    clearTimeout(timer);

    if (!res.ok) {
      throw new Error(`FastAPI returned HTTP ${res.status}`);
    }
    const data = await res.json();
    const trainedClasses: GradeLabel[] = data.class_metadata?.trained_classes ?? [];
    const untrainedClasses: GradeLabel[] =
      data.class_metadata?.untrained_classes ?? [...ALL_GRADES];

    return {
      backendUrl,
      connected: true,
      lastChecked: new Date().toISOString(),
      modelTrained: Boolean(data.model_trained),
      architecture: data.class_metadata?.architecture ?? 'MobileNetV2 (ImageNet Transfer Learning)',
      trainedClasses,
      untrainedClasses,
      trainingHistory: data.training_history ?? null,
      evaluationReport: data.evaluation_report ?? null,
    };
  } catch (err) {
    if (localModel) {
      return {
        backendUrl,
        connected: false,
        lastChecked: new Date().toISOString(),
        modelTrained: true,
        isPrototypeSmallDataset: localModel.isPrototypeSmallDataset,
        architecture: localModel.architecture,
        trainedClasses: localModel.trainedClasses,
        untrainedClasses: localModel.untrainedClasses,
        error: err instanceof Error ? err.message : 'FastAPI unreachable; using trained local classifier',
        trainingHistory: localModel.trainingHistory,
        evaluationReport: localModel.evaluationReport,
      };
    }

    return {
      backendUrl,
      connected: false,
      lastChecked: new Date().toISOString(),
      modelTrained: false,
      architecture: 'MobileNetV2 (ImageNet Transfer Learning)',
      trainedClasses: audit.trainableClasses,
      untrainedClasses: audit.untrainedClasses,
      error: err instanceof Error ? err.message : 'Connection failed',
      trainingHistory: null,
      evaluationReport: null,
    };
  }
}
