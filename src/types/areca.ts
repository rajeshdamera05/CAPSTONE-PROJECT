export type GradeLabel = 'Grade A' | 'Grade B' | 'Grade C' | 'Rejected';
export type DatasetCategory = GradeLabel | 'Unlabelled';

export const ALL_GRADES: GradeLabel[] = ['Grade A', 'Grade B', 'Grade C', 'Rejected'];

export const GRADE_DESCRIPTIONS: Record<GradeLabel, string> = {
  'Grade A':
    'Premium quality, visually sound appearance and minimal visible defects. (Provisional; subject to alignment with expert-labelled training data.)',
  'Grade B':
    'Medium quality, with some visible imperfections. (Provisional; subject to alignment with expert-labelled training data.)',
  'Grade C':
    'Lower quality, with significant visible defects. (Provisional; subject to alignment with expert-labelled training data.)',
  Rejected:
    'Clearly defective or visibly spoiled. (Provisional; subject to alignment with expert-labelled training data.)',
};

export interface DatasetImageRecord {
  id: string;
  filename: string;
  relPath: string;
  label: DatasetCategory;
  width: number;
  height: number;
  sizeBytes: number;
  sha256: string;
  dhash: string;
  uploadedAt: string;
  previewDataUrl?: string;
}

export interface CorruptedFileEntry {
  path: string;
  reason: string;
}

export interface DuplicateFileEntry {
  path: string;
  duplicateOf: string;
  type: 'exact_sha256' | 'perceptual_dhash';
}

export interface DatasetAuditReport {
  sourceMode: 'reported_baseline' | 'uploaded_archive';
  zipUploaded: boolean;
  lastUpdated: string;
  totalFilesScanned: number;
  validUniqueLabelled: number;
  unlabelledCount: number;
  unlabelledFiles: string[];
  corruptedCount: number;
  corruptedFiles: CorruptedFileEntry[];
  duplicateCount: number;
  duplicateFiles: DuplicateFileEntry[];
  classCounts: Record<GradeLabel, number>;
  imbalanceRatio: number | null;
  minSamplesPerClassRequired: number;
  recommendedSamplesPerClass: number;
  trainableClasses: GradeLabel[];
  untrainedClasses: GradeLabel[];
  canTrainModel: boolean;
  limitations: string[];
  images: DatasetImageRecord[];
}

export interface SuitabilityMetrics {
  blurLaplacianVariance: number;
  blurPassed: boolean;
  meanBrightness: number;
  brightnessPassed: boolean;
  contrastStd: number;
  resolutionPassed: boolean;
}

export interface PhysicalMetrics {
  foregroundCoveragePct: number;
  circularity: number;
  aspectRatio: number;
  healthyBrownSurfacePct: number;
  darkSpotsBruisingPct: number;
  paleDiscolorationPct: number;
  moldHuePct: number;
  surfaceCrackDensityPct: number;
}

export interface CVAnalysisResult {
  readable: boolean;
  dimensions: { width: number; height: number };
  suitableForAnalysis: boolean;
  containsArecanut: boolean;
  suitabilityMetrics: SuitabilityMetrics;
  physicalMetrics: PhysicalMetrics;
  provisionalSurfaceTier?: GradeLabel | null;
  provisionalSurfaceSummary?: string;
  observations: string[];
  error?: string;
}

export type PredictionStatus =
  | 'PREDICTED'
  | 'NOT_TRAINED'
  | 'LOW_CONFIDENCE'
  | 'REJECTED_PRECHECK';

export interface AnalysisHistoryEntry {
  id: string;
  timestamp: string;
  filename: string;
  thumbnailDataUrl: string;
  detectedObject: string;
  predictionStatus: PredictionStatus;
  predictedGrade: GradeLabel | null;
  confidence: number | null;
  classProbabilities: Record<string, number | null>;
  gradeDescription: string | null;
  recommendation: string;
  message: string;
  inferenceSource: 'fastapi_mobilenetv2' | 'local_cv_classifier' | 'cv_prescreen_only';
  cvAnalysis: CVAnalysisResult;
}

export interface TrainingHistory {
  loss: number[];
  val_loss: number[];
  accuracy: number[];
  val_accuracy: number[];
  phase1_epochs?: number;
  total_epochs?: number;
}

export interface PerClassMetric {
  grade: GradeLabel;
  status: 'TRAINED' | 'NOT TRAINED';
  precision: number | null;
  recall: number | null;
  f1_score: number | null;
  support: number;
}

export interface EvaluationReport {
  evaluation_split: string;
  test_sample_count: number;
  test_accuracy: number;
  macro_precision: number;
  macro_recall: number;
  macro_f1: number;
  weighted_precision: number;
  weighted_recall: number;
  weighted_f1: number;
  confusion_matrix: {
    labels: GradeLabel[];
    matrix: number[][];
  };
  per_class: PerClassMetric[];
}

export interface MLBackendStatus {
  backendUrl: string;
  connected: boolean;
  lastChecked: string | null;
  modelTrained: boolean;
  isPrototypeSmallDataset?: boolean;
  architecture: string;
  trainedClasses: GradeLabel[];
  untrainedClasses: GradeLabel[];
  error?: string;
  trainingHistory: TrainingHistory | null;
  evaluationReport: EvaluationReport | null;
}

export interface OverviewResponse {
  audit: DatasetAuditReport;
  mlStatus: MLBackendStatus;
  recentAnalyses: AnalysisHistoryEntry[];
}
