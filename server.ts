import crypto from 'crypto';
import fs from 'fs';
import path from 'path';
import dotenv from 'dotenv';
import express from 'express';
import multer from 'multer';
import { createServer as createViteServer } from 'vite';
import { analyzeArecanutPixels, createThumbnailDataUrl } from './server/cvEngine.ts';
import {
  addLabelledImagesToDataset,
  appendAnalysisHistory,
  clearAnalysisHistory,
  fetchMLBackendStatus,
  getAnalysisHistory,
  getDatasetAudit,
  getDatasetImageFilePath,
  getMLConfig,
  processUploadedZipDataset,
  relabelDatasetImage,
  resetDatasetToBaseline,
  saveMLConfig,
} from './server/datasetStore.ts';
import { getLocalTrainedModel, predictWithLocalModel, trainLocalFeatureClassifier } from './server/localTrainer.ts';
import { GRADE_DESCRIPTIONS } from './src/types/areca.ts';
import type { AnalysisHistoryEntry, DatasetCategory, GradeLabel } from './src/types/areca.ts';

dotenv.config();

const PORT = 3000;
const VALID_CATEGORIES = new Set<DatasetCategory>([
  'Grade A',
  'Grade B',
  'Grade C',
  'Rejected',
  'Unlabelled',
]);

const upload = multer({
  storage: multer.memoryStorage(),
  limits: {
    fileSize: 32 * 1024 * 1024, // Align cleanly with Cloud Run / Nginx 32 MB limit
    files: 200,
  },
});

const DOWNLOADABLE_ML_FILES = new Map<string, string>([
  ['requirements.txt', path.resolve(process.cwd(), 'ml_backend/requirements.txt')],
  ['prepare_dataset.py', path.resolve(process.cwd(), 'ml_backend/prepare_dataset.py')],
  ['train_model.py', path.resolve(process.cwd(), 'ml_backend/train_model.py')],
  ['evaluate_model.py', path.resolve(process.cwd(), 'ml_backend/evaluate_model.py')],
  ['cv_analyzer.py', path.resolve(process.cwd(), 'ml_backend/cv_analyzer.py')],
  ['main.py', path.resolve(process.cwd(), 'ml_backend/main.py')],
  [
    'ArecaGrade_Colab_Pipeline.py',
    path.resolve(process.cwd(), 'ml_backend/ArecaGrade_Colab_Pipeline.py'),
  ],
]);

function isAllowedMLBackendUrl(rawUrl: string): boolean {
  if (!rawUrl) return true; // allow clearing URL
  try {
    const parsed = new URL(rawUrl);
    if (parsed.protocol !== 'http:' && parsed.protocol !== 'https:') return false;
    const host = parsed.hostname.toLowerCase();
    // Allow local dev FastAPI or public HTTPS endpoints (e.g., Colab ngrok / Cloud Run)
    if (host === 'localhost' || host === '127.0.0.1') return true;
    if (parsed.protocol === 'https:') return true;
    return false;
  } catch {
    return false;
  }
}

async function startServer() {
  const app = express();
  app.use(express.json({ limit: '2mb' }));

  app.get('/api/overview', async (_req, res) => {
    const audit = getDatasetAudit();
    const mlStatus = await fetchMLBackendStatus(audit);
    const recentAnalyses = getAnalysisHistory();
    res.json({ audit, mlStatus, recentAnalyses });
  });

  app.get('/api/dataset', (_req, res) => {
    res.json(getDatasetAudit());
  });

  app.get('/api/dataset/image/:id', (req, res) => {
    const filePath = getDatasetImageFilePath(req.params.id);
    if (!filePath) {
      res.status(404).json({ error: 'Image not found' });
      return;
    }
    res.sendFile(filePath);
  });

  app.post('/api/dataset/upload-zip', upload.single('datasetZip'), async (req, res) => {
    try {
      if (!req.file) {
        res.status(400).json({ error: 'No ZIP file provided.' });
        return;
      }
      if (!req.file.originalname.toLowerCase().endsWith('.zip')) {
        res.status(400).json({ error: 'Uploaded file must have a .zip extension.' });
        return;
      }
      const audit = await processUploadedZipDataset(req.file.buffer);
      res.json(audit);
    } catch (err) {
      res.status(400).json({
        error: err instanceof Error ? err.message : 'Failed to process ZIP archive.',
      });
    }
  });

  app.post('/api/dataset/upload-images', upload.array('images', 200), async (req, res) => {
    try {
      const files = req.files as Express.Multer.File[] | undefined;
      if (!files || files.length === 0) {
        res.status(400).json({ error: 'No image files provided.' });
        return;
      }
      const label = (req.body.label || 'Unlabelled') as DatasetCategory;
      if (!VALID_CATEGORIES.has(label)) {
        res.status(400).json({ error: 'Invalid grade label specified.' });
        return;
      }
      const result = await addLabelledImagesToDataset(
        files.map((f) => ({ originalname: f.originalname, buffer: f.buffer })),
        label
      );
      res.json(result);
    } catch (err) {
      res.status(400).json({
        error: err instanceof Error ? err.message : 'Failed to add dataset images.',
      });
    }
  });

  app.patch('/api/dataset/label', (req, res) => {
    try {
      const { imageId, label } = req.body as { imageId?: string; label?: DatasetCategory };
      if (!imageId || !label || !VALID_CATEGORIES.has(label)) {
        res.status(400).json({ error: 'Valid imageId and grade label are required.' });
        return;
      }
      const audit = relabelDatasetImage(imageId, label);
      res.json(audit);
    } catch (err) {
      res.status(404).json({
        error: err instanceof Error ? err.message : 'Failed to update label.',
      });
    }
  });

  app.delete('/api/dataset/reset', (_req, res) => {
    const audit = resetDatasetToBaseline();
    res.json(audit);
  });

  app.post('/api/analyze', upload.single('image'), async (req, res) => {
    try {
      if (!req.file) {
        res.status(400).json({ error: 'Please upload an image file for analysis.' });
        return;
      }

      const cvAnalysis = await analyzeArecanutPixels(req.file.buffer);
      if (!cvAnalysis.readable) {
        res.status(400).json({
          error: cvAnalysis.error || 'The uploaded image appears corrupted or unreadable.',
          cvAnalysis,
        });
        return;
      }

      const thumbnailDataUrl = await createThumbnailDataUrl(req.file.buffer);
      const fallbackMessage =
        'Unable to determine quality reliably. Please upload a clearer image or obtain manual inspection.';

      // Check if an external trained FastAPI MobileNetV2 backend is configured & connected
      const { backendUrl } = getMLConfig();
      if (backendUrl) {
        try {
          const form = new FormData();
          const blob = new Blob([new Uint8Array(req.file.buffer)], {
            type: req.file.mimetype || 'image/jpeg',
          });
          form.append('file', blob, req.file.originalname || 'arecanut.jpg');

          const controller = new AbortController();
          const timer = setTimeout(() => controller.abort(), 12000);
          const mlRes = await fetch(`${backendUrl}/analyze`, {
            method: 'POST',
            body: form,
            signal: controller.signal,
          });
          clearTimeout(timer);

          if (mlRes.ok) {
            const mlData = await mlRes.json();
            const entry: AnalysisHistoryEntry = {
              id: crypto.randomUUID(),
              timestamp: new Date().toISOString(),
              filename: req.file.originalname,
              thumbnailDataUrl,
              detectedObject: mlData.detected_object ?? 'Arecanut',
              predictionStatus: mlData.prediction_status ?? 'NOT_TRAINED',
              predictedGrade: (mlData.predicted_grade as GradeLabel | null) ?? null,
              confidence: typeof mlData.confidence === 'number' ? mlData.confidence : null,
              classProbabilities: mlData.class_probabilities ?? {},
              gradeDescription: mlData.grade_description ?? null,
              recommendation:
                mlData.recommendation ??
                'Verify classification against manual grading standards.',
              message: mlData.message ?? fallbackMessage,
              inferenceSource: 'fastapi_mobilenetv2',
              cvAnalysis,
            };
            appendAnalysisHistory(entry);
            res.json(entry);
            return;
          }
        } catch {
          // Fall through cleanly to honest CV-only / NOT_TRAINED evaluation
        }
      }

      // Check built-in trained feature classifier (if user trained on their uploaded dataset)
      const localModel = getLocalTrainedModel();
      if (localModel) {
        if (!cvAnalysis.suitableForAnalysis || !cvAnalysis.containsArecanut) {
          const entry: AnalysisHistoryEntry = {
            id: crypto.randomUUID(),
            timestamp: new Date().toISOString(),
            filename: req.file.originalname,
            thumbnailDataUrl,
            detectedObject: cvAnalysis.containsArecanut
              ? 'Arecanut'
              : 'No clear arecanut detected',
            predictionStatus: 'REJECTED_PRECHECK',
            predictedGrade: null,
            confidence: null,
            classProbabilities: Object.fromEntries(
              ['Grade A', 'Grade B', 'Grade C', 'Rejected'].map((g) => [g, null])
            ),
            gradeDescription: null,
            recommendation: !cvAnalysis.containsArecanut
              ? 'Upload a close-up photograph containing a clearly visible arecanut specimen.'
              : 'Retake the photograph under even lighting with sharp focus and minimum 224x224px resolution.',
            message: fallbackMessage,
            inferenceSource: 'local_cv_classifier',
            cvAnalysis,
          };
          appendAnalysisHistory(entry);
          res.json(entry);
          return;
        }

        const pred = predictWithLocalModel(localModel, cvAnalysis);
        const recommendations: Record<GradeLabel, string> = {
          'Grade A': 'Suitable for premium packaging after standard moisture check.',
          'Grade B': 'Suitable for standard commercial sorting or medium-grade lots.',
          'Grade C': 'Segregate for lower-grade processing; do not mix with Grade A/B.',
          Rejected: 'Remove from commercial lot to prevent spoilage spread.',
        };

        const entry: AnalysisHistoryEntry = {
          id: crypto.randomUUID(),
          timestamp: new Date().toISOString(),
          filename: req.file.originalname,
          thumbnailDataUrl,
          detectedObject: 'Arecanut',
          predictionStatus: pred.meetsThreshold ? 'PREDICTED' : 'LOW_CONFIDENCE',
          predictedGrade: pred.predictedGrade,
          confidence: pred.confidence,
          classProbabilities: pred.classProbabilities,
          gradeDescription: pred.predictedGrade
            ? GRADE_DESCRIPTIONS[pred.predictedGrade]
            : null,
          recommendation: pred.predictedGrade
            ? recommendations[pred.predictedGrade]
            : 'Confidence below threshold; perform manual inspection or expand training samples.',
          message: pred.predictedGrade
            ? `Classified as ${pred.predictedGrade} (${(pred.confidence * 100).toFixed(1)}% confidence) by trained feature classifier${localModel.isPrototypeSmallDataset ? ' [Small-Dataset Prototype]' : ''}.`
            : fallbackMessage,
          inferenceSource: 'local_cv_classifier',
          cvAnalysis,
        };
        appendAnalysisHistory(entry);
        res.json(entry);
        return;
      }

      // Honest pre-screen fallback when no ML model is trained yet
      let predictionStatus: AnalysisHistoryEntry['predictionStatus'] = 'NOT_TRAINED';
      const detectedObject = cvAnalysis.containsArecanut
        ? 'Arecanut (External Surface Profile)'
        : 'No clear arecanut detected';
      let recommendation =
        'Upload at least 2 classes (2+ images minimum for prototype, 30–50+ recommended) in Dataset Management and click Train Classifier, or connect a FastAPI MobileNetV2 backend.';

      if (!cvAnalysis.suitableForAnalysis || !cvAnalysis.containsArecanut) {
        predictionStatus = 'REJECTED_PRECHECK';
        recommendation = !cvAnalysis.containsArecanut
          ? 'Upload a close-up photograph containing a clearly visible arecanut specimen.'
          : 'Retake the photograph under even lighting with sharp focus and minimum 224x224px resolution.';
      }

      const audit = getDatasetAudit();
      const classProbabilities: Record<string, number | null> = {
        'Grade A': null,
        'Grade B': null,
        'Grade C': null,
        Rejected: null,
      };
      for (const cls of audit.untrainedClasses) {
        classProbabilities[cls] = null;
      }

      const entry: AnalysisHistoryEntry = {
        id: crypto.randomUUID(),
        timestamp: new Date().toISOString(),
        filename: req.file.originalname,
        thumbnailDataUrl,
        detectedObject,
        predictionStatus,
        predictedGrade: null,
        confidence: null,
        classProbabilities,
        gradeDescription: null,
        recommendation,
        message: fallbackMessage,
        inferenceSource: 'cv_prescreen_only',
        cvAnalysis,
      };

      appendAnalysisHistory(entry);
      res.json(entry);
    } catch (err) {
      res.status(500).json({
        error: err instanceof Error ? err.message : 'Unexpected analysis error.',
      });
    }
  });

  app.get('/api/history', (_req, res) => {
    res.json(getAnalysisHistory());
  });

  app.delete('/api/history', (_req, res) => {
    clearAnalysisHistory();
    res.json({ cleared: true });
  });

  app.get('/api/ml/config', async (_req, res) => {
    const audit = getDatasetAudit();
    const mlStatus = await fetchMLBackendStatus(audit);
    res.json(mlStatus);
  });

  app.post('/api/model/train', async (_req, res) => {
    try {
      const audit = getDatasetAudit();
      await trainLocalFeatureClassifier(audit);
      const mlStatus = await fetchMLBackendStatus(audit);
      res.json(mlStatus);
    } catch (err) {
      res.status(400).json({
        error: err instanceof Error ? err.message : 'Model training failed.',
      });
    }
  });

  app.post('/api/ml/config', async (req, res) => {
    const { backendUrl } = req.body as { backendUrl?: string };
    const clean = (backendUrl ?? '').trim();
    if (!isAllowedMLBackendUrl(clean)) {
      res.status(400).json({
        error: 'Provide a valid http://localhost:<port> or https:// FastAPI backend URL.',
      });
      return;
    }
    saveMLConfig(clean);
    const audit = getDatasetAudit();
    const mlStatus = await fetchMLBackendStatus(audit);
    res.json(mlStatus);
  });

  app.get('/api/ml/download/:filename', (req, res) => {
    const target = DOWNLOADABLE_ML_FILES.get(req.params.filename);
    if (!target || !fs.existsSync(target)) {
      res.status(404).json({ error: 'File not found.' });
      return;
    }
    res.download(target, req.params.filename);
  });

  // Ensure unknown /api/* paths return JSON 404 instead of SPA HTML
  app.use('/api', (_req, res) => {
    res.status(404).json({ error: 'API endpoint not found.' });
  });

  // Ensure Multer / Express API errors always return JSON instead of HTML
  app.use(
    (
      err: unknown,
      req: express.Request,
      res: express.Response,
      next: express.NextFunction
    ) => {
      if (!req.path.startsWith('/api')) {
        next(err);
        return;
      }
      if (err instanceof multer.MulterError) {
        const status = err.code === 'LIMIT_FILE_SIZE' ? 413 : 400;
        res.status(status).json({ error: `Upload error: ${err.message}` });
        return;
      }
      const message = err instanceof Error ? err.message : 'Internal server error.';
      res.status(500).json({ error: message });
    }
  );

  if (process.env.NODE_ENV !== 'production') {
    const vite = await createViteServer({
      server: { middlewareMode: true },
      appType: 'spa',
    });
    app.use(vite.middlewares);
  } else {
    const distDir = path.resolve(process.cwd(), 'dist');
    app.use(express.static(distDir));
    app.get('*', (_req, res) => {
      res.sendFile(path.join(distDir, 'index.html'));
    });
  }

  app.listen(PORT, '0.0.0.0', () => {
    console.log(`ArecaGrade server running on http://0.0.0.0:${PORT}`);
  });
}

startServer();
