import {
  browserAnalyzeImage,
  browserRelabelImage,
  browserResetDataset,
  browserSetMLConfig,
  browserTrainModel,
  browserUploadImages,
  browserUploadZip,
  getBrowserOverview,
} from './browserEngine';
import type {
  AnalysisHistoryEntry,
  CorruptedFileEntry,
  DatasetAuditReport,
  DatasetCategory,
  DuplicateFileEntry,
  MLBackendStatus,
  OverviewResponse,
} from '../types/areca';

class StaticSpaHtmlFallbackError extends Error {
  constructor() {
    super('STATIC_SPA_HTML_FALLBACK');
  }
}

async function fetchApiJson<T>(input: RequestInfo | URL, init?: RequestInit): Promise<T> {
  const res = await fetch(input, init);
  const text = await res.text();
  const contentType = res.headers.get('content-type') || '';

  if (contentType.includes('application/json')) {
    const parsed = JSON.parse(text) as T & { error?: string };
    if (!res.ok) {
      throw new Error(parsed.error || `Request failed with status ${res.status}`);
    }
    return parsed;
  }

  // If proxy/static hosting returned HTML (e.g. Shared App URL serving dist/index.html)
  if (contentType.includes('text/html') || text.trimStart().startsWith('<')) {
    throw new StaticSpaHtmlFallbackError();
  }

  if (res.status === 413) {
    throw new Error('Upload exceeds the 32 MB server request limit.');
  }

  try {
    const parsed = JSON.parse(text) as T & { error?: string };
    if (!res.ok) {
      throw new Error(parsed.error || `Request failed with status ${res.status}`);
    }
    return parsed;
  } catch (err) {
    if (err instanceof Error && !err.message.includes('JSON')) {
      throw err;
    }
    throw new StaticSpaHtmlFallbackError();
  }
}

export async function apiGetOverview(): Promise<OverviewResponse> {
  try {
    return await fetchApiJson<OverviewResponse>('/api/overview');
  } catch (err) {
    if (err instanceof StaticSpaHtmlFallbackError) {
      return getBrowserOverview();
    }
    throw err;
  }
}

export async function apiAnalyzeImage(file: File): Promise<AnalysisHistoryEntry> {
  try {
    const formData = new FormData();
    formData.append('image', file);
    return await fetchApiJson<AnalysisHistoryEntry>('/api/analyze', {
      method: 'POST',
      body: formData,
    });
  } catch (err) {
    if (err instanceof StaticSpaHtmlFallbackError) {
      return browserAnalyzeImage(file);
    }
    throw err;
  }
}

export async function apiUploadZip(file: File): Promise<DatasetAuditReport> {
  try {
    const form = new FormData();
    form.append('datasetZip', file);
    return await fetchApiJson<DatasetAuditReport>('/api/dataset/upload-zip', {
      method: 'POST',
      body: form,
    });
  } catch (err) {
    if (err instanceof StaticSpaHtmlFallbackError) {
      return browserUploadZip(file);
    }
    throw err;
  }
}

export async function apiUploadImages(
  files: File[],
  label: DatasetCategory
): Promise<{
  audit: DatasetAuditReport;
  addedCount: number;
  skippedDuplicates: DuplicateFileEntry[];
  skippedCorrupted: CorruptedFileEntry[];
}> {
  try {
    const batchSize = 15;
    let latestAudit: DatasetAuditReport | null = null;
    let addedCount = 0;
    const skippedDuplicates: DuplicateFileEntry[] = [];
    const skippedCorrupted: CorruptedFileEntry[] = [];

    for (let i = 0; i < files.length; i += batchSize) {
      const chunk = files.slice(i, i + batchSize);
      const form = new FormData();
      form.append('label', label);
      chunk.forEach((f) => form.append('images', f));
      const res = await fetchApiJson<{
        audit: DatasetAuditReport;
        addedCount: number;
        skippedDuplicates: DuplicateFileEntry[];
        skippedCorrupted: CorruptedFileEntry[];
      }>('/api/dataset/upload-images', {
        method: 'POST',
        body: form,
      });
      latestAudit = res.audit;
      addedCount += res.addedCount;
      skippedDuplicates.push(...res.skippedDuplicates);
      skippedCorrupted.push(...res.skippedCorrupted);
    }

    return {
      audit: latestAudit!,
      addedCount,
      skippedDuplicates,
      skippedCorrupted,
    };
  } catch (err) {
    if (err instanceof StaticSpaHtmlFallbackError) {
      return browserUploadImages(files, label);
    }
    throw err;
  }
}

export async function apiRelabelImage(
  imageId: string,
  label: DatasetCategory
): Promise<DatasetAuditReport> {
  try {
    return await fetchApiJson<DatasetAuditReport>('/api/dataset/label', {
      method: 'PATCH',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ imageId, label }),
    });
  } catch (err) {
    if (err instanceof StaticSpaHtmlFallbackError) {
      return browserRelabelImage(imageId, label);
    }
    throw err;
  }
}

export async function apiResetDataset(): Promise<DatasetAuditReport> {
  try {
    return await fetchApiJson<DatasetAuditReport>('/api/dataset/reset', {
      method: 'DELETE',
    });
  } catch (err) {
    if (err instanceof StaticSpaHtmlFallbackError) {
      return browserResetDataset();
    }
    throw err;
  }
}

export async function apiTrainModel(): Promise<MLBackendStatus> {
  try {
    return await fetchApiJson<MLBackendStatus>('/api/model/train', {
      method: 'POST',
    });
  } catch (err) {
    if (err instanceof StaticSpaHtmlFallbackError) {
      return browserTrainModel();
    }
    throw err;
  }
}

export async function apiSetMLConfig(backendUrl: string): Promise<MLBackendStatus> {
  try {
    return await fetchApiJson<MLBackendStatus>('/api/ml/config', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ backendUrl }),
    });
  } catch (err) {
    if (err instanceof StaticSpaHtmlFallbackError) {
      return browserSetMLConfig(backendUrl);
    }
    throw err;
  }
}
