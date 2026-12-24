import { useRef, useState, type ChangeEvent } from 'react';
import {
  AlertCircle,
  CheckCircle2,
  Eye,
  FileCheck2,
  Loader2,
  RotateCcw,
  ShieldAlert,
  Upload,
} from 'lucide-react';
import { apiAnalyzeImage } from '../lib/clientService';
import type { AnalysisHistoryEntry } from '../types/areca';
import { ALL_GRADES } from '../types/areca';

interface AnalyzeViewProps {
  selectedResult: AnalysisHistoryEntry | null;
  onAnalysisComplete: (entry: AnalysisHistoryEntry) => void;
  modelTrained: boolean;
}

export function AnalyzeView({
  selectedResult,
  onAnalysisComplete,
  modelTrained,
}: AnalyzeViewProps) {
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [previewUrl, setPreviewUrl] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<AnalysisHistoryEntry | null>(selectedResult);

  const activeResult = result ?? selectedResult;

  const handleFileChange = (e: ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    if (file.size > 30 * 1024 * 1024) {
      setError('Image exceeds 30 MB limit. Please upload a smaller image.');
      return;
    }
    setError(null);
    setSelectedFile(file);
    const reader = new FileReader();
    reader.onload = () => setPreviewUrl(typeof reader.result === 'string' ? reader.result : null);
    reader.readAsDataURL(file);
  };

  const handleAnalyze = async () => {
    if (!selectedFile) return;
    setLoading(true);
    setError(null);
    try {
      const data = await apiAnalyzeImage(selectedFile);
      setResult(data);
      onAnalysisComplete(data);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Unable to analyze uploaded image.');
    } finally {
      setLoading(false);
    }
  };

  const handleReset = () => {
    setSelectedFile(null);
    setPreviewUrl(null);
    setResult(null);
    setError(null);
    if (fileInputRef.current) fileInputRef.current.value = '';
  };

  return (
    <div className="space-y-8">
      {/* Upload & Preview Panel */}
      <section className="bg-white border border-[#DDE5DE] rounded-xl p-6">
        <div className="flex flex-wrap items-start justify-between gap-4">
          <div>
            <h2 className="text-lg font-semibold text-[#111C14]">
              Upload Arecanut Photograph for Inspection
            </h2>
            <p className="mt-1 text-xs text-[#55695A]">
              Runs OpenCV/pixel suitability checks (blur, exposure, arecanut presence, surface spotting) followed by MobileNetV2 classification when trained.
            </p>
          </div>
          <span className="text-xs font-medium text-[#475A4C] font-mono-tabular">
            Classifier: {modelTrained ? 'FastAPI MobileNetV2 Ready' : 'NOT TRAINED (CV Pre-Screen Active)'}
          </span>
        </div>

        <div className="mt-6 grid grid-cols-1 lg:grid-cols-12 gap-6 items-stretch">
          <div className="lg:col-span-6 flex flex-col justify-between">
            <label
              htmlFor="areca-upload-input"
              className="flex-1 min-h-[220px] rounded-xl border-2 border-dashed border-[#BFD0C1] bg-[#F6F9F6] hover:bg-[#EFF5EF] transition-colors flex flex-col items-center justify-center p-6 text-center cursor-pointer"
            >
              <Upload className="w-8 h-8 text-[#14532D]" />
              <p className="mt-3 text-sm font-semibold text-[#111C14]">
                {selectedFile ? selectedFile.name : 'Choose an arecanut image (JPG, PNG, WEBP)'}
              </p>
              <p className="mt-1 text-xs text-[#55695A]">
                Use sharp, evenly lit close-ups of a single specimen for reliable surface inspection
              </p>
              <input
                ref={fileInputRef}
                id="areca-upload-input"
                type="file"
                accept="image/jpeg,image/png,image/webp,image/bmp"
                onChange={handleFileChange}
                className="sr-only"
              />
            </label>

            <div className="mt-4 flex flex-wrap items-center gap-3">
              <button
                type="button"
                disabled={!selectedFile || loading}
                onClick={handleAnalyze}
                className="px-5 py-2.5 rounded-lg bg-[#14532D] hover:bg-[#166534] disabled:opacity-50 text-white text-sm font-medium inline-flex items-center gap-2 transition-colors cursor-pointer whitespace-nowrap"
              >
                {loading ? (
                  <>
                    <Loader2 className="w-4 h-4 animate-spin" />
                    <span>Analyzing Specimen...</span>
                  </>
                ) : (
                  <>
                    <Eye className="w-4 h-4" />
                    <span>Analyze Image</span>
                  </>
                )}
              </button>

              {(selectedFile || activeResult) && (
                <button
                  type="button"
                  onClick={handleReset}
                  className="px-4 py-2.5 rounded-lg border border-[#CBD7CC] hover:bg-[#F2F6F2] text-sm font-medium text-[#111C14] inline-flex items-center gap-2 transition-colors cursor-pointer whitespace-nowrap"
                >
                  <RotateCcw className="w-4 h-4" />
                  <span>Clear</span>
                </button>
              )}
            </div>

            {error && (
              <div className="mt-4 p-3.5 rounded-lg bg-[#FEF2F2] border border-[#FECACA] text-xs text-[#991B1B] flex items-start gap-2">
                <AlertCircle className="w-4 h-4 shrink-0 mt-0.5" />
                <span>{error}</span>
              </div>
            )}
          </div>

          <div className="lg:col-span-6 rounded-xl border border-[#DDE5DE] bg-[#F8FAF8] min-h-[260px] flex items-center justify-center overflow-hidden p-4">
            {previewUrl || activeResult?.thumbnailDataUrl ? (
              <img
                src={previewUrl ?? activeResult?.thumbnailDataUrl}
                alt="Arecanut specimen preview"
                referrerPolicy="no-referrer"
                className="max-h-72 w-auto rounded-lg object-contain border border-[#DDE5DE]"
              />
            ) : (
              <div className="text-center px-6">
                <p className="text-sm font-medium text-[#36493B]">Image Preview</p>
                <p className="mt-1 text-xs text-[#55695A]">
                  Selected image preview will appear here prior to analysis.
                </p>
              </div>
            )}
          </div>
        </div>
      </section>

      {/* Final Analysis Result Report */}
      {activeResult && (
        <section className="bg-white border border-[#DDE5DE] rounded-xl p-6 space-y-6">
          <div className="flex flex-wrap items-start justify-between gap-4 pb-5 border-b border-[#E6ECE6]">
            <div>
              <p className="text-xs font-medium text-[#55695A]">
                Inspection Report · {activeResult.filename} ·{' '}
                {new Date(activeResult.timestamp).toLocaleString()}
              </p>
              <h2 className="mt-1 text-xl font-bold text-[#111C14]">
                {activeResult.predictedGrade
                  ? `Predicted Quality: ${activeResult.predictedGrade}`
                  : activeResult.cvAnalysis.provisionalSurfaceTier
                  ? `CV Surface Assessment: ${activeResult.cvAnalysis.provisionalSurfaceTier} (Provisional — Model Not Trained)`
                  : 'Quality Grade Undetermined (Manual Inspection Required)'}
              </h2>
            </div>

            <div className="text-right">
              <div className="text-xs text-[#55695A]">Model Confidence</div>
              <div className="text-lg font-bold font-mono-tabular text-[#111C14]">
                {activeResult.confidence !== null
                  ? `${(activeResult.confidence * 100).toFixed(1)}%`
                  : 'N/A — NOT TRAINED'}
              </div>
            </div>
          </div>

          {/* Honest Decision Banner */}
          <div
            className={`p-4 rounded-xl border flex items-start gap-3 text-sm ${
              activeResult.predictedGrade
                ? 'bg-[#F0FDF4] border-[#BBF7D0] text-[#14532D]'
                : 'bg-[#FFFBEB] border-[#FDE68A] text-[#92400E]'
            }`}
          >
            {activeResult.predictedGrade ? (
              <CheckCircle2 className="w-5 h-5 shrink-0 mt-0.5" />
            ) : (
              <ShieldAlert className="w-5 h-5 shrink-0 mt-0.5" />
            )}
            <div className="space-y-1.5">
              <p className="font-semibold">{activeResult.message}</p>
              {!activeResult.predictedGrade && activeResult.cvAnalysis.provisionalSurfaceSummary && (
                <p className="text-xs font-medium text-[#111C14]">
                  {activeResult.cvAnalysis.provisionalSurfaceSummary}
                </p>
              )}
              {activeResult.gradeDescription && (
                <p className="text-xs opacity-90">{activeResult.gradeDescription}</p>
              )}
              <p className="text-xs">
                <span className="font-semibold">Recommendation:</span>{' '}
                {activeResult.recommendation}
              </p>
            </div>
          </div>

          {/* Summary Grid: Object, Suitability, Class Probabilities */}
          <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
            <div className="p-4 rounded-xl bg-[#F8FAF8] border border-[#E6ECE6] space-y-3">
              <h3 className="text-sm font-semibold text-[#111C14] flex items-center gap-2">
                <FileCheck2 className="w-4 h-4 text-[#14532D]" />
                <span>Detection &amp; Image Suitability</span>
              </h3>
              <dl className="space-y-2 text-xs">
                <div className="flex justify-between gap-2">
                  <dt className="text-[#55695A]">Detected Object</dt>
                  <dd className="font-medium text-[#111C14] text-right">
                    {activeResult.detectedObject}
                  </dd>
                </div>
                <div className="flex justify-between gap-2">
                  <dt className="text-[#55695A]">Dimensions</dt>
                  <dd className="font-mono-tabular text-[#111C14]">
                    {activeResult.cvAnalysis.dimensions.width}&times;
                    {activeResult.cvAnalysis.dimensions.height}px
                  </dd>
                </div>
                <div className="flex justify-between gap-2">
                  <dt className="text-[#55695A]">Sharpness (Laplacian)</dt>
                  <dd className="font-mono-tabular text-[#111C14]">
                    {activeResult.cvAnalysis.suitabilityMetrics.blurLaplacianVariance.toFixed(1)} (
                    {activeResult.cvAnalysis.suitabilityMetrics.blurPassed ? 'Pass' : 'Blurry'})
                  </dd>
                </div>
                <div className="flex justify-between gap-2">
                  <dt className="text-[#55695A]">Mean Brightness</dt>
                  <dd className="font-mono-tabular text-[#111C14]">
                    {activeResult.cvAnalysis.suitabilityMetrics.meanBrightness.toFixed(1)}/255 (
                    {activeResult.cvAnalysis.suitabilityMetrics.brightnessPassed ? 'Pass' : 'Flagged'})
                  </dd>
                </div>
                <div className="flex justify-between gap-2">
                  <dt className="text-[#55695A]">Suitable for Analysis</dt>
                  <dd
                    className={`font-semibold ${
                      activeResult.cvAnalysis.suitableForAnalysis
                        ? 'text-[#14532D]'
                        : 'text-[#DC2626]'
                    }`}
                  >
                    {activeResult.cvAnalysis.suitableForAnalysis ? 'Yes' : 'No'}
                  </dd>
                </div>
              </dl>
            </div>

            <div className="p-4 rounded-xl bg-[#F8FAF8] border border-[#E6ECE6] space-y-3">
              <h3 className="text-sm font-semibold text-[#111C14]">
                Visible Physical Characteristics
              </h3>
              <dl className="space-y-2 text-xs">
                <div className="flex justify-between gap-2">
                  <dt className="text-[#55695A]">Healthy Brown / Russet</dt>
                  <dd className="font-mono-tabular font-medium text-[#111C14]">
                    {activeResult.cvAnalysis.physicalMetrics.healthyBrownSurfacePct}%
                  </dd>
                </div>
                <div className="flex justify-between gap-2">
                  <dt className="text-[#55695A]">Dark Spots / Bruising</dt>
                  <dd className="font-mono-tabular font-medium text-[#111C14]">
                    {activeResult.cvAnalysis.physicalMetrics.darkSpotsBruisingPct}%
                  </dd>
                </div>
                <div className="flex justify-between gap-2">
                  <dt className="text-[#55695A]">Pale Discoloration</dt>
                  <dd className="font-mono-tabular font-medium text-[#111C14]">
                    {activeResult.cvAnalysis.physicalMetrics.paleDiscolorationPct}%
                  </dd>
                </div>
                <div className="flex justify-between gap-2">
                  <dt className="text-[#55695A]">Mold / Fungal Hue</dt>
                  <dd className="font-mono-tabular font-medium text-[#111C14]">
                    {activeResult.cvAnalysis.physicalMetrics.moldHuePct}%
                  </dd>
                </div>
                <div className="flex justify-between gap-2">
                  <dt className="text-[#55695A]">Surface Crack Density</dt>
                  <dd className="font-mono-tabular font-medium text-[#111C14]">
                    {activeResult.cvAnalysis.physicalMetrics.surfaceCrackDensityPct}%
                  </dd>
                </div>
                <div className="flex justify-between gap-2">
                  <dt className="text-[#55695A]">Shape Circularity</dt>
                  <dd className="font-mono-tabular font-medium text-[#111C14]">
                    {activeResult.cvAnalysis.physicalMetrics.circularity.toFixed(2)} (AR{' '}
                    {activeResult.cvAnalysis.physicalMetrics.aspectRatio.toFixed(2)})
                  </dd>
                </div>
              </dl>
            </div>

            <div className="p-4 rounded-xl bg-[#F8FAF8] border border-[#E6ECE6] space-y-3">
              <h3 className="text-sm font-semibold text-[#111C14]">
                Per-Grade Model Probabilities
              </h3>
              <div className="space-y-2.5 text-xs">
                {ALL_GRADES.map((grade) => {
                  const prob = activeResult.classProbabilities?.[grade];
                  return (
                    <div key={grade} className="space-y-1">
                      <div className="flex justify-between">
                        <span className="font-medium text-[#111C14]">{grade}</span>
                        <span className="font-mono-tabular text-[#475A4C]">
                          {typeof prob === 'number' ? `${(prob * 100).toFixed(1)}%` : 'NOT TRAINED'}
                        </span>
                      </div>
                      <div className="h-2 rounded bg-[#E6ECE6] overflow-hidden">
                        <div
                          className="h-full bg-[#14532D]"
                          style={{
                            width: typeof prob === 'number' ? `${prob * 100}%` : '0%',
                          }}
                        />
                      </div>
                    </div>
                  );
                })}
              </div>
              <p className="text-[11px] text-[#55695A] pt-1">
                Source:{' '}
                {activeResult.inferenceSource === 'fastapi_mobilenetv2'
                  ? 'Trained MobileNetV2 (FastAPI)'
                  : 'Pixel CV Pre-Screening Only'}
              </p>
            </div>
          </div>

          {/* Visible Defect & Scope Observations */}
          <div className="pt-2">
            <h3 className="text-sm font-semibold text-[#111C14]">
              Visible Defect Observations &amp; Inspection Notes
            </h3>
            <ul className="mt-3 space-y-2 text-xs text-[#36493B]">
              {activeResult.cvAnalysis.observations.map((obs, idx) => (
                <li key={idx} className="flex items-start gap-2">
                  <span className="mt-1.5 w-1.5 h-1.5 rounded-full bg-[#14532D] shrink-0" />
                  <span className="leading-relaxed">{obs}</span>
                </li>
              ))}
            </ul>
          </div>
        </section>
      )}
    </div>
  );
}
