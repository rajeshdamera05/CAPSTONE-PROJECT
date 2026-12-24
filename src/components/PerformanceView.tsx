import { useState, type FormEvent } from 'react';
import { CheckCircle2, Download, Link2, Loader2, ServerOff } from 'lucide-react';
import { ConfusionMatrixGrid, MetricLineChart } from './Charts';
import { apiSetMLConfig, apiTrainModel } from '../lib/clientService';
import type { MLBackendStatus } from '../types/areca';
import { ALL_GRADES } from '../types/areca';

interface PerformanceViewProps {
  mlStatus: MLBackendStatus;
  onMLStatusUpdated: (next: MLBackendStatus) => void;
}

const ML_DOWNLOAD_FILES = [
  { name: 'ArecaGrade_Colab_Pipeline.py', desc: 'End-to-end Google Colab training & evaluation script' },
  { name: 'prepare_dataset.py', desc: 'ZIP audit, duplicate/corrupt checks, leakage-free splitting' },
  { name: 'train_model.py', desc: 'MobileNetV2 transfer learning with class weights' },
  { name: 'evaluate_model.py', desc: 'Held-out test set confusion matrix, precision, recall, F1' },
  { name: 'cv_analyzer.py', desc: 'OpenCV suitability & visible defect feature extractor' },
  { name: 'main.py', desc: 'FastAPI inference and dataset endpoint server' },
  { name: 'requirements.txt', desc: 'Python TensorFlow, OpenCV, FastAPI dependencies' },
];

export function PerformanceView({ mlStatus, onMLStatusUpdated }: PerformanceViewProps) {
  const [backendUrl, setBackendUrl] = useState(mlStatus.backendUrl);
  const [connecting, setConnecting] = useState(false);
  const [trainingLocal, setTrainingLocal] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const handleTrainLocal = async () => {
    setTrainingLocal(true);
    setError(null);
    try {
      const data = await apiTrainModel();
      onMLStatusUpdated(data);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Local classifier training failed.');
    } finally {
      setTrainingLocal(false);
    }
  };

  const handleConnect = async (e: FormEvent) => {
    e.preventDefault();
    setConnecting(true);
    setError(null);
    try {
      const data = await apiSetMLConfig(backendUrl);
      onMLStatusUpdated(data);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Unable to connect to FastAPI backend.');
    } finally {
      setConnecting(false);
    }
  };

  const history = mlStatus.trainingHistory;
  const evalReport = mlStatus.evaluationReport;

  return (
    <div className="space-y-8">
      {/* Model Status & FastAPI Connection */}
      <section className="grid grid-cols-1 lg:grid-cols-12 gap-6">
        <div className="lg:col-span-5 bg-white border border-[#DDE5DE] rounded-xl p-6 space-y-4">
          <div className="flex items-center justify-between gap-3">
            <h2 className="text-lg font-semibold text-[#111C14]">Model Status</h2>
            <span
              className={`text-xs font-mono-tabular font-semibold ${
                mlStatus.modelTrained ? 'text-[#14532D]' : 'text-[#B45309]'
              }`}
            >
              {mlStatus.modelTrained
                ? mlStatus.isPrototypeSmallDataset
                  ? 'TRAINED (PROTOTYPE)'
                  : 'TRAINED & ACTIVE'
                : 'NOT TRAINED'}
            </span>
          </div>

          <dl className="space-y-2.5 text-xs border-t border-[#E6ECE6] pt-4">
            <div className="flex justify-between gap-2">
              <dt className="text-[#55695A]">Architecture</dt>
              <dd className="font-medium text-[#111C14] text-right">{mlStatus.architecture}</dd>
            </div>
            <div className="flex justify-between gap-2">
              <dt className="text-[#55695A]">Trained Classes</dt>
              <dd className="font-mono-tabular text-[#14532D] text-right">
                {mlStatus.trainedClasses.length > 0 ? mlStatus.trainedClasses.join(', ') : 'None'}
              </dd>
            </div>
            <div className="flex justify-between gap-2">
              <dt className="text-[#55695A]">Untrained Classes</dt>
              <dd className="font-mono-tabular text-[#B45309] text-right">
                {mlStatus.untrainedClasses.length > 0 ? mlStatus.untrainedClasses.join(', ') : 'None'}
              </dd>
            </div>
            <div className="flex justify-between gap-2">
              <dt className="text-[#55695A]">Evaluation Policy</dt>
              <dd className="text-[#111C14] text-right">Held-out test split only</dd>
            </div>
          </dl>

          <div className="pt-2">
            <button
              type="button"
              disabled={trainingLocal}
              onClick={handleTrainLocal}
              className="w-full px-4 py-2 rounded-lg border border-[#14532D] text-[#14532D] hover:bg-[#EFF5EF] text-xs font-medium inline-flex items-center justify-center gap-2 cursor-pointer"
            >
              {trainingLocal ? (
                <>
                  <Loader2 className="w-3.5 h-3.5 animate-spin" />
                  <span>Training on Uploaded Dataset...</span>
                </>
              ) : (
                <span>Train Built-in CV Classifier on Uploaded Dataset</span>
              )}
            </button>
          </div>
        </div>

        <div className="lg:col-span-7 bg-white border border-[#DDE5DE] rounded-xl p-6 space-y-4">
          <div className="flex items-center justify-between gap-3">
            <div className="flex items-center gap-2">
              <Link2 className="w-4 h-4 text-[#14532D]" />
              <h2 className="text-lg font-semibold text-[#111C14]">
                Python FastAPI ML Backend Integration
              </h2>
            </div>
            <span className="text-xs font-medium inline-flex items-center gap-1.5 text-[#36493B]">
              {mlStatus.connected ? (
                <>
                  <CheckCircle2 className="w-3.5 h-3.5 text-[#14532D]" />
                  <span>Connected</span>
                </>
              ) : (
                <>
                  <ServerOff className="w-3.5 h-3.5 text-[#55695A]" />
                  <span>Not Connected</span>
                </>
              )}
            </span>
          </div>

          <p className="text-xs text-[#475A4C] leading-relaxed">
            Connect your running Python FastAPI + TensorFlow/Keras server (local <code className="font-mono-tabular bg-[#F2F6F2] px-1 py-0.5 rounded">http://localhost:8000</code> or an HTTPS tunnel from Google Colab) to stream real MobileNetV2 predictions, loss/accuracy curves, and test evaluation metrics.
          </p>

          <form onSubmit={handleConnect} className="flex flex-col sm:flex-row gap-3">
            <input
              type="url"
              value={backendUrl}
              onChange={(e) => setBackendUrl(e.target.value)}
              placeholder="http://localhost:8000 or https://your-fastapi-url"
              className="flex-1 px-3.5 py-2 rounded-lg border border-[#CBD7CC] text-xs sm:text-sm text-[#111C14] focus:outline-none focus:ring-2 focus:ring-[#14532D]"
            />
            <button
              type="submit"
              disabled={connecting}
              className="px-4 py-2 rounded-lg bg-[#14532D] hover:bg-[#166534] text-white text-xs sm:text-sm font-medium inline-flex items-center justify-center gap-2 whitespace-nowrap cursor-pointer"
            >
              {connecting ? (
                <>
                  <Loader2 className="w-4 h-4 animate-spin" />
                  <span>Testing...</span>
                </>
              ) : (
                <span>Connect &amp; Sync</span>
              )}
            </button>
          </form>

          {(error || mlStatus.error) && (
            <p className="text-xs text-[#991B1B]">
              {error ?? `Backend check: ${mlStatus.error}`}
            </p>
          )}
        </div>
      </section>

      {/* Training & Validation Graphs */}
      <section className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <MetricLineChart
          title="Training & Validation Loss"
          trainSeries={history?.loss ?? []}
          valSeries={history?.val_loss ?? []}
          trainLabel="Training Loss"
          valLabel="Validation Loss"
        />
        <MetricLineChart
          title="Training & Validation Accuracy"
          trainSeries={history?.accuracy ?? []}
          valSeries={history?.val_accuracy ?? []}
          trainLabel="Training Accuracy"
          valLabel="Validation Accuracy"
          yDomain={[0, 1]}
          formatY={(v) => `${(v * 100).toFixed(0)}%`}
        />
      </section>

      {/* Confusion Matrix & Per-Class Precision/Recall/F1 */}
      <section className="grid grid-cols-1 lg:grid-cols-12 gap-6">
        <div className="lg:col-span-5 bg-white border border-[#DDE5DE] rounded-xl p-6 space-y-4">
          <div>
            <h2 className="text-lg font-semibold text-[#111C14]">Confusion Matrix</h2>
            <p className="text-xs text-[#55695A] mt-0.5">
              Evaluated strictly on the held-out unseen test split.
            </p>
          </div>
          <ConfusionMatrixGrid
            labels={evalReport?.confusion_matrix.labels ?? []}
            matrix={evalReport?.confusion_matrix.matrix ?? []}
          />
        </div>

        <div className="lg:col-span-7 bg-white border border-[#DDE5DE] rounded-xl p-6 space-y-4">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <div>
              <h2 className="text-lg font-semibold text-[#111C14]">
                Per-Class Precision, Recall &amp; F1-Score
              </h2>
              <p className="text-xs text-[#55695A] mt-0.5">
                Untrained classes remain explicitly marked NOT TRAINED.
              </p>
            </div>
            {evalReport && (
              <span className="text-xs font-mono-tabular text-[#14532D] font-semibold">
                Macro F1: {(evalReport.macro_f1 * 100).toFixed(1)}%
              </span>
            )}
          </div>

          <div className="overflow-x-auto">
            <table className="w-full text-left border-collapse text-xs sm:text-sm">
              <thead>
                <tr className="border-b border-[#DDE5DE] text-xs text-[#55695A]">
                  <th className="py-2.5 pr-4 font-medium">Grade Class</th>
                  <th className="py-2.5 px-3 font-medium">Status</th>
                  <th className="py-2.5 px-3 font-medium text-right">Precision</th>
                  <th className="py-2.5 px-3 font-medium text-right">Recall</th>
                  <th className="py-2.5 px-3 font-medium text-right">F1-Score</th>
                  <th className="py-2.5 pl-3 font-medium text-right">Test Support</th>
                </tr>
              </thead>
              <tbody>
                {(evalReport?.per_class ??
                  ALL_GRADES.map((g) => ({
                    grade: g,
                    status: 'NOT TRAINED' as const,
                    precision: null,
                    recall: null,
                    f1_score: null,
                    support: 0,
                  }))).map((row) => (
                  <tr key={row.grade} className="border-b border-[#EDF2ED] last:border-b-0">
                    <td className="py-2.5 pr-4 font-semibold text-[#111C14]">{row.grade}</td>
                    <td className="py-2.5 px-3">
                      <span
                        className={`text-xs font-mono-tabular font-semibold ${
                          row.status === 'TRAINED' ? 'text-[#14532D]' : 'text-[#B45309]'
                        }`}
                      >
                        {row.status}
                      </span>
                    </td>
                    <td className="py-2.5 px-3 text-right font-mono-tabular text-[#36493B]">
                      {row.precision !== null ? `${(row.precision * 100).toFixed(1)}%` : '—'}
                    </td>
                    <td className="py-2.5 px-3 text-right font-mono-tabular text-[#36493B]">
                      {row.recall !== null ? `${(row.recall * 100).toFixed(1)}%` : '—'}
                    </td>
                    <td className="py-2.5 px-3 text-right font-mono-tabular text-[#36493B]">
                      {row.f1_score !== null ? `${(row.f1_score * 100).toFixed(1)}%` : '—'}
                    </td>
                    <td className="py-2.5 pl-3 text-right font-mono-tabular text-[#36493B]">
                      {row.support}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      </section>

      {/* Downloadable Python & Google Colab ML Pipeline */}
      <section className="bg-white border border-[#DDE5DE] rounded-xl p-6 space-y-4">
        <div>
          <h2 className="text-lg font-semibold text-[#111C14]">
            Google Colab &amp; FastAPI Python Pipeline Files
          </h2>
          <p className="text-xs text-[#55695A] mt-0.5">
            Download the complete TensorFlow/Keras MobileNetV2, OpenCV, and FastAPI backend source scripts.
          </p>
        </div>

        <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-3">
          {ML_DOWNLOAD_FILES.map((file) => (
            <a
              key={file.name}
              href={`/api/ml/download/${encodeURIComponent(file.name)}`}
              download={file.name}
              className="p-4 rounded-lg border border-[#DDE5DE] hover:border-[#14532D] hover:bg-[#F6F9F6] transition-colors flex items-start justify-between gap-3"
            >
              <div className="min-w-0">
                <p className="text-xs font-mono-tabular font-semibold text-[#111C14] truncate">
                  {file.name}
                </p>
                <p className="mt-1 text-xs text-[#55695A]">{file.desc}</p>
              </div>
              <Download className="w-4 h-4 text-[#14532D] shrink-0 mt-0.5" />
            </a>
          ))}
        </div>
      </section>
    </div>
  );
}
