import { AlertTriangle, ArrowRight, CheckCircle2, Database, Layers, ShieldAlert } from 'lucide-react';
import { ClassDistributionChart } from './Charts';
import type { NavTab } from './AppShell';
import type { AnalysisHistoryEntry, OverviewResponse } from '../types/areca';
import { ALL_GRADES } from '../types/areca';

interface DashboardViewProps {
  overview: OverviewResponse;
  onNavigate: (tab: NavTab) => void;
  onInspectHistoryItem: (item: AnalysisHistoryEntry) => void;
}

export function DashboardView({
  overview,
  onNavigate,
  onInspectHistoryItem,
}: DashboardViewProps) {
  const { audit, mlStatus, recentAnalyses } = overview;
  const totalImages = audit.validUniqueLabelled + audit.unlabelledCount;
  const trainedSet = new Set(mlStatus.modelTrained ? mlStatus.trainedClasses : audit.trainableClasses);

  const chartData = ALL_GRADES.map((grade) => ({
    label: grade,
    count: audit.classCounts[grade] ?? 0,
    target: audit.recommendedSamplesPerClass,
    trained: trainedSet.has(grade),
  }));

  return (
    <div className="space-y-8">
      {/* Top 4-Column KPI Strip */}
      <section className="grid grid-cols-1 sm:grid-cols-2 xl:grid-cols-4 gap-4">
        <div className="bg-white border border-[#DDE5DE] rounded-xl p-5">
          <p className="text-xs font-medium text-[#55695A]">Dataset Images</p>
          <p className="mt-2 text-2xl font-bold text-[#111C14] font-mono-tabular">{totalImages}</p>
          <p className="mt-1.5 text-xs text-[#475A4C]">
            {audit.validUniqueLabelled} labelled · {audit.unlabelledCount} unlabelled
          </p>
        </div>

        <div className="bg-white border border-[#DDE5DE] rounded-xl p-5">
          <p className="text-xs font-medium text-[#55695A]">Model Training Status</p>
          <p
            className={`mt-2 text-2xl font-bold font-mono-tabular ${
              mlStatus.modelTrained ? 'text-[#14532D]' : 'text-[#B45309]'
            }`}
          >
            {mlStatus.modelTrained ? 'TRAINED' : 'NOT TRAINED'}
          </p>
          <p className="mt-1.5 text-xs text-[#475A4C]">
            {mlStatus.modelTrained
              ? `${mlStatus.trainedClasses.length} of 4 classes active`
              : 'Insufficient labelled samples'}
          </p>
        </div>

        <div className="bg-white border border-[#DDE5DE] rounded-xl p-5">
          <p className="text-xs font-medium text-[#55695A]">Class Imbalance Ratio</p>
          <p className="mt-2 text-2xl font-bold text-[#111C14] font-mono-tabular">
            {audit.imbalanceRatio !== null ? `${audit.imbalanceRatio}:1` : 'N/A'}
          </p>
          <p className="mt-1.5 text-xs text-[#475A4C]">
            {audit.corruptedCount} corrupted · {audit.duplicateCount} duplicates
          </p>
        </div>

        <div className="bg-white border border-[#DDE5DE] rounded-xl p-5">
          <p className="text-xs font-medium text-[#55695A]">Held-Out Test Accuracy</p>
          <p className="mt-2 text-2xl font-bold text-[#111C14] font-mono-tabular">
            {mlStatus.evaluationReport
              ? `${(mlStatus.evaluationReport.test_accuracy * 100).toFixed(1)}%`
              : 'Not Evaluated'}
          </p>
          <p className="mt-1.5 text-xs text-[#475A4C]">
            {mlStatus.evaluationReport
              ? `${mlStatus.evaluationReport.test_sample_count} unseen test samples`
              : 'Requires trained test split'}
          </p>
        </div>
      </section>

      {/* Main Split: Class Distribution & Dataset Audit Limitations */}
      <section className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-stretch">
        <div className="lg:col-span-7 bg-white border border-[#DDE5DE] rounded-xl p-6 flex flex-col justify-between">
          <div>
            <div className="flex flex-wrap items-center justify-between gap-3">
              <div>
                <h2 className="text-lg font-semibold text-[#111C14]">
                  Images per Quality Grade
                </h2>
                <p className="text-xs text-[#55695A] mt-0.5">
                  Source: {audit.zipUploaded ? 'Uploaded ZIP / Image Archive' : 'Declared Project Baseline (Awaiting ZIP Upload)'}
                </p>
              </div>
              <button
                type="button"
                onClick={() => onNavigate('dataset')}
                className="inline-flex items-center gap-1.5 text-xs font-semibold text-[#14532D] hover:underline whitespace-nowrap cursor-pointer"
              >
                <span>Manage Dataset</span>
                <ArrowRight className="w-3.5 h-3.5" />
              </button>
            </div>

            <div className="mt-6">
              <ClassDistributionChart data={chartData} />
            </div>
          </div>

          <div className="mt-6 pt-4 border-t border-[#E6ECE6] grid grid-cols-2 sm:grid-cols-4 gap-3 text-xs">
            {ALL_GRADES.map((grade) => {
              const count = audit.classCounts[grade] ?? 0;
              const isTrained = trainedSet.has(grade);
              return (
                <div key={grade} className="bg-[#F6F9F6] rounded-lg p-3">
                  <div className="font-semibold text-[#111C14]">{grade}</div>
                  <div className="mt-1 font-mono-tabular text-base font-bold text-[#14532D]">
                    {count}
                  </div>
                  <div className="mt-0.5 text-[11px] text-[#55695A]">
                    {isTrained ? 'Ready' : 'NOT TRAINED'}
                  </div>
                </div>
              );
            })}
          </div>
        </div>

        <div className="lg:col-span-5 bg-white border border-[#DDE5DE] rounded-xl p-6 flex flex-col justify-between">
          <div>
            <div className="flex items-center gap-2 text-[#111C14]">
              {audit.canTrainModel && mlStatus.modelTrained ? (
                <CheckCircle2 className="w-5 h-5 text-[#14532D] shrink-0" />
              ) : (
                <AlertTriangle className="w-5 h-5 text-[#D97706] shrink-0" />
              )}
              <h2 className="text-lg font-semibold">Dataset Audit &amp; Limitations</h2>
            </div>

            <ul className="mt-4 space-y-2.5 text-sm text-[#36493B]">
              {audit.limitations.map((note, idx) => (
                <li key={idx} className="flex items-start gap-2.5">
                  <span className="mt-1.5 w-1.5 h-1.5 rounded-full bg-[#14532D] shrink-0" />
                  <span className="leading-relaxed">{note}</span>
                </li>
              ))}
            </ul>
          </div>

          <div className="mt-6 pt-4 border-t border-[#E6ECE6] flex flex-wrap gap-3">
            <button
              type="button"
              onClick={() => onNavigate('dataset')}
              className="px-4 py-2 rounded-lg bg-[#14532D] hover:bg-[#166534] text-white text-xs font-medium transition-colors whitespace-nowrap cursor-pointer"
            >
              Upload Dataset ZIP
            </button>
            <button
              type="button"
              onClick={() => onNavigate('performance')}
              className="px-4 py-2 rounded-lg border border-[#CBD7CC] hover:bg-[#F2F6F2] text-[#111C14] text-xs font-medium transition-colors whitespace-nowrap cursor-pointer"
            >
              Configure ML Backend
            </button>
          </div>
        </div>
      </section>

      {/* Recent Image Analysis History */}
      <section className="bg-white border border-[#DDE5DE] rounded-xl p-6">
        <div className="flex flex-wrap items-center justify-between gap-4 mb-4">
          <div>
            <h2 className="text-lg font-semibold text-[#111C14]">Recent Image Analysis History</h2>
            <p className="text-xs text-[#55695A] mt-0.5">
              Every uploaded photograph undergoes pixel-level suitability verification before classification.
            </p>
          </div>
          <button
            type="button"
            onClick={() => onNavigate('analyze')}
            className="inline-flex items-center gap-1.5 text-xs font-semibold text-[#14532D] hover:underline whitespace-nowrap cursor-pointer"
          >
            <span>New Inspection</span>
            <ArrowRight className="w-3.5 h-3.5" />
          </button>
        </div>

        {recentAnalyses.length === 0 ? (
          <div className="py-12 px-6 rounded-lg bg-[#F6F9F6] border border-dashed border-[#CBD7CC] text-center">
            <Layers className="w-7 h-7 text-[#55695A] mx-auto" />
            <p className="mt-3 text-sm font-semibold text-[#111C14]">
              No specimen inspections recorded yet
            </p>
            <p className="mt-1 text-xs text-[#55695A] max-w-md mx-auto">
              Upload an arecanut photograph on the Image Analysis page to inspect image suitability, visible surface defects, and model classification status.
            </p>
            <button
              type="button"
              onClick={() => onNavigate('analyze')}
              className="mt-4 px-4 py-2 rounded-lg bg-[#14532D] hover:bg-[#166534] text-white text-xs font-medium transition-colors cursor-pointer"
            >
              Analyze First Image
            </button>
          </div>
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full text-left border-collapse text-sm">
              <thead>
                <tr className="border-b border-[#DDE5DE] text-xs text-[#55695A]">
                  <th className="py-2.5 pr-4 font-medium">Sample</th>
                  <th className="py-2.5 px-4 font-medium">Detected Object</th>
                  <th className="py-2.5 px-4 font-medium">Classification</th>
                  <th className="py-2.5 px-4 font-medium text-right">Confidence</th>
                  <th className="py-2.5 px-4 font-medium text-right">Sharpness</th>
                  <th className="py-2.5 pl-4 font-medium text-right">Inspected</th>
                </tr>
              </thead>
              <tbody>
                {recentAnalyses.slice(0, 8).map((item) => (
                  <tr
                    key={item.id}
                    onClick={() => onInspectHistoryItem(item)}
                    className="border-b border-[#EDF2ED] last:border-b-0 hover:bg-[#F6F9F6] cursor-pointer transition-colors"
                  >
                    <td className="py-2.5 pr-4">
                      <div className="flex items-center gap-3">
                        <img
                          src={item.thumbnailDataUrl}
                          alt={item.filename}
                          referrerPolicy="no-referrer"
                          className="w-9 h-9 rounded object-cover border border-[#DDE5DE] shrink-0"
                        />
                        <span className="font-medium text-[#111C14] truncate max-w-[180px]">
                          {item.filename}
                        </span>
                      </div>
                    </td>
                    <td className="py-2.5 px-4 text-[#36493B]">{item.detectedObject}</td>
                    <td className="py-2.5 px-4 font-medium">
                      {item.predictedGrade ? (
                        <span className="text-[#14532D]">{item.predictedGrade}</span>
                      ) : item.predictionStatus === 'REJECTED_PRECHECK' ? (
                        <span className="text-[#DC2626] inline-flex items-center gap-1">
                          <ShieldAlert className="w-3.5 h-3.5" />
                          Unsuitable
                        </span>
                      ) : (
                        <span className="text-[#B45309]">NOT TRAINED / Unclassified</span>
                      )}
                    </td>
                    <td className="py-2.5 px-4 text-right font-mono-tabular text-[#111C14]">
                      {item.confidence !== null ? `${(item.confidence * 100).toFixed(1)}%` : '—'}
                    </td>
                    <td className="py-2.5 px-4 text-right font-mono-tabular text-[#475A4C]">
                      {item.cvAnalysis.suitabilityMetrics.blurLaplacianVariance.toFixed(0)}
                    </td>
                    <td className="py-2.5 pl-4 text-right text-xs text-[#55695A] font-mono-tabular whitespace-nowrap">
                      {new Date(item.timestamp).toLocaleTimeString([], {
                        hour: '2-digit',
                        minute: '2-digit',
                      })}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </section>

      {/* Recommended Data Collection Workflow */}
      <section className="bg-white border border-[#DDE5DE] rounded-xl p-6">
        <div className="flex items-center gap-2 text-[#111C14]">
          <Database className="w-5 h-5 text-[#14532D]" />
          <h2 className="text-lg font-semibold">Recommended Dataset Collection Workflow</h2>
        </div>
        <div className="mt-4 grid grid-cols-1 md:grid-cols-4 gap-4 text-sm">
          <div className="p-4 rounded-lg bg-[#F6F9F6]">
            <p className="font-semibold text-[#111C14]">01. Capture Under Even Light</p>
            <p className="mt-1 text-xs text-[#475A4C] leading-relaxed">
              Photograph individual arecanuts on a plain matte surface with diffused daylight and minimum 640&times;640px resolution.
            </p>
          </div>
          <div className="p-4 rounded-lg bg-[#F6F9F6]">
            <p className="font-semibold text-[#111C14]">02. Balance All 4 Grades</p>
            <p className="mt-1 text-xs text-[#475A4C] leading-relaxed">
              Collect at least 50 unique expert-verified images per class (Grade A, Grade B, Grade C, Rejected) to prevent class bias.
            </p>
          </div>
          <div className="p-4 rounded-lg bg-[#F6F9F6]">
            <p className="font-semibold text-[#111C14]">03. Structure ZIP Folders</p>
            <p className="mt-1 text-xs text-[#475A4C] leading-relaxed">
              Organize folders cleanly as Grade_A/, Grade_B/, Grade_C/, and Rejected/ before uploading to Dataset Management.
            </p>
          </div>
          <div className="p-4 rounded-lg bg-[#F6F9F6]">
            <p className="font-semibold text-[#111C14]">04. Train &amp; Test on Colab</p>
            <p className="mt-1 text-xs text-[#475A4C] leading-relaxed">
              Run the MobileNetV2 pipeline on Google Colab, verify confusion matrix on the held-out test split, and link FastAPI.
            </p>
          </div>
        </div>
      </section>
    </div>
  );
}
