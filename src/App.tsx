import { useCallback, useEffect, useState } from 'react';
import { Loader2 } from 'lucide-react';
import { AboutView } from './components/AboutView';
import { AnalyzeView } from './components/AnalyzeView';
import { AppShell, type NavTab } from './components/AppShell';
import { DashboardView } from './components/DashboardView';
import { DatasetView } from './components/DatasetView';
import { PerformanceView } from './components/PerformanceView';
import { apiGetOverview } from './lib/clientService';
import type {
  AnalysisHistoryEntry,
  DatasetAuditReport,
  MLBackendStatus,
  OverviewResponse,
} from './types/areca';

export default function App() {
  const [activeTab, setActiveTab] = useState<NavTab>('dashboard');
  const [overview, setOverview] = useState<OverviewResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [loadError, setLoadError] = useState<string | null>(null);
  const [selectedAnalysis, setSelectedAnalysis] = useState<AnalysisHistoryEntry | null>(null);

  const fetchOverview = useCallback(async () => {
    setLoading(true);
    try {
      const data = await apiGetOverview();
      setOverview(data);
      setLoadError(null);
    } catch (err) {
      setLoadError(err instanceof Error ? err.message : 'Unable to load workspace.');
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    fetchOverview();
  }, [fetchOverview]);

  const handleDatasetUpdated = (nextAudit: DatasetAuditReport) => {
    setOverview((prev) =>
      prev
        ? {
            ...prev,
            audit: nextAudit,
            mlStatus: prev.mlStatus.modelTrained
              ? prev.mlStatus
              : {
                  ...prev.mlStatus,
                  trainedClasses: nextAudit.trainableClasses,
                  untrainedClasses: nextAudit.untrainedClasses,
                },
          }
        : prev
    );
  };

  const handleMLStatusUpdated = (nextStatus: MLBackendStatus) => {
    setOverview((prev) => (prev ? { ...prev, mlStatus: nextStatus } : prev));
  };

  const handleAnalysisComplete = (entry: AnalysisHistoryEntry) => {
    setSelectedAnalysis(entry);
    setOverview((prev) =>
      prev
        ? {
            ...prev,
            recentAnalyses: [entry, ...prev.recentAnalyses].slice(0, 30),
          }
        : prev
    );
  };

  const handleInspectHistoryItem = (item: AnalysisHistoryEntry) => {
    setSelectedAnalysis(item);
    setActiveTab('analyze');
  };

  if (loading) {
    return (
      <div className="min-h-screen flex items-center justify-center bg-[#F8FAF8] text-[#14532D]">
        <div className="flex items-center gap-2.5 text-sm font-medium">
          <Loader2 className="w-5 h-5 animate-spin" />
          <span>Loading ArecaGrade Workspace...</span>
        </div>
      </div>
    );
  }

  if (loadError || !overview) {
    return (
      <div className="min-h-screen flex items-center justify-center bg-[#F8FAF8] p-6">
        <div className="max-w-md w-full bg-white border border-[#DDE5DE] rounded-xl p-6 text-center space-y-3">
          <p className="text-base font-semibold text-[#111C14]">Unable to load ArecaGrade</p>
          <p className="text-xs text-[#55695A]">{loadError || 'Server returned empty response.'}</p>
          <button
            type="button"
            onClick={fetchOverview}
            className="px-4 py-2 rounded-lg bg-[#14532D] text-white text-xs font-medium cursor-pointer"
          >
            Retry
          </button>
        </div>
      </div>
    );
  }

  const totalDatasetCount =
    overview.audit.validUniqueLabelled + overview.audit.unlabelledCount;

  return (
    <AppShell
      activeTab={activeTab}
      onNavigate={setActiveTab}
      modelTrained={overview.mlStatus.modelTrained}
      totalDatasetCount={totalDatasetCount}
    >
      {activeTab === 'dashboard' && (
        <DashboardView
          overview={overview}
          onNavigate={setActiveTab}
          onInspectHistoryItem={handleInspectHistoryItem}
        />
      )}
      {activeTab === 'analyze' && (
        <AnalyzeView
          selectedResult={selectedAnalysis}
          onAnalysisComplete={handleAnalysisComplete}
          modelTrained={overview.mlStatus.modelTrained}
        />
      )}
      {activeTab === 'dataset' && (
        <DatasetView
          audit={overview.audit}
          onDatasetUpdated={handleDatasetUpdated}
          onMLStatusUpdated={handleMLStatusUpdated}
        />
      )}
      {activeTab === 'performance' && (
        <PerformanceView
          mlStatus={overview.mlStatus}
          onMLStatusUpdated={handleMLStatusUpdated}
        />
      )}
      {activeTab === 'about' && <AboutView />}
    </AppShell>
  );
}
