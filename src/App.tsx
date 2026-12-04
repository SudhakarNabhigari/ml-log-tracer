import React, { useCallback, useEffect, useState } from 'react';
import {
  Activity,
  AlertTriangle,
  BarChart3,
  BookOpen,
  FileSearch,
  History,
  Menu,
  X,
} from 'lucide-react';
import { AcademicInterpretationView } from './components/AcademicInterpretationView';
import { AnomalyAnalysisView } from './components/AnomalyAnalysisView';
import { HistoryView } from './components/HistoryView';
import { MlPipelineResearchView } from './components/MlPipelineResearchView';
import { ModelPerformanceEdaView } from './components/ModelPerformanceEdaView';
import { OverviewUploadView } from './components/OverviewUploadView';
import {
  AnalysisResult,
  HistoryOverview,
  HistoryResponse,
  HistorySummaryItem,
  ModelArtifacts,
} from './types/logTracer';

type TabKey = 'overview' | 'anomalies' | 'performance' | 'pipeline' | 'history' | 'academic';

const NAV_ITEMS: { key: TabKey; label: string; icon: React.ComponentType<{ className?: string }> }[] = [
  { key: 'overview', label: 'Overview & Upload', icon: FileSearch },
  { key: 'anomalies', label: 'Anomaly Analysis', icon: AlertTriangle },
  { key: 'performance', label: 'Model & EDA', icon: BarChart3 },
  { key: 'pipeline', label: 'ML Pipeline', icon: Activity },
  { key: 'history', label: 'Analysis History', icon: History },
  { key: 'academic', label: 'Academic Report', icon: BookOpen },
];

export default function App() {
  const [activeTab, setActiveTab] = useState<TabKey>('overview');
  const [mobileMenuOpen, setMobileMenuOpen] = useState(false);

  const [artifacts, setArtifacts] = useState<ModelArtifacts | null>(null);
  const [overview, setOverview] = useState<HistoryOverview>({
    total_uploaded_files: 0,
    total_processed_records: 0,
    total_normal_count: 0,
    total_anomaly_count: 0,
  });
  const [history, setHistory] = useState<HistorySummaryItem[]>([]);
  const [historyLoading, setHistoryLoading] = useState(true);
  const [activeAnalysis, setActiveAnalysis] = useState<AnalysisResult | null>(null);

  const [uploading, setUploading] = useState(false);
  const [uploadError, setUploadError] = useState<string | null>(null);

  const loadHistory = useCallback(async (loadLatestIfEmpty = false) => {
    setHistoryLoading(true);
    try {
      let res = await fetch('/api/history');
      if (res.status === 502) {
        await new Promise((r) => setTimeout(r, 1200));
        res = await fetch('/api/history');
      }
      if (!res.ok) {
        const body = await res.json().catch(() => ({}));
        throw new Error(body.detail || 'Failed to load analysis history');
      }
      const data: HistoryResponse = await res.json();
      setOverview(data.overview);
      setHistory(data.history);

      if (loadLatestIfEmpty && data.history.length > 0) {
        const latestId = data.history[0].id;
        const detailRes = await fetch(`/api/history/${latestId}`);
        if (detailRes.ok) {
          const detail: AnalysisResult = await detailRes.json();
          setActiveAnalysis(detail);
        }
      }
    } catch (err) {
      setUploadError((prev) => prev || (err instanceof Error ? err.message : 'Unable to reach analysis backend.'));
    } finally {
      setHistoryLoading(false);
    }
  }, []);

  useEffect(() => {
    const fetchArtifacts = async () => {
      let res = await fetch('/api/model-performance');
      if (res.status === 502) {
        await new Promise((r) => setTimeout(r, 1200));
        res = await fetch('/api/model-performance');
      }
      if (res.ok) {
        const data = await res.json();
        setArtifacts(data);
      }
    };
    fetchArtifacts().catch(() => {});
    loadHistory(true);
  }, [loadHistory]);

  const handleUploadPdf = async (file: File) => {
    setUploadError(null);
    if (!file.name.toLowerCase().endsWith('.pdf')) {
      setUploadError('Please select a valid .pdf server log file.');
      return;
    }

    setUploading(true);
    try {
      const formData = new FormData();
      formData.append('file', file);

      const res = await fetch('/api/analyze-pdf', {
        method: 'POST',
        body: formData,
      });

      const body = await res.json().catch(() => ({}));
      if (!res.ok) {
        throw new Error(body.detail || 'Failed to analyze uploaded PDF.');
      }

      setActiveAnalysis(body as AnalysisResult);
      await loadHistory(false);
      setActiveTab('overview');
    } catch (err) {
      setUploadError(err instanceof Error ? err.message : 'Unexpected upload error.');
    } finally {
      setUploading(false);
    }
  };

  const handleInspectHistoryItem = async (id: number) => {
    try {
      const res = await fetch(`/api/history/${id}`);
      if (!res.ok) throw new Error('Could not load saved analysis');
      const detail: AnalysisResult = await res.json();
      setActiveAnalysis(detail);
      setActiveTab('overview');
    } catch (err) {
      console.error(err);
    }
  };

  const activeNavLabel = NAV_ITEMS.find((n) => n.key === activeTab)?.label || 'Overview';

  return (
    <div className="min-h-screen bg-slate-50/70 text-slate-900 flex">
      {/* Desktop Sidebar */}
      <aside className="hidden lg:flex lg:w-64 lg:flex-col lg:fixed lg:inset-y-0 bg-white border-r border-slate-200">
        <div className="h-16 px-6 flex items-center border-b border-slate-200">
          <a
            href="#overview"
            onClick={(e) => {
              e.preventDefault();
              setActiveTab('overview');
            }}
            className="text-lg font-extrabold tracking-tight text-slate-900 whitespace-nowrap"
          >
            Log <span className="text-orange-600">Tracer</span>
          </a>
        </div>

        <nav className="flex-1 px-4 py-6 space-y-1.5" aria-label="Primary Navigation">
          {NAV_ITEMS.map((item) => {
            const Icon = item.icon;
            const active = activeTab === item.key;
            return (
              <button
                key={item.key}
                onClick={() => setActiveTab(item.key)}
                className={`w-full flex items-center gap-3 px-3.5 py-2.5 text-sm font-medium rounded-lg transition-colors whitespace-nowrap ${
                  active
                    ? 'bg-orange-600 text-white'
                    : 'text-slate-600 hover:bg-orange-50 hover:text-orange-700'
                }`}
              >
                <Icon className="w-4 h-4 shrink-0" />
                <span>{item.label}</span>
              </button>
            );
          })}
        </nav>

        <div className="p-5 border-t border-slate-200 text-xs text-slate-500 space-y-1">
          <div className="font-semibold text-slate-800">ML Log Analysis</div>
          <div>Trained on LogHub BGL</div>
          {artifacts && (
            <div className="font-mono text-[11px] text-slate-500 truncate">
              {artifacts.model_info.model_name}
            </div>
          )}
        </div>
      </aside>

      {/* Mobile Drawer */}
      {mobileMenuOpen && (
        <div className="fixed inset-0 z-40 lg:hidden flex">
          <div
            className="fixed inset-0 bg-slate-900/30"
            onClick={() => setMobileMenuOpen(false)}
          />
          <aside className="relative w-64 max-w-xs bg-white border-r border-slate-200 flex flex-col z-50">
            <div className="h-16 px-5 flex items-center justify-between border-b border-slate-200">
              <span className="text-lg font-extrabold tracking-tight text-slate-900">
                Log <span className="text-orange-600">Tracer</span>
              </span>
              <button
                onClick={() => setMobileMenuOpen(false)}
                className="p-1.5 text-slate-500 hover:text-slate-900"
                aria-label="Close menu"
              >
                <X className="w-5 h-5" />
              </button>
            </div>
            <nav className="flex-1 p-4 space-y-1">
              {NAV_ITEMS.map((item) => {
                const Icon = item.icon;
                const active = activeTab === item.key;
                return (
                  <button
                    key={item.key}
                    onClick={() => {
                      setActiveTab(item.key);
                      setMobileMenuOpen(false);
                    }}
                    className={`w-full flex items-center gap-3 px-3.5 py-2.5 text-sm font-medium rounded-lg transition-colors whitespace-nowrap ${
                      active
                        ? 'bg-orange-600 text-white'
                        : 'text-slate-600 hover:bg-orange-50 hover:text-orange-700'
                    }`}
                  >
                    <Icon className="w-4 h-4 shrink-0" />
                    <span>{item.label}</span>
                  </button>
                );
              })}
            </nav>
          </aside>
        </div>
      )}

      {/* Main Content Workspace */}
      <div className="flex-1 lg:pl-64 flex flex-col min-w-0">
        {/* Clean Single-Row Top Bar */}
        <header className="h-16 bg-white border-b border-slate-200 px-4 sm:px-8 flex items-center justify-between gap-4 sticky top-0 z-20">
          <div className="flex items-center gap-3 min-w-0">
            <button
              onClick={() => setMobileMenuOpen(true)}
              className="lg:hidden p-2 -ml-2 text-slate-600 hover:text-slate-900"
              aria-label="Open navigation"
            >
              <Menu className="w-5 h-5" />
            </button>
            <div className="flex items-center gap-2 text-sm truncate">
              <span className="font-semibold text-slate-900">Log Tracer</span>
              <span className="text-slate-300">/</span>
              <span className="text-slate-600 truncate">{activeNavLabel}</span>
            </div>
          </div>

          <button
            onClick={() => setActiveTab('overview')}
            className="px-4 py-2 text-xs font-semibold text-white bg-orange-600 rounded-lg hover:bg-orange-700 transition-colors whitespace-nowrap shrink-0"
          >
            Analyze Log PDF
          </button>
        </header>

        <main className="flex-1 p-4 sm:p-8 max-w-7xl w-full mx-auto">
          {activeTab === 'overview' && (
            <OverviewUploadView
              overview={overview}
              activeAnalysis={activeAnalysis}
              artifacts={artifacts}
              uploading={uploading}
              uploadError={uploadError}
              onUploadPdf={handleUploadPdf}
              onNavigateTab={(tab) => setActiveTab(tab)}
            />
          )}
          {activeTab === 'anomalies' && (
            <AnomalyAnalysisView
              activeAnalysis={activeAnalysis}
              onGoUpload={() => setActiveTab('overview')}
            />
          )}
          {activeTab === 'performance' && (
            <ModelPerformanceEdaView artifacts={artifacts} />
          )}
          {activeTab === 'pipeline' && (
            <MlPipelineResearchView artifacts={artifacts} />
          )}
          {activeTab === 'history' && (
            <HistoryView
              history={history}
              loading={historyLoading}
              onInspectAnalysis={handleInspectHistoryItem}
            />
          )}
          {activeTab === 'academic' && (
            <AcademicInterpretationView artifacts={artifacts} />
          )}
        </main>
      </div>
    </div>
  );
}
