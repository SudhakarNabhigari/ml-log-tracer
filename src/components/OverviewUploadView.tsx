import React, { useMemo, useRef, useState } from 'react';
import {
  AlertTriangle,
  CheckCircle2,
  Download,
  FileSpreadsheet,
  FileText,
  Search,
  Upload,
} from 'lucide-react';
import { AnalysisResult, HistoryOverview, ModelArtifacts } from '../types/logTracer';

interface OverviewUploadViewProps {
  overview: HistoryOverview;
  activeAnalysis: AnalysisResult | null;
  artifacts: ModelArtifacts | null;
  uploading: boolean;
  uploadError: string | null;
  onUploadPdf: (file: File) => void;
  onNavigateTab: (tab: 'anomalies' | 'performance' | 'history') => void;
}

export const OverviewUploadView: React.FC<OverviewUploadViewProps> = ({
  overview,
  activeAnalysis,
  artifacts,
  uploading,
  uploadError,
  onUploadPdf,
  onNavigateTab,
}) => {
  const fileInputRef = useRef<HTMLInputElement>(null);
  const [dragActive, setDragActive] = useState(false);
  const [filterMode, setFilterMode] = useState<'ALL' | 'ANOMALY' | 'NORMAL'>('ALL');
  const [searchQuery, setSearchQuery] = useState('');

  const handleFiles = (files: FileList | null) => {
    if (!files || files.length === 0) return;
    onUploadPdf(files[0]);
  };

  const filteredRecords = useMemo(() => {
    if (!activeAnalysis) return [];
    return activeAnalysis.records.filter((rec) => {
      if (filterMode !== 'ALL' && rec.predicted_label !== filterMode) return false;
      if (searchQuery.trim()) {
        const q = searchQuery.toLowerCase();
        return (
          rec.raw_line.toLowerCase().includes(q) ||
          rec.level.toLowerCase().includes(q) ||
          rec.component.toLowerCase().includes(q)
        );
      }
      return true;
    });
  }, [activeAnalysis, filterMode, searchQuery]);

  const analysisId = activeAnalysis?.analysis_id ?? activeAnalysis?.id;

  return (
    <div className="space-y-8">
      {/* Top KPI Strip (Actual DB Totals) */}
      <section className="grid grid-cols-2 lg:grid-cols-4 border border-slate-200 rounded-xl bg-white divide-y lg:divide-y-0 lg:divide-x divide-slate-200">
        <div className="p-5">
          <div className="text-xs font-medium text-slate-500">Total uploaded files</div>
          <div className="mt-2 text-3xl font-bold text-slate-900 font-mono tabular-nums">
            {overview.total_uploaded_files}
          </div>
          <div className="mt-1 text-xs text-slate-500">Persisted PDF analyses</div>
        </div>
        <div className="p-5">
          <div className="text-xs font-medium text-slate-500">Total processed log records</div>
          <div className="mt-2 text-3xl font-bold text-slate-900 font-mono tabular-nums">
            {overview.total_processed_records.toLocaleString()}
          </div>
          <div className="mt-1 text-xs text-slate-500">Extracted across all uploads</div>
        </div>
        <div className="p-5">
          <div className="text-xs font-medium text-slate-500">Predicted NORMAL count</div>
          <div className="mt-2 text-3xl font-bold text-emerald-700 font-mono tabular-nums">
            {overview.total_normal_count.toLocaleString()}
          </div>
          <div className="mt-1 text-xs text-slate-500">Routine log predictions</div>
        </div>
        <div className="p-5">
          <div className="text-xs font-medium text-slate-500">Predicted ANOMALY count</div>
          <div className="mt-2 text-3xl font-bold text-orange-600 font-mono tabular-nums">
            {overview.total_anomaly_count.toLocaleString()}
          </div>
          <div className="mt-1 text-xs text-slate-500">Flagged suspicious records</div>
        </div>
      </section>

      {/* PDF Upload & Inference Zone */}
      <section className="grid grid-cols-1 lg:grid-cols-3 gap-6 items-stretch">
        <div className="lg:col-span-2 border border-slate-200 rounded-xl bg-white p-6 flex flex-col justify-between">
          <div>
            <div className="flex flex-wrap items-center justify-between gap-4">
              <div>
                <h2 className="text-lg font-semibold text-slate-900">
                  Upload Server Log PDF for ML Inference
                </h2>
                <p className="mt-1 text-sm text-slate-600">
                  Extracts log records from text-based or scanned PDFs (via OCR fallback) and runs the persisted ML pipeline without retraining.
                </p>
              </div>
              <a
                href="/api/sample-pdf"
                download="sample_server_logs.pdf"
                className="inline-flex items-center gap-2 px-3.5 py-2 text-xs font-semibold text-orange-700 bg-orange-50 border border-orange-200 rounded-lg hover:bg-orange-100 transition-colors whitespace-nowrap shrink-0"
              >
                <Download className="w-3.5 h-3.5" />
                Download Sample Log PDF
              </a>
            </div>

            <div
              onDragOver={(e) => {
                e.preventDefault();
                setDragActive(true);
              }}
              onDragLeave={() => setDragActive(false)}
              onDrop={(e) => {
                e.preventDefault();
                setDragActive(false);
                handleFiles(e.dataTransfer.files);
              }}
              onClick={() => fileInputRef.current?.click()}
              role="button"
              tabIndex={0}
              onKeyDown={(e) => {
                if (e.key === 'Enter' || e.key === ' ') fileInputRef.current?.click();
              }}
              className={`mt-5 border-2 border-dashed rounded-xl p-8 text-center cursor-pointer transition-colors ${
                dragActive
                  ? 'border-orange-500 bg-orange-50/70'
                  : 'border-slate-300 bg-slate-50/50 hover:border-orange-400 hover:bg-orange-50/30'
              }`}
            >
              <input
                ref={fileInputRef}
                type="file"
                accept=".pdf,application/pdf"
                className="hidden"
                onChange={(e) => {
                  handleFiles(e.target.files);
                  e.target.value = '';
                }}
              />
              <div className="mx-auto w-11 h-11 rounded-lg bg-orange-600 text-white flex items-center justify-center">
                <Upload className="w-5 h-5" />
              </div>
              <p className="mt-3 text-sm font-semibold text-slate-900">
                {uploading ? 'Extracting records and running ML predictions...' : 'Drop your server log PDF here or click to browse'}
              </p>
              <p className="mt-1 text-xs text-slate-500">
                Supports text-based PDFs and scanned PDFs (Tesseract OCR) · Max 15 MB · Up to 5,000 log lines
              </p>
              {!uploading && (
                <div className="mt-4">
                  <span className="inline-flex items-center px-4 py-2 text-xs font-semibold text-white bg-orange-600 rounded-lg hover:bg-orange-700 transition-colors">
                    Select PDF File
                  </span>
                </div>
              )}
            </div>

            {uploadError && (
              <div className="mt-4 p-3.5 rounded-lg border border-red-200 bg-red-50 text-sm text-red-800 flex items-start gap-2.5">
                <AlertTriangle className="w-4 h-4 text-red-600 shrink-0 mt-0.5" />
                <div>{uploadError}</div>
              </div>
            )}
          </div>
        </div>

        {/* Active Trained Model Summary */}
        <div className="border border-slate-200 rounded-xl bg-white p-6 flex flex-col justify-between">
          <div>
            <h3 className="text-base font-semibold text-slate-900">Active Inference Model</h3>
            <p className="mt-1 text-xs text-slate-500">
              Loaded from persisted Joblib pipeline
            </p>
            {artifacts ? (
              <div className="mt-4 space-y-3 border-t border-slate-100 pt-4 text-sm">
                <div className="flex items-center justify-between gap-2">
                  <span className="text-slate-500">Selected Model</span>
                  <span className="font-semibold text-slate-900 text-right">
                    {artifacts.model_info.model_name}
                  </span>
                </div>
                <div className="flex items-center justify-between gap-2">
                  <span className="text-slate-500">Dataset</span>
                  <span className="font-medium text-slate-800">LogHub BGL</span>
                </div>
                <div className="flex items-center justify-between gap-2">
                  <span className="text-slate-500">Test F1-Score</span>
                  <span className="font-mono font-semibold text-orange-600 tabular-nums">
                    {(artifacts.model_info.evaluation_metrics.f1_score * 100).toFixed(2)}%
                  </span>
                </div>
                <div className="flex items-center justify-between gap-2">
                  <span className="text-slate-500">Test Accuracy</span>
                  <span className="font-mono font-semibold text-slate-900 tabular-nums">
                    {(artifacts.model_info.evaluation_metrics.accuracy * 100).toFixed(2)}%
                  </span>
                </div>
                <div className="flex items-center justify-between gap-2">
                  <span className="text-slate-500">Test ROC-AUC</span>
                  <span className="font-mono font-semibold text-slate-900 tabular-nums">
                    {artifacts.model_info.evaluation_metrics.roc_auc.toFixed(4)}
                  </span>
                </div>
                <div className="flex items-center justify-between gap-2">
                  <span className="text-slate-500">Features Engineered</span>
                  <span className="font-mono text-slate-800 tabular-nums">
                    {artifacts.model_info.feature_count}
                  </span>
                </div>
              </div>
            ) : (
              <div className="mt-6 text-sm text-slate-500">Loading model metadata...</div>
            )}
          </div>
          <div className="mt-5 pt-4 border-t border-slate-100 flex items-center justify-between">
            <button
              onClick={() => onNavigateTab('performance')}
              className="text-xs font-semibold text-orange-600 hover:text-orange-700 transition-colors whitespace-nowrap"
            >
              View Evaluation & EDA →
            </button>
            <button
              onClick={() => onNavigateTab('history')}
              className="text-xs font-medium text-slate-600 hover:text-slate-900 transition-colors whitespace-nowrap"
            >
              Past Uploads
            </button>
          </div>
        </div>
      </section>

      {/* Prediction Results Section */}
      <section className="border border-slate-200 rounded-xl bg-white">
        {!activeAnalysis ? (
          <div className="p-10 text-center">
            <FileText className="w-8 h-8 text-orange-500 mx-auto" />
            <h3 className="mt-3 text-base font-semibold text-slate-900">
              No PDF analyzed in the current view yet
            </h3>
            <p className="mt-1 text-sm text-slate-600 max-w-lg mx-auto">
              Upload a server log PDF above (or download the sample server log PDF and upload it) to view record-level ML predictions, anomaly probabilities, and downloadable reports.
            </p>
          </div>
        ) : (
          <div>
            {/* Active Analysis Header */}
            <div className="p-6 border-b border-slate-200 flex flex-col lg:flex-row lg:items-center lg:justify-between gap-4">
              <div>
                <h2 className="text-lg font-semibold text-slate-900">
                  Prediction Results: {activeAnalysis.filename}
                </h2>
                <div className="mt-1 flex flex-wrap items-center gap-2 text-xs text-slate-500">
                  <span>Extraction: {activeAnalysis.extraction_method.toUpperCase()}</span>
                  <span aria-hidden="true">·</span>
                  <span>Pages: {activeAnalysis.page_count}</span>
                  <span aria-hidden="true">·</span>
                  <span className="font-mono tabular-nums">{activeAnalysis.total_records} records</span>
                  <span aria-hidden="true">·</span>
                  <span className="text-emerald-700 font-medium font-mono tabular-nums">
                    {activeAnalysis.normal_count} NORMAL
                  </span>
                  <span aria-hidden="true">·</span>
                  <span className="text-red-600 font-semibold font-mono tabular-nums">
                    {activeAnalysis.anomaly_count} ANOMALY ({activeAnalysis.anomaly_percentage}%)
                  </span>
                </div>
                <p className="mt-1.5 text-xs text-slate-500">
                  Note: Labels shown below are automated predictions from {activeAnalysis.model_name}, not verified ground truth.
                </p>
              </div>

              <div className="flex flex-wrap items-center gap-2.5 shrink-0">
                <button
                  onClick={() => onNavigateTab('anomalies')}
                  className="px-3.5 py-2 text-xs font-semibold text-orange-700 bg-orange-50 border border-orange-200 rounded-lg hover:bg-orange-100 transition-colors whitespace-nowrap"
                >
                  Inspect Anomalies ({activeAnalysis.anomaly_count})
                </button>
                {analysisId && (
                  <>
                    <a
                      href={`/api/reports/${analysisId}/pdf`}
                      className="inline-flex items-center gap-1.5 px-3.5 py-2 text-xs font-semibold text-white bg-orange-600 rounded-lg hover:bg-orange-700 transition-colors whitespace-nowrap"
                    >
                      <FileText className="w-3.5 h-3.5" />
                      Download PDF Report
                    </a>
                    <a
                      href={`/api/reports/${analysisId}/csv`}
                      className="inline-flex items-center gap-1.5 px-3.5 py-2 text-xs font-semibold text-slate-700 bg-white border border-slate-300 rounded-lg hover:bg-slate-50 transition-colors whitespace-nowrap"
                    >
                      <FileSpreadsheet className="w-3.5 h-3.5" />
                      Download CSV
                    </a>
                  </>
                )}
              </div>
            </div>

            {/* Filter & Search Bar */}
            <div className="px-6 py-3.5 bg-slate-50 border-b border-slate-200 flex flex-col sm:flex-row sm:items-center sm:justify-between gap-3">
              <div className="flex items-center gap-1 p-1 bg-white border border-slate-200 rounded-lg w-fit">
                {(['ALL', 'ANOMALY', 'NORMAL'] as const).map((mode) => (
                  <button
                    key={mode}
                    onClick={() => setFilterMode(mode)}
                    className={`px-3 py-1.5 text-xs font-semibold rounded-md transition-colors whitespace-nowrap ${
                      filterMode === mode
                        ? 'bg-orange-600 text-white'
                        : 'text-slate-600 hover:text-slate-900'
                    }`}
                  >
                    {mode === 'ALL'
                      ? `All (${activeAnalysis.total_records})`
                      : mode === 'ANOMALY'
                        ? `Anomalies (${activeAnalysis.anomaly_count})`
                        : `Normal (${activeAnalysis.normal_count})`}
                  </button>
                ))}
              </div>

              <div className="relative w-full sm:w-72">
                <Search className="w-4 h-4 text-slate-400 absolute left-3 top-1/2 -translate-y-1/2" />
                <input
                  type="text"
                  value={searchQuery}
                  onChange={(e) => setSearchQuery(e.target.value)}
                  placeholder="Filter logs by message, level, component..."
                  className="w-full pl-9 pr-3 py-1.5 text-xs bg-white border border-slate-300 rounded-lg focus:outline-none focus:border-orange-500"
                />
              </div>
            </div>

            {/* Records Table */}
            <div className="overflow-x-auto">
              <table className="w-full text-left border-collapse">
                <thead>
                  <tr className="border-b border-slate-200 text-xs font-semibold text-slate-500 bg-white">
                    <th className="py-3 px-4 w-14">#</th>
                    <th className="py-3 px-4 w-32">Prediction</th>
                    <th className="py-3 px-4 w-24 text-right">Anom. Prob</th>
                    <th className="py-3 px-4 w-24">Level</th>
                    <th className="py-3 px-4">Original Log Record & Supporting Evidence</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100 text-xs">
                  {filteredRecords.slice(0, 250).map((rec) => {
                    const isAnom = rec.predicted_label === 'ANOMALY';
                    return (
                      <tr
                        key={rec.record_index}
                        className={isAnom ? 'bg-orange-50/40 hover:bg-orange-50/70' : 'hover:bg-slate-50'}
                      >
                        <td className="py-3 px-4 font-mono text-slate-500 tabular-nums align-top">
                          {rec.record_index}
                        </td>
                        <td className="py-3 px-4 align-top whitespace-nowrap">
                          <span
                            className={`inline-flex items-center gap-1.5 font-semibold ${
                              isAnom ? 'text-red-700' : 'text-emerald-700'
                            }`}
                          >
                            {isAnom ? (
                              <AlertTriangle className="w-3.5 h-3.5 text-red-600 shrink-0" />
                            ) : (
                              <CheckCircle2 className="w-3.5 h-3.5 text-emerald-600 shrink-0" />
                            )}
                            {rec.predicted_label}
                          </span>
                        </td>
                        <td className="py-3 px-4 font-mono text-right tabular-nums align-top text-slate-800">
                          {(rec.anomaly_probability * 100).toFixed(1)}%
                        </td>
                        <td className="py-3 px-4 font-mono text-slate-700 align-top whitespace-nowrap">
                          {rec.level}
                        </td>
                        <td className="py-3 px-4 align-top">
                          <div className="font-mono text-slate-900 break-all leading-relaxed">
                            {rec.raw_line}
                          </div>
                          <div className="mt-1 text-[11px] text-slate-500">
                            Evidence: {rec.evidence.join(' · ')}
                          </div>
                        </td>
                      </tr>
                    );
                  })}
                  {filteredRecords.length === 0 && (
                    <tr>
                      <td colSpan={5} className="py-8 text-center text-sm text-slate-500">
                        No log records match the current filter.
                      </td>
                    </tr>
                  )}
                </tbody>
              </table>
              {filteredRecords.length > 250 && (
                <div className="px-6 py-3 text-xs text-slate-500 border-t border-slate-200 bg-slate-50">
                  Showing first 250 matching records of {filteredRecords.length}. Download the CSV report for the complete table.
                </div>
              )}
            </div>
          </div>
        )}
      </section>
    </div>
  );
};
