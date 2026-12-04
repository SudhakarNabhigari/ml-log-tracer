import React, { useMemo } from 'react';
import { AlertTriangle, FileSpreadsheet, FileText, Upload } from 'lucide-react';
import { AnalysisResult } from '../types/logTracer';

interface AnomalyAnalysisViewProps {
  activeAnalysis: AnalysisResult | null;
  onGoUpload: () => void;
}

export const AnomalyAnalysisView: React.FC<AnomalyAnalysisViewProps> = ({
  activeAnalysis,
  onGoUpload,
}) => {
  const anomalies = useMemo(() => {
    if (!activeAnalysis) return [];
    return activeAnalysis.records
      .filter((r) => r.predicted_label === 'ANOMALY')
      .sort((a, b) => b.anomaly_probability - a.anomaly_probability);
  }, [activeAnalysis]);

  const severityBreakdown = useMemo(() => {
    const counts: Record<string, number> = {};
    for (const r of anomalies) {
      counts[r.level] = (counts[r.level] || 0) + 1;
    }
    return Object.entries(counts).sort((a, b) => b[1] - a[1]);
  }, [anomalies]);

  const evidenceSummary = useMemo(() => {
    const counts: Record<string, number> = {};
    for (const r of anomalies) {
      for (const ev of r.evidence) {
        counts[ev] = (counts[ev] || 0) + 1;
      }
    }
    return Object.entries(counts)
      .sort((a, b) => b[1] - a[1])
      .slice(0, 8);
  }, [anomalies]);

  if (!activeAnalysis) {
    return (
      <div className="border border-slate-200 rounded-xl bg-white p-12 text-center">
        <AlertTriangle className="w-9 h-9 text-orange-500 mx-auto" />
        <h2 className="mt-3 text-lg font-semibold text-slate-900">No Active Log Analysis Selected</h2>
        <p className="mt-1.5 text-sm text-slate-600 max-w-md mx-auto">
          Upload a server log PDF or open a previous run from Analysis History to inspect detected anomalies and supporting evidence.
        </p>
        <button
          onClick={onGoUpload}
          className="mt-5 inline-flex items-center gap-2 px-4 py-2 text-xs font-semibold text-white bg-orange-600 rounded-lg hover:bg-orange-700 transition-colors"
        >
          <Upload className="w-3.5 h-3.5" />
          Go to PDF Upload
        </button>
      </div>
    );
  }

  const analysisId = activeAnalysis.analysis_id ?? activeAnalysis.id;

  return (
    <div className="space-y-8">
      {/* Header & Summary Strip */}
      <section className="border border-slate-200 rounded-xl bg-white p-6">
        <div className="flex flex-col md:flex-row md:items-center md:justify-between gap-4">
          <div>
            <h2 className="text-lg font-semibold text-slate-900">
              Anomaly Analysis: {activeAnalysis.filename}
            </h2>
            <p className="mt-1 text-xs text-slate-500">
              Model: {activeAnalysis.model_name} · Predictions are model outputs, not verified ground truth.
            </p>
          </div>
          {analysisId && (
            <div className="flex items-center gap-2.5 shrink-0">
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
                Export CSV
              </a>
            </div>
          )}
        </div>

        <div className="mt-6 grid grid-cols-2 md:grid-cols-4 gap-4 border-t border-slate-100 pt-5">
          <div>
            <div className="text-xs text-slate-500">Extracted Log Records</div>
            <div className="mt-1 text-2xl font-bold text-slate-900 font-mono tabular-nums">
              {activeAnalysis.total_records}
            </div>
          </div>
          <div>
            <div className="text-xs text-slate-500">Detected Anomalies</div>
            <div className="mt-1 text-2xl font-bold text-red-600 font-mono tabular-nums">
              {activeAnalysis.anomaly_count}
            </div>
          </div>
          <div>
            <div className="text-xs text-slate-500">Anomaly Percentage</div>
            <div className="mt-1 text-2xl font-bold text-orange-600 font-mono tabular-nums">
              {activeAnalysis.anomaly_percentage.toFixed(2)}%
            </div>
          </div>
          <div>
            <div className="text-xs text-slate-500">Normal Records</div>
            <div className="mt-1 text-2xl font-bold text-emerald-700 font-mono tabular-nums">
              {activeAnalysis.normal_count}
            </div>
          </div>
        </div>
      </section>

      {/* Severity & Evidence Breakdown */}
      <section className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <div className="border border-slate-200 rounded-xl bg-white p-6">
          <h3 className="text-base font-semibold text-slate-900">Anomaly Severity Distribution</h3>
          <p className="mt-1 text-xs text-slate-500">
            Parsed severity tags across records predicted as ANOMALY
          </p>
          <div className="mt-4 space-y-3">
            {severityBreakdown.length === 0 ? (
              <p className="text-sm text-slate-500">No anomalies detected in this document.</p>
            ) : (
              severityBreakdown.map(([lvl, cnt]) => {
                const pct = (cnt / anomalies.length) * 100;
                return (
                  <div key={lvl} className="space-y-1">
                    <div className="flex justify-between text-xs">
                      <span className="font-mono font-medium text-slate-800">{lvl}</span>
                      <span className="font-mono text-slate-600 tabular-nums">
                        {cnt} ({pct.toFixed(1)}%)
                      </span>
                    </div>
                    <div className="h-2 bg-slate-100 rounded-full overflow-hidden">
                      <div
                        className="h-full bg-orange-600 rounded-full"
                        style={{ width: `${pct}%` }}
                      />
                    </div>
                  </div>
                );
              })
            )}
          </div>
        </div>

        <div className="border border-slate-200 rounded-xl bg-white p-6">
          <h3 className="text-base font-semibold text-slate-900">Frequent Supporting Evidence Signals</h3>
          <p className="mt-1 text-xs text-slate-500">
            Observed lexical and structural indicators among flagged records (correlational evidence, not causal proof)
          </p>
          <div className="mt-4 space-y-2.5">
            {evidenceSummary.length === 0 ? (
              <p className="text-sm text-slate-500">No suspicious signals recorded.</p>
            ) : (
              evidenceSummary.map(([signal, cnt]) => (
                <div
                  key={signal}
                  className="flex items-center justify-between py-1.5 border-b border-slate-100 last:border-0 text-xs"
                >
                  <span className="text-slate-800 font-medium">{signal}</span>
                  <span className="font-mono font-semibold text-orange-700 tabular-nums">
                    {cnt} records
                  </span>
                </div>
              ))
            )}
          </div>
        </div>
      </section>

      {/* Suspicious Records Table */}
      <section className="border border-slate-200 rounded-xl bg-white overflow-hidden">
        <div className="p-6 border-b border-slate-200">
          <h3 className="text-base font-semibold text-slate-900">
            Suspicious Log Records Ranked by Anomaly Probability
          </h3>
        </div>
        <div className="overflow-x-auto">
          <table className="w-full text-left border-collapse">
            <thead>
              <tr className="border-b border-slate-200 text-xs font-semibold text-slate-500 bg-slate-50">
                <th className="py-3 px-4 w-14">#</th>
                <th className="py-3 px-4 w-28 text-right">Probability</th>
                <th className="py-3 px-4 w-24">Level</th>
                <th className="py-3 px-4 w-28">Component</th>
                <th className="py-3 px-4">Log Message & Evidence</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100 text-xs">
              {anomalies.length === 0 ? (
                <tr>
                  <td colSpan={5} className="py-8 text-center text-sm text-slate-500">
                    All {activeAnalysis.total_records} records were predicted as NORMAL.
                  </td>
                </tr>
              ) : (
                anomalies.map((rec) => (
                  <tr key={rec.record_index} className="hover:bg-orange-50/40">
                    <td className="py-3 px-4 font-mono text-slate-500 tabular-nums align-top">
                      {rec.record_index}
                    </td>
                    <td className="py-3 px-4 font-mono font-semibold text-red-700 text-right tabular-nums align-top">
                      {(rec.anomaly_probability * 100).toFixed(1)}%
                    </td>
                    <td className="py-3 px-4 font-mono text-slate-800 align-top whitespace-nowrap">
                      {rec.level}
                    </td>
                    <td className="py-3 px-4 font-mono text-slate-700 align-top whitespace-nowrap">
                      {rec.component}
                    </td>
                    <td className="py-3 px-4 align-top">
                      <div className="font-mono text-slate-900 break-all leading-relaxed">
                        {rec.raw_line}
                      </div>
                      <div className="mt-1 text-[11px] text-orange-800">
                        Signals: {rec.evidence.join(' · ')}
                      </div>
                    </td>
                  </tr>
                ))
              )}
            </tbody>
          </table>
        </div>
      </section>
    </div>
  );
};
