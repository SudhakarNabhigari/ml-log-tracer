import React from 'react';
import { Eye, FileSpreadsheet, FileText, History } from 'lucide-react';
import { HistorySummaryItem } from '../types/logTracer';

interface HistoryViewProps {
  history: HistorySummaryItem[];
  loading: boolean;
  onInspectAnalysis: (id: number) => void;
}

export const HistoryView: React.FC<HistoryViewProps> = ({
  history,
  loading,
  onInspectAnalysis,
}) => {
  return (
    <div className="border border-slate-200 rounded-xl bg-white overflow-hidden">
      <div className="p-6 border-b border-slate-200 flex items-center justify-between">
        <div>
          <h2 className="text-lg font-semibold text-slate-900">PDF Analysis History</h2>
          <p className="mt-1 text-xs text-slate-500">
            Previously uploaded server log PDFs, extracted record counts, prediction summaries, and downloadable reports.
          </p>
        </div>
        <div className="text-xs font-mono text-slate-500 tabular-nums">
          {history.length} saved runs
        </div>
      </div>

      {loading ? (
        <div className="p-10 text-center text-sm text-slate-500">Loading analysis history...</div>
      ) : history.length === 0 ? (
        <div className="p-12 text-center">
          <History className="w-8 h-8 text-orange-500 mx-auto" />
          <h3 className="mt-3 text-base font-semibold text-slate-900">No PDF analyses saved yet</h3>
          <p className="mt-1 text-sm text-slate-500">
            Once you upload a server log PDF on the Overview tab, its predictions and reports will appear here.
          </p>
        </div>
      ) : (
        <div className="overflow-x-auto">
          <table className="w-full text-left border-collapse text-xs">
            <thead>
              <tr className="border-b border-slate-200 bg-slate-50 text-slate-600 font-semibold">
                <th className="py-3 px-4">Filename</th>
                <th className="py-3 px-4">Processed At</th>
                <th className="py-3 px-4 text-right">Records</th>
                <th className="py-3 px-4 text-right">NORMAL</th>
                <th className="py-3 px-4 text-right">ANOMALY</th>
                <th className="py-3 px-4 text-right">Anomaly %</th>
                <th className="py-3 px-4 text-right">Actions</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100">
              {history.map((item) => (
                <tr key={item.id} className="hover:bg-slate-50">
                  <td className="py-3 px-4">
                    <div className="font-semibold text-slate-900">{item.filename}</div>
                    <div className="text-[11px] text-slate-500 mt-0.5">
                      {item.extraction_method.toUpperCase()} · {item.page_count} pages · {item.model_name}
                    </div>
                  </td>
                  <td className="py-3 px-4 font-mono text-slate-600 whitespace-nowrap tabular-nums">
                    {new Date(item.created_at).toLocaleString()}
                  </td>
                  <td className="py-3 px-4 font-mono text-right text-slate-900 tabular-nums">
                    {item.total_records}
                  </td>
                  <td className="py-3 px-4 font-mono text-right text-emerald-700 tabular-nums">
                    {item.normal_count}
                  </td>
                  <td className="py-3 px-4 font-mono font-semibold text-right text-red-700 tabular-nums">
                    {item.anomaly_count}
                  </td>
                  <td className="py-3 px-4 font-mono text-right text-orange-700 tabular-nums">
                    {item.anomaly_percentage.toFixed(2)}%
                  </td>
                  <td className="py-3 px-4 text-right whitespace-nowrap">
                    <div className="inline-flex items-center gap-2">
                      <button
                        onClick={() => onInspectAnalysis(item.id)}
                        className="inline-flex items-center gap-1 px-2.5 py-1.5 text-xs font-semibold text-orange-700 bg-orange-50 border border-orange-200 rounded-md hover:bg-orange-100 transition-colors"
                      >
                        <Eye className="w-3.5 h-3.5" />
                        Inspect
                      </button>
                      <a
                        href={`/api/reports/${item.id}/pdf`}
                        className="inline-flex items-center gap-1 px-2.5 py-1.5 text-xs font-medium text-slate-700 border border-slate-200 rounded-md hover:bg-slate-100 transition-colors"
                        title="Download PDF Report"
                      >
                        <FileText className="w-3.5 h-3.5" />
                        PDF
                      </a>
                      <a
                        href={`/api/reports/${item.id}/csv`}
                        className="inline-flex items-center gap-1 px-2.5 py-1.5 text-xs font-medium text-slate-700 border border-slate-200 rounded-md hover:bg-slate-100 transition-colors"
                        title="Download CSV Results"
                      >
                        <FileSpreadsheet className="w-3.5 h-3.5" />
                        CSV
                      </a>
                    </div>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </div>
  );
};
