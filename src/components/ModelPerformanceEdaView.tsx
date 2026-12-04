import React from 'react';
import { ModelArtifacts } from '../types/logTracer';

interface ModelPerformanceEdaViewProps {
  artifacts: ModelArtifacts | null;
}

export const ModelPerformanceEdaView: React.FC<ModelPerformanceEdaViewProps> = ({ artifacts }) => {
  if (!artifacts) {
    return (
      <div className="border border-slate-200 rounded-xl bg-white p-10 text-center text-sm text-slate-500">
        Loading model performance and EDA visualizations...
      </div>
    );
  }

  const { model_info, eda_summary, dataset_inspection } = artifacts;
  const evalMetrics = model_info.evaluation_metrics;
  const cm = evalMetrics.confusion_matrix || [
    [0, 0],
    [0, 0],
  ];
  const totalTest = cm[0][0] + cm[0][1] + cm[1][0] + cm[1][1];

  const maxSevTotal = Math.max(...eda_summary.severity_distribution.map((s) => s.total), 1);
  const maxPatternCount = Math.max(...eda_summary.frequent_patterns.map((p) => p.count), 1);
  const maxLenCount = Math.max(
    ...eda_summary.message_length_distribution.map((b) => Math.max(b.normal, b.anomaly)),
    1
  );

  return (
    <div className="space-y-8">
      {/* Selected Model Performance KPIs */}
      <section className="border border-slate-200 rounded-xl bg-white p-6">
        <div className="flex flex-col md:flex-row md:items-center md:justify-between gap-2">
          <div>
            <h2 className="text-lg font-semibold text-slate-900">
              Selected Model Performance: {model_info.model_name}
            </h2>
            <p className="mt-1 text-xs text-slate-500">
              Evaluated on {model_info.test_record_count.toLocaleString()} held-out test records (20% stratified split) · Trained on {model_info.train_record_count.toLocaleString()} records
            </p>
          </div>
          <div className="text-xs text-slate-500 font-mono tabular-nums">
            Version {model_info.model_version}
          </div>
        </div>

        <div className="mt-5 grid grid-cols-2 sm:grid-cols-5 gap-4 border-t border-slate-100 pt-5">
          <div>
            <div className="text-xs text-slate-500">Accuracy</div>
            <div className="mt-1 text-2xl font-bold text-slate-900 font-mono tabular-nums">
              {(evalMetrics.accuracy * 100).toFixed(2)}%
            </div>
          </div>
          <div>
            <div className="text-xs text-slate-500">Precision (Anomaly)</div>
            <div className="mt-1 text-2xl font-bold text-slate-900 font-mono tabular-nums">
              {(evalMetrics.precision * 100).toFixed(2)}%
            </div>
          </div>
          <div>
            <div className="text-xs text-slate-500">Recall (Anomaly)</div>
            <div className="mt-1 text-2xl font-bold text-slate-900 font-mono tabular-nums">
              {(evalMetrics.recall * 100).toFixed(2)}%
            </div>
          </div>
          <div>
            <div className="text-xs text-slate-500">F1-Score (Anomaly)</div>
            <div className="mt-1 text-2xl font-bold text-orange-600 font-mono tabular-nums">
              {(evalMetrics.f1_score * 100).toFixed(2)}%
            </div>
          </div>
          <div>
            <div className="text-xs text-slate-500">ROC-AUC</div>
            <div className="mt-1 text-2xl font-bold text-slate-900 font-mono tabular-nums">
              {evalMetrics.roc_auc.toFixed(4)}
            </div>
          </div>
        </div>
      </section>

      {/* Confusion Matrix & Dataset Provenance */}
      <section className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <div className="border border-slate-200 rounded-xl bg-white p-6">
          <h3 className="text-base font-semibold text-slate-900">Confusion Matrix (Test Set)</h3>
          <p className="mt-1 text-xs text-slate-500">
            Actual ground-truth labels vs predicted classifications across {totalTest.toLocaleString()} test log records
          </p>

          <div className="mt-5 grid grid-cols-3 gap-2 text-center text-xs">
            <div />
            <div className="py-2 font-semibold text-slate-600">Predicted NORMAL</div>
            <div className="py-2 font-semibold text-slate-600">Predicted ANOMALY</div>

            <div className="flex items-center justify-end pr-3 font-semibold text-slate-600">
              Actual NORMAL
            </div>
            <div className="p-4 rounded-lg bg-emerald-50 border border-emerald-200">
              <div className="text-xs text-emerald-700 font-medium">True Negative</div>
              <div className="mt-1 text-2xl font-bold text-emerald-800 font-mono tabular-nums">
                {cm[0][0].toLocaleString()}
              </div>
            </div>
            <div className="p-4 rounded-lg bg-orange-50 border border-orange-200">
              <div className="text-xs text-orange-700 font-medium">False Positive</div>
              <div className="mt-1 text-2xl font-bold text-orange-700 font-mono tabular-nums">
                {cm[0][1].toLocaleString()}
              </div>
            </div>

            <div className="flex items-center justify-end pr-3 font-semibold text-slate-600">
              Actual ANOMALY
            </div>
            <div className="p-4 rounded-lg bg-red-50 border border-red-200">
              <div className="text-xs text-red-700 font-medium">False Negative</div>
              <div className="mt-1 text-2xl font-bold text-red-700 font-mono tabular-nums">
                {cm[1][0].toLocaleString()}
              </div>
            </div>
            <div className="p-4 rounded-lg bg-emerald-50 border border-emerald-200">
              <div className="text-xs text-emerald-700 font-medium">True Positive</div>
              <div className="mt-1 text-2xl font-bold text-emerald-800 font-mono tabular-nums">
                {cm[1][1].toLocaleString()}
              </div>
            </div>
          </div>

          {evalMetrics.classification_report && (
            <div className="mt-6 pt-5 border-t border-slate-100">
              <h4 className="text-xs font-semibold text-slate-700 mb-2">
                Classification Report (Measured Test Split)
              </h4>
              <div className="overflow-x-auto">
                <table className="w-full text-left text-xs border-collapse">
                  <thead>
                    <tr className="border-b border-slate-200 text-slate-500">
                      <th className="py-1.5 pr-2">Class / Average</th>
                      <th className="py-1.5 px-2 text-right">Precision</th>
                      <th className="py-1.5 px-2 text-right">Recall</th>
                      <th className="py-1.5 px-2 text-right">F1-Score</th>
                      <th className="py-1.5 pl-2 text-right">Support</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-100 font-mono tabular-nums">
                    {(['NORMAL', 'ANOMALY', 'macro avg', 'weighted avg'] as const).map((key) => {
                      const row = evalMetrics.classification_report?.[key] as Record<string, number> | undefined;
                      if (!row) return null;
                      return (
                        <tr key={key}>
                          <td className="py-1.5 pr-2 font-sans font-medium text-slate-800">{key}</td>
                          <td className="py-1.5 px-2 text-right">{row.precision.toFixed(4)}</td>
                          <td className="py-1.5 px-2 text-right">{row.recall.toFixed(4)}</td>
                          <td className="py-1.5 px-2 text-right font-semibold text-orange-700">
                            {row['f1-score'].toFixed(4)}
                          </td>
                          <td className="py-1.5 pl-2 text-right text-slate-600">
                            {Math.round(row.support).toLocaleString()}
                          </td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>
            </div>
          )}
        </div>

        {/* Dataset Inspection & Cleaning Summary */}
        <div className="border border-slate-200 rounded-xl bg-white p-6">
          <h3 className="text-base font-semibold text-slate-900">Dataset Inspection & Cleaning Summary</h3>
          <p className="mt-1 text-xs text-slate-600 leading-relaxed">
            {dataset_inspection.dataset_selection_note}
          </p>
          <div className="mt-4 space-y-2.5 border-t border-slate-100 pt-4 text-xs">
            <div className="flex justify-between">
              <span className="text-slate-500">Verified Dataset Source</span>
              <span className="font-semibold text-slate-900">{dataset_inspection.source_name}</span>
            </div>
            <div className="flex justify-between">
              <span className="text-slate-500">Sampling Strategy</span>
              <span className="text-slate-800">{dataset_inspection.sampling_strategy}</span>
            </div>
            <div className="flex justify-between">
              <span className="text-slate-500">Raw Sampled Records</span>
              <span className="font-mono text-slate-900 tabular-nums">
                {eda_summary.raw_records.toLocaleString()}
              </span>
            </div>
            <div className="flex justify-between">
              <span className="text-slate-500">Malformed / Missing Content Dropped</span>
              <span className="font-mono text-orange-700 tabular-nums">
                -{eda_summary.missing_removed.toLocaleString()}
              </span>
            </div>
            <div className="flex justify-between">
              <span className="text-slate-500">Duplicate (Level, Component, Content) Removed</span>
              <span className="font-mono text-orange-700 tabular-nums">
                -{eda_summary.duplicates_removed.toLocaleString()}
              </span>
            </div>
            <div className="flex justify-between font-semibold">
              <span className="text-slate-700">Final Cleaned Unique Records</span>
              <span className="font-mono text-slate-900 tabular-nums">
                {eda_summary.after_dedup_records.toLocaleString()}
              </span>
            </div>
          </div>
        </div>
      </section>

      {/* EDA Visualizations Grid */}
      <section className="space-y-6">
        <div>
          <h2 className="text-lg font-semibold text-slate-900">
            Exploratory Data Analysis (EDA) Visualizations
          </h2>
          <p className="mt-1 text-xs text-slate-500">
            Computed directly from the inspected LogHub BGL dataset before feature scaling
          </p>
        </div>

        <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
          {/* 1. NORMAL vs ANOMALY Distribution */}
          <div className="border border-slate-200 rounded-xl bg-white p-6">
            <h3 className="text-sm font-semibold text-slate-900">1. NORMAL vs ANOMALY Class Distribution</h3>
            <p className="mt-1 text-xs text-slate-500">
              Before and after deduplicating identical log messages
            </p>
            <div className="mt-5 space-y-5">
              {[
                {
                  label: 'Raw Sampled Dataset',
                  normal: eda_summary.class_distribution.raw.NORMAL,
                  anomaly: eda_summary.class_distribution.raw.ANOMALY,
                },
                {
                  label: 'Cleaned & Deduplicated Dataset',
                  normal: eda_summary.class_distribution.cleaned_dedup.NORMAL,
                  anomaly: eda_summary.class_distribution.cleaned_dedup.ANOMALY,
                },
              ].map((row) => {
                const tot = row.normal + row.anomaly;
                const normPct = (row.normal / tot) * 100;
                const anomPct = (row.anomaly / tot) * 100;
                return (
                  <div key={row.label} className="space-y-1.5">
                    <div className="flex justify-between text-xs">
                      <span className="font-medium text-slate-800">{row.label}</span>
                      <span className="font-mono text-slate-600 tabular-nums">
                        {row.normal.toLocaleString()} Normal · {row.anomaly.toLocaleString()} Anomaly ({anomPct.toFixed(2)}%)
                      </span>
                    </div>
                    <div className="h-4 w-full bg-slate-100 rounded-md overflow-hidden flex">
                      <div
                        className="h-full bg-slate-700"
                        style={{ width: `${normPct}%` }}
                        title={`NORMAL: ${row.normal}`}
                      />
                      <div
                        className="h-full bg-orange-600"
                        style={{ width: `${anomPct}%` }}
                        title={`ANOMALY: ${row.anomaly}`}
                      />
                    </div>
                  </div>
                );
              })}
              <div className="flex items-center gap-5 text-xs text-slate-600 pt-1">
                <span className="inline-flex items-center gap-1.5">
                  <span className="w-3 h-3 rounded-sm bg-slate-700 inline-block" /> NORMAL
                </span>
                <span className="inline-flex items-center gap-1.5">
                  <span className="w-3 h-3 rounded-sm bg-orange-600 inline-block" /> ANOMALY
                </span>
              </div>
            </div>
          </div>

          {/* 2. Log Severity Distribution */}
          <div className="border border-slate-200 rounded-xl bg-white p-6">
            <h3 className="text-sm font-semibold text-slate-900">2. Log Severity Distribution</h3>
            <p className="mt-1 text-xs text-slate-500">
              Notice FATAL includes both NORMAL register dumps and ANOMALY failures
            </p>
            <div className="mt-4 space-y-3">
              {eda_summary.severity_distribution.map((s) => (
                <div key={s.level} className="space-y-1">
                  <div className="flex justify-between text-xs">
                    <span className="font-mono font-medium text-slate-800">{s.level}</span>
                    <span className="font-mono text-slate-600 tabular-nums">
                      {s.normal.toLocaleString()} Normal · {s.anomaly.toLocaleString()} Anomaly
                    </span>
                  </div>
                  <div className="h-3 bg-slate-100 rounded overflow-hidden flex">
                    <div
                      className="h-full bg-slate-700"
                      style={{ width: `${(s.normal / maxSevTotal) * 100}%` }}
                    />
                    <div
                      className="h-full bg-orange-600"
                      style={{ width: `${(s.anomaly / maxSevTotal) * 100}%` }}
                    />
                  </div>
                </div>
              ))}
            </div>
          </div>

          {/* 3. Message Length Numerical Feature Distribution */}
          <div className="border border-slate-200 rounded-xl bg-white p-6">
            <h3 className="text-sm font-semibold text-slate-900">3. Message Length Distribution (Characters)</h3>
            <p className="mt-1 text-xs text-slate-500">
              Mean length: {eda_summary.numeric_stats.normal_avg_len} chars (NORMAL) vs {eda_summary.numeric_stats.anomaly_avg_len} chars (ANOMALY)
            </p>
            <div className="mt-4 space-y-2.5">
              {eda_summary.message_length_distribution.map((b) => (
                <div key={b.range} className="grid grid-cols-12 items-center gap-2 text-xs">
                  <div className="col-span-3 font-mono text-slate-700">{b.range} ch</div>
                  <div className="col-span-9 space-y-1">
                    <div className="flex items-center gap-2">
                      <div
                        className="h-2 bg-slate-700 rounded"
                        style={{ width: `${Math.max((b.normal / maxLenCount) * 85, b.normal > 0 ? 2 : 0)}%` }}
                      />
                      <span className="font-mono text-[11px] text-slate-500 tabular-nums">{b.normal}</span>
                    </div>
                    <div className="flex items-center gap-2">
                      <div
                        className="h-2 bg-orange-600 rounded"
                        style={{ width: `${Math.max((b.anomaly / maxLenCount) * 85, b.anomaly > 0 ? 2 : 0)}%` }}
                      />
                      <span className="font-mono text-[11px] text-orange-700 tabular-nums">{b.anomaly}</span>
                    </div>
                  </div>
                </div>
              ))}
            </div>
          </div>

          {/* 4. Missing Value Summary */}
          <div className="border border-slate-200 rounded-xl bg-white p-6">
            <h3 className="text-sm font-semibold text-slate-900">4. Missing Value Audit (Raw Sample)</h3>
            <p className="mt-1 text-xs text-slate-500">
              Column-level completeness check across all {eda_summary.raw_records.toLocaleString()} raw sampled rows
            </p>
            <div className="mt-4 overflow-x-auto">
              <table className="w-full text-left text-xs border-collapse">
                <thead>
                  <tr className="border-b border-slate-200 text-slate-500">
                    <th className="py-2 pr-3">Column</th>
                    <th className="py-2 px-3 text-right">Missing Count</th>
                    <th className="py-2 pl-3 text-right">Handling Action</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100">
                  {eda_summary.missing_value_summary.map((m) => (
                    <tr key={m.column}>
                      <td className="py-1.5 pr-3 font-mono text-slate-800">{m.column}</td>
                      <td
                        className={`py-1.5 px-3 font-mono text-right tabular-nums ${
                          m.missing_count > 0 ? 'text-orange-600 font-semibold' : 'text-slate-500'
                        }`}
                      >
                        {m.missing_count}
                      </td>
                      <td className="py-1.5 pl-3 text-right text-slate-600">
                        {m.missing_count > 0 ? 'Dropped incomplete lines' : 'Complete'}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        </div>

        {/* 5. Frequent Log Patterns */}
        <div className="border border-slate-200 rounded-xl bg-white p-6">
          <h3 className="text-sm font-semibold text-slate-900">5. Most Frequent Normalized Log Patterns</h3>
          <p className="mt-1 text-xs text-slate-500">
            Top 12 recurring log templates after masking variable IPs, hex values, and numeric IDs
          </p>
          <div className="mt-4 space-y-2.5">
            {eda_summary.frequent_patterns.map((p, idx) => (
              <div key={idx} className="space-y-1">
                <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-1 text-xs">
                  <span className="font-mono text-slate-800 truncate max-w-3xl">{p.pattern}</span>
                  <span className="font-mono text-slate-600 tabular-nums shrink-0">
                    {p.count.toLocaleString()} total ({p.anomaly_count} anomaly)
                  </span>
                </div>
                <div className="h-2 bg-slate-100 rounded overflow-hidden flex">
                  <div
                    className="h-full bg-slate-700"
                    style={{ width: `${(p.normal_count / maxPatternCount) * 100}%` }}
                  />
                  <div
                    className="h-full bg-orange-600"
                    style={{ width: `${(p.anomaly_count / maxPatternCount) * 100}%` }}
                  />
                </div>
              </div>
            ))}
          </div>
        </div>
      </section>
    </div>
  );
};
