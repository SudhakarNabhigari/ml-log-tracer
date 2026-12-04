import React from 'react';
import { ModelArtifacts } from '../types/logTracer';

interface MlPipelineResearchViewProps {
  artifacts: ModelArtifacts | null;
}

export const MlPipelineResearchView: React.FC<MlPipelineResearchViewProps> = ({ artifacts }) => {
  if (!artifacts) {
    return (
      <div className="border border-slate-200 rounded-xl bg-white p-10 text-center text-sm text-slate-500">
        Loading ML pipeline evaluation, tuning, ensemble, and error analysis...
      </div>
    );
  }

  const {
    model_info,
    model_comparison,
    hyperparameter_tuning,
    diversity_analysis,
    explainability,
    error_analysis,
  } = artifacts;

  const maxTreeImp = Math.max(...explainability.top_tree_features.map((f) => f.importance), 0.0001);
  const maxTermWeight = Math.max(
    ...explainability.top_anomaly_tfidf_terms.map((t) => Math.abs(t.weight)),
    ...explainability.top_normal_tfidf_terms.map((t) => Math.abs(t.weight)),
    0.0001
  );

  return (
    <div className="space-y-8">
      {/* 1. Model Comparison Table */}
      <section className="border border-slate-200 rounded-xl bg-white overflow-hidden">
        <div className="p-6 border-b border-slate-200">
          <h2 className="text-lg font-semibold text-slate-900">
            Model Comparison & 5-Fold Cross-Validation
          </h2>
          <p className="mt-1 text-xs text-slate-500">
            All candidate models trained and evaluated on the identical 80/20 stratified split and leak-free TF-IDF + structured log pipeline.
          </p>
        </div>
        <div className="overflow-x-auto">
          <table className="w-full text-left border-collapse text-xs">
            <thead>
              <tr className="border-b border-slate-200 bg-slate-50 text-slate-600 font-semibold">
                <th className="py-3 px-4">Model</th>
                <th className="py-3 px-4 text-right">5-Fold CV F1</th>
                <th className="py-3 px-4 text-right">Test Accuracy</th>
                <th className="py-3 px-4 text-right">Test Precision</th>
                <th className="py-3 px-4 text-right">Test Recall</th>
                <th className="py-3 px-4 text-right">Test F1</th>
                <th className="py-3 px-4 text-right">ROC-AUC</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100">
              {model_comparison.map((m) => {
                const isBest = m.name === model_info.model_name;
                return (
                  <tr key={m.name} className={isBest ? 'bg-orange-50/60' : 'hover:bg-slate-50'}>
                    <td className="py-3 px-4">
                      <div className="font-semibold text-slate-900">
                        {m.name}
                        {isBest && (
                          <span className="ml-2 text-[11px] font-semibold text-orange-700">
                            · Selected Best
                          </span>
                        )}
                      </div>
                      <div className="text-[11px] text-slate-500 mt-0.5">{m.rationale}</div>
                    </td>
                    <td className="py-3 px-4 font-mono text-right tabular-nums text-slate-800">
                      {(m.cv_mean.f1_score * 100).toFixed(2)}%
                    </td>
                    <td className="py-3 px-4 font-mono text-right tabular-nums text-slate-800">
                      {(m.test_metrics.accuracy * 100).toFixed(2)}%
                    </td>
                    <td className="py-3 px-4 font-mono text-right tabular-nums text-slate-800">
                      {(m.test_metrics.precision * 100).toFixed(2)}%
                    </td>
                    <td className="py-3 px-4 font-mono text-right tabular-nums text-slate-800">
                      {(m.test_metrics.recall * 100).toFixed(2)}%
                    </td>
                    <td className="py-3 px-4 font-mono font-bold text-right tabular-nums text-orange-700">
                      {(m.test_metrics.f1_score * 100).toFixed(2)}%
                    </td>
                    <td className="py-3 px-4 font-mono text-right tabular-nums text-slate-800">
                      {m.test_metrics.roc_auc.toFixed(4)}
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </section>

      {/* 2. Hyperparameter Tuning */}
      <section className="border border-slate-200 rounded-xl bg-white p-6">
        <h3 className="text-base font-semibold text-slate-900">Hyperparameter Tuning (GridSearchCV)</h3>
        <p className="mt-1 text-xs text-slate-500">
          5-fold Stratified CV optimizing Anomaly F1-score inside the preprocessing pipeline
        </p>
        <div className="mt-4 grid grid-cols-1 lg:grid-cols-2 gap-6">
          {hyperparameter_tuning.map((t) => (
            <div key={t.model} className="border border-slate-200 rounded-lg p-4 space-y-3">
              <div className="flex items-center justify-between">
                <span className="font-semibold text-sm text-slate-900">{t.model}</span>
                <span className="font-mono text-xs text-orange-700 font-semibold tabular-nums">
                  Best CV F1: {(t.best_cv_f1 * 100).toFixed(2)}%
                </span>
              </div>
              <div className="text-xs text-slate-600">
                <div>
                  <span className="font-medium text-slate-700">Best Parameters: </span>
                  <span className="font-mono text-slate-900">{JSON.stringify(t.best_params)}</span>
                </div>
                <div className="mt-1">
                  <span className="font-medium text-slate-700">Grid Tested: </span>
                  <span className="font-mono text-slate-500">{JSON.stringify(t.parameters_tested)}</span>
                </div>
              </div>
              <div className="grid grid-cols-2 gap-3 pt-2 border-t border-slate-100 text-xs">
                <div>
                  <div className="text-slate-500">Before Tuning (Test F1)</div>
                  <div className="mt-0.5 font-mono font-semibold text-slate-800 tabular-nums">
                    {(t.before_test.f1_score * 100).toFixed(2)}%
                  </div>
                </div>
                <div>
                  <div className="text-slate-500">After Tuning (Test F1)</div>
                  <div className="mt-0.5 font-mono font-semibold text-emerald-700 tabular-nums">
                    {(t.after_test.f1_score * 100).toFixed(2)}%
                  </div>
                </div>
              </div>
            </div>
          ))}
        </div>
      </section>

      {/* 3. Ensemble Learning & Model Diversity */}
      <section className="border border-slate-200 rounded-xl bg-white p-6 space-y-4">
        <div>
          <h3 className="text-base font-semibold text-slate-900">
            Ensemble Learning & Model Diversity Analysis
          </h3>
          <p className="mt-1 text-xs text-slate-600 leading-relaxed">
            {diversity_analysis.ensemble_comparison_note}
          </p>
        </div>

        <div className="grid grid-cols-3 gap-4 border-y border-slate-100 py-4 text-xs">
          <div>
            <div className="text-slate-500">Test Set Records</div>
            <div className="mt-1 text-xl font-bold font-mono text-slate-900 tabular-nums">
              {diversity_analysis.total_test_records.toLocaleString()}
            </div>
          </div>
          <div>
            <div className="text-slate-500">Unanimous 5-Model Agreement</div>
            <div className="mt-1 text-xl font-bold font-mono text-emerald-700 tabular-nums">
              {diversity_analysis.unanimous_agreement_count.toLocaleString()}
            </div>
          </div>
          <div>
            <div className="text-slate-500">Records With Disagreement</div>
            <div className="mt-1 text-xl font-bold font-mono text-orange-600 tabular-nums">
              {diversity_analysis.disagreement_record_count} ({diversity_analysis.disagreement_rate_pct}%)
            </div>
          </div>
        </div>

        {diversity_analysis.sample_disagreements.length > 0 && (
          <div>
            <h4 className="text-xs font-semibold text-slate-700 mb-2">
              Sample Test Log Records Where Classifiers Disagreed
            </h4>
            <div className="overflow-x-auto">
              <table className="w-full text-left border-collapse text-xs">
                <thead>
                  <tr className="border-b border-slate-200 text-slate-500">
                    <th className="py-2 pr-3">Log Record</th>
                    <th className="py-2 px-3">Actual</th>
                    <th className="py-2 pl-3">Model Votes</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100">
                  {diversity_analysis.sample_disagreements.slice(0, 5).map((ex, i) => (
                    <tr key={i}>
                      <td className="py-2.5 pr-3 font-mono text-slate-800 max-w-md break-all">
                        [{ex.level}] {ex.content}
                      </td>
                      <td className="py-2.5 px-3 font-semibold text-slate-900 whitespace-nowrap">
                        {ex.actual_label}
                      </td>
                      <td className="py-2.5 pl-3 text-[11px] text-slate-600">
                        {Object.entries(ex.model_votes)
                          .map(([k, v]) => `${k.split(' ')[0]}: ${v}`)
                          .join(' · ')}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        )}
      </section>

      {/* 4. Explainability */}
      <section className="border border-slate-200 rounded-xl bg-white p-6 space-y-5">
        <div>
          <h3 className="text-base font-semibold text-slate-900">
            Model Explainability (Feature Importance & TF-IDF Coefficients)
          </h3>
          <p className="mt-1 text-xs text-slate-500">{explainability.caveat}</p>
        </div>

        <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
          <div>
            <h4 className="text-xs font-semibold text-slate-700 mb-3">
              Top Random Forest Features (Gini Importance)
            </h4>
            <div className="space-y-2">
              {explainability.top_tree_features.slice(0, 10).map((f) => (
                <div key={f.feature} className="space-y-1">
                  <div className="flex justify-between text-xs">
                    <span className="font-mono text-slate-800">{f.feature}</span>
                    <span className="font-mono text-slate-600 tabular-nums">
                      {f.importance.toFixed(4)}
                    </span>
                  </div>
                  <div className="h-2 bg-slate-100 rounded overflow-hidden">
                    <div
                      className="h-full bg-orange-600 rounded"
                      style={{ width: `${(f.importance / maxTreeImp) * 100}%` }}
                    />
                  </div>
                </div>
              ))}
            </div>
          </div>

          <div>
            <h4 className="text-xs font-semibold text-slate-700 mb-3">
              Top Predictive TF-IDF Terms (Logistic Regression Weights)
            </h4>
            <div className="space-y-2">
              {explainability.top_anomaly_tfidf_terms.slice(0, 6).map((t) => (
                <div key={t.term} className="flex items-center gap-3 text-xs">
                  <span className="w-36 font-mono text-slate-800 truncate">{t.term}</span>
                  <div className="flex-1 h-2 bg-slate-100 rounded overflow-hidden">
                    <div
                      className="h-full bg-red-600 rounded"
                      style={{ width: `${(Math.abs(t.weight) / maxTermWeight) * 100}%` }}
                    />
                  </div>
                  <span className="w-16 font-mono text-right text-red-700 tabular-nums">
                    +{t.weight.toFixed(2)}
                  </span>
                </div>
              ))}
              {explainability.top_normal_tfidf_terms.slice(0, 4).map((t) => (
                <div key={t.term} className="flex items-center gap-3 text-xs">
                  <span className="w-36 font-mono text-slate-800 truncate">{t.term}</span>
                  <div className="flex-1 h-2 bg-slate-100 rounded overflow-hidden">
                    <div
                      className="h-full bg-emerald-600 rounded"
                      style={{ width: `${(Math.abs(t.weight) / maxTermWeight) * 100}%` }}
                    />
                  </div>
                  <span className="w-16 font-mono text-right text-emerald-700 tabular-nums">
                    {t.weight.toFixed(2)}
                  </span>
                </div>
              ))}
            </div>
          </div>
        </div>
      </section>

      {/* 5. Error Analysis */}
      <section className="border border-slate-200 rounded-xl bg-white p-6 space-y-4">
        <div>
          <h3 className="text-base font-semibold text-slate-900">
            Error Analysis ({error_analysis.selected_model})
          </h3>
          <p className="mt-1 text-xs text-slate-500">
            Actual held-out test set breakdown: {error_analysis.true_negatives} TN · {error_analysis.true_positives} TP · {error_analysis.false_positives} FP · {error_analysis.false_negatives} FN
          </p>
        </div>

        <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
          <div className="border border-slate-200 rounded-lg p-4">
            <h4 className="text-xs font-semibold text-slate-900">
              False Positives ({error_analysis.false_positives})
            </h4>
            {error_analysis.false_positive_examples.length === 0 ? (
              <p className="mt-2 text-xs text-slate-600">
                Zero false positives occurred on the test split (100% precision on test anomalies).
              </p>
            ) : (
              <div className="mt-2 space-y-2">
                {error_analysis.false_positive_examples.map((ex, i) => (
                  <div key={i} className="text-xs font-mono text-slate-700 border-t border-slate-100 pt-2">
                    [{ex.level}] {ex.content} (p={ex.anomaly_probability})
                  </div>
                ))}
              </div>
            )}
          </div>

          <div className="border border-slate-200 rounded-lg p-4">
            <h4 className="text-xs font-semibold text-slate-900">
              False Negatives ({error_analysis.false_negatives})
            </h4>
            {error_analysis.false_negative_examples.length === 0 ? (
              <p className="mt-2 text-xs text-slate-600">
                Zero false negatives occurred on the test split.
              </p>
            ) : (
              <div className="mt-2 space-y-2">
                {error_analysis.false_negative_examples.map((ex, i) => (
                  <div key={i} className="text-xs border-t border-slate-100 pt-2">
                    <div className="font-mono text-slate-900">
                      [{ex.level} · {ex.component}] {ex.content}
                    </div>
                    <div className="text-[11px] text-slate-500 mt-0.5 font-mono">
                      Actual: {ex.actual} · Predicted: {ex.predicted} · Anomaly Prob: {(ex.anomaly_probability * 100).toFixed(2)}%
                    </div>
                  </div>
                ))}
              </div>
            )}
          </div>
        </div>
      </section>
    </div>
  );
};
