import React from 'react';
import { ModelArtifacts } from '../types/logTracer';

interface AcademicInterpretationViewProps {
  artifacts: ModelArtifacts | null;
}

export const AcademicInterpretationView: React.FC<AcademicInterpretationViewProps> = ({
  artifacts,
}) => {
  if (!artifacts) {
    return (
      <div className="border border-slate-200 rounded-xl bg-white p-10 text-center text-sm text-slate-500">
        Loading academic project documentation...
      </div>
    );
  }

  const { model_info, eda_summary, diversity_analysis, error_analysis, hyperparameter_tuning } =
    artifacts;
  const evalM = model_info.evaluation_metrics;

  const sections = [
    {
      title: '1. Problem Definition',
      body: 'Server and cluster logs capture operational diagnostics at high volume, making manual inspection error-prone. Log Tracer formulates per-record anomaly detection as a supervised binary classification task that classifies each extracted log line as NORMAL (0) or ANOMALY (1) from uploaded server log PDFs.',
    },
    {
      title: '2. Dataset Selection & Inspection',
      body: `LogHub HDFS_2k was inspected first but lacked per-record labels (HDFS_v1 labels apply to block traces rather than individual lines). Therefore, LogHub BGL (Blue Gene/L) was selected as the verified alternative. A deterministic 1-in-200 uniform stride across 4,747,963 raw lines produced ${eda_summary.raw_records.toLocaleString()} genuine records (${eda_summary.class_distribution.raw.NORMAL.toLocaleString()} NORMAL, ${eda_summary.class_distribution.raw.ANOMALY.toLocaleString()} ANOMALY).`,
    },
    {
      title: '3. Preprocessing & Data Leakage Prevention',
      body: `We removed ${eda_summary.missing_removed} malformed rows with missing Content and deduplicated ${eda_summary.duplicates_removed.toLocaleString()} exact (Level, Component, Content) repeats, leaving ${eda_summary.after_dedup_records.toLocaleString()} unique records (${eda_summary.class_distribution.cleaned_dedup.NORMAL.toLocaleString()} NORMAL, ${eda_summary.class_distribution.cleaned_dedup.ANOMALY.toLocaleString()} ANOMALY). An 80/20 stratified train/test split (${model_info.train_record_count.toLocaleString()} / ${model_info.test_record_count.toLocaleString()}) was performed prior to fitting any transformers.`,
    },
    {
      title: '4. Feature Engineering',
      body: `A unified scikit-learn LogFeatureTransformer extracts ${model_info.feature_count} features combining sublinear TF-IDF unigrams/bigrams on normalized log messages (masking IPs, hex addresses, and numbers) with 25 structured numerical features: message length, word count, digit ratio, punctuation count, severity score, keyword indicators, timestamp hour/off-hours flags, component flags, and training-corpus pattern frequency.`,
    },
    {
      title: '5. Machine Learning Algorithms Compared',
      body: 'Five distinct model families were evaluated under the identical preprocessing pipeline: Logistic Regression (linear baseline), Decision Tree (non-linear rule tree), Random Forest (bagging ensemble), Gradient Boosting (sequential boosting), and Calibrated Linear SVM (maximum-margin classifier well suited to sparse TF-IDF spaces).',
    },
    {
      title: '6. Model Comparison & Cross-Validation',
      body: 'Every model was assessed using 5-fold Stratified Cross-Validation on the training split and evaluated on the held-out test split using Accuracy, Precision, Recall, F1-score, ROC-AUC, and Confusion Matrix.',
    },
    {
      title: '7. Hyperparameter Tuning',
      body: hyperparameter_tuning
        .map(
          (t) =>
            `${t.model} GridSearchCV tested ${JSON.stringify(t.parameters_tested)} -> best CV F1 ${(t.best_cv_f1 * 100).toFixed(2)}% (Test F1 improved from ${(t.before_test.f1_score * 100).toFixed(2)}% to ${(t.after_test.f1_score * 100).toFixed(2)}%).`
        )
        .join(' '),
    },
    {
      title: '8. Ensemble Learning & Model Diversity',
      body: `A Soft Voting Ensemble combined Tuned Logistic Regression, Tuned Random Forest, Gradient Boosting, and Calibrated Linear SVM by averaging predicted class probabilities. Across the 5 base models on ${diversity_analysis.total_test_records.toLocaleString()} test records, ${diversity_analysis.disagreement_record_count} records (${diversity_analysis.disagreement_rate_pct}%) showed classifier disagreement. ${diversity_analysis.ensemble_comparison_note}`,
    },
    {
      title: '9. Explainability',
      body: 'Tree-based feature importances and Logistic Regression TF-IDF weights identify which log tokens (such as sever/interrupt/ciostream terms) and structural features (such as severity score and message length) most influenced predictions. Supporting evidence accompanies each uploaded PDF record as an interpretable correlation signal rather than causal root-cause proof.',
    },
    {
      title: '10. Error Analysis',
      body: `On the held-out test set, ${error_analysis.selected_model} achieved ${error_analysis.true_negatives} True Negatives, ${error_analysis.true_positives} True Positives, ${error_analysis.false_positives} False Positives, and ${error_analysis.false_negatives} False Negatives. Inspecting the missed anomalies highlights rare or terse failure phrases (such as "Microloader Assertion") that had limited representation in training.`,
    },
    {
      title: '11. Final Model Selection & Persistence',
      body: `${model_info.model_name} (v${model_info.model_version}) was selected based on actual held-out Test F1 (${(evalM.f1_score * 100).toFixed(2)}%), Precision (${(evalM.precision * 100).toFixed(2)}%), Recall (${(evalM.recall * 100).toFixed(2)}%), and ROC-AUC (${evalM.roc_auc.toFixed(4)}). The complete pipeline is serialized with Joblib and loaded once at backend startup.`,
    },
    {
      title: '12. Limitations & Conclusion',
      body: 'Because the model was trained on labeled LogHub BGL system logs, log formats from completely unrelated applications or unseen failure terminology may require domain-specific retraining. Uploaded PDF predictions are inference estimates intended to assist engineers, not verified ground truth. Overall, Log Tracer demonstrates a complete, leak-free, end-to-end ML workflow from raw data inspection to production PDF inference and reporting.',
    },
  ];

  return (
    <div className="border border-slate-200 rounded-xl bg-white p-6 md:p-8 space-y-6">
      <div className="border-b border-slate-200 pb-5">
        <h2 className="text-xl font-bold text-slate-900">
          Final Academic Interpretation & Workflow Documentation
        </h2>
        <p className="mt-1 text-sm text-slate-600">
          Concise summary of every stage in the LOG TRACER Machine Learning lifecycle, backed by measured evaluation results.
        </p>
      </div>

      <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
        {sections.map((sec) => (
          <div key={sec.title} className="border-b border-slate-100 pb-5">
            <h3 className="text-sm font-semibold text-orange-700">{sec.title}</h3>
            <p className="mt-1.5 text-sm text-slate-700 leading-relaxed">{sec.body}</p>
          </div>
        ))}
      </div>
    </div>
  );
};
