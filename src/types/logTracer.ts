export interface PredictedLogRecord {
  record_index: number;
  raw_line: string;
  level: string;
  component: string;
  time_str: string;
  content: string;
  predicted_label: 'NORMAL' | 'ANOMALY';
  is_prediction: boolean;
  ground_truth_verified: boolean;
  anomaly_probability: number;
  confidence: number;
  evidence: string[];
}

export interface AnalysisResult {
  analysis_id?: number;
  id?: number;
  filename: string;
  file_size_bytes: number;
  extraction_method: string;
  page_count: number;
  total_records: number;
  normal_count: number;
  anomaly_count: number;
  anomaly_percentage: number;
  model_name: string;
  model_version: string;
  created_at: string;
  records: PredictedLogRecord[];
}

export interface HistorySummaryItem {
  id: number;
  filename: string;
  file_size_bytes: number;
  extraction_method: string;
  page_count: number;
  total_records: number;
  normal_count: number;
  anomaly_count: number;
  anomaly_percentage: number;
  model_name: string;
  model_version: string;
  created_at: string;
}

export interface HistoryOverview {
  total_uploaded_files: number;
  total_processed_records: number;
  total_normal_count: number;
  total_anomaly_count: number;
}

export interface HistoryResponse {
  overview: HistoryOverview;
  history: HistorySummaryItem[];
}

export interface MetricBlock {
  accuracy: number;
  precision: number;
  recall: number;
  f1_score: number;
  roc_auc: number;
  confusion_matrix?: number[][];
  classification_report?: Record<string, Record<string, number> | number>;
}

export interface ModelComparisonEntry {
  name: string;
  rationale: string;
  cv_mean: MetricBlock;
  cv_std: { f1_score: number; roc_auc: number };
  test_metrics: MetricBlock;
}

export interface TuningEntry {
  model: string;
  parameters_tested: Record<string, unknown[]>;
  best_params: Record<string, unknown>;
  best_cv_f1: number;
  before_test: MetricBlock;
  after_test: MetricBlock;
}

export interface EdaSummary {
  raw_records: number;
  after_missing_drop: number;
  after_dedup_records: number;
  missing_removed: number;
  duplicates_removed: number;
  class_distribution: {
    raw: { NORMAL: number; ANOMALY: number };
    cleaned_dedup: { NORMAL: number; ANOMALY: number };
  };
  missing_value_summary: { column: string; missing_count: number }[];
  severity_distribution: { level: string; normal: number; anomaly: number; total: number }[];
  frequent_patterns: { pattern: string; count: number; anomaly_count: number; normal_count: number }[];
  message_length_distribution: { range: string; normal: number; anomaly: number }[];
  numeric_stats: {
    normal_avg_len: number;
    anomaly_avg_len: number;
    normal_median_len: number;
    anomaly_median_len: number;
  };
}

export interface DiversityAnalysis {
  total_test_records: number;
  unanimous_agreement_count: number;
  disagreement_record_count: number;
  disagreement_rate_pct: number;
  pairwise_disagreements: {
    model_a: string;
    model_b: string;
    disagreement_count: number;
    disagreement_pct: number;
  }[];
  sample_disagreements: {
    level: string;
    component: string;
    content: string;
    actual_label: string;
    model_votes: Record<string, string>;
  }[];
  ensemble_comparison_note: string;
}

export interface ExplainabilityData {
  top_tree_features: { feature: string; importance: number }[];
  top_anomaly_tfidf_terms: { term: string; weight: number }[];
  top_normal_tfidf_terms: { term: string; weight: number }[];
  caveat: string;
}

export interface ErrorExample {
  level: string;
  component: string;
  content: string;
  actual: string;
  predicted: string;
  anomaly_probability: number;
}

export interface ErrorAnalysis {
  selected_model: string;
  total_test_samples: number;
  true_negatives: number;
  false_positives: number;
  false_negatives: number;
  true_positives: number;
  false_positive_examples: ErrorExample[];
  false_negative_examples: ErrorExample[];
  true_positive_examples: ErrorExample[];
  true_negative_examples: ErrorExample[];
  common_false_positive_patterns: { pattern: string; count: number }[];
  common_false_negative_patterns: { pattern: string; count: number }[];
}

export interface ModelArtifacts {
  model_info: {
    model_name: string;
    model_version: string;
    trained_at: string;
    dataset_name: string;
    dataset_source_url: string;
    raw_record_count: number;
    cleaned_record_count: number;
    train_record_count: number;
    test_record_count: number;
    feature_count: number;
    selected_parameters: Record<string, unknown>;
    evaluation_metrics: MetricBlock;
    cv_metrics: MetricBlock;
  };
  dataset_inspection: {
    dataset_selection_note: string;
    source_name: string;
    source_url: string;
    loghub_repo: string;
    total_source_lines: number;
    sampling_strategy: string;
    raw_record_count: number;
    malformed_incomplete_lines: number;
    columns: string[];
    missing_values_per_column: Record<string, number>;
    exact_row_duplicates: number;
    duplicate_message_contents: number;
    binary_label_distribution: Record<string, number>;
    top_alert_labels: Record<string, number>;
    severity_distribution: Record<string, number>;
    component_distribution: Record<string, number>;
  };
  eda_summary: EdaSummary;
  model_comparison: ModelComparisonEntry[];
  hyperparameter_tuning: TuningEntry[];
  diversity_analysis: DiversityAnalysis;
  explainability: ExplainabilityData;
  error_analysis: ErrorAnalysis;
}
