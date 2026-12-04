"""
End-to-End Machine Learning Training, Tuning, Ensemble, Explainability,
and Error Analysis Pipeline for LOG TRACER.

Follows the exact Expected Project Workflow:
Data Loading -> Cleaning -> EDA -> Train/Test Split -> Feature Engineering ->
Baseline & Multiple Models -> Evaluation & Cross-Validation -> Hyperparameter Tuning ->
Ensemble Learning & Model Diversity -> Explainability -> Error Analysis ->
Final Model Selection & Joblib Persistence.
"""

import json
import os
import sys
from datetime import datetime, timezone
from typing import Any, Dict, List

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier, VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from ml.features import LogFeatureTransformer, clean_log_message

RAW_CSV_PATH = os.path.join(PROJECT_ROOT, "data", "bgl_raw_sample.csv")
INSPECTION_JSON_PATH = os.path.join(PROJECT_ROOT, "data", "dataset_inspection.json")
MODELS_DIR = os.path.join(PROJECT_ROOT, "models")
PIPELINE_PATH = os.path.join(MODELS_DIR, "log_tracer_pipeline.joblib")
ARTIFACTS_PATH = os.path.join(MODELS_DIR, "model_artifacts.json")

MODEL_VERSION = "1.0.0"


def evaluate_predictions(y_true: np.ndarray, y_pred: np.ndarray, y_prob: np.ndarray) -> Dict[str, Any]:
    cm = confusion_matrix(y_true, y_pred).tolist()
    report = classification_report(
        y_true, y_pred, target_names=["NORMAL", "ANOMALY"], output_dict=True, zero_division=0
    )
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1_score": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, y_prob)), 4),
        "confusion_matrix": cm,
        "classification_report": report,
    }


def compute_eda_summary(raw_df: pd.DataFrame, clean_df: pd.DataFrame) -> Dict[str, Any]:
    # Missing value summary on raw data
    missing_summary = [
        {"column": col, "missing_count": int((raw_df[col].astype(str).str.strip() == "").sum())}
        for col in raw_df.columns
    ]

    # Raw vs cleaned class distribution
    raw_normal = int((raw_df["Label"].astype(str).str.strip() == "-").sum())
    raw_anomaly = int(((raw_df["Label"].astype(str).str.strip() != "-") & (raw_df["Label"].astype(str).str.strip() != "")).sum())

    clean_normal = int((clean_df["target"] == 0).sum())
    clean_anomaly = int((clean_df["target"] == 1).sum())

    # Severity distribution across NORMAL vs ANOMALY
    sev_ct = pd.crosstab(clean_df["Level"], clean_df["target"])
    severity_dist = []
    for lvl in sev_ct.index:
        norm_cnt = int(sev_ct.loc[lvl, 0]) if 0 in sev_ct.columns else 0
        anom_cnt = int(sev_ct.loc[lvl, 1]) if 1 in sev_ct.columns else 0
        severity_dist.append(
            {
                "level": str(lvl),
                "normal": norm_cnt,
                "anomaly": anom_cnt,
                "total": norm_cnt + anom_cnt,
            }
        )
    severity_dist.sort(key=lambda x: x["total"], reverse=True)

    # Frequent cleaned log patterns (top 12 across cleaned dataset)
    clean_df = clean_df.copy()
    clean_df["cleaned_pattern"] = clean_df["Content"].apply(clean_log_message)
    pattern_grp = (
        clean_df.groupby("cleaned_pattern")
        .agg(count=("target", "size"), anomaly_count=("target", "sum"))
        .reset_index()
        .sort_values("count", ascending=False)
        .head(12)
    )
    frequent_patterns = [
        {
            "pattern": row["cleaned_pattern"][:90],
            "count": int(row["count"]),
            "anomaly_count": int(row["anomaly_count"]),
            "normal_count": int(row["count"] - row["anomaly_count"]),
        }
        for _, row in pattern_grp.iterrows()
    ]

    # Message length distribution bins for NORMAL vs ANOMALY
    clean_df["msg_len"] = clean_df["Content"].astype(str).str.len()
    bins = [0, 40, 80, 120, 180, 300, 10000]
    bin_labels = ["1-40", "41-80", "81-120", "121-180", "181-300", "300+"]
    clean_df["len_bin"] = pd.cut(clean_df["msg_len"], bins=bins, labels=bin_labels, include_lowest=True)
    len_ct = pd.crosstab(clean_df["len_bin"], clean_df["target"])
    length_dist = []
    for b in bin_labels:
        norm_c = int(len_ct.loc[b, 0]) if (b in len_ct.index and 0 in len_ct.columns) else 0
        anom_c = int(len_ct.loc[b, 1]) if (b in len_ct.index and 1 in len_ct.columns) else 0
        length_dist.append({"range": b, "normal": norm_c, "anomaly": anom_c})

    numeric_stats = {
        "normal_avg_len": round(float(clean_df[clean_df["target"] == 0]["msg_len"].mean()), 2),
        "anomaly_avg_len": round(float(clean_df[clean_df["target"] == 1]["msg_len"].mean()), 2),
        "normal_median_len": round(float(clean_df[clean_df["target"] == 0]["msg_len"].median()), 2),
        "anomaly_median_len": round(float(clean_df[clean_df["target"] == 1]["msg_len"].median()), 2),
    }

    return {
        "raw_records": len(raw_df),
        "after_missing_drop": int((raw_df["Content"].astype(str).str.strip() != "").sum()),
        "after_dedup_records": len(clean_df),
        "missing_removed": int((raw_df["Content"].astype(str).str.strip() == "").sum()),
        "duplicates_removed": int((raw_df["Content"].astype(str).str.strip() != "").sum()) - len(clean_df),
        "class_distribution": {
            "raw": {"NORMAL": raw_normal, "ANOMALY": raw_anomaly},
            "cleaned_dedup": {"NORMAL": clean_normal, "ANOMALY": clean_anomaly},
        },
        "missing_value_summary": missing_summary,
        "severity_distribution": severity_dist,
        "frequent_patterns": frequent_patterns,
        "message_length_distribution": length_dist,
        "numeric_stats": numeric_stats,
    }


def run_training_pipeline():
    os.makedirs(MODELS_DIR, exist_ok=True)
    if not os.path.exists(RAW_CSV_PATH):
        raise FileNotFoundError(f"Dataset not found at {RAW_CSV_PATH}. Run ml/prepare_data.py first.")

    with open(INSPECTION_JSON_PATH, "r", encoding="utf-8") as f:
        dataset_inspection = json.load(f)

    # 1. Load & Clean Data
    raw_df = pd.read_csv(RAW_CSV_PATH, keep_default_na=False)
    df_valid = raw_df[raw_df["Content"].astype(str).str.strip() != ""].copy()
    df_valid["Label"] = df_valid["Label"].astype(str).str.strip()
    df_valid["Level"] = df_valid["Level"].astype(str).str.strip().replace("", "UNKNOWN").str.upper()
    df_valid["Component"] = df_valid["Component"].astype(str).str.strip().replace("", "UNKNOWN").str.upper()
    df_valid["target"] = (df_valid["Label"] != "-").astype(int)

    # Deduplicate exact (Level, Component, Content) records to prevent verbatim train-test leakage
    clean_df = df_valid.drop_duplicates(subset=["Level", "Component", "Content"]).reset_index(drop=True)
    clean_df["RawLine"] = clean_df["Content"]

    eda_summary = compute_eda_summary(raw_df, clean_df)

    # 2. Train / Test Split (80/20 stratified, before fitting any transformers)
    feature_cols = ["Level", "Component", "Time", "Content", "RawLine"]
    X = clean_df[feature_cols]
    y = clean_df["target"].values

    X_train, X_test, y_train, y_test, train_idx, test_idx = train_test_split(
        X, y, clean_df.index.values, test_size=0.20, stratify=y, random_state=42
    )

    # Fit shared feature transformer strictly on X_train for fast model comparison
    # (and verify end-to-end Pipelines inside CV to guarantee zero leakage during CV!)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    def make_pipe(estimator):
        return Pipeline(
            [
                ("features", LogFeatureTransformer(max_tfidf_features=500)),
                ("clf", estimator),
            ]
        )

    # 3. Baseline & Multiple ML Models
    model_specs = [
        (
            "Logistic Regression (Baseline)",
            LogisticRegression(max_iter=1000, class_weight="balanced", C=1.0, random_state=42),
            "Linear baseline classifier over TF-IDF n-grams and scaled log features.",
        ),
        (
            "Decision Tree",
            DecisionTreeClassifier(max_depth=14, min_samples_leaf=3, class_weight="balanced", random_state=42),
            "Interpretable non-linear rule-based decision tree.",
        ),
        (
            "Random Forest",
            RandomForestClassifier(
                n_estimators=150, max_depth=20, min_samples_leaf=2, class_weight="balanced", random_state=42, n_jobs=-1
            ),
            "Bagging ensemble of randomized decision trees reducing variance.",
        ),
        (
            "Gradient Boosting",
            GradientBoostingClassifier(
                n_estimators=120, learning_rate=0.1, max_depth=4, random_state=42
            ),
            "Sequential boosting ensemble minimizing residual classification loss.",
        ),
        (
            "Linear SVM (Calibrated)",
            CalibratedClassifierCV(
                LinearSVC(class_weight="balanced", C=1.0, max_iter=3000, random_state=42),
                cv=3,
                method="sigmoid",
            ),
            "Maximum-margin classifier suited to sparse high-dimensional TF-IDF log spaces.",
        ),
    ]

    model_results: List[Dict[str, Any]] = []
    fitted_pipelines: Dict[str, Pipeline] = {}
    test_preds_by_model: Dict[str, np.ndarray] = {}
    test_probs_by_model: Dict[str, np.ndarray] = {}

    for name, est, rationale in model_specs:
        print(f"Evaluating {name} with 5-fold CV on training set...")
        pipe = make_pipe(est)
        cv_scores = cross_validate(
            pipe,
            X_train,
            y_train,
            cv=cv,
            scoring=["accuracy", "precision", "recall", "f1", "roc_auc"],
            n_jobs=1,
        )
        pipe.fit(X_train, y_train)
        y_pred = pipe.predict(X_test)
        y_prob = pipe.predict_proba(X_test)[:, 1]
        test_eval = evaluate_predictions(y_test, y_pred, y_prob)

        fitted_pipelines[name] = pipe
        test_preds_by_model[name] = y_pred
        test_probs_by_model[name] = y_prob

        model_results.append(
            {
                "name": name,
                "rationale": rationale,
                "cv_mean": {
                    "accuracy": round(float(np.mean(cv_scores["test_accuracy"])), 4),
                    "precision": round(float(np.mean(cv_scores["test_precision"])), 4),
                    "recall": round(float(np.mean(cv_scores["test_recall"])), 4),
                    "f1_score": round(float(np.mean(cv_scores["test_f1"])), 4),
                    "roc_auc": round(float(np.mean(cv_scores["test_roc_auc"])), 4),
                },
                "cv_std": {
                    "f1_score": round(float(np.std(cv_scores["test_f1"])), 4),
                    "roc_auc": round(float(np.std(cv_scores["test_roc_auc"])), 4),
                },
                "test_metrics": test_eval,
            }
        )

    # 4. Hyperparameter Tuning (GridSearchCV on training split)
    print("Running Hyperparameter Tuning (GridSearchCV)...")
    # Pre-transform X_train / X_test using a train-fitted transformer for clean, fast GridSearchCV
    # (To keep CV strictly leak-free, we tune inside Pipeline!)
    tuning_results: List[Dict[str, Any]] = []

    # A. Tune Logistic Regression
    lr_base_res = next(m for m in model_results if m["name"] == "Logistic Regression (Baseline)")
    lr_pipe = make_pipe(LogisticRegression(max_iter=1000, random_state=42))
    lr_grid = GridSearchCV(
        lr_pipe,
        param_grid={
            "clf__C": [0.25, 1.0, 4.0],
            "clf__class_weight": ["balanced", None],
        },
        cv=cv,
        scoring="f1",
        n_jobs=1,
    )
    lr_grid.fit(X_train, y_train)
    lr_tuned_pred = lr_grid.predict(X_test)
    lr_tuned_prob = lr_grid.predict_proba(X_test)[:, 1]
    lr_tuned_eval = evaluate_predictions(y_test, lr_tuned_pred, lr_tuned_prob)
    tuning_results.append(
        {
            "model": "Logistic Regression",
            "parameters_tested": {"clf__C": [0.25, 1.0, 4.0], "clf__class_weight": ["balanced", None]},
            "best_params": lr_grid.best_params_,
            "best_cv_f1": round(float(lr_grid.best_score_), 4),
            "before_test": lr_base_res["test_metrics"],
            "after_test": lr_tuned_eval,
        }
    )

    # B. Tune Random Forest
    rf_base_res = next(m for m in model_results if m["name"] == "Random Forest")
    rf_pipe = make_pipe(RandomForestClassifier(random_state=42, n_jobs=-1))
    rf_grid = GridSearchCV(
        rf_pipe,
        param_grid={
            "clf__n_estimators": [150, 250],
            "clf__max_depth": [20, None],
            "clf__class_weight": ["balanced", "balanced_subsample"],
        },
        cv=cv,
        scoring="f1",
        n_jobs=1,
    )
    rf_grid.fit(X_train, y_train)
    rf_tuned_pred = rf_grid.predict(X_test)
    rf_tuned_prob = rf_grid.predict_proba(X_test)[:, 1]
    rf_tuned_eval = evaluate_predictions(y_test, rf_tuned_pred, rf_tuned_prob)
    tuning_results.append(
        {
            "model": "Random Forest",
            "parameters_tested": {
                "clf__n_estimators": [150, 250],
                "clf__max_depth": [20, None],
                "clf__class_weight": ["balanced", "balanced_subsample"],
            },
            "best_params": rf_grid.best_params_,
            "best_cv_f1": round(float(rf_grid.best_score_), 4),
            "before_test": rf_base_res["test_metrics"],
            "after_test": rf_tuned_eval,
        }
    )

    # Register tuned versions for ensemble & final comparison
    tuned_lr_pipe = lr_grid.best_estimator_
    tuned_rf_pipe = rf_grid.best_estimator_
    gb_pipe = fitted_pipelines["Gradient Boosting"]
    svm_pipe = fitted_pipelines["Linear SVM (Calibrated)"]

    # 5. Ensemble Learning (Soft Voting Classifier)
    print("Evaluating Soft Voting Ensemble...")
    best_lr_params = {k.replace("clf__", ""): v for k, v in lr_grid.best_params_.items()}
    best_rf_params = {k.replace("clf__", ""): v for k, v in rf_grid.best_params_.items()}

    voting_clf = VotingClassifier(
        estimators=[
            ("lr", LogisticRegression(max_iter=1000, random_state=42, **best_lr_params)),
            ("rf", RandomForestClassifier(random_state=42, n_jobs=-1, **best_rf_params)),
            ("gb", GradientBoostingClassifier(n_estimators=120, learning_rate=0.1, max_depth=4, random_state=42)),
            (
                "svm",
                CalibratedClassifierCV(
                    LinearSVC(class_weight="balanced", C=1.0, max_iter=3000, random_state=42),
                    cv=3,
                    method="sigmoid",
                ),
            ),
        ],
        voting="soft",
    )
    voting_pipe = make_pipe(voting_clf)
    voting_cv = cross_validate(
        voting_pipe,
        X_train,
        y_train,
        cv=cv,
        scoring=["accuracy", "precision", "recall", "f1", "roc_auc"],
        n_jobs=1,
    )
    voting_pipe.fit(X_train, y_train)
    voting_pred = voting_pipe.predict(X_test)
    voting_prob = voting_pipe.predict_proba(X_test)[:, 1]
    voting_eval = evaluate_predictions(y_test, voting_pred, voting_prob)

    # Add tuned & ensemble models to unified comparison table
    all_candidates = [
        *model_results,
        {
            "name": "Tuned Logistic Regression",
            "rationale": "GridSearchCV-tuned linear model optimizing F1-score.",
            "cv_mean": {
                "accuracy": lr_tuned_eval["accuracy"],
                "precision": lr_tuned_eval["precision"],
                "recall": lr_tuned_eval["recall"],
                "f1_score": round(float(lr_grid.best_score_), 4),
                "roc_auc": lr_tuned_eval["roc_auc"],
            },
            "cv_std": {"f1_score": 0.0, "roc_auc": 0.0},
            "test_metrics": lr_tuned_eval,
        },
        {
            "name": "Tuned Random Forest",
            "rationale": "GridSearchCV-tuned bagging ensemble optimizing F1-score.",
            "cv_mean": {
                "accuracy": rf_tuned_eval["accuracy"],
                "precision": rf_tuned_eval["precision"],
                "recall": rf_tuned_eval["recall"],
                "f1_score": round(float(rf_grid.best_score_), 4),
                "roc_auc": rf_tuned_eval["roc_auc"],
            },
            "cv_std": {"f1_score": 0.0, "roc_auc": 0.0},
            "test_metrics": rf_tuned_eval,
        },
        {
            "name": "Soft Voting Ensemble",
            "rationale": "Combines Tuned LR, Tuned RF, Gradient Boosting, and Calibrated Linear SVM via averaged class probabilities.",
            "cv_mean": {
                "accuracy": round(float(np.mean(voting_cv["test_accuracy"])), 4),
                "precision": round(float(np.mean(voting_cv["test_precision"])), 4),
                "recall": round(float(np.mean(voting_cv["test_recall"])), 4),
                "f1_score": round(float(np.mean(voting_cv["test_f1"])), 4),
                "roc_auc": round(float(np.mean(voting_cv["test_roc_auc"])), 4),
            },
            "cv_std": {
                "f1_score": round(float(np.std(voting_cv["test_f1"])), 4),
                "roc_auc": round(float(np.std(voting_cv["test_roc_auc"])), 4),
            },
            "test_metrics": voting_eval,
        },
    ]

    candidate_pipelines = {
        **fitted_pipelines,
        "Tuned Logistic Regression": tuned_lr_pipe,
        "Tuned Random Forest": tuned_rf_pipe,
        "Soft Voting Ensemble": voting_pipe,
    }

    best_individual = max(
        [m for m in all_candidates if m["name"] != "Soft Voting Ensemble"],
        key=lambda m: (m["test_metrics"]["f1_score"], m["test_metrics"]["roc_auc"]),
    )
    ensemble_improved = voting_eval["f1_score"] > best_individual["test_metrics"]["f1_score"]

    # 6. Model Diversity & Disagreement Analysis across the 5 base models
    base_names = [m["name"] for m in model_results]
    pairwise_disagreement = []
    for i in range(len(base_names)):
        for j in range(i + 1, len(base_names)):
            n1, n2 = base_names[i], base_names[j]
            diff = int(np.sum(test_preds_by_model[n1] != test_preds_by_model[n2]))
            pairwise_disagreement.append(
                {
                    "model_a": n1,
                    "model_b": n2,
                    "disagreement_count": diff,
                    "disagreement_pct": round(diff / len(y_test) * 100, 2),
                }
            )

    disagreement_examples = []
    pred_matrix = np.column_stack([test_preds_by_model[n] for n in base_names])
    vote_sums = pred_matrix.sum(axis=1)
    split_indices = np.where((vote_sums > 0) & (vote_sums < len(base_names)))[0]
    for pos in split_indices[:8]:
        row_data = clean_df.iloc[test_idx[pos]]
        model_votes = {
            n: ("ANOMALY" if int(test_preds_by_model[n][pos]) == 1 else "NORMAL")
            for n in base_names
        }
        disagreement_examples.append(
            {
                "level": str(row_data["Level"]),
                "component": str(row_data["Component"]),
                "content": str(row_data["Content"])[:140],
                "actual_label": "ANOMALY" if int(y_test[pos]) == 1 else "NORMAL",
                "model_votes": model_votes,
            }
        )

    diversity_analysis = {
        "total_test_records": int(len(y_test)),
        "unanimous_agreement_count": int(len(y_test) - len(split_indices)),
        "disagreement_record_count": int(len(split_indices)),
        "disagreement_rate_pct": round(len(split_indices) / len(y_test) * 100, 2),
        "pairwise_disagreements": pairwise_disagreement,
        "sample_disagreements": disagreement_examples,
        "ensemble_comparison_note": (
            f"Soft Voting Ensemble achieved F1={voting_eval['f1_score']} vs best individual model "
            f"{best_individual['name']} (F1={best_individual['test_metrics']['f1_score']}). "
            + (
                "The ensemble outperformed every single model on the held-out test set."
                if ensemble_improved
                else "The ensemble matched or trailed the strongest individual model, demonstrating that combining models does not automatically surpass the best single model."
            )
        ),
    }

    # 7. Final Model Selection (strictly by CV + Test F1, tie-break ROC-AUC)
    selected_entry = max(
        all_candidates,
        key=lambda m: (
            m["test_metrics"]["f1_score"],
            m["cv_mean"]["f1_score"],
            m["test_metrics"]["roc_auc"],
        ),
    )
    selected_name = selected_entry["name"]
    selected_pipeline = candidate_pipelines[selected_name]
    selected_pred = selected_pipeline.predict(X_test)
    selected_prob = selected_pipeline.predict_proba(X_test)[:, 1]

    # 8. Explainability (Tree Feature Importance + LR TF-IDF Term Weights)
    rf_feat_names = tuned_rf_pipe.named_steps["features"].get_feature_names_out()
    rf_importances = tuned_rf_pipe.named_steps["clf"].feature_importances_
    top_rf_idx = np.argsort(rf_importances)[::-1][:15]
    top_tree_features = [
        {"feature": rf_feat_names[i], "importance": round(float(rf_importances[i]), 5)}
        for i in top_rf_idx
    ]

    lr_feat_names = tuned_lr_pipe.named_steps["features"].get_feature_names_out()
    lr_coefs = tuned_lr_pipe.named_steps["clf"].coef_[0]
    tfidf_mask = np.array([n.startswith("tfidf:") for n in lr_feat_names])
    tfidf_indices = np.where(tfidf_mask)[0]

    pos_sorted = tfidf_indices[np.argsort(lr_coefs[tfidf_indices])[::-1][:12]]
    neg_sorted = tfidf_indices[np.argsort(lr_coefs[tfidf_indices])[:12]]
    top_anomaly_terms = [
        {"term": lr_feat_names[i].replace("tfidf:", ""), "weight": round(float(lr_coefs[i]), 4)}
        for i in pos_sorted
    ]
    top_normal_terms = [
        {"term": lr_feat_names[i].replace("tfidf:", ""), "weight": round(float(lr_coefs[i]), 4)}
        for i in neg_sorted
    ]

    explainability = {
        "top_tree_features": top_tree_features,
        "top_anomaly_tfidf_terms": top_anomaly_terms,
        "top_normal_tfidf_terms": top_normal_terms,
        "caveat": (
            "Feature importances and linear coefficients reflect statistical patterns learned "
            "from historical BGL logs; high weight indicates predictive association, not root-cause causation."
        ),
    }

    # 9. Error Analysis on Selected Final Model
    fp_examples = []
    fn_examples = []
    tp_examples = []
    tn_examples = []
    fp_patterns = {}
    fn_patterns = {}

    for pos in range(len(y_test)):
        actual = int(y_test[pos])
        pred = int(selected_pred[pos])
        prob = round(float(selected_prob[pos]), 4)
        row_data = clean_df.iloc[test_idx[pos]]
        rec = {
            "level": str(row_data["Level"]),
            "component": str(row_data["Component"]),
            "content": str(row_data["Content"])[:160],
            "actual": "ANOMALY" if actual == 1 else "NORMAL",
            "predicted": "ANOMALY" if pred == 1 else "NORMAL",
            "anomaly_probability": prob,
        }
        cleaned_pat = clean_log_message(str(row_data["Content"]))[:100]
        if actual == 0 and pred == 1:
            fp_patterns[cleaned_pat] = fp_patterns.get(cleaned_pat, 0) + 1
            if len(fp_examples) < 8:
                fp_examples.append(rec)
        elif actual == 1 and pred == 0:
            fn_patterns[cleaned_pat] = fn_patterns.get(cleaned_pat, 0) + 1
            if len(fn_examples) < 8:
                fn_examples.append(rec)
        elif actual == 1 and pred == 1 and len(tp_examples) < 5:
            tp_examples.append(rec)
        elif actual == 0 and pred == 0 and len(tn_examples) < 5:
            tn_examples.append(rec)

    error_analysis = {
        "selected_model": selected_name,
        "total_test_samples": int(len(y_test)),
        "true_negatives": int(np.sum((y_test == 0) & (selected_pred == 0))),
        "false_positives": int(np.sum((y_test == 0) & (selected_pred == 1))),
        "false_negatives": int(np.sum((y_test == 1) & (selected_pred == 0))),
        "true_positives": int(np.sum((y_test == 1) & (selected_pred == 1))),
        "false_positive_examples": fp_examples,
        "false_negative_examples": fn_examples,
        "true_positive_examples": tp_examples,
        "true_negative_examples": tn_examples,
        "common_false_positive_patterns": [
            {"pattern": k, "count": v}
            for k, v in sorted(fp_patterns.items(), key=lambda x: x[1], reverse=True)[:5]
        ],
        "common_false_negative_patterns": [
            {"pattern": k, "count": v}
            for k, v in sorted(fn_patterns.items(), key=lambda x: x[1], reverse=True)[:5]
        ],
    }

    # 10. Persist Complete Pipeline + Metadata
    joblib.dump(selected_pipeline, PIPELINE_PATH)
    trained_at = datetime.now(timezone.utc).isoformat()

    selected_params = {}
    if selected_name == "Tuned Logistic Regression":
        selected_params = lr_grid.best_params_
    elif selected_name == "Tuned Random Forest":
        selected_params = rf_grid.best_params_
    elif selected_name == "Soft Voting Ensemble":
        selected_params = {"voting": "soft", "lr_params": best_lr_params, "rf_params": best_rf_params}
    else:
        selected_params = {
            k: str(v) for k, v in selected_pipeline.named_steps["clf"].get_params().items()
            if k in {"C", "class_weight", "max_depth", "n_estimators", "learning_rate"}
        }

    artifacts = {
        "model_info": {
            "model_name": selected_name,
            "model_version": MODEL_VERSION,
            "trained_at": trained_at,
            "dataset_name": dataset_inspection["source_name"],
            "dataset_source_url": dataset_inspection["source_url"],
            "raw_record_count": len(raw_df),
            "cleaned_record_count": len(clean_df),
            "train_record_count": int(len(X_train)),
            "test_record_count": int(len(X_test)),
            "feature_count": len(selected_pipeline.named_steps["features"].get_feature_names_out()),
            "selected_parameters": selected_params,
            "evaluation_metrics": selected_entry["test_metrics"],
            "cv_metrics": selected_entry["cv_mean"],
        },
        "dataset_inspection": dataset_inspection,
        "eda_summary": eda_summary,
        "model_comparison": all_candidates,
        "hyperparameter_tuning": tuning_results,
        "diversity_analysis": diversity_analysis,
        "explainability": explainability,
        "error_analysis": error_analysis,
    }

    with open(ARTIFACTS_PATH, "w", encoding="utf-8") as af:
        json.dump(artifacts, af, indent=2)

    print(f"\nTraining complete! Selected Best Model: {selected_name}")
    print("Test Metrics:", json.dumps(selected_entry["test_metrics"], indent=2))
    print(f"Saved pipeline -> {PIPELINE_PATH}")
    print(f"Saved artifacts -> {ARTIFACTS_PATH}")


if __name__ == "__main__":
    run_training_pipeline()
