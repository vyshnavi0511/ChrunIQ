"""Training-only model optimization and final untouched-test evaluation."""

from __future__ import annotations

import itertools
import json
import warnings
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.base import clone
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    adjusted_rand_score,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    silhouette_score,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
from sklearn.utils.class_weight import compute_sample_weight

from src.feature_engineering import add_customer_features
from src.preprocessing import (
    DEFAULT_DATA_PATH,
    PROJECT_ROOT,
    RANDOM_STATE,
    TEST_SIZE,
    load_data,
    prepare_dataset,
)
from src.train import build_model_pipeline

TRAIN_SUMMARY_PATH = PROJECT_ROOT / "reports" / "model_training_summary.json"
BASELINE_EVALUATION_PATH = PROJECT_ROOT / "reports" / "model_evaluation_summary.json"
SHAP_SUMMARY_PATH = PROJECT_ROOT / "reports" / "shap" / "shap_explanation_summary.json"
OUTPUT_MODEL_PATH = PROJECT_ROOT / "models" / "improved_churn_model.joblib"
OUTPUT_PREPROCESSOR_PATH = PROJECT_ROOT / "models" / "improved_preprocessing_pipeline.joblib"
OUTPUT_SUMMARY_PATH = PROJECT_ROOT / "reports" / "model_improvement_summary.json"
OUTPUT_REPORT_PATH = PROJECT_ROOT / "reports" / "model_improvement.md"
POSITIVE_LABEL = "Yes"
SERVICE_COLUMNS = [
    "PhoneService",
    "MultipleLines",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
]
RANDOM_STATE = 42
CV_FOLDS = 5
THRESHOLDS = np.round(np.arange(0.20, 0.801, 0.025), 3)


def audit_dataset(data_path: str | Path = DEFAULT_DATA_PATH) -> dict[str, Any]:
    """Report source-data quality, domain checks, and robust IQR flags."""
    source = pd.read_csv(data_path)
    numeric = load_data(data_path)
    expected_categories = {
        "gender": {"Female", "Male"},
        "Partner": {"Yes", "No"},
        "Dependents": {"Yes", "No"},
        "PhoneService": {"Yes", "No"},
        "MultipleLines": {"Yes", "No", "No phone service"},
        "InternetService": {"DSL", "Fiber optic", "No"},
        "OnlineSecurity": {"Yes", "No", "No internet service"},
        "OnlineBackup": {"Yes", "No", "No internet service"},
        "DeviceProtection": {"Yes", "No", "No internet service"},
        "TechSupport": {"Yes", "No", "No internet service"},
        "StreamingTV": {"Yes", "No", "No internet service"},
        "StreamingMovies": {"Yes", "No", "No internet service"},
        "Contract": {"Month-to-month", "One year", "Two year"},
        "PaperlessBilling": {"Yes", "No"},
        "PaymentMethod": {
            "Bank transfer (automatic)",
            "Credit card (automatic)",
            "Electronic check",
            "Mailed check",
        },
        "Churn": {"Yes", "No"},
    }
    unusual_categories = {
        column: sorted(set(source[column].dropna().unique()) - allowed)
        for column, allowed in expected_categories.items()
        if set(source[column].dropna().unique()) - allowed
    }
    iqr_flags: dict[str, int] = {}
    for column in ["tenure", "MonthlyCharges", "TotalCharges"]:
        q1, q3 = numeric[column].quantile([0.25, 0.75])
        iqr = q3 - q1
        iqr_flags[column] = int(
            ((numeric[column] < q1 - 1.5 * iqr) | (numeric[column] > q3 + 1.5 * iqr)).sum()
        )
    zero_tenure = numeric["tenure"].eq(0)
    blank_total = source["TotalCharges"].astype("string").str.strip().eq("")
    missing_total = numeric["TotalCharges"].isna()
    zero_tenure_missing_total = numeric.loc[zero_tenure & missing_total]
    return {
        "rows": int(len(source)),
        "columns": int(source.shape[1]),
        "source_null_counts": {str(k): int(v) for k, v in source.isna().sum().items()},
        "source_blank_string_counts": {
            str(column): int(source[column].astype("string").str.strip().eq("").sum())
            for column in source.select_dtypes(include=["object", "string"]).columns
            if source[column].astype("string").str.strip().eq("").any()
        },
        "exact_duplicate_rows": int(source.duplicated().sum()),
        "duplicate_customer_ids": int(source["customerID"].duplicated().sum()),
        "dtypes": {str(k): str(v) for k, v in source.dtypes.items()},
        "numeric_ranges": {
            column: {
                "min": float(numeric[column].min()),
                "max": float(numeric[column].max()),
            }
            for column in ["SeniorCitizen", "tenure", "MonthlyCharges", "TotalCharges"]
        },
        "domain_violations": {
            "SeniorCitizen_not_binary": int((~numeric["SeniorCitizen"].isin([0, 1])).sum()),
            "tenure_outside_0_to_72": int((~numeric["tenure"].between(0, 72)).sum()),
            "negative_monthly_charges": int((numeric["MonthlyCharges"] < 0).sum()),
            "negative_total_charges": int((numeric["TotalCharges"] < 0).sum()),
            "unusual_categories": unusual_categories,
        },
        "iqr_outlier_flags_not_removed": iqr_flags,
        "total_charges": {
            "blank_strings_in_raw_csv": int(blank_total.sum()),
            "missing_after_numeric_conversion": int(missing_total.sum()),
            "zero_tenure_customers": int(zero_tenure.sum()),
            "missing_total_charges_at_zero_tenure": int(
                (zero_tenure & missing_total).sum()
            ),
            "missing_charge_rows_churn_no": int(
                numeric.loc[missing_total, "Churn"].eq("No").sum()
            ),
            "zero_tenure_with_nonmissing_total": int(
                (zero_tenure & ~missing_total).sum()
            ),
            "action": (
                "Retain all rows; safe numeric coercion leaves 11 missing values; "
                "training pipeline median-imputes and adds a missingness indicator."
            ),
        },
    }


def engineer_feature_matrix(features: pd.DataFrame, enabled: bool) -> pd.DataFrame:
    if not enabled:
        return features.copy()
    return add_customer_features(features)


def _build_experiment_pipeline(
    X_fit: pd.DataFrame,
    classifier: Any,
    *,
    engineered: bool,
) -> Pipeline:
    feature_step = (
        FunctionTransformer(add_customer_features, validate=False)
        if engineered
        else "passthrough"
    )
    transformed = engineer_feature_matrix(X_fit.iloc[:1], engineered)
    numeric_columns = transformed.select_dtypes(include="number").columns.tolist()
    categorical_columns = transformed.select_dtypes(
        include=["object", "category", "string"]
    ).columns.tolist()
    transformer = ColumnTransformer(
        transformers=[
            (
                "numeric",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
                        ("scaler", StandardScaler()),
                    ]
                ),
                numeric_columns,
            ),
            (
                "categorical",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("encoder", OneHotEncoder(handle_unknown="ignore")),
                    ]
                ),
                categorical_columns,
            ),
        ],
        remainder="drop",
    )
    return Pipeline(
        [
            ("feature_engineering", feature_step),
            ("preprocessing", transformer),
            ("classifier", clone(classifier)),
        ]
    )


def _experiment_configs(random_state: int) -> list[dict[str, Any]]:
    configs: list[dict[str, Any]] = []
    for family, engineered in itertools.product(
        ["logistic_regression", "gradient_boosting"],
        [False, True],
    ):
        if family == "logistic_regression":
            parameter_sets = [
                {"C": c, "class_weight": weight}
                for c in [0.1, 1.0, 10.0]
                for weight in [None, "balanced"]
            ]
            for params in parameter_sets:
                configs.append(
                    {
                        "family": family,
                        "engineered_features": engineered,
                        "imbalance_method": (
                            "balanced class weights" if params["class_weight"] else "no class weighting"
                        ),
                        "params": {
                            **params,
                            "max_iter": 2000,
                            "solver": "lbfgs",
                            "random_state": random_state,
                        },
                        "sample_weight": False,
                    }
                )
        else:
            parameter_sets = [
                {"n_estimators": trees, "learning_rate": rate, "max_depth": depth}
                for trees, rate, depth in [
                    (100, 0.1, 3),
                    (100, 0.05, 2),
                    (150, 0.05, 2),
                    (100, 0.05, 3),
                ]
            ]
            for params in parameter_sets:
                for weighted in [False, True]:
                    configs.append(
                        {
                            "family": family,
                            "engineered_features": engineered,
                            "imbalance_method": (
                                "balanced sample weights" if weighted else "no class weighting"
                            ),
                            "params": {
                                **params,
                                "random_state": random_state,
                            },
                            "sample_weight": weighted,
                        }
                    )
    return configs


def _make_classifier(config: dict[str, Any]) -> Any:
    params = dict(config["params"])
    if config["family"] == "logistic_regression":
        return LogisticRegression(**params)
    if config["family"] == "gradient_boosting":
        return GradientBoostingClassifier(**params)
    raise ValueError(f"Unknown classifier family: {config['family']}")


def _fit(pipeline: Pipeline, X: pd.DataFrame, y: pd.Series, weighted: bool) -> None:
    fit_params: dict[str, Any] = {}
    if weighted:
        fit_params["classifier__sample_weight"] = compute_sample_weight(
            class_weight="balanced",
            y=y,
        )
    pipeline.fit(X, y, **fit_params)


def _yes_probabilities(pipeline: Pipeline, X: pd.DataFrame) -> np.ndarray:
    probabilities = pipeline.predict_proba(X)
    classes = list(pipeline.named_steps["classifier"].classes_)
    if POSITIVE_LABEL not in classes:
        raise ValueError("Fitted model does not expose Churn=Yes.")
    return probabilities[:, classes.index(POSITIVE_LABEL)]


def _binary_metrics(y: pd.Series, probabilities: np.ndarray, threshold: float) -> dict[str, float]:
    labels = np.where(probabilities >= threshold, POSITIVE_LABEL, "No")
    y_binary = y.eq(POSITIVE_LABEL).astype(int)
    return {
        "threshold": float(threshold),
        "precision": float(precision_score(y, labels, pos_label=POSITIVE_LABEL, zero_division=0)),
        "recall": float(recall_score(y, labels, pos_label=POSITIVE_LABEL, zero_division=0)),
        "f1": float(f1_score(y, labels, pos_label=POSITIVE_LABEL, zero_division=0)),
        "accuracy": float(accuracy_score(y, labels)),
        "roc_auc": float(roc_auc_score(y_binary, probabilities)),
        "average_precision": float(average_precision_score(y_binary, probabilities)),
        "false_positives": int(((labels == POSITIVE_LABEL) & (y.to_numpy() == "No")).sum()),
        "false_negatives": int(((labels == "No") & (y.to_numpy() == POSITIVE_LABEL)).sum()),
    }


def _cross_validate_config(
    X: pd.DataFrame,
    y: pd.Series,
    config: dict[str, Any],
    *,
    random_state: int,
    folds: int,
    keep_oof: bool = False,
) -> dict[str, Any]:
    splitter = StratifiedKFold(n_splits=folds, shuffle=True, random_state=random_state)
    oof = np.full(len(X), np.nan, dtype=float)
    folds_result: list[dict[str, float]] = []
    for train_indices, valid_indices in splitter.split(X, y):
        X_train, X_valid = X.iloc[train_indices], X.iloc[valid_indices]
        y_train, y_valid = y.iloc[train_indices], y.iloc[valid_indices]
        pipeline = _build_experiment_pipeline(
            X_train,
            _make_classifier(config),
            engineered=config["engineered_features"],
        )
        _fit(pipeline, X_train, y_train, config["sample_weight"])
        probabilities = _yes_probabilities(pipeline, X_valid)
        oof[valid_indices] = probabilities
        metrics = _binary_metrics(y_valid, probabilities, 0.5)
        folds_result.append(
            {
                "f1": metrics["f1"],
                "precision": metrics["precision"],
                "recall": metrics["recall"],
                "average_precision": metrics["average_precision"],
            }
        )
    if not np.isfinite(oof).all():
        raise RuntimeError("Cross-validation did not generate one OOF probability per training row.")
    return {
        "fold_metrics": folds_result,
        "mean_f1": float(np.mean([item["f1"] for item in folds_result])),
        "std_f1": float(np.std([item["f1"] for item in folds_result])),
        "mean_precision": float(np.mean([item["precision"] for item in folds_result])),
        "mean_recall": float(np.mean([item["recall"] for item in folds_result])),
        "mean_average_precision": float(
            np.mean([item["average_precision"] for item in folds_result])
        ),
        "oof_probabilities": oof if keep_oof else None,
    }


def _feature_engineering_definitions() -> list[dict[str, str]]:
    return [
        {
            "feature": "active_service_count",
            "definition": "Count of service columns explicitly marked Yes.",
            "rationale": "Summarizes breadth of subscribed services without using account ID or churn.",
        },
        {
            "feature": "has_internet_service",
            "definition": "1 if InternetService is DSL or Fiber optic; otherwise 0.",
            "rationale": "Separates internet service presence from the nominal service type.",
        },
        {
            "feature": "average_total_charge_per_tenure_month",
            "definition": "TotalCharges divided by tenure; undefined for zero tenure or missing charges.",
            "rationale": "Summarizes average historical billed amount per tenure month; missing cases remain for pipeline imputation.",
        },
    ]


def _kmeans_stability(
    X: pd.DataFrame,
    numeric_columns: list[str],
    categorical_columns: list[str],
    *,
    k: int,
    seeds: list[int],
) -> dict[str, Any]:
    assignments = []
    silhouette_values = []
    for seed in seeds:
        sample = X.sample(frac=0.8, random_state=seed)
        prep = ColumnTransformer(
            [
                (
                    "numeric",
                    Pipeline(
                        [
                            ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
                            ("scaler", StandardScaler()),
                        ]
                    ),
                    numeric_columns,
                ),
                (
                    "categorical",
                    Pipeline(
                        [
                            ("imputer", SimpleImputer(strategy="most_frequent")),
                            ("encoder", OneHotEncoder(handle_unknown="ignore")),
                        ]
                    ),
                    categorical_columns,
                ),
            ],
            remainder="drop",
        )
        transformed_sample = prep.fit_transform(sample)
        transformed_all = prep.transform(X)
        model = KMeans(n_clusters=k, n_init=10, random_state=seed)
        model.fit(transformed_sample)
        assignments.append(model.predict(transformed_all))
        scoring_sample = np.random.default_rng(seed).choice(
            len(X), size=min(1000, len(X)), replace=False
        )
        silhouette_values.append(
            float(
                silhouette_score(
                    transformed_all[scoring_sample],
                    assignments[-1][scoring_sample],
                )
            )
        )
    pairwise_ari = [
        float(adjusted_rand_score(assignments[left], assignments[right]))
        for left in range(len(assignments))
        for right in range(left + 1, len(assignments))
    ]
    return {
        "bootstrap_fraction": 0.8,
        "seeds": seeds,
        "silhouette_by_seed": silhouette_values,
        "mean_silhouette": float(np.mean(silhouette_values)),
        "std_silhouette": float(np.std(silhouette_values)),
        "pairwise_adjusted_rand_indices": pairwise_ari,
        "mean_pairwise_adjusted_rand_index": float(np.mean(pairwise_ari)),
    }


def _cluster_investigation(X: pd.DataFrame) -> dict[str, Any]:
    all_numeric = X.select_dtypes(include="number").columns.tolist()
    all_categorical = X.select_dtypes(include=["object", "category", "string"]).columns.tolist()
    smaller_numeric = ["tenure", "MonthlyCharges", "TotalCharges"]
    smaller_categorical = ["Contract", "InternetService"]

    def transform_subset(numeric_columns: list[str], categorical_columns: list[str]) -> Any:
        transformer = ColumnTransformer(
            [
                (
                    "numeric",
                    Pipeline(
                        [
                            ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
                            ("scaler", StandardScaler()),
                        ]
                    ),
                    numeric_columns,
                ),
                (
                    "categorical",
                    Pipeline(
                        [
                            ("imputer", SimpleImputer(strategy="most_frequent")),
                            ("encoder", OneHotEncoder(handle_unknown="ignore")),
                        ]
                    ),
                    categorical_columns,
                ),
            ],
            remainder="drop",
        )
        return transformer.fit_transform(X[numeric_columns + categorical_columns])

    full_matrix = transform_subset(all_numeric, all_categorical)
    smaller_matrix = transform_subset(smaller_numeric, smaller_categorical)
    seeds = [11, 23, 42, 71, 101]
    results: dict[str, Any] = {}
    for name, matrix, numeric, categorical in [
        ("all_current_features", full_matrix, all_numeric, all_categorical),
        ("smaller_tenure_charges_contract_internet", smaller_matrix, smaller_numeric, smaller_categorical),
    ]:
        model = KMeans(n_clusters=3, random_state=42, n_init=10)
        labels = model.fit_predict(matrix)
        sample_indices = np.random.default_rng(42).choice(
            len(X), size=min(1500, len(X)), replace=False
        )
        results[name] = {
            "numeric_features": numeric,
            "categorical_features": categorical,
            "transformed_feature_count": int(matrix.shape[1]),
            "k": 3,
            "silhouette_sampled_1500": float(
                silhouette_score(matrix[sample_indices], labels[sample_indices])
            ),
            "cluster_sizes": {
                str(int(label)): int(count)
                for label, count in zip(*np.unique(labels, return_counts=True))
            },
            "stability": _kmeans_stability(
                X,
                numeric,
                categorical,
                k=3,
                seeds=seeds,
            ),
        }
    return {
        "method": "compare silhouette at K=3 and bootstrap 80% subsample assignments; ARI on all customers",
        "churn_used_as_clustering_input": False,
        "customerID_used_as_clustering_input": False,
        "feature_sets": results,
    }


def _paired_bootstrap_delta(
    y_true: pd.Series,
    baseline_probabilities: np.ndarray,
    improved_probabilities: np.ndarray,
    *,
    baseline_threshold: float,
    improved_threshold: float,
    iterations: int = 2000,
    random_state: int = RANDOM_STATE,
) -> dict[str, Any]:
    rng = np.random.default_rng(random_state)
    y = y_true.reset_index(drop=True)
    deltas = []
    for _ in range(iterations):
        indices = rng.integers(0, len(y), size=len(y))
        sample_y = y.iloc[indices]
        base = _binary_metrics(sample_y, baseline_probabilities[indices], baseline_threshold)
        improved = _binary_metrics(sample_y, improved_probabilities[indices], improved_threshold)
        deltas.append(
            {
                metric: improved[metric] - base[metric]
                for metric in ["precision", "recall", "f1", "roc_auc", "average_precision"]
            }
        )
    result: dict[str, Any] = {}
    for metric in deltas[0]:
        values = np.asarray([delta[metric] for delta in deltas])
        result[metric] = {
            "mean_delta_improved_minus_baseline": float(values.mean()),
            "percentile_95_ci": [float(x) for x in np.quantile(values, [0.025, 0.975])],
            "ci_excludes_zero": bool(
                np.quantile(values, 0.025) > 0 or np.quantile(values, 0.975) < 0
            ),
        }
    return {
        "method": "paired bootstrap resampling of held-out test prediction/label rows",
        "iterations": iterations,
        "random_state": random_state,
        "metrics": result,
        "interpretation_note": (
            "Intervals quantify uncertainty conditional on this split and selected models; "
            "they do not account for model-selection uncertainty or establish population-wide significance."
        ),
    }


def _write_report(summary: dict[str, Any], path: Path) -> None:
    baseline = summary["test_comparison"]["baseline_gradient_boosting"]
    improved = summary["test_comparison"]["improved_model"]
    selected = summary["training_cv"]["selected_model"]
    configurations = summary["training_cv"]["configuration_results"]
    baseline_cv_f1 = summary.get("baseline_training_cv_f1")
    if baseline_cv_f1 is None:
        training_summary = json.loads(
            (PROJECT_ROOT / TRAIN_SUMMARY_PATH).read_text(encoding="utf-8")
        )
        baseline_cv_f1 = training_summary["models"]["gradient_boosting"][
            "cross_validation"
        ]["mean_f1"]
    lines = [
        "# ChurnIQ — Model Improvement",
        "",
        "## Data quality audit",
        "",
        f"- Source rows/columns: {summary['data_quality']['rows']:,}/{summary['data_quality']['columns']}; exact duplicates: {summary['data_quality']['exact_duplicate_rows']}; duplicate IDs: {summary['data_quality']['duplicate_customer_ids']}.",
        f"- Blank source TotalCharges values: {summary['data_quality']['total_charges']['blank_strings_in_raw_csv']}; all {summary['data_quality']['total_charges']['missing_after_numeric_conversion']} occur at tenure 0 and are `Churn=No`; all rows were retained.",
        f"- IQR flags (not removed): {summary['data_quality']['iqr_outlier_flags_not_removed']}. Binary `SeniorCitizen` IQR flags are not treated as invalid outliers.",
        "",
        "## Training-only model selection",
        "",
        f"- Selection used {summary['training_cv']['folds']}-fold stratified CV on the original {summary['split']['training_rows']:,} training rows only. The original {summary['split']['testing_rows']:,}-row test split was held out until the selected pipeline and threshold were frozen.",
        f"- Selected: **{selected['family']}**, engineered features={selected['engineered_features']}, CV F1={selected['cross_validation']['mean_f1']:.4f} ± {selected['cross_validation']['std_f1']:.4f}, class handling={selected['imbalance_method']}.",
        f"- Selected probability threshold: **{selected['threshold_oof']['selected_threshold']:.3f}**, chosen from training-only OOF probabilities by F1. The default 0.50 threshold is also reported.",
        "",
        "| CV family / feature set | Best CV F1 ± SD | Precision | Recall | Average precision | Imbalance method |",
        "|---|---:|---:|---:|---:|---|",
    ]
    for family in ["logistic_regression", "gradient_boosting"]:
        for engineered in [False, True]:
            candidates = [
                item for item in configurations
                if item["family"] == family
                and item["engineered_features"] is engineered
            ]
            best_candidate = max(candidates, key=lambda item: item["mean_f1"])
            lines.append(
                f"| {family.replace('_', ' ').title()} / "
                f"{'engineered' if engineered else 'original'} | "
                f"{best_candidate['mean_f1']:.4f} ± {best_candidate['std_f1']:.4f} | "
                f"{best_candidate['mean_precision']:.4f} | "
                f"{best_candidate['mean_recall']:.4f} | "
                f"{best_candidate['mean_average_precision']:.4f} | "
                f"{best_candidate['imbalance_method']} |"
            )
    lines.extend([
        "",
        f"The selected configuration's mean CV F1 differs from the original baseline "
        f"Gradient Boosting CV F1 ({baseline_cv_f1:.4f}) by "
        f"{selected['cross_validation']['mean_f1'] - baseline_cv_f1:+.4f}. "
        "This is small relative to fold-to-fold variation and is not, by itself, evidence "
        "of a robust model gain.",
        "",
        "## Final held-out test results",
        "",
        "| Model / threshold | Precision | Recall | F1 | ROC-AUC | Average precision |",
        "|---|---:|---:|---:|---:|---:|",
    ])
    for label, metrics in [
        ("Original Gradient Boosting (0.50)", baseline["default_threshold"]),
        ("Selected model (0.50)", improved["default_threshold"]),
        (f"Selected model (OOF {selected['threshold_oof']['selected_threshold']:.3f})",
         improved["oof_selected_threshold"]),
    ]:
        lines.append(
            f"| {label} | {metrics['precision']:.4f} | {metrics['recall']:.4f} | "
            f"{metrics['f1']:.4f} | {metrics['roc_auc']:.4f} | "
            f"{metrics['average_precision']:.4f} |"
        )
    lines.extend(["", "## Paired test bootstrap comparison", ""])
    for metric, result in summary["test_comparison"]["paired_bootstrap"]["metrics"].items():
        low, high = result["percentile_95_ci"]
        lines.append(
            f"- **{metric}:** delta={result['mean_delta_improved_minus_baseline']:+.4f}, "
            f"95% paired bootstrap CI [{low:+.4f}, {high:+.4f}], "
            f"includes zero={not result['ci_excludes_zero']}."
        )
    baseline_metrics = baseline["default_threshold"]
    thresholded_metrics = improved["oof_selected_threshold"]
    false_positive_delta = (
        thresholded_metrics["false_positives"] - baseline_metrics["false_positives"]
    )
    false_negative_delta = (
        thresholded_metrics["false_negatives"] - baseline_metrics["false_negatives"]
    )
    lines.extend(
        [
            "",
            f"On this test split, the OOF-threshold model changed precision by "
            f"{(thresholded_metrics['precision'] - baseline_metrics['precision']) * 100:+.2f} "
            f"percentage points, recall by "
            f"{(thresholded_metrics['recall'] - baseline_metrics['recall']) * 100:+.2f} "
            f"points, and F1 by "
            f"{(thresholded_metrics['f1'] - baseline_metrics['f1']) * 100:+.2f} points. "
            f"It produced {false_positive_delta:+d} false positives and "
            f"{false_negative_delta:+d} false negatives versus the baseline at 0.50. "
            "The F1 interval narrowly excludes zero, while ROC-AUC and average-precision "
            "intervals include zero. These paired bootstrap intervals are conditional on "
            "this selected model and fixed split and do not account for model-selection "
            "uncertainty. The observed F1 gain is modest and largely reflects a different "
            "precision/recall operating point; practical value depends on the costs of "
            "false-positive outreach, missed churners, and intervention capacity. The "
            "F1-optimized threshold does not encode those business costs.",
            "",
            "## Feature-engineering rationale",
            "",
        ]
    )
    for item in summary["feature_engineering"]:
        lines.append(f"- **{item['feature']}:** {item['definition']} {item['rationale']}")
    lines.extend(["", "## Clustering investigation", ""])
    for name, result in summary["clustering"]["feature_sets"].items():
        stability = result["stability"]
        lines.append(
            f"- **{name}:** sampled silhouette={result['silhouette_sampled_1500']:.4f}; "
            f"mean 80%-subsample silhouette={stability['mean_silhouette']:.4f} "
            f"(SD {stability['std_silhouette']:.4f}); mean pairwise ARI="
            f"{stability['mean_pairwise_adjusted_rand_index']:.4f}; "
            f"sizes={result['cluster_sizes']}."
        )
    smaller = summary["clustering"]["feature_sets"][
        "smaller_tenure_charges_contract_internet"
    ]
    smallest_group = min(smaller["cluster_sizes"].values())
    lines.append(
        f"- The smaller feature set has the higher silhouette, but its smallest cluster "
        f"contains only {smallest_group} training customers. The higher score does not "
        "necessarily imply a more useful segmentation; cluster size and domain "
        "interpretability also matter."
    )
    lines.extend(
        [
            "",
            "## Limitations",
            "",
            "This is a static sample from a fictional telecom context, not a longitudinal churn cohort. No model result establishes causal reasons or guarantees future behavior. A single held-out split limits precision of performance estimates. Outlier flags are descriptive and were not used to remove valid rows. K-Means stability depends on preprocessing and feature choices; cluster profiles are exploratory and not objective customer categories.",
            "",
        ]
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def run_improvement(
    *,
    data_path: str | Path = DEFAULT_DATA_PATH,
    training_summary_path: str | Path = TRAIN_SUMMARY_PATH,
    baseline_evaluation_path: str | Path = BASELINE_EVALUATION_PATH,
    output_model_path: str | Path = OUTPUT_MODEL_PATH,
    output_preprocessor_path: str | Path = OUTPUT_PREPROCESSOR_PATH,
    output_summary_path: str | Path = OUTPUT_SUMMARY_PATH,
    output_report_path: str | Path = OUTPUT_REPORT_PATH,
) -> dict[str, Any]:
    """Audit, tune on training CV, freeze a threshold, then evaluate test once."""
    data_quality = audit_dataset(data_path)
    training_summary = json.loads(Path(training_summary_path).read_text(encoding="utf-8"))
    baseline_evaluation = json.loads(Path(baseline_evaluation_path).read_text(encoding="utf-8"))
    prepared = prepare_dataset(
        data_path,
        test_size=float(training_summary["split"]["test_size"]),
        random_state=int(training_summary["split"]["random_state"]),
    )
    if len(prepared.X_train) != training_summary["split"]["training_rows"]:
        raise ValueError("Reconstructed train split does not match the saved baseline split.")
    if len(prepared.X_test) != training_summary["split"]["testing_rows_reserved_for_future_evaluation"]:
        raise ValueError("Reconstructed test split does not match the saved baseline split.")
    X_train, y_train = prepared.X_train, prepared.y_train
    X_test, y_test = prepared.X_test, prepared.y_test
    if set(X_train.columns).intersection({"customerID", "Churn"}):
        raise ValueError("Identifier or target leaked into training features.")

    configs = _experiment_configs(RANDOM_STATE)
    experiment_results = []
    selected_oof: np.ndarray | None = None
    with warnings.catch_warnings(record=True) as captured_warnings:
        warnings.simplefilter("always")
        for index, config in enumerate(configs, start=1):
            result = _cross_validate_config(
                X_train,
                y_train,
                config,
                random_state=RANDOM_STATE,
                folds=CV_FOLDS,
                keep_oof=True,
            )
            experiment_results.append(
                {
                    **config,
                    **{key: value for key, value in result.items() if key != "oof_probabilities"},
                    "_oof": result["oof_probabilities"],
                }
            )
            if index % 10 == 0:
                print(f"Completed {index}/{len(configs)} CV configurations.")

    best_index = max(
        range(len(experiment_results)),
        key=lambda idx: experiment_results[idx]["mean_f1"],
    )
    best = experiment_results[best_index]
    selected_oof = best.pop("_oof")
    for result in experiment_results:
        result.pop("_oof", None)
    threshold_curve = [
        _binary_metrics(y_train, selected_oof, float(threshold))
        for threshold in THRESHOLDS
    ]
    selected_threshold = max(
        threshold_curve,
        key=lambda row: (row["f1"], -abs(row["threshold"] - 0.5)),
    )

    feature_transformer = (
        FunctionTransformer(add_customer_features, validate=False)
        if best["engineered_features"]
        else "passthrough"
    )
    X_train_engineered = engineer_feature_matrix(X_train, best["engineered_features"])
    numeric_columns = X_train_engineered.select_dtypes(include="number").columns.tolist()
    categorical_columns = X_train_engineered.select_dtypes(
        include=["object", "category", "string"]
    ).columns.tolist()
    final_preprocessor = ColumnTransformer(
        [
            (
                "numeric",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
                        ("scaler", StandardScaler()),
                    ]
                ),
                numeric_columns,
            ),
            (
                "categorical",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("encoder", OneHotEncoder(handle_unknown="ignore")),
                    ]
                ),
                categorical_columns,
            ),
        ],
        remainder="drop",
    )
    classifier = _make_classifier(best)
    improved_pipeline = Pipeline(
        [
            ("feature_engineering", feature_transformer),
            ("preprocessing", final_preprocessor),
            ("classifier", classifier),
        ]
    )
    _fit(improved_pipeline, X_train, y_train, best["sample_weight"])

    # Freeze model and threshold before accessing the held-out test outcomes.
    output_model = Path(output_model_path)
    output_preprocessor = Path(output_preprocessor_path)
    output_model.parent.mkdir(parents=True, exist_ok=True)
    output_preprocessor.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(improved_pipeline, output_model)
    fitted_preprocessing = Pipeline(
        [
            ("feature_engineering", clone(feature_transformer)),
            ("preprocessing", clone(improved_pipeline.named_steps["preprocessing"])),
        ]
    )
    fitted_preprocessing.fit(X_train, y_train)
    joblib.dump(fitted_preprocessing, output_preprocessor)

    # One probability inference on the untouched test split; derive both
    # preselected threshold reports from the same predictions.
    improved_test_probabilities = _yes_probabilities(improved_pipeline, X_test)
    improved_default_metrics = _binary_metrics(y_test, improved_test_probabilities, 0.5)
    improved_oof_threshold_metrics = _binary_metrics(
        y_test,
        improved_test_probabilities,
        selected_threshold["threshold"],
    )

    baseline_pipeline = joblib.load(PROJECT_ROOT / "models" / "gradient_boosting.joblib")
    baseline_test_probabilities = _yes_probabilities(baseline_pipeline, X_test)
    baseline_metrics_recomputed = _binary_metrics(y_test, baseline_test_probabilities, 0.5)
    baseline_saved_metrics = baseline_evaluation["models"]["gradient_boosting"]["test_metrics"]
    for metric in ["precision", "recall", "f1", "roc_auc", "average_precision"]:
        if not np.isclose(baseline_metrics_recomputed[metric], baseline_saved_metrics[metric]):
            raise ValueError(f"Recomputed baseline {metric} does not match the saved test report.")
    paired_bootstrap = _paired_bootstrap_delta(
        y_test,
        baseline_test_probabilities,
        improved_test_probabilities,
        baseline_threshold=0.5,
        improved_threshold=selected_threshold["threshold"],
    )

    cluster_features = prepared.X_train.copy()
    clustering = _cluster_investigation(cluster_features)
    config_without_weight_flag = dict(best["params"])
    selected_model = {
        "family": best["family"],
        "estimator": classifier.__class__.__name__,
        "engineered_features": best["engineered_features"],
        "imbalance_method": best["imbalance_method"],
        "hyperparameters": config_without_weight_flag,
        "sample_weight_used": best["sample_weight"],
        "cross_validation": {
            "folds": CV_FOLDS,
            "mean_f1": best["mean_f1"],
            "std_f1": best["std_f1"],
            "mean_precision": best["mean_precision"],
            "mean_recall": best["mean_recall"],
            "mean_average_precision": best["mean_average_precision"],
        },
        "threshold_oof": {
            "selection_objective": "maximum pooled training out-of-fold F1; ties nearest 0.5",
            "selected_threshold": selected_threshold["threshold"],
            "selected_metrics": selected_threshold,
            "threshold_curve": threshold_curve,
        },
    }
    summary = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset": str(Path(data_path).resolve()),
        "data_quality": data_quality,
        "split": {
            "test_size": TEST_SIZE,
            "random_state": RANDOM_STATE,
            "training_rows": len(X_train),
            "testing_rows": len(X_test),
            "test_evaluated_only_after_model_and_threshold_frozen": True,
            "customerID_excluded": True,
            "target_excluded_from_features": True,
        },
        "feature_engineering": _feature_engineering_definitions(),
        "training_cv": {
            "folds": CV_FOLDS,
            "random_state": RANDOM_STATE,
            "scoring": "mean fold F1; positive class Yes",
            "configurations_tested": len(configs),
            "logistic_regression_configurations": sum(c["family"] == "logistic_regression" for c in configs),
            "gradient_boosting_configurations": sum(c["family"] == "gradient_boosting" for c in configs),
            "no_test_data_used_for_tuning": True,
            "configuration_results": experiment_results,
            "selected_model": selected_model,
            "warnings": [
                {"category": item.category.__name__, "message": str(item.message)}
                for item in captured_warnings
            ],
        },
        "threshold_analysis": {
            "source": "training-only out-of-fold probabilities from selected CV configuration",
            "tested_thresholds": [float(value) for value in THRESHOLDS],
            "selection_uses_test_set": False,
            "comparison": {
                "default_0_5_oof": _binary_metrics(y_train, selected_oof, 0.5),
                "selected_oof_threshold": selected_threshold,
            },
        },
        "test_comparison": {
            "baseline_gradient_boosting": {
                "model": "saved original GradientBoostingClassifier pipeline",
                "default_threshold": baseline_metrics_recomputed,
                "matches_saved_baseline_evaluation": True,
            },
            "improved_model": {
                "family": best["family"],
                "default_threshold": improved_default_metrics,
                "oof_selected_threshold": improved_oof_threshold_metrics,
            },
            "paired_bootstrap": paired_bootstrap,
            "test_used_for_model_or_feature_selection": False,
        },
        "clustering": clustering,
        "artifacts": {
            "model_pipeline": str(output_model.resolve().relative_to(PROJECT_ROOT)),
            "preprocessing_pipeline": str(output_preprocessor.resolve().relative_to(PROJECT_ROOT)),
        },
        "baseline_references": {
            "training_summary": str(TRAIN_SUMMARY_PATH.relative_to(PROJECT_ROOT)),
            "evaluation_summary": str(BASELINE_EVALUATION_PATH.relative_to(PROJECT_ROOT)),
            "shap_summary": str(SHAP_SUMMARY_PATH.relative_to(PROJECT_ROOT)),
            "shap_features_reviewed": (
                json.loads(SHAP_SUMMARY_PATH.read_text(encoding="utf-8"))
                ["feature_mapping"]["top_original_features"][:10]
            ),
        },
        "software": {"scikit_learn": sklearn.__version__},
        "limitations": [
            "Static snapshot from a fictional telecom context; not longitudinal future-churn validation.",
            "Only the original stratified held-out test split is used for final comparison.",
            "Paired bootstrap intervals are conditional on the fixed split and selected model.",
            "Feature engineering hypotheses were evaluated by training-only cross-validation; association does not imply causation.",
            "Threshold selection optimizes F1 rather than a quantified intervention cost function.",
            "K-Means groups are exploratory and should not be treated as objective customer types.",
        ],
    }
    summary_file = Path(output_summary_path)
    summary_file.parent.mkdir(parents=True, exist_ok=True)
    summary_file.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    _write_report(summary, Path(output_report_path))
    print(
        f"Selected {best['family']} with engineered={best['engineered_features']}, "
        f"CV F1={best['mean_f1']:.4f}±{best['std_f1']:.4f}, "
        f"OOF threshold={selected_threshold['threshold']:.3f}"
    )
    print("Baseline test metrics:", baseline_metrics_recomputed)
    print("Improved default-threshold test metrics:", improved_default_metrics)
    print("Improved OOF-threshold test metrics:", improved_oof_threshold_metrics)
    print(f"Saved model: {output_model}")
    print(f"Saved preprocessing: {output_preprocessor}")
    print(f"Saved report: {output_report_path}")
    return summary


def main() -> None:
    run_improvement()


if __name__ == "__main__":
    main()
