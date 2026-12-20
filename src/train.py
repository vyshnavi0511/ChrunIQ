"""Train reproducible churn-classification pipelines using training data only."""

from __future__ import annotations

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
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.utils.class_weight import compute_sample_weight

from src.preprocessing import (
    DEFAULT_DATA_PATH,
    IDENTIFIER_COLUMN,
    RANDOM_STATE,
    TARGET_COLUMN,
    PROJECT_ROOT,
    prepare_dataset,
)

DEFAULT_MODEL_DIR = PROJECT_ROOT / "models"
DEFAULT_SUMMARY_PATH = PROJECT_ROOT / "reports" / "model_training_summary.json"
CV_SPLITS = 5


def build_classifiers(random_state: int = RANDOM_STATE) -> dict[str, Any]:
    """Return baseline estimators and their imbalance handling configuration."""
    return {
        "logistic_regression": LogisticRegression(
            max_iter=2000,
            class_weight="balanced",
            random_state=random_state,
        ),
        "decision_tree": DecisionTreeClassifier(
            max_depth=8,
            min_samples_leaf=5,
            class_weight="balanced",
            random_state=random_state,
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=200,
            min_samples_leaf=2,
            class_weight="balanced_subsample",
            random_state=random_state,
            n_jobs=1,
        ),
        # GradientBoostingClassifier has no class_weight parameter; balanced
        # sample weights are calculated from each training fold below.
        "gradient_boosting": GradientBoostingClassifier(
            n_estimators=100,
            learning_rate=0.1,
            max_depth=3,
            random_state=random_state,
        ),
    }


def build_model_pipeline(preprocessor: Any, classifier: Any) -> Any:
    """Clone the existing preprocessor so each fit learns only from its data."""
    from sklearn.pipeline import Pipeline

    return Pipeline(
        steps=[
            ("preprocessing", clone(preprocessor)),
            ("classifier", clone(classifier)),
        ]
    )


def _fit_with_training_weights(
    pipeline: Any,
    X: pd.DataFrame,
    y: pd.Series,
    *,
    use_sample_weights: bool,
) -> None:
    """Fit one pipeline, deriving optional class weights only from its fit labels."""
    fit_params: dict[str, Any] = {}
    if use_sample_weights:
        fit_params["classifier__sample_weight"] = compute_sample_weight(
            class_weight="balanced",
            y=y,
        )
    pipeline.fit(X, y, **fit_params)


def _cross_validate_training_data(
    pipeline: Any,
    X: pd.DataFrame,
    y: pd.Series,
    *,
    model_name: str,
    cv_splits: int,
    random_state: int,
) -> dict[str, Any]:
    """Score stratified folds, fitting preprocessing within each training fold."""
    splitter = StratifiedKFold(
        n_splits=cv_splits,
        shuffle=True,
        random_state=random_state,
    )
    fold_results: list[dict[str, float]] = []
    for fold_number, (train_indices, validation_indices) in enumerate(
        splitter.split(X, y),
        start=1,
    ):
        X_fold_train = X.iloc[train_indices]
        X_fold_validation = X.iloc[validation_indices]
        y_fold_train = y.iloc[train_indices]
        y_fold_validation = y.iloc[validation_indices]

        fold_pipeline = clone(pipeline)
        _fit_with_training_weights(
            fold_pipeline,
            X_fold_train,
            y_fold_train,
            use_sample_weights=model_name == "gradient_boosting",
        )
        predictions = fold_pipeline.predict(X_fold_validation)
        fold_results.append(
            {
                "fold": fold_number,
                "accuracy": float(accuracy_score(y_fold_validation, predictions)),
                "f1": float(
                    f1_score(
                        y_fold_validation,
                        predictions,
                        pos_label="Yes",
                        zero_division=0,
                    )
                ),
            }
        )

    return {
        "fold_scores": fold_results,
        "mean_accuracy": float(np.mean([score["accuracy"] for score in fold_results])),
        "std_accuracy": float(np.std([score["accuracy"] for score in fold_results])),
        "mean_f1": float(np.mean([score["f1"] for score in fold_results])),
        "std_f1": float(np.std([score["f1"] for score in fold_results])),
    }


def train_models(
    *,
    data_path: str | Path = DEFAULT_DATA_PATH,
    model_dir: str | Path = DEFAULT_MODEL_DIR,
    summary_path: str | Path = DEFAULT_SUMMARY_PATH,
    cv_splits: int = CV_SPLITS,
    random_state: int = RANDOM_STATE,
) -> dict[str, Any]:
    """Cross-validate baseline models and fit final pipelines on training rows."""
    if cv_splits < 2:
        raise ValueError("cv_splits must be at least 2.")

    # prepare_dataset owns the project's canonical stratified split. Its raw
    # X_train is used here; transformed data and all test rows are never used.
    prepared = prepare_dataset(data_path, random_state=random_state)
    classifiers = build_classifiers(random_state)
    output_dir = Path(model_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    model_results: dict[str, Any] = {}
    for model_name, classifier in classifiers.items():
        pipeline = build_model_pipeline(prepared.preprocessor, classifier)
        with warnings.catch_warnings(record=True) as caught_warnings:
            warnings.simplefilter("always")
            cross_validation = _cross_validate_training_data(
                pipeline,
                prepared.X_train,
                prepared.y_train,
                model_name=model_name,
                cv_splits=cv_splits,
                random_state=random_state,
            )
            # Fit the persisted model on the complete training split only.
            _fit_with_training_weights(
                pipeline,
                prepared.X_train,
                prepared.y_train,
                use_sample_weights=model_name == "gradient_boosting",
            )

        artifact_path = output_dir / f"{model_name}.joblib"
        joblib.dump(pipeline, artifact_path)
        model_results[model_name] = {
            "estimator": classifier.__class__.__name__,
            "configuration": classifier.get_params(deep=False),
            "imbalance_handling": (
                "balanced sample_weight computed from each fit's training labels"
                if model_name == "gradient_boosting"
                else f"class_weight={classifier.get_params(deep=False)['class_weight']}"
            ),
            "cross_validation": cross_validation,
            "artifact": str(artifact_path.resolve().relative_to(PROJECT_ROOT)),
            "preprocessing_included": True,
            "warnings": [
                {"category": warning.category.__name__, "message": str(warning.message)}
                for warning in caught_warnings
            ],
        }
        print(
            f"{model_name}: "
            f"CV accuracy={cross_validation['mean_accuracy']:.4f} "
            f"+/- {cross_validation['std_accuracy']:.4f}; "
            f"CV F1={cross_validation['mean_f1']:.4f} "
            f"+/- {cross_validation['std_f1']:.4f}; "
            f"warnings={len(caught_warnings)}; saved={artifact_path}"
        )

    class_counts = prepared.y_train.value_counts().sort_index()
    summary = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset": str(Path(data_path).resolve()),
        "target": TARGET_COLUMN,
        "excluded_feature": IDENTIFIER_COLUMN,
        "split": {
            "strategy": "stratified train/test split from preprocessing.prepare_dataset",
            "test_size": 0.2,
            "random_state": random_state,
            "training_rows": len(prepared.X_train),
            "testing_rows_reserved_for_future_evaluation": len(prepared.X_test),
            "training_features_before_transformation": len(prepared.X_train.columns),
            "training_class_counts": {
                str(label): int(count) for label, count in class_counts.items()
            },
        },
        "cross_validation": {
            "strategy": "StratifiedKFold",
            "folds": cv_splits,
            "shuffle": True,
            "random_state": random_state,
            "scoring": ["accuracy", "f1 (positive class: Yes)"],
            "test_split_used_for_training_or_model_selection": False,
            "preprocessing_fitted_within_each_training_fold": True,
        },
        "preprocessing": {
            "reused_from": "src.preprocessing.prepare_dataset",
            "fitted_on_full_training_split_for_final_models": True,
            "fitted_on_training_fold_only_during_cross_validation": True,
            "steps": [
                "numeric median imputation with missingness indicators",
                "numeric standard scaling",
                "categorical most-frequent imputation",
                "categorical one-hot encoding with unknown values ignored",
            ],
        },
        "scikit_learn_version": sklearn.__version__,
        "models": model_results,
        "note": (
            "Cross-validation scores summarize training data for baseline comparison. "
            "The held-out test split was not used for fitting, tuning, or model selection. "
            "This is model training, not final evaluation."
        ),
    }

    summary_file = Path(summary_path)
    summary_file.parent.mkdir(parents=True, exist_ok=True)
    with summary_file.open("w", encoding="utf-8") as file:
        json.dump(summary, file, indent=2, allow_nan=False)
        file.write("\n")
    print(f"Training summary saved to: {summary_file.resolve()}")
    return summary


def main() -> None:
    """Train all configured baselines and write their metadata."""
    summary = train_models()
    print(f"Successfully trained {len(summary['models'])} model pipelines.")
    for model_name, result in summary["models"].items():
        print(f"{model_name} warnings: {len(result['warnings'])}")


if __name__ == "__main__":
    main()
