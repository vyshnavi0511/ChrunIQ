"""Evaluate saved churn pipelines and produce reproducible reports and charts."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.base import clone
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.utils.class_weight import compute_sample_weight

from src.preprocessing import (
    DEFAULT_DATA_PATH,
    PROJECT_ROOT,
    RANDOM_STATE,
    TEST_SIZE,
    prepare_dataset,
)
from src.train import (
    DEFAULT_MODEL_DIR,
    DEFAULT_SUMMARY_PATH as TRAINING_SUMMARY_PATH,
    _fit_with_training_weights,
    build_model_pipeline,
)

POSITIVE_LABEL = "Yes"
NEGATIVE_LABEL = "No"
LABELS = [NEGATIVE_LABEL, POSITIVE_LABEL]
DEFAULT_EVALUATION_SUMMARY_PATH = PROJECT_ROOT / "reports" / "model_evaluation_summary.json"
DEFAULT_EVALUATION_REPORT_PATH = PROJECT_ROOT / "reports" / "model_evaluation.md"
DEFAULT_FIGURES_DIR = PROJECT_ROOT / "reports" / "figures"
THRESHOLD_GRID = np.linspace(0.1, 0.9, 17)


def positive_class_scores(pipeline: Any, X: pd.DataFrame) -> tuple[np.ndarray, str]:
    """Return a continuous score for Churn=Yes, preferring calibrated probabilities."""
    classifier = pipeline.named_steps["classifier"]
    if hasattr(pipeline, "predict_proba"):
        probabilities = pipeline.predict_proba(X)
        classes = list(classifier.classes_)
        if POSITIVE_LABEL not in classes:
            raise ValueError(f"Model classes do not include positive label {POSITIVE_LABEL!r}.")
        return probabilities[:, classes.index(POSITIVE_LABEL)], "predict_proba"
    if hasattr(pipeline, "decision_function"):
        scores = np.asarray(pipeline.decision_function(X))
        classes = list(classifier.classes_)
        if scores.ndim == 1:
            if len(classes) != 2:
                raise ValueError("A one-dimensional decision score requires binary classes.")
            if classes[1] == POSITIVE_LABEL:
                return scores, "decision_function"
            return -scores, "decision_function (sign reversed for Churn=Yes)"
        if POSITIVE_LABEL not in classes:
            raise ValueError(f"Model classes do not include positive label {POSITIVE_LABEL!r}.")
        return scores[:, classes.index(POSITIVE_LABEL)], "decision_function"
    return np.full(len(X), np.nan, dtype=float), "unavailable (no continuous score method)"


def calculate_metrics(
    y_true: pd.Series,
    predictions: np.ndarray,
    scores: np.ndarray,
) -> dict[str, Any]:
    """Calculate positive-class metrics and class-explicit classification report."""
    y_binary = np.asarray(y_true == POSITIVE_LABEL, dtype=int)
    prediction_binary = np.asarray(predictions == POSITIVE_LABEL, dtype=int)
    ranking_available = (
        len(np.unique(y_binary)) == 2
        and np.isfinite(scores).all()
        and len(np.unique(scores)) > 1
    )
    return {
        "accuracy": float(accuracy_score(y_true, predictions)),
        "precision": float(
            precision_score(y_true, predictions, pos_label=POSITIVE_LABEL, zero_division=0)
        ),
        "recall": float(
            recall_score(y_true, predictions, pos_label=POSITIVE_LABEL, zero_division=0)
        ),
        "f1": float(
            f1_score(y_true, predictions, pos_label=POSITIVE_LABEL, zero_division=0)
        ),
        "roc_auc": float(roc_auc_score(y_binary, scores)) if ranking_available else None,
        "average_precision": float(average_precision_score(y_binary, scores)) if ranking_available else None,
        "confusion_matrix": confusion_matrix(y_true, predictions, labels=LABELS).tolist(),
        "classification_report": classification_report(
            y_true,
            predictions,
            labels=LABELS,
            target_names=LABELS,
            output_dict=True,
            zero_division=0,
        ),
        "predicted_positive_count": int(prediction_binary.sum()),
    }


def _training_oof_scores(
    model_name: str,
    fitted_pipeline: Any,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    *,
    n_splits: int,
    random_state: int,
) -> tuple[np.ndarray, str]:
    """Create training-only out-of-fold positive scores for threshold selection."""
    splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    oof_scores = np.full(len(X_train), np.nan, dtype=float)
    score_source: str | None = None
    for train_indices, validation_indices in splitter.split(X_train, y_train):
        fold_pipeline = build_model_pipeline(
            fitted_pipeline.named_steps["preprocessing"],
            fitted_pipeline.named_steps["classifier"],
        )
        _fit_with_training_weights(
            fold_pipeline,
            X_train.iloc[train_indices],
            y_train.iloc[train_indices],
            use_sample_weights=model_name == "gradient_boosting",
        )
        fold_scores, fold_score_source = positive_class_scores(
            fold_pipeline,
            X_train.iloc[validation_indices],
        )
        if score_source is None:
            score_source = fold_score_source
        elif fold_score_source != score_source:
            raise RuntimeError(f"Inconsistent score methods across {model_name} folds.")
        oof_scores[validation_indices] = fold_scores
    if not np.isfinite(oof_scores).all() and score_source != "unavailable (no continuous score method)":
        raise RuntimeError(f"Out-of-fold scores were not produced for every {model_name} row.")
    return oof_scores, score_source or "unavailable"


def _threshold_metrics(
    y_true: pd.Series,
    scores: np.ndarray,
    threshold: float,
) -> dict[str, Any]:
    predictions = np.where(scores >= threshold, POSITIVE_LABEL, NEGATIVE_LABEL)
    tn, fp, fn, tp = confusion_matrix(y_true, predictions, labels=LABELS).ravel()
    return {
        "threshold": float(threshold),
        "precision": float(
            precision_score(y_true, predictions, pos_label=POSITIVE_LABEL, zero_division=0)
        ),
        "recall": float(
            recall_score(y_true, predictions, pos_label=POSITIVE_LABEL, zero_division=0)
        ),
        "f1": float(
            f1_score(y_true, predictions, pos_label=POSITIVE_LABEL, zero_division=0)
        ),
        "true_negatives": int(tn),
        "false_positives": int(fp),
        "false_negatives": int(fn),
        "true_positives": int(tp),
    }


def _select_threshold(curve: list[dict[str, Any]]) -> dict[str, Any]:
    """Select the maximum training-OOF F1 threshold, breaking ties near 0.5."""
    return max(curve, key=lambda row: (row["f1"], -abs(row["threshold"] - 0.5)))


def _plot_confusion_matrix(model_name: str, values: list[list[int]], path: Path) -> None:
    fig, ax = plt.subplots(figsize=(5, 4))
    sns.heatmap(
        values,
        annot=True,
        fmt="d",
        cmap="Blues",
        cbar=False,
        xticklabels=LABELS,
        yticklabels=LABELS,
        ax=ax,
    )
    ax.set(title=f"{model_name.replace('_', ' ').title()} — Test Confusion Matrix",
           xlabel="Predicted churn", ylabel="Actual churn")
    fig.tight_layout()
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def _create_evaluation_charts(
    results: dict[str, Any],
    thresholds: dict[str, Any],
    figures_dir: Path,
) -> dict[str, str]:
    figures_dir.mkdir(parents=True, exist_ok=True)
    model_names = list(results)
    short_names = [name.replace("_", " ").title() for name in model_names]
    metrics = ["accuracy", "precision", "recall", "f1"]

    comparison_path = figures_dir / "model_comparison.png"
    comparison_data = pd.DataFrame(
        {name: [results[name]["test_metrics"][metric] for metric in metrics] for name in model_names},
        index=[metric.replace("_", " ").title() for metric in metrics],
    )
    ax = comparison_data.plot(kind="bar", figsize=(12, 6), ylim=(0, 1), rot=0)
    ax.set(title="Test-Set Model Comparison at Default Class Decisions",
           xlabel="Metric (positive class: Churn=Yes)", ylabel="Score")
    ax.legend(short_names, title="Model")
    ax.grid(axis="y", alpha=0.25)
    plt.tight_layout()
    plt.savefig(comparison_path, dpi=160, bbox_inches="tight")
    plt.close()

    for name in model_names:
        _plot_confusion_matrix(
            name,
            results[name]["test_metrics"]["confusion_matrix"],
            figures_dir / f"confusion_matrix_{name}.png",
        )

    roc_path = figures_dir / "roc_curves.png"
    fig, ax = plt.subplots(figsize=(8, 6))
    for name in model_names:
        scores = results[name]["test_scores"]
        if scores["roc_auc"] is None:
            continue
        false_positive_rate, true_positive_rate, _ = roc_curve(
            results[name]["y_test_binary"], scores["values"]
        )
        ax.plot(
            false_positive_rate,
            true_positive_rate,
            label=f"{name.replace('_', ' ').title()} (AUC={scores['roc_auc']:.3f})",
        )
    ax.plot([0, 1], [0, 1], "k--", label="Chance")
    ax.set(title="ROC Curves — Held-Out Test Set", xlabel="False positive rate", ylabel="True positive rate")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(roc_path, dpi=160, bbox_inches="tight")
    plt.close(fig)

    pr_path = figures_dir / "precision_recall_curves.png"
    fig, ax = plt.subplots(figsize=(8, 6))
    for name in model_names:
        scores = results[name]["test_scores"]
        if scores["average_precision"] is None:
            continue
        precision, recall, _ = precision_recall_curve(
            results[name]["y_test_binary"], scores["values"]
        )
        ax.plot(
            recall,
            precision,
            label=f"{name.replace('_', ' ').title()} (AP={scores['average_precision']:.3f})",
        )
    ax.set(title="Precision–Recall Curves — Held-Out Test Set",
           xlabel="Recall (Churn=Yes)", ylabel="Precision (Churn=Yes)")
    ax.legend(loc="best")
    fig.tight_layout()
    fig.savefig(pr_path, dpi=160, bbox_inches="tight")
    plt.close(fig)

    consolidated_path = figures_dir / "consolidated_model_performance.png"
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    ranking_metrics = ["accuracy", "precision", "recall", "f1", "roc_auc", "average_precision"]
    metric_names = ["Accuracy", "Precision", "Recall", "F1", "ROC-AUC", "Avg. Precision"]
    for name in model_names:
        values = [results[name]["test_metrics"][metric] for metric in ranking_metrics]
        axes[0].plot(metric_names, values, marker="o", label=name.replace("_", " ").title())
    axes[0].set(title="Held-Out Test Metrics", ylabel="Score", ylim=(0, 1))
    axes[0].tick_params(axis="x", rotation=25)
    axes[0].legend(fontsize=8)

    x = np.arange(len(model_names))
    width = 0.36
    train_f1 = [results[name]["training_metrics"]["f1"] for name in model_names]
    cv_f1 = [results[name]["training_cv_f1"] for name in model_names]
    axes[1].bar(x - width / 2, train_f1, width, label="In-sample training F1")
    axes[1].bar(x + width / 2, cv_f1, width, label="Training CV mean F1")
    axes[1].set(title="Training Fit vs Training Cross-Validation", ylabel="F1 (Churn=Yes)", ylim=(0, 1))
    axes[1].set_xticks(x, short_names, rotation=20, ha="right")
    axes[1].legend(fontsize=8)
    fig.suptitle("ChurnIQ — Consolidated Model Performance", fontsize=15)
    fig.tight_layout()
    fig.savefig(consolidated_path, dpi=160, bbox_inches="tight")
    plt.close(fig)

    threshold_path = figures_dir / "threshold_analysis.png"
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    plotted_thresholds = False
    for name, result in thresholds.items():
        curve = result["threshold_curve"]
        if not curve:
            continue
        plotted_thresholds = True
        axis_name = name.replace("_", " ").title()
        axes[0].plot(
            [row["threshold"] for row in curve],
            [row["precision"] for row in curve],
            marker=".",
            label=f"{axis_name} precision",
        )
        axes[0].plot(
            [row["threshold"] for row in curve],
            [row["recall"] for row in curve],
            marker=".",
            linestyle="--",
            label=f"{axis_name} recall",
        )
        axes[1].plot(
            [row["threshold"] for row in curve],
            [row["false_positives"] for row in curve],
            marker=".",
            label=f"{axis_name} false positives",
        )
        axes[1].plot(
            [row["threshold"] for row in curve],
            [row["false_negatives"] for row in curve],
            marker=".",
            linestyle="--",
            label=f"{axis_name} false negatives",
        )
    axes[0].set(title="Training OOF Precision and Recall by Threshold",
                xlabel="Probability threshold for Churn=Yes", ylabel="Score", ylim=(0, 1))
    axes[1].set(title="Training OOF Error Counts by Threshold",
                xlabel="Probability threshold for Churn=Yes", ylabel="Customer count")
    if plotted_thresholds:
        axes[0].legend(fontsize=7, ncol=2)
        axes[1].legend(fontsize=7, ncol=2)
    else:
        axes[0].text(0.5, 0.5, "No candidate supports probability threshold analysis",
                     ha="center", va="center", transform=axes[0].transAxes)
        axes[1].text(0.5, 0.5, "No candidate supports probability threshold analysis",
                     ha="center", va="center", transform=axes[1].transAxes)
    fig.tight_layout()
    fig.savefig(threshold_path, dpi=160, bbox_inches="tight")
    plt.close(fig)

    return {
        "model_comparison": str(comparison_path.resolve().relative_to(PROJECT_ROOT)),
        "roc_curves": str(roc_path.resolve().relative_to(PROJECT_ROOT)),
        "precision_recall_curves": str(pr_path.resolve().relative_to(PROJECT_ROOT)),
        "consolidated_model_performance": str(consolidated_path.resolve().relative_to(PROJECT_ROOT)),
        "threshold_analysis": str(threshold_path.resolve().relative_to(PROJECT_ROOT)),
        "confusion_matrices": {
            name: str((figures_dir / f"confusion_matrix_{name}.png").resolve().relative_to(PROJECT_ROOT))
            for name in model_names
        },
    }


def _best_model_name(results: dict[str, Any], metric: str) -> str | None:
    available = [
        name for name in results
        if results[name]["test_metrics"][metric] is not None
    ]
    return max(available, key=lambda name: results[name]["test_metrics"][metric]) if available else None


def _build_markdown_report(summary: dict[str, Any]) -> str:
    results = summary["models"]
    winners = {
        metric: _best_model_name(results, metric)
        for metric in (
            "accuracy",
            "precision",
            "recall",
            "f1",
            "roc_auc",
            "average_precision",
        )
    }
    lines = [
        "# ChurnIQ — Model Evaluation",
        "",
        "## Evaluation protocol",
        "",
        f"- Held-out evaluation used the deterministic stratified test split: {summary['split']['testing_rows']} rows; seed {summary['split']['random_state']}.",
        "- Test labels were not modified. Raw test features were passed directly to each saved fitted pipeline; its embedded preprocessor handled transformation.",
        "- Test metrics use each classifier's default `predict` decisions. The test set was not used to select a model or threshold.",
        "- Positive class for precision, recall, F1, reports, and confusion matrices is `Churn=Yes`.",
        "",
        "## Test-set results",
        "",
        "| Model | Accuracy | Precision (Yes) | Recall (Yes) | F1 (Yes) | ROC-AUC | Average precision |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for name, result in results.items():
        metrics = result["test_metrics"]
        roc_auc = "N/A" if metrics["roc_auc"] is None else f"{metrics['roc_auc']:.4f}"
        average_precision = (
            "N/A"
            if metrics["average_precision"] is None
            else f"{metrics['average_precision']:.4f}"
        )
        lines.append(
            f"| {name.replace('_', ' ').title()} | {metrics['accuracy']:.4f} | "
            f"{metrics['precision']:.4f} | {metrics['recall']:.4f} | {metrics['f1']:.4f} | "
            f"{roc_auc} | {average_precision} |"
        )

    metric_labels = {
        "accuracy": "Accuracy",
        "precision": "Precision",
        "recall": "Recall",
        "f1": "F1 (precision/recall balance)",
        "roc_auc": "ROC-AUC",
        "average_precision": "Average precision",
    }
    lines.extend(["", "## Metric leaders", ""])
    for metric, model_name in winners.items():
        if model_name is None:
            lines.append(f"- **{metric_labels[metric]}:** unavailable; no model exposes continuous scores.")
        else:
            value = results[model_name]["test_metrics"][metric]
            lines.append(f"- **{metric_labels[metric]}:** {model_name.replace('_', ' ').title()} ({value:.4f}).")

    lines.extend(
        [
            "",
            "## Threshold analysis",
            "",
            "Thresholds were explored only with out-of-fold probability predictions generated from training rows. Candidate models were chosen from the saved training cross-validation F1 results; no test-set result informed candidate selection or threshold choice. For a transparent baseline, the reported candidate threshold maximizes pooled out-of-fold F1 over thresholds 0.10–0.90 (ties prefer the value nearest 0.50). This treats precision and recall symmetrically; it is not a business-optimal threshold without churn-contact costs, intervention capacity, and the relative costs of false positives and false negatives. Held-out test results above remain at each model's default `predict` threshold and are not retuned.",
            "",
            "| Candidate | OOF-selected threshold | OOF precision | OOF recall | OOF F1 | False positives | False negatives |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for name, threshold_result in summary["threshold_analysis"]["models"].items():
        chosen = threshold_result["selected_threshold"]
        if chosen is None:
            lines.append(f"| {name.replace('_', ' ').title()} | unavailable | — | — | — | — | — |")
            continue
        lines.append(
            f"| {name.replace('_', ' ').title()} | {chosen['threshold']:.2f} | "
            f"{chosen['precision']:.4f} | {chosen['recall']:.4f} | {chosen['f1']:.4f} | "
            f"{chosen['false_positives']} | {chosen['false_negatives']} |"
        )
    lines.extend(
        [
            "",
            "Raising a threshold generally reduces positive classifications and false positives, but may increase false negatives and miss customers who would churn; lowering it generally increases recall and intervention volume, with more false positives. A false positive is a predicted churner who is labeled `No`; a false negative is a missed churner labeled `Yes` in the data.",
            "",
            "## Overfitting and limitations",
            "",
        ]
    )
    for name, result in results.items():
        train_f1 = result["training_metrics"]["f1"]
        cv_f1 = result["training_cv_f1"]
        gap = train_f1 - cv_f1
        assessment = "a notable apparent fit gap" if gap > 0.10 else "no large training-F1/CV-F1 gap by this simple check"
        lines.append(
            f"- **{name.replace('_', ' ').title()}:** in-sample training F1={train_f1:.4f}, "
            f"training CV mean F1={cv_f1:.4f}, gap={gap:.4f}; {assessment}."
        )
    lines.extend(
        [
            "",
            "This gap check is descriptive, not a formal overfitting test. The sample is a static snapshot from a fictional telecom context; it does not demonstrate causal drivers or validate performance over a future time horizon. Metrics depend on this single stratified split, and threshold performance may change under different prevalence, intervention costs, or customer populations. Cross-validation and threshold estimation used only training rows; final independent evaluation uses the held-out test split. Probability calibration has not been assessed.",
            "",
            "## Generated figures",
            "",
        ]
    )
    for name, path in summary["figures"].items():
        if isinstance(path, str):
            lines.append(f"- [{name.replace('_', ' ').title()}](../{path.replace(chr(92), '/')})")
        else:
            for model_name, model_path in path.items():
                lines.append(
                    f"- [Confusion matrix — {model_name.replace('_', ' ').title()}]"
                    f"(../{model_path.replace(chr(92), '/')})"
                )
    return "\n".join(lines) + "\n"


def evaluate_models(
    *,
    data_path: str | Path = DEFAULT_DATA_PATH,
    model_dir: str | Path = DEFAULT_MODEL_DIR,
    training_summary_path: str | Path = TRAINING_SUMMARY_PATH,
    summary_path: str | Path = DEFAULT_EVALUATION_SUMMARY_PATH,
    report_path: str | Path = DEFAULT_EVALUATION_REPORT_PATH,
    figures_dir: str | Path = DEFAULT_FIGURES_DIR,
) -> dict[str, Any]:
    """Evaluate saved models and create reports without training on test rows."""
    training_summary = json.loads(Path(training_summary_path).read_text(encoding="utf-8"))
    split_metadata = training_summary["split"]
    random_state = int(split_metadata["random_state"])
    test_size = float(split_metadata["test_size"])
    cv_metadata = training_summary["cross_validation"]
    cv_splits = int(cv_metadata["folds"])

    if split_metadata["strategy"] != "stratified train/test split from preprocessing.prepare_dataset":
        raise ValueError("Training summary uses an unsupported split strategy.")
    if split_metadata["training_rows"] + split_metadata["testing_rows_reserved_for_future_evaluation"] <= 0:
        raise ValueError("Training summary contains invalid split dimensions.")

    prepared = prepare_dataset(
        data_path,
        test_size=test_size,
        random_state=random_state,
    )
    expected_test_rows = int(split_metadata["testing_rows_reserved_for_future_evaluation"])
    if len(prepared.X_train) != int(split_metadata["training_rows"]) or len(prepared.X_test) != expected_test_rows:
        raise ValueError("Reconstructed split dimensions do not match the saved training metadata.")
    if set(prepared.X_train.columns).intersection({"customerID", "Churn"}):
        raise ValueError("Identifier or target leaked into model input features.")

    model_results: dict[str, Any] = {}
    loaded_pipelines: dict[str, Any] = {}
    training_model_metadata = training_summary["models"]
    for model_name, model_metadata in training_model_metadata.items():
        artifact_path = Path(model_dir) / f"{model_name}.joblib"
        if not artifact_path.is_file():
            raise FileNotFoundError(f"Trained model artifact not found: {artifact_path}")
        pipeline = joblib.load(artifact_path)
        if not hasattr(pipeline, "named_steps") or not {
            "preprocessing",
            "classifier",
        }.issubset(pipeline.named_steps):
            raise TypeError(f"Model artifact does not contain the expected fitted pipeline: {artifact_path}")
        if not hasattr(pipeline.named_steps["classifier"], "classes_"):
            raise ValueError(f"Model classifier is not fitted: {artifact_path}")
        loaded_pipelines[model_name] = pipeline

        predictions = pipeline.predict(prepared.X_test)
        scores, score_source = positive_class_scores(pipeline, prepared.X_test)
        test_metrics = calculate_metrics(prepared.y_test, predictions, scores)
        training_predictions = pipeline.predict(prepared.X_train)
        training_scores, _ = positive_class_scores(pipeline, prepared.X_train)
        training_metrics = calculate_metrics(prepared.y_train, training_predictions, training_scores)
        model_results[model_name] = {
            "estimator": model_metadata["estimator"],
            "artifact": model_metadata["artifact"],
            "preprocessing_included": True,
            "score_source": score_source,
            "test_metrics": test_metrics,
            "training_metrics": training_metrics,
            "training_cv_f1": model_metadata["cross_validation"]["mean_f1"],
            "training_cv_accuracy": model_metadata["cross_validation"]["mean_accuracy"],
            "test_scores": {
                "roc_auc": test_metrics["roc_auc"],
                "average_precision": test_metrics["average_precision"],
                "values": scores,
            },
            "y_test_binary": (prepared.y_test == POSITIVE_LABEL).astype(int).to_numpy(),
        }

    candidates = sorted(
        training_model_metadata,
        key=lambda name: training_model_metadata[name]["cross_validation"]["mean_f1"],
        reverse=True,
    )[: min(3, len(training_model_metadata))]
    threshold_results: dict[str, Any] = {}
    for model_name in candidates:
        oof_scores, oof_score_source = _training_oof_scores(
            model_name,
            loaded_pipelines[model_name],
            prepared.X_train,
            prepared.y_train,
            n_splits=cv_splits,
            random_state=random_state,
        )
        if oof_score_source != "predict_proba":
            threshold_results[model_name] = {
                "selection_source": "out-of-fold predictions from training rows only",
                "candidate_selection_source": "saved training cross-validation mean F1",
                "score_source": oof_score_source,
                "threshold_curve": [],
                "selected_threshold": None,
                "selection_objective": None,
                "test_set_used_for_selection": False,
                "note": "Probability threshold tuning requires predict_proba; this model does not provide it.",
            }
            continue
        curve = [
            _threshold_metrics(prepared.y_train, oof_scores, float(threshold))
            for threshold in THRESHOLD_GRID
        ]
        threshold_results[model_name] = {
            "selection_source": "out-of-fold predictions from training rows only",
            "candidate_selection_source": "saved training cross-validation mean F1",
            "score_source": oof_score_source,
            "threshold_curve": curve,
            "selected_threshold": _select_threshold(curve),
            "selection_objective": "maximum pooled out-of-fold F1; ties prefer threshold nearest 0.50",
            "test_set_used_for_selection": False,
        }

    results_for_charts = {}
    for name, result in model_results.items():
        test_scores = result["test_scores"].pop("values")
        y_test_binary = result.pop("y_test_binary")
        results_for_charts[name] = {
            **result,
            "test_scores": {
                "roc_auc": result["test_metrics"]["roc_auc"],
                "average_precision": result["test_metrics"]["average_precision"],
                "values": test_scores,
            },
            "y_test_binary": y_test_binary,
        }
    figure_paths = _create_evaluation_charts(
        results_for_charts,
        threshold_results,
        Path(figures_dir),
    )

    summary = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset": str(Path(data_path).resolve()),
        "positive_class": POSITIVE_LABEL,
        "split": {
            "strategy": split_metadata["strategy"],
            "test_size": test_size,
            "random_state": random_state,
            "training_rows": len(prepared.X_train),
            "testing_rows": len(prepared.X_test),
            "training_class_counts": {
                str(label): int(count) for label, count in prepared.y_train.value_counts().items()
            },
            "testing_class_counts": {
                str(label): int(count) for label, count in prepared.y_test.value_counts().items()
            },
        },
        "protocol": {
            "saved_fitted_pipelines_loaded": list(loaded_pipelines),
            "raw_test_features_passed_to_embedded_preprocessor": True,
            "customerID_excluded": True,
            "Churn_excluded_from_features": True,
            "test_labels_modified": False,
            "test_set_used_for_training_or_model_selection": False,
            "test_predictions_use_classifier_default_predict": True,
            "threshold_selection_source": "training-only out-of-fold predictions",
            "threshold_selection_test_set_used": False,
        },
        "threshold_analysis": {
            "candidate_models": candidates,
            "candidate_selection_basis": "training cross-validation mean F1 from training summary",
            "probability_thresholds": [float(value) for value in THRESHOLD_GRID],
            "models": threshold_results,
            "note": (
                "Selected thresholds are exploratory training-OOF choices maximizing F1, "
                "not evaluated test-set thresholds or business-optimal operating points."
            ),
        },
        "models": model_results,
        "figures": figure_paths,
        "limitations": [
            "The dataset is a static snapshot and does not validate churn prediction over a future horizon.",
            "Associations and model explanations do not establish causal churn reasons.",
            "Threshold selection uses training-only out-of-fold predictions; thresholds need business cost and capacity information.",
            "Results are tied to one held-out stratified split and this fictional telecom sample.",
            "Probability calibration was not evaluated.",
        ],
    }

    summary_file = Path(summary_path)
    summary_file.parent.mkdir(parents=True, exist_ok=True)
    summary_file.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    report_file = Path(report_path)
    report_file.parent.mkdir(parents=True, exist_ok=True)
    report_file.write_text(_build_markdown_report(summary), encoding="utf-8")
    print(f"Evaluation JSON saved to: {summary_file.resolve()}")
    print(f"Evaluation report saved to: {report_file.resolve()}")
    print(f"Generated {len(figure_paths['confusion_matrices']) + 5} figures in {Path(figures_dir).resolve()}")
    for model_name, result in model_results.items():
        metrics = result["test_metrics"]
        print(
            f"{model_name}: accuracy={metrics['accuracy']:.4f}, "
            f"precision={metrics['precision']:.4f}, recall={metrics['recall']:.4f}, "
            f"F1={metrics['f1']:.4f}, ROC-AUC={metrics['roc_auc']}, "
            f"AP={metrics['average_precision']}"
        )
    return summary


def main() -> None:
    evaluate_models()


if __name__ == "__main__":
    main()
