"""Generate SHAP explanations for the saved ChurnIQ Gradient Boosting pipeline."""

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
import shap

from src.evaluate import positive_class_scores
from src.preprocessing import DEFAULT_DATA_PATH, PROJECT_ROOT, prepare_dataset

MODEL_NAME = "gradient_boosting"
DEFAULT_MODEL_PATH = PROJECT_ROOT / "models" / f"{MODEL_NAME}.joblib"
DEFAULT_FIGURES_DIR = PROJECT_ROOT / "reports" / "figures" / "shap"
DEFAULT_DATA_DIR = PROJECT_ROOT / "reports" / "shap"
RANDOM_STATE = 42
BACKGROUND_SIZE = 100
GLOBAL_EXPLANATION_SIZE = 250
INDIVIDUAL_EXPLANATION_COUNT = 3


def _feature_name_mapping(preprocessor: Any) -> tuple[list[str], list[str], list[str]]:
    """Map transformed columns to encoded display labels and original source fields."""
    transformer = preprocessor.named_steps["preprocessor"]
    numeric_pipeline = transformer.named_transformers_["numeric"]
    categorical_pipeline = transformer.named_transformers_["categorical"]
    numeric_columns = list(transformer.transformers_[0][2])
    categorical_columns = list(transformer.transformers_[1][2])

    numeric_imputer = numeric_pipeline.named_steps["imputer"]
    numeric_names = numeric_imputer.get_feature_names_out(numeric_columns).tolist()
    numeric_sources = [
        name.removeprefix("missingindicator_")
        if name.startswith("missingindicator_")
        else name
        for name in numeric_names
    ]
    numeric_display = [
        f"{name.removeprefix('missingindicator_')} (missing)"
        if name.startswith("missingindicator_")
        else name
        for name in numeric_names
    ]

    encoder = categorical_pipeline.named_steps["encoder"]
    encoded_names = encoder.get_feature_names_out(categorical_columns).tolist()
    categorical_sources = [
        column
        for column, categories in zip(categorical_columns, encoder.categories_)
        for _ in categories
    ]
    categorical_display = []
    for source, encoded_name in zip(categorical_sources, encoded_names):
        prefix = f"{source}_"
        category = encoded_name[len(prefix):] if encoded_name.startswith(prefix) else encoded_name
        categorical_display.append(f"{source} = {category}")

    source_features = numeric_sources + categorical_sources
    display_names = numeric_display + categorical_display
    sklearn_names = preprocessor.get_feature_names_out().tolist()
    if len(source_features) != len(sklearn_names) or len(display_names) != len(sklearn_names):
        raise ValueError("Could not map every transformed feature back to its source feature.")
    return sklearn_names, display_names, source_features


def _aggregate_shap_values(
    values: np.ndarray,
    source_features: list[str],
    original_features: list[str],
) -> np.ndarray:
    """Sum encoded-column SHAP contributions into their original source columns."""
    if values.ndim != 2 or values.shape[1] != len(source_features):
        raise ValueError("SHAP values and transformed feature mapping have incompatible shapes.")
    aggregated = np.zeros((values.shape[0], len(original_features)), dtype=float)
    original_indices = {name: index for index, name in enumerate(original_features)}
    for encoded_index, source_name in enumerate(source_features):
        if source_name not in original_indices:
            raise ValueError(f"Transformed feature maps to unknown source feature {source_name!r}.")
        aggregated[:, original_indices[source_name]] += values[:, encoded_index]
    return aggregated


def _select_individual_rows(probabilities: np.ndarray, count: int) -> list[int]:
    """Select distinct test rows nearest low, medium, and high probability anchors."""
    anchors = np.linspace(0.2, 0.8, num=count)
    selected: list[int] = []
    for anchor in anchors:
        ordered_indices = np.argsort(np.abs(probabilities - anchor))
        candidate = next((int(index) for index in ordered_indices if int(index) not in selected), None)
        if candidate is not None:
            selected.append(candidate)
    return selected


def _make_shap_explanation(
    values: np.ndarray,
    base_values: np.ndarray,
    feature_names: list[str],
) -> shap.Explanation:
    explanation = shap.Explanation(
        values=np.asarray(values).reshape(1, -1),
        base_values=np.asarray(base_values).reshape(1),
        feature_names=feature_names,
    )
    return explanation[0]


def explain_model(
    *,
    data_path: str | Path = DEFAULT_DATA_PATH,
    model_path: str | Path = DEFAULT_MODEL_PATH,
    figures_dir: str | Path = DEFAULT_FIGURES_DIR,
    data_dir: str | Path = DEFAULT_DATA_DIR,
    background_size: int = BACKGROUND_SIZE,
    global_sample_size: int = GLOBAL_EXPLANATION_SIZE,
    individual_count: int = INDIVIDUAL_EXPLANATION_COUNT,
    random_state: int = RANDOM_STATE,
) -> dict[str, Any]:
    """Explain a saved fitted model without changing or retraining that artifact."""
    if background_size < 1 or global_sample_size < 1 or individual_count < 1:
        raise ValueError("Explanation sample sizes must be positive.")
    pipeline_path = Path(model_path)
    if not pipeline_path.is_file():
        raise FileNotFoundError(f"Saved model not found: {pipeline_path}")
    pipeline = joblib.load(pipeline_path)
    if not {"preprocessing", "classifier"}.issubset(pipeline.named_steps):
        raise TypeError("Saved model must contain preprocessing and classifier pipeline steps.")
    classifier = pipeline.named_steps["classifier"]
    if not hasattr(classifier, "estimators_"):
        raise TypeError("TreeExplainer configuration expects a fitted tree-ensemble classifier.")
    if not hasattr(classifier, "classes_") or "Yes" not in classifier.classes_:
        raise ValueError("Fitted model must include Churn='Yes' as a class.")

    prepared = prepare_dataset(data_path, random_state=random_state)
    X_test = prepared.X_test
    y_test = prepared.y_test
    if "customerID" in X_test.columns or "Churn" in X_test.columns:
        raise ValueError("Identifier or target leaked into explanatory features.")

    model_preprocessor = pipeline.named_steps["preprocessing"]
    X_test_transformed = model_preprocessor.transform(X_test)
    transformed_names, display_names, source_features = _feature_name_mapping(model_preprocessor)
    if X_test_transformed.shape[1] != len(transformed_names):
        raise ValueError("Transformed test data does not align with fitted feature names.")

    rng = np.random.default_rng(random_state)
    background_count = min(background_size, len(prepared.X_train))
    background_indices = np.sort(
        rng.choice(len(prepared.X_train), size=background_count, replace=False)
    )
    background = model_preprocessor.transform(prepared.X_train.iloc[background_indices])
    explanation_count = min(global_sample_size, len(X_test))
    global_indices = np.sort(
        rng.choice(len(X_test), size=explanation_count, replace=False)
    )
    explanation_data = X_test_transformed[global_indices]

    explainer = shap.TreeExplainer(classifier, data=background)
    shap_output = explainer(explanation_data, check_additivity=True)
    shap_values = np.asarray(shap_output.values)
    if shap_values.ndim == 3:
        yes_index = list(classifier.classes_).index("Yes")
        shap_values = shap_values[:, :, yes_index]
        base_values = np.asarray(shap_output.base_values)
        if base_values.ndim == 2:
            base_values = base_values[:, yes_index]
    elif shap_values.ndim == 2:
        base_values = np.asarray(shap_output.base_values)
    else:
        raise ValueError(f"Unexpected SHAP output shape: {shap_values.shape}")
    if shap_values.shape != explanation_data.shape:
        raise ValueError(
            f"SHAP values shape {shap_values.shape} does not match model input {explanation_data.shape}."
        )
    base_values = np.broadcast_to(np.asarray(base_values).reshape(-1), (explanation_count,))

    original_feature_names = X_test.columns.tolist()
    aggregated_values = _aggregate_shap_values(
        shap_values,
        source_features,
        original_feature_names,
    )
    importance = pd.DataFrame(
        {
            "feature": original_feature_names,
            "mean_absolute_shap_raw_output": np.mean(np.abs(aggregated_values), axis=0),
            "mean_signed_shap_raw_output": np.mean(aggregated_values, axis=0),
        }
    ).sort_values("mean_absolute_shap_raw_output", ascending=False, ignore_index=True)

    encoded_importance = pd.DataFrame(
        {
            "transformed_feature": display_names,
            "source_feature": source_features,
            "mean_absolute_shap_raw_output": np.mean(np.abs(shap_values), axis=0),
            "mean_signed_shap_raw_output": np.mean(shap_values, axis=0),
        }
    ).sort_values("mean_absolute_shap_raw_output", ascending=False, ignore_index=True)

    test_probabilities, score_method = positive_class_scores(pipeline, X_test)
    selected_indices = _select_individual_rows(test_probabilities, individual_count)
    individual_rows: list[dict[str, Any]] = []
    individual_summaries: list[dict[str, Any]] = []
    individual_base_values = []
    individual_shap_values = []

    for selected_index in selected_indices:
        row = X_test.iloc[[selected_index]]
        transformed_row = model_preprocessor.transform(row)
        row_shap = explainer(transformed_row, check_additivity=True)
        row_values = np.asarray(row_shap.values)
        if row_values.ndim == 3:
            yes_index = list(classifier.classes_).index("Yes")
            row_values = row_values[:, :, yes_index]
            row_base = np.asarray(row_shap.base_values)[:, yes_index]
        elif row_values.ndim == 2:
            row_base = np.asarray(row_shap.base_values).reshape(-1)
        else:
            raise ValueError(f"Unexpected individual SHAP output shape: {row_values.shape}")
        row_aggregated = _aggregate_shap_values(
            row_values,
            source_features,
            original_feature_names,
        )[0]
        base_value = float(row_base[0])
        predicted_probability = float(test_probabilities[selected_index])
        actual_label = str(y_test.iloc[selected_index])
        customer_id = str(prepared.X_test.index[selected_index])
        individual_base_values.append(base_value)
        individual_shap_values.append(row_aggregated)
        individual_summaries.append(
            {
                "test_row_index": int(prepared.X_test.index[selected_index]),
                "actual_churn_label": actual_label,
                "predicted_churn_probability": predicted_probability,
                "predicted_churn_label_default_threshold_0_5": (
                    "Yes" if predicted_probability >= 0.5 else "No"
                ),
                "base_value_raw_output": base_value,
                "explained_raw_output": float(base_value + row_aggregated.sum()),
            }
        )
        for feature_name, shap_value, raw_value in zip(
            original_feature_names,
            row_aggregated,
            row.iloc[0].tolist(),
        ):
            individual_rows.append(
                {
                    "test_row_index": int(prepared.X_test.index[selected_index]),
                    "actual_churn_label": actual_label,
                    "predicted_churn_probability": predicted_probability,
                    "predicted_churn_label_default_threshold_0_5": (
                        "Yes" if predicted_probability >= 0.5 else "No"
                    ),
                    "feature": feature_name,
                    "feature_value": raw_value,
                    "shap_value_raw_output": float(shap_value),
                    "contribution_direction": (
                        "toward higher model output" if shap_value > 0 else
                        "toward lower model output" if shap_value < 0 else "no contribution"
                    ),
                }
            )

    figures_path = Path(figures_dir)
    data_path_out = Path(data_dir)
    figures_path.mkdir(parents=True, exist_ok=True)
    data_path_out.mkdir(parents=True, exist_ok=True)

    shap.summary_plot(
        shap_values,
        features=explanation_data,
        feature_names=display_names,
        max_display=min(20, len(display_names)),
        show=False,
    )
    plt.title("SHAP Summary — Gradient Boosting (raw model output)")
    plt.tight_layout()
    summary_plot_path = figures_path / "shap_summary.png"
    plt.savefig(summary_plot_path, dpi=170, bbox_inches="tight")
    plt.close()

    shap.summary_plot(
        shap_values,
        features=explanation_data,
        feature_names=display_names,
        plot_type="bar",
        max_display=min(20, len(display_names)),
        show=False,
    )
    plt.title("Mean Absolute SHAP — Transformed Features")
    plt.tight_layout()
    encoded_bar_path = figures_path / "shap_bar_transformed_features.png"
    plt.savefig(encoded_bar_path, dpi=170, bbox_inches="tight")
    plt.close()

    fig, ax = plt.subplots(figsize=(9, 7))
    ranked_importance = importance.sort_values(
        "mean_absolute_shap_raw_output",
        ascending=True,
    )
    ax.barh(
        ranked_importance["feature"],
        ranked_importance["mean_absolute_shap_raw_output"],
        color="#3478a8",
    )
    ax.set(
        title="Global SHAP Importance by Original Feature",
        xlabel="Mean absolute summed SHAP value (raw model output)",
        ylabel="Original feature",
    )
    fig.tight_layout()
    original_bar_path = figures_path / "shap_global_importance_by_original_feature.png"
    fig.savefig(original_bar_path, dpi=170, bbox_inches="tight")
    plt.close(fig)

    for position, individual in enumerate(individual_summaries):
        explanation = _make_shap_explanation(
            individual_shap_values[position],
            np.asarray(individual_base_values[position]),
            original_feature_names,
        )
        shap.plots.waterfall(explanation, max_display=min(15, len(original_feature_names)), show=False)
        plt.title(
            "SHAP Contribution — "
            f"P(Churn=Yes)={individual['predicted_churn_probability']:.3f}; "
            f"actual={individual['actual_churn_label']}"
        )
        plt.tight_layout()
        waterfall_path = figures_path / f"shap_waterfall_customer_{position + 1}.png"
        plt.savefig(waterfall_path, dpi=170, bbox_inches="tight")
        plt.close()
        individual["waterfall_plot"] = str(
            waterfall_path.resolve().relative_to(PROJECT_ROOT)
        )

    importance_path = data_path_out / "global_feature_importance.csv"
    encoded_importance_path = data_path_out / "transformed_feature_importance.csv"
    individual_path = data_path_out / "individual_explanations.csv"
    importance.to_csv(importance_path, index=False)
    encoded_importance.to_csv(encoded_importance_path, index=False)
    pd.DataFrame(individual_rows).to_csv(individual_path, index=False)

    summary = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "model": MODEL_NAME,
        "estimator": classifier.__class__.__name__,
        "artifact": str(pipeline_path.resolve().relative_to(PROJECT_ROOT)),
        "shap_version": shap.__version__,
        "explainer": "TreeExplainer on fitted GradientBoostingClassifier with interventional background data",
        "explained_output": "raw model output (log-odds); SHAP contributions are not probabilities",
        "probability_method": score_method,
        "sample": {
            "test_rows": len(X_test),
            "background_training_rows": background_count,
            "global_test_explanation_rows": explanation_count,
            "individual_test_customers": individual_summaries,
            "random_state": random_state,
        },
        "feature_mapping": {
            "transformed_feature_count": len(transformed_names),
            "original_feature_count": len(original_feature_names),
            "categorical_one_hot_columns_aggregated_to_source_feature": True,
            "global_importance_aggregation": "mean absolute value of summed encoded SHAP contributions per original feature",
            "individual_aggregation": "sum encoded SHAP contributions per original feature",
            "top_original_features": importance.head(10).to_dict(orient="records"),
        },
        "additivity_check": {
            "method": "compare base value plus summed SHAP values to fitted classifier decision_function",
            "max_absolute_error_global_sample": float(
                np.max(
                    np.abs(
                        base_values + shap_values.sum(axis=1)
                        - classifier.decision_function(explanation_data)
                    )
                )
            ),
            "max_absolute_error_individuals": float(
                max(
                    abs(
                        individual["explained_raw_output"]
                        - float(
                            classifier.decision_function(
                                model_preprocessor.transform(
                                    X_test.loc[[individual["test_row_index"]]]
                                )
                            )[0]
                        )
                    )
                    for individual in individual_summaries
                )
            ),
        },
        "outputs": {
            "summary_plot": str(summary_plot_path.resolve().relative_to(PROJECT_ROOT)),
            "bar_plot_transformed_features": str(
                encoded_bar_path.resolve().relative_to(PROJECT_ROOT)
            ),
            "bar_plot_original_features": str(
                original_bar_path.resolve().relative_to(PROJECT_ROOT)
            ),
            "global_feature_importance_csv": str(
                importance_path.resolve().relative_to(PROJECT_ROOT)
            ),
            "transformed_feature_importance_csv": str(
                encoded_importance_path.resolve().relative_to(PROJECT_ROOT)
            ),
            "individual_explanations_csv": str(
                individual_path.resolve().relative_to(PROJECT_ROOT)
            ),
        },
        "limitations": [
            "SHAP describes this fitted model's behavior and does not establish causal churn reasons.",
            "TreeExplainer contributions are on the classifier's raw log-odds output scale, not churn probabilities.",
            "Global plots use a reproducible sample of held-out test rows and a training-only background sample.",
            "One-hot encoded contributions are summed by original feature for individual explanations; encoded-level results are also saved.",
            "Explanations depend on the chosen model, preprocessing, background distribution, and this static sample.",
        ],
    }
    summary_path = data_path_out / "shap_explanation_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    _write_explanation_readme(data_path_out / "README.md", summary)

    print(f"Explainer: {summary['explainer']}")
    print(f"Explained transformed features: {len(transformed_names)}")
    print(f"Generated {3 + len(individual_summaries)} SHAP plots in {figures_path.resolve()}")
    print(f"Saved explanation data in {data_path_out.resolve()}")
    print(f"Maximum global additivity error: {summary['additivity_check']['max_absolute_error_global_sample']:.3g}")
    print("Top original features:")
    print(importance.head(10).to_string(index=False))
    return summary


def _write_explanation_readme(path: Path, summary: dict[str, Any]) -> None:
    top_features = summary["feature_mapping"]["top_original_features"]
    lines = [
        "# SHAP explanation outputs",
        "",
        "These files explain the saved Gradient Boosting pipeline; the model was not retrained or modified.",
        "",
        "SHAP values in these outputs are on the fitted classifier's raw log-odds output scale. They are additive contributions to that model output, not percentage-point changes in churn probability. The individual customer probability and actual dataset label are recorded separately in `individual_explanations.csv`.",
        "",
        "One-hot encoded columns are combined by source feature for the original-feature ranking and individual waterfall plots. The transformed-feature ranking retains the individual encoded columns. Positive SHAP contributions move the model output toward Churn=Yes; negative contributions move it away. These describe model behavior and do not establish causal reasons for churn.",
        "",
        "## Top global features by mean absolute grouped SHAP",
        "",
        "| Rank | Feature | Mean absolute grouped SHAP |",
        "|---:|---|---:|",
    ]
    lines.extend(
        f"| {index} | {item['feature']} | {item['mean_absolute_shap_raw_output']:.6f} |"
        for index, item in enumerate(top_features, start=1)
    )
    lines.extend(
        [
            "",
            "## Files",
            "",
            "- `shap_explanation_summary.json`: model, sample, method, additivity check, findings, and limitations.",
            "- `global_feature_importance.csv`: importance aggregated to original feature names.",
            "- `transformed_feature_importance.csv`: importance for individual numeric/one-hot columns.",
            "- `individual_explanations.csv`: actual labels, predicted churn probabilities, original feature values, and grouped SHAP contributions.",
            "- `../figures/shap/`: summary, bar, and individual waterfall charts.",
            "",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    explain_model()


if __name__ == "__main__":
    main()
