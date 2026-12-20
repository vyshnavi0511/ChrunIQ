"""Reusable validation and inference helpers for the ChurnIQ dashboard."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = PROJECT_ROOT / "models" / "improved_churn_model.joblib"
DATA_PATH = PROJECT_ROOT / "data" / "raw" / "Telco-Customer-Churn.csv"
DEFAULT_THRESHOLD = 0.575

MODEL_FEATURES = (
    "gender",
    "SeniorCitizen",
    "Partner",
    "Dependents",
    "tenure",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
    "MonthlyCharges",
    "TotalCharges",
)
NUMERIC_FEATURES = (
    "SeniorCitizen",
    "tenure",
    "MonthlyCharges",
    "TotalCharges",
)
CATEGORICAL_FEATURES = tuple(
    column for column in MODEL_FEATURES if column not in NUMERIC_FEATURES
)
CATEGORY_OPTIONS = {
    "gender": ("Female", "Male"),
    "Partner": ("No", "Yes"),
    "Dependents": ("No", "Yes"),
    "PhoneService": ("No", "Yes"),
    "MultipleLines": ("No", "No phone service", "Yes"),
    "InternetService": ("DSL", "Fiber optic", "No"),
    "OnlineSecurity": ("No", "No internet service", "Yes"),
    "OnlineBackup": ("No", "No internet service", "Yes"),
    "DeviceProtection": ("No", "No internet service", "Yes"),
    "TechSupport": ("No", "No internet service", "Yes"),
    "StreamingTV": ("No", "No internet service", "Yes"),
    "StreamingMovies": ("No", "No internet service", "Yes"),
    "Contract": ("Month-to-month", "One year", "Two year"),
    "PaperlessBilling": ("No", "Yes"),
    "PaymentMethod": (
        "Bank transfer (automatic)",
        "Credit card (automatic)",
        "Electronic check",
        "Mailed check",
    ),
}
ALLOWED_METADATA_COLUMNS = {"customerID", "Churn"}
PREDICTION_COLUMNS = (
    "Predicted churn probability",
    "Predicted churn class",
    "Classification threshold",
)


def load_model(path: Path = MODEL_PATH) -> Any:
    """Load the saved improved end-to-end model pipeline."""
    if not path.is_file():
        raise FileNotFoundError("The saved improved churn model is unavailable.")
    model = joblib.load(path)
    if not hasattr(model, "predict_proba") or not hasattr(model, "classes_"):
        raise TypeError("The saved churn model must support probability predictions.")
    if tuple(model.feature_names_in_) != MODEL_FEATURES:
        raise ValueError("The saved churn model input schema does not match the dashboard.")
    return model


def saved_shap_waterfall_path(summary: dict[str, Any], test_row_index: int) -> Path:
    """Resolve the saved waterfall associated with its original test-row index."""
    examples = summary.get("sample", {}).get("individual_test_customers", [])
    for example in examples:
        if int(example["test_row_index"]) == test_row_index:
            path = Path(example["waterfall_plot"])
            return path if path.is_absolute() else PROJECT_ROOT / path
    raise ValueError(f"No saved SHAP waterfall exists for test row {test_row_index}.")


def validate_customer_frame(
    frame: pd.DataFrame,
    *,
    expected_features: tuple[str, ...] = MODEL_FEATURES,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Validate customer data and return (metadata, numeric/categorical model inputs)."""
    if frame.empty:
        raise ValueError("The uploaded file contains no customer rows.")

    required = set(expected_features)
    missing = sorted(required.difference(frame.columns))
    if missing:
        raise ValueError(f"Missing required customer columns: {', '.join(missing)}.")

    allowed = required | ALLOWED_METADATA_COLUMNS
    unexpected = sorted(set(frame.columns).difference(allowed))
    if unexpected:
        raise ValueError(f"Unexpected columns are not supported: {', '.join(unexpected)}.")

    metadata_columns = [
        column for column in ("customerID", "Churn") if column in frame.columns
    ]
    metadata = frame.loc[:, metadata_columns].copy()
    features = frame.loc[:, expected_features].copy()

    for column in NUMERIC_FEATURES:
        original = features[column]
        normalized = original.astype("string").str.strip()
        blank = normalized.isna() | normalized.eq("")
        converted = pd.to_numeric(normalized.mask(blank), errors="coerce")
        invalid = converted.isna() & ~blank
        if invalid.any():
            row_numbers = (np.flatnonzero(invalid.to_numpy())[:5] + 2).tolist()
            raise ValueError(
                f"Column '{column}' contains non-numeric values near CSV row(s) "
                f"{row_numbers}."
            )
        finite = converted.dropna().to_numpy(dtype=float)
        if not np.isfinite(finite).all():
            raise ValueError(f"Column '{column}' contains an infinite value.")
        features[column] = converted.astype("float64")

    senior_values = features["SeniorCitizen"].dropna().unique()
    if not set(senior_values).issubset({0.0, 1.0}):
        raise ValueError("SeniorCitizen must be 0, 1, or blank.")
    if features["tenure"].dropna().lt(0).any() or features["tenure"].dropna().gt(72).any():
        raise ValueError("Tenure must be between 0 and 72 months.")
    for column in ("MonthlyCharges", "TotalCharges"):
        if features[column].dropna().lt(0).any():
            raise ValueError(f"{column} must be zero or greater.")

    for column in CATEGORICAL_FEATURES:
        normalized = features[column].astype("string").str.strip()
        normalized = normalized.mask(normalized.eq(""))
        unexpected_values = sorted(
            set(normalized.dropna().unique()).difference(CATEGORY_OPTIONS[column])
        )
        if unexpected_values:
            values = ", ".join(str(value) for value in unexpected_values)
            raise ValueError(
                f"Column '{column}' contains unsupported value(s): {values}."
            )
        features[column] = normalized

    if "Churn" in metadata:
        labels = metadata["Churn"].dropna().astype("string").str.strip()
        invalid_labels = sorted(set(labels.unique()).difference({"Yes", "No"}))
        if invalid_labels:
            raise ValueError("Optional Churn values must be 'Yes' or 'No'.")
        metadata["Churn"] = metadata["Churn"].astype("string").str.strip()

    return metadata, features


def predict_customers(
    model: Any,
    frame: pd.DataFrame,
    *,
    threshold: float = DEFAULT_THRESHOLD,
) -> pd.DataFrame:
    """Predict churn using raw input features and the pipeline's embedded transforms."""
    if not 0.0 < threshold < 1.0:
        raise ValueError("The classification threshold must be between 0 and 1.")

    metadata, features = validate_customer_frame(
        frame,
        expected_features=tuple(model.feature_names_in_),
    )
    classes = list(model.classes_)
    if "Yes" not in classes:
        raise ValueError("The saved churn model does not expose a 'Yes' class.")
    positive_index = classes.index("Yes")

    probabilities = model.predict_proba(features)[:, positive_index]
    predictions = np.where(probabilities >= threshold, "Yes", "No")
    results = frame.copy().reset_index(drop=True)
    if "customerID" in metadata:
        results["customerID"] = metadata["customerID"].reset_index(drop=True)
    results["Predicted churn probability"] = probabilities
    results["Predicted churn class"] = predictions
    results["Classification threshold"] = threshold
    return results

