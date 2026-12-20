"""Load, split, and preprocess the Telco churn dataset without data leakage."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_PATH = PROJECT_ROOT / "data" / "raw" / "Telco-Customer-Churn.csv"
DEFAULT_PIPELINE_PATH = PROJECT_ROOT / "models" / "preprocessing_pipeline.joblib"
TARGET_COLUMN = "Churn"
IDENTIFIER_COLUMN = "customerID"
TEST_SIZE = 0.2
RANDOM_STATE = 42


@dataclass
class PreparedData:
    """Raw and transformed stratified splits plus the fitted preprocessor."""

    X_train: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.Series
    y_test: pd.Series
    X_train_processed: Any
    X_test_processed: Any
    preprocessor: Pipeline


def load_data(data_path: str | Path = DEFAULT_DATA_PATH) -> pd.DataFrame:
    """Read the raw CSV and safely convert TotalCharges in the returned frame."""
    data = pd.read_csv(data_path)
    required_columns = {TARGET_COLUMN, IDENTIFIER_COLUMN, "TotalCharges"}
    missing_columns = required_columns.difference(data.columns)
    if missing_columns:
        raise ValueError(f"Dataset is missing required columns: {sorted(missing_columns)}")

    # Keep blank/unparseable charges as NaN for the training-fitted imputer.
    data["TotalCharges"] = pd.to_numeric(
        data["TotalCharges"].astype("string").str.strip(),
        errors="coerce",
    ).astype("float64")
    return data


def split_features_target(data: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Separate churn labels and remove the customer identifier from features."""
    if TARGET_COLUMN not in data.columns:
        raise ValueError(f"Dataset must contain target column {TARGET_COLUMN!r}.")
    if IDENTIFIER_COLUMN not in data.columns:
        raise ValueError(f"Dataset must contain identifier column {IDENTIFIER_COLUMN!r}.")

    X = data.drop(columns=[TARGET_COLUMN, IDENTIFIER_COLUMN]).copy()
    y = data[TARGET_COLUMN].copy()
    if y.isna().any():
        raise ValueError("Target column contains missing values.")
    if not set(y.unique()).issubset({"Yes", "No"}):
        raise ValueError("Churn target values must be 'Yes' or 'No'.")
    return X, y


def create_preprocessing_pipeline(
    numeric_features: list[str],
    categorical_features: list[str],
) -> Pipeline:
    """Create reusable imputation, scaling, and one-hot encoding steps."""
    numeric_pipeline = Pipeline(
        steps=[
            # Retain missing-charge rows and preserve a signal that values were missing.
            ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    transformer = ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipeline, numeric_features),
            ("categorical", categorical_pipeline, categorical_features),
        ],
        remainder="drop",
    )
    return Pipeline(steps=[("preprocessor", transformer)])


def save_preprocessing_pipeline(pipeline: Pipeline, path: str | Path) -> Path:
    """Persist a fitted preprocessing pipeline to the requested path."""
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, output_path)
    return output_path


def prepare_dataset(
    data_path: str | Path = DEFAULT_DATA_PATH,
    *,
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_STATE,
    save_path: str | Path | None = None,
) -> PreparedData:
    """Split first, then fit preprocessing only on training features."""
    data = load_data(data_path)
    X, y = split_features_target(data)
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )

    numeric_features = X_train.select_dtypes(include="number").columns.tolist()
    categorical_features = X_train.select_dtypes(
        include=["object", "category", "string"]
    ).columns.tolist()
    if set(numeric_features).union(categorical_features) != set(X_train.columns):
        raise TypeError("Every feature must have a supported numeric or categorical dtype.")

    preprocessor = create_preprocessing_pipeline(numeric_features, categorical_features)
    # Fit only on the training split; apply the learned transformations unchanged to test.
    X_train_processed = preprocessor.fit_transform(X_train)
    X_test_processed = preprocessor.transform(X_test)

    if save_path is not None:
        save_preprocessing_pipeline(preprocessor, save_path)

    return PreparedData(
        X_train=X_train,
        X_test=X_test,
        y_train=y_train,
        y_test=y_test,
        X_train_processed=X_train_processed,
        X_test_processed=X_test_processed,
        preprocessor=preprocessor,
    )


def main() -> None:
    """Run the reproducible preprocessing split and save its fitted transformer."""
    prepared = prepare_dataset(save_path=DEFAULT_PIPELINE_PATH)
    print(f"Training features: {prepared.X_train_processed.shape}")
    print(f"Testing features:  {prepared.X_test_processed.shape}")
    print(f"Training labels:   {prepared.y_train.shape}")
    print(f"Testing labels:    {prepared.y_test.shape}")
    print(f"Saved preprocessing pipeline to: {DEFAULT_PIPELINE_PATH}")


if __name__ == "__main__":
    main()
