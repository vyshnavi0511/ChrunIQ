from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

from src.preprocessing import (
    DEFAULT_DATA_PATH,
    prepare_dataset,
    save_preprocessing_pipeline,
    split_features_target,
)


def test_load_and_split_preserve_source_and_convert_total_charges(tmp_path: Path) -> None:
    source = tmp_path / "customers.csv"
    source.write_text(
        "customerID,tenure,TotalCharges,gender,Churn\n"
        "A,0, ,Female,No\n"
        "B,2,100.5,Male,Yes\n"
        "C,5,not-a-number,Female,No\n"
        "D,9,500,Male,No\n"
        "E,4,125,Male,Yes\n"
        "F,12,900,Female,No\n",
        encoding="utf-8",
    )
    original_bytes = source.read_bytes()

    prepared = prepare_dataset(source, test_size=0.33, random_state=3)

    loaded_values = pd.to_numeric(
        pd.read_csv(source)["TotalCharges"].astype("string").str.strip(),
        errors="coerce",
    )
    assert loaded_values.isna().sum() == 2
    assert source.read_bytes() == original_bytes
    assert "customerID" not in prepared.X_train.columns
    assert "customerID" not in prepared.X_test.columns
    assert "TotalCharges" in prepared.X_train.columns


def test_real_dataset_split_is_stratified_and_fitted_on_training_only() -> None:
    prepared = prepare_dataset(DEFAULT_DATA_PATH)
    assert len(prepared.X_train) == 5634
    assert len(prepared.X_test) == 1409
    assert prepared.X_train_processed.shape[0] == len(prepared.y_train)
    assert prepared.X_test_processed.shape[0] == len(prepared.y_test)
    assert prepared.X_train_processed.shape[1] == prepared.X_test_processed.shape[1]
    assert "customerID" not in prepared.X_train.columns

    train_rate = prepared.y_train.eq("Yes").mean()
    test_rate = prepared.y_test.eq("Yes").mean()
    assert abs(train_rate - test_rate) < 0.01

    all_features = pd.concat([prepared.X_train, prepared.X_test])
    all_target = pd.concat([prepared.y_train, prepared.y_test])
    missing_charge_rows = all_features.loc[all_features["TotalCharges"].isna()]
    assert len(missing_charge_rows) == 11
    assert missing_charge_rows["tenure"].eq(0).all()
    assert all_target.loc[missing_charge_rows.index].eq("No").all()

    transformer = prepared.preprocessor.named_steps["preprocessor"]
    numeric_pipeline = transformer.named_transformers_["numeric"]
    numeric_features = list(transformer.transformers_[0][2])
    total_charges_index = numeric_features.index("TotalCharges")
    expected_training_median = prepared.X_train["TotalCharges"].median()
    assert numeric_pipeline.named_steps["imputer"].statistics_[total_charges_index] == pytest.approx(
        expected_training_median
    )
    assert prepared.X_train["TotalCharges"].isna().sum() > 0
    assert np.isfinite(prepared.X_train_processed.data).all()
    assert np.isfinite(prepared.X_test_processed.data).all()


def test_unknown_category_is_ignored_and_saved_pipeline_round_trips(tmp_path: Path) -> None:
    prepared = prepare_dataset(DEFAULT_DATA_PATH)
    unseen_category = prepared.X_test.iloc[[0]].copy()
    unseen_category["Contract"] = "Unseen contract"
    transformed = prepared.preprocessor.transform(unseen_category)
    assert transformed.shape == (1, prepared.X_train_processed.shape[1])

    artifact_path = tmp_path / "preprocessing_pipeline.joblib"
    save_preprocessing_pipeline(prepared.preprocessor, artifact_path)
    loaded_pipeline = joblib.load(artifact_path)
    loaded_transformed = loaded_pipeline.transform(unseen_category)
    loaded_dense = (
        loaded_transformed.toarray()
        if hasattr(loaded_transformed, "toarray")
        else np.asarray(loaded_transformed)
    )
    transformed_dense = (
        transformed.toarray() if hasattr(transformed, "toarray") else np.asarray(transformed)
    )
    np.testing.assert_allclose(
        loaded_dense,
        transformed_dense,
    )


def test_split_features_target_rejects_missing_target() -> None:
    data = pd.DataFrame(
        {
            "customerID": ["A", "B"],
            "Churn": ["No", None],
            "tenure": [1, 2],
        }
    )
    with pytest.raises(ValueError, match="missing values"):
        split_features_target(data)
