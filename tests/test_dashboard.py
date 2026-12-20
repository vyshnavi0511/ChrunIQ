"""Tests for dashboard input validation and saved-model inference."""

from __future__ import annotations

import pandas as pd
import pytest

from app.services import (
    DEFAULT_THRESHOLD,
    MODEL_FEATURES,
    load_model,
    predict_customers,
    saved_shap_waterfall_path,
    validate_customer_frame,
)
from src.preprocessing import load_data


@pytest.fixture(scope="module")
def model():
    return load_model()


@pytest.fixture(scope="module")
def customer():
    data = load_data()
    features = data.drop(columns=["Churn", "customerID"])
    return features.iloc[[0]].copy()


def test_saved_model_accepts_raw_customer_features_and_uses_threshold(model, customer):
    results = predict_customers(model, customer)

    assert results.loc[0, "Classification threshold"] == DEFAULT_THRESHOLD
    assert 0.0 <= results.loc[0, "Predicted churn probability"] <= 1.0
    assert results.loc[0, "Predicted churn class"] in {"Yes", "No"}
    assert "customerID" not in results.columns


def test_customer_id_is_preserved_in_output_but_not_model_inputs(model, customer):
    customer.insert(0, "customerID", "TEST-001")

    metadata, features = validate_customer_frame(customer)
    results = predict_customers(model, customer)

    assert metadata.loc[0, "customerID"] == "TEST-001"
    assert tuple(features.columns) == MODEL_FEATURES
    assert "customerID" in results.columns
    assert results.loc[0, "customerID"] == "TEST-001"


def test_blank_total_charges_are_kept_as_missing_for_pipeline_imputation(model, customer):
    customer["TotalCharges"] = customer["TotalCharges"].astype(object)
    customer.loc[customer.index[0], "TotalCharges"] = " "
    results = predict_customers(model, customer)

    assert pd.notna(results.loc[0, "Predicted churn probability"])


def test_missing_required_column_is_rejected(customer):
    with pytest.raises(ValueError, match="Missing required customer columns"):
        validate_customer_frame(customer.drop(columns=["Contract"]))


def test_invalid_category_is_rejected(customer):
    customer.loc[customer.index[0], "Contract"] = "Lifetime"

    with pytest.raises(ValueError, match="unsupported value"):
        validate_customer_frame(customer)


def test_invalid_numeric_value_is_rejected(customer):
    customer["tenure"] = customer["tenure"].astype(object)
    customer.loc[customer.index[0], "tenure"] = "many"

    with pytest.raises(ValueError, match="non-numeric values"):
        validate_customer_frame(customer)


def test_invalid_tenure_range_is_rejected(customer):
    customer.loc[customer.index[0], "tenure"] = 73

    with pytest.raises(ValueError, match="between 0 and 72"):
        validate_customer_frame(customer)


def test_saved_shap_waterfall_is_matched_by_test_row_not_sort_order():
    summary = {
        "sample": {
            "individual_test_customers": [
                {"test_row_index": 6522, "waterfall_plot": "reports/figures/shap/shap_waterfall_customer_1.png"},
                {"test_row_index": 3664, "waterfall_plot": "reports/figures/shap/shap_waterfall_customer_2.png"},
            ]
        }
    }

    path = saved_shap_waterfall_path(summary, 3664)

    assert path.name == "shap_waterfall_customer_2.png"
