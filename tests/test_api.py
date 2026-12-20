"""Tests for the standalone ChurnIQ FastAPI backend."""

from __future__ import annotations

import json

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from api.main import app
from app.services import (
    DEFAULT_THRESHOLD,
    MODEL_FEATURES,
    load_model,
    predict_customers,
)
from src.preprocessing import load_data, split_features_target


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture(scope="module")
def saved_model():
    return load_model()


@pytest.fixture(scope="module")
def customer_records() -> list[dict[str, object]]:
    data = load_data()
    features, _ = split_features_target(data)
    records = []
    for index in (0, 1):
        record = json.loads(features.iloc[index].to_json())
        record["customerID"] = str(data.iloc[index]["customerID"])
        records.append(record)
    return records


def expected_prediction(model, record: dict[str, object]) -> pd.Series:
    features = pd.DataFrame(
        [{name: record[name] for name in MODEL_FEATURES}],
        columns=MODEL_FEATURES,
    )
    return predict_customers(model, features, threshold=DEFAULT_THRESHOLD).iloc[0]


def test_welcome_endpoint(client: TestClient) -> None:
    response = client.get("/")

    assert response.status_code == 200
    assert response.json() == {
        "message": "Welcome to the ChurnIQ prediction API."
    }


def test_health_reports_loaded_artifacts(client: TestClient) -> None:
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {
        "status": "ok",
        "model_loaded": True,
        "preprocessing_loaded": True,
    }


def test_model_info_reports_saved_model_schema_and_metadata(
    client: TestClient,
) -> None:
    response = client.get("/model-info")
    body = response.json()

    assert response.status_code == 200
    assert body["threshold"] == DEFAULT_THRESHOLD
    assert body["model_name"] == "Improved Gradient Boosting Classifier"
    assert body["available_prediction_features"] == list(MODEL_FEATURES)
    assert body["metadata"]["estimator"] == "GradientBoostingClassifier"
    assert body["metadata"]["preprocessing_embedded_in_model"] is True
    assert body["metadata"]["transformed_feature_count"] == 50
    gender_schema = client.get("/openapi.json").json()["components"]["schemas"][
        "CustomerInput"
    ]["properties"]["gender"]
    assert gender_schema["enum"] == ["Female", "Male"]


def test_individual_prediction_matches_saved_model(
    client: TestClient,
    saved_model,
    customer_records: list[dict[str, object]],
) -> None:
    customer = customer_records[0]
    expected = expected_prediction(saved_model, customer)

    response = client.post("/predict", json=customer)
    body = response.json()

    assert response.status_code == 200
    assert body["customerID"] == customer["customerID"]
    assert body["churn_probability"] == pytest.approx(
        expected["Predicted churn probability"]
    )
    assert body["predicted_churn"] == expected["Predicted churn class"]
    assert body["threshold"] == DEFAULT_THRESHOLD
    assert body["model_name"] == "Improved Gradient Boosting Classifier"


def test_individual_prediction_omits_customer_id_when_not_provided(
    client: TestClient,
    customer_records: list[dict[str, object]],
) -> None:
    customer = dict(customer_records[0])
    customer.pop("customerID")

    response = client.post("/predict", json=customer)

    assert response.status_code == 200
    assert "customerID" not in response.json()


def test_invalid_individual_inputs_return_field_validation_errors(
    client: TestClient,
    customer_records: list[dict[str, object]],
) -> None:
    missing_feature = dict(customer_records[0])
    missing_feature.pop("Contract")
    missing_response = client.post("/predict", json=missing_feature)

    invalid_category = dict(customer_records[0])
    invalid_category["gender"] = "Unknown"
    category_response = client.post("/predict", json=invalid_category)

    invalid_number = dict(customer_records[0])
    invalid_number["tenure"] = 73
    number_response = client.post("/predict", json=invalid_number)

    assert missing_response.status_code == 422
    assert any("Contract" in str(issue["loc"]) for issue in missing_response.json()["detail"])
    assert category_response.status_code == 422
    assert "gender" in str(category_response.json()["detail"])
    assert number_response.status_code == 422
    assert "tenure" in str(number_response.json()["detail"])


def test_batch_predictions_match_saved_model_and_preserve_identifiers(
    client: TestClient,
    saved_model,
    customer_records: list[dict[str, object]],
) -> None:
    response = client.post(
        "/predict/batch",
        json={"customers": customer_records},
    )
    body = response.json()

    assert response.status_code == 200
    assert body["total_records"] == 2
    assert body["successful_records"] == 2
    assert body["invalid_records"] == 0
    for result, customer in zip(body["predictions"], customer_records):
        expected = expected_prediction(saved_model, customer)
        assert result["status"] == "success"
        assert result["customerID"] == customer["customerID"]
        assert result["churn_probability"] == pytest.approx(
            expected["Predicted churn probability"]
        )
        assert result["predicted_churn"] == expected["Predicted churn class"]


def test_batch_returns_valid_predictions_and_clear_invalid_record_errors(
    client: TestClient,
    customer_records: list[dict[str, object]],
) -> None:
    invalid_customer = dict(customer_records[1])
    invalid_customer.pop("Contract")

    response = client.post(
        "/predict/batch",
        json={"customers": [customer_records[0], invalid_customer]},
    )
    body = response.json()

    assert response.status_code == 200
    assert body["successful_records"] == 1
    assert body["invalid_records"] == 1
    assert [item["status"] for item in body["predictions"]] == [
        "success",
        "invalid",
    ]
    assert body["predictions"][1]["customerID"] == invalid_customer["customerID"]
    assert any(
        issue["field"] == "Contract"
        for issue in body["predictions"][1]["errors"]
    )


def test_threshold_classification_uses_saved_model_probabilities(
    client: TestClient,
    saved_model,
    customer_records: list[dict[str, object]],
) -> None:
    for customer in customer_records:
        expected = expected_prediction(saved_model, customer)
        response = client.post("/predict", json=customer)
        body = response.json()
        probability = float(expected["Predicted churn probability"])

        assert body["churn_probability"] == pytest.approx(probability)
        assert body["predicted_churn"] == (
            "Yes" if probability >= DEFAULT_THRESHOLD else "No"
        )

