"""Tests for the Streamlit-to-FastAPI prediction boundary."""

from __future__ import annotations

from io import StringIO
from pathlib import Path

import httpx
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from streamlit.testing.v1 import AppTest

import app.api_client as api_client
from api.main import app
from app.api_client import (
    PredictionAPIError,
    batch_results_frame,
    customer_records_from_frame,
    predict_batch,
    predict_customer,
)
from app.services import DEFAULT_THRESHOLD, MODEL_FEATURES
from src.preprocessing import load_data


@pytest.fixture(scope="module")
def source_rows() -> pd.DataFrame:
    return load_data().iloc[:2].copy()


@pytest.fixture
def api_transport(monkeypatch: pytest.MonkeyPatch):
    with TestClient(app) as backend:
        def create_client(base_url: str) -> httpx.Client:
            def forward(request: httpx.Request) -> httpx.Response:
                response = backend.request(
                    request.method,
                    request.url.path,
                    content=request.content,
                    headers={"content-type": "application/json"},
                )
                return httpx.Response(
                    response.status_code,
                    headers={"content-type": "application/json"},
                    content=response.content,
                )

            return httpx.Client(
                base_url=base_url,
                transport=httpx.MockTransport(forward),
                timeout=10,
            )

        monkeypatch.setattr(api_client, "_new_http_client", create_client)
        yield


def test_customer_records_exclude_target_and_preserve_identifier(
    source_rows: pd.DataFrame,
) -> None:
    records = customer_records_from_frame(source_rows)

    assert len(records) == 2
    assert tuple(name for name in records[0] if name != "customerID") == MODEL_FEATURES
    assert records[0]["customerID"] == source_rows.iloc[0]["customerID"]
    assert "Churn" not in records[0]
    assert isinstance(records[0]["tenure"], int)


def test_streamlit_http_client_individual_prediction_matches_api(
    api_transport,
    source_rows: pd.DataFrame,
) -> None:
    customer = customer_records_from_frame(source_rows.iloc[[0]])[0]

    result = predict_customer(customer)

    assert result["customerID"] == customer["customerID"]
    assert 0.0 <= result["churn_probability"] <= 1.0
    assert result["predicted_churn"] in {"Yes", "No"}
    assert result["threshold"] == DEFAULT_THRESHOLD
    assert result["model_name"] == "Improved Gradient Boosting Classifier"


def test_streamlit_http_client_batch_preserves_partial_validation_results(
    api_transport,
    source_rows: pd.DataFrame,
) -> None:
    records = customer_records_from_frame(source_rows)
    records[1]["gender"] = "Unsupported"

    response = predict_batch(records)
    results = batch_results_frame(source_rows, response)

    assert response["total_records"] == 2
    assert response["successful_records"] == 1
    assert response["invalid_records"] == 1
    assert results["Prediction status"].tolist() == ["success", "invalid"]
    assert results.columns[:5].tolist() == [
        "customerID",
        "Predicted churn probability",
        "Predicted churn class",
        "Classification threshold",
        "Prediction status",
    ]
    assert results.loc[0, "Classification threshold"] == DEFAULT_THRESHOLD
    assert "gender" in results.loc[1, "Validation errors"]
    downloaded = pd.read_csv(StringIO(results.to_csv(index=False)))
    assert len(downloaded) == 2
    assert downloaded["Prediction status"].tolist() == ["success", "invalid"]
    assert "gender" in downloaded.loc[1, "Validation errors"]


def test_batch_csv_schema_rejects_missing_feature(source_rows: pd.DataFrame) -> None:
    with pytest.raises(ValueError, match="Missing required customer columns"):
        customer_records_from_frame(source_rows.drop(columns=["Contract"]))


def test_api_connection_error_has_startup_guidance(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def create_offline_client(base_url: str) -> httpx.Client:
        def fail(request: httpx.Request) -> httpx.Response:
            raise httpx.ConnectError("connection refused", request=request)

        return httpx.Client(
            base_url=base_url,
            transport=httpx.MockTransport(fail),
            timeout=10,
        )

    monkeypatch.setattr(api_client, "_new_http_client", create_offline_client)

    with pytest.raises(PredictionAPIError, match="Start the FastAPI service"):
        api_client.get_api_health()


def test_batch_response_must_include_every_source_row() -> None:
    source = pd.DataFrame({"customerID": ["A", "B"]})

    with pytest.raises(PredictionAPIError, match="incomplete batch response"):
        batch_results_frame(source, {"predictions": []})


def test_streamlit_batch_page_displays_api_predictions_and_download(
    api_transport,
    source_rows: pd.DataFrame,
) -> None:
    app_path = Path(__file__).resolve().parents[1] / "app" / "main.py"
    test_app = AppTest.from_file(str(app_path)).run(timeout=30)
    test_app.session_state["active_page"] = "Batch Prediction"
    test_app.run(timeout=30)
    csv_content = source_rows.to_csv(index=False).encode("utf-8")
    test_app.file_uploader[0].set_value(
        ("customer-sample.csv", csv_content, "text/csv")
    ).run(timeout=30)

    assert not test_app.exception
    assert any("scored all 2" in item.value for item in test_app.success)
    displayed = test_app.dataframe[0].value
    assert displayed["Prediction status"].tolist() == ["success", "success"]
    assert displayed["Predicted churn class"].tolist() == ["Yes", "No"]
    assert displayed["Classification threshold"].tolist() == [
        DEFAULT_THRESHOLD,
        DEFAULT_THRESHOLD,
    ]
    assert len(test_app.download_button) == 1
    assert test_app.download_button[0].label == "Download predictions as CSV"

    invalid_rows = source_rows.copy()
    invalid_rows.loc[invalid_rows.index[1], "gender"] = "Unsupported"
    invalid_csv = invalid_rows.to_csv(index=False).encode("utf-8")
    test_app.file_uploader[0].set_value(
        ("customer-sample-invalid.csv", invalid_csv, "text/csv")
    ).run(timeout=30)
    invalid_results = test_app.dataframe[0].value
    assert any("1 scored and 1 rejected" in item.value for item in test_app.warning)
    assert invalid_results["Prediction status"].tolist() == ["success", "invalid"]
    assert "gender" in invalid_results.loc[1, "Validation errors"]


def test_streamlit_individual_page_displays_api_result(
    api_transport,
) -> None:
    app_path = Path(__file__).resolve().parents[1] / "app" / "main.py"
    test_app = AppTest.from_file(str(app_path)).run(timeout=30)
    test_app.session_state["active_page"] = "Churn Prediction"
    test_app.run(timeout=30)
    submit = next(
        button
        for button in test_app.form_submit_button
        if button.label == "Run risk assessment"
    )
    submit.click().run(timeout=30)
    rendered_markdown = "\n".join(element.value for element in test_app.markdown)

    assert not test_app.exception
    assert "Model risk assessment" in rendered_markdown
    assert "Threshold 0.575" in rendered_markdown
    assert any(
        "Improved Gradient Boosting Classifier" in element.value
        for element in test_app.caption
    )
