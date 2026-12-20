"""HTTP client helpers for the ChurnIQ prediction API."""

from __future__ import annotations

import os
from typing import Any

import httpx
import pandas as pd

from app.services import ALLOWED_METADATA_COLUMNS, MODEL_FEATURES

DEFAULT_API_BASE_URL = "http://127.0.0.1:8000"
API_BASE_URL_ENV = "CHURNIQ_API_URL"
API_TIMEOUT_SECONDS = 10.0
INTEGER_FEATURES = {"SeniorCitizen", "tenure"}


class PredictionAPIError(RuntimeError):
    """Raised when the prediction service cannot fulfill a dashboard request."""


def _base_url() -> str:
    return os.environ.get(API_BASE_URL_ENV, DEFAULT_API_BASE_URL).rstrip("/")


def _new_http_client(base_url: str) -> httpx.Client:
    return httpx.Client(base_url=base_url, timeout=API_TIMEOUT_SECONDS)


def _request_json(
    method: str,
    endpoint: str,
    *,
    payload: dict[str, Any] | None = None,
) -> dict[str, Any]:
    base_url = _base_url()
    try:
        with _new_http_client(base_url) as client:
            response = client.request(method, endpoint, json=payload)
    except httpx.RequestError as error:
        raise PredictionAPIError(
            f"Prediction API is unavailable at {base_url}. Start the FastAPI "
            "service and check CHURNIQ_API_URL. "
            f"Details: {error}"
        ) from error

    try:
        body = response.json()
    except ValueError as error:
        raise PredictionAPIError(
            f"Prediction API returned an invalid response (HTTP {response.status_code})."
        ) from error

    if not response.is_success:
        detail = body.get("detail") if isinstance(body, dict) else None
        if isinstance(detail, list):
            detail = "; ".join(
                str(item.get("msg", item)) if isinstance(item, dict) else str(item)
                for item in detail
            )
        raise PredictionAPIError(
            f"Prediction API returned HTTP {response.status_code}: "
            f"{detail or response.reason_phrase}"
        )
    if not isinstance(body, dict):
        raise PredictionAPIError("Prediction API returned an unexpected response shape.")
    return body


def get_api_health() -> dict[str, Any]:
    return _request_json("GET", "/health")


def get_model_info() -> dict[str, Any]:
    return _request_json("GET", "/model-info")


def predict_customer(customer: dict[str, Any]) -> dict[str, Any]:
    return _request_json("POST", "/predict", payload=customer)


def predict_batch(customers: list[dict[str, Any]]) -> dict[str, Any]:
    return _request_json("POST", "/predict/batch", payload={"customers": customers})


def customer_records_from_frame(frame: pd.DataFrame) -> list[dict[str, Any]]:
    """Check CSV schema and serialize feature records for the API batch endpoint."""
    if frame.empty:
        raise ValueError("The uploaded file contains no customer rows.")

    required = set(MODEL_FEATURES)
    missing = sorted(required.difference(frame.columns))
    if missing:
        raise ValueError(f"Missing required customer columns: {', '.join(missing)}.")

    allowed = required | ALLOWED_METADATA_COLUMNS
    unexpected = sorted(set(frame.columns).difference(allowed))
    if unexpected:
        raise ValueError(
            f"Unexpected columns are not supported: {', '.join(unexpected)}."
        )

    columns = list(MODEL_FEATURES)
    if "customerID" in frame.columns:
        columns.insert(0, "customerID")

    records: list[dict[str, Any]] = []
    for row in frame.loc[:, columns].to_dict(orient="records"):
        record: dict[str, Any] = {}
        for name, value in row.items():
            if pd.isna(value):
                record[name] = None
                continue
            if hasattr(value, "item"):
                value = value.item()
            if (
                name in INTEGER_FEATURES
                and isinstance(value, float)
                and value.is_integer()
            ):
                value = int(value)
            record[name] = value
        records.append(record)
    return records


def batch_results_frame(
    source: pd.DataFrame,
    response: dict[str, Any],
) -> pd.DataFrame:
    """Combine the API's ordered results with each source row for display/download."""
    predictions = response.get("predictions")
    if not isinstance(predictions, list) or len(predictions) != len(source):
        raise PredictionAPIError("Prediction API returned an incomplete batch response.")
    if (
        response.get("total_records") != len(source)
        or not isinstance(response.get("successful_records"), int)
        or not isinstance(response.get("invalid_records"), int)
        or response["successful_records"] + response["invalid_records"] != len(source)
    ):
        raise PredictionAPIError("Prediction API returned inconsistent batch counts.")

    rows: list[dict[str, Any] | None] = [None] * len(source)
    for item in predictions:
        if not isinstance(item, dict):
            raise PredictionAPIError("Prediction API returned an invalid batch record.")
        if item.get("status") not in {"success", "invalid"}:
            raise PredictionAPIError("Prediction API returned an invalid batch status.")
        index = item.get("index")
        if not isinstance(index, int) or not 0 <= index < len(source) or rows[index] is not None:
            raise PredictionAPIError("Prediction API returned invalid batch record indexes.")

        row = source.iloc[index].to_dict()
        row["Prediction status"] = item.get("status")
        row["Predicted churn probability"] = item.get("churn_probability")
        row["Predicted churn class"] = item.get("predicted_churn")
        row["Classification threshold"] = item.get("threshold")
        row["Model name"] = item.get("model_name")
        issues = item.get("errors") or []
        row["Validation errors"] = "; ".join(
            f"{issue['field']}: {issue['message']}" for issue in issues
        )
        rows[index] = row

    if any(row is None for row in rows):
        raise PredictionAPIError("Prediction API omitted one or more batch records.")
    results = pd.DataFrame(rows)
    prediction_columns = [
        "customerID",
        "Predicted churn probability",
        "Predicted churn class",
        "Classification threshold",
        "Prediction status",
        "Validation errors",
        "Model name",
    ]
    visible_columns = [
        column for column in prediction_columns if column in results.columns
    ]
    remaining_columns = [
        column for column in results.columns if column not in visible_columns
    ]
    return results.loc[:, visible_columns + remaining_columns]
