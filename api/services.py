"""Model artifact loading and prediction services for the ChurnIQ API."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from pydantic import ValidationError
from sklearn.pipeline import Pipeline

from app.services import (
    DEFAULT_THRESHOLD,
    MODEL_FEATURES,
    MODEL_PATH,
    load_model,
    predict_customers,
)
from api.schemas import (
    BatchPredictionItem,
    BatchPredictionRequest,
    BatchPredictionResponse,
    CustomerInput,
    ModelInfoResponse,
    PredictionResponse,
    ValidationIssue,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PREPROCESSING_PATH = PROJECT_ROOT / "models" / "improved_preprocessing_pipeline.joblib"
MODEL_NAME = "Improved Gradient Boosting Classifier"


@dataclass(frozen=True)
class ModelArtifacts:
    model: Pipeline
    preprocessing_pipeline: Pipeline
    model_name: str
    metadata: dict[str, Any]


def load_artifacts() -> ModelArtifacts:
    """Load both artifacts and verify their raw and transformed feature schemas."""
    model = load_model(MODEL_PATH)
    preprocessing_pipeline = joblib.load(PREPROCESSING_PATH)

    if not isinstance(preprocessing_pipeline, Pipeline):
        raise TypeError("The saved improved preprocessing artifact must be a Pipeline.")
    if tuple(preprocessing_pipeline.feature_names_in_) != MODEL_FEATURES:
        raise ValueError("The preprocessing artifact input schema does not match the model.")

    model_steps = model.named_steps
    preprocessing_steps = preprocessing_pipeline.named_steps
    if "preprocessing" not in model_steps or "preprocessing" not in preprocessing_steps:
        raise ValueError("The saved artifacts do not contain the expected preprocessing step.")

    model_transformed_features = tuple(
        model_steps["preprocessing"].get_feature_names_out()
    )
    artifact_transformed_features = tuple(
        preprocessing_steps["preprocessing"].get_feature_names_out()
    )
    if model_transformed_features != artifact_transformed_features:
        raise ValueError("The saved model and preprocessing artifact schemas differ.")

    classifier = model_steps["classifier"]
    metadata = {
        "estimator": type(classifier).__name__,
        "classifier_parameters": classifier.get_params(deep=False),
        "model_pipeline_steps": list(model_steps),
        "preprocessing_artifact_steps": list(preprocessing_steps),
        "transformed_feature_count": len(model_transformed_features),
        "preprocessing_embedded_in_model": "preprocessing" in model_steps,
        "model_artifact": MODEL_PATH.name,
        "preprocessing_artifact": PREPROCESSING_PATH.name,
    }
    return ModelArtifacts(
        model=model,
        preprocessing_pipeline=preprocessing_pipeline,
        model_name=MODEL_NAME,
        metadata=metadata,
    )


def get_model_info(artifacts: ModelArtifacts) -> ModelInfoResponse:
    return ModelInfoResponse(
        model_name=artifacts.model_name,
        threshold=DEFAULT_THRESHOLD,
        available_prediction_features=list(artifacts.model.feature_names_in_),
        metadata=artifacts.metadata,
    )


def _prediction_frame(customer: CustomerInput) -> pd.DataFrame:
    features = customer.model_dump(exclude={"customerID"})
    return pd.DataFrame([features], columns=MODEL_FEATURES)


def _prediction_response(
    artifacts: ModelArtifacts,
    customer: CustomerInput,
    prediction: pd.Series,
) -> PredictionResponse:
    return PredictionResponse(
        customerID=customer.customerID,
        churn_probability=float(prediction["Predicted churn probability"]),
        predicted_churn=str(prediction["Predicted churn class"]),
        threshold=float(prediction["Classification threshold"]),
        model_name=artifacts.model_name,
    )


def predict_customer(
    artifacts: ModelArtifacts,
    customer: CustomerInput,
) -> PredictionResponse:
    result = predict_customers(
        artifacts.model,
        _prediction_frame(customer),
        threshold=DEFAULT_THRESHOLD,
    )
    return _prediction_response(artifacts, customer, result.iloc[0])


def _validation_issues(error: ValidationError) -> list[ValidationIssue]:
    issues = []
    for detail in error.errors(include_input=False):
        issues.append(
            ValidationIssue(
                field=".".join(str(part) for part in detail["loc"]),
                message=detail["msg"],
                type=detail["type"],
            )
        )
    return issues


def predict_batch(
    artifacts: ModelArtifacts,
    request: BatchPredictionRequest,
) -> BatchPredictionResponse:
    parsed_customers: list[tuple[int, CustomerInput]] = []
    results_by_index: dict[int, BatchPredictionItem] = {}

    for index, record in enumerate(request.customers):
        try:
            customer = CustomerInput.model_validate(record)
        except ValidationError as error:
            customer_id = record.get("customerID")
            results_by_index[index] = BatchPredictionItem(
                index=index,
                status="invalid",
                customerID=customer_id if isinstance(customer_id, str) else None,
                errors=_validation_issues(error),
            )
        else:
            parsed_customers.append((index, customer))

    if parsed_customers:
        frame = pd.DataFrame(
            [
                customer.model_dump(exclude={"customerID"})
                for _, customer in parsed_customers
            ],
            columns=MODEL_FEATURES,
        )
        predictions = predict_customers(
            artifacts.model,
            frame,
            threshold=DEFAULT_THRESHOLD,
        )
        for (index, customer), (_, prediction) in zip(
            parsed_customers,
            predictions.iterrows(),
        ):
            result = _prediction_response(artifacts, customer, prediction)
            results_by_index[index] = BatchPredictionItem(
                index=index,
                status="success",
                customerID=result.customerID,
                churn_probability=result.churn_probability,
                predicted_churn=result.predicted_churn,
                threshold=result.threshold,
                model_name=result.model_name,
            )

    ordered_results = [
        results_by_index[index] for index in range(len(request.customers))
    ]
    successful_records = sum(
        item.status == "success" for item in ordered_results
    )
    return BatchPredictionResponse(
        total_records=len(ordered_results),
        successful_records=successful_records,
        invalid_records=len(ordered_results) - successful_records,
        predictions=ordered_results,
    )
