"""Pydantic request and response models for the ChurnIQ API."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StrictInt,
    ValidationInfo,
    field_validator,
)

from app.services import CATEGORY_OPTIONS, MODEL_FEATURES


class CustomerRecord(BaseModel):
    """Raw customer features accepted by the saved model pipeline."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    gender: str = Field(json_schema_extra={"enum": list(CATEGORY_OPTIONS["gender"])})
    SeniorCitizen: StrictInt | None = Field(ge=0, le=1)
    Partner: str = Field(json_schema_extra={"enum": list(CATEGORY_OPTIONS["Partner"])})
    Dependents: str = Field(json_schema_extra={"enum": list(CATEGORY_OPTIONS["Dependents"])})
    tenure: StrictInt | None = Field(ge=0, le=72)
    PhoneService: str = Field(
        json_schema_extra={"enum": list(CATEGORY_OPTIONS["PhoneService"])}
    )
    MultipleLines: str = Field(
        json_schema_extra={"enum": list(CATEGORY_OPTIONS["MultipleLines"])}
    )
    InternetService: str = Field(
        json_schema_extra={"enum": list(CATEGORY_OPTIONS["InternetService"])}
    )
    OnlineSecurity: str = Field(
        json_schema_extra={"enum": list(CATEGORY_OPTIONS["OnlineSecurity"])}
    )
    OnlineBackup: str = Field(
        json_schema_extra={"enum": list(CATEGORY_OPTIONS["OnlineBackup"])}
    )
    DeviceProtection: str = Field(
        json_schema_extra={"enum": list(CATEGORY_OPTIONS["DeviceProtection"])}
    )
    TechSupport: str = Field(
        json_schema_extra={"enum": list(CATEGORY_OPTIONS["TechSupport"])}
    )
    StreamingTV: str = Field(
        json_schema_extra={"enum": list(CATEGORY_OPTIONS["StreamingTV"])}
    )
    StreamingMovies: str = Field(
        json_schema_extra={"enum": list(CATEGORY_OPTIONS["StreamingMovies"])}
    )
    Contract: str = Field(json_schema_extra={"enum": list(CATEGORY_OPTIONS["Contract"])})
    PaperlessBilling: str = Field(
        json_schema_extra={"enum": list(CATEGORY_OPTIONS["PaperlessBilling"])}
    )
    PaymentMethod: str = Field(
        json_schema_extra={"enum": list(CATEGORY_OPTIONS["PaymentMethod"])}
    )
    MonthlyCharges: float | None = Field(ge=0)
    TotalCharges: float | None = Field(ge=0)

    @field_validator(*CATEGORY_OPTIONS)
    @classmethod
    def validate_category(cls, value: str, info: ValidationInfo) -> str:
        allowed_values = CATEGORY_OPTIONS[info.field_name]
        if value not in allowed_values:
            choices = ", ".join(allowed_values)
            raise ValueError(f"Must be one of: {choices}.")
        return value


class CustomerInput(CustomerRecord):
    """Customer feature data with an optional, non-model identifier."""

    customerID: str | None = Field(
        default=None,
        min_length=1,
        description="Optional customer identifier; it is not passed to the model.",
    )


class BatchPredictionRequest(BaseModel):
    """Batch records are individually validated to allow partial success."""

    model_config = ConfigDict(extra="forbid")

    customers: list[dict[str, Any]] = Field(
        min_length=1,
        description="Customer records using the same fields as /predict.",
    )


class PredictionResponse(BaseModel):
    customerID: str | None = None
    churn_probability: float = Field(ge=0, le=1)
    predicted_churn: Literal["Yes", "No"]
    threshold: float
    model_name: str


class ValidationIssue(BaseModel):
    field: str
    message: str
    type: str


class BatchPredictionItem(BaseModel):
    index: int
    status: Literal["success", "invalid"]
    customerID: str | None = None
    churn_probability: float | None = Field(default=None, ge=0, le=1)
    predicted_churn: Literal["Yes", "No"] | None = None
    threshold: float | None = None
    model_name: str | None = None
    errors: list[ValidationIssue] | None = None


class BatchPredictionResponse(BaseModel):
    total_records: int
    successful_records: int
    invalid_records: int
    predictions: list[BatchPredictionItem]


class WelcomeResponse(BaseModel):
    message: str


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    model_loaded: bool
    preprocessing_loaded: bool


class ModelInfoResponse(BaseModel):
    model_name: str
    threshold: float
    available_prediction_features: list[str]
    metadata: dict[str, Any]


if tuple(
    field_name
    for field_name in CustomerRecord.model_fields
) != MODEL_FEATURES:
    raise RuntimeError("API customer schema does not match the saved model feature order.")
