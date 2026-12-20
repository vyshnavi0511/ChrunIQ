"""Standalone FastAPI application for ChurnIQ predictions."""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from typing import AsyncGenerator

from fastapi import Depends, FastAPI, Request

from api.dependencies import get_model_artifacts
from api.schemas import (
    BatchPredictionRequest,
    BatchPredictionResponse,
    CustomerInput,
    HealthResponse,
    ModelInfoResponse,
    PredictionResponse,
    WelcomeResponse,
)
from api.services import (
    ModelArtifacts,
    get_model_info,
    load_artifacts,
    predict_batch,
    predict_customer,
)

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(application: FastAPI) -> AsyncGenerator[None, None]:
    try:
        application.state.model_artifacts = load_artifacts()
    except FileNotFoundError as error:
        logger.error("ChurnIQ model artifact unavailable: %s", error)
        application.state.model_artifacts = None
    yield


app = FastAPI(
    title="ChurnIQ API",
    description="REST API for the saved ChurnIQ churn prediction pipeline.",
    version="1.0.0",
    lifespan=lifespan,
)


@app.get("/", response_model=WelcomeResponse)
def welcome() -> WelcomeResponse:
    return WelcomeResponse(message="Welcome to the ChurnIQ prediction API.")


@app.get("/health", response_model=HealthResponse)
def health(request: Request) -> HealthResponse:
    artifacts = getattr(request.app.state, "model_artifacts", None)
    loaded = isinstance(artifacts, ModelArtifacts)
    return HealthResponse(
        status="ok" if loaded else "degraded",
        model_loaded=loaded,
        preprocessing_loaded=loaded,
    )


@app.get("/model-info", response_model=ModelInfoResponse)
def model_info(
    artifacts: ModelArtifacts = Depends(get_model_artifacts),
) -> ModelInfoResponse:
    return get_model_info(artifacts)


@app.post(
    "/predict",
    response_model=PredictionResponse,
    response_model_exclude_none=True,
)
def predict(
    customer: CustomerInput,
    artifacts: ModelArtifacts = Depends(get_model_artifacts),
) -> PredictionResponse:
    return predict_customer(artifacts, customer)


@app.post(
    "/predict/batch",
    response_model=BatchPredictionResponse,
    response_model_exclude_none=True,
)
def predict_batch_endpoint(
    request: BatchPredictionRequest,
    artifacts: ModelArtifacts = Depends(get_model_artifacts),
) -> BatchPredictionResponse:
    return predict_batch(artifacts, request)
