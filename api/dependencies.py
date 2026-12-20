"""FastAPI dependencies for loaded ChurnIQ model artifacts."""

from __future__ import annotations

from fastapi import HTTPException, Request

from api.services import ModelArtifacts


def get_model_artifacts(request: Request) -> ModelArtifacts:
    artifacts = getattr(request.app.state, "model_artifacts", None)
    if artifacts is None:
        raise HTTPException(
            status_code=503,
            detail="The saved churn model or preprocessing artifact is unavailable.",
        )
    return artifacts
