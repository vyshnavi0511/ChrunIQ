"""Deterministic, target-free customer features for ChurnIQ experiments."""

from __future__ import annotations

import numpy as np
import pandas as pd

SERVICE_COLUMNS = [
    "PhoneService",
    "MultipleLines",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
]


def add_customer_features(features: pd.DataFrame) -> pd.DataFrame:
    """Add service breadth and average historical charges per tenure month."""
    if "Churn" in features.columns or "customerID" in features.columns:
        raise ValueError("Feature engineering must not receive target or customerID.")
    engineered = features.copy()
    present_services = [column for column in SERVICE_COLUMNS if column in engineered]
    if present_services:
        engineered["active_service_count"] = engineered[present_services].eq("Yes").sum(axis=1)
    if "InternetService" in engineered:
        engineered["has_internet_service"] = engineered["InternetService"].ne("No").astype("int64")
    if {"TotalCharges", "tenure"}.issubset(engineered.columns):
        tenure = engineered["tenure"].replace(0, np.nan)
        engineered["average_total_charge_per_tenure_month"] = (
            engineered["TotalCharges"] / tenure
        )
    return engineered
