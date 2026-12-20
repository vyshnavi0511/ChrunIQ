import pandas as pd
import pytest

from src.feature_engineering import add_customer_features
from src.model_improvement import (
    _experiment_configs,
    audit_dataset,
)
from src.preprocessing import DEFAULT_DATA_PATH, load_data, split_features_target


def test_engineered_features_are_target_free_and_handle_zero_tenure() -> None:
    data = load_data(DEFAULT_DATA_PATH)
    X, _ = split_features_target(data)
    engineered = add_customer_features(X)

    assert "customerID" not in engineered
    assert "Churn" not in engineered
    assert engineered["active_service_count"].between(0, 8).all()
    assert engineered["has_internet_service"].isin([0, 1]).all()
    assert engineered.loc[data["tenure"].eq(0), "average_total_charge_per_tenure_month"].isna().all()
    assert "average_total_charge_per_tenure_month" in engineered


def test_data_audit_reports_missing_totalcharges_without_calling_them_invalid() -> None:
    audit = audit_dataset(DEFAULT_DATA_PATH)

    assert audit["rows"] == 7043
    assert audit["exact_duplicate_rows"] == 0
    assert audit["duplicate_customer_ids"] == 0
    assert audit["total_charges"]["blank_strings_in_raw_csv"] == 11
    assert audit["total_charges"]["missing_after_numeric_conversion"] == 11
    assert audit["total_charges"]["missing_total_charges_at_zero_tenure"] == 11
    assert audit["total_charges"]["missing_charge_rows_churn_no"] == 11
    assert audit["domain_violations"]["unusual_categories"] == {}
    assert audit["iqr_outlier_flags_not_removed"]["tenure"] == 0


def test_tuning_grid_covers_feature_variants_and_imbalance_methods() -> None:
    configs = _experiment_configs(42)

    assert len(configs) == 28
    assert {config["family"] for config in configs} == {
        "logistic_regression",
        "gradient_boosting",
    }
    assert {config["engineered_features"] for config in configs} == {False, True}
    for family in {"logistic_regression", "gradient_boosting"}:
        family_configs = [config for config in configs if config["family"] == family]
        assert {config["sample_weight"] for config in family_configs} == (
            {False} if family == "logistic_regression" else {False, True}
        )


def test_feature_engineering_rejects_identifier_and_target() -> None:
    with pytest.raises(ValueError, match="target or customerID"):
        add_customer_features(pd.DataFrame({"Churn": ["Yes"], "tenure": [1]}))
