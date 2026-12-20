import numpy as np
import pytest
import shap

from src.explainability import (
    _aggregate_shap_values,
    _feature_name_mapping,
    _make_shap_explanation,
)
from src.preprocessing import prepare_dataset


def test_fitted_preprocessor_maps_one_hot_columns_to_original_features() -> None:
    prepared = prepare_dataset()
    names, display_names, sources = _feature_name_mapping(prepared.preprocessor)

    assert len(names) == len(display_names) == len(sources) == 46
    assert "Contract = Month-to-month" in display_names
    assert "Contract" in sources
    assert "TotalCharges (missing)" in display_names
    assert "TotalCharges" in sources
    assert "customerID" not in sources
    assert "Churn" not in sources


def test_grouped_shap_values_preserve_additive_sum() -> None:
    values = np.array([[0.2, -0.1, 0.3, 0.05]])
    sources = ["Contract", "Contract", "tenure", "TotalCharges"]
    originals = ["tenure", "Contract", "TotalCharges"]

    grouped = _aggregate_shap_values(values, sources, originals)

    np.testing.assert_allclose(grouped, [[0.3, 0.1, 0.05]])
    assert grouped.sum() == pytest.approx(values.sum())


def test_grouping_rejects_unknown_feature_names() -> None:
    with pytest.raises(ValueError, match="unknown source feature"):
        _aggregate_shap_values(np.array([[0.1]]), ["unknown"], ["tenure"])


def test_individual_explanation_has_waterfall_compatible_scalar_base_value() -> None:
    explanation = _make_shap_explanation(
        np.array([0.1, -0.2]),
        np.asarray(0.35),
        ["tenure", "Contract"],
    )

    assert isinstance(explanation, shap.Explanation)
    assert explanation.values.shape == (2,)
    assert explanation.base_values == pytest.approx(0.35)
    assert explanation.feature_names == ["tenure", "Contract"]
