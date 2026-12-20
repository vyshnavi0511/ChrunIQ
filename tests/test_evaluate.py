import numpy as np
import pandas as pd

from src.evaluate import calculate_metrics, positive_class_scores


def test_metrics_treat_yes_as_positive_and_use_fixed_confusion_order() -> None:
    actual = pd.Series(["No", "Yes", "No", "Yes"])
    predictions = np.array(["No", "No", "Yes", "Yes"])
    scores = np.array([0.1, 0.4, 0.7, 0.9])

    metrics = calculate_metrics(actual, predictions, scores)

    assert metrics["accuracy"] == 0.5
    assert metrics["precision"] == 0.5
    assert metrics["recall"] == 0.5
    assert metrics["f1"] == 0.5
    assert metrics["confusion_matrix"] == [[1, 1], [1, 1]]
    assert metrics["classification_report"]["Yes"]["support"] == 2
    assert metrics["roc_auc"] == 0.75


def test_positive_scores_use_yes_probability_column() -> None:
    class FakeClassifier:
        classes_ = np.array(["Yes", "No"])

    class FakePipeline:
        named_steps = {"classifier": FakeClassifier()}

        @staticmethod
        def predict_proba(_features: pd.DataFrame) -> np.ndarray:
            return np.array([[0.8, 0.2], [0.1, 0.9]])

    scores, source = positive_class_scores(FakePipeline(), pd.DataFrame({"x": [1, 2]}))

    np.testing.assert_allclose(scores, [0.8, 0.1])
    assert source == "predict_proba"


def test_models_without_continuous_scores_do_not_get_misleading_auc_metrics() -> None:
    class FakeClassifier:
        classes_ = np.array(["No", "Yes"])

    class FakePipeline:
        named_steps = {"classifier": FakeClassifier()}

    scores, source = positive_class_scores(FakePipeline(), pd.DataFrame({"x": [1, 2]}))
    metrics = calculate_metrics(
        pd.Series(["No", "Yes"]),
        np.array(["No", "Yes"]),
        scores,
    )

    assert source == "unavailable (no continuous score method)"
    assert np.isnan(scores).all()
    assert metrics["roc_auc"] is None
    assert metrics["average_precision"] is None
