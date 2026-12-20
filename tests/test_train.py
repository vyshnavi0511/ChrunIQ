from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from src.preprocessing import prepare_dataset
from src.train import build_classifiers, build_model_pipeline


def test_baseline_classifiers_have_reproducible_imbalance_configuration() -> None:
    classifiers = build_classifiers(random_state=17)

    assert isinstance(classifiers["logistic_regression"], LogisticRegression)
    assert classifiers["logistic_regression"].max_iter >= 1000
    assert classifiers["logistic_regression"].class_weight == "balanced"
    assert isinstance(classifiers["decision_tree"], DecisionTreeClassifier)
    assert classifiers["decision_tree"].class_weight == "balanced"
    assert classifiers["decision_tree"].random_state == 17
    assert isinstance(classifiers["random_forest"], RandomForestClassifier)
    assert classifiers["random_forest"].class_weight == "balanced_subsample"
    assert classifiers["random_forest"].random_state == 17
    assert isinstance(classifiers["gradient_boosting"], GradientBoostingClassifier)
    assert classifiers["gradient_boosting"].random_state == 17


def test_training_pipeline_clones_preprocessor_and_has_classifier_last() -> None:
    prepared = prepare_dataset()
    classifier = build_classifiers()["logistic_regression"]

    model_pipeline = build_model_pipeline(prepared.preprocessor, classifier)

    assert isinstance(model_pipeline, Pipeline)
    assert list(model_pipeline.named_steps) == ["preprocessing", "classifier"]
    assert model_pipeline.named_steps["preprocessing"] is not prepared.preprocessor
    assert not hasattr(
        model_pipeline.named_steps["preprocessing"].named_steps["preprocessor"],
        "transformers_",
    )
