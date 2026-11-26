# tests/test_model.py
"""Model contract tests: shape, range, feature order, monotonicity."""
import mlflow
import pandas as pd
import pytest
from mlflow.tracking import MlflowClient

from src.preprocess import FEATURES_ORDER, clean_invalid_zeros


MLFLOW_URI = "sqlite:///mlflow.db"
MODEL_NAME = "diabetes-risk-model"
ALIAS = "champion"


@pytest.fixture(scope="module")
def model_and_features():
    mlflow.set_tracking_uri(MLFLOW_URI)
    try:
        model = mlflow.sklearn.load_model(f"models:/{MODEL_NAME}@{ALIAS}")
        client = MlflowClient(tracking_uri=MLFLOW_URI)
        mv = client.get_model_version_by_alias(MODEL_NAME, ALIAS)
    except Exception as e:
        pytest.skip(f"MLflow registry not available: {e}")
    return model, mv, FEATURES_ORDER


def test_model_loads_from_registry(model_and_features):
    model, mv, features = model_and_features
    assert model is not None
    assert int(mv.version) >= 1
    assert len(features) == 8


def test_predict_proba_returns_probability_in_range(valid_patient, model_and_features):
    model, _, features = model_and_features
    df = pd.DataFrame([valid_patient])[features]
    prob = model.predict_proba(clean_invalid_zeros(df))[0, 1]
    assert 0.0 <= prob <= 1.0


def test_high_risk_scores_higher_than_valid(model_and_features,
                                            valid_patient, high_risk_patient):
    """Sanity check: features that correlate with diabetes must raise the score."""
    model, _, features = model_and_features
    p_valid = model.predict_proba(
        clean_invalid_zeros(pd.DataFrame([valid_patient])[features])
    )[0, 1]
    p_high = model.predict_proba(
        clean_invalid_zeros(pd.DataFrame([high_risk_patient])[features])
    )[0, 1]
    assert p_high > p_valid, f"high-risk ({p_high:.2f}) should exceed valid ({p_valid:.2f})"


def test_prediction_invariant_to_zero_input(model_and_features, valid_patient):
    """Passing a 0 for an invalid-zero column must not crash — it gets imputed."""
    model, _, features = model_and_features
    row = {**valid_patient, 'Glucose': 0, 'Insulin': 0, 'SkinThickness': 0}
    df = pd.DataFrame([row])[features]
    prob = model.predict_proba(clean_invalid_zeros(df))[0, 1]
    assert 0.0 <= prob <= 1.0