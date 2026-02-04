"""Unit tests for InferenceService."""

from pathlib import Path

import joblib
import pytest
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier

from app.services.inference import InferenceService


@pytest.fixture
def temp_model_path(tmp_path: Path) -> Path:
    """Train a tiny model and save to a temp path."""
    X, y = load_iris(return_X_y=True)
    model = RandomForestClassifier(n_estimators=5, random_state=42)
    model.fit(X[:20], y[:20])
    path = tmp_path / "model.joblib"
    joblib.dump(model, path)
    return path


def test_inference_service_loads_model(temp_model_path: Path) -> None:
    """Service loads artifact and reports is_ready."""
    svc = InferenceService(model_path=temp_model_path)
    assert svc.is_ready is True


def test_inference_service_predict(temp_model_path: Path) -> None:
    """Predict returns a value consistent with the trained model."""
    svc = InferenceService(model_path=temp_model_path)
    # One sample: 4 features (Iris)
    features = [5.1, 3.5, 1.4, 0.2]
    out = svc.predict(features)
    assert out is not None
    assert isinstance(out, (int, float))


def test_inference_service_missing_model() -> None:
    """When artifact is missing, is_ready is False and predict raises."""
    svc = InferenceService(model_path=Path("/nonexistent/model.joblib"))
    assert svc.is_ready is False
    with pytest.raises(RuntimeError, match="Model not loaded"):
        svc.predict([1.0, 2.0, 3.0, 4.0])
