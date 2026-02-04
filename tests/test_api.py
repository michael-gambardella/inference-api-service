"""API tests using TestClient (no server)."""

from pathlib import Path

import joblib
import pytest
from fastapi.testclient import TestClient
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier

from app.main import app


@pytest.fixture
def temp_model_path(tmp_path: Path) -> Path:
    """Temporary model artifact for tests."""
    X, y = load_iris(return_X_y=True)
    model = RandomForestClassifier(n_estimators=5, random_state=42)
    model.fit(X[:20], y[:20])
    path = tmp_path / "model.joblib"
    joblib.dump(model, path)
    return path


@pytest.fixture
def client(temp_model_path: Path):
    """Client with model path patched so app loads the temp model."""
    from app.api.deps import get_inference_service
    from app.services.inference import InferenceService

    svc = InferenceService(model_path=temp_model_path)
    app.dependency_overrides[get_inference_service] = lambda: svc
    try:
        with TestClient(app) as c:
            yield c
    finally:
        app.dependency_overrides.clear()


def test_root() -> None:
    """Root returns service info and doc links."""
    with TestClient(app) as c:
        r = c.get("/")
    assert r.status_code == 200
    data = r.json()
    assert data["service"] == "inference-api"
    assert "health" in data


def test_health_model_loaded(client) -> None:
    """Health returns ok and model_loaded true when model exists."""
    r = client.get("/api/v1/health")
    assert r.status_code == 200
    data = r.json()
    assert data["status"] == "ok"
    assert data["model_loaded"] is True


def test_health_no_model() -> None:
    """Health returns ok but model_loaded false when no artifact."""
    from app.api.deps import get_inference_service
    from app.services.inference import InferenceService

    svc = InferenceService(model_path=Path("/nonexistent/model.joblib"))
    app.dependency_overrides[get_inference_service] = lambda: svc
    try:
        with TestClient(app) as c:
            r = c.get("/api/v1/health")
    finally:
        app.dependency_overrides.clear()
    assert r.status_code == 200
    assert r.json()["model_loaded"] is False


def test_predict_success(client) -> None:
    """Predict returns 200 and prediction when model is loaded."""
    r = client.post(
        "/api/v1/predict",
        json={"features": [5.1, 3.5, 1.4, 0.2]},
    )
    assert r.status_code == 200
    data = r.json()
    assert "prediction" in data
    assert data["model_ready"] is True


def test_predict_invalid_features(client) -> None:
    """Predict with empty features returns 422."""
    r = client.post("/api/v1/predict", json={"features": []})
    assert r.status_code == 422


def test_predict_service_unavailable() -> None:
    """Predict returns 503 when model is not loaded."""
    from app.api.deps import get_inference_service
    from app.services.inference import InferenceService

    svc = InferenceService(model_path=Path("/nonexistent/model.joblib"))
    app.dependency_overrides[get_inference_service] = lambda: svc
    try:
        with TestClient(app) as c:
            r = c.post("/api/v1/predict", json={"features": [1.0, 2.0, 3.0, 4.0]})
    finally:
        app.dependency_overrides.clear()
    assert r.status_code == 503
