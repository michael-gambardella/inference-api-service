"""Inference service: load model artifact and run predictions."""

import logging
from pathlib import Path
from typing import Any

import joblib

logger = logging.getLogger(__name__)


class InferenceService:
    """Loads a serialized scikit-learn-style model and exposes predict."""

    def __init__(self, model_path: Path | None = None) -> None:
        if model_path is not None:
            self._path = model_path
        else:
            from app.config import MODEL_PATH
            self._path = MODEL_PATH
        self._model = None
        self._load()

    def _load(self) -> None:
        """Load model from disk; no-op if file missing (allows app to start for /health)."""
        if not self._path.exists():
            logger.warning("Model artifact not found at %s; predictions will fail until provided.", self._path)
            return
        try:
            self._model = joblib.load(self._path)
            logger.info("Model loaded from %s", self._path)
        except Exception as e:
            logger.exception("Failed to load model from %s: %s", self._path, e)

    @property
    def is_ready(self) -> bool:
        """True if model is loaded and can serve predictions."""
        return self._model is not None

    def predict(self, features: list[float]) -> Any:
        """
        Run prediction on a single feature vector.

        :param features: Input feature list (e.g. 4 floats for Iris).
        :return: Model output (class or regression value).
        :raises RuntimeError: If model is not loaded.
        """
        if not self.is_ready:
            raise RuntimeError("Model not loaded; cannot run prediction")
        import numpy as np

        X = np.array(features, dtype=float).reshape(1, -1)
        return self._model.predict(X).tolist()[0]
