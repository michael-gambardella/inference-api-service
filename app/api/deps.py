"""FastAPI dependencies — inject services into route handlers."""

from functools import lru_cache

from app.services.inference import InferenceService


@lru_cache
def get_inference_service() -> InferenceService:
    """Singleton inference service; model is loaded once at startup."""
    return InferenceService()
