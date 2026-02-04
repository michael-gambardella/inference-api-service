"""HTTP route handlers for health and prediction."""

import logging

from fastapi import APIRouter, Depends, HTTPException

from app.api.deps import get_inference_service
from app.models.schemas import HealthResponse, PredictRequest, PredictResponse
from app.services.inference import InferenceService

router = APIRouter()
logger = logging.getLogger(__name__)


@router.get("/health", response_model=HealthResponse)
def health(service: InferenceService = Depends(get_inference_service)) -> HealthResponse:
    """Liveness/readiness: reports service and model status."""
    return HealthResponse(status="ok", model_loaded=service.is_ready)


@router.post("/predict", response_model=PredictResponse)
def predict(
    body: PredictRequest,
    service: InferenceService = Depends(get_inference_service),
) -> PredictResponse:
    """Run model inference on the provided feature vector."""
    if not service.is_ready:
        raise HTTPException(status_code=503, detail="Model not loaded; service unavailable")
    try:
        prediction = service.predict(body.features)
        return PredictResponse(prediction=prediction, model_ready=True)
    except (ValueError, RuntimeError) as e:
        logger.warning("Prediction failed: %s", e)
        raise HTTPException(status_code=422, detail=str(e)) from e
