"""Request and response schemas for the inference API."""

from typing import Any

from pydantic import BaseModel, Field


class RootResponse(BaseModel):
    """Root endpoint: service name and links to docs and health."""

    service: str = Field(..., description="Service identifier")
    docs: str = Field(..., description="Path to OpenAPI docs")
    health: str = Field(..., description="Path to health check endpoint")


class HealthResponse(BaseModel):
    """Health check response."""

    status: str = Field(..., description="Service status")
    model_loaded: bool = Field(..., description="Whether the model artifact is loaded")


class PredictRequest(BaseModel):
    """Input for /predict — feature vector for the model."""

    features: list[float] = Field(..., min_length=1, description="Feature vector (e.g. 4 floats for Iris)")


class PredictResponse(BaseModel):
    """Output of /predict."""

    prediction: Any = Field(..., description="Model prediction (class label or value)")
    model_ready: bool = Field(..., description="Whether prediction used the loaded model")
