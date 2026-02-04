"""FastAPI application entrypoint — wires config, routes, and middleware."""

import logging

from fastapi import FastAPI

from app.api.routes import router
from app.config import LOG_LEVEL
from app.models.schemas import RootResponse

logging.basicConfig(
    level=getattr(logging, LOG_LEVEL.upper(), logging.INFO),
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)

app = FastAPI(
    title="Inference API",
    description="Minimal model inference API — Red Hat AI platform style MVP",
    version="0.1.0",
)
app.include_router(router, prefix="/api/v1", tags=["inference"])


@app.get("/", response_model=RootResponse)
def root() -> RootResponse:
    """Service info and links to API docs and health check."""
    return RootResponse(
        service="inference-api",
        docs="/docs",
        health="/api/v1/health",
    )
