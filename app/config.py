"""Application configuration loaded from environment with sensible defaults."""

import os
from pathlib import Path


def get_env(key: str, default: str = "") -> str:
    """Return environment variable or default."""
    return os.environ.get(key, default).strip()


# Path to the directory containing this file; project root is parent of `app/`
APP_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = APP_DIR.parent

# Model artifact path — override with MODEL_PATH env var for deployment
MODEL_PATH = Path(get_env("MODEL_PATH", str(PROJECT_ROOT / "artifacts" / "model.joblib")))
HOST = get_env("HOST", "0.0.0.0")
PORT = int(get_env("PORT", "8000"))
LOG_LEVEL = get_env("LOG_LEVEL", "info")
