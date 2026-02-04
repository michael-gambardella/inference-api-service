"""Pytest fixtures and configuration."""

import sys
from pathlib import Path

import pytest

# Project root on path so `app` and `scripts` are importable
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


@pytest.fixture
def project_root() -> Path:
    """Project root directory."""
    return ROOT
