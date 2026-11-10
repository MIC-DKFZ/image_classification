"""Test bootstrap for local src-layout imports and shared fixtures."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))


@pytest.fixture
def data_root() -> Path:
    """Root of real datasets for tests marked `requires_data` (environment variable DATA_ROOT); skips when unset."""
    root = os.environ.get("DATA_ROOT")
    if not root or not Path(root).is_dir():
        pytest.skip("DATA_ROOT is not set to an existing directory")
    return Path(root)
