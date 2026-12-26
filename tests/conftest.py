"""Stable test fixtures for managed Windows workspaces with restricted temp ACLs."""
from __future__ import annotations

import os
import shutil
import uuid
from pathlib import Path

import pytest

# The bundled CPU-only training tests otherwise ask sklearn/joblib to create
# Windows notification pipes, which are denied in this managed workspace.
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"


@pytest.fixture
def tmp_path():
    """Use a unique workspace directory without enumerating OS temp folders."""
    path = Path(__file__).resolve().parent.parent / ".pytest-work" / uuid.uuid4().hex
    path.mkdir(parents=True, exist_ok=False)
    try:
        yield path
    finally:
        shutil.rmtree(path, ignore_errors=True)
