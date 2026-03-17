"""Filesystem helpers for artifact storage."""

import shutil
from pathlib import Path

from ..config import ARTIFACTS_ROOT


def artifact_path(run_id: str, category: str, filename: str) -> Path:
    """Return the absolute path where an artifact file should be saved."""
    p = ARTIFACTS_ROOT / run_id / category / filename
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def artifact_relative(run_id: str, category: str, filename: str) -> str:
    """Return the relative path stored in the DB (relative to ARTIFACTS_ROOT)."""
    return f"{run_id}/{category}/{filename}"


def delete_run_artifacts(run_id: str) -> None:
    shutil.rmtree(ARTIFACTS_ROOT / run_id, ignore_errors=True)
