"""Selective loader for MAESTRO official LOSO and within-subject split JSONs."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from src.data.dataset_access import fetch_json_file
from src.data.hf_streaming import DEFAULT_REPO_ID


def load_loso_splits(
    repo_id: str = DEFAULT_REPO_ID,
    cache_dir: str | Path | None = None,
    n_folds: int = 16,
) -> list[dict[str, Any]]:
    """Fetch and sort all 16 official LOSO split JSONs."""
    folds = [
        fetch_json_file(f"splits/loso/fold_{i:02d}.json", repo_id=repo_id, cache_dir=cache_dir)
        for i in range(n_folds)
    ]
    folds.sort(key=lambda d: int(d["fold"]))
    return folds


def load_within_splits(
    repo_id: str = DEFAULT_REPO_ID,
    cache_dir: str | Path | None = None,
    n_folds: int = 5,
) -> list[dict[str, Any]]:
    """Fetch and sort all 5 official within-subject split JSONs."""
    folds = [
        fetch_json_file(f"splits/within/fold_{i}.json", repo_id=repo_id, cache_dir=cache_dir)
        for i in range(n_folds)
    ]
    folds.sort(key=lambda d: int(d["fold"]))
    return folds
