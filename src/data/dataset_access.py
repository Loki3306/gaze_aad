"""High-level selective dataset access helpers for MAESTRO."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from src.data.hf_streaming import DEFAULT_REPO_ID, download_hf_file


def fetch_json_file(
    relative_path: str,
    repo_id: str = DEFAULT_REPO_ID,
    cache_dir: str | Path | None = None,
    token: str | None = None,
) -> dict[str, Any]:
    """Download and parse a JSON file from the HF dataset repo."""
    local = download_hf_file(
        relative_path=relative_path,
        repo_id=repo_id,
        cache_dir=cache_dir,
        token=token,
    )
    with open(local, "r", encoding="utf-8") as fh:
        return json.load(fh)


def fetch_csv_file(
    relative_path: str,
    repo_id: str = DEFAULT_REPO_ID,
    cache_dir: str | Path | None = None,
    token: str | None = None,
) -> pd.DataFrame:
    """Download and parse a CSV file from the HF dataset repo."""
    local = download_hf_file(
        relative_path=relative_path,
        repo_id=repo_id,
        cache_dir=cache_dir,
        token=token,
    )
    return pd.read_csv(local)
