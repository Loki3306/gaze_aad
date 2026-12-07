"""Selective single-trial EEG and metadata loader for MAESTRO."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.data.dataset_access import fetch_csv_file, fetch_json_file
from src.data.hf_streaming import DEFAULT_REPO_ID, download_hf_file


def load_metadata_bundle(
    repo_id: str = DEFAULT_REPO_ID,
    cache_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Load the core metadata files required for EEG-only inspection."""
    trials_df = fetch_csv_file("metadata/trials.csv", repo_id=repo_id, cache_dir=cache_dir)
    bad_ch_df = fetch_csv_file("metadata/bad_channels.csv", repo_id=repo_id, cache_dir=cache_dir)
    audio_layout = fetch_json_file("metadata/audio_layout.json", repo_id=repo_id, cache_dir=cache_dir)
    eeg_channels = fetch_json_file("metadata/eeg_channels.json", repo_id=repo_id, cache_dir=cache_dir)
    return {
        "trials": trials_df,
        "bad_channels": bad_ch_df,
        "audio_layout": audio_layout,
        "eeg_channels": eeg_channels,
    }


def load_eeg_trial(
    subject_id: str,
    trial_id: str,
    repo_id: str = DEFAULT_REPO_ID,
    cache_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Selectively download and parse a single EEG Parquet trial."""
    rel_path = f"data/eeg/subject={subject_id}/trial={trial_id}.parquet"
    local_path = download_hf_file(rel_path, repo_id=repo_id, cache_dir=cache_dir)
    df = pd.read_parquet(local_path)

    ch_cols = [c for c in df.columns if c.startswith("ch_")]
    ch_names = [c[3:] for c in ch_cols]
    eeg_raw = df[ch_cols].to_numpy(dtype=np.float64)
    t_sec = df["t_sec"].to_numpy(dtype=np.float64)
    sample_idx = df["sample_idx"].to_numpy(dtype=np.int64) if "sample_idx" in df.columns else None

    return {
        "subject_id": subject_id,
        "trial_id": trial_id,
        "relative_path": rel_path,
        "columns": list(df.columns),
        "ch_cols": ch_cols,
        "ch_names": ch_names,
        "eeg_raw": eeg_raw,
        "t_sec": t_sec,
        "sample_idx": sample_idx,
    }


def load_timing_json(
    subject_id: str,
    trial_id: str,
    repo_id: str = DEFAULT_REPO_ID,
    cache_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Selectively download and parse `media/timing/subject=Sxx/trial=XXX.json`."""
    rel_path = f"media/timing/subject={subject_id}/trial={trial_id}.json"
    return fetch_json_file(rel_path, repo_id=repo_id, cache_dir=cache_dir)
