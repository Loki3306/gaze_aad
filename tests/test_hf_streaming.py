"""Unit tests for HF streaming utilities and repository categorization."""

from __future__ import annotations

import os
from pathlib import Path

import sys

from src.data.hf_streaming import categorize_hf_files, get_default_cache_dir, resolve_hf_token


def test_resolve_hf_token_prefers_explicit_and_env(monkeypatch):
    monkeypatch.setitem(sys.modules, "kaggle_secrets", None)
    monkeypatch.setenv("HF_TOKEN", "env_dummy_value")
    assert resolve_hf_token("explicit_dummy_value") == "explicit_dummy_value"
    assert resolve_hf_token(None) == "env_dummy_value"
    monkeypatch.delenv("HF_TOKEN", raising=False)
    # Without env or kaggle_secrets, returns None cleanly
    assert resolve_hf_token("   ") is None


def test_categorize_hf_files():
    sample_files = [
        "data/eeg/subject=S01/trial=eval_001.parquet",
        "data/gaze/subject=S01/trial=eval_001.parquet",
        "data/imu/subject=S01/trial=eval_001.parquet",
        "media/audio/eval_001/speaker1_dev1_L_spkid01.flac",
        "media/video/subject=S01/eval_001.mp4",
        "media/timing/subject=S01/trial=eval_001.json",
        "metadata/trials.csv",
        "splits/loso/fold_00.json",
        "README.md",
    ]
    res = categorize_hf_files(sample_files)
    assert res["total_files"] == len(sample_files)
    assert res["category_counts"] == {
        "audio": 1,
        "eeg": 1,
        "gaze": 1,
        "imu": 1,
        "metadata": 1,
        "other": 1,
        "splits": 1,
        "timing": 1,
        "video": 1,
    }
    assert res["extension_counts"][".parquet"] == 3


def test_get_default_cache_dir(tmp_path):
    custom = tmp_path / "custom_cache"
    out = get_default_cache_dir(str(custom))
    assert out == custom
    assert out.exists()
