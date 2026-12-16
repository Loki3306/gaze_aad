"""Unit tests for 2-speaker Left/Right benchmark (`scripts/78_two_speaker_lr_benchmark.py`)."""

from __future__ import annotations

import importlib
from pathlib import Path

import numpy as np


def test_two_speaker_lr_benchmark_with_and_without_gaze(tmp_path: Path) -> None:
    s78 = importlib.import_module("scripts.78_two_speaker_lr_benchmark")
    rc = s78.main(["--synthetic-smoke", "--skip-sepformer", "--out-dir", str(tmp_path)])
    assert rc == 0
    rep_file = tmp_path / "lr_2spk_benchmark.json"
    assert rep_file.exists()

    import json

    rep = json.loads(rep_file.read_text(encoding="utf-8"))
    by_mode = rep["summary_by_mode"]
    assert set(by_mode.keys()) == {"eeg_gaze_imu", "eeg_imu_only"}
    assert by_mode["eeg_gaze_imu"]["n_trials"] == 1
    assert by_mode["eeg_imu_only"]["n_trials"] == 1
    assert np.isfinite(by_mode["eeg_gaze_imu"]["mvdr_si_sdr_gain_mean_db"])
    assert by_mode["eeg_gaze_imu"]["mvdr_cb_p99_max_ms"] < 5.0
