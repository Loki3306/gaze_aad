"""Unit tests for `src.data.gaze_loader`."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.data.gaze_loader import load_gaze_trial


def _write_timing(root: Path, sid: str, tid: str) -> None:
    p = root / f"media/timing/subject={sid}"
    p.mkdir(parents=True, exist_ok=True)
    timing = {
        "align": {"anchor_unix": 1002.5, "end_unix": 1032.5, "overlap_sec": 30.0},
        "eeg": {"first_sample_unix": 1001.0, "t0_internal_sec": 1.0},
        "audio": {"t0_unix": 1002.5, "devices": []},
        "tobii": {
            "recording_start_unix": 1000.0,
            "gaze_t_first": 0.1,
            "imu_t_first": 0.05,
        },
    }
    (p / f"trial={tid}.json").write_text(json.dumps(timing), encoding="utf-8")


def test_load_gaze_trial_schema_safe_and_separate_pupils(tmp_path: Path) -> None:
    _write_timing(tmp_path, "S01", "eval_001")
    g_dir = tmp_path / "data/gaze/subject=S01"
    g_dir.mkdir(parents=True, exist_ok=True)

    # Omit L_pupil intentionally and add an extra column
    df = pd.DataFrame({
        "t": np.array([2.6, 2.62, 2.64, 2.66]),
        "gaze2d_x": np.array([0.4, 0.5, 0.6, 0.7]),
        "gaze2d_y": np.array([0.5, 0.5, 0.5, 0.5]),
        "R_pupil": np.array([3.2, 3.3, np.nan, 3.4]),
        "extra_flag": np.array([1, 1, 0, 1]),
    })
    df.to_parquet(g_dir / "trial=eval_001.parquet", index=False)

    res = load_gaze_trial("S01", "eval_001", local_root=tmp_path)
    assert res["has_gaze"] is True
    assert "L_pupil" in res["missing_standard_columns"]
    assert "extra_flag" in res["extra_columns"]
    assert np.all(np.isnan(res["L_pupil"]))
    assert np.isclose(res["R_pupil"][0], 3.2)
    assert np.isnan(res["R_pupil"][2])
    # gaze_trim_sec = (1002.5 - 1000.0) + 0.1 = 2.6 -> t_rel[0] == 0.0
    assert np.isclose(res["t_rel"][0], 0.0, atol=1e-9)


def test_load_gaze_trial_missing_file_hygiene(tmp_path: Path) -> None:
    _write_timing(tmp_path, "S02", "eval_077")
    res = load_gaze_trial("S02", "eval_077", local_root=tmp_path)
    assert res["has_gaze"] is False
    assert res["error"] == "missing_file"
    assert res["t"].shape == (0,)
    assert res["gaze2d"].shape == (0, 2)
