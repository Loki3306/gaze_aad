"""Unit tests for full 6-modality x 3-regime benchmark (`scripts/81_full_6mod_loto_loso_dd_benchmark.py`)."""

from __future__ import annotations

import importlib
import json
from pathlib import Path


def test_full_6mod_matrix_synthetic_smoke(tmp_path: Path) -> None:
    s81 = importlib.import_module("scripts.81_full_6mod_loto_loso_dd_benchmark")
    rc = s81.main(["--synthetic-smoke", "--out-dir", str(tmp_path)])
    assert rc == 0
    rep = json.loads((tmp_path / "full_6mod_summary.json").read_text(encoding="utf-8"))
    assert set(rep.keys()) == {"LOTO", "LOSO", "DD-LOSO"}
    for reg in ("LOTO", "LOSO", "DD-LOSO"):
        assert set(rep[reg].keys()) == {"eeg", "imu", "gaze", "eeg+imu", "eeg+gaze", "eeg+imu+gaze"}
