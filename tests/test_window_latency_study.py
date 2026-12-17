"""Smoke test for scripts/83_window_latency_study.py."""

import importlib
import json
from pathlib import Path


def test_window_latency_study_synthetic_smoke(tmp_path: Path) -> None:
    s83 = importlib.import_module("scripts.83_window_latency_study")
    rc = s83.main(["--synthetic-smoke", "--duration-sec", "12.0", "--out-dir", str(tmp_path)])
    assert rc == 0
    summary = json.loads((tmp_path / "window_study_summary.json").read_text(encoding="utf-8"))
    for key in ("fixed_0.5s", "fixed_1s", "fixed_2s", "fixed_5s", "fixed_7s", "fixed_10s", "fastlock_0.5s", "fastlock_2s"):
        assert key in summary
