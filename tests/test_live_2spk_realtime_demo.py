"""Unit/smoke test for scripts/82_live_2spk_realtime_demo.py."""

from pathlib import Path
import importlib


def test_live_2spk_realtime_demo_synthetic_smoke(tmp_path: Path) -> None:
    s82 = importlib.import_module("scripts.82_live_2spk_realtime_demo")
    rc = s82.main(["--synthetic-smoke", "--duration-sec", "11.5", "--no-pace", "--out-dir", str(tmp_path)])
    assert rc == 0
    assert (tmp_path / "telemetry_summary.json").exists()
