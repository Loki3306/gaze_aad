"""Unit/smoke test for scripts/82_live_2spk_realtime_demo.py."""

from pathlib import Path
import importlib


def test_live_2spk_realtime_demo_synthetic_smoke(tmp_path: Path) -> None:
    s82 = importlib.import_module("scripts.82_live_2spk_realtime_demo")
    rc = s82.main(["--synthetic-smoke", "--duration-sec", "11.5", "--no-pace", "--out-dir", str(tmp_path)])
    assert rc == 0
    assert (tmp_path / "telemetry_summary.json").exists()


def test_live_2spk_fast_lock_progressive(tmp_path: Path) -> None:
    s82 = importlib.import_module("scripts.82_live_2spk_realtime_demo")
    rc = s82.main([
        "--synthetic-smoke",
        "--duration-sec", "5.0",
        "--window-sec", "10.0",
        "--fast-lock-sec", "1.5",
        "--no-pace",
        "--out-dir", str(tmp_path),
    ])
    assert rc == 0
    import json
    summary = json.loads((tmp_path / "telemetry_summary.json").read_text(encoding="utf-8"))
    assert summary["n_active_hops"] >= 5
