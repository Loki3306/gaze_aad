"""Unit test for adversarial 2-speaker L/R cheat-detection audit (`scripts/79_audit_2spk_lr_cheating.py`)."""

from __future__ import annotations

import importlib
import json
from pathlib import Path


def test_adversarial_audit_synthetic_smoke(tmp_path: Path) -> None:
    s79 = importlib.import_module("scripts.79_audit_2spk_lr_cheating")
    rc = s79.main(["--synthetic-smoke", "--out-dir", str(tmp_path)])
    assert rc == 0
    rep = json.loads((tmp_path / "audit_report.json").read_text(encoding="utf-8"))
    assert set(rep.keys()) == {
        "baseline_eeg_imu_only",
        "control_zero_eeg",
        "control_mismatched_eeg",
        "control_zero_imu",
        "control_swapped_lr_az",
    }
