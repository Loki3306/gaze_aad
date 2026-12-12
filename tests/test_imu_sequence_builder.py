"""Unit tests for Stage 3.1B continuous 64 Hz causal IMU sequence builder."""
from __future__ import annotations

from pathlib import Path
import sys

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data.imu_sequence_builder import (
    FAST_CHANNELS,
    N_WINDOWS,
    SLOW_CHANNELS,
    WINDOW_SAMPLES_64HZ,
    build_trial_causal_imu_sequences,
)


def _make_synthetic_imu(duration_sec: float = 30.2, fs_hz: float = 120.6, turn_at_sec: float = 2.0):
    n = int(round(duration_sec * fs_hz))
    t = np.arange(n, dtype=np.float64) / fs_hz - 0.5  # starts at -0.5 s warmup
    acc = np.zeros((n, 3), dtype=np.float64)
    acc[:, 1] = 9.80665
    gyro = np.zeros((n, 3), dtype=np.float64)
    # Add constant DC bias (+1.5 deg/s on gy) so quiet-only init must remove it
    gyro[:, 1] = 1.5
    # Add a smooth head turn starting at turn_at_sec
    turn_mask = (t >= turn_at_sec) & (t <= turn_at_sec + 1.5)
    gyro[turn_mask, 1] += 25.0
    acc[turn_mask, 0] += 0.6
    return {"has_imu": True, "t": t, "acc": acc, "gyro": gyro}, t


def test_strict_causality_no_future_leakage():
    cleaned_a, t_rel = _make_synthetic_imu()
    cleaned_b = {
        "has_imu": True,
        "t": cleaned_a["t"].copy(),
        "acc": cleaned_a["acc"].copy(),
        "gyro": cleaned_a["gyro"].copy(),
    }
    # Strongly perturb everything strictly after t = 10.0 s
    fut = t_rel > 10.0
    cleaned_b["acc"][fut] += 15.0
    cleaned_b["gyro"][fut] -= 80.0

    out_a = build_trial_causal_imu_sequences(cleaned_a, None, t_rel_override=t_rel)
    out_b = build_trial_causal_imu_sequences(cleaned_b, None, t_rel_override=t_rel)

    # Window 0 ([0, 10] s) must be bit-identical
    assert np.array_equal(out_a["slow_w"][0], out_b["slow_w"][0])
    assert np.array_equal(out_a["fast_w"][0], out_b["fast_w"][0])
    # First half of window 1 ([5, 10] s) must also be bit-identical
    assert np.array_equal(out_a["slow_w"][1, :320], out_b["slow_w"][1, :320])
    assert np.array_equal(out_a["fast_w"][1, :320], out_b["fast_w"][1, :320])
    # Second half of window 1 ([10, 15] s) must differ
    assert not np.allclose(out_a["fast_w"][1, 320:], out_b["fast_w"][1, 320:])


def test_continuous_state_across_overlapping_windows():
    cleaned, t_rel = _make_synthetic_imu(turn_at_sec=2.0)
    out = build_trial_causal_imu_sequences(cleaned, None, t_rel_override=t_rel)

    assert out["slow_w"].shape == (N_WINDOWS, WINDOW_SAMPLES_64HZ, len(SLOW_CHANNELS))
    assert out["fast_w"].shape == (N_WINDOWS, WINDOW_SAMPLES_64HZ, len(FAST_CHANNELS))
    assert np.all(out["has_imu"])
    assert np.all(np.isfinite(out["slow_w"]))
    assert np.all(np.isfinite(out["fast_w"]))

    # Overlapping regions must match EXACTLY (no bias/yaw/filter reset at window boundaries!)
    for wp in range(N_WINDOWS - 1):
        assert np.array_equal(out["slow_w"][wp, 320:], out["slow_w"][wp + 1, :320])
        assert np.array_equal(out["fast_w"][wp, 320:], out["fast_w"][wp + 1, :320])

    # Quiet-only bias init must activate and remove the +1.5 deg/s bias
    yaw_idx = SLOW_CHANNELS.index("rel_yaw_rad")
    assert float(out["bias_valid_frac"][0]) > 0.95
    # After turn ends (t=3.5s) through t=10s, integrated yaw should be ~37.5 deg = ~0.654 rad (not drifting)
    yaw_at_end_rad = float(out["slow_w"][0, -1, yaw_idx])
    yaw_at_5s_rad = float(out["slow_w"][0, 320, yaw_idx])
    assert abs(yaw_at_end_rad - yaw_at_5s_rad) < 0.05, f"Bias drift leaked: {yaw_at_5s_rad} vs {yaw_at_end_rad}"
    assert 0.45 < yaw_at_end_rad < 0.85


def test_missing_imu_exact_zero_fallback():
    out = build_trial_causal_imu_sequences({"has_imu": False}, None)
    assert not np.any(out["has_imu"])
    assert float(np.max(np.abs(out["slow_w"]))) == 0.0
    assert float(np.max(np.abs(out["fast_w"]))) == 0.0
    assert float(np.max(np.abs(out["bias_valid_frac"]))) == 0.0
    assert float(np.max(np.abs(out["sample_valid_frac"]))) == 0.0


def test_script44_process_one_trial_signature_smoke(monkeypatch):
    """End-to-end signature smoke test for `scripts/44_build_and_audit_imu_sequences.py`."""
    import importlib.util

    script_p = REPO_ROOT / "scripts" / "44_build_and_audit_imu_sequences.py"
    spec = importlib.util.spec_from_file_location("script44", script_p)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    cleaned, t_rel = _make_synthetic_imu()
    cleaned["t"] = t_rel + 0.5  # simulate Tobii local time starting at 0
    fake_timing = {
        "align": {"anchor_unix": 100.5, "end_unix": 130.5, "overlap_sec": 30.0},
        "eeg": {"first_sample_unix": 100.0, "t0_internal_sec": 0.0},
        "audio": {"t0_unix": 100.5, "devices": []},
        "tobii": {"recording_start_unix": 100.0, "gaze_t_first": 0.0, "imu_t_first": 0.0},
    }
    monkeypatch.setattr(mod, "load_and_clean_imu_trial", lambda *a, **kw: cleaned)
    monkeypatch.setattr(mod, "load_timing_json", lambda *a, **kw: fake_timing)

    res = mod._process_one_trial((1, "S01", "eval_001", 2, 0, "dummy/repo", Path(".")))
    assert res["has_any"] is True
    assert res["slow_w"].shape == (N_WINDOWS, WINDOW_SAMPLES_64HZ, len(SLOW_CHANNELS))
    assert res["fast_w"].shape == (N_WINDOWS, WINDOW_SAMPLES_64HZ, len(FAST_CHANNELS))
    assert np.all(np.isfinite(res["slow_w"]))
    assert np.all(np.isfinite(res["fast_w"]))

