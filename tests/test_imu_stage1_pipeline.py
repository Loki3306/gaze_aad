"""Unit tests for causal Tobii IMU preprocessing and Stage 1 residual-value audit."""
from __future__ import annotations

import importlib.util
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.preprocessing.imu_preprocessing import (  # noqa: E402
    IMU_FEATURE_NAMES,
    clean_imu_dataframe,
    extract_causal_imu_window_features,
    run_causal_imu_kinematics,
)
from src.synchronization.timing_parser import parse_timing_json  # noqa: E402


def _make_timing():
    return parse_timing_json({
        "align": {"anchor_unix": 100.0, "end_unix": 130.0, "overlap_sec": 30.0},
        "eeg": {"first_sample_unix": 99.0, "t0_internal_sec": 0.0},
        "audio": {"t0_unix": 100.0, "devices": []},
        "tobii": {"recording_start_unix": 100.0, "imu_t_first": 0.0},
    })


def test_clean_imu_drops_placeholder_nans_and_sorts() -> None:
    t_real = np.linspace(0.0, 2.0, 241)
    df_real = pd.DataFrame({
        "t": t_real,
        "ax": np.zeros_like(t_real),
        "ay": np.full_like(t_real, 9.81),
        "az": np.zeros_like(t_real),
        "gx": np.zeros_like(t_real),
        "gy": np.full_like(t_real, -1.5),
        "gz": np.full_like(t_real, 1.7),
    })
    # Interleave non-monotonic all-NaN placeholder rows matching MAESTRO Tobii format
    df_nan = pd.DataFrame({
        "t": [0.076, 0.177, 0.279],
        "ax": [np.nan] * 3, "ay": [np.nan] * 3, "az": [np.nan] * 3,
        "gx": [np.nan] * 3, "gy": [np.nan] * 3, "gz": [np.nan] * 3,
    })
    df_mix = pd.concat([df_real.iloc[:100], df_nan, df_real.iloc[100:]], ignore_index=True)
    cleaned = clean_imu_dataframe(df_mix)
    assert cleaned["n_raw"] == 244
    assert cleaned["n_dropped"] == 3
    assert cleaned["n_clean"] == 241
    assert np.all(np.diff(cleaned["t"]) > 0)
    assert abs(cleaned["median_fs_hz"] - 120.0) < 1.0


def test_causal_gyro_bias_removal_and_missing_trial_fallback() -> None:
    t = np.arange(0.0, 30.5, 1.0 / 120.0)
    acc = np.column_stack([np.zeros_like(t), np.full_like(t, 9.81), np.zeros_like(t)])
    # Constant +3.5 deg/s bias on gz and -1.8 deg/s bias on gy (matching MAESTRO)
    gyro = np.column_stack([np.zeros_like(t), np.full_like(t, -1.8), np.full_like(t, 3.5)])
    kin = run_causal_imu_kinematics(t, acc, gyro)
    assert abs(float(kin["yaw_deg"][-1])) < 0.5, f"Bias not removed: yaw={kin['yaw_deg'][-1]}"

    cleaned = {"has_imu": True, "t": t, "acc": acc, "gyro": gyro}
    feats, valid = extract_causal_imu_window_features(cleaned, _make_timing())
    assert feats.shape == (5, len(IMU_FEATURE_NAMES))
    assert np.all(valid) and np.all(np.isfinite(feats))

    # Missing IMU trial returns zeros and valid=False
    feats_m, valid_m = extract_causal_imu_window_features({"has_imu": False}, _make_timing())
    assert feats_m.shape == (5, len(IMU_FEATURE_NAMES))
    assert not np.any(valid_m) and np.all(feats_m == 0.0)


def test_moving_onset_does_not_poison_bias_and_no_quiet_leaves_invalid() -> None:
    t = np.arange(0.0, 10.0, 1.0 / 120.0)
    acc = np.column_stack([np.zeros_like(t), np.full_like(t, 9.81), np.zeros_like(t)])
    # Case 1: 25 deg/s head turn during first 1.0 s, then quiet with constant (+0.0, -1.5, +2.0) bias
    gyro = np.column_stack([np.zeros_like(t), np.full_like(t, -1.5), np.full_like(t, 2.0)])
    gyro[t < 1.0, 1] += 25.0
    kin = run_causal_imu_kinematics(t, acc, gyro)
    # Must NOT initialize during the moving first second
    assert not np.any(kin["bias_valid"][t < 1.0])
    # Once quiet samples arrive, bias must recover true (-1.5, +2.0) -> corrected gy near 0
    assert np.all(kin["bias_valid"][t > 1.5])
    assert abs(float(np.mean(kin["gyro_corr"][t > 1.5, 1]))) < 0.05

    # Case 2: Continuous 25 deg/s motion throughout -> never falsely initializes bias
    gyro_mov = np.column_stack([np.zeros_like(t), np.full_like(t, 25.0), np.zeros_like(t)])
    kin_mov = run_causal_imu_kinematics(t, acc, gyro_mov)
    assert not np.any(kin_mov["bias_valid"])


def test_stage1_residual_audit_metrics_and_eeg_fallback() -> None:
    p = ROOT / "scripts" / "37_imu_stage1_probe_and_audit.py"
    spec = importlib.util.spec_from_file_location("m37_test", str(p))
    assert spec is not None and spec.loader is not None
    m37 = importlib.util.module_from_spec(spec)
    sys.modules["m37_test"] = m37
    spec.loader.exec_module(m37)

    rng = np.random.default_rng(7)
    n = 100
    y = rng.integers(0, 4, size=n)
    groups = np.repeat(np.arange(10), 10)
    eeg_lg = np.zeros((n, 4), dtype=np.float64)
    imu_lg = np.zeros((n, 4), dtype=np.float64)
    eeg_lg[np.arange(n), y] = 1.0
    imu_lg[np.arange(n), y] = 2.0
    # Make EEG wrong on first 20 samples so IMU fixes them
    eeg_lg[:20] = -eeg_lg[:20]
    valid = np.ones(n, dtype=bool)
    valid[:2] = False  # 2 missing IMU windows must fall back to EEG-only
    folds = [(groups != g, groups == g) for g in range(2)]
    res = m37._compute_residual_audit(eeg_lg, imu_lg, y, valid, groups, folds, n_boot=100, seed=42)
    assert res["fixed_count"] >= 0 and res["delta_ce_bits_gain"] > 0.0
