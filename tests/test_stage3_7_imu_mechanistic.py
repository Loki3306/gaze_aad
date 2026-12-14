"""Unit and end-to-end smoke tests for Stage 3.7 IMU Mechanistic Study (`scripts/56_stage3_7_imu_mechanistic_study.py`)."""
from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPT_PATH = REPO_ROOT / "scripts" / "56_stage3_7_imu_mechanistic_study.py"

EXPECTED_GROUPS = (
    "IMU-1_acc_only",
    "IMU-2_gyro_only",
    "IMU-3_static_gravity_tilt",
    "IMU-4_dynamic_acc_only",
    "IMU-5_angular_vel_no_yaw",
    "IMU-6_integrated_yaw_only",
    "IMU-7_all_21ch",
)


def _load_s37():
    spec = importlib.util.spec_from_file_location("stage3_7_mechanistic_mod", SCRIPT_PATH)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_imu_ablation_groups_and_masking_exact_zero_preservation() -> None:
    s37 = _load_s37()
    groups = s37.IMU_ABLATION_GROUPS
    assert isinstance(groups, dict)
    assert set(EXPECTED_GROUPS).issubset(groups.keys())
    assert len(groups) == 7

    rng = np.random.default_rng(123)
    slow_in = rng.standard_normal((8, 640, 9)).astype(np.float32)
    fast_in = rng.standard_normal((8, 640, 12)).astype(np.float32)
    # Set validity flags to 1.0
    slow_in[..., 6:8] = 1.0
    fast_in[..., 9] = 1.0

    slow_zero = np.zeros((4, 640, 9), dtype=np.float32)
    fast_zero = np.zeros((4, 640, 12), dtype=np.float32)

    for gname in EXPECTED_GROUPS:
        spec = groups[gname]
        slow_idx = tuple(int(i) for i in spec["slow_idx"])
        fast_idx = tuple(int(i) for i in spec["fast_idx"])
        assert all(0 <= i < 9 for i in slow_idx), f"{gname} invalid slow_idx: {slow_idx}"
        assert all(0 <= j < 12 for j in fast_idx), f"{gname} invalid fast_idx: {fast_idx}"

        slow_masked, fast_masked = s37.apply_imu_group_mask(slow_in.copy(), fast_in.copy(), gname)
        assert slow_masked.shape == slow_in.shape
        assert fast_masked.shape == fast_in.shape

        kept_slow = set(slow_idx) | {6, 7}
        kept_fast = set(fast_idx) | {9}
        for c in range(9):
            if c in kept_slow:
                assert np.array_equal(slow_masked[..., c], slow_in[..., c]), f"{gname} slow ch {c} modified"
            else:
                assert np.all(slow_masked[..., c] == 0.0), f"{gname} slow ch {c} not zeroed"

        for c in range(12):
            if c in kept_fast:
                assert np.array_equal(fast_masked[..., c], fast_in[..., c]), f"{gname} fast ch {c} modified"
            else:
                assert np.all(fast_masked[..., c] == 0.0), f"{gname} fast ch {c} not zeroed"

        # Exact 0.0 preservation when input is zero (has_imu=False)
        sz_m, fz_m = s37.apply_imu_group_mask(slow_zero.copy(), fast_zero.copy(), gname)
        assert np.all(sz_m == 0.0), f"{gname} did not preserve exact 0.0 on slow_zero"
        assert np.all(fz_m == 0.0), f"{gname} did not preserve exact 0.0 on fast_zero"

    # IMU-7_all_21ch keeps all 9 slow and all 12 fast channels
    s7, f7 = s37.apply_imu_group_mask(slow_in.copy(), fast_in.copy(), "IMU-7_all_21ch")
    assert np.array_equal(s7, slow_in)
    assert np.array_equal(f7, fast_in)


def test_causal_alpha_lateralization_strictly_causal() -> None:
    s37 = _load_s37()
    rng = np.random.default_rng(7)
    eeg_a = rng.standard_normal((4, 640, 6)).astype(np.float32)
    eeg_b = eeg_a.copy()
    eeg_b[:, 321:, :] += 50.0 * rng.standard_normal((4, 640 - 321, 6)).astype(np.float32)

    lat_a = s37.compute_causal_alpha_lateralization(eeg_a, fs_hz=64.0)
    lat_b = s37.compute_causal_alpha_lateralization(eeg_b, fs_hz=64.0)

    assert lat_a.shape == (4, 640)
    assert lat_a.dtype == np.float32
    assert np.all(np.isfinite(lat_a))
    assert np.all(np.abs(lat_a) <= 1.0 + 1e-6)

    # Strict causality: perturbing t > 320 yields 0.0 max abs diff for t <= 320
    max_diff_past = float(np.max(np.abs(lat_a[:, :321] - lat_b[:, :321])))
    assert max_diff_past == 0.0, f"Causal leak detected: max diff for t <= 320 was {max_diff_past}"

    # Future should differ
    max_diff_future = float(np.max(np.abs(lat_a[:, 321:] - lat_b[:, 321:])))
    assert max_diff_future > 1e-3

    # Lateralization polarity check: strong 10 Hz alpha on left (0,1,2) vs 0 on right (3,4,5) -> positive
    t = np.arange(640, dtype=np.float32) / 64.0
    alpha_sig = np.sin(2.0 * np.pi * 10.0 * t)
    eeg_left = np.zeros((1, 640, 6), dtype=np.float32)
    eeg_left[0, :, 0:3] = alpha_sig[:, None]
    lat_left = s37.compute_causal_alpha_lateralization(eeg_left, fs_hz=64.0)
    assert float(np.mean(lat_left[0, 128:])) > 0.5


def test_subject_lagged_eeg_imu_correlation_recovers_positive_lag() -> None:
    s37 = _load_s37()
    fs_hz = 64.0
    n_win = 16
    t_len = 640
    t = np.arange(t_len, dtype=np.float32) / fs_hz

    rng = np.random.default_rng(42)
    omega_up = np.zeros((n_win, t_len), dtype=np.float32)
    eeg_w = rng.standard_normal((n_win, t_len, 6)).astype(np.float32) * 0.02

    # Inject slow bursts in omega_up and delayed 10 Hz alpha lateralization in EEG (+0.5s = 32 samples)
    lag_samples = 32
    carrier_10hz = np.sin(2.0 * np.pi * 10.0 * t)
    for i in range(n_win):
        burst = np.exp(-0.5 * ((t - 4.0 - 0.1 * (i % 4)) / 0.3) ** 2)
        omega_up[i] = burst.astype(np.float32)
        delayed_burst = np.roll(burst, lag_samples)
        delayed_burst[:lag_samples] = 0.0
        # Balanced 10 Hz baseline on both hemispheres + delayed push-pull modulation
        eeg_w[i, :, 0:3] += ((1.0 + 0.8 * delayed_burst)[:, None]) * carrier_10hz[:, None]
        eeg_w[i, :, 3:6] += ((1.0 - 0.8 * delayed_burst)[:, None]) * carrier_10hz[:, None]

    subjects = np.array([1 if i < 8 else 2 for i in range(n_win)], dtype=np.int64)
    has_imu = np.ones(n_win, dtype=bool)

    res = s37.compute_subject_lagged_eeg_imu_correlation(
        eeg_w=eeg_w,
        omega_up=omega_up,
        subjects=subjects,
        has_imu=has_imu,
        fs_hz=fs_hz,
        max_lag_sec=2.0,
    )
    assert isinstance(res, dict)
    assert res["n_subjects"] == 2
    assert res["peak_lag_sec"] > 0.0, f"Expected positive-lag peak, got {res['peak_lag_sec']}"
    assert res["peak_r"] > 0.3, f"Expected strong positive peak_r, got {res['peak_r']}"
    assert abs(res["peak_r"]) > abs(res["zero_lag_r"])
    for subj_key in ("1", "2"):
        assert subj_key in res["per_subject"]
        assert res["per_subject"][subj_key]["peak_lag_sec"] > 0.0
        assert res["per_subject"][subj_key]["peak_r"] > 0.3


def test_stage3_7_cli_synthetic_smoke(tmp_path: Path) -> None:
    out_dir = tmp_path / "stage3_7_out"
    cmd = [
        sys.executable,
        str(SCRIPT_PATH),
        "--synthetic-smoke",
        "--out-dir",
        str(out_dir),
        "--seeds",
        "42",
        "--pre-ep-imu",
        "2",
        "--ft-ep",
        "2",
        "--n-boot",
        "50",
        "--groups",
        "IMU-3_static_gravity_tilt",
        "IMU-5_angular_vel_no_yaw",
        "IMU-7_all_21ch",
    ]
    proc = subprocess.run(cmd, cwd=str(REPO_ROOT), capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"CLI failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"

    expected_files = (
        "STAGE_3_7_IMU_MECHANISTIC_REPORT.md",
        "stage3_7_summary.json",
        "stage3_7_group_metrics.csv",
        "stage3_7_lagged_corr.csv",
    )
    for fname in expected_files:
        fpath = out_dir / fname
        assert fpath.exists(), f"Missing output file: {fpath}"
        assert fpath.stat().st_size > 0, f"Empty output file: {fpath}"

    summary = json.loads((out_dir / "stage3_7_summary.json").read_text(encoding="utf-8"))
    assert isinstance(summary, dict)


def test_causal_eeg_only_matches_full_bit_for_bit() -> None:
    from src.data.causal_dataset_builder import compute_single_trial_causal_windows
    from src.deployment.h1b_runtime import FROZEN_H1B_CHANNELS
    from src.synchronization.timing_parser import TrialTimingInfo

    rng = np.random.default_rng(7)
    n_eeg = 32 * 500
    n_aud = 32 * 16000
    eeg_raw = rng.standard_normal((n_eeg, 6)).astype(np.float64) * 15.0
    t_sec = np.arange(n_eeg, dtype=np.float64) / 500.0
    audio_files = {
        k: {"waveform": rng.standard_normal(n_aud).astype(np.float64) * 0.05, "sample_rate": 16000}
        for k in (1, 2, 3, 4)
    }
    audio_layout = {"speakers": [{"speaker": k, "attendable": True} for k in (1, 2, 3, 4)]}
    timing = TrialTimingInfo(
        anchor_unix=1.0,
        end_unix=31.0,
        overlap_sec=30.0,
        eeg_first_sample_unix=0.0,
        eeg_t0_internal_sec=0.0,
        audio_t0_unix=0.0,
        audio_device_t0_unix={},
        audio_device_raw_map={},
        tobii_recording_start_unix=None,
        gaze_t_first=None,
        imu_t_first=None,
        gaze_trim_sec=None,
        imu_trim_sec=None,
        video_trim_sec=None,
        raw_json={},
    )
    res_full = compute_single_trial_causal_windows(
        eeg_raw=eeg_raw,
        ch_names=list(FROZEN_H1B_CHANNELS),
        t_sec=t_sec,
        audio_files=audio_files,
        audio_layout=audio_layout,
        timing=timing,
        align_mode="legacy",
        causal_norm_mode="rolling_30s",
        ref_mode="good_subset_car",
        warmup_sec=0.5,
        chunk_ms=500.0,
        include_audio=True,
    )
    res_eeg = compute_single_trial_causal_windows(
        eeg_raw=eeg_raw,
        ch_names=list(FROZEN_H1B_CHANNELS),
        t_sec=t_sec,
        audio_files=None,
        audio_layout=None,
        timing=timing,
        align_mode="legacy",
        causal_norm_mode="rolling_30s",
        ref_mode="good_subset_car",
        warmup_sec=0.5,
        chunk_ms=500.0,
        include_audio=False,
    )
    assert res_full["n_windows"] == res_eeg["n_windows"] == 5
    assert np.array_equal(res_full["eeg_w"], res_eeg["eeg_w"])
    assert np.array_equal(res_full["bad_mask"], res_eeg["bad_mask"])
    assert res_full["detected_bads"] == res_eeg["detected_bads"]
    assert res_eeg["aud_w"] == []
