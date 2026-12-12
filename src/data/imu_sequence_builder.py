"""Strictly causal continuous 64 Hz IMU sequence builder for Stage 3.1B dual-stream fusion.

Reuses `load_and_clean_imu_trial` and `run_causal_imu_kinematics` from
`src.preprocessing.imu_preprocessing` so there is ONE single source of truth for Tobii NaN
cleaning, quiet-only gyro bias initialization, and relative yaw integration.

Key guarantees:
1. Trial-continuous state: gyro bias estimator, EWMA tracker, relative yaw integrator, and
   causal IIR filters run continuously over the full trial `t_rel in [-0.5, 30.05] s` and are
   NEVER reset at overlapping window boundaries (`5, 10, 15, 20 s`).
2. Strict causality: Butterworth low-pass (`sosfilt` with `sosfilt_zi` steady-state init) and
   zero-order hold resampling onto the 64 Hz grid (`t_grid = np.arange(1920) / 64.0`) never read
   future samples.
3. Physical role separation with fixed unit scaling (NO per-window z-scoring that would destroy
   orientation or movement magnitude information):
     - Slow orientation path (`SLOW_CHANNELS`, 8 ch)
     - Fast motion path (`FAST_CHANNELS`, 10 ch)
4. Missing-sensor hygiene: missing trials (e.g. `S02/eval_077`, `S02/eval_078`) emit exact zero
   tensors and `has_imu = False`.
5. No magnetometer: `rel_yaw_rad` is explicitly RELATIVE yaw from trial start, subject to drift.
"""
from __future__ import annotations

from typing import Any

import numpy as np
from scipy.signal import butter, sosfilt, sosfilt_zi

from src.preprocessing.imu_preprocessing import GRAVITY_MPS2, run_causal_imu_kinematics
from src.synchronization.timing_parser import TrialTimingInfo

IMU_SEQ_VERSION = "imu_seq_64hz_v1"
TARGET_FS = 64.0
TRIAL_SEC = 30.0
TRIAL_SAMPLES_64HZ = int(round(TARGET_FS * TRIAL_SEC))  # 1920
WINDOW_SAMPLES_64HZ = 640   # 10 s
HOP_SAMPLES_64HZ = 320      # 5 s
N_WINDOWS = 5

GYRO_SCALE_DPS = 30.0
ACC_SCALE_MPS2 = GRAVITY_MPS2

SLOW_CHANNELS: tuple[str, ...] = (
    "grav_x",
    "grav_y",
    "grav_z",
    "pitch_rad",
    "roll_rad",
    "rel_yaw_rad",
    "bias_valid",
    "sample_valid",
)

FAST_CHANNELS: tuple[str, ...] = (
    "gx_corr_s",
    "gy_corr_s",
    "gz_corr_s",
    "acc_dyn_x_s",
    "acc_dyn_y_s",
    "acc_dyn_z_s",
    "acc_dyn_mag_s",
    "g_corr_mag_s",
    "ang_rate_diff_s",
    "sample_valid",
)


def _causal_sosfilt_init(x: np.ndarray, cutoff_hz: float, fs_hz: float, order: int = 2) -> np.ndarray:
    """Apply strictly causal Butterworth low-pass along axis 0 using steady-state `sosfilt_zi`."""
    nyq = 0.5 * float(fs_hz)
    wn = float(np.clip(cutoff_hz / max(nyq, 1e-6), 1e-4, 0.99))
    sos = butter(int(order), wn, btype="low", output="sos")
    zi_1d = sosfilt_zi(sos)  # (n_sections, 2)
    x64 = np.asarray(x, dtype=np.float64)
    if x64.ndim == 1:
        zi = zi_1d * float(x64[0])
        y, _ = sosfilt(sos, x64, zi=zi)
        return y
    zi = zi_1d[:, :, None] * x64[0:1, :]
    y, _ = sosfilt(sos, x64, axis=0, zi=zi)
    return y


def _causal_zoh_resample(
    t_src: np.ndarray,
    values: np.ndarray,
    t_grid: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Strictly causal zero-order hold from `t_src` onto `t_grid`.

    For each `tg` in `t_grid`, selects the most recent sample with `t_src <= tg`.
    Samples before `t_src[0]` are zero-filled with `sample_valid = 0.0`.
    """
    idx = np.searchsorted(t_src, t_grid, side="right") - 1
    valid = idx >= 0
    safe_idx = np.clip(idx, 0, max(len(t_src) - 1, 0))
    out = np.zeros((len(t_grid), values.shape[1]), dtype=np.float64)
    if np.any(valid):
        out[valid] = values[safe_idx[valid]]
    return out, valid.astype(np.float64)


def build_trial_causal_imu_sequences(
    cleaned_imu: dict[str, Any],
    timing: TrialTimingInfo | None,
    *,
    t_rel_override: np.ndarray | None = None,
    gravity_lp_hz: float = 1.0,
    antialias_lp_hz: float = 20.0,
    warmup_sec: float = 0.5,
    stationary_dps: float = 2.0,
    quiet_init_dps: float = 6.0,
    min_init_samples: int = 12,
    bias_alpha: float = 0.005,
) -> dict[str, np.ndarray]:
    """Build trial-continuous 64 Hz causal slow/fast IMU sequences `(5, 640, C)`.

    Returns dict with:
      - `slow_w`: float32 `(5, 640, 8)` matching `SLOW_CHANNELS`
      - `fast_w`: float32 `(5, 640, 10)` matching `FAST_CHANNELS`
      - `has_imu`: bool `(5,)`
      - `bias_valid_frac`: float32 `(5,)`
      - `sample_valid_frac`: float32 `(5,)`
    """
    slow_w = np.zeros((N_WINDOWS, WINDOW_SAMPLES_64HZ, len(SLOW_CHANNELS)), dtype=np.float32)
    fast_w = np.zeros((N_WINDOWS, WINDOW_SAMPLES_64HZ, len(FAST_CHANNELS)), dtype=np.float32)
    has_imu = np.zeros(N_WINDOWS, dtype=bool)
    bias_valid_frac = np.zeros(N_WINDOWS, dtype=np.float32)
    sample_valid_frac = np.zeros(N_WINDOWS, dtype=np.float32)

    if not cleaned_imu.get("has_imu", False):
        return {
            "slow_w": slow_w,
            "fast_w": fast_w,
            "has_imu": has_imu,
            "bias_valid_frac": bias_valid_frac,
            "sample_valid_frac": sample_valid_frac,
        }

    if t_rel_override is not None:
        t_rel_all = np.asarray(t_rel_override, dtype=np.float64)
    else:
        t_raw = np.asarray(cleaned_imu["t"], dtype=np.float64)
        if timing is not None and timing.tobii_recording_start_unix is not None:
            t_rel_all = (timing.tobii_recording_start_unix + t_raw) - timing.anchor_unix
        else:
            t_rel_all = t_raw - t_raw[0]

    m_pos = (t_rel_all >= -float(warmup_sec)) & (t_rel_all <= float(TRIAL_SEC) + 0.05)
    if int(np.sum(m_pos)) < 10:
        return {
            "slow_w": slow_w,
            "fast_w": fast_w,
            "has_imu": has_imu,
            "bias_valid_frac": bias_valid_frac,
            "sample_valid_frac": sample_valid_frac,
        }

    t_src = t_rel_all[m_pos]
    acc_src = np.asarray(cleaned_imu["acc"][m_pos], dtype=np.float64)
    gyro_src = np.asarray(cleaned_imu["gyro"][m_pos], dtype=np.float64)

    # Estimate source sampling rate robustly from positive median dt
    dt_pos = np.diff(t_src)
    dt_pos = dt_pos[dt_pos > 0]
    fs_src = float(1.0 / np.median(dt_pos)) if dt_pos.size > 0 else 120.6

    # 1. Trial-continuous causal gyro bias correction + relative yaw integration
    kin = run_causal_imu_kinematics(
        t_src,
        acc_src,
        gyro_src,
        bias_init_sec=float(warmup_sec),
        quiet_init_dps=float(quiet_init_dps),
        min_init_samples=int(min_init_samples),
        stationary_dps=float(stationary_dps),
        bias_alpha=float(bias_alpha),
    )

    # 2. Causal low-pass gravity separation (slow orientation vs fast linear acceleration)
    acc_grav = _causal_sosfilt_init(acc_src, cutoff_hz=gravity_lp_hz, fs_hz=fs_src, order=2)
    acc_grav_norm = np.maximum(np.linalg.norm(acc_grav, axis=1, keepdims=True), 1e-6)
    grav_dir = acc_grav / acc_grav_norm
    acc_dyn_vec = acc_src - acc_grav
    acc_dyn_mag = np.linalg.norm(acc_dyn_vec, axis=1, keepdims=True)

    # Smooth inclination from gravity-filtered accelerometer
    pitch_rad = np.arctan2(acc_grav[:, 2], np.maximum(np.sqrt(acc_grav[:, 0] ** 2 + acc_grav[:, 1] ** 2), 1e-6))
    roll_rad = np.arctan2(acc_grav[:, 0], np.maximum(acc_grav[:, 1], 1e-6))
    rel_yaw_rad = np.radians(kin["yaw_deg"])
    bias_valid_f = kin["bias_valid"].astype(np.float64)

    # 3. Causal 20 Hz anti-alias low-pass on fast motion channels before 64 Hz sampling
    gyro_corr_lp = _causal_sosfilt_init(kin["gyro_corr"], cutoff_hz=antialias_lp_hz, fs_hz=fs_src, order=2)
    acc_dyn_lp = _causal_sosfilt_init(acc_dyn_vec, cutoff_hz=antialias_lp_hz, fs_hz=fs_src, order=2)
    acc_dyn_mag_lp = _causal_sosfilt_init(acc_dyn_mag, cutoff_hz=antialias_lp_hz, fs_hz=fs_src, order=2)
    g_corr_mag_lp = np.linalg.norm(gyro_corr_lp, axis=1, keepdims=True)
    # Causal first-difference magnitude of rotation speed (jerk / onset transient)
    ang_rate_diff = np.abs(np.diff(g_corr_mag_lp[:, 0], prepend=g_corr_mag_lp[0, 0]))[:, None]

    # Stack source matrices (excluding sample_valid, appended after causal ZOH)
    slow_src = np.column_stack([
        grav_dir,
        pitch_rad,
        roll_rad,
        rel_yaw_rad,
        bias_valid_f,
    ])  # (N_src, 7)

    fast_src = np.column_stack([
        gyro_corr_lp / GYRO_SCALE_DPS,
        acc_dyn_lp / ACC_SCALE_MPS2,
        acc_dyn_mag_lp / ACC_SCALE_MPS2,
        g_corr_mag_lp / GYRO_SCALE_DPS,
        ang_rate_diff / GYRO_SCALE_DPS,
    ])  # (N_src, 9)

    # 4. Causal zero-order hold onto exact 64 Hz 30 s grid (1920 samples)
    t_grid = np.arange(TRIAL_SAMPLES_64HZ, dtype=np.float64) / TARGET_FS
    slow_64, s_valid = _causal_zoh_resample(t_src, slow_src, t_grid)
    fast_64, _ = _causal_zoh_resample(t_src, fast_src, t_grid)

    slow_full = np.column_stack([slow_64, s_valid]).astype(np.float32)  # (1920, 8)
    fast_full = np.column_stack([fast_64, s_valid]).astype(np.float32)  # (1920, 10)

    for wp in range(N_WINDOWS):
        i0 = wp * HOP_SAMPLES_64HZ
        i1 = i0 + WINDOW_SAMPLES_64HZ
        sv = s_valid[i0:i1]
        sfrac = float(np.mean(sv))
        if sfrac < 0.5:
            continue
        has_imu[wp] = True
        slow_w[wp] = slow_full[i0:i1]
        fast_w[wp] = fast_full[i0:i1]
        sample_valid_frac[wp] = sfrac
        bias_valid_frac[wp] = float(np.mean(slow_full[i0:i1, 6]))

    return {
        "slow_w": slow_w,
        "fast_w": fast_w,
        "has_imu": has_imu,
        "bias_valid_frac": bias_valid_frac,
        "sample_valid_frac": sample_valid_frac,
    }
