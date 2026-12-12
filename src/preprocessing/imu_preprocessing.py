"""Strictly causal preprocessing and physics-grounded feature extraction for MAESTRO Tobii IMU.

Verified MAESTRO IMU properties (Stage 0 audit across 1,598/1,600 main trials):
- Columns: `['t', 'ax', 'ay', 'az', 'gx', 'gy', 'gz']` (6-axis, no magnetometer).
- Units: accelerometer in `m/s^2` (`ay ≈ +9.81` vertical axis), gyroscope in `deg/s`.
- Interleaved ~7% all-NaN placeholder rows with non-monotonic `t` -> MUST drop all-NaN rows and sort by `t`.
- Clean IMU sampling rate: ~120.6 Hz (`dt ≈ 8.29 ms`).
- Speaker azimuths (attendable): `S1=-67.5°`, `S2=-22.5°`, `S3=+22.5°`, `S4=+67.5°`.
- Missing trials on HF: `S02/eval_077`, `S02/eval_078` (handled cleanly with `has_imu=False`).
- Constant gyro DC bias observed (~±1.5–3.6 deg/s) -> causal bias tracking during low-motion samples.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.data.hf_streaming import DEFAULT_REPO_ID, download_hf_file
from src.synchronization.timing_parser import TrialTimingInfo

IMU_COLS: tuple[str, ...] = ("t", "ax", "ay", "az", "gx", "gy", "gz")
GRAVITY_MPS2 = 9.80665

# Ordered feature group definitions so ablations can isolate layout-shortcut vs motion signals
IMU_FEATURE_GROUPS: dict[str, list[str]] = {
    "motion_only": [
        "g_mag_mean", "g_mag_std", "g_mag_p95", "g_mag_max",
        "g_corr_mag_mean", "g_corr_mag_std", "g_corr_mag_p95",
        "abs_gy_corr_mean", "abs_gy_corr_p95", "abs_gy_corr_max",
        "acc_dyn_mean", "acc_dyn_std", "acc_dyn_p95",
        "stationary_frac", "turn_frac_15dps", "turn_onset_energy_first_3s",
    ],
    "raw_acc_tilt": [
        "ax_mean", "ax_std", "ay_mean", "ay_std", "az_mean", "az_std",
        "pitch_deg_mean", "pitch_deg_std", "roll_deg_mean", "roll_deg_std",
    ],
    "rel_yaw_only": [
        "delta_yaw_window_deg", "yaw_from_t0_end_deg", "yaw_from_t0_mean_deg",
        "yaw_from_t0_std_deg", "delta_yaw_abs_deg", "yaw_slope_dps",
        "yaw_from_t0_start_deg",
    ],
    "raw_gyro_stats": [
        "gx_mean", "gx_std", "gy_mean", "gy_std", "gz_mean", "gz_std",
        "gy_p10", "gy_p50", "gy_p90",
    ],
}
IMU_FEATURE_NAMES: list[str] = [
    name for grp in ("motion_only", "raw_acc_tilt", "rel_yaw_only", "raw_gyro_stats") for name in IMU_FEATURE_GROUPS[grp]
]
IMU_GROUP_INDICES: dict[str, np.ndarray] = {}
_offset = 0
for _grp in ("motion_only", "raw_acc_tilt", "rel_yaw_only", "raw_gyro_stats"):
    _n = len(IMU_FEATURE_GROUPS[_grp])
    IMU_GROUP_INDICES[_grp] = np.arange(_offset, _offset + _n, dtype=np.int64)
    _offset += _n
IMU_GROUP_INDICES["all_causal_imu"] = np.arange(_offset, dtype=np.int64)
IMU_GROUP_INDICES["no_raw_gyro"] = np.concatenate([
    IMU_GROUP_INDICES["motion_only"],
    IMU_GROUP_INDICES["raw_acc_tilt"],
    IMU_GROUP_INDICES["rel_yaw_only"],
])
IMU_GROUP_INDICES["motion_plus_rel_yaw"] = np.concatenate([
    IMU_GROUP_INDICES["motion_only"],
    IMU_GROUP_INDICES["rel_yaw_only"],
])


def clean_imu_dataframe(df: pd.DataFrame) -> dict[str, Any]:
    """Drop interleaved all-NaN Tobii placeholder rows, remove non-finite rows, and sort by `t`."""
    missing = [c for c in IMU_COLS if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required IMU columns: {missing}; got {list(df.columns)}")
    raw_len = int(len(df))
    sub = df[list(IMU_COLS)].copy()
    sensor_cols = ["ax", "ay", "az", "gx", "gy", "gz"]
    # Drop placeholder/non-finite rows
    vals = sub[sensor_cols].to_numpy(dtype=np.float64)
    valid_mask = np.isfinite(sub["t"].to_numpy(dtype=np.float64)) & np.all(np.isfinite(vals), axis=1)
    sub = sub.loc[valid_mask]
    n_dropped = raw_len - int(len(sub))
    if len(sub) == 0:
        return {
            "t": np.zeros(0, dtype=np.float64),
            "acc": np.zeros((0, 3), dtype=np.float64),
            "gyro": np.zeros((0, 3), dtype=np.float64),
            "n_raw": raw_len,
            "n_clean": 0,
            "n_dropped": n_dropped,
            "median_fs_hz": 0.0,
            "max_gap_ms": 0.0,
        }
    sub = sub.sort_values("t", kind="mergesort").drop_duplicates(subset=["t"], keep="first")
    t = sub["t"].to_numpy(dtype=np.float64)
    acc = sub[["ax", "ay", "az"]].to_numpy(dtype=np.float64)
    gyro = sub[["gx", "gy", "gz"]].to_numpy(dtype=np.float64)
    dt = np.diff(t) if len(t) > 1 else np.zeros(0, dtype=np.float64)
    pos_dt = dt[dt > 0]
    med_fs = float(1.0 / np.median(pos_dt)) if pos_dt.size > 0 else 0.0
    max_gap_ms = float(np.max(pos_dt) * 1000.0) if pos_dt.size > 0 else 0.0
    return {
        "t": t,
        "acc": acc,
        "gyro": gyro,
        "n_raw": raw_len,
        "n_clean": int(len(t)),
        "n_dropped": n_dropped,
        "median_fs_hz": med_fs,
        "max_gap_ms": max_gap_ms,
    }


def load_and_clean_imu_trial(
    sid: str,
    tid: str,
    *,
    repo_id: str = DEFAULT_REPO_ID,
    cache_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Download/read and clean a single MAESTRO IMU Parquet trial; returns `has_imu=False` if missing."""
    rel = f"data/imu/subject={sid}/trial={tid}.parquet"
    try:
        lp = download_hf_file(rel, repo_id=repo_id, cache_dir=cache_dir)
    except Exception as exc:
        return {"has_imu": False, "error": str(exc), "sid": sid, "tid": tid}
    df = pd.read_parquet(lp)
    cleaned = clean_imu_dataframe(df)
    cleaned["has_imu"] = cleaned["n_clean"] >= 10
    cleaned["sid"] = sid
    cleaned["tid"] = tid
    return cleaned


def run_causal_imu_kinematics(
    t_rel: np.ndarray,
    acc: np.ndarray,
    gyro: np.ndarray,
    *,
    bias_init_sec: float = 0.5,
    quiet_init_dps: float = 6.0,
    min_init_samples: int = 12,
    stationary_dps: float = 2.0,
    bias_alpha: float = 0.005,
) -> dict[str, np.ndarray]:
    """Strictly causal IMU bias estimation, inclination (pitch/roll), and relative yaw integration.

    Y-axis is vertical in Tobii Pro Glasses (`ay ≈ +9.81 m/s^2`), so `gy` is horizontal yaw rate.
    Bias initialization accepts ONLY quiet samples (`||g_raw|| <= quiet_init_dps`, 3-axis vector
    magnitude) and uses the robust median once at least `min_init_samples` quiet samples have been
    observed — never poisoning `bias` with an onset head turn. If no quiet interval occurs,
    `bias_valid` stays `False` and `bias` stays `0` rather than forcing a fake calibration.
    """
    n = len(t_rel)
    dt = np.diff(t_rel, prepend=t_rel[0])
    dt = np.clip(dt, 0.0, 0.1)

    bias = np.zeros(3, dtype=np.float64)
    bias_initialized = False
    bias_valid = np.zeros(n, dtype=bool)
    quiet_buf: list[np.ndarray] = []
    gyro_corr = np.zeros_like(gyro, dtype=np.float64)
    yaw_deg = np.zeros(n, dtype=np.float64)
    # Keep init window size as a max buffer cap for median calculation (~bias_init_sec @ ~120 Hz)
    max_init_buf = max(int(min_init_samples), int(round(max(0.1, float(bias_init_sec)) * 125.0)))

    for i in range(n):
        g = gyro[i]
        g_raw_mag = float(np.linalg.norm(g))
        if not bias_initialized:
            if g_raw_mag <= float(quiet_init_dps):
                quiet_buf.append(g)
                if len(quiet_buf) >= int(min_init_samples):
                    bias = np.median(np.asarray(quiet_buf[-max_init_buf:], dtype=np.float64), axis=0)
                    bias_initialized = True
        else:
            dev = float(np.linalg.norm(g - bias))
            # Dual-gate online update: raw rate AND deviation from current bias must both be quiet
            if g_raw_mag <= float(quiet_init_dps) and dev <= float(stationary_dps):
                bias = (1.0 - bias_alpha) * bias + bias_alpha * g

        bias_valid[i] = bias_initialized
        gc = g - bias
        gyro_corr[i] = gc
        if i > 0:
            # Keep native Tobii gy convention; Stage 2.x tests explicit sign (-psi vs +psi)
            yaw_deg[i] = yaw_deg[i - 1] + gc[1] * dt[i]

    # Accelerometer-derived inclination (gravity ≈ +Y axis)
    a_mag = np.linalg.norm(acc, axis=1)
    acc_dyn = np.abs(a_mag - GRAVITY_MPS2)
    pitch_deg = np.degrees(np.arctan2(acc[:, 2], np.maximum(np.sqrt(acc[:, 0] ** 2 + acc[:, 1] ** 2), 1e-6)))
    roll_deg = np.degrees(np.arctan2(acc[:, 0], np.maximum(acc[:, 1], 1e-6)))

    return {
        "t_rel": t_rel,
        "acc": acc,
        "gyro": gyro,
        "gyro_corr": gyro_corr,
        "bias_valid": bias_valid,
        "g_mag": np.linalg.norm(gyro, axis=1),
        "g_corr_mag": np.linalg.norm(gyro_corr, axis=1),
        "acc_dyn": acc_dyn,
        "pitch_deg": pitch_deg,
        "roll_deg": roll_deg,
        "yaw_deg": yaw_deg,
        "dt": dt,
    }


def extract_causal_imu_window_features(
    cleaned_imu: dict[str, Any],
    timing: TrialTimingInfo,
    *,
    window_sec: float = 10.0,
    hop_sec: float = 5.0,
    n_windows: int = 5,
    stationary_dps: float = 2.0,
    turn_dps: float = 15.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Return `(n_windows, n_features)` float32 causal IMU features and `(n_windows,)` validity mask."""
    n_feat = len(IMU_FEATURE_NAMES)
    feats = np.zeros((n_windows, n_feat), dtype=np.float32)
    valid = np.zeros(n_windows, dtype=bool)
    if not cleaned_imu.get("has_imu", False):
        return feats, valid

    t = cleaned_imu["t"]
    if timing.tobii_recording_start_unix is not None:
        t_rel = (timing.tobii_recording_start_unix + t) - timing.anchor_unix
    else:
        t_rel = t - t[0]

    # Strictly causal slice starting at t_rel >= 0 (no future samples beyond each window end)
    m_pos = (t_rel >= -0.5) & (t_rel <= float(window_sec + (n_windows - 1) * hop_sec) + 0.05)
    if int(np.sum(m_pos)) < 10:
        return feats, valid

    kin = run_causal_imu_kinematics(
        t_rel[m_pos],
        cleaned_imu["acc"][m_pos],
        cleaned_imu["gyro"][m_pos],
        stationary_dps=stationary_dps,
    )
    tr = kin["t_rel"]

    for wp in range(n_windows):
        w0 = float(wp * hop_sec)
        w1 = float(w0 + window_sec)
        mw = (tr >= w0) & (tr <= w1)
        if int(np.sum(mw)) < 10:
            continue
        valid[wp] = True

        g = kin["gyro"][mw]
        gc = kin["gyro_corr"][mw]
        gm = kin["g_mag"][mw]
        gcm = kin["g_corr_mag"][mw]
        abs_gyc = np.abs(gc[:, 1])
        ad = kin["acc_dyn"][mw]
        acc_w = kin["acc"][mw]
        pit = kin["pitch_deg"][mw]
        rol = kin["roll_deg"][mw]
        yw = kin["yaw_deg"][mw]
        tw = tr[mw] - w0

        m3 = tw <= 3.0
        turn_onset_3s = float(np.mean(gcm[m3] ** 2)) if np.any(m3) else 0.0
        dt_w = max(float(tw[-1] - tw[0]), 1e-6)
        delta_yaw = float(yw[-1] - yw[0])

        row = [
            # motion_only (16)
            float(np.mean(gm)), float(np.std(gm)), float(np.percentile(gm, 95)), float(np.max(gm)),
            float(np.mean(gcm)), float(np.std(gcm)), float(np.percentile(gcm, 95)),
            float(np.mean(abs_gyc)), float(np.percentile(abs_gyc, 95)), float(np.max(abs_gyc)),
            float(np.mean(ad)), float(np.std(ad)), float(np.percentile(ad, 95)),
            float(np.mean(gcm <= stationary_dps)),
            float(np.mean(gcm >= turn_dps)),
            turn_onset_3s,
            # raw_acc_tilt (10)
            float(np.mean(acc_w[:, 0])), float(np.std(acc_w[:, 0])),
            float(np.mean(acc_w[:, 1])), float(np.std(acc_w[:, 1])),
            float(np.mean(acc_w[:, 2])), float(np.std(acc_w[:, 2])),
            float(np.mean(pit)), float(np.std(pit)),
            float(np.mean(rol)), float(np.std(rol)),
            # rel_yaw_only (7)
            delta_yaw, float(yw[-1]), float(np.mean(yw)), float(np.std(yw)),
            float(abs(delta_yaw)), float(delta_yaw / dt_w), float(yw[0]),
            # raw_gyro_stats (9)
            float(np.mean(g[:, 0])), float(np.std(g[:, 0])),
            float(np.mean(g[:, 1])), float(np.std(g[:, 1])),
            float(np.mean(g[:, 2])), float(np.std(g[:, 2])),
            float(np.percentile(g[:, 1], 10)), float(np.percentile(g[:, 1], 50)), float(np.percentile(g[:, 1], 90)),
        ]
        feats[wp] = np.asarray(row, dtype=np.float32)

    return feats, valid
