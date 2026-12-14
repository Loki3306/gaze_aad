"""Ocular preprocessing pipelines for MAESTRO Stage 3.8.

Maintains TWO strictly separated pipelines:
1. `preprocess_gaze_offline_compat`:
   Exact reproduction of the official MAESTRO `scripts/dataloader.py`
   `preprocess_gaze` (linear interpolation across gaps, 10 Hz `sosfiltfilt`,
   full-trial z-scoring, `R_pupil.fillna(L_pupil)`). Explicitly NON-CAUSAL;
   used solely as an offline compatibility baseline.
2. `preprocess_gaze_causal`:
   Strictly causal, past-only ocular preprocessing for deployment research:
   - Never accesses future samples (`t_src > t_grid`).
   - No forward-backward filtering (`sosfilt` with `sosfilt_zi` only).
   - No full-trial normalization.
   - No future-dependent linear interpolation across NaNs or dropouts.
   - Explicit timestamp-gap / dropout tracking (`gap_sec`, `*_valid` masks).
   - Keeps `L_pupil` and `R_pupil` strictly separate before any fusion.
   - Preserves native ~50 Hz provenance alongside the 64 Hz causal grid.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.interpolate import interp1d
from scipy.signal import butter, sosfilt, sosfilt_zi, sosfiltfilt

TARGET_FS = 64.0
TRIAL_SEC = 30.0
WINDOW_SEC = 10.0
HOP_SEC = 5.0

OFFLINE_COMPAT_CHANNELS: tuple[str, ...] = (
    "gaze2d_x",
    "gaze2d_y",
    "gaze3d_x",
    "gaze3d_y",
    "gaze3d_z",
    "pupil",
)

CAUSAL_GAZE_CHANNELS: tuple[str, ...] = (
    "gaze2d_x",
    "gaze2d_y",
    "gaze3d_x",
    "gaze3d_y",
    "gaze3d_z",
    "L_pupil",
    "R_pupil",
    "gaze2d_valid",
    "gaze3d_valid",
    "L_pupil_valid",
    "R_pupil_valid",
    "gap_sec",
)


def _window_slices(
    total_samples: int,
    fs: float = TARGET_FS,
    window_sec: float = WINDOW_SEC,
    hop_sec: float = HOP_SEC,
) -> list[tuple[int, int]]:
    win_n = int(round(window_sec * fs))
    hop_n = int(round(hop_sec * fs))
    if total_samples < win_n:
        return []
    return [(s, s + win_n) for s in range(0, total_samples - win_n + 1, hop_n)]


def _causal_sosfilt_init(x: np.ndarray, cutoff_hz: float, fs_hz: float, order: int = 2) -> np.ndarray:
    """Strictly causal Butterworth low-pass along axis 0 using steady-state `sosfilt_zi`."""
    nyq = 0.5 * float(fs_hz)
    wn = float(np.clip(cutoff_hz / max(nyq, 1e-6), 1e-4, 0.99))
    sos = butter(int(order), wn, btype="low", output="sos")
    zi_1d = sosfilt_zi(sos)
    x64 = np.asarray(x, dtype=np.float64)
    if len(x64) == 0:
        return x64
    if x64.ndim == 1:
        zi = zi_1d * float(x64[0])
        y, _ = sosfilt(sos, x64, zi=zi)
        return y
    zi = zi_1d[:, :, None] * x64[0:1, :]
    y, _ = sosfilt(sos, x64, axis=0, zi=zi)
    return y


def _causal_zoh_channel(
    t_src: np.ndarray,
    vals: np.ndarray,
    t_grid: np.ndarray,
    max_hold_sec: float = 0.5,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Strictly causal zero-order hold for a single channel with NaN/gap tracking.

    Only finite samples at `t_src <= t_grid[i]` are ever used.
    Returns `(held_values, valid_mask, gap_sec)`.
    """
    n_grid = len(t_grid)
    out = np.zeros(n_grid, dtype=np.float64)
    valid_out = np.zeros(n_grid, dtype=np.float64)
    gap_sec = np.full(n_grid, float(max_hold_sec), dtype=np.float64)

    fin = np.isfinite(t_src) & np.isfinite(vals)
    if not np.any(fin):
        return out, valid_out, gap_sec

    t_fin = t_src[fin]
    v_fin = vals[fin]

    # Sort if needed (defensive; Tobii timestamps should be monotonic)
    if len(t_fin) > 1 and np.any(np.diff(t_fin) < 0):
        order = np.argsort(t_fin, kind="mergesort")
        t_fin = t_fin[order]
        v_fin = v_fin[order]

    idx = np.searchsorted(t_fin, t_grid, side="right") - 1
    has_past = idx >= 0
    if not np.any(has_past):
        return out, valid_out, gap_sec

    safe_idx = np.clip(idx, 0, len(t_fin) - 1)
    dt_since = np.where(has_past, t_grid - t_fin[safe_idx], float(max_hold_sec) + 1.0)
    within_hold = has_past & (dt_since <= float(max_hold_sec))

    out[within_hold] = v_fin[safe_idx[within_hold]]
    valid_out[within_hold] = 1.0
    gap_sec[has_past] = np.maximum(0.0, dt_since[has_past])
    return out, valid_out, gap_sec


def preprocess_gaze_offline_compat(
    gaze_trial: dict[str, Any],
    *,
    trial_sec: float = TRIAL_SEC,
    target_fs: float = TARGET_FS,
    window_sec: float = WINDOW_SEC,
    hop_sec: float = HOP_SEC,
    lp_hz: float = 10.0,
) -> dict[str, Any]:
    """Offline compatibility pipeline reproducing official MAESTRO `preprocess_gaze`.

    NON-CAUSAL: uses future samples via `[-0.1, +0.1]` margin, linear
    interpolation across NaNs, `sosfiltfilt`, and full-trial z-scoring.
    """
    n_out = int(round(trial_sec * target_fs))
    slices = _window_slices(n_out, fs=target_fs, window_sec=window_sec, hop_sec=hop_sec)
    n_win = len(slices)
    win_n = int(round(window_sec * target_fs))
    n_ch = len(OFFLINE_COMPAT_CHANNELS)

    if not gaze_trial.get("has_gaze", False):
        return {
            "seq_64hz": np.zeros((n_out, n_ch), dtype=np.float32),
            "seq_w": np.zeros((n_win, win_n, n_ch), dtype=np.float32),
            "has_gaze_w": np.zeros(n_win, dtype=bool),
            "channels": OFFLINE_COMPAT_CHANNELS,
            "is_causal": False,
        }

    t_rel = np.asarray(gaze_trial["t_rel"], dtype=np.float64)
    g2 = np.asarray(gaze_trial["gaze2d"], dtype=np.float64)
    g3 = np.asarray(gaze_trial["gaze3d"], dtype=np.float64)
    lp = np.asarray(gaze_trial["L_pupil"], dtype=np.float64)
    rp = np.asarray(gaze_trial["R_pupil"], dtype=np.float64)
    pupil = np.where(np.isfinite(rp), rp, lp)
    raw = np.column_stack([g2, g3, pupil])

    mask = (t_rel >= -0.1) & (t_rel <= trial_sec + 0.1)
    ts = t_rel[mask]
    vals = raw[mask]

    if len(ts) < 4:
        return {
            "seq_64hz": np.zeros((n_out, n_ch), dtype=np.float32),
            "seq_w": np.zeros((n_win, win_n, n_ch), dtype=np.float32),
            "has_gaze_w": np.zeros(n_win, dtype=bool),
            "channels": OFFLINE_COMPAT_CHANNELS,
            "is_causal": False,
        }

    grid = np.arange(0.0, trial_sec, 1.0 / target_fs)[:n_out]
    out = np.zeros((len(grid), n_ch), dtype=np.float64)
    for c in range(n_ch):
        valid = np.isfinite(vals[:, c])
        if np.sum(valid) < 4:
            continue
        f = interp1d(
            ts[valid],
            vals[valid, c],
            kind="linear",
            bounds_error=False,
            fill_value=(vals[valid, c][0], vals[valid, c][-1]),
        )
        out[:, c] = f(grid)

    sos = butter(4, float(lp_hz) / (0.5 * target_fs), btype="low", output="sos")
    out = sosfiltfilt(sos, out, axis=0)
    mu = np.mean(out, axis=0, keepdims=True)
    sd = np.std(out, axis=0, keepdims=True)
    out = np.where(sd > 1e-8, (out - mu) / sd, 0.0).astype(np.float32)

    seq_w = np.stack([out[s:e] for s, e in slices], axis=0) if n_win > 0 else np.zeros((0, win_n, n_ch), dtype=np.float32)
    has_gaze_w = np.ones(n_win, dtype=bool)
    return {
        "seq_64hz": out,
        "seq_w": seq_w,
        "has_gaze_w": has_gaze_w,
        "channels": OFFLINE_COMPAT_CHANNELS,
        "is_causal": False,
    }


def preprocess_gaze_causal(
    gaze_trial: dict[str, Any],
    *,
    trial_sec: float = TRIAL_SEC,
    target_fs: float = TARGET_FS,
    window_sec: float = WINDOW_SEC,
    hop_sec: float = HOP_SEC,
    warmup_sec: float = 0.5,
    lp_hz: float = 10.0,
    max_hold_sec: float = 0.5,
) -> dict[str, Any]:
    """Strictly causal ocular preprocessing pipeline.

    Operates continuously from `t_rel >= -warmup_sec` to `trial_sec` without
    resetting filter states at window boundaries, never reads future samples,
    and keeps `L_pupil` and `R_pupil` strictly separate.
    """
    n_out = int(round(trial_sec * target_fs))
    slices = _window_slices(n_out, fs=target_fs, window_sec=window_sec, hop_sec=hop_sec)
    n_win = len(slices)
    win_n = int(round(window_sec * target_fs))
    n_ch = len(CAUSAL_GAZE_CHANNELS)

    if not gaze_trial.get("has_gaze", False):
        return {
            "seq_64hz": np.zeros((n_out, n_ch), dtype=np.float32),
            "seq_w": np.zeros((n_win, win_n, n_ch), dtype=np.float32),
            "has_gaze_w": np.zeros(n_win, dtype=bool),
            "valid_frac_w": np.zeros(n_win, dtype=np.float32),
            "channels": CAUSAL_GAZE_CHANNELS,
            "is_causal": True,
            "native_fs_est": 0.0,
        }

    t_rel = np.asarray(gaze_trial["t_rel"], dtype=np.float64)
    m_pos = np.isfinite(t_rel) & (t_rel >= -float(warmup_sec)) & (t_rel <= float(trial_sec))
    if int(np.sum(m_pos)) < 4:
        return {
            "seq_64hz": np.zeros((n_out, n_ch), dtype=np.float32),
            "seq_w": np.zeros((n_win, win_n, n_ch), dtype=np.float32),
            "has_gaze_w": np.zeros(n_win, dtype=bool),
            "valid_frac_w": np.zeros(n_win, dtype=np.float32),
            "channels": CAUSAL_GAZE_CHANNELS,
            "is_causal": True,
            "native_fs_est": 0.0,
        }

    ts = t_rel[m_pos]
    g2 = np.asarray(gaze_trial["gaze2d"][m_pos], dtype=np.float64)
    g3 = np.asarray(gaze_trial["gaze3d"][m_pos], dtype=np.float64)
    lp = np.asarray(gaze_trial["L_pupil"][m_pos], dtype=np.float64)
    rp = np.asarray(gaze_trial["R_pupil"][m_pos], dtype=np.float64)

    dt_pos = np.diff(ts)
    dt_pos = dt_pos[dt_pos > 1e-6]
    native_fs_est = float(1.0 / np.median(dt_pos)) if len(dt_pos) > 0 else 50.0

    n_warm = int(round(float(warmup_sec) * target_fs))
    t_grid_full = (np.arange(n_warm + n_out, dtype=np.float64) - n_warm) / float(target_fs)

    gx, gx_v, gx_gap = _causal_zoh_channel(ts, g2[:, 0], t_grid_full, max_hold_sec=max_hold_sec)
    gy, gy_v, gy_gap = _causal_zoh_channel(ts, g2[:, 1], t_grid_full, max_hold_sec=max_hold_sec)
    g2_valid = np.minimum(gx_v, gy_v)

    x3, x3_v, _ = _causal_zoh_channel(ts, g3[:, 0], t_grid_full, max_hold_sec=max_hold_sec)
    y3, y3_v, _ = _causal_zoh_channel(ts, g3[:, 1], t_grid_full, max_hold_sec=max_hold_sec)
    z3, z3_v, _ = _causal_zoh_channel(ts, g3[:, 2], t_grid_full, max_hold_sec=max_hold_sec)
    g3_valid = np.minimum(np.minimum(x3_v, y3_v), z3_v)

    lp_h, lp_v, lp_gap = _causal_zoh_channel(ts, lp, t_grid_full, max_hold_sec=max_hold_sec)
    rp_h, rp_v, rp_gap = _causal_zoh_channel(ts, rp, t_grid_full, max_hold_sec=max_hold_sec)

    sigs = np.column_stack([gx, gy, x3, y3, z3, lp_h, rp_h])
    if lp_hz > 0.0 and lp_hz < 0.5 * target_fs:
        sigs = _causal_sosfilt_init(sigs, cutoff_hz=lp_hz, fs_hz=target_fs, order=2)

    gap_overall = np.minimum(np.minimum(gx_gap, gy_gap), np.minimum(lp_gap, rp_gap))
    full_arr = np.column_stack([
        sigs,
        g2_valid,
        g3_valid,
        lp_v,
        rp_v,
        np.clip(gap_overall, 0.0, 5.0),
    ])[n_warm:].astype(np.float32)

    seq_w = np.stack([full_arr[s:e] for s, e in slices], axis=0) if n_win > 0 else np.zeros((0, win_n, n_ch), dtype=np.float32)
    valid_col_idx = CAUSAL_GAZE_CHANNELS.index("gaze2d_valid")
    valid_frac_w = np.array(
        [float(np.mean(seq_w[i, :, valid_col_idx])) for i in range(n_win)],
        dtype=np.float32,
    )
    has_gaze_w = valid_frac_w > 0.0

    return {
        "seq_64hz": full_arr,
        "seq_w": seq_w,
        "has_gaze_w": has_gaze_w,
        "valid_frac_w": valid_frac_w,
        "channels": CAUSAL_GAZE_CHANNELS,
        "is_causal": True,
        "native_fs_est": native_fs_est,
    }
