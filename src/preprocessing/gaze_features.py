"""Strictly causal ocular feature extraction (Groups G1-G6) for Stage 3.8.

Operates on causal 64 Hz gaze windows `(W, C)` matching `CAUSAL_GAZE_CHANNELS`
(or batched `(N_win, W, C)`). Every feature is computed strictly from samples
within the window `[t - W, t]` without future lookahead.

Feature groups:
  - G1_spatial:     2D/3D gaze position, azimuth, left/right & inner/outer occupancy
  - G2_dynamics:    2D/angular velocity, acceleration, path length, dispersion
  - G3_fixation:    Causal I-VT fixation count, rate, duration, centroid
  - G4_saccade:     Saccade count, rate, peak speed, amplitude, L/R directional asymmetry
  - G5_pupillometry: Separate L_pupil and R_pupil stats, slope, L/R corr, blink heuristics
  - G6_quality:     Modality validity fractions and timestamp gap statistics
"""

from __future__ import annotations

from typing import Sequence

import numpy as np

from src.preprocessing.gaze_preprocessing import CAUSAL_GAZE_CHANNELS, TARGET_FS

FRESH_GAP_SEC = 0.06

_CH = {name: idx for idx, name in enumerate(CAUSAL_GAZE_CHANNELS)}

G1_NAMES: tuple[str, ...] = (
    "g2x_mean", "g2x_std", "g2x_median", "g2x_iqr",
    "g2y_mean", "g2y_std", "g2y_median", "g2y_iqr",
    "g3x_mean", "g3y_mean", "g3z_mean",
    "az_deg_mean", "az_deg_std", "az_deg_abs_mean",
    "frac_left_g2x", "frac_outer_g2x", "frac_left_az", "frac_outer_az",
)

G2_NAMES: tuple[str, ...] = (
    "vx_mean_abs", "vy_mean_abs", "speed_mean", "speed_std",
    "speed_p90", "speed_max", "accel_mean_abs", "path_length", "dispersion_rms",
)

G3_NAMES: tuple[str, ...] = (
    "fix_count", "fix_rate_hz", "fix_dur_mean_s", "fix_dur_max_s",
    "fix_frac", "fix_x_mean", "fix_y_mean",
)

G4_NAMES: tuple[str, ...] = (
    "sacc_count", "sacc_rate_hz", "sacc_peak_speed", "sacc_amp_mean",
    "sacc_dir_asym", "sacc_net_dx", "microsacc_rate_hz",
)

G5_NAMES: tuple[str, ...] = (
    "L_pupil_mean", "L_pupil_std", "L_pupil_iqr", "L_pupil_slope", "L_pupil_deriv_std",
    "R_pupil_mean", "R_pupil_std", "R_pupil_iqr", "R_pupil_slope", "R_pupil_deriv_std",
    "LR_pupil_diff_mean", "LR_pupil_corr",
    "blink_burst_count", "blink_rate_hz", "dropout_dur_mean_s",
)

G6_NAMES: tuple[str, ...] = (
    "gaze2d_valid_frac", "gaze3d_valid_frac",
    "L_pupil_valid_frac", "R_pupil_valid_frac",
    "gaze2d_fresh_frac", "gaze3d_fresh_frac",
    "L_pupil_fresh_frac", "R_pupil_fresh_frac",
    "gap_mean_sec", "gap_max_sec",
    "L_pupil_gap_mean_sec", "L_pupil_gap_max_sec",
    "R_pupil_gap_mean_sec", "R_pupil_gap_max_sec",
)

GAZE_FEATURE_NAMES: tuple[str, ...] = (
    G1_NAMES + G2_NAMES + G3_NAMES + G4_NAMES + G5_NAMES + G6_NAMES
)


def _build_group_indices() -> dict[str, tuple[int, ...]]:
    groups = {
        "G1_spatial": G1_NAMES,
        "G2_dynamics": G2_NAMES,
        "G3_fixation": G3_NAMES,
        "G4_saccade": G4_NAMES,
        "G5_pupillometry": G5_NAMES,
        "G6_quality": G6_NAMES,
    }
    out: dict[str, tuple[int, ...]] = {}
    offset = 0
    for k, names in groups.items():
        out[k] = tuple(range(offset, offset + len(names)))
        offset += len(names)
    return out


GAZE_FEATURE_GROUPS: dict[str, tuple[int, ...]] = _build_group_indices()


def _safe_stats(x: np.ndarray) -> tuple[float, float, float, float]:
    if len(x) == 0:
        return 0.0, 0.0, 0.0, 0.0
    q75, q25 = np.percentile(x, [75.0, 25.0])
    return float(np.mean(x)), float(np.std(x)), float(np.median(x)), float(q75 - q25)


def _run_lengths(mask: np.ndarray) -> list[tuple[int, int]]:
    """Return (start_idx, length) for contiguous True runs in 1D bool array."""
    if len(mask) == 0 or not np.any(mask):
        return []
    m = mask.astype(np.int8)
    padded = np.concatenate([[0], m, [0]])
    diffs = np.diff(padded)
    starts = np.where(diffs == 1)[0]
    ends = np.where(diffs == -1)[0]
    return [(int(s), int(e - s)) for s, e in zip(starts, ends)]


def extract_window_gaze_features(
    seq_win: np.ndarray,
    *,
    fs: float = TARGET_FS,
    ivt_speed_thresh: float = 0.35,
    min_fix_sec: float = 0.08,
    min_sacc_sec: float = 0.02,
    microsacc_max_amp: float = 0.05,
) -> np.ndarray:
    """Extract 1D feature vector `(D,)` from a single causal gaze window `(W, C)`."""
    w = np.asarray(seq_win, dtype=np.float64)
    n_samples = len(w)
    win_sec = max(n_samples / float(fs), 1e-6)
    dt = 1.0 / float(fs)

    g2x = w[:, _CH["gaze2d_x"]]
    g2y = w[:, _CH["gaze2d_y"]]
    g3x = w[:, _CH["gaze3d_x"]]
    g3y = w[:, _CH["gaze3d_y"]]
    g3z = w[:, _CH["gaze3d_z"]]
    lp = w[:, _CH["L_pupil"]]
    rp = w[:, _CH["R_pupil"]]
    v2 = w[:, _CH["gaze2d_valid"]] > 0.5
    v3 = w[:, _CH["gaze3d_valid"]] > 0.5
    vl = w[:, _CH["L_pupil_valid"]] > 0.5
    vr = w[:, _CH["R_pupil_valid"]] > 0.5
    gap = w[:, _CH["gap_sec"]]
    gap2d = w[:, _CH["gaze2d_gap_sec"]]
    gap3d = w[:, _CH["gaze3d_gap_sec"]]
    lp_gap = w[:, _CH["L_pupil_gap_sec"]]
    rp_gap = w[:, _CH["R_pupil_gap_sec"]]

    v2_fresh = v2 & (gap2d <= FRESH_GAP_SEC)
    v3_fresh = v3 & (gap3d <= FRESH_GAP_SEC)
    vl_fresh = vl & (lp_gap <= FRESH_GAP_SEC)
    vr_fresh = vr & (rp_gap <= FRESH_GAP_SEC)

    # --- G1: Spatial ---
    g2x_v = g2x[v2_fresh]
    g2y_v = g2y[v2_fresh]
    g2x_m, g2x_s, g2x_med, g2x_iqr = _safe_stats(g2x_v)
    g2y_m, g2y_s, g2y_med, g2y_iqr = _safe_stats(g2y_v)

    if np.any(v3_fresh):
        g3x_m = float(np.mean(g3x[v3_fresh]))
        g3y_m = float(np.mean(g3y[v3_fresh]))
        g3z_m = float(np.mean(g3z[v3_fresh]))
        az = np.degrees(np.arctan2(g3x[v3_fresh], np.where(np.abs(g3z[v3_fresh]) > 1e-6, g3z[v3_fresh], 1e-6)))
        az_m = float(np.mean(az))
        az_s = float(np.std(az))
        az_abs = float(np.mean(np.abs(az)))
        frac_left_az = float(np.mean(az < 0.0))
        frac_outer_az = float(np.mean(np.abs(az) > 45.0))
    else:
        g3x_m = g3y_m = g3z_m = az_m = az_s = az_abs = frac_left_az = frac_outer_az = 0.0

    if len(g2x_v) > 0:
        frac_left_g2x = float(np.mean(g2x_v < 0.5))
        frac_outer_g2x = float(np.mean(np.abs(g2x_v - 0.5) > 0.25))
    else:
        frac_left_g2x = frac_outer_g2x = 0.0

    g1 = [
        g2x_m, g2x_s, g2x_med, g2x_iqr,
        g2y_m, g2y_s, g2y_med, g2y_iqr,
        g3x_m, g3y_m, g3z_m,
        az_m, az_s, az_abs,
        frac_left_g2x, frac_outer_g2x, frac_left_az, frac_outer_az,
    ]

    # --- G2: Dynamics ---
    if n_samples >= 2:
        dx = np.diff(g2x) * fs
        dy = np.diff(g2y) * fs
        pair_v = v2_fresh[1:] & v2_fresh[:-1]
        vx_v = dx[pair_v]
        vy_v = dy[pair_v]
        sp_all = np.hypot(dx, dy)
        sp_v = sp_all[pair_v]
    else:
        vx_v = vy_v = sp_v = sp_all = np.zeros(0, dtype=np.float64)
        pair_v = np.zeros(0, dtype=bool)

    if len(sp_v) > 0:
        vx_ma = float(np.mean(np.abs(vx_v)))
        vy_ma = float(np.mean(np.abs(vy_v)))
        sp_m = float(np.mean(sp_v))
        sp_s = float(np.std(sp_v))
        sp_p90 = float(np.percentile(sp_v, 90.0))
        sp_max = float(np.max(sp_v))
        path_len = float(np.sum(sp_v) * dt)
    else:
        vx_ma = vy_ma = sp_m = sp_s = sp_p90 = sp_max = path_len = 0.0

    if len(sp_v) >= 2:
        acc_v = np.diff(sp_all) * fs
        acc_mask = pair_v[1:] & pair_v[:-1]
        acc_ma = float(np.mean(np.abs(acc_v[acc_mask]))) if np.any(acc_mask) else 0.0
    else:
        acc_ma = 0.0

    if len(g2x_v) > 0:
        disp = float(np.sqrt(np.mean((g2x_v - g2x_med) ** 2 + (g2y_v - g2y_med) ** 2)))
    else:
        disp = 0.0

    g2 = [vx_ma, vy_ma, sp_m, sp_s, sp_p90, sp_max, acc_ma, path_len, disp]

    # --- G3: Fixations (causal I-VT) ---
    # Require fresh gaze2d samples (gap2d <= 0.06s) so ZOH-held dropout plateaus
    # (up to max_hold_sec=0.5s) are never counted as fixations, while normal
    # ~50 Hz gaze2d (gap <= 0.02s) is unaffected even when pupils are NaN.
    min_fix_n = max(2, int(round(min_fix_sec * fs)))
    if len(sp_all) > 0:
        fix_step = pair_v & (sp_all <= ivt_speed_thresh)
        fix_runs = [(s, ln) for s, ln in _run_lengths(fix_step) if ln >= min_fix_n]
    else:
        fix_runs = []

    if fix_runs:
        durs = [ln * dt for _, ln in fix_runs]
        fix_count = float(len(fix_runs))
        fix_rate = float(fix_count / win_sec)
        fix_dur_m = float(np.mean(durs))
        fix_dur_max = float(np.max(durs))
        fix_idx = np.concatenate([np.arange(s, s + ln) for s, ln in fix_runs])
        fix_frac = float(len(fix_idx) / max(n_samples - 1, 1))
        fix_x_m = float(np.mean(g2x[fix_idx]))
        fix_y_m = float(np.mean(g2y[fix_idx]))
    else:
        fix_count = fix_rate = fix_dur_m = fix_dur_max = fix_frac = 0.0
        fix_x_m = g2x_m
        fix_y_m = g2y_m

    g3 = [fix_count, fix_rate, fix_dur_m, fix_dur_max, fix_frac, fix_x_m, fix_y_m]

    # --- G4: Saccades ---
    # Guard a brief causal post-gap window after any non-fresh sample (~v2_fresh)
    # so 10 Hz causal Butterworth step-response transients at post-dropout
    # recovery are not misclassified as saccades.
    min_sacc_n = max(1, int(round(min_sacc_sec * fs)))
    if len(sp_all) > 0:
        if np.all(v2_fresh):
            sacc_fresh = v2_fresh
        else:
            post_gap_guard = max(1, int(round(0.12 * fs)))
            stale_idx = np.flatnonzero(~v2_fresh)
            guarded = np.zeros(n_samples, dtype=bool)
            for offset in range(post_gap_guard + 1):
                targets = stale_idx + offset
                targets = targets[targets < n_samples]
                guarded[targets] = True
            sacc_fresh = ~guarded
        sacc_step = pair_v & sacc_fresh[1:] & sacc_fresh[:-1] & (sp_all > ivt_speed_thresh)
        sacc_runs = [(s, ln) for s, ln in _run_lengths(sacc_step) if ln >= min_sacc_n]
    else:
        sacc_runs = []

    if sacc_runs:
        sacc_count = float(len(sacc_runs))
        sacc_rate = float(sacc_count / win_sec)
        peaks = [float(np.max(sp_all[s:s + ln])) for s, ln in sacc_runs]
        amps = [
            float(np.hypot(g2x[min(s + ln, n_samples - 1)] - g2x[s], g2y[min(s + ln, n_samples - 1)] - g2y[s]))
            for s, ln in sacc_runs
        ]
        dxs = [float(g2x[min(s + ln, n_samples - 1)] - g2x[s]) for s, ln in sacc_runs]
        n_right = sum(1 for d in dxs if d > 0)
        n_left = sum(1 for d in dxs if d < 0)
        sacc_peak = float(np.mean(peaks))
        sacc_amp = float(np.mean(amps))
        sacc_asym = float((n_right - n_left) / (len(dxs) + 1.0))
        sacc_net_dx = float(np.sum(dxs))
        micro_n = sum(1 for a in amps if a <= microsacc_max_amp)
        micro_rate = float(micro_n / win_sec)
    else:
        sacc_count = sacc_rate = sacc_peak = sacc_amp = sacc_asym = sacc_net_dx = micro_rate = 0.0

    g4 = [sacc_count, sacc_rate, sacc_peak, sacc_amp, sacc_asym, sacc_net_dx, micro_rate]

    # --- G5: Pupillometry (L & R separate before fusion) ---
    def _pupil_stats(p: np.ndarray, pv: np.ndarray) -> tuple[float, float, float, float, float]:
        idx = np.where(pv)[0]
        if len(idx) == 0:
            return 0.0, 0.0, 0.0, 0.0, 0.0
        pv_vals = p[idx]
        q75, q25 = np.percentile(pv_vals, [75.0, 25.0])
        pm = float(np.mean(pv_vals))
        ps = float(np.std(pv_vals))
        piqr = float(q75 - q25)
        if len(idx) >= 2:
            t_idx = idx.astype(np.float64) * dt
            tc = t_idx - np.mean(t_idx)
            denom = float(np.sum(tc ** 2))
            slope = float(np.sum(tc * (pv_vals - pm)) / denom) if denom > 1e-9 else 0.0
            dp = np.diff(p) * fs
            dp_v = dp[pv[1:] & pv[:-1]]
            dstd = float(np.std(dp_v)) if len(dp_v) > 0 else 0.0
        else:
            slope = 0.0
            dstd = 0.0
        return pm, ps, piqr, slope, dstd

    lp_m, lp_s, lp_iqr, lp_sl, lp_ds = _pupil_stats(lp, vl_fresh)
    rp_m, rp_s, rp_iqr, rp_sl, rp_ds = _pupil_stats(rp, vr_fresh)

    both_v = vl_fresh & vr_fresh
    if np.sum(both_v) >= 2:
        l_b = lp[both_v]
        r_b = rp[both_v]
        lr_diff = float(np.mean(l_b - r_b))
        ls = float(np.std(l_b))
        rs = float(np.std(r_b))
        lr_corr = float(np.corrcoef(l_b, r_b)[0, 1]) if ls > 1e-8 and rs > 1e-8 else 0.0
        if not np.isfinite(lr_corr):
            lr_corr = 0.0
    else:
        lr_diff = 0.0
        lr_corr = 0.0

    # Heuristic blink/dropout bursts: contiguous non-fresh runs in gaze2d or
    # either pupil channel (including pupil-only and single-pupil dropouts
    # held up to max_hold_sec=0.5s), between 30 ms and 600 ms of stale time
    # (captures >= ~90-100 ms dropouts since freshness threshold is 60 ms).
    blink_mask = (~v2_fresh) | (~vl_fresh) | (~vr_fresh) | (gap2d > FRESH_GAP_SEC)
    drop_runs = _run_lengths(blink_mask)
    blink_runs = [(s, ln) for s, ln in drop_runs if 0.03 <= ln * dt <= 0.60]
    blink_count = float(len(blink_runs))
    blink_rate = float(blink_count / win_sec)
    drop_dur_m = float(np.mean([ln * dt for _, ln in drop_runs])) if drop_runs else 0.0

    g5 = [
        lp_m, lp_s, lp_iqr, lp_sl, lp_ds,
        rp_m, rp_s, rp_iqr, rp_sl, rp_ds,
        lr_diff, lr_corr,
        blink_count, blink_rate, drop_dur_m,
    ]

    # --- G6: Signal Quality ---
    g6 = [
        float(np.mean(v2)),
        float(np.mean(v3)),
        float(np.mean(vl)),
        float(np.mean(vr)),
        float(np.mean(v2_fresh)),
        float(np.mean(v3_fresh)),
        float(np.mean(vl_fresh)),
        float(np.mean(vr_fresh)),
        float(np.mean(gap)),
        float(np.max(gap)) if len(gap) > 0 else 0.0,
        float(np.mean(lp_gap)),
        float(np.max(lp_gap)) if len(lp_gap) > 0 else 0.0,
        float(np.mean(rp_gap)),
        float(np.max(rp_gap)) if len(rp_gap) > 0 else 0.0,
    ]

    feat = np.array(g1 + g2 + g3 + g4 + g5 + g6, dtype=np.float32)
    return np.nan_to_num(feat, nan=0.0, posinf=0.0, neginf=0.0)


def extract_trial_gaze_features(
    seq_w: np.ndarray,
    *,
    fs: float = TARGET_FS,
) -> np.ndarray:
    """Extract `(N_win, D)` features for all windows of a trial."""
    if len(seq_w) == 0:
        return np.zeros((0, len(GAZE_FEATURE_NAMES)), dtype=np.float32)
    return np.stack([extract_window_gaze_features(seq_w[i], fs=fs) for i in range(len(seq_w))], axis=0)


def select_feature_groups(
    X: np.ndarray,
    groups: Sequence[str],
) -> tuple[np.ndarray, list[str]]:
    """Slice feature matrix `X` to the requested feature groups (e.g. `['G1_spatial', 'G2_dynamics']`)."""
    idx: list[int] = []
    names: list[str] = []
    for g in groups:
        if g not in GAZE_FEATURE_GROUPS:
            raise KeyError(f"Unknown gaze feature group '{g}'. Valid: {list(GAZE_FEATURE_GROUPS.keys())}")
        g_idx = GAZE_FEATURE_GROUPS[g]
        idx.extend(g_idx)
        names.extend(GAZE_FEATURE_NAMES[i] for i in g_idx)
    return X[:, idx], names
