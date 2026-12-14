"""Phase D: Ocular Speech Tracking (Multi-Speaker Ridge TRF) for Stage 3.8.

Investigates whether ocular signals (gaze2d_x/y, gaze speed, saccade onsets,
L_pupil, R_pupil, pupil derivative) track the acoustic amplitude envelope and
acoustic onsets of attended vs unattended speech streams in MAESTRO, inspired
by Gehmacher et al. (2024, Nature Communications, DOI: 10.1038/s41467-024-48126-2).

Features:
  - Content-disjoint train / inner-val / outer-test Ridge TRF evaluation.
  - Incremental R^2 and correlation over a nuisance-only baseline
    (validity masks + gap_sec).
  - Lag analysis comparing strictly causal forward prediction (lags >= 0) vs
    offline symmetric lags (negative + positive lags).
  - Negative controls (>= 1000 permutations by default): circular time-shift,
    speaker mismatch, label permutation, time-reversal, and window shuffling.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
import sys
from typing import Any

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.preprocessing.gaze_preprocessing import CAUSAL_GAZE_CHANNELS, TARGET_FS

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("stage3_8_ocular_speech_tracking")

_CH = {name: i for i, name in enumerate(CAUSAL_GAZE_CHANNELS)}

OCULAR_TARGET_NAMES: tuple[str, ...] = (
    "gaze2d_x",
    "gaze2d_y",
    "gaze_speed",
    "saccade_impulse",
    "L_pupil",
    "R_pupil",
    "pupil_deriv",
)


def extract_ocular_response_signals(seq_causal: np.ndarray, fs: float = TARGET_FS) -> dict[str, np.ndarray]:
    """Derive separate `(N_win, T)` ocular response signals from causal 64 Hz sequences."""
    g2x = seq_causal[:, :, _CH["gaze2d_x"]].astype(np.float64)
    g2y = seq_causal[:, :, _CH["gaze2d_y"]].astype(np.float64)
    lp = seq_causal[:, :, _CH["L_pupil"]].astype(np.float64)
    rp = seq_causal[:, :, _CH["R_pupil"]].astype(np.float64)

    v2 = seq_causal[:, :, _CH["gaze2d_valid"]] > 0.5
    vl = seq_causal[:, :, _CH["L_pupil_valid"]] > 0.5
    vr = seq_causal[:, :, _CH["R_pupil_valid"]] > 0.5

    v2_pair = np.zeros_like(v2, dtype=bool)
    v2_pair[:, 1:] = v2[:, 1:] & v2[:, :-1]
    vl_pair = np.zeros_like(vl, dtype=bool)
    vl_pair[:, 1:] = vl[:, 1:] & vl[:, :-1]
    vr_pair = np.zeros_like(vr, dtype=bool)
    vr_pair[:, 1:] = vr[:, 1:] & vr[:, :-1]

    dx = np.diff(g2x, axis=1, prepend=g2x[:, :1]) * fs
    dy = np.diff(g2y, axis=1, prepend=g2y[:, :1]) * fs
    speed = np.where(v2_pair, np.hypot(dx, dy), 0.0)
    sacc_imp = np.where(v2_pair & (speed > 0.35), 1.0, 0.0)

    dlp = np.diff(lp, axis=1, prepend=lp[:, :1]) * fs
    drp = np.diff(rp, axis=1, prepend=rp[:, :1]) * fs
    both_pair = vl_pair & vr_pair
    only_l = vl_pair & (~vr_pair)
    only_r = vr_pair & (~vl_pair)
    pupil_deriv = np.where(
        both_pair,
        0.5 * (dlp + drp),
        np.where(only_l, dlp, np.where(only_r, drp, 0.0)),
    )

    return {
        "gaze2d_x": g2x,
        "gaze2d_y": g2y,
        "gaze_speed": speed,
        "saccade_impulse": sacc_imp,
        "L_pupil": lp,
        "R_pupil": rp,
        "pupil_deriv": pupil_deriv,
    }


def extract_ocular_target_masks(
    seq_causal: np.ndarray,
    *,
    gap_sec_by_channel: dict[str, np.ndarray] | None = None,
    max_gap_sec: float = 0.06,
) -> dict[str, np.ndarray]:
    """Return `(N_win, T)` boolean validity + freshness (`gap <= max_gap_sec`) masks for each ocular TRF target."""
    v2 = seq_causal[:, :, _CH["gaze2d_valid"]] > 0.5
    vl = seq_causal[:, :, _CH["L_pupil_valid"]] > 0.5
    vr = seq_causal[:, :, _CH["R_pupil_valid"]] > 0.5

    g2_gap = (
        np.asarray(gap_sec_by_channel["gaze2d_gap_sec"], dtype=np.float64)
        if gap_sec_by_channel is not None and "gaze2d_gap_sec" in gap_sec_by_channel
        else seq_causal[:, :, _CH["gaze2d_gap_sec"]].astype(np.float64)
    )
    v2_fresh = v2 & (g2_gap <= float(max_gap_sec))

    lp_gap = (
        np.asarray(gap_sec_by_channel["L_pupil_gap_sec"], dtype=np.float64)
        if gap_sec_by_channel is not None and "L_pupil_gap_sec" in gap_sec_by_channel
        else seq_causal[:, :, _CH["L_pupil_gap_sec"]].astype(np.float64)
    )
    vl_fresh = vl & (lp_gap <= float(max_gap_sec))

    rp_gap = (
        np.asarray(gap_sec_by_channel["R_pupil_gap_sec"], dtype=np.float64)
        if gap_sec_by_channel is not None and "R_pupil_gap_sec" in gap_sec_by_channel
        else seq_causal[:, :, _CH["R_pupil_gap_sec"]].astype(np.float64)
    )
    vr_fresh = vr & (rp_gap <= float(max_gap_sec))

    v2_pair = np.zeros_like(v2_fresh, dtype=bool)
    v2_pair[:, 1:] = v2_fresh[:, 1:] & v2_fresh[:, :-1]
    vl_pair = np.zeros_like(vl_fresh, dtype=bool)
    vl_pair[:, 1:] = vl_fresh[:, 1:] & vl_fresh[:, :-1]
    vr_pair = np.zeros_like(vr_fresh, dtype=bool)
    vr_pair[:, 1:] = vr_fresh[:, 1:] & vr_fresh[:, :-1]

    return {
        "gaze2d_x": v2_fresh,
        "gaze2d_y": v2_fresh,
        "gaze_speed": v2_pair,
        "saccade_impulse": v2_pair,
        "L_pupil": vl_fresh,
        "R_pupil": vr_fresh,
        "pupil_deriv": vl_pair | vr_pair,
    }


def extract_audio_envelope_and_onset(aud_4spk: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """From `(N_win, T, 4, B)` or `(N_win, T, 4)` return broadband `(env, onset)` each `(N_win, T, 4)` float32."""
    arr = np.asarray(aud_4spk, dtype=np.float32)
    if arr.ndim == 4:
        env = np.mean(arr, axis=-1, dtype=np.float32)
    elif arr.ndim == 3:
        env = arr
    else:
        raise ValueError(f"Expected 3D or 4D audio array, got {arr.shape}")
    onset = np.maximum(np.float32(0.0), np.diff(env, axis=1, prepend=env[:, :1, :])).astype(np.float32)
    return env, onset


def _build_lag_matrix_1d(feat_2d: np.ndarray, lags_samples: np.ndarray) -> np.ndarray:
    """Build lagged design matrix `(N_win * T, n_lags)` from unmasked contiguous `(N_win, T)`."""
    n_win, t_len = feat_2d.shape
    n_lags = len(lags_samples)
    out = np.zeros((n_win * t_len, n_lags), dtype=np.float64)
    for col_i, lag in enumerate(lags_samples):
        shifted = out[:, col_i].reshape(n_win, t_len)
        if lag == 0:
            shifted[:] = feat_2d
        elif lag > 0:
            # Causal forward lag: speech at t - lag predicts ocular at t
            if lag < t_len:
                shifted[:, lag:] = feat_2d[:, :-lag]
        else:
            # Negative lag (non-causal / anticipatory): speech at t + |lag|
            k = -lag
            if k < t_len:
                shifted[:, :-k] = feat_2d[:, k:]
    return out


def _cluster_bootstrap_mean_ci(
    vals: np.ndarray,
    groups: np.ndarray,
    n_boot: int = 1000,
    seed: int = 42,
) -> tuple[float, float, float]:
    if len(vals) == 0:
        return 0.0, 0.0, 0.0
    ug = np.unique(groups)
    if len(ug) < 2:
        m = float(np.mean(vals))
        return m, m, m
    rng = np.random.default_rng(int(seed))
    gm = {g: np.where(groups == g)[0] for g in ug}
    gs = np.array([float(np.sum(vals[gm[g]])) for g in ug], dtype=np.float64)
    gc = np.array([float(len(gm[g])) for g in ug], dtype=np.float64)
    obs = float(np.sum(gs) / max(float(np.sum(gc)), 1.0))
    n_g = len(ug)
    idx = rng.integers(0, n_g, size=(int(n_boot), n_g))
    boots = np.sum(gs[idx], axis=1) / np.maximum(np.sum(gc[idx], axis=1), 1.0)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return obs, float(lo), float(hi)


def _bh_fdr(p_values: list[float]) -> list[float]:
    m = len(p_values)
    if m == 0:
        return []
    arr = np.asarray(p_values, dtype=np.float64)
    order = np.argsort(arr)
    ranked = arr[order] * float(m) / np.arange(1, m + 1, dtype=np.float64)
    adjusted_sorted = np.minimum.accumulate(ranked[::-1])[::-1]
    adjusted_sorted = np.clip(adjusted_sorted, 0.0, 1.0)
    out = np.empty(m, dtype=np.float64)
    out[order] = adjusted_sorted
    return [float(x) for x in out]


def _pearson_r(a: np.ndarray, b: np.ndarray) -> float:
    ac = a - np.mean(a)
    bc = b - np.mean(b)
    denom = float(np.sqrt(np.sum(ac * ac) * np.sum(bc * bc)))
    if denom < 1e-12:
        return 0.0
    return float(np.sum(ac * bc) / denom)


def _r2_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    ss_res = float(np.sum((y_true - y_pred) ** 2))
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
    if ss_tot < 1e-12:
        return 0.0
    return 1.0 - ss_res / ss_tot


def _fit_ridge_closed_form(X: np.ndarray, y: np.ndarray, alpha: float) -> np.ndarray:
    d = X.shape[1]
    xtx = X.T @ X + float(alpha) * np.eye(d, dtype=np.float64)
    xty = X.T @ y
    return np.linalg.solve(xtx, xty)


def _permute_labels_within_subject_trials(
    y_ev: np.ndarray,
    *,
    rng: np.random.Generator,
    trial_ids_ev: np.ndarray | None = None,
    subjects_ev: np.ndarray | None = None,
) -> np.ndarray:
    """Permute attended-speaker labels within each subject's outer-test trials.

    Preserves per-subject speaker counts and assigns the same permuted label to
    all overlapping windows of each trial (falling back to within-subject window
    permutation if ``trial_ids_ev`` is None).
    """
    y_arr = np.asarray(y_ev, dtype=np.int64)
    if len(y_arr) == 0:
        return y_arr.copy()

    if trial_ids_ev is not None:
        tids = np.asarray(trial_ids_ev, dtype=np.int64)
        _, first_idx, tid_inv = np.unique(tids, return_index=True, return_inverse=True)
        trial_y = y_arr[first_idx]
        if subjects_ev is not None:
            trial_subj = np.asarray(subjects_ev, dtype=np.int64)[first_idx]
        else:
            trial_subj = np.zeros(len(first_idx), dtype=np.int64)

        perm_trial_y = trial_y.copy()
        for s in np.unique(trial_subj):
            s_mask = trial_subj == s
            perm_trial_y[s_mask] = rng.permutation(trial_y[s_mask])
        return perm_trial_y[tid_inv]

    if subjects_ev is not None:
        subjs = np.asarray(subjects_ev, dtype=np.int64)
        perm_y = y_arr.copy()
        for s in np.unique(subjs):
            s_mask = subjs == s
            perm_y[s_mask] = rng.permutation(y_arr[s_mask])
        return perm_y

    return rng.permutation(y_arr)


def run_trf_analysis(
    seq_causal: np.ndarray,
    aud_4spk: np.ndarray,
    y_all: np.ndarray,
    has_gaze: np.ndarray,
    folds: list[dict[str, Any]],
    *,
    fs: float = TARGET_FS,
    lag_mode: str = "causal",
    n_perm: int = 1000,
    seed: int = 42,
    targets: tuple[str, ...] = OCULAR_TARGET_NAMES,
    trial_ids: np.ndarray | None = None,
    content_tid: np.ndarray | None = None,
    subjects: np.ndarray | None = None,
    gap_sec_by_channel: dict[str, np.ndarray] | None = None,
) -> dict[str, Any]:
    """Run multi-speaker Ridge TRF analysis with sample-level masking and negative controls.

    Note on correlated co-present speech streams:
      Comparing within-window `r_att - mean(r_unatt)` evaluates the attended
      speech envelope against the 3 co-present distractor envelopes from the
      same trial/window on identical valid ocular samples, controlling for shared
      broadband acoustic energy and general arousal/blink dynamics across the 4
      correlated speech streams.

    Note on permutation test:
      The speaker-label permutation test is a conditional test-set
      label-association permutation test (conditioned on the fixed fold-trained
      TRF weights). Within each permutation, trial labels are permuted within
      each subject's outer-test trials, preserving per-subject speaker counts
      and assigning the same permuted label to all overlapping windows of a trial.
    """
    rng = np.random.default_rng(seed)
    env, onset = extract_audio_envelope_and_onset(aud_4spk)
    ocular_map = extract_ocular_response_signals(seq_causal, fs=fs)
    mask_map = extract_ocular_target_masks(seq_causal, gap_sec_by_channel=gap_sec_by_channel)

    # Nuisance regressors per window: intercept + validity masks + gap
    n_win, t_len = seq_causal.shape[0], seq_causal.shape[1]
    v2_w = seq_causal[:, :, _CH["gaze2d_valid"]].astype(np.float64)
    vl_w = seq_causal[:, :, _CH["L_pupil_valid"]].astype(np.float64)
    vr_w = seq_causal[:, :, _CH["R_pupil_valid"]].astype(np.float64)
    gap_w = seq_causal[:, :, _CH["gap_sec"]].astype(np.float64)
    n_nuis = 5

    if lag_mode in ("causal", "causal_only"):
        # 0 to +750 ms in ~62.5 ms steps (4 samples @ 64 Hz)
        lags = np.arange(0, int(round(0.75 * fs)) + 1, 4, dtype=np.int64)
    elif lag_mode == "noncausal_only":
        # -500 ms to -62.5 ms in 4-sample steps (strictly anticipatory control)
        lags = np.arange(-int(round(0.50 * fs)), 0, 4, dtype=np.int64)
    elif lag_mode in ("symmetric", "causal_and_noncausal"):
        # -500 ms to +750 ms in 4-sample steps
        lags = np.arange(-int(round(0.50 * fs)), int(round(0.75 * fs)) + 1, 4, dtype=np.int64)
    else:
        raise ValueError(f"Unknown lag_mode: {lag_mode}")

    # Attended stream (n_win, T) float32; lag matrices built per fold to minimize peak RAM
    idx_w = np.arange(n_win)
    att_env = env[idx_w, :, y_all]
    att_ons = onset[idx_w, :, y_all]

    def _nuis_mat(w_idx: np.ndarray) -> np.ndarray:
        n_s = len(w_idx) * t_len
        return np.column_stack([
            np.ones(n_s, dtype=np.float64),
            v2_w[w_idx].reshape(-1),
            vl_w[w_idx].reshape(-1),
            vr_w[w_idx].reshape(-1),
            gap_w[w_idx].reshape(-1),
        ])

    def _att_lag_mat(w_idx: np.ndarray) -> np.ndarray:
        return np.hstack([
            _build_lag_matrix_1d(att_env[w_idx], lags),
            _build_lag_matrix_1d(att_ons[w_idx], lags),
        ])

    alphas = (1.0, 10.0, 100.0, 1000.0)
    oof_r_nuis: dict[str, list[float]] = {t: [] for t in targets}
    oof_r_att: dict[str, list[float]] = {t: [] for t in targets}
    oof_r2_nuis: dict[str, list[float]] = {t: [] for t in targets}
    oof_r2_att: dict[str, list[float]] = {t: [] for t in targets}
    oof_win_spk_r: dict[str, np.ndarray] = {t: np.zeros((n_win, 4), dtype=np.float64) for t in targets}
    oof_win_att_r: dict[str, np.ndarray] = {t: np.zeros(n_win, dtype=np.float64) for t in targets}
    oof_win_att_pred: dict[str, dict[int, np.ndarray]] = {t: {} for t in targets}
    oof_win_resid: dict[str, dict[int, np.ndarray]] = {t: {} for t in targets}
    oof_evaluated: dict[str, np.ndarray] = {t: np.zeros(n_win, dtype=bool) for t in targets}
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    for f_i, f in enumerate(folds, 1):
        tr_w = np.asarray(f["train_gidx"], dtype=np.int64)
        va_w = np.asarray(f["inner_val_gidx"], dtype=np.int64)
        te_w = np.asarray(f["outer_test_gidx"], dtype=np.int64)

        tr_w = tr_w[has_gaze[tr_w]]
        va_w = va_w[has_gaze[va_w]]
        te_w = te_w[has_gaze[te_w]]
        if len(tr_w) == 0 or len(te_w) == 0:
            continue

        # Shift unmasked contiguous audio first for this fold's windows
        X_nuis_tr = _nuis_mat(tr_w)
        X_nuis_va = _nuis_mat(va_w) if len(va_w) > 0 else X_nuis_tr
        X_nuis_te = _nuis_mat(te_w)

        X_att_tr = _att_lag_mat(tr_w)
        X_att_va = _att_lag_mat(va_w) if len(va_w) > 0 else X_att_tr
        X_att_te = _att_lag_mat(te_w)

        X_nuis_tr_g = torch.from_numpy(X_nuis_tr).to(device=device, dtype=torch.float32)
        X_nuis_va_g = X_nuis_tr_g if len(va_w) == 0 else torch.from_numpy(X_nuis_va).to(device=device, dtype=torch.float32)
        X_nuis_te_g = torch.from_numpy(X_nuis_te).to(device=device, dtype=torch.float32)
        X_att_tr_g = torch.from_numpy(X_att_tr).to(device=device, dtype=torch.float32)
        X_att_va_g = X_att_tr_g if len(va_w) == 0 else torch.from_numpy(X_att_va).to(device=device, dtype=torch.float32)
        X_att_te_g = torch.from_numpy(X_att_te).to(device=device, dtype=torch.float32)

        # Build speaker lag matrices on te_w only and keep on device
        X_spk_te_g = [
            torch.from_numpy(
                np.hstack([
                    _build_lag_matrix_1d(env[te_w, :, k], lags),
                    _build_lag_matrix_1d(onset[te_w, :, k], lags),
                ])
            ).to(device=device, dtype=torch.float32)
            for k in range(4)
        ]

        for t_name in targets:
            y_sig = ocular_map[t_name]
            t_mask = mask_map[t_name]

            tr_flat_mask = t_mask[tr_w].reshape(-1)
            va_flat_mask = t_mask[va_w].reshape(-1) if len(va_w) > 0 else tr_flat_mask
            te_flat_mask = t_mask[te_w].reshape(-1)

            if int(np.sum(tr_flat_mask)) < 32 or int(np.sum(te_flat_mask)) < 32:
                continue

            use_tr_for_va = int(np.sum(va_flat_mask)) < 32
            tr_m_g = torch.from_numpy(tr_flat_mask).to(device=device)
            va_m_g = tr_m_g if use_tr_for_va else torch.from_numpy(va_flat_mask).to(device=device)
            te_m_g = torch.from_numpy(te_flat_mask).to(device=device)

            y_tr_g = torch.from_numpy(y_sig[tr_w].reshape(-1)[tr_flat_mask]).to(device=device, dtype=torch.float32)
            y_va_g = y_tr_g if use_tr_for_va else torch.from_numpy(y_sig[va_w].reshape(-1)[va_flat_mask]).to(device=device, dtype=torch.float32)
            y_te_g = torch.from_numpy(y_sig[te_w].reshape(-1)[te_flat_mask]).to(device=device, dtype=torch.float32)

            # Standardize target strictly on valid samples of train_gidx
            mu_y = float(y_tr_g.mean().item())
            sd_y = float(y_tr_g.std(unbiased=False).item())
            sd_y = sd_y if sd_y > 1e-8 else 1.0
            y_tr_z_g = (y_tr_g - mu_y) / sd_y
            y_va_z_g = (y_va_g - mu_y) / sd_y
            y_te_z_g = (y_te_g - mu_y) / sd_y
            y_te_z = y_te_z_g.detach().cpu().numpy().astype(np.float64)

            # Standardize acoustic predictors strictly on valid samples of train_gidx
            X_att_tr_m_g = X_att_tr_g[tr_m_g]
            mu_x_g = X_att_tr_m_g.mean(dim=0, keepdim=True)
            sd_x_g = X_att_tr_m_g.std(dim=0, unbiased=False, keepdim=True)
            sd_x_g = torch.where(sd_x_g > 1e-8, sd_x_g, torch.ones_like(sd_x_g))
            X_att_tr_z_g = (X_att_tr_m_g - mu_x_g) / sd_x_g
            X_att_va_z_g = X_att_tr_z_g if use_tr_for_va else (X_att_va_g[va_m_g] - mu_x_g) / sd_x_g
            X_att_te_z_g = (X_att_te_g[te_m_g] - mu_x_g) / sd_x_g

            X_nuis_tr_m_g = X_nuis_tr_g[tr_m_g]
            X_nuis_va_m_g = X_nuis_tr_m_g if use_tr_for_va else X_nuis_va_g[va_m_g]
            X_nuis_te_m_g = X_nuis_te_g[te_m_g]

            # Nuisance-only fit on valid samples (GPU GEMM + solve)
            xtx_n = (X_nuis_tr_m_g.T @ X_nuis_tr_m_g).to(torch.float64)
            xty_n = (X_nuis_tr_m_g.T @ y_tr_z_g).to(torch.float64)
            eye_n = torch.eye(xtx_n.shape[0], device=device, dtype=torch.float64)
            w_nuis_g = torch.linalg.solve(xtx_n + 10.0 * eye_n, xty_n).to(torch.float32)
            pred_nuis_te = (X_nuis_te_m_g @ w_nuis_g).detach().cpu().numpy().astype(np.float64)
            oof_r_nuis[t_name].append(_pearson_r(y_te_z, pred_nuis_te))
            oof_r2_nuis[t_name].append(_r2_score(y_te_z, pred_nuis_te))

            # Full model (nuisance + attended acoustic): compute X.T @ X ONCE on GPU, solve all alphas
            X_tr_full_g = torch.cat([X_nuis_tr_m_g, X_att_tr_z_g], dim=1)
            X_va_full_g = torch.cat([X_nuis_va_m_g, X_att_va_z_g], dim=1)
            X_te_full_g = torch.cat([X_nuis_te_m_g, X_att_te_z_g], dim=1)

            xtx_f = (X_tr_full_g.T @ X_tr_full_g).to(torch.float64)
            xty_f = (X_tr_full_g.T @ y_tr_z_g).to(torch.float64)
            eye_f = torch.eye(xtx_f.shape[0], device=device, dtype=torch.float64)

            best_w_g = None
            best_va_r = -1e9
            y_va_z_np = y_va_z_g.detach().cpu().numpy().astype(np.float64)
            for a in alphas:
                w_cand_g = torch.linalg.solve(xtx_f + float(a) * eye_f, xty_f).to(torch.float32)
                pred_va = (X_va_full_g @ w_cand_g).detach().cpu().numpy().astype(np.float64)
                r_va = _pearson_r(y_va_z_np, pred_va)
                if r_va > best_va_r:
                    best_va_r = r_va
                    best_w_g = w_cand_g

            assert best_w_g is not None
            pred_att_te = (X_te_full_g @ best_w_g).detach().cpu().numpy().astype(np.float64)
            oof_r_att[t_name].append(_pearson_r(y_te_z, pred_att_te))
            oof_r2_att[t_name].append(_r2_score(y_te_z, pred_att_te))

            # Evaluate acoustic-only component against each of the 4 speakers per valid test window
            w_ac_g = best_w_g[n_nuis:]
            nuis_te_all = (X_nuis_te_g @ w_nuis_g).detach().cpu().numpy().astype(np.float64)
            pred_spk_all = [
                (((X_spk_te_g[k] - mu_x_g) / sd_x_g) @ w_ac_g).detach().cpu().numpy().astype(np.float64)
                for k in range(4)
            ]
            for j, wi in enumerate(te_w):
                mw = t_mask[wi]
                if int(np.sum(mw)) < 32:
                    continue
                s0, s1 = j * t_len, (j + 1) * t_len
                nuis_w = nuis_te_all[s0:s1][mw]
                y_res_w = ((y_sig[wi, mw] - mu_y) / sd_y) - nuis_w
                oof_win_resid[t_name][int(wi)] = y_res_w

                att_k = int(y_all[wi])
                for k in range(4):
                    pred_k_w = pred_spk_all[k][s0:s1][mw]
                    oof_win_spk_r[t_name][wi, k] = _pearson_r(y_res_w, pred_k_w)
                    if k == att_k:
                        oof_win_att_pred[t_name][int(wi)] = pred_k_w
                oof_win_att_r[t_name][wi] = oof_win_spk_r[t_name][wi, att_k]
                oof_evaluated[t_name][wi] = True
        logger.info("[%s] TRF fold %d/%d complete (device=%s).", lag_mode, f_i, len(folds), device.type)

    target_results: dict[str, Any] = {}
    raw_pvals: list[float] = []
    target_order = list(targets)

    for t_name in target_order:
        ev = oof_evaluated[t_name]
        ev_idx = np.where(ev)[0]
        n_ev = len(ev_idx)
        r_att_win = oof_win_att_r[t_name][ev]
        r_unatt_win = np.array([
            np.mean([oof_win_spk_r[t_name][wi, k] for k in range(4) if k != y_all[wi]])
            for wi in ev_idx
        ])
        diff_win = r_att_win - r_unatt_win if n_ev > 0 else np.zeros(0, dtype=np.float64)
        trf_4way_acc = float(np.mean(np.argmax(oof_win_spk_r[t_name][ev], axis=1) == y_all[ev])) if n_ev > 0 else 0.25

        obs_diff = float(np.mean(diff_win)) if n_ev > 0 else 0.0
        if n_ev > 0:
            if content_tid is not None:
                ci_groups = np.asarray(content_tid)[ev_idx]
            elif trial_ids is not None:
                ci_groups = np.asarray(trial_ids)[ev_idx]
            else:
                ci_groups = np.arange(n_ev)
            _, ci_lo, ci_hi = _cluster_bootstrap_mean_ci(diff_win, ci_groups, n_boot=1000, seed=seed + 7)
        else:
            ci_lo, ci_hi = 0.0, 0.0

        # Conditional test-set label-association permutation test (conditioned on trained TRF weights):
        # permutes trial labels within each subject's outer-test trials, preserving per-subject
        # speaker counts and assigning the same permuted label to all windows of a trial.
        perm_diffs = np.zeros(n_perm, dtype=np.float64)
        perm_unit = "trial" if trial_ids is not None else "window"
        if n_ev > 0:
            spk_mat = oof_win_spk_r[t_name][ev]
            ev_y = np.asarray(y_all, dtype=np.int64)[ev_idx]
            ev_tids = np.asarray(trial_ids, dtype=np.int64)[ev_idx] if trial_ids is not None else None
            ev_subjs = np.asarray(subjects, dtype=np.int64)[ev_idx] if subjects is not None else None
            for p_i in range(n_perm):
                perm_y = _permute_labels_within_subject_trials(
                    ev_y,
                    rng=rng,
                    trial_ids_ev=ev_tids,
                    subjects_ev=ev_subjs,
                )
                p_att = spk_mat[np.arange(n_ev), perm_y]
                p_unatt = (np.sum(spk_mat, axis=1) - p_att) / 3.0
                perm_diffs[p_i] = float(np.mean(p_att - p_unatt))
            p_val = float((np.sum(perm_diffs >= obs_diff) + 1.0) / (n_perm + 1.0))
        else:
            p_val = 1.0
        raw_pvals.append(p_val)

        # Negative controls on outer-test residuals (operating strictly on valid samples per window)
        ctrl_stats: dict[str, float] = {}
        if n_ev > 0:
            shuf_order = rng.permutation(n_ev)
            rev_rs, circ_rs, shuf_rs = [], [], []
            for j, wi in enumerate(ev_idx):
                res_w = oof_win_resid[t_name][int(wi)]
                pred_w = oof_win_att_pred[t_name][int(wi)]
                rev_rs.append(_pearson_r(res_w[::-1], pred_w))
                circ_rs.append(_pearson_r(np.roll(res_w, shift=len(res_w) // 2), pred_w))
                other_wi = int(ev_idx[shuf_order[j]])
                res_other = oof_win_resid[t_name][other_wi]
                mlen = min(len(res_other), len(pred_w))
                shuf_rs.append(_pearson_r(res_other[:mlen], pred_w[:mlen]) if mlen >= 32 else 0.0)
            ctrl_stats = {
                "time_reversal": float(np.mean(rev_rs)),
                "circular_shift": float(np.mean(circ_rs)),
                "window_shuffle": float(np.mean(shuf_rs)),
            }
        else:
            ctrl_stats = {"time_reversal": 0.0, "circular_shift": 0.0, "window_shuffle": 0.0}

        target_results[t_name] = {
            "n_windows_evaluated": int(n_ev),
            "r_nuisance_mean": float(np.mean(oof_r_nuis[t_name])) if oof_r_nuis[t_name] else 0.0,
            "r_full_att_mean": float(np.mean(oof_r_att[t_name])) if oof_r_att[t_name] else 0.0,
            "delta_r_over_nuisance": float(np.mean(oof_r_att[t_name]) - np.mean(oof_r_nuis[t_name])) if oof_r_att[t_name] else 0.0,
            "delta_r2_over_nuisance": float(np.mean(oof_r2_att[t_name]) - np.mean(oof_r2_nuis[t_name])) if oof_r2_att[t_name] else 0.0,
            "win_r_attended": float(np.mean(r_att_win)) if n_ev > 0 else 0.0,
            "win_r_unattended": float(np.mean(r_unatt_win)) if n_ev > 0 else 0.0,
            "att_minus_unatt_r": obs_diff,
            "att_minus_unatt_ci95": [round(ci_lo, 5), round(ci_hi, 5)],
            "perm_p_value": p_val,
            "perm_unit": perm_unit,
            "n_perm": int(n_perm),
            "trf_4way_acc": trf_4way_acc,
            "negative_controls_trf_r": ctrl_stats,
        }

    fdr_pvals = _bh_fdr(raw_pvals)
    for t_name, p_fdr in zip(target_order, fdr_pvals):
        target_results[t_name]["perm_p_value_fdr"] = p_fdr

    return {
        "lag_mode": lag_mode,
        "lags_sec": [round(float(l / fs), 4) for l in lags],
        "shared_variance_control_note": (
            "Within-window `r_att - mean(r_unatt)` contrasts the attended speech stream "
            "against the 3 co-present unattended speech streams from the same recording and "
            "valid ocular samples, controlling for shared variance across the 4 correlated speech streams."
        ),
        "perm_test_scope": "conditional_test_set_label_association",
        "perm_test_note": (
            "Conditional test-set label-association permutation test (conditioned on fixed "
            "fold-trained TRF weights); permutes trial labels within each subject's outer-test "
            "trials, preserving per-subject speaker counts and trial-level label consistency."
        ),
        "targets": target_results,
    }


def _build_synthetic_trf_data(n_win: int = 80, seed: int = 3803) -> dict[str, Any]:
    """Synthetic dataset with planted ocular-speech tracking on gaze2d_x & L_pupil."""
    rng = np.random.default_rng(seed)
    t_len = int(round(10.0 * TARGET_FS))
    aud = np.abs(rng.normal(0.0, 1.0, size=(n_win, t_len, 4))).astype(np.float32)
    trial_ids = np.arange(n_win, dtype=np.int64) // 5
    content_tid = np.array([f"c_{tid:03d}" for tid in trial_ids])
    y_all = trial_ids % 4
    has_gaze = np.ones(n_win, dtype=bool)
    seq = np.zeros((n_win, t_len, len(CAUSAL_GAZE_CHANNELS)), dtype=np.float32)
    seq[:, :, _CH["gaze2d_valid"]] = 1.0
    seq[:, :, _CH["gaze3d_valid"]] = 1.0
    seq[:, :, _CH["L_pupil_valid"]] = 1.0
    seq[:, :, _CH["R_pupil_valid"]] = 1.0

    # Plant causal speech-tracking response at +125 ms (8 samples) into gaze2d_x and L_pupil
    for i in range(n_win):
        env_i = aud[i, :, y_all[i]]
        delayed = np.zeros(t_len, dtype=np.float64)
        delayed[8:] = env_i[:-8]
        seq[i, :, _CH["gaze2d_x"]] = (0.5 + 0.6 * delayed + rng.normal(0, 0.1, t_len)).astype(np.float32)
        seq[i, :, _CH["L_pupil"]] = (3.5 + 0.5 * delayed + rng.normal(0, 0.1, t_len)).astype(np.float32)
        seq[i, :, _CH["R_pupil"]] = (3.5 + rng.normal(0, 0.2, t_len)).astype(np.float32)

    uniq_trials = np.unique(trial_ids)
    folds = []
    fsz = max(1, len(uniq_trials) // 5)
    for k in range(5):
        te_t = set(uniq_trials[k * fsz:(k + 1) * fsz].tolist())
        rem_t = [int(t) for t in uniq_trials if t not in te_t]
        va_t = set(rem_t[:fsz])
        tr_t = set(rem_t[fsz:])
        folds.append({
            "fold": k,
            "train_gidx": np.where(np.isin(trial_ids, list(tr_t)))[0].tolist(),
            "inner_val_gidx": np.where(np.isin(trial_ids, list(va_t)))[0].tolist(),
            "calibration_gidx": np.where(np.isin(trial_ids, list(va_t)))[0].tolist(),
            "outer_test_gidx": np.where(np.isin(trial_ids, list(te_t)))[0].tolist(),
        })
    return {
        "seq_causal": seq,
        "aud_4spk": aud,
        "y_all": y_all,
        "has_gaze": has_gaze,
        "trial_ids": trial_ids,
        "content_tid": content_tid,
        "subjects": (trial_ids // 4) + 1,
        "folds": folds,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 3.8 Ocular Speech Tracking (TRF)")
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "outputs" / "stage3_8_speech_tracking")
    parser.add_argument("--gaze-cache-npz", type=Path, default=None)
    parser.add_argument("--split-manifest", type=Path, default=None)
    parser.add_argument("--audio-cache-dir", type=Path, default=None)
    parser.add_argument("--n-perm", type=int, default=1000)
    parser.add_argument("--synthetic-smoke", action="store_true")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    if args.synthetic_smoke:
        d = _build_synthetic_trf_data()
        res_causal = run_trf_analysis(
            d["seq_causal"], d["aud_4spk"], d["y_all"], d["has_gaze"], d["folds"],
            lag_mode="causal", n_perm=args.n_perm,
            trial_ids=d["trial_ids"], content_tid=d["content_tid"], subjects=d["subjects"],
        )
        res_noncausal = run_trf_analysis(
            d["seq_causal"], d["aud_4spk"], d["y_all"], d["has_gaze"], d["folds"],
            lag_mode="noncausal_only", n_perm=args.n_perm,
            trial_ids=d["trial_ids"], content_tid=d["content_tid"], subjects=d["subjects"],
        )
        res_sym = run_trf_analysis(
            d["seq_causal"], d["aud_4spk"], d["y_all"], d["has_gaze"], d["folds"],
            lag_mode="symmetric", n_perm=args.n_perm,
            trial_ids=d["trial_ids"], content_tid=d["content_tid"], subjects=d["subjects"],
        )
        out = {
            "causal": res_causal,
            "noncausal_only": res_noncausal,
            "symmetric": res_sym,
            "n_audio_trials_loaded": int(len(d["y_all"]) // 5),
            "n_audio_trials_missing": 0,
        }
        (args.out_dir / "stage3_8_speech_tracking_summary.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
        logger.info("Synthetic TRF smoke complete: gaze2d_x att_minus_unatt=%.4f (p=%.4f)",
                    res_causal["targets"]["gaze2d_x"]["att_minus_unatt_r"],
                    res_causal["targets"]["gaze2d_x"]["perm_p_value"])
        return

    if args.gaze_cache_npz is None or args.split_manifest is None or args.audio_cache_dir is None:
        raise ValueError("--gaze-cache-npz, --split-manifest, and --audio-cache-dir are required")

    with np.load(args.gaze_cache_npz, allow_pickle=True) as gz:
        subjects = gz["subjects"].astype(np.int64)
        content_tid = gz["content_tid"]
        trial_ids = gz["trial_ids"].astype(np.int64)
        seq_causal = gz["seq_causal"]
        y_all = gz["y_all"].astype(np.int64)
        has_gaze = gz["has_gaze"].astype(bool)
        gap_sec_by_channel = {
            k: gz[k]
            for k in ("gaze2d_gap_sec", "gaze3d_gap_sec", "L_pupil_gap_sec", "R_pupil_gap_sec")
            if k in gz.files
        } or None
    manifest = json.loads(args.split_manifest.read_text(encoding="utf-8"))
    n_win = len(subjects)
    t_len = seq_causal.shape[1]
    aud_4spk = np.zeros((n_win, t_len, 4), dtype=np.float32)

    n_trials_expected = n_win // 5
    n_loaded = 0
    n_missing = 0
    for i in range(0, n_win, 5):
        sid = f"S{int(subjects[i]):02d}"
        tid = str(content_tid[i])
        npz_p = args.audio_cache_dir / f"{sid}_{tid}.npz"
        if npz_p.exists():
            with np.load(npz_p, allow_pickle=False) as az:
                for k in range(4):
                    aud_4spk[i:i + 5, :, k] = np.mean(az[f"aud_w_{k}"], axis=-1, dtype=np.float32)
            n_loaded += 1
        else:
            n_missing += 1

    if n_loaded == 0:
        raise FileNotFoundError(f"Loaded 0 audio cache files from {args.audio_cache_dir} (expected {n_trials_expected})")
    if n_loaded < 0.95 * n_trials_expected:
        raise RuntimeError(
            f"Loaded only {n_loaded}/{n_trials_expected} audio cache trials from {args.audio_cache_dir} "
            f"(< 95% completeness threshold; missing={n_missing})."
        )

    res_causal = run_trf_analysis(
        seq_causal, aud_4spk, y_all, has_gaze, manifest["folds"],
        lag_mode="causal", n_perm=args.n_perm,
        trial_ids=trial_ids, content_tid=content_tid, subjects=subjects,
        gap_sec_by_channel=gap_sec_by_channel,
    )
    res_noncausal = run_trf_analysis(
        seq_causal, aud_4spk, y_all, has_gaze, manifest["folds"],
        lag_mode="noncausal_only", n_perm=args.n_perm,
        trial_ids=trial_ids, content_tid=content_tid, subjects=subjects,
        gap_sec_by_channel=gap_sec_by_channel,
    )
    res_sym = run_trf_analysis(
        seq_causal, aud_4spk, y_all, has_gaze, manifest["folds"],
        lag_mode="symmetric", n_perm=args.n_perm,
        trial_ids=trial_ids, content_tid=content_tid, subjects=subjects,
        gap_sec_by_channel=gap_sec_by_channel,
    )
    out = {
        "causal": res_causal,
        "noncausal_only": res_noncausal,
        "symmetric": res_sym,
        "n_audio_trials_loaded": int(n_loaded),
        "n_audio_trials_missing": int(n_missing),
    }
    (args.out_dir / "stage3_8_speech_tracking_summary.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    logger.info("Ocular speech tracking complete (%d/%d audio trials). Saved to %s", n_loaded, n_trials_expected, args.out_dir)


if __name__ == "__main__":
    main()
