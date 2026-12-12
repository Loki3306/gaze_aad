"""Stage 3.1A: Temporal, Motion, and EEG-Quality Reliability-Gated Fusion.

Strictly nested, zero-leakage experiment using the frozen `H1b-Causal v2` EEG logits
(`h1b_causal_v2_fold_{f:02d}_logits.npz`) and post-fix (`14880a4`) causal IMU features
(`imu_stage1_features.npz`).

Compares five reliability-gated fusion strategies inside each outer fold `f = 0..4`:
  - `inner_tr(f)` (64 content items): trains the base causal IMU classifier.
  - `calibration(f)` (16 held-out content items): fits temperature scaling (`tau_e`, `tau_i`)
    and every gate's parameters by minimizing multiclass NLL (+ L2 regularization).
  - `outer_test(f)` (20 content items): evaluated exactly once per fold.

Models compared:
  - `A_Static_Cal`: calibrated static additive fusion `Z = w_e * z_e + w_i * z_i`
  - `B_MonoTime`: learnable monotonic time schedule `alpha_imu(t) = sigmoid(a - b * t_norm)`, `b >= 0`
  - `B_UnconstrTime`: ablation without `b >= 0` constraint
  - `C_MotionOrient`: gate driven by causal IMU motion & relative orientation features
  - `D_ConfOnly`: gate driven by branch confidence/uncertainty + agreement only
  - `D_EEGQualOnly`: gate driven by causal EEG signal quality indicators only (when cached)
  - `D_QualAndConf`: gate driven by causal EEG signal quality + branch confidence
  - `E_Combined_Full`: gate driven by time + motion/orientation + EEG quality + branch confidence

Scientific diagnostic included:
  - Direct test of whether head movement predicts degraded causal EEG signal quality
    (amplitude excursions, LF drift, HF muscle/cable power, slew rate, clipping fraction)
    and/or worse EEG decoding accuracy / higher CE — both raw and after controlling for
    window position (`pos 0..4`).
"""
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
import sys
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data.hf_streaming import get_default_cache_dir  # noqa: E402
from src.preprocessing.imu_preprocessing import IMU_FEATURE_NAMES  # noqa: E402

# Silence verbose HuggingFace / httpx HEAD logs
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
for _noisy in ("httpx", "httpcore", "urllib3", "huggingface_hub"):
    logging.getLogger(_noisy).setLevel(logging.WARNING)
logger = logging.getLogger("stage3_1a_reliability")

EEG_QUALITY_FEATURE_NAMES: list[str] = [
    "eeg_max_abs",
    "eeg_p99_abs",
    "eeg_ch_std_mean",
    "eeg_ch_std_iqr",
    "eeg_lf_ratio",
    "eeg_hf_ratio",
    "eeg_diff_std",
    "eeg_clip_frac",
]

MOTION_ORIENT_GATE_FEATURES: list[str] = [
    "non_stat",
    "abs_gy_corr_mean",
    "g_corr_mag_p95",
    "acc_dyn_p95",
    "turn_frac_15dps",
    "delta_yaw_abs_deg",
    "yaw_from_t0_abs_deg",
]

MOTION_CORR_IMU_COLS: list[str] = [
    "stationary_frac",
    "g_corr_mag_mean",
    "g_corr_mag_p95",
    "abs_gy_corr_mean",
    "acc_dyn_mean",
    "acc_dyn_p95",
    "turn_frac_15dps",
]


def _softmax(x: np.ndarray) -> np.ndarray:
    z = x - np.max(x, axis=-1, keepdims=True)
    ez = np.exp(z)
    return ez / np.sum(ez, axis=-1, keepdims=True)


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -12.0, 12.0)))


def _slots_to_canonical_batch(slot_logits: np.ndarray, spk_of_slot: np.ndarray) -> np.ndarray:
    n = slot_logits.shape[0]
    canon = np.empty_like(slot_logits, dtype=np.float64)
    canon[np.arange(n)[:, None], spk_of_slot] = slot_logits
    return canon


def _cluster_bootstrap_mean(
    vals: np.ndarray,
    groups: np.ndarray,
    n_boot: int = 2000,
    seed: int = 42,
) -> tuple[float, float, float]:
    if len(vals) == 0:
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(int(seed))
    ug = np.unique(groups)
    if len(ug) < 2:
        m = float(np.mean(vals))
        return m, m, m
    g_map = {g: np.where(groups == g)[0] for g in ug}
    g_sums = np.array([float(np.sum(vals[g_map[g]])) for g in ug], dtype=np.float64)
    g_cnts = np.array([float(len(g_map[g])) for g in ug], dtype=np.float64)
    obs = float(np.sum(g_sums) / np.sum(g_cnts))
    boots = np.empty(n_boot, dtype=np.float64)
    n_g = len(ug)
    for b in range(n_boot):
        idx = rng.integers(0, n_g, size=n_g)
        denom = float(np.sum(g_cnts[idx]))
        boots[b] = float(np.sum(g_sums[idx]) / max(denom, 1.0))
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return obs, float(lo), float(hi)


def compute_eeg_window_quality_features(eeg_w: np.ndarray, fs_hz: float = 64.0) -> np.ndarray:
    """Compute 8 strictly causal per-window EEG signal quality features from `(N_w, T, C)`.

    Features (all computable from the current 10 s window alone):
      0. `eeg_max_abs`: max |x| excursion across all channels & samples
      1. `eeg_p99_abs`: 99th percentile |x| excursion
      2. `eeg_ch_std_mean`: mean per-channel std
      3. `eeg_ch_std_iqr`: IQR (p75 - p25) of per-channel std (bad-channel dispersion)
      4. `eeg_lf_ratio`: power in [0.5, 4.0) Hz / total power in [0.5, 30.0] Hz (slow drift/pop)
      5. `eeg_hf_ratio`: power in [16.0, 30.0] Hz / total power in [0.5, 30.0] Hz (EMG/cable noise)
      6. `eeg_diff_std`: RMS of first temporal difference (slew rate / spikes)
      7. `eeg_clip_frac`: fraction of samples with |x| > 3.5 (artifact excursions)
    """
    x = np.asarray(eeg_w, dtype=np.float64)
    if x.ndim == 2:
        x = x[None, ...]
    n_w, n_t, _ = x.shape
    freqs = np.fft.rfftfreq(n_t, d=1.0 / float(fs_hz))
    m_tot = (freqs >= 0.5) & (freqs <= 30.0)
    m_lf = (freqs >= 0.5) & (freqs < 4.0)
    m_hf = (freqs >= 16.0) & (freqs <= 30.0)
    win = np.hanning(n_t)[None, :, None]

    out = np.zeros((n_w, len(EEG_QUALITY_FEATURE_NAMES)), dtype=np.float64)
    abs_x = np.abs(x)
    flat_abs = abs_x.reshape(n_w, -1)
    ch_std = np.std(x, axis=1)  # (N_w, C)

    # Spectral power ratios on Hann-windowed signal
    xw = (x - np.mean(x, axis=1, keepdims=True)) * win
    psd = np.abs(np.fft.rfft(xw, axis=1)) ** 2  # (N_w, F, C)
    psd_mean = np.mean(psd, axis=2)  # (N_w, F)
    p_tot = np.maximum(np.sum(psd_mean[:, m_tot], axis=1), 1e-12)
    p_lf = np.sum(psd_mean[:, m_lf], axis=1)
    p_hf = np.sum(psd_mean[:, m_hf], axis=1)

    dx = np.diff(x, axis=1)
    out[:, 0] = np.max(flat_abs, axis=1)
    out[:, 1] = np.percentile(flat_abs, 99.0, axis=1)
    out[:, 2] = np.mean(ch_std, axis=1)
    out[:, 3] = np.percentile(ch_std, 75.0, axis=1) - np.percentile(ch_std, 25.0, axis=1)
    out[:, 4] = p_lf / p_tot
    out[:, 5] = p_hf / p_tot
    out[:, 6] = np.sqrt(np.mean(dx * dx, axis=(1, 2)))
    out[:, 7] = np.mean(flat_abs > 3.5, axis=1)
    return out


def _auto_find_causal_eeg_cache_dir(cache_dir: Path, explicit_dir: str | None) -> Path | None:
    if explicit_dir:
        p = Path(explicit_dir)
        return p if p.exists() else None
    # Prefer legacy-aligned causal_b2 cache (matches frozen H1b-Causal v2)
    cands = sorted(cache_dir.glob("preprocessed_64hz_causal_b2_*legacy*"))
    if cands:
        return cands[-1]
    # Also check one level deeper (common on Kaggle dataset mounts)
    cands = sorted(cache_dir.glob("*/preprocessed_64hz_causal_b2_*legacy*"))
    if cands:
        return cands[-1]
    return None


def _extract_or_load_eeg_quality_features(
    *,
    subjects: np.ndarray,
    trial_names: np.ndarray,
    win_pos: np.ndarray,
    eeg_cache_dir: Path | None,
    out_dir: Path,
) -> tuple[np.ndarray, np.ndarray]:
    """Return `(Q_eeg, valid_eq)` aligned to the 8,000 windows."""
    n = len(subjects)
    cache_p = out_dir / "stage3_1a_eeg_quality_features.npz"
    if cache_p.exists():
        z = np.load(cache_p, allow_pickle=True)
        q = z["Q_eeg"].astype(np.float64)
        v = z["valid_eq"].astype(bool)
        if q.shape == (n, len(EEG_QUALITY_FEATURE_NAMES)) and len(v) == n:
            logger.info("Loaded cached EEG quality features (%d/%d valid) from %s", int(v.sum()), n, cache_p)
            return q, v

    Q = np.zeros((n, len(EEG_QUALITY_FEATURE_NAMES)), dtype=np.float64)
    valid_eq = np.zeros(n, dtype=bool)
    if eeg_cache_dir is None or not eeg_cache_dir.exists():
        logger.warning("Causal EEG cache dir not found; EEG-quality features unavailable.")
        return Q, valid_eq

    # Group window indices by (subject, trial_name) to read each .npz once
    pair_to_idx: dict[tuple[str, str], list[tuple[int, int]]] = {}
    for i in range(n):
        sid = f"S{int(subjects[i]):02d}"
        tid = str(trial_names[i])
        pair_to_idx.setdefault((sid, tid), []).append((i, int(win_pos[i])))

    n_trials_loaded = 0
    for (sid, tid), entries in pair_to_idx.items():
        fp = eeg_cache_dir / f"{sid}_{tid}.npz"
        if not fp.exists():
            continue
        try:
            with np.load(fp, allow_pickle=True) as z:
                if "eeg_w" not in z:
                    continue
                eeg_w = z["eeg_w"]
        except Exception:
            continue
        feats = compute_eeg_window_quality_features(eeg_w, fs_hz=64.0)
        for win_i, pos_i in entries:
            if 0 <= pos_i < len(feats):
                row = feats[pos_i]
                if np.all(np.isfinite(row)):
                    Q[win_i] = row
                    valid_eq[win_i] = True
        n_trials_loaded += 1

    if np.any(valid_eq):
        np.savez_compressed(cache_p, Q_eeg=Q.astype(np.float32), valid_eq=valid_eq, feature_names=np.array(EEG_QUALITY_FEATURE_NAMES))
    logger.info(
        "Extracted causal EEG quality features from %s: %d/%d trials, %d/%d valid windows",
        eeg_cache_dir, n_trials_loaded, len(pair_to_idx), int(valid_eq.sum()), n,
    )
    return Q, valid_eq


def _load_frozen_eeg_folds_with_calibration(eeg_logits_dir: Path, n_total: int) -> dict[str, Any]:
    eeg_outer = np.zeros((n_total, 4), dtype=np.float64)
    y_outer = np.full(n_total, -1, dtype=np.int64)
    fold_of_win = np.full(n_total, -1, dtype=np.int64)
    seen_outer = np.zeros(n_total, dtype=bool)
    cal_by_fold: dict[int, dict[str, np.ndarray]] = {}

    for fnum in range(5):
        cands = sorted(eeg_logits_dir.glob(f"*fold_{fnum:02d}_logits.npz"))
        if not cands:
            raise FileNotFoundError(f"Missing fold_{fnum:02d}_logits.npz in {eeg_logits_dir}")
        z = np.load(cands[0], allow_pickle=True)
        splits = z["split"].astype(str)
        for sp_name in ("calibration", "outer_test"):
            m = splits == sp_name
            if not np.any(m):
                raise RuntimeError(f"Split '{sp_name}' missing in {cands[0]}")
            g_idx = z["window_index"][m].astype(np.int64)
            perm = z["spk_of_slot"][m].astype(np.int64)
            true_slot = z["true_slot"][m].astype(np.int64)
            canon_lg = _slots_to_canonical_batch(z["logits"][m].astype(np.float64), perm)
            true_spk = perm[np.arange(len(true_slot)), true_slot]
            if sp_name == "outer_test":
                eeg_outer[g_idx] = canon_lg
                y_outer[g_idx] = true_spk
                fold_of_win[g_idx] = fnum
                seen_outer[g_idx] = True
            else:
                cal_by_fold[fnum] = {
                    "gidx": g_idx,
                    "eeg_canon_logits": canon_lg,
                    "y_spk": true_spk,
                    "content_tid": z["content_tid"][m].astype(str),
                }
    if not np.all(seen_outer):
        raise RuntimeError(f"Incomplete outer_test coverage: {int(seen_outer.sum())}/{n_total}")
    return {
        "eeg_outer": eeg_outer,
        "y_outer": y_outer,
        "fold_of_win": fold_of_win,
        "cal_by_fold": cal_by_fold,
    }


def _fit_temperature_1d(logits: np.ndarray, y: np.ndarray) -> float:
    def _nll(u: np.ndarray) -> float:
        tau = float(np.exp(np.clip(u[0], -5.0, 5.0)))
        z = tau * logits
        z = z - np.max(z, axis=1, keepdims=True)
        lp = z - np.log(np.sum(np.exp(z), axis=1, keepdims=True))
        return -float(np.mean(lp[np.arange(len(y)), y]))

    res = minimize(_nll, np.array([0.0], dtype=np.float64), method="L-BFGS-B")
    return float(np.exp(np.clip(res.x[0], -5.0, 5.0)))


def _fit_static_two_branch_weights(eeg_lg: np.ndarray, imu_lg: np.ndarray, y: np.ndarray, l2: float = 1e-3) -> tuple[float, float]:
    def _nll(params: np.ndarray) -> float:
        we, wi = float(params[0]), float(params[1])
        z = we * eeg_lg + wi * imu_lg
        z = z - np.max(z, axis=1, keepdims=True)
        lp = z - np.log(np.sum(np.exp(z), axis=1, keepdims=True))
        return -float(np.mean(lp[np.arange(len(y)), y])) + l2 * (we * we + wi * wi)

    res = minimize(_nll, np.array([1.0, 0.5], dtype=np.float64), bounds=[(0.0, 10.0), (0.0, 10.0)], method="L-BFGS-B")
    return float(res.x[0]), float(res.x[1])


def _fit_monotonic_time_gate(
    z_eeg_cal: np.ndarray,
    z_imu_cal: np.ndarray,
    t_norm_cal: np.ndarray,
    y_cal: np.ndarray,
    *,
    monotonic: bool = True,
    l2_b: float = 0.0,
) -> dict[str, float]:
    """Fit `Z = z_e + scale * sigmoid(a - b * t_norm) * z_i` on calibration split.

    When `monotonic=True`, `b >= 0` enforces a smoothly non-increasing IMU weight over trial time.
    """
    b_bounds = (0.0, 10.0) if monotonic else (-10.0, 10.0)

    def _loss(params: np.ndarray) -> float:
        a, b, log_scale = float(params[0]), float(params[1]), float(params[2])
        scale = float(np.exp(np.clip(log_scale, -4.0, 2.5)))
        alpha = _sigmoid(a - b * t_norm_cal)
        z = z_eeg_cal + (scale * alpha)[:, None] * z_imu_cal
        z = z - np.max(z, axis=1, keepdims=True)
        lp = z - np.log(np.sum(np.exp(z), axis=1, keepdims=True))
        return -float(np.mean(lp[np.arange(len(y_cal)), y_cal])) + l2_b * (b * b) + 0.005 * (log_scale * log_scale)

    init = np.array([0.0, 0.5, 0.0], dtype=np.float64)
    bounds = [(-6.0, 6.0), b_bounds, (-4.0, 2.5)]
    res = minimize(_loss, init, method="L-BFGS-B", bounds=bounds)
    a, b, log_scale = float(res.x[0]), float(res.x[1]), float(res.x[2])
    return {"a": a, "b": b, "scale": float(np.exp(np.clip(log_scale, -4.0, 2.5)))}


def _apply_monotonic_time_gate(
    z_eeg: np.ndarray,
    z_imu: np.ndarray,
    t_norm: np.ndarray,
    params: dict[str, float],
) -> tuple[np.ndarray, np.ndarray]:
    alpha = _sigmoid(params["a"] - params["b"] * t_norm)
    eff_w = params["scale"] * alpha
    return z_eeg + eff_w[:, None] * z_imu, eff_w


def _fit_feature_gate(
    z_eeg_cal: np.ndarray,
    z_imu_cal: np.ndarray,
    feats_cal: np.ndarray,
    y_cal: np.ndarray,
    *,
    l2: float = 0.05,
) -> dict[str, Any]:
    """Fit `Z = z_e + scale * sigmoid(theta0 + feats_std @ theta1) * z_i` on calibration split."""
    f_mean = feats_cal.mean(axis=0)
    f_std = np.maximum(feats_cal.std(axis=0), 1e-6)
    X = (feats_cal - f_mean) / f_std
    d = X.shape[1]

    def _loss(params: np.ndarray) -> float:
        t0 = float(params[0])
        t1 = params[1 : 1 + d]
        log_scale = float(params[1 + d])
        scale = float(np.exp(np.clip(log_scale, -4.0, 2.5)))
        alpha = _sigmoid(t0 + X @ t1)
        z = z_eeg_cal + (scale * alpha)[:, None] * z_imu_cal
        z = z - np.max(z, axis=1, keepdims=True)
        lp = z - np.log(np.sum(np.exp(z), axis=1, keepdims=True))
        nll = -float(np.mean(lp[np.arange(len(y_cal)), y_cal]))
        reg = l2 * float(np.sum(t1 * t1)) + 0.005 * (log_scale * log_scale)
        return nll + reg

    init = np.zeros(d + 2, dtype=np.float64)
    res = minimize(_loss, init, method="L-BFGS-B")
    return {
        "t0": float(res.x[0]),
        "t1": res.x[1 : 1 + d].copy(),
        "f_mean": f_mean,
        "f_std": f_std,
        "scale": float(np.exp(np.clip(res.x[1 + d], -4.0, 2.5))),
    }


def _apply_feature_gate(
    z_eeg: np.ndarray,
    z_imu: np.ndarray,
    feats: np.ndarray,
    state: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray]:
    X = (feats - state["f_mean"]) / state["f_std"]
    alpha = _sigmoid(state["t0"] + X @ state["t1"])
    eff_w = state["scale"] * alpha
    return z_eeg + eff_w[:, None] * z_imu, eff_w


def _build_motion_orient_matrix(X_imu: np.ndarray, name_to_idx: dict[str, int]) -> np.ndarray:
    cols = [
        1.0 - np.clip(X_imu[:, name_to_idx["stationary_frac"]], 0.0, 1.0),
        X_imu[:, name_to_idx["abs_gy_corr_mean"]],
        X_imu[:, name_to_idx["g_corr_mag_p95"]],
        X_imu[:, name_to_idx["acc_dyn_p95"]],
        X_imu[:, name_to_idx["turn_frac_15dps"]],
        X_imu[:, name_to_idx["delta_yaw_abs_deg"]],
        np.abs(X_imu[:, name_to_idx["yaw_from_t0_mean_deg"]]),
    ]
    return np.column_stack(cols).astype(np.float64)


def _build_confidence_matrix(probs_eeg: np.ndarray, probs_imu: np.ndarray) -> np.ndarray:
    pe = np.clip(probs_eeg, 1e-12, 1.0)
    pi = np.clip(probs_imu, 1e-12, 1.0)
    eeg_ent = -np.sum(pe * np.log2(pe), axis=1) / 2.0
    imu_ent = -np.sum(pi * np.log2(pi), axis=1) / 2.0
    se = np.sort(pe, axis=1)
    si = np.sort(pi, axis=1)
    eeg_margin = se[:, -1] - se[:, -2]
    imu_margin = si[:, -1] - si[:, -2]
    agree = (np.argmax(pe, axis=1) == np.argmax(pi, axis=1)).astype(np.float64)
    return np.column_stack([eeg_ent, eeg_margin, imu_ent, imu_margin, agree]).astype(np.float64)


CONF_FEATURE_NAMES: list[str] = ["eeg_ent", "eeg_margin", "imu_ent", "imu_margin", "agree"]


def run_stage3_1a_nested_suite(
    *,
    eeg_outer: np.ndarray,
    y_outer: np.ndarray,
    fold_of_win: np.ndarray,
    cal_by_fold: dict[int, dict[str, np.ndarray]],
    X_imu: np.ndarray,
    valid_imu: np.ndarray,
    Q_eeg: np.ndarray,
    valid_eq: np.ndarray,
    content_tid: np.ndarray,
    win_pos: np.ndarray,
    C_imu: float = 0.1,
    l2_gate: float = 0.05,
    seed: int = 42,
) -> dict[str, Any]:
    """Run all Stage 3.1A reliability-gate models under strict nested content-disjoint folds."""
    n = len(y_outer)
    name_to_idx = {k: i for i, k in enumerate(IMU_FEATURE_NAMES)}
    F_motion = _build_motion_orient_matrix(X_imu, name_to_idx)
    t_norm = win_pos.astype(np.float64) / 4.0  # {0.0, 0.25, 0.50, 0.75, 1.0}
    has_eq_any = bool(np.sum(valid_eq) >= int(0.8 * n))

    model_names = [
        "A_Static_Cal",
        "B_MonoTime",
        "B_UnconstrTime",
        "C_MotionOrient",
        "D_ConfOnly",
    ]
    if has_eq_any:
        model_names.extend(["D_EEGQualOnly", "D_QualAndConf", "E_Combined_Full"])
    else:
        model_names.append("E_Combined_NoEEGQual")

    probs_by_model: dict[str, np.ndarray] = {}
    weights_by_model: dict[str, np.ndarray] = {}
    probs_eeg_cal = np.zeros((n, 4), dtype=np.float64)
    probs_imu_cal = np.full((n, 4), 0.25, dtype=np.float64)
    for mn in model_names:
        probs_by_model[mn] = np.zeros((n, 4), dtype=np.float64)
        weights_by_model[mn] = np.zeros(n, dtype=np.float64)

    fold_diags: list[dict[str, Any]] = []
    time_gate_slopes_by_fold: list[dict[str, float]] = []

    for fnum in range(5):
        te_mask = fold_of_win == fnum
        cal_info = cal_by_fold[fnum]
        cal_gidx = cal_info["gidx"]
        cal_mask = np.zeros(n, dtype=bool)
        cal_mask[cal_gidx] = True
        itr_mask = (~te_mask) & (~cal_mask)

        # Hard zero-leakage partition checks
        assert not np.any(itr_mask & cal_mask)
        assert not np.any(itr_mask & te_mask)
        assert not np.any(cal_mask & te_mask)
        itr_t = set(content_tid[itr_mask].tolist())
        cal_t = set(content_tid[cal_mask].tolist())
        te_t = set(content_tid[te_mask].tolist())
        assert not (itr_t & cal_t)
        assert not (itr_t & te_t)
        assert not (cal_t & te_t)
        assert np.array_equal(y_outer[cal_gidx], cal_info["y_spk"])

        # 1. Fit base IMU classifier strictly on inner_tr (64 content items)
        itr_v = itr_mask & valid_imu
        sc_itr = StandardScaler().fit(X_imu[itr_v])
        clf_itr = LogisticRegression(C=C_imu, max_iter=2000, random_state=seed).fit(
            sc_itr.transform(X_imu[itr_v]), y_outer[itr_v]
        )

        # 2. Calibration split: temperature scale both branches
        cal_eeg_lg = cal_info["eeg_canon_logits"]
        cal_y = cal_info["y_spk"]
        cal_valid = valid_imu[cal_gidx] & (valid_eq[cal_gidx] if has_eq_any else True)
        cg_v = cal_gidx[cal_valid]
        y_cv = cal_y[cal_valid]

        tau_eeg = _fit_temperature_1d(cal_eeg_lg, cal_y)
        cal_imu_raw_v = clf_itr.decision_function(sc_itr.transform(X_imu[cg_v]))
        tau_imu = _fit_temperature_1d(cal_imu_raw_v, y_cv)

        ze_cv = tau_eeg * cal_eeg_lg[cal_valid]
        zi_cv = tau_imu * cal_imu_raw_v
        pe_cv = _softmax(ze_cv)
        pi_cv = _softmax(zi_cv)

        # Fit A: Static calibrated fusion
        we, wi = _fit_static_two_branch_weights(cal_eeg_lg[cal_valid], cal_imu_raw_v, y_cv)

        # Fit B: Monotonic & unconstrained time gates
        g_mono = _fit_monotonic_time_gate(ze_cv, zi_cv, t_norm[cg_v], y_cv, monotonic=True)
        g_uncon = _fit_monotonic_time_gate(ze_cv, zi_cv, t_norm[cg_v], y_cv, monotonic=False)

        # Fit C: Motion & orientation gate
        g_mot = _fit_feature_gate(ze_cv, zi_cv, F_motion[cg_v], y_cv, l2=l2_gate)

        # Fit D_ConfOnly: Branch confidence + agreement
        F_conf_cv = _build_confidence_matrix(pe_cv, pi_cv)
        g_conf = _fit_feature_gate(ze_cv, zi_cv, F_conf_cv, y_cv, l2=l2_gate)

        # Fit D_EEGQual / D_QualAndConf / E_Combined
        if has_eq_any:
            g_eq = _fit_feature_gate(ze_cv, zi_cv, Q_eeg[cg_v], y_cv, l2=l2_gate)
            F_qc_cv = np.column_stack([Q_eeg[cg_v], F_conf_cv])
            g_qc = _fit_feature_gate(ze_cv, zi_cv, F_qc_cv, y_cv, l2=l2_gate)
            F_comb_cv = np.column_stack([t_norm[cg_v], F_motion[cg_v], Q_eeg[cg_v], F_conf_cv])
            g_comb = _fit_feature_gate(ze_cv, zi_cv, F_comb_cv, y_cv, l2=l2_gate)
        else:
            F_comb_cv = np.column_stack([t_norm[cg_v], F_motion[cg_v], F_conf_cv])
            g_comb = _fit_feature_gate(ze_cv, zi_cv, F_comb_cv, y_cv, l2=l2_gate)

        # 3. Evaluate strictly once on outer_test
        ze_te = tau_eeg * eeg_outer[te_mask]
        pe_te = _softmax(ze_te)
        probs_eeg_cal[te_mask] = pe_te
        for mn in model_names:
            probs_by_model[mn][te_mask] = pe_te  # Exact calibrated EEG-only fallback

        te_v = te_mask & valid_imu & (valid_eq if has_eq_any else True)
        if np.any(te_v):
            imu_te_raw = clf_itr.decision_function(sc_itr.transform(X_imu[te_v]))
            zi_te_v = tau_imu * imu_te_raw
            ze_te_v = tau_eeg * eeg_outer[te_v]
            pe_te_v = _softmax(ze_te_v)
            pi_te_v = _softmax(zi_te_v)
            probs_imu_cal[te_v] = pi_te_v

            # A
            probs_by_model["A_Static_Cal"][te_v] = _softmax(we * eeg_outer[te_v] + wi * imu_te_raw)
            weights_by_model["A_Static_Cal"][te_v] = float(wi / max(we, 1e-6))

            # B
            zm, wm = _apply_monotonic_time_gate(ze_te_v, zi_te_v, t_norm[te_v], g_mono)
            probs_by_model["B_MonoTime"][te_v] = _softmax(zm)
            weights_by_model["B_MonoTime"][te_v] = wm

            zu, wu = _apply_monotonic_time_gate(ze_te_v, zi_te_v, t_norm[te_v], g_uncon)
            probs_by_model["B_UnconstrTime"][te_v] = _softmax(zu)
            weights_by_model["B_UnconstrTime"][te_v] = wu

            # C
            zc, wc = _apply_feature_gate(ze_te_v, zi_te_v, F_motion[te_v], g_mot)
            probs_by_model["C_MotionOrient"][te_v] = _softmax(zc)
            weights_by_model["C_MotionOrient"][te_v] = wc

            # D_ConfOnly
            F_conf_te = _build_confidence_matrix(pe_te_v, pi_te_v)
            zd, wd = _apply_feature_gate(ze_te_v, zi_te_v, F_conf_te, g_conf)
            probs_by_model["D_ConfOnly"][te_v] = _softmax(zd)
            weights_by_model["D_ConfOnly"][te_v] = wd

            if has_eq_any:
                zeq, weq = _apply_feature_gate(ze_te_v, zi_te_v, Q_eeg[te_v], g_eq)
                probs_by_model["D_EEGQualOnly"][te_v] = _softmax(zeq)
                weights_by_model["D_EEGQualOnly"][te_v] = weq

                F_qc_te = np.column_stack([Q_eeg[te_v], F_conf_te])
                zqc, wqc = _apply_feature_gate(ze_te_v, zi_te_v, F_qc_te, g_qc)
                probs_by_model["D_QualAndConf"][te_v] = _softmax(zqc)
                weights_by_model["D_QualAndConf"][te_v] = wqc

                F_comb_te = np.column_stack([t_norm[te_v], F_motion[te_v], Q_eeg[te_v], F_conf_te])
                zcb, wcb = _apply_feature_gate(ze_te_v, zi_te_v, F_comb_te, g_comb)
                probs_by_model["E_Combined_Full"][te_v] = _softmax(zcb)
                weights_by_model["E_Combined_Full"][te_v] = wcb
            else:
                F_comb_te = np.column_stack([t_norm[te_v], F_motion[te_v], F_conf_te])
                zcb, wcb = _apply_feature_gate(ze_te_v, zi_te_v, F_comb_te, g_comb)
                probs_by_model["E_Combined_NoEEGQual"][te_v] = _softmax(zcb)
                weights_by_model["E_Combined_NoEEGQual"][te_v] = wcb

        time_gate_slopes_by_fold.append({
            "fold": fnum,
            "mono_a": round(g_mono["a"], 4),
            "mono_b": round(g_mono["b"], 4),
            "mono_scale": round(g_mono["scale"], 4),
            "uncon_a": round(g_uncon["a"], 4),
            "uncon_b": round(g_uncon["b"], 4),
            "uncon_scale": round(g_uncon["scale"], 4),
        })
        fold_diags.append({
            "fold": fnum,
            "tau_eeg": round(tau_eeg, 4),
            "tau_imu": round(tau_imu, 4),
            "static_w_eeg": round(we, 4),
            "static_w_imu": round(wi, 4),
            "mono_alpha_pos0": round(float(g_mono["scale"] * _sigmoid(np.array([g_mono["a"]]))[0]), 4),
            "mono_alpha_pos4": round(float(g_mono["scale"] * _sigmoid(np.array([g_mono["a"] - g_mono["b"]]))[0]), 4),
            "combined_t1": [round(float(x), 4) for x in g_comb["t1"]],
        })

    return {
        "has_eeg_quality": has_eq_any,
        "model_names": model_names,
        "probs_eeg_cal": probs_eeg_cal,
        "probs_imu_cal": probs_imu_cal,
        "probs_by_model": probs_by_model,
        "weights_by_model": weights_by_model,
        "fold_diags": fold_diags,
        "time_gate_slopes": time_gate_slopes_by_fold,
    }


def _evaluate_model_metrics(
    *,
    probs: np.ndarray,
    probs_eeg: np.ndarray,
    probs_static: np.ndarray,
    y: np.ndarray,
    valid_mask: np.ndarray,
    content_tid: np.ndarray,
    subjects: np.ndarray,
    trial_ids: np.ndarray,
    win_pos: np.ndarray,
    weights: np.ndarray | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    m = valid_mask
    ym = y[m]
    gm = content_tid[m]
    pm = np.clip(probs[m], 1e-12, 1.0)
    pe = np.clip(probs_eeg[m], 1e-12, 1.0)
    ps = np.clip(probs_static[m], 1e-12, 1.0)
    idx_ar = np.arange(len(ym))

    ok_m = (np.argmax(pm, axis=1) == ym).astype(np.float64)
    ok_e = (np.argmax(pe, axis=1) == ym).astype(np.float64)
    ok_s = (np.argmax(ps, axis=1) == ym).astype(np.float64)

    ce_m = -np.log2(pm[idx_ar, ym])
    ce_e = -np.log2(pe[idx_ar, ym])
    ce_s = -np.log2(ps[idx_ar, ym])

    # Multiclass Brier score
    oh = np.zeros_like(pm)
    oh[idx_ar, ym] = 1.0
    brier_m = np.sum((pm - oh) ** 2, axis=1)

    dl_vs_eeg = ce_e - ce_m
    dl_vs_static = ce_s - ce_m
    dacc_vs_eeg = ok_m - ok_e
    dacc_vs_static = ok_m - ok_s

    _, dl_e_lo, dl_e_hi = _cluster_bootstrap_mean(dl_vs_eeg, gm, seed=seed)
    _, dl_s_lo, dl_s_hi = _cluster_bootstrap_mean(dl_vs_static, gm, seed=seed)
    _, da_e_lo, da_e_hi = _cluster_bootstrap_mean(dacc_vs_eeg, gm, seed=seed)
    _, da_s_lo, da_s_hi = _cluster_bootstrap_mean(dacc_vs_static, gm, seed=seed)

    # Disjoint 10 s segment accuracies (pos 0, pos 2, pos 4)
    seg_accs: dict[str, float] = {}
    seg_w: dict[str, float] = {}
    for seg_label, pval in (("seg0_0_10s", 0), ("seg1_10_20s", 2), ("seg2_20_30s", 4)):
        sm = m & (win_pos == pval)
        if np.any(sm):
            seg_accs[seg_label] = round(float(np.mean(np.argmax(probs[sm], axis=1) == y[sm])), 4)
            if weights is not None:
                seg_w[seg_label] = round(float(np.mean(weights[sm])), 4)

    # 30 s cumulative trial-aggregated accuracy (all 8,000 windows with fallback)
    df_t = pd.DataFrame({
        "trial_id": trial_ids,
        "y": y,
        "p0": np.log(np.clip(probs[:, 0], 1e-12, 1.0)),
        "p1": np.log(np.clip(probs[:, 1], 1e-12, 1.0)),
        "p2": np.log(np.clip(probs[:, 2], 1e-12, 1.0)),
        "p3": np.log(np.clip(probs[:, 3], 1e-12, 1.0)),
    })
    agg = df_t.groupby("trial_id", sort=False).agg({"y": "first", "p0": "sum", "p1": "sum", "p2": "sum", "p3": "sum"})
    pred30 = np.argmax(agg[["p0", "p1", "p2", "p3"]].to_numpy(), axis=1)
    acc30 = float(np.mean(pred30 == agg["y"].to_numpy()))

    # Per-participant improvement over EEG-only
    subj_deltas = []
    n_subj_beat_eeg = 0
    n_subj_beat_static = 0
    for s in range(1, 17):
        sm = m & (subjects == s)
        if not np.any(sm):
            continue
        ae = float(np.mean(np.argmax(probs_eeg[sm], axis=1) == y[sm]))
        ast = float(np.mean(np.argmax(probs_static[sm], axis=1) == y[sm]))
        am = float(np.mean(np.argmax(probs[sm], axis=1) == y[sm]))
        subj_deltas.append(round(am - ae, 4))
        if am > ae:
            n_subj_beat_eeg += 1
        if am > ast:
            n_subj_beat_static += 1

    return {
        "n_windows": int(np.sum(m)),
        "acc_10s": round(float(np.mean(ok_m)), 4),
        "acc_30s_all8000": round(acc30, 4),
        "ce_bits": round(float(np.mean(ce_m)), 5),
        "brier": round(float(np.mean(brier_m)), 5),
        "delta_acc_vs_eeg": round(float(np.mean(dacc_vs_eeg)), 4),
        "delta_acc_vs_eeg_ci95": [round(da_e_lo, 4), round(da_e_hi, 4)],
        "delta_ce_vs_eeg_bits": round(float(np.mean(dl_vs_eeg)), 5),
        "delta_ce_vs_eeg_ci95": [round(dl_e_lo, 5), round(dl_e_hi, 5)],
        "delta_acc_vs_static": round(float(np.mean(dacc_vs_static)), 4),
        "delta_acc_vs_static_ci95": [round(da_s_lo, 4), round(da_s_hi, 4)],
        "delta_ce_vs_static_bits": round(float(np.mean(dl_vs_static)), 5),
        "delta_ce_vs_static_ci95": [round(dl_s_lo, 5), round(dl_s_hi, 5)],
        "seg_accs": seg_accs,
        "seg_mean_weights": seg_w,
        "n_subj_beat_eeg": n_subj_beat_eeg,
        "n_subj_beat_static": n_subj_beat_static,
    }


def _residualize_on_pos(vals: np.ndarray, win_pos: np.ndarray) -> np.ndarray:
    res = vals.copy().astype(np.float64)
    for p in range(5):
        m = win_pos == p
        if np.any(m):
            res[m] -= float(np.mean(res[m]))
    return res


def analyze_head_motion_vs_eeg_quality(
    *,
    X_imu: np.ndarray,
    Q_eeg: np.ndarray,
    valid_mask: np.ndarray,
    probs_eeg: np.ndarray,
    y: np.ndarray,
    win_pos: np.ndarray,
) -> dict[str, Any]:
    """Test whether head movement actually predicts degraded EEG quality or lower EEG accuracy."""
    name_to_idx = {k: i for i, k in enumerate(IMU_FEATURE_NAMES)}
    m = valid_mask
    ym = y[m]
    pm = np.clip(probs_eeg[m], 1e-12, 1.0)
    eeg_ok = (np.argmax(pm, axis=1) == ym).astype(np.float64)
    eeg_ce = -np.log2(pm[np.arange(len(ym)), ym])
    pos_m = win_pos[m]

    targets: dict[str, np.ndarray] = {
        "eeg_correct": eeg_ok,
        "eeg_ce_bits": eeg_ce,
    }
    has_q = Q_eeg.shape[0] == len(y) and float(np.std(Q_eeg[m, 0])) > 1e-9
    if has_q:
        for qi, qn in enumerate(EEG_QUALITY_FEATURE_NAMES):
            targets[qn] = Q_eeg[m, qi]

    rows = []
    for imu_col in MOTION_CORR_IMU_COLS:
        if imu_col not in name_to_idx:
            continue
        xv = X_imu[m, name_to_idx[imu_col]].astype(np.float64)
        xv_res = _residualize_on_pos(xv, pos_m)
        for tname, yv in targets.items():
            yv_res = _residualize_on_pos(yv, pos_m)
            rho_raw, p_raw = spearmanr(xv, yv)
            rho_res, p_res = spearmanr(xv_res, yv_res)
            rows.append({
                "imu_feature": imu_col,
                "target": tname,
                "spearman_raw": round(float(rho_raw), 4),
                "p_raw": float(f"{p_raw:.3g}"),
                "spearman_pos_ctrl": round(float(rho_res), 4),
                "p_pos_ctrl": float(f"{p_res:.3g}"),
            })
    return {"has_eeg_quality": has_q, "correlations": rows}


def _format_markdown(summary: dict[str, Any]) -> str:
    lines: list[str] = []
    lines.append("# Stage 3.1A: Temporal, Motion & EEG-Quality Reliability-Gated Fusion")
    lines.append("")
    lines.append(f"- **Valid evaluated windows**: `{summary['n_valid_windows']}` (`8,000` total for 30 s cumulative with exact EEG fallback)")
    lines.append(f"- **EEG signal quality features available**: `{summary['has_eeg_quality']}`")
    lines.append(f"- **Frozen `H1b-Causal v2` EEG-only (cal)**: 10 s = **`{summary['eeg_only_10s']:.4f}`**, 30 s = **`{summary['eeg_only_30s']:.4f}`**, CE = `{summary['eeg_only_ce_bits']:.5f}` bits")
    lines.append("")
    lines.append("## 1. Model Comparison (Strictly Nested `inner_tr 64 -> cal 16 -> outer_test 20`)")
    lines.append("| Model | 10s Acc | 30s Acc | CE (bits) | Brier | `ΔCE` vs EEG (CI95) | `ΔCE` vs Static (CI95) | `[0,10]s` | `[10,20]s` | `[20,30]s` | Subj > EEG / > Static |")
    lines.append("|---|---:|---:|---:|---:|---|---|---|---|---|---|")
    for mn, mt in summary["models"].items():
        sa = mt["seg_accs"]
        lines.append(
            f"| `{mn}` | **{mt['acc_10s']:.4f}** | **{mt['acc_30s_all8000']:.4f}** | `{mt['ce_bits']:.5f}` | `{mt['brier']:.5f}` | "
            f"`{mt['delta_ce_vs_eeg_bits']:+.5f}` `[{mt['delta_ce_vs_eeg_ci95'][0]:+.5f}, {mt['delta_ce_vs_eeg_ci95'][1]:+.5f}]` | "
            f"`{mt['delta_ce_vs_static_bits']:+.5f}` `[{mt['delta_ce_vs_static_ci95'][0]:+.5f}, {mt['delta_ce_vs_static_ci95'][1]:+.5f}]` | "
            f"`{sa.get('seg0_0_10s', float('nan')):.4f}` | `{sa.get('seg1_10_20s', float('nan')):.4f}` | `{sa.get('seg2_20_30s', float('nan')):.4f}` | "
            f"`{mt['n_subj_beat_eeg']}/16` / `{mt['n_subj_beat_static']}/16` |"
        )
    lines.append("")
    lines.append("## 2. Learned Monotonic Temporal Gate Parameters (`alpha_imu(t) = scale * sigmoid(a - b * t_norm)`, `b >= 0`)")
    lines.append("| Fold | `mono_a` | `mono_b` | `mono_scale` | `w_eff(pos0)` | `w_eff(pos4)` | `uncon_b` |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|")
    for fd, ts in zip(summary["fold_diags"], summary["time_gate_slopes"]):
        lines.append(
            f"| `{fd['fold']}` | `{ts['mono_a']:+.3f}` | `{ts['mono_b']:+.3f}` | `{ts['mono_scale']:.3f}` | "
            f"`{fd['mono_alpha_pos0']:.3f}` | `{fd['mono_alpha_pos4']:.3f}` | `{ts['uncon_b']:+.3f}` |"
        )
    lines.append("")
    lines.append("## 3. Does Head Movement Predict Degraded EEG Quality or Lower EEG Accuracy?")
    mq = summary["motion_vs_eeg_quality"]
    lines.append(f"*(Positive `spearman_pos_ctrl` means higher IMU feature -> higher target after removing window-position mean.)*")
    lines.append("")
    lines.append("| IMU Feature | Target | Spearman (raw) | `p` (raw) | Spearman (pos-ctrl) | `p` (pos-ctrl) |")
    lines.append("|---|---|---:|---:|---:|---:|")
    for row in mq["correlations"]:
        if row["imu_feature"] in ("g_corr_mag_mean", "abs_gy_corr_mean", "acc_dyn_mean", "stationary_frac"):
            lines.append(
                f"| `{row['imu_feature']}` | `{row['target']}` | `{row['spearman_raw']:+.4f}` | `{row['p_raw']}` | "
                f"`{row['spearman_pos_ctrl']:+.4f}` | `{row['p_pos_ctrl']}` |"
            )
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    p = argparse.ArgumentParser(description="Stage 3.1A Temporal, Motion & EEG-Quality Reliability Fusion")
    p.add_argument("--eeg-logits-dir", required=True)
    p.add_argument("--imu-stage1-dir", required=True)
    p.add_argument("--eeg-cache-dir", default=None, help="Optional explicit preprocessed_64hz_causal_b2_* dir")
    p.add_argument("--cache-dir", default=str(get_default_cache_dir()))
    p.add_argument("--c-imu", type=float, default=0.1)
    p.add_argument("--l2-gate", type=float, default=0.05)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out-dir", required=True)
    args = p.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Load post-fix Stage 1 causal IMU features
    imu_npz = Path(args.imu_stage1_dir) / "imu_stage1_features.npz"
    if not imu_npz.exists():
        raise FileNotFoundError(f"Missing {imu_npz}")
    z_imu = np.load(imu_npz, allow_pickle=True)
    X_imu = z_imu["X"].astype(np.float64)
    valid_imu = z_imu["valid"].astype(bool)
    subjects = z_imu["subject"].astype(np.int64)
    content_tid = z_imu["content_tid"].astype(str)
    trial_ids = z_imu["trial_id_num"].astype(np.int64)
    win_pos = z_imu["win_pos"].astype(np.int64)
    trial_names = z_imu["trial_name"].astype(str) if "trial_name" in z_imu else content_tid
    n_total = len(X_imu)

    # Load frozen H1b-Causal v2 logits (calibration + outer_test)
    eeg_bundle = _load_frozen_eeg_folds_with_calibration(Path(args.eeg_logits_dir), n_total)

    # Extract causal EEG signal quality features (if causal_b2 cache is available)
    eeg_cdir = _auto_find_causal_eeg_cache_dir(Path(args.cache_dir), args.eeg_cache_dir)
    Q_eeg, valid_eq = _extract_or_load_eeg_quality_features(
        subjects=subjects,
        trial_names=trial_names,
        win_pos=win_pos,
        eeg_cache_dir=eeg_cdir,
        out_dir=out_dir,
    )

    # Run strictly nested suite
    res = run_stage3_1a_nested_suite(
        eeg_outer=eeg_bundle["eeg_outer"],
        y_outer=eeg_bundle["y_outer"],
        fold_of_win=eeg_bundle["fold_of_win"],
        cal_by_fold=eeg_bundle["cal_by_fold"],
        X_imu=X_imu,
        valid_imu=valid_imu,
        Q_eeg=Q_eeg,
        valid_eq=valid_eq,
        content_tid=content_tid,
        win_pos=win_pos,
        C_imu=args.c_imu,
        l2_gate=args.l2_gate,
        seed=args.seed,
    )

    has_eq = res["has_eeg_quality"]
    eval_mask = valid_imu & (valid_eq if has_eq else True)
    pe = res["probs_eeg_cal"]
    ps = res["probs_by_model"]["A_Static_Cal"]
    y_all = eeg_bundle["y_outer"]

    # Baseline EEG-only metrics
    m_eeg = _evaluate_model_metrics(
        probs=pe, probs_eeg=pe, probs_static=ps, y=y_all, valid_mask=eval_mask,
        content_tid=content_tid, subjects=subjects, trial_ids=trial_ids, win_pos=win_pos, seed=args.seed,
    )

    models_metrics: dict[str, Any] = {}
    for mn in res["model_names"]:
        models_metrics[mn] = _evaluate_model_metrics(
            probs=res["probs_by_model"][mn],
            probs_eeg=pe,
            probs_static=ps,
            y=y_all,
            valid_mask=eval_mask,
            content_tid=content_tid,
            subjects=subjects,
            trial_ids=trial_ids,
            win_pos=win_pos,
            weights=res["weights_by_model"][mn],
            seed=args.seed,
        )

    motion_vs_eq = analyze_head_motion_vs_eeg_quality(
        X_imu=X_imu, Q_eeg=Q_eeg, valid_mask=eval_mask, probs_eeg=pe, y=y_all, win_pos=win_pos,
    )

    summary = {
        "n_valid_windows": int(np.sum(eval_mask)),
        "has_eeg_quality": has_eq,
        "eeg_cache_dir_used": str(eeg_cdir) if eeg_cdir is not None else None,
        "eeg_only_10s": m_eeg["acc_10s"],
        "eeg_only_30s": m_eeg["acc_30s_all8000"],
        "eeg_only_ce_bits": m_eeg["ce_bits"],
        "models": models_metrics,
        "fold_diags": res["fold_diags"],
        "time_gate_slopes": res["time_gate_slopes"],
        "motion_vs_eeg_quality": motion_vs_eq,
    }

    json_p = out_dir / "stage3_1a_summary.json"
    md_p = out_dir / "STAGE_3_1A_REPORT.md"
    json_p.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    md_txt = _format_markdown(summary)
    md_p.write_text(md_txt, encoding="utf-8")
    print(md_txt)
    logger.info("Saved Stage 3.1A report -> %s", md_p)


if __name__ == "__main__":
    main()
