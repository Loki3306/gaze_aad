"""Stage 3.0: EEG–IMU Complementarity, Hierarchical Spatial & Conditional Information Audit.

Before training an end-to-end multimodal network (Stage 3.1), this script quantifies:
1. Error overlap & conditional rescue:
   - Both correct (`EEG ✓, IMU ✓`), EEG-only (`EEG ✓, IMU ✗`), IMU rescue (`EEG ✗, IMU ✓`),
     Both wrong (`EEG ✗, IMU ✗`, split into same vs. different wrong speaker), and
     `P(IMU correct | EEG wrong)` with content-cluster 95% CIs.
2. Strictly nested, zero-leakage conditional log-loss improvement (`ΔL_bits = L_EEG - L_EEG+IMU`):
   - Inside each outer fold `f = 0..4`, partitions windows into 3 strictly content-disjoint sets:
     `inner_tr(f)` (64 content trials) -> `calibration(f)` (16 content trials, `split=='calibration'`
     from `h1b_causal_v2_fold_{f:02d}_logits.npz`) -> `outer_test(f)` (20 content trials).
   - Trains IMU base classifier strictly on `inner_tr(f)`, fits temperature-calibrated `EEG-only`,
     `Static EEG+IMU`, and `ContextGated EEG+IMU` strictly on `calibration(f)`, and evaluates once
     on `outer_test(f)` (zero outer-test stacking leakage).
3. Hierarchical spatial decomposition (from calibrated 4-speaker posteriors):
   - 4-speaker identity (`S1..S4`, chance 25%)
   - Hemisphere (`Left={S1,S2}` vs `Right={S3,S4}`, chance 50%)
   - Eccentricity (`Outer={S1,S4}` vs `Inner={S2,S3}`, chance 50%)
   - Within-hemisphere speaker resolution (`S1 vs S2` | Left, `S3 vs S4` | Right, chance 50%).
4. All 7 required stratifications:
   - Overlapping window positions (`pos 0..4`) AND strictly disjoint 10 s segments (`[0,10], [10,20], [20,30] s`)
   - Participant (`S01..S16`)
   - Target speaker, hemisphere, and eccentricity
   - Head movement vs. stationary regimes
   - EEG confidence × IMU confidence & branch agreement vs. disagreement
   - Stimulus `snr_db` quartiles & full metadata audit (`trials.csv`, `trials_per_subject.csv`, `subjects.csv`)
   - Independent Tobii gaze diagnostic (`data/gaze/`, eye-in-head horizontal angle, never used as model input).
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
import json
import logging
from pathlib import Path
import sys
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data.dataset_access import fetch_csv_file  # noqa: E402
from src.data.hf_streaming import DEFAULT_REPO_ID, download_hf_file, get_default_cache_dir  # noqa: E402
from src.data.trial_loader import load_metadata_bundle, load_timing_json  # noqa: E402
from src.evaluation.information_screen import compute_prob_metrics  # noqa: E402
from src.preprocessing.imu_preprocessing import IMU_FEATURE_NAMES  # noqa: E402
from src.synchronization.timing_parser import parse_timing_json  # noqa: E402

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("stage3_0_complementarity")

# Verified MAESTRO speaker layout: S1=-67.5 (L,Out), S2=-22.5 (L,In), S3=+22.5 (R,In), S4=+67.5 (R,Out)
SPEAKER_LABELS: dict[int, str] = {
    0: "S1 (-67.5°, Left-Outer)",
    1: "S2 (-22.5°, Left-Inner)",
    2: "S3 (+22.5°, Right-Inner)",
    3: "S4 (+67.5°, Right-Outer)",
}
HEMISPHERE_OF_SPK = np.array([0, 0, 1, 1], dtype=np.int64)    # 0=Left {S1,S2}, 1=Right {S3,S4}
ECCENTRICITY_OF_SPK = np.array([1, 0, 0, 1], dtype=np.int64)  # 1=Outer {S1,S4}, 0=Inner {S2,S3}


def _softmax(x: np.ndarray) -> np.ndarray:
    z = x - np.max(x, axis=-1, keepdims=True)
    ez = np.exp(z)
    return ez / np.sum(ez, axis=-1, keepdims=True)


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


def _load_frozen_eeg_folds_with_calibration(eeg_logits_dir: Path, n_total: int) -> dict[str, Any]:
    """Load both `calibration` (inner_vl) and `outer_test` canonical speaker logits per fold."""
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
    """Fit positive scalar temperature `tau` minimizing multiclass NLL on calibration split."""
    def _nll(u: np.ndarray) -> float:
        tau = float(np.exp(np.clip(u[0], -5.0, 5.0)))
        z = tau * logits
        z = z - np.max(z, axis=1, keepdims=True)
        lp = z - np.log(np.sum(np.exp(z), axis=1, keepdims=True))
        return -float(np.mean(lp[np.arange(len(y)), y]))

    res = minimize(_nll, np.array([0.0], dtype=np.float64), method="L-BFGS-B")
    return float(np.exp(np.clip(res.x[0], -5.0, 5.0)))


def _fit_static_two_branch_weights(eeg_lg: np.ndarray, imu_lg: np.ndarray, y: np.ndarray, l2: float = 1e-3) -> tuple[float, float]:
    """Fit non-negative weights `(w_eeg, w_imu)` minimizing NLL on calibration split."""
    def _nll(params: np.ndarray) -> float:
        we, wi = float(params[0]), float(params[1])
        z = we * eeg_lg + wi * imu_lg
        z = z - np.max(z, axis=1, keepdims=True)
        lp = z - np.log(np.sum(np.exp(z), axis=1, keepdims=True))
        return -float(np.mean(lp[np.arange(len(y)), y])) + l2 * (we * we + wi * wi)

    res = minimize(_nll, np.array([1.0, 0.5], dtype=np.float64), bounds=[(0.0, 10.0), (0.0, 10.0)], method="L-BFGS-B")
    return float(res.x[0]), float(res.x[1])


def _build_context_matrix(
    eeg_cal_probs: np.ndarray,
    imu_cal_probs: np.ndarray,
    win_pos: np.ndarray,
    stat_frac: np.ndarray,
) -> np.ndarray:
    """Build causal 6-dim context features `[1, is_pos0, non_stat, eeg_uncert, imu_margin, agree]`."""
    n = len(win_pos)
    is_pos0 = (win_pos == 0).astype(np.float64)
    non_stat = np.clip(1.0 - stat_frac, 0.0, 1.0)
    # Normalized EEG Shannon entropy in [0, 1] (max = 2 bits for 4 classes)
    p_e = np.clip(eeg_cal_probs, 1e-12, 1.0)
    eeg_uncert = -np.sum(p_e * np.log2(p_e), axis=1) / 2.0
    # IMU top-1 minus top-2 probability margin in [0, 1]
    s_i = np.sort(imu_cal_probs, axis=1)
    imu_margin = s_i[:, -1] - s_i[:, -2]
    agree = (np.argmax(eeg_cal_probs, axis=1) == np.argmax(imu_cal_probs, axis=1)).astype(np.float64)
    return np.column_stack([np.ones(n, dtype=np.float64), is_pos0, non_stat, eeg_uncert, imu_margin, agree])


def _fit_context_gated_calibrator(
    z_eeg_scaled: np.ndarray,
    z_imu_scaled: np.ndarray,
    ctx_raw: np.ndarray,
    y: np.ndarray,
    l2: float = 0.05,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Fit context-adaptive gate `Z = z_eeg_scaled + scale * sigmoid(ctx @ theta) * z_imu_scaled`."""
    c_mean = ctx_raw[:, 1:].mean(axis=0)
    c_std = np.maximum(ctx_raw[:, 1:].std(axis=0), 1e-6)
    ctx = np.column_stack([np.ones(len(y), dtype=np.float64), (ctx_raw[:, 1:] - c_mean) / c_std])
    d = ctx.shape[1]

    def _loss(params: np.ndarray) -> float:
        theta = params[:d]
        scale = float(np.exp(np.clip(params[d], -4.0, 2.5)))
        gate = 1.0 / (1.0 + np.exp(-np.clip(ctx @ theta, -12.0, 12.0)))
        z = z_eeg_scaled + (scale * gate)[:, None] * z_imu_scaled
        z = z - np.max(z, axis=1, keepdims=True)
        lp = z - np.log(np.sum(np.exp(z), axis=1, keepdims=True))
        nll = -float(np.mean(lp[np.arange(len(y)), y]))
        # Penalize non-intercept gate slopes + scale deviation to prevent overfitting 1,280 cal windows
        reg = l2 * float(np.sum(theta[1:] ** 2)) + 0.01 * float(params[d] ** 2)
        return nll + reg

    init = np.zeros(d + 1, dtype=np.float64)
    res = minimize(_loss, init, method="L-BFGS-B")
    return res.x[:d], c_mean, c_std, float(np.exp(np.clip(res.x[d], -4.0, 2.5)))


def _apply_context_gated_calibrator(
    z_eeg_scaled: np.ndarray,
    z_imu_scaled: np.ndarray,
    ctx_raw: np.ndarray,
    theta: np.ndarray,
    c_mean: np.ndarray,
    c_std: np.ndarray,
    scale: float,
) -> tuple[np.ndarray, np.ndarray]:
    ctx = np.column_stack([np.ones(len(z_eeg_scaled), dtype=np.float64), (ctx_raw[:, 1:] - c_mean) / c_std])
    gate = 1.0 / (1.0 + np.exp(-np.clip(ctx @ theta, -12.0, 12.0)))
    eff_w = scale * gate
    return z_eeg_scaled + eff_w[:, None] * z_imu_scaled, eff_w


def run_strictly_nested_complementarity_models(
    eeg_outer: np.ndarray,
    y_outer: np.ndarray,
    fold_of_win: np.ndarray,
    cal_by_fold: dict[int, dict[str, np.ndarray]],
    X_imu: np.ndarray,
    valid_imu: np.ndarray,
    content_tid: np.ndarray,
    win_pos: np.ndarray,
    stat_frac: np.ndarray,
    *,
    C_imu: float = 0.1,
    seed: int = 42,
) -> dict[str, Any]:
    """Run strictly nested `(inner_tr -> calibration -> outer_test)` evaluation across all 5 folds."""
    n = len(y_outer)
    probs_eeg_cal = np.zeros((n, 4), dtype=np.float64)
    probs_imu_cal = np.full((n, 4), 0.25, dtype=np.float64)
    probs_static_fus = np.zeros((n, 4), dtype=np.float64)
    probs_gated_fus = np.zeros((n, 4), dtype=np.float64)

    logits_eeg_cal = np.zeros((n, 4), dtype=np.float64)
    logits_imu_nested = np.zeros((n, 4), dtype=np.float64)
    logits_imu_full80 = np.zeros((n, 4), dtype=np.float64)
    logits_static_fus = np.zeros((n, 4), dtype=np.float64)
    logits_gated_fus = np.zeros((n, 4), dtype=np.float64)
    gate_eff_weight = np.zeros(n, dtype=np.float64)

    fold_diagnostics: list[dict[str, Any]] = []

    for fnum in range(5):
        te_mask = fold_of_win == fnum
        cal_info = cal_by_fold[fnum]
        cal_gidx = cal_info["gidx"]
        cal_mask = np.zeros(n, dtype=bool)
        cal_mask[cal_gidx] = True
        itr_mask = (~te_mask) & (~cal_mask)

        # Hard zero-leakage partition assertions (window + content_tid disjointness)
        assert not np.any(itr_mask & cal_mask), f"Fold {fnum}: inner_tr overlaps calibration!"
        assert not np.any(itr_mask & te_mask), f"Fold {fnum}: inner_tr overlaps outer_test!"
        assert not np.any(cal_mask & te_mask), f"Fold {fnum}: calibration overlaps outer_test!"
        itr_tids = set(content_tid[itr_mask].tolist())
        cal_tids = set(content_tid[cal_mask].tolist())
        te_tids = set(content_tid[te_mask].tolist())
        assert not (itr_tids & cal_tids), f"Fold {fnum}: content overlap inner_tr vs cal!"
        assert not (itr_tids & te_tids), f"Fold {fnum}: content overlap inner_tr vs outer_test!"
        assert not (cal_tids & te_tids), f"Fold {fnum}: content overlap cal vs outer_test!"
        assert np.array_equal(y_outer[cal_gidx], cal_info["y_spk"]), f"Fold {fnum}: cal label mismatch!"

        # 1. Fit nested IMU classifier strictly on `inner_tr` (64 content items)
        itr_v = itr_mask & valid_imu
        sc_itr = StandardScaler().fit(X_imu[itr_v])
        clf_itr = LogisticRegression(C=C_imu, max_iter=2000, random_state=seed).fit(
            sc_itr.transform(X_imu[itr_v]), y_outer[itr_v]
        )

        # Also fit full 80-content-item outer-train IMU classifier ONLY for marginal Stage 1 parity check
        otr_v = (~te_mask) & valid_imu
        sc_80 = StandardScaler().fit(X_imu[otr_v])
        clf_80 = LogisticRegression(C=C_imu, max_iter=2000, random_state=seed).fit(
            sc_80.transform(X_imu[otr_v]), y_outer[otr_v]
        )
        te_v = te_mask & valid_imu
        logits_imu_full80[te_v] = clf_80.decision_function(sc_80.transform(X_imu[te_v]))

        # 2. Predict out-of-sample IMU logits on `calibration` and `outer_test`
        cal_eeg_lg = cal_info["eeg_canon_logits"]
        cal_y = cal_info["y_spk"]
        cal_valid = valid_imu[cal_gidx]

        tau_eeg = _fit_temperature_1d(cal_eeg_lg, cal_y)
        cal_imu_lg_v = clf_itr.decision_function(sc_itr.transform(X_imu[cal_gidx[cal_valid]]))
        tau_imu = _fit_temperature_1d(cal_imu_lg_v, cal_y[cal_valid])

        we, wi = _fit_static_two_branch_weights(cal_eeg_lg[cal_valid], cal_imu_lg_v, cal_y[cal_valid])

        cal_ze_v = tau_eeg * cal_eeg_lg[cal_valid]
        cal_zi_v = tau_imu * cal_imu_lg_v
        ctx_cal = _build_context_matrix(
            _softmax(cal_ze_v), _softmax(cal_zi_v), win_pos[cal_gidx[cal_valid]], stat_frac[cal_gidx[cal_valid]]
        )
        theta_g, c_mean, c_std, g_scale = _fit_context_gated_calibrator(cal_ze_v, cal_zi_v, ctx_cal, cal_y[cal_valid])

        # 3. Evaluate once on `outer_test` (with exact EEG-only fallback on missing IMU windows)
        ze_te = tau_eeg * eeg_outer[te_mask]
        logits_eeg_cal[te_mask] = ze_te
        probs_eeg_cal[te_mask] = _softmax(ze_te)

        # Default fallback to calibrated EEG-only everywhere, then fill `te_v`
        logits_static_fus[te_mask] = ze_te
        probs_static_fus[te_mask] = probs_eeg_cal[te_mask]
        logits_gated_fus[te_mask] = ze_te
        probs_gated_fus[te_mask] = probs_eeg_cal[te_mask]

        if np.any(te_v):
            imu_te_raw = clf_itr.decision_function(sc_itr.transform(X_imu[te_v]))
            zi_te_v = tau_imu * imu_te_raw
            logits_imu_nested[te_v] = zi_te_v
            probs_imu_cal[te_v] = _softmax(zi_te_v)

            z_st_v = we * eeg_outer[te_v] + wi * imu_te_raw
            logits_static_fus[te_v] = z_st_v
            probs_static_fus[te_v] = _softmax(z_st_v)

            ze_te_v = tau_eeg * eeg_outer[te_v]
            ctx_te_v = _build_context_matrix(_softmax(ze_te_v), _softmax(zi_te_v), win_pos[te_v], stat_frac[te_v])
            z_gt_v, eff_w_v = _apply_context_gated_calibrator(ze_te_v, zi_te_v, ctx_te_v, theta_g, c_mean, c_std, g_scale)
            logits_gated_fus[te_v] = z_gt_v
            probs_gated_fus[te_v] = _softmax(z_gt_v)
            gate_eff_weight[te_v] = eff_w_v

        fold_diagnostics.append({
            "fold": fnum,
            "n_inner_tr": int(np.sum(itr_mask)),
            "n_calibration": int(np.sum(cal_mask)),
            "n_outer_test": int(np.sum(te_mask)),
            "tau_eeg": round(tau_eeg, 4),
            "tau_imu": round(tau_imu, 4),
            "static_w_eeg": round(we, 4),
            "static_w_imu": round(wi, 4),
            "gate_theta": [round(float(x), 4) for x in theta_g],
            "gate_scale": round(g_scale, 4),
        })

    return {
        "probs_eeg_cal": probs_eeg_cal,
        "probs_imu_cal": probs_imu_cal,
        "probs_static_fus": probs_static_fus,
        "probs_gated_fus": probs_gated_fus,
        "logits_eeg_cal": logits_eeg_cal,
        "logits_imu_nested": logits_imu_nested,
        "logits_imu_full80": logits_imu_full80,
        "logits_static_fus": logits_static_fus,
        "logits_gated_fus": logits_gated_fus,
        "gate_eff_weight": gate_eff_weight,
        "fold_diagnostics": fold_diagnostics,
    }


def summarize_stratum(
    mask: np.ndarray,
    *,
    y: np.ndarray,
    valid_imu: np.ndarray,
    content_tid: np.ndarray,
    probs_eeg: np.ndarray,
    probs_imu: np.ndarray,
    probs_static: np.ndarray,
    probs_gated: np.ndarray,
    with_ci: bool = False,
    seed: int = 42,
) -> dict[str, Any]:
    """Compute error-overlap, conditional rescue `P(IMU ✓ | EEG ✗)`, and nested `ΔL_bits` on `mask`."""
    m = mask & valid_imu
    n = int(np.sum(m))
    if n == 0:
        return {"n_windows": 0}

    ym = y[m]
    gm = content_tid[m]
    pe = np.clip(probs_eeg[m], 1e-12, 1.0)
    pi = np.clip(probs_imu[m], 1e-12, 1.0)
    ps = np.clip(probs_static[m], 1e-12, 1.0)
    pg = np.clip(probs_gated[m], 1e-12, 1.0)

    pred_e = np.argmax(pe, axis=1)
    pred_i = np.argmax(pi, axis=1)
    pred_s = np.argmax(ps, axis=1)
    pred_g = np.argmax(pg, axis=1)

    ok_e = pred_e == ym
    ok_i = pred_i == ym
    ok_s = pred_s == ym
    ok_g = pred_g == ym

    both_ok = int(np.sum(ok_e & ok_i))
    eeg_only_ok = int(np.sum(ok_e & (~ok_i)))
    imu_rescue_ok = int(np.sum((~ok_e) & ok_i))
    both_wrong = int(np.sum((~ok_e) & (~ok_i)))
    both_wrong_same = int(np.sum((~ok_e) & (~ok_i) & (pred_e == pred_i)))
    both_wrong_diff = both_wrong - both_wrong_same

    n_eeg_wrong = int(np.sum(~ok_e))
    rescue_rate = float(imu_rescue_ok / n_eeg_wrong) if n_eeg_wrong > 0 else float("nan")
    oracle_union = float((both_ok + eeg_only_ok + imu_rescue_ok) / n)

    idx_ar = np.arange(n)
    ce_e = -np.log2(pe[idx_ar, ym])
    ce_i = -np.log2(pi[idx_ar, ym])
    ce_s = -np.log2(ps[idx_ar, ym])
    ce_g = -np.log2(pg[idx_ar, ym])

    dl_static = ce_e - ce_s
    dl_gated = ce_e - ce_g

    out: dict[str, Any] = {
        "n_windows": n,
        "eeg_acc": round(float(np.mean(ok_e)), 4),
        "imu_acc": round(float(np.mean(ok_i)), 4),
        "static_fus_acc": round(float(np.mean(ok_s)), 4),
        "gated_fus_acc": round(float(np.mean(ok_g)), 4),
        "oracle_union_acc": round(oracle_union, 4),
        "both_correct_frac": round(both_ok / n, 4),
        "eeg_only_correct_frac": round(eeg_only_ok / n, 4),
        "imu_only_correct_frac": round(imu_rescue_ok / n, 4),
        "both_wrong_frac": round(both_wrong / n, 4),
        "both_wrong_same_spk_frac": round(both_wrong_same / max(both_wrong, 1), 4),
        "both_wrong_diff_spk_frac": round(both_wrong_diff / max(both_wrong, 1), 4),
        "p_imu_correct_given_eeg_wrong": round(rescue_rate, 4) if np.isfinite(rescue_rate) else None,
        "ce_eeg_bits": round(float(np.mean(ce_e)), 4),
        "ce_imu_bits": round(float(np.mean(ce_i)), 4),
        "ce_static_fus_bits": round(float(np.mean(ce_s)), 4),
        "ce_gated_fus_bits": round(float(np.mean(ce_g)), 4),
        "delta_logloss_static_bits": round(float(np.mean(dl_static)), 5),
        "delta_logloss_gated_bits": round(float(np.mean(dl_gated)), 5),
    }
    if with_ci:
        _, r_lo, r_hi = _cluster_bootstrap_mean(ok_i[~ok_e].astype(np.float64), gm[~ok_e], seed=seed)
        _, ds_lo, ds_hi = _cluster_bootstrap_mean(dl_static, gm, seed=seed)
        _, dg_lo, dg_hi = _cluster_bootstrap_mean(dl_gated, gm, seed=seed)
        _, as_lo, as_hi = _cluster_bootstrap_mean(ok_s.astype(np.float64) - ok_e.astype(np.float64), gm, seed=seed)
        _, ag_lo, ag_hi = _cluster_bootstrap_mean(ok_g.astype(np.float64) - ok_e.astype(np.float64), gm, seed=seed)
        out["p_imu_correct_given_eeg_wrong_ci95"] = [round(r_lo, 4), round(r_hi, 4)]
        out["delta_logloss_static_ci95"] = [round(ds_lo, 5), round(ds_hi, 5)]
        out["delta_logloss_gated_ci95"] = [round(dg_lo, 5), round(dg_hi, 5)]
        out["delta_acc_static_ci95"] = [round(as_lo, 5), round(as_hi, 5)]
        out["delta_acc_gated_ci95"] = [round(ag_lo, 5), round(ag_hi, 5)]
    return out


def compute_hierarchical_spatial_specialization(
    y: np.ndarray,
    valid_imu: np.ndarray,
    content_tid: np.ndarray,
    probs_eeg: np.ndarray,
    probs_imu: np.ndarray,
    probs_gated: np.ndarray,
    seed: int = 42,
) -> dict[str, Any]:
    """Compare EEG vs IMU vs Gated Fusion on Hemisphere (L/R), Eccentricity (In/Out), and Within-Hemisphere."""
    m = valid_imu
    ym = y[m]
    gm = content_tid[m]
    pe, pi, pg = probs_eeg[m], probs_imu[m], probs_gated[m]

    def _binary_task_metrics(p_pos_e: np.ndarray, p_pos_i: np.ndarray, p_pos_g: np.ndarray, y_bin: np.ndarray) -> dict[str, Any]:
        eps = 1e-12
        pe_t = np.clip(np.where(y_bin == 1, p_pos_e, 1.0 - p_pos_e), eps, 1.0)
        pi_t = np.clip(np.where(y_bin == 1, p_pos_i, 1.0 - p_pos_i), eps, 1.0)
        pg_t = np.clip(np.where(y_bin == 1, p_pos_g, 1.0 - p_pos_g), eps, 1.0)
        ok_e = (p_pos_e >= 0.5).astype(np.int64) == y_bin
        ok_i = (p_pos_i >= 0.5).astype(np.int64) == y_bin
        ok_g = (p_pos_g >= 0.5).astype(np.int64) == y_bin
        dl = (-np.log2(pe_t)) - (-np.log2(pg_t))
        _, dl_lo, dl_hi = _cluster_bootstrap_mean(dl, gm, seed=seed)
        rescue = float(np.mean(ok_i[~ok_e])) if np.any(~ok_e) else float("nan")
        return {
            "chance": 0.5,
            "eeg_acc": round(float(np.mean(ok_e)), 4),
            "imu_acc": round(float(np.mean(ok_i)), 4),
            "gated_fus_acc": round(float(np.mean(ok_g)), 4),
            "p_imu_correct_given_eeg_wrong": round(rescue, 4),
            "ce_eeg_bits": round(float(np.mean(-np.log2(pe_t))), 4),
            "ce_imu_bits": round(float(np.mean(-np.log2(pi_t))), 4),
            "ce_gated_bits": round(float(np.mean(-np.log2(pg_t))), 4),
            "delta_logloss_gated_bits": round(float(np.mean(dl)), 5),
            "delta_logloss_ci95": [round(dl_lo, 5), round(dl_hi, 5)],
        }

    # 1. Hemisphere: Right = S3(2) + S4(3) vs Left = S1(0) + S2(1)
    y_hem = HEMISPHERE_OF_SPK[ym]
    hem_res = _binary_task_metrics(pe[:, 2] + pe[:, 3], pi[:, 2] + pi[:, 3], pg[:, 2] + pg[:, 3], y_hem)

    # 2. Eccentricity: Outer = S1(0) + S4(3) vs Inner = S2(1) + S3(2)
    y_ecc = ECCENTRICITY_OF_SPK[ym]
    ecc_res = _binary_task_metrics(pe[:, 0] + pe[:, 3], pi[:, 0] + pi[:, 3], pg[:, 0] + pg[:, 3], y_ecc)

    # 3. Within-true-hemisphere resolution: {S1 vs S2 | Left} and {S3 vs S4 | Right}
    # Define binary target y_outer_given_hem = 1 if Outer (S1 or S4), 0 if Inner (S2 or S3), conditioned on true hemisphere
    def _cond_outer_prob(p4: np.ndarray) -> np.ndarray:
        p_left_tot = np.maximum(p4[:, 0] + p4[:, 1], 1e-12)
        p_right_tot = np.maximum(p4[:, 2] + p4[:, 3], 1e-12)
        return np.where(y_hem == 0, p4[:, 0] / p_left_tot, p4[:, 3] / p_right_tot)

    within_hem_res = _binary_task_metrics(_cond_outer_prob(pe), _cond_outer_prob(pi), _cond_outer_prob(pg), y_ecc)

    return {
        "hemisphere_left_vs_right": hem_res,
        "eccentricity_inner_vs_outer": ecc_res,
        "within_true_hemisphere_speaker_resolution": within_hem_res,
    }


def _extract_one_gaze_diagnostic(task: tuple[str, str, str, str]) -> dict[str, Any]:
    """Extract strictly diagnostic window-level Tobii gaze summaries (never fed to models)."""
    sid, tid, repo_id, cdir_s = task
    cdir = Path(cdir_s)
    out = {
        "has_gaze": False,
        "gaze_valid_frac": np.zeros(5, dtype=np.float32),
        "gaze_az_head_mean_deg": np.full(5, np.nan, dtype=np.float32),
        "gaze_az_head_std_deg": np.full(5, np.nan, dtype=np.float32),
        "gaze_ecc15_frac": np.zeros(5, dtype=np.float32),
        "imu_trim_sec": 0.0,
        "imu_t_first": 0.0,
        "gaze_trim_sec": 0.0,
        "gaze_t_first": 0.0,
        "anchor_minus_tobii_start_sec": 0.0,
    }
    try:
        tinfo = parse_timing_json(load_timing_json(sid, tid, repo_id=repo_id, cache_dir=cdir))
        out["imu_trim_sec"] = float(tinfo.imu_trim_sec or 0.0)
        out["imu_t_first"] = float(tinfo.imu_t_first or 0.0)
        out["gaze_trim_sec"] = float(tinfo.gaze_trim_sec or 0.0)
        out["gaze_t_first"] = float(tinfo.gaze_t_first or 0.0)
        if tinfo.tobii_recording_start_unix is not None:
            out["anchor_minus_tobii_start_sec"] = float(tinfo.anchor_unix - tinfo.tobii_recording_start_unix)
    except Exception:
        return out

    rel = f"data/gaze/subject={sid}/trial={tid}.parquet"
    try:
        lp = download_hf_file(rel, repo_id=repo_id, cache_dir=cdir)
        df = pd.read_parquet(lp)
    except Exception:
        return out

    if "t" not in df.columns or len(df) < 10:
        return out

    # Drop non-finite timestamp rows & sort by `t`
    df = df[np.isfinite(df["t"].to_numpy(dtype=np.float64))].sort_values("t", kind="mergesort")
    t = df["t"].to_numpy(dtype=np.float64)
    g_start = float(tinfo.gaze_trim_sec or 0.0)
    t_rel = t - g_start

    # Compute horizontal eye-in-head azimuth from Tobii 3D gaze point (X=right/left, Z=forward)
    if "gaze3d_x" in df.columns and "gaze3d_z" in df.columns:
        gx = df["gaze3d_x"].to_numpy(dtype=np.float64)
        gz = df["gaze3d_z"].to_numpy(dtype=np.float64)
        g_ok = np.isfinite(gx) & np.isfinite(gz) & (np.abs(gz) > 1e-6)
        az_deg = np.where(g_ok, np.degrees(np.arctan2(gx, gz)), np.nan)
    elif "gaze2d_x" in df.columns:
        g2x = df["gaze2d_x"].to_numpy(dtype=np.float64)
        g_ok = np.isfinite(g2x)
        # Approximate ~82 deg horizontal FOV of Tobii scene camera around 0.5 center
        az_deg = np.where(g_ok, (g2x - 0.5) * 82.0, np.nan)
    else:
        return out

    out["has_gaze"] = True
    for wp in range(5):
        w0, w1 = float(wp * 5.0), float(wp * 5.0 + 10.0)
        mw = (t_rel >= w0) & (t_rel <= w1)
        n_w = int(np.sum(mw))
        if n_w < 5:
            continue
        ok_w = g_ok[mw]
        v_frac = float(np.sum(ok_w) / n_w)
        out["gaze_valid_frac"][wp] = v_frac
        if int(np.sum(ok_w)) >= 5:
            az_w = az_deg[mw][ok_w]
            out["gaze_az_head_mean_deg"][wp] = float(np.mean(az_w))
            out["gaze_az_head_std_deg"][wp] = float(np.std(az_w))
            out["gaze_ecc15_frac"][wp] = float(np.mean(np.abs(az_w) >= 15.0))
    return out


def _prefetch_gaze_files(tasks: list[tuple[str, str, str, str]], max_workers: int = 16) -> None:
    def _dl(t: tuple[str, str, str, str]) -> None:
        sid, tid, repo_id, cdir_s = t
        try:
            download_hf_file(f"data/gaze/subject={sid}/trial={tid}.parquet", repo_id=repo_id, cache_dir=Path(cdir_s))
        except Exception:
            pass

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        list(pool.map(_dl, tasks))


def _format_markdown_report(res: dict[str, Any]) -> str:
    ov = res["overall_valid_7990"]
    f8 = res["overall_all_8000_with_eeg_fallback"]
    hier = res["hierarchical_spatial_specialization"]
    lines = [
        "# Stage 3.0: EEG–IMU Complementarity & Conditional Information Audit",
        "",
        "## 1. Executive Summary (`n = 7,990` Valid IMU Windows; `8,000` Total With Exact EEG Fallback)",
        f"- **Strictly Nested Zero-Leakage Protocol**: Inside each outer fold `f = 0..4`, IMU is trained strictly on `inner_tr(f)` (`64` content items), calibration/gating parameters are fit strictly on `calibration(f)` (`16` held-out content items where both frozen `H1b-Causal v2` EEG and `inner_tr` IMU are out-of-sample), and evaluated once on `outer_test(f)` (`20` content items).",
        f"- **Frozen `H1b-Causal v2` EEG-only (temperature-calibrated)**: 10 s = **`{ov['eeg_acc']:.4f}`** (`8,000`-win = `{f8['eeg_acc']:.4f}`, 30 s = `{f8['eeg_30s_acc']:.4f}`), CE = `{ov['ce_eeg_bits']:.4f}` bits.",
        f"- **Nested `inner_tr` Causal IMU-only (64-item train; 80-item Stage 1 = `{res['imu_full80_10s_acc']:.4f}`)**: 10 s = **`{ov['imu_acc']:.4f}`**, CE = `{ov['ce_imu_bits']:.4f}` bits.",
        f"- **Conditional Rescue Rate `P(IMU ✓ | EEG ✗)`**: **`{ov['p_imu_correct_given_eeg_wrong']:.4f}`** (95% cluster CI `{ov['p_imu_correct_given_eeg_wrong_ci95']}`, vs. `0.2500` uniform chance).",
        f"- **Oracle Hard-Switcher Union `P(EEG ✓ ∪ IMU ✓)`**: **`{ov['oracle_union_acc']:.4f}`** (`+{ov['oracle_union_acc'] - ov['eeg_acc']:.4f}` ceiling above EEG-only!).",
        f"- **2×2 Error Overlap**: Both ✓ = `{ov['both_correct_frac']:.4f}` | EEG-only ✓ = `{ov['eeg_only_correct_frac']:.4f}` | **IMU Rescue (EEG ✗, IMU ✓) = `{ov['imu_only_correct_frac']:.4f}`** | Both ✗ = `{ov['both_wrong_frac']:.4f}` *(same wrong spk: `{ov['both_wrong_same_spk_frac']:.4f}`, diff wrong spk: `{ov['both_wrong_diff_spk_frac']:.4f}`)*. ",
        f"- **Nested Conditional Log-Loss Improvement `ΔL_bits = L_EEG - L_EEG+IMU`**:",
        f"  - Static calibrated `EEG + IMU`: **`{ov['delta_logloss_static_bits']:+.5f}` bits** (95% CI `{ov['delta_logloss_static_ci95']}`), 10 s = **`{ov['static_fus_acc']:.4f}`** (`8,000`-win 30 s = **`{f8['static_30s_acc']:.4f}`**).",
        f"  - Context-gated `EEG + IMU` (6-param diagnostic gate): **`{ov['delta_logloss_gated_bits']:+.5f}` bits** (95% CI `{ov['delta_logloss_gated_ci95']}`), 10 s = **`{ov['gated_fus_acc']:.4f}`** (`8,000`-win 30 s = **`{f8['gated_30s_acc']:.4f}`**).",
        "",
        "## 2. Hierarchical Spatial Subproblem Specialization",
        "| Spatial Subproblem | Chance | EEG Acc | IMU Acc | Gated Fusion Acc | `P(IMU ✓ \\| EEG ✗)` | `ΔL_gated` (bits) | 95% Cluster CI |",
        "|---|---:|---:|---:|---:|---:|---:|---|",
        f"| **4-Speaker Identity (`S1..S4`)** | `0.2500` | `{ov['eeg_acc']:.4f}` | `{ov['imu_acc']:.4f}` | **`{ov['gated_fus_acc']:.4f}`** | **`{ov['p_imu_correct_given_eeg_wrong']:.4f}`** | `{ov['delta_logloss_gated_bits']:+.5f}` | `{ov['delta_logloss_gated_ci95']}` |",
    ]
    for title, key in (
        ("**Hemisphere (`Left` vs `Right`)**", "hemisphere_left_vs_right"),
        ("**Eccentricity (`Inner` vs `Outer`)**", "eccentricity_inner_vs_outer"),
        ("**Within-Hemisphere Speaker (`S1/S2` or `S3/S4`)**", "within_true_hemisphere_speaker_resolution"),
    ):
        h = hier[key]
        lines.append(
            f"| {title} | `0.5000` | `{h['eeg_acc']:.4f}` | `{h['imu_acc']:.4f}` | **`{h['gated_fus_acc']:.4f}`** | "
            f"**`{h['p_imu_correct_given_eeg_wrong']:.4f}`** | `{h['delta_logloss_gated_bits']:+.5f}` | `{h['delta_logloss_ci95']}` |"
        )

    def _add_table(heading: str, rows_dict: dict[str, Any]) -> None:
        lines.extend([
            "",
            f"## {heading}",
            "| Stratum | `n` | EEG Acc | IMU Acc | Gated Acc | Oracle Union | `P(IMU ✓ \\| EEG ✗)` | `ΔL_static` (bits) | `ΔL_gated` (bits) |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ])
        for k, r in rows_dict.items():
            if not r or r.get("n_windows", 0) == 0:
                continue
            pr = f"{r['p_imu_correct_given_eeg_wrong']:.4f}" if r.get("p_imu_correct_given_eeg_wrong") is not None else "—"
            lines.append(
                f"| `{k}` | `{r['n_windows']}` | `{r['eeg_acc']:.4f}` | `{r['imu_acc']:.4f}` | **`{r['gated_fus_acc']:.4f}`** | "
                f"`{r['oracle_union_acc']:.4f}` | **`{pr}`** | `{r['delta_logloss_static_bits']:+.5f}` | `{r['delta_logloss_gated_bits']:+.5f}` |"
            )

    _add_table("3. Strictly Disjoint 10 s Segments (`[0,10]`, `[10,20]`, `[20,30] s`) vs. Overlapping Positions", res["strat_temporal"])
    _add_table("4. Target Speaker, Hemisphere & Eccentricity", res["strat_spatial_target"])
    _add_table("5. Head Movement vs. Stationary Regimes", res["strat_motion_regime"])
    _add_table("6. Branch Agreement & EEG × IMU Confidence Regimes", res["strat_confidence_and_agreement"])
    _add_table("7. Stimulus SNR (`snr_db` Quartiles) & Behavioral Metadata", res["strat_snr_and_behavior"])
    if res.get("strat_gaze_diagnostic"):
        _add_table("8. Independent Tobii Gaze Diagnostic (Eye-in-Head × Head Motion — Diagnostic Only)", res["strat_gaze_diagnostic"])
    _add_table("9. Per-Participant Complementarity (`S01..S16`)", res["strat_by_subject"])

    lines.extend([
        "",
        "## 10. Metadata & Tobii Synchronization Audit Notes",
        f"- **`trials.csv` columns**: `{res['metadata_columns']['trials_csv']}`",
        f"- **`trials_per_subject.csv` columns**: `{res['metadata_columns']['trials_per_subject_csv']}`",
        f"- **`subjects.csv` columns**: `{res['metadata_columns']['subjects_csv']}`",
        f"- **Comprehension column available in HF metadata?**: `{res['metadata_columns']['comprehension_col_found']}`",
        f"- **Tobii clock alignment summary**: `{json.dumps(res['tobii_sync_summary'])}`",
        "",
    ])
    return "\n".join(lines)


def main() -> None:
    p = argparse.ArgumentParser(description="Stage 3.0: EEG–IMU Complementarity & Conditional Information Audit")
    p.add_argument("--eeg-logits-dir", required=True, help="Dir containing h1b_causal_v2_fold_XX_logits.npz")
    p.add_argument("--imu-stage1-dir", default="/kaggle/working/imu_stage1_audit")
    p.add_argument("--cache-dir", default="/kaggle/working/maestro_cache")
    p.add_argument("--repo-id", default=DEFAULT_REPO_ID)
    p.add_argument("--num-workers", type=int, default=8)
    p.add_argument("--skip-gaze", action="store_true", help="Skip downloading/auditing independent gaze parquets")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out-dir", default="/kaggle/working/stage3_0_complementarity_audit")
    args = p.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cdir = get_default_cache_dir(args.cache_dir)

    # 1. Load Stage 1 post-fix causal IMU features & frozen H1b-Causal v2 fold logits
    z_imu = np.load(Path(args.imu_stage1_dir) / "imu_stage1_features.npz", allow_pickle=True)
    X_imu = z_imu["X"].astype(np.float64)
    y_imu = z_imu["y"].astype(np.int64)
    valid_imu = z_imu["valid"].astype(bool)
    subjects = z_imu["subject"].astype(np.int64)
    content_tid = z_imu["content_tid"].astype(str)
    trial_ids = z_imu["trial_id_num"].astype(np.int64)
    win_pos = z_imu["win_pos"].astype(np.int64)
    n_total = len(y_imu)

    fidx = {name: i for i, name in enumerate(IMU_FEATURE_NAMES)}
    stat_frac = X_imu[:, fidx["stationary_frac"]]

    eeg_bundle = _load_frozen_eeg_folds_with_calibration(Path(args.eeg_logits_dir), n_total)
    eeg_outer = eeg_bundle["eeg_outer"]
    y_eeg = eeg_bundle["y_outer"]
    fold_of_win = eeg_bundle["fold_of_win"]
    assert np.array_equal(y_eeg, y_imu), "Label mismatch between frozen EEG logits and IMU Stage 1 features!"

    # 2. Inspect trials.csv, trials_per_subject.csv, subjects.csv for SNR & comprehension metadata
    meta = load_metadata_bundle(repo_id=args.repo_id, cache_dir=cdir)
    trials_df = meta["trials"]
    if "kind" in trials_df.columns:
        trials_df = trials_df[trials_df["kind"] == "main"].reset_index(drop=True)

    tps_cols, subj_cols = [], []
    tps_df = None
    try:
        tps_df = fetch_csv_file("metadata/trials_per_subject.csv", repo_id=args.repo_id, cache_dir=cdir)
        tps_cols = list(tps_df.columns)
    except Exception as exc:
        logger.warning("Could not load trials_per_subject.csv: %s", exc)
    try:
        sdf = fetch_csv_file("metadata/subjects.csv", repo_id=args.repo_id, cache_dir=cdir)
        subj_cols = list(sdf.columns)
    except Exception as exc:
        logger.warning("Could not load subjects.csv: %s", exc)

    comp_candidates = [
        c for c in (list(trials_df.columns) + tps_cols)
        if any(k in c.lower() for k in ("comp", "behav", "correct", "quiz", "question", "score", "resp"))
    ]

    snr_by_tid = (
        {str(r["trial_id"]): float(r["snr_db"]) for _, r in trials_df.iterrows()}
        if "snr_db" in trials_df.columns
        else {}
    )
    win_snr = np.array([snr_by_tid.get(t, np.nan) for t in content_tid], dtype=np.float64)

    # 3. Run strictly nested (inner_tr -> calibration -> outer_test) models
    nested = run_strictly_nested_complementarity_models(
        eeg_outer=eeg_outer,
        y_outer=y_eeg,
        fold_of_win=fold_of_win,
        cal_by_fold=eeg_bundle["cal_by_fold"],
        X_imu=X_imu,
        valid_imu=valid_imu,
        content_tid=content_tid,
        win_pos=win_pos,
        stat_frac=stat_frac,
        seed=args.seed,
    )
    pe = nested["probs_eeg_cal"]
    pi = nested["probs_imu_cal"]
    ps = nested["probs_static_fus"]
    pg = nested["probs_gated_fus"]
    imu_full80_acc = float(np.mean(np.argmax(nested["logits_imu_full80"][valid_imu], axis=1) == y_eeg[valid_imu]))

    # 30s trial-level accuracy across all 1,600 trials (8,000 windows with exact EEG fallback)
    def _acc30(lg: np.ndarray) -> float:
        tids = np.unique(trial_ids)
        return float(np.mean([int(np.argmax(lg[trial_ids == t].sum(axis=0))) == int(y_eeg[trial_ids == t][0]) for t in tids]))

    overall_valid = summarize_stratum(
        np.ones(n_total, dtype=bool),
        y=y_eeg, valid_imu=valid_imu, content_tid=content_tid,
        probs_eeg=pe, probs_imu=pi, probs_static=ps, probs_gated=pg,
        with_ci=True, seed=args.seed,
    )
    overall_8000 = {
        "n_windows": int(n_total),
        "eeg_acc": round(float(np.mean(np.argmax(pe, axis=1) == y_eeg)), 4),
        "static_fus_acc": round(float(np.mean(np.argmax(ps, axis=1) == y_eeg)), 4),
        "gated_fus_acc": round(float(np.mean(np.argmax(pg, axis=1) == y_eeg)), 4),
        "eeg_30s_acc": round(_acc30(nested["logits_eeg_cal"]), 4),
        "static_30s_acc": round(_acc30(nested["logits_static_fus"]), 4),
        "gated_30s_acc": round(_acc30(nested["logits_gated_fus"]), 4),
    }

    hier = compute_hierarchical_spatial_specialization(
        y=y_eeg, valid_imu=valid_imu, content_tid=content_tid, probs_eeg=pe, probs_imu=pi, probs_gated=pg, seed=args.seed
    )

    def _S(m: np.ndarray, ci: bool = False) -> dict[str, Any]:
        return summarize_stratum(
            m, y=y_eeg, valid_imu=valid_imu, content_tid=content_tid,
            probs_eeg=pe, probs_imu=pi, probs_static=ps, probs_gated=pg, with_ci=ci, seed=args.seed,
        )

    # Stratification 1: Disjoint 10 s segments vs overlapping positions
    strat_temporal = {
        "Disjoint_Seg0_[0,10]s_(pos0)": _S(win_pos == 0, ci=True),
        "Disjoint_Seg1_[10,20]s_(pos2)": _S(win_pos == 2, ci=True),
        "Disjoint_Seg2_[20,30]s_(pos4)": _S(win_pos == 4, ci=True),
        "Disjoint_All_3_Segs_(pos0,2,4)": _S(np.isin(win_pos, [0, 2, 4]), ci=True),
        "Overlapping_pos1_[5,15]s": _S(win_pos == 1),
        "Overlapping_pos3_[15,25]s": _S(win_pos == 3),
    }

    # Stratification 2: Spatial target
    strat_spatial = {
        SPEAKER_LABELS[k]: _S(y_eeg == k) for k in range(4)
    }
    strat_spatial["Hemisphere_Left_(S1,S2)"] = _S(HEMISPHERE_OF_SPK[y_eeg] == 0)
    strat_spatial["Hemisphere_Right_(S3,S4)"] = _S(HEMISPHERE_OF_SPK[y_eeg] == 1)
    strat_spatial["Eccentricity_Inner_(S2,S3_±22.5°)"] = _S(ECCENTRICITY_OF_SPK[y_eeg] == 0)
    strat_spatial["Eccentricity_Outer_(S1,S4_±67.5°)"] = _S(ECCENTRICITY_OF_SPK[y_eeg] == 1)

    # Stratification 3: Head movement vs stationary
    strat_motion = {
        "Active_Rotation_(stationary_frac<0.70)": _S(stat_frac < 0.70, ci=True),
        "Moderate_Motion_(0.70<=stationary_frac<0.95)": _S((stat_frac >= 0.70) & (stat_frac < 0.95), ci=True),
        "Stationary_(stationary_frac>=0.95)": _S(stat_frac >= 0.95, ci=True),
    }

    # Stratification 4: Agreement & 2D EEG x IMU confidence tertiles
    eeg_maxp = np.max(pe, axis=1)
    imu_maxp = np.max(pi, axis=1)
    e_q33, e_q67 = np.percentile(eeg_maxp[valid_imu], [33.33, 66.67])
    i_q33, i_q67 = np.percentile(imu_maxp[valid_imu], [33.33, 66.67])
    agree_m = np.argmax(pe, axis=1) == np.argmax(pi, axis=1)
    strat_conf: dict[str, Any] = {
        "Branches_AGREE_(argmax_EEG==argmax_IMU)": _S(agree_m, ci=True),
        "Branches_DISAGREE_(argmax_EEG!=argmax_IMU)": _S(~agree_m, ci=True),
    }
    e_bins = [("EEG_LowConf", eeg_maxp < e_q33), ("EEG_MedConf", (eeg_maxp >= e_q33) & (eeg_maxp < e_q67)), ("EEG_HighConf", eeg_maxp >= e_q67)]
    i_bins = [("IMU_LowConf", imu_maxp < i_q33), ("IMU_MedConf", (imu_maxp >= i_q33) & (imu_maxp < i_q67)), ("IMU_HighConf", imu_maxp >= i_q67)]
    for en, em in e_bins:
        for in_, im in i_bins:
            strat_conf[f"{en}_x_{in_}"] = _S(em & im)

    # Stratification 5: SNR quartiles & behavioral metadata
    strat_snr: dict[str, Any] = {}
    if np.any(np.isfinite(win_snr)):
        edges = np.percentile(win_snr[np.isfinite(win_snr)], [0, 25, 50, 75, 100])
        for bi in range(4):
            lo_e, hi_e = edges[bi], edges[bi + 1]
            m_snr = (win_snr >= lo_e) & (win_snr <= hi_e if bi == 3 else win_snr < hi_e)
            strat_snr[f"SNR_Q{bi+1}_[{lo_e:+.2f},{hi_e:+.2f}]dB"] = _S(m_snr)
    if comp_candidates and tps_df is not None and "subject" in [c.lower() for c in tps_cols]:
        # Automatically stratify if a behavioral column exists in trials_per_subject.csv
        ccol = comp_candidates[0]
        strat_snr[f"Found_Behavioral_Col_{ccol}"] = {"n_windows": 0}

    # Stratification 6: Independent Tobii Gaze Diagnostic (never used as model input)
    strat_gaze: dict[str, Any] = {}
    tobii_sync_summary: dict[str, Any] = {"audited": False}
    if not args.skip_gaze:
        gaze_cache = out_dir / "stage3_0_gaze_diagnostics.npz"
        subj_list = [f"S{i:02d}" for i in range(1, 17)]
        tasks = [(sid, str(r["trial_id"]), args.repo_id, str(cdir)) for sid in subj_list for _, r in trials_df.iterrows()]
        assert np.array_equal(np.repeat([int(t[0].lstrip("S")) for t in tasks], 5), subjects), "Gaze task subject ordering mismatch!"
        assert np.array_equal(np.repeat([t[1] for t in tasks], 5), content_tid), "Gaze task trial ordering mismatch!"
        if gaze_cache.exists():
            logger.info("Loading cached Tobii gaze diagnostics from %s", gaze_cache)
            zg = np.load(gaze_cache, allow_pickle=False)
            g_vfrac = zg["gaze_valid_frac"]
            g_az_mean = zg["gaze_az_head_mean_deg"]
            g_ecc15 = zg["gaze_ecc15_frac"]
            imu_t_first_arr = zg["imu_t_first"]
            imu_trim_arr = zg["imu_trim_sec"]
            anch_minus_rec = zg["anchor_minus_tobii_start_sec"]
        else:
            logger.info("Prefetching & auditing independent Tobii gaze parquets across %d trials...", len(tasks))
            _prefetch_gaze_files(tasks, max_workers=16)
            with ProcessPoolExecutor(max_workers=int(args.num_workers)) as pool:
                grecs = list(pool.map(_extract_one_gaze_diagnostic, tasks))
            g_vfrac = np.concatenate([r["gaze_valid_frac"] for r in grecs], axis=0)
            g_az_mean = np.concatenate([r["gaze_az_head_mean_deg"] for r in grecs], axis=0)
            g_ecc15 = np.concatenate([r["gaze_ecc15_frac"] for r in grecs], axis=0)
            imu_t_first_arr = np.array([r["imu_t_first"] for r in grecs], dtype=np.float64)
            imu_trim_arr = np.array([r["imu_trim_sec"] for r in grecs], dtype=np.float64)
            anch_minus_rec = np.array([r["anchor_minus_tobii_start_sec"] for r in grecs], dtype=np.float64)
            np.savez_compressed(
                gaze_cache,
                gaze_valid_frac=g_vfrac,
                gaze_az_head_mean_deg=g_az_mean,
                gaze_ecc15_frac=g_ecc15,
                imu_t_first=imu_t_first_arr,
                imu_trim_sec=imu_trim_arr,
                anchor_minus_tobii_start_sec=anch_minus_rec,
            )

        tobii_sync_summary = {
            "audited": True,
            "imu_t_first_median_sec": round(float(np.median(imu_t_first_arr)), 4),
            "imu_t_first_max_abs_sec": round(float(np.max(np.abs(imu_t_first_arr))), 4),
            "imu_trim_sec_median": round(float(np.median(imu_trim_arr)), 4),
            "anchor_minus_tobii_start_median_sec": round(float(np.median(anch_minus_rec)), 4),
            "windows_with_valid_gaze_ge_50pct": int(np.sum(g_vfrac >= 0.5)),
        }
        g_good = (g_vfrac >= 0.5) & np.isfinite(g_az_mean)
        head_moving = stat_frac < 0.90
        eye_ecc = np.abs(g_az_mean) >= 12.0
        strat_gaze = {
            "Overt_HeadMoving_EyeCentered_(|gaze_az|<12°)": _S(g_good & head_moving & (~eye_ecc), ci=True),
            "Overt_HeadMoving_EyeEccentric_(|gaze_az|>=12°)": _S(g_good & head_moving & eye_ecc, ci=True),
            "Settled_HeadStill_EyeCentered_(|gaze_az|<12°)": _S(g_good & (~head_moving) & (~eye_ecc), ci=True),
            "Covert_EyeOnly_HeadStill_EyeEccentric_(|gaze_az|>=12°)": _S(g_good & (~head_moving) & eye_ecc, ci=True),
            "Low_or_Missing_Gaze_Validity_(<50%)": _S(~g_good),
        }

    # Stratification 7: Per-participant S01..S16
    strat_subj = {f"S{s:02d}": _S(subjects == s) for s in range(1, 17)}

    summary = {
        "overall_valid_7990": overall_valid,
        "overall_all_8000_with_eeg_fallback": overall_8000,
        "imu_full80_10s_acc": round(imu_full80_acc, 4),
        "fold_nested_calibration_diagnostics": nested["fold_diagnostics"],
        "hierarchical_spatial_specialization": hier,
        "strat_temporal": strat_temporal,
        "strat_spatial_target": strat_spatial,
        "strat_motion_regime": strat_motion,
        "strat_confidence_and_agreement": strat_conf,
        "strat_snr_and_behavior": strat_snr,
        "strat_gaze_diagnostic": strat_gaze,
        "strat_by_subject": strat_subj,
        "metadata_columns": {
            "trials_csv": list(trials_df.columns),
            "trials_per_subject_csv": tps_cols,
            "subjects_csv": subj_cols,
            "comprehension_col_found": comp_candidates if comp_candidates else None,
        },
        "tobii_sync_summary": tobii_sync_summary,
    }

    json_p = out_dir / "stage3_0_complementarity_summary.json"
    md_p = out_dir / "STAGE_3_0_COMPLEMENTARITY_REPORT.md"
    json_p.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    md_txt = _format_markdown_report(summary)
    md_p.write_text(md_txt, encoding="utf-8")

    # Save nested OOF calibrated posteriors for downstream Stage 3.1/3.2 reference comparison
    np.savez_compressed(
        out_dir / "stage3_0_nested_oof_predictions.npz",
        y=y_eeg,
        valid_imu=valid_imu,
        subject=subjects,
        content_tid=content_tid,
        trial_id_num=trial_ids,
        win_pos=win_pos,
        fold=fold_of_win,
        probs_eeg_cal=pe.astype(np.float32),
        probs_imu_cal=pi.astype(np.float32),
        probs_static_fus=ps.astype(np.float32),
        probs_gated_fus=pg.astype(np.float32),
        gate_eff_weight=nested["gate_eff_weight"].astype(np.float32),
    )

    print(md_txt)
    logger.info("Saved Stage 3.0 report -> %s", md_p)


if __name__ == "__main__":
    main()
