"""ER-AAD Stage 2.1: Spatial/Temporal Factorisation, Scaling-Free Fusion & Nested IMU Ablation.

Addresses all four review findings on Stage 2 (`scripts/38_er_aad_stage2_oracle_doa_fusion.py`):
1. Removes `λ`/`w` scaling ambiguity by parameterizing `Z = Z_eeg + s_spatial + s_motion` directly
   with L2 regularization on the effective weights (no unregularized `λ` ceiling saturation).
2. Separates the **static spatial gate** (`valid` sensor only) from the **dynamic motion gate**
   (`valid & ~stationary`), so static head-relative alignment is not killed when the head settles.
3. Explicitly tests both yaw-integration signs (`+psi` vs `-psi`) to verify Tobii `gy` vs. MAESTRO
   azimuth sign convention.
4. Replaces naive outer-OOF IMU stacking with **nested inner-OOF IMU generation** inside each
   outer fold's training split (and explicitly notes that frozen EEG logits from the 5 saved
   checkpoints are still outer-fold checkpoints; full nested EEG retraining is flagged separately).
5. Adds leave-one-group-out ablation on Stage 1 `all_causal_imu` to pinpoint which feature group
   actually drives `32.80%` (and `pos 0 = 37.98%`).
"""
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
import sys
from typing import Any

import numpy as np
from scipy.optimize import minimize
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.evaluation.information_screen import compute_prob_metrics  # noqa: E402
from src.models.er_aad_spatial import (  # noqa: E402
    compute_candidate_spatial_features,
    compute_egocentric_relative_azimuth,
)
from src.preprocessing.imu_preprocessing import (  # noqa: E402
    IMU_FEATURE_GROUPS,
    IMU_FEATURE_NAMES,
    IMU_GROUP_INDICES,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("er_aad_stage2_1")

ORACLE_SPEAKER_AZIMUTHS_DEG = np.array([-67.5, -22.5, 22.5, 67.5], dtype=np.float64)


def _softmax(x: np.ndarray) -> np.ndarray:
    z = x - np.max(x, axis=-1, keepdims=True)
    ez = np.exp(z)
    return ez / np.sum(ez, axis=-1, keepdims=True)


def _slots_to_canonical_batch(slot_logits: np.ndarray, spk_of_slot: np.ndarray) -> np.ndarray:
    n = slot_logits.shape[0]
    canon = np.empty_like(slot_logits, dtype=np.float64)
    canon[np.arange(n)[:, None], spk_of_slot] = slot_logits
    return canon


def _cluster_bootstrap_delta(
    diff_per_win: np.ndarray,
    groups: np.ndarray,
    n_boot: int = 2000,
    seed: int = 42,
) -> tuple[float, float, float]:
    rng = np.random.default_rng(int(seed))
    ug = np.unique(groups)
    g_map = {g: np.where(groups == g)[0] for g in ug}
    g_means = np.array([float(np.mean(diff_per_win[g_map[g]])) for g in ug], dtype=np.float64)
    g_counts = np.array([len(g_map[g]) for g in ug], dtype=np.float64)
    obs = float(np.mean(diff_per_win))
    boots = np.empty(n_boot, dtype=np.float64)
    n_g = len(ug)
    for b in range(n_boot):
        idx = rng.integers(0, n_g, size=n_g)
        boots[b] = float(np.sum(g_means[idx] * g_counts[idx]) / np.sum(g_counts[idx]))
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return obs, float(lo), float(hi)


def _trial_30s_cum_acc(logits: np.ndarray, y: np.ndarray, trial_ids: np.ndarray) -> float:
    correct = 0
    tids = np.unique(trial_ids)
    for t in tids:
        m = trial_ids == t
        if int(np.argmax(logits[m].sum(axis=0))) == int(y[m][0]):
            correct += 1
    return float(correct / max(len(tids), 1))


def _load_frozen_eeg_outer_logits(eeg_logits_dir: Path, n_total: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    eeg_canon = np.zeros((n_total, 4), dtype=np.float64)
    y_spk = np.full(n_total, -1, dtype=np.int64)
    fold_of_win = np.full(n_total, -1, dtype=np.int64)
    seen = np.zeros(n_total, dtype=bool)
    for fnum in range(5):
        cands = sorted(eeg_logits_dir.glob(f"*fold_{fnum:02d}_logits.npz"))
        if not cands:
            raise FileNotFoundError(f"Missing fold_{fnum:02d}_logits.npz in {eeg_logits_dir}")
        z = np.load(cands[0], allow_pickle=True)
        m = z["split"] == "outer_test"
        g_idx = z["window_index"][m].astype(np.int64)
        perm = z["spk_of_slot"][m].astype(np.int64)
        true_slot = z["true_slot"][m].astype(np.int64)
        eeg_canon[g_idx] = _slots_to_canonical_batch(z["logits"][m].astype(np.float64), perm)
        y_spk[g_idx] = perm[np.arange(len(true_slot)), true_slot]
        fold_of_win[g_idx] = fnum
        seen[g_idx] = True
    if not np.all(seen):
        raise RuntimeError(f"Incomplete EEG outer_test coverage: {int(seen.sum())}/{n_total}")
    return eeg_canon, y_spk, fold_of_win


def _fit_direct_shared_fusion(
    eeg_lg_tr: np.ndarray,
    cand_x_tr: np.ndarray,
    y_tr: np.ndarray,
    *,
    l2_reg: float = 0.05,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fit `Z = Z_eeg + X_std @ w` directly with NO separate unregularized λ scalar."""
    n_f = cand_x_tr.shape[-1]
    mean = cand_x_tr.reshape(-1, n_f).mean(axis=0)
    std = np.maximum(cand_x_tr.reshape(-1, n_f).std(axis=0), 1e-6)
    xs = (cand_x_tr - mean) / std

    def _loss(w: np.ndarray) -> float:
        z = eeg_lg_tr + np.tensordot(xs, w, axes=([-1], [0]))
        z = z - np.max(z, axis=1, keepdims=True)
        lp = z - np.log(np.sum(np.exp(z), axis=1, keepdims=True))
        nll = -float(np.mean(lp[np.arange(len(y_tr)), y_tr]))
        return nll + l2_reg * float(np.sum(w * w))

    res = minimize(_loss, np.zeros(n_f, dtype=np.float64), method="L-BFGS-B")
    return res.x, mean, std


def _eval_direct_fusion_cv(
    name: str,
    eeg_lg: np.ndarray,
    cand_x: np.ndarray,
    y: np.ndarray,
    fold_of_win: np.ndarray,
    content_tid: np.ndarray,
    trial_ids: np.ndarray,
    win_pos: np.ndarray,
    *,
    l2_reg: float = 0.05,
    seed: int = 42,
) -> dict[str, Any]:
    fus_lg = eeg_lg.copy()
    w_folds = []
    for fnum in range(5):
        te = fold_of_win == fnum
        tr = ~te
        w, mean, std = _fit_direct_shared_fusion(eeg_lg[tr], cand_x[tr], y[tr], l2_reg=l2_reg)
        w_folds.append(np.round(w, 4).tolist())
        fus_lg[te] = eeg_lg[te] + np.tensordot((cand_x[te] - mean) / std, w, axes=([-1], [0]))

    eeg_ok = (np.argmax(eeg_lg, axis=1) == y).astype(np.float64)
    fus_ok = (np.argmax(fus_lg, axis=1) == y).astype(np.float64)
    d_acc, lo, hi = _cluster_bootstrap_delta(fus_ok - eeg_ok, content_tid, seed=seed)
    p_eeg = np.clip(_softmax(eeg_lg)[np.arange(len(y)), y], 1e-12, 1.0)
    p_fus = np.clip(_softmax(fus_lg)[np.arange(len(y)), y], 1e-12, 1.0)
    d_ce, ce_lo, ce_hi = _cluster_bootstrap_delta((-np.log2(p_eeg)) - (-np.log2(p_fus)), content_tid, seed=seed)
    return {
        "name": name,
        "acc_10s": round(float(np.mean(fus_ok)), 4),
        "acc_30s_cum": round(_trial_30s_cum_acc(fus_lg, y, trial_ids), 4),
        "pos0_acc": round(float(np.mean(fus_ok[win_pos == 0])), 4),
        "delta_acc": round(d_acc, 5),
        "delta_acc_ci95": [round(lo, 5), round(hi, 5)],
        "delta_ce_bits_gain": round(d_ce, 5),
        "delta_ce_ci95": [round(ce_lo, 5), round(ce_hi, 5)],
        "fixed": int(np.sum((eeg_ok == 0) & (fus_ok == 1))),
        "broken": int(np.sum((eeg_ok == 1) & (fus_ok == 0))),
        "net": int(np.sum((eeg_ok == 0) & (fus_ok == 1)) - np.sum((eeg_ok == 1) & (fus_ok == 0))),
        "fold_weights_std_space": w_folds,
    }


def _nested_room_imu_late_fusion(
    eeg_lg: np.ndarray,
    X_imu: np.ndarray,
    y: np.ndarray,
    valid: np.ndarray,
    fold_of_win: np.ndarray,
    content_tid: np.ndarray,
    trial_ids: np.ndarray,
    win_pos: np.ndarray,
    *,
    C: float = 0.1,
    seed: int = 42,
) -> dict[str, Any]:
    """Nested inner-OOF Room-IMU logistic regression inside each outer train fold (no IMU stacking leakage)."""
    fus_lg = eeg_lg.copy()
    alphas = []
    for f_out in range(5):
        te_out = fold_of_win == f_out
        tr_out = ~te_out
        inner_folds = [g for g in range(5) if g != f_out]

        # Build strictly nested inner-OOF IMU logits on `tr_out`
        inner_imu_lg = np.zeros_like(eeg_lg)
        for g_val in inner_folds:
            in_te = (fold_of_win == g_val) & valid
            in_tr = tr_out & (fold_of_win != g_val) & valid
            sc_i = StandardScaler().fit(X_imu[in_tr])
            clf_i = LogisticRegression(C=C, max_iter=2000, random_state=seed).fit(sc_i.transform(X_imu[in_tr]), y[in_tr])
            inner_imu_lg[in_te] = clf_i.decision_function(sc_i.transform(X_imu[in_te]))

        # Select fusion weight alpha strictly on nested inner-OOF predictions
        tr_v = tr_out & valid
        best_a, best_ce = 0.0, 1e9
        for a in np.linspace(0.0, 1.0, 41):
            ce = compute_prob_metrics((1.0 - a) * eeg_lg[tr_v] + a * inner_imu_lg[tr_v], y[tr_v])["ce_bits"]
            if ce < best_ce:
                best_ce, best_a = ce, float(a)
        alphas.append(round(best_a, 3))

        # Fit outer-train IMU model and evaluate on outer-test
        sc_o = StandardScaler().fit(X_imu[tr_v])
        clf_o = LogisticRegression(C=C, max_iter=2000, random_state=seed).fit(sc_o.transform(X_imu[tr_v]), y[tr_v])
        te_v = te_out & valid
        te_imu_lg = clf_o.decision_function(sc_o.transform(X_imu[te_v]))
        fus_lg[te_v] = (1.0 - best_a) * eeg_lg[te_v] + best_a * te_imu_lg

    eeg_ok = (np.argmax(eeg_lg, axis=1) == y).astype(np.float64)
    fus_ok = (np.argmax(fus_lg, axis=1) == y).astype(np.float64)
    d_acc, lo, hi = _cluster_bootstrap_delta(fus_ok - eeg_ok, content_tid, seed=seed)
    p_eeg = np.clip(_softmax(eeg_lg)[np.arange(len(y)), y], 1e-12, 1.0)
    p_fus = np.clip(_softmax(fus_lg)[np.arange(len(y)), y], 1e-12, 1.0)
    d_ce, ce_lo, ce_hi = _cluster_bootstrap_delta((-np.log2(p_eeg)) - (-np.log2(p_fus)), content_tid, seed=seed)
    return {
        "name": "NestedIMU_RoomIMU_LateFusion",
        "alphas": alphas,
        "acc_10s": round(float(np.mean(fus_ok)), 4),
        "acc_30s_cum": round(_trial_30s_cum_acc(fus_lg, y, trial_ids), 4),
        "pos0_acc": round(float(np.mean(fus_ok[win_pos == 0])), 4),
        "pos_accs": {f"pos_{wp}": round(float(np.mean(fus_ok[win_pos == wp])), 4) for wp in range(5)},
        "delta_acc": round(d_acc, 5),
        "delta_acc_ci95": [round(lo, 5), round(hi, 5)],
        "delta_ce_bits_gain": round(d_ce, 5),
        "delta_ce_ci95": [round(ce_lo, 5), round(ce_hi, 5)],
        "fixed": int(np.sum((eeg_ok == 0) & (fus_ok == 1))),
        "broken": int(np.sum((eeg_ok == 1) & (fus_ok == 0))),
        "net": int(np.sum((eeg_ok == 0) & (fus_ok == 1)) - np.sum((eeg_ok == 1) & (fus_ok == 0))),
        "note": "IMU stacking is strictly nested inside outer_train; frozen EEG logits are from the 5 saved outer-fold checkpoints.",
    }


def main() -> None:
    p = argparse.ArgumentParser(description="ER-AAD Stage 2.1: Factorisation & Nested IMU Ablation")
    p.add_argument("--eeg-logits-dir", required=True)
    p.add_argument("--imu-stage1-dir", default="/kaggle/working/imu_stage1_audit")
    p.add_argument("--l2-reg", type=float, default=0.05)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out-dir", default="/kaggle/working/er_aad_stage2_1")
    args = p.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    z_imu = np.load(Path(args.imu_stage1_dir) / "imu_stage1_features.npz", allow_pickle=True)
    X_imu = z_imu["X"].astype(np.float64)
    y_imu = z_imu["y"].astype(np.int64)
    valid = z_imu["valid"].astype(bool)
    content_tid = z_imu["content_tid"].astype(str)
    trial_ids = z_imu["trial_id_num"].astype(np.int64)
    win_pos = z_imu["win_pos"].astype(np.int64)

    eeg_lg, y_eeg, fold_of_win = _load_frozen_eeg_outer_logits(Path(args.eeg_logits_dir), len(y_imu))
    assert np.array_equal(y_eeg, y_imu)

    # 1. Leave-one-feature-group-out ablation of Stage 1 `all_causal_imu` (IMU-only)
    print("\n=== EXP A: LEAVE-ONE-GROUP-OUT ABLATION (Stage 1 IMU-only, 5-fold Within) ===")
    logo_res: dict[str, Any] = {}
    all_idx = np.arange(X_imu.shape[1], dtype=np.int64)
    for drop_name in ["NONE"] + list(IMU_FEATURE_GROUPS.keys()):
        keep_idx = all_idx if drop_name == "NONE" else np.setdiff1d(all_idx, IMU_GROUP_INDICES[drop_name])
        preds = np.zeros(len(y_imu), dtype=np.int64)
        for fnum in range(5):
            te = (fold_of_win == fnum) & valid
            tr = (fold_of_win != fnum) & valid
            sc = StandardScaler().fit(X_imu[tr][:, keep_idx])
            clf = LogisticRegression(C=0.1, max_iter=2000, random_state=args.seed).fit(
                sc.transform(X_imu[tr][:, keep_idx]), y_imu[tr]
            )
            preds[te] = clf.predict(sc.transform(X_imu[te][:, keep_idx]))
        acc_all = float(np.mean(preds[valid] == y_imu[valid]))
        acc_p0 = float(np.mean(preds[valid & (win_pos == 0)] == y_imu[valid & (win_pos == 0)]))
        logo_res[f"drop_{drop_name}"] = {"acc_10s": round(acc_all, 4), "pos0_acc": round(acc_p0, 4)}
        print(f"  drop={drop_name:16s} | n_f={len(keep_idx):2d} | 10s={acc_all:.4f} | pos0={acc_p0:.4f}")

    # 2. Build factorised Oracle-DOA tensors for BOTH yaw signs (+psi and -psi)
    fidx = {name: i for i, name in enumerate(IMU_FEATURE_NAMES)}
    theta_w = np.broadcast_to(ORACLE_SPEAKER_AZIMUTHS_DEG[None, :], (len(y_imu), 4))
    stat_mask = (~valid) | (X_imu[:, fidx["stationary_frac"]] >= 0.95)
    valid_gate = valid.astype(np.float64)[:, None, None]
    motion_gate = (~stat_mask).astype(np.float64)[:, None, None]

    print(f"\n=== EXP B-E: FACTORISED ER-AAD (EEG 10s={float(np.mean(np.argmax(eeg_lg,1)==y_eeg)):.4f}, pos0={float(np.mean(np.argmax(eeg_lg[win_pos==0],1)==y_eeg[win_pos==0])):.4f}) ===")
    factor_results = []
    for sign_label, sign in (("+psi", 1.0), ("-psi", -1.0)):
        psi_prev = sign * X_imu[:, fidx["yaw_from_t0_start_deg"]]
        psi_curr = sign * X_imu[:, fidx["yaw_from_t0_end_deg"]]
        omega = sign * X_imu[:, fidx["yaw_slope_dps"]]
        d_prev = compute_egocentric_relative_azimuth(theta_w, psi_prev[:, None])
        d_curr = compute_egocentric_relative_azimuth(theta_w, psi_curr[:, None])
        raw_f = compute_candidate_spatial_features(d_prev, d_curr, omega[:, None], valid.astype(np.float64)[:, None])
        # Static spatial features: [sin, cos, |Δθ|] gated ONLY by sensor validity
        x_static = raw_f[:, :, [0, 1, 3]] * valid_gate
        # Dynamic motion features: [angular_progress, turn_alignment] gated by ~stationary & valid
        x_motion = raw_f[:, :, [2, 4]] * motion_gate
        x_both = np.concatenate([x_static, x_motion], axis=-1)

        for label, xt in (
            (f"StaticSpatial({sign_label})", x_static),
            (f"DynamicMotion({sign_label})", x_motion),
            (f"FactorisedER_AAD({sign_label})", x_both),
        ):
            r = _eval_direct_fusion_cv(
                label, eeg_lg, xt, y_eeg, fold_of_win, content_tid, trial_ids, win_pos, l2_reg=args.l2_reg, seed=args.seed
            )
            factor_results.append(r)
            print(
                f"  {r['name']:28s} | 10s={r['acc_10s']:.4f} (Δ={r['delta_acc']:+.4f} CI={r['delta_acc_ci95']}) | "
                f"30s={r['acc_30s_cum']:.4f} | pos0={r['pos0_acc']:.4f} | ΔCE={r['delta_ce_bits_gain']:+.4f} | "
                f"net={r['net']:+d}"
            )

    # 3. Nested-IMU Room-IMU late fusion reference
    res_nested_room = _nested_room_imu_late_fusion(
        eeg_lg, X_imu, y_eeg, valid, fold_of_win, content_tid, trial_ids, win_pos, seed=args.seed
    )
    print(
        f"  {res_nested_room['name']:28s} | 10s={res_nested_room['acc_10s']:.4f} "
        f"(Δ={res_nested_room['delta_acc']:+.4f} CI={res_nested_room['delta_acc_ci95']}) | "
        f"30s={res_nested_room['acc_30s_cum']:.4f} | pos0={res_nested_room['pos0_acc']:.4f} | "
        f"ΔCE={res_nested_room['delta_ce_bits_gain']:+.4f} | net={res_nested_room['net']:+d} | "
        f"alphas={res_nested_room['alphas']}"
    )

    out = {
        "leave_one_group_out_imu_only": logo_res,
        "factorised_er_aad": factor_results,
        "nested_room_imu_late_fusion": res_nested_room,
    }
    (out_dir / "er_aad_stage2_1_summary.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    logger.info("Saved Stage 2.1 summary -> %s", out_dir / "er_aad_stage2_1_summary.json")


if __name__ == "__main__":
    main()
