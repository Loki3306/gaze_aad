"""ER-AAD Stage 2: Oracle-DOA Egocentric Spatial Prior + Frozen H1b-Causal v2 Late Fusion.

Evaluates candidate-shared, coordinate-invariant egocentric spatial scoring (`Δθ_k = wrap(θ_k^W - ψ)`)
with bounded reliability-gated late fusion on top of frozen `H1b-Causal v2` EEG logits across all
8,000 windows / 1,600 trials (5 official content-disjoint within-subject folds).

Explicit scientific framing:
- Uses MAESTRO's known speaker azimuths (`-67.5, -22.5, +22.5, +67.5 deg`) as an **Oracle-DOA
  geometric proxy** (NOT a real microphone-array beamformer).
- Compares three systems on identical windows:
  1. Frozen `H1b-Causal v2` EEG-only baseline (`0` IMU).
  2. **ER-AAD Oracle-DOA** (candidate-shared 6-feature scorer, zero speaker-ID parameters,
     bounded `λ(t) <= λ_max`, exact EEG-only fallback on missing/stationary IMU).
  3. **Non-invariant Room-IMU Reference** (Stage 1 `all_causal_imu` late fusion) to honestly
     separate layout-invariant `Δθ_k` gains from room-layout memorization.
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

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.evaluation.information_screen import compute_prob_metrics  # noqa: E402
from src.models.er_aad_spatial import (  # noqa: E402
    ER_AAD_CANDIDATE_FEATURE_NAMES,
    SharedCandidateSpatialScorer,
    compute_candidate_spatial_features,
    compute_egocentric_relative_azimuth,
    reliability_gated_late_fusion,
)
from src.preprocessing.imu_preprocessing import IMU_FEATURE_NAMES  # noqa: E402

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("er_aad_stage2")

ORACLE_SPEAKER_AZIMUTHS_DEG = np.array([-67.5, -22.5, 22.5, 67.5], dtype=np.float64)


def _softmax(x: np.ndarray) -> np.ndarray:
    z = x - np.max(x, axis=-1, keepdims=True)
    ez = np.exp(z)
    return ez / np.sum(ez, axis=-1, keepdims=True)


def _slots_to_canonical_batch(slot_logits: np.ndarray, spk_of_slot: np.ndarray) -> np.ndarray:
    n, k = slot_logits.shape
    canon = np.empty_like(slot_logits, dtype=np.float64)
    rows = np.arange(n)[:, None]
    canon[rows, spk_of_slot] = slot_logits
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
        cum = logits[m].sum(axis=0)
        if int(np.argmax(cum)) == int(y[m][0]):
            correct += 1
    return float(correct / max(len(tids), 1))


def _fit_shared_scorer_and_lambda(
    eeg_lg_tr: np.ndarray,
    cand_feats_tr: np.ndarray,
    q_tr: np.ndarray,
    stat_tr: np.ndarray,
    y_tr: np.ndarray,
    *,
    lambda_max: float = 0.5,
    l2_reg: float = 1e-2,
) -> tuple[SharedCandidateSpatialScorer, float]:
    """Fit shared 6-parameter candidate scorer + bounded lambda via L-BFGS-B minimizing NLL."""
    n_f = cand_feats_tr.shape[-1]
    # Standardize candidate features strictly on training fold
    f_mean = cand_feats_tr.reshape(-1, n_f).mean(axis=0)
    f_std = np.maximum(cand_feats_tr.reshape(-1, n_f).std(axis=0), 1e-6)
    x_tr = (cand_feats_tr - f_mean) / f_std
    # Effective gate factor per window (0 when missing/stationary)
    gate_tr = np.where(stat_tr, 0.0, np.clip(q_tr, 0.0, 1.0))[:, None]  # (N, 1)

    def _loss(params: np.ndarray) -> float:
        w = params[:n_f]
        # Sigmoid maps unconstrained u -> (0, lambda_max)
        lam = lambda_max / (1.0 + np.exp(-np.clip(params[n_f], -10.0, 10.0)))
        s = np.tensordot(x_tr, w, axes=([-1], [0]))  # (N, K)
        z = eeg_lg_tr + (lam * gate_tr) * s
        z = z - np.max(z, axis=1, keepdims=True)
        log_p = z - np.log(np.sum(np.exp(z), axis=1, keepdims=True))
        nll = -float(np.mean(log_p[np.arange(len(y_tr)), y_tr]))
        reg = l2_reg * float(np.sum(w * w))
        return nll + reg

    res = minimize(_loss, np.zeros(n_f + 1, dtype=np.float64), method="L-BFGS-B")
    w_std = res.x[:n_f]
    lam = float(lambda_max / (1.0 + np.exp(-np.clip(res.x[n_f], -10.0, 10.0))))
    # Fold standardization back into raw weights (note: constant shift cancels across K candidates in softmax!)
    w_raw = w_std / f_std
    return SharedCandidateSpatialScorer(w_raw), lam


def _load_frozen_eeg_outer_logits(eeg_logits_dir: Path, n_total: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load outer_test canonical speaker logits `(N, 4)`, true speaker `(N,)`, and fold `(N,)`."""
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
        slot_lg = z["logits"][m].astype(np.float64)
        perm = z["spk_of_slot"][m].astype(np.int64)
        true_slot = z["true_slot"][m].astype(np.int64)
        canon_lg = _slots_to_canonical_batch(slot_lg, perm)
        true_canon = perm[np.arange(len(true_slot)), true_slot]
        eeg_canon[g_idx] = canon_lg
        y_spk[g_idx] = true_canon
        fold_of_win[g_idx] = fnum
        seen[g_idx] = True
    if not np.all(seen):
        raise RuntimeError(f"Incomplete EEG outer_test coverage: {int(seen.sum())}/{n_total}")
    return eeg_canon, y_spk, fold_of_win


def _summarize_vs_eeg(
    name: str,
    eeg_lg: np.ndarray,
    fus_lg: np.ndarray,
    y: np.ndarray,
    content_groups: np.ndarray,
    trial_ids: np.ndarray,
    subjects: np.ndarray,
    win_pos: np.ndarray,
    n_boot: int = 2000,
    seed: int = 42,
) -> dict[str, Any]:
    eeg_m = compute_prob_metrics(eeg_lg, y)
    fus_m = compute_prob_metrics(fus_lg, y)
    eeg_ok = (np.argmax(eeg_lg, axis=1) == y).astype(np.float64)
    fus_ok = (np.argmax(fus_lg, axis=1) == y).astype(np.float64)
    fixed = int(np.sum((eeg_ok == 0) & (fus_ok == 1)))
    broken = int(np.sum((eeg_ok == 1) & (fus_ok == 0)))
    d_acc, d_acc_lo, d_acc_hi = _cluster_bootstrap_delta(fus_ok - eeg_ok, content_groups, n_boot=n_boot, seed=seed)

    p_eeg = np.clip(_softmax(eeg_lg)[np.arange(len(y)), y], 1e-12, 1.0)
    p_fus = np.clip(_softmax(fus_lg)[np.arange(len(y)), y], 1e-12, 1.0)
    ce_gain_win = (-np.log2(p_eeg)) - (-np.log2(p_fus))
    d_ce, d_ce_lo, d_ce_hi = _cluster_bootstrap_delta(ce_gain_win, content_groups, n_boot=n_boot, seed=seed)

    pos_accs = {f"pos_{wp}": round(float(np.mean(fus_ok[win_pos == wp])), 4) for wp in range(5)}
    subj_deltas = [
        float(np.mean(fus_ok[subjects == s]) - np.mean(eeg_ok[subjects == s])) for s in np.unique(subjects)
    ]
    return {
        "name": name,
        "acc_10s": round(fus_m["accuracy"], 4),
        "acc_30s_cum": round(_trial_30s_cum_acc(fus_lg, y, trial_ids), 4),
        "ce_bits": round(fus_m["ce_bits"], 4),
        "skill_bits": round(2.0 - fus_m["ce_bits"], 4),
        "brier": round(fus_m["brier_score"], 4),
        "fixed_count": fixed,
        "broken_count": broken,
        "net_gain_windows": fixed - broken,
        "delta_acc": round(d_acc, 5),
        "delta_acc_ci95": [round(d_acc_lo, 5), round(d_acc_hi, 5)],
        "delta_ce_bits_gain": round(d_ce, 5),
        "delta_ce_ci95": [round(d_ce_lo, 5), round(d_ce_hi, 5)],
        "subjects_improved": int(sum(d > 0 for d in subj_deltas)),
        "subjects_regressed": int(sum(d < 0 for d in subj_deltas)),
        "pos_accs": pos_accs,
        "eeg_ref_acc_10s": round(eeg_m["accuracy"], 4),
        "eeg_ref_acc_30s_cum": round(_trial_30s_cum_acc(eeg_lg, y, trial_ids), 4),
    }


def main() -> None:
    p = argparse.ArgumentParser(description="ER-AAD Stage 2: Oracle-DOA egocentric fusion with frozen H1b-Causal v2.")
    p.add_argument("--eeg-logits-dir", required=True, help="Dir containing exported H1b-Causal v2 fold_XX_logits.npz")
    p.add_argument("--imu-stage1-dir", default="/kaggle/working/imu_stage1_audit")
    p.add_argument("--lambda-max", type=float, default=0.5)
    p.add_argument("--stationary-thresh", type=float, default=0.95, help="Treat window as stationary if stationary_frac >= thresh")
    p.add_argument("--doa-noise-std-deg", type=float, default=15.0, help="Synthetic DOA noise std for robustness test")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out-dir", default="/kaggle/working/er_aad_stage2_oracle_doa")
    args = p.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    imu_dir = Path(args.imu_stage1_dir)

    z_imu = np.load(imu_dir / "imu_stage1_features.npz", allow_pickle=True)
    X_imu = z_imu["X"].astype(np.float64)
    y_imu = z_imu["y"].astype(np.int64)
    valid = z_imu["valid"].astype(bool)
    subjects = z_imu["subject"].astype(np.int64)
    content_tid = z_imu["content_tid"].astype(str)
    trial_ids = z_imu["trial_id_num"].astype(np.int64)
    win_pos = z_imu["win_pos"].astype(np.int64)
    n_total = len(y_imu)

    eeg_lg, y_eeg, fold_of_win = _load_frozen_eeg_outer_logits(Path(args.eeg_logits_dir), n_total)
    assert np.array_equal(y_eeg, y_imu), "Label alignment mismatch between frozen EEG logits and IMU Stage 1 features!"

    # Extract causal heading trajectory & quality from IMU Stage 1 features
    fidx = {name: i for i, name in enumerate(IMU_FEATURE_NAMES)}
    psi_prev = X_imu[:, fidx["yaw_from_t0_start_deg"]]
    psi_curr = X_imu[:, fidx["yaw_from_t0_end_deg"]]
    omega_dps = X_imu[:, fidx["yaw_slope_dps"]]
    stat_frac = X_imu[:, fidx["stationary_frac"]]
    # Reliability q in [0, 1]: 0 when IMU missing, scales with non-stationarity
    q_win = np.where(valid, np.clip(1.0 - stat_frac, 0.0, 1.0), 0.0)
    stationary_mask = (~valid) | (stat_frac >= float(args.stationary_thresh))

    # Build Oracle-DOA egocentric candidate features `(N, 4, 6)`
    theta_w = np.broadcast_to(ORACLE_SPEAKER_AZIMUTHS_DEG[None, :], (n_total, 4))
    d_prev = compute_egocentric_relative_azimuth(theta_w, psi_prev[:, None])
    d_curr = compute_egocentric_relative_azimuth(theta_w, psi_curr[:, None])
    cand_feats = compute_candidate_spatial_features(d_prev, d_curr, omega_dps[:, None], q_win[:, None])

    # Cross-fitted ER-AAD Oracle-DOA fusion (strictly out-of-fold)
    er_aad_lg = eeg_lg.copy()
    fold_scorers: dict[int, tuple[SharedCandidateSpatialScorer, float]] = {}
    for fnum in range(5):
        te = fold_of_win == fnum
        tr = ~te
        scorer, lam = _fit_shared_scorer_and_lambda(
            eeg_lg[tr], cand_feats[tr], q_win[tr], stationary_mask[tr], y_eeg[tr], lambda_max=args.lambda_max
        )
        fold_scorers[fnum] = (scorer, lam)
        s_te = scorer.score(cand_feats[te])
        er_aad_lg[te] = reliability_gated_late_fusion(
            eeg_lg[te], s_te, q_win[te], lambda_max=lam, stationary_mask=stationary_mask[te]
        )

    res_er_aad = _summarize_vs_eeg(
        "ER-AAD_OracleDOA_Shared", eeg_lg, er_aad_lg, y_eeg, content_tid, trial_ids, subjects, win_pos, seed=args.seed
    )

    # Perturbation test: noisy DOA (simulating realistic +/- 15 deg beamformer localization error)
    rng = np.random.default_rng(args.seed)
    theta_noisy = theta_w + rng.normal(0.0, float(args.doa_noise_std_deg), size=theta_w.shape)
    cand_noisy = compute_candidate_spatial_features(
        compute_egocentric_relative_azimuth(theta_noisy, psi_prev[:, None]),
        compute_egocentric_relative_azimuth(theta_noisy, psi_curr[:, None]),
        omega_dps[:, None],
        q_win[:, None],
    )
    er_noisy_lg = eeg_lg.copy()
    for fnum in range(5):
        te = fold_of_win == fnum
        scorer, lam = fold_scorers[fnum]
        er_noisy_lg[te] = reliability_gated_late_fusion(
            eeg_lg[te], scorer.score(cand_noisy[te]), q_win[te], lambda_max=lam, stationary_mask=stationary_mask[te]
        )
    res_noisy = _summarize_vs_eeg(
        f"ER-AAD_NoisyDOA_{args.doa_noise_std_deg:g}deg",
        eeg_lg, er_noisy_lg, y_eeg, content_tid, trial_ids, subjects, win_pos, seed=args.seed,
    )

    # Negative control: same_subj_diff_trial donor IMU (frozen ER-AAD scorers)
    er_ssdt_lg = eeg_lg.copy()
    donor_idx = np.arange(n_total)
    for s in np.unique(subjects):
        s_tids = np.unique(trial_ids[subjects == s])
        t_y = {int(t): int(y_eeg[trial_ids == t][0]) for t in s_tids}
        for dt in s_tids:
            donors = [int(t) for t in s_tids if t_y[int(t)] != t_y[int(dt)]]
            if donors:
                st = donors[int(rng.integers(0, len(donors)))]
                src_i = np.where(trial_ids == st)[0]
                dst_i = np.where(trial_ids == dt)[0]
                if len(src_i) == len(dst_i):
                    donor_idx[dst_i] = src_i
    for fnum in range(5):
        te = fold_of_win == fnum
        scorer, lam = fold_scorers[fnum]
        er_ssdt_lg[te] = reliability_gated_late_fusion(
            eeg_lg[te],
            scorer.score(cand_feats[donor_idx[te]]),
            q_win[donor_idx[te]],
            lambda_max=lam,
            stationary_mask=stationary_mask[donor_idx[te]],
        )
    res_ssdt = _summarize_vs_eeg(
        "ER-AAD_NegCtrl_SameSubjDiffTrial",
        eeg_lg, er_ssdt_lg, y_eeg, content_tid, trial_ids, subjects, win_pos, seed=args.seed,
    )

    # Non-invariant Room-IMU reference (Stage 1 all_causal_imu late fusion)
    ref_imu_p = imu_dir / "imu_stage1_all_causal_imu_oof_logits.npz"
    res_room_ref = None
    if ref_imu_p.exists():
        imu_lg = np.load(ref_imu_p, allow_pickle=True)["logits"].astype(np.float64)
        fus_room = eeg_lg.copy()
        for fnum in range(5):
            te = fold_of_win == fnum
            tr = (~te) & valid
            best_a, best_ce = 0.0, 1e9
            for a in np.linspace(0.0, 1.0, 41):
                ce = compute_prob_metrics((1.0 - a) * eeg_lg[tr] + a * imu_lg[tr], y_eeg[tr])["ce_bits"]
                if ce < best_ce:
                    best_ce, best_a = ce, float(a)
            te_v = te & valid
            fus_room[te_v] = (1.0 - best_a) * eeg_lg[te_v] + best_a * imu_lg[te_v]
        res_room_ref = _summarize_vs_eeg(
            "Ref_NonInvariant_RoomIMU_LateFusion",
            eeg_lg, fus_room, y_eeg, content_tid, trial_ids, subjects, win_pos, seed=args.seed,
        )

    out = {
        "feature_names": list(ER_AAD_CANDIDATE_FEATURE_NAMES),
        "fold_lambdas": {f"fold_{f:02d}": round(fold_scorers[f][1], 4) for f in range(5)},
        "er_aad_oracle_doa": res_er_aad,
        "er_aad_noisy_doa": res_noisy,
        "er_aad_negctrl_ssdt": res_ssdt,
        "room_imu_non_invariant_ref": res_room_ref,
    }
    (out_dir / "er_aad_stage2_summary.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("\n=== ER-AAD STAGE 2: ORACLE-DOA + FROZEN H1b-CAUSAL v2 FUSION ===")
    print(f"Frozen EEG Baseline : 10s={res_er_aad['eeg_ref_acc_10s']:.4f} | 30s={res_er_aad['eeg_ref_acc_30s_cum']:.4f}")
    for r in [res_er_aad, res_noisy, res_ssdt, res_room_ref]:
        if r is None:
            continue
        print(
            f"{r['name']:36s} | 10s={r['acc_10s']:.4f} (Δ={r['delta_acc']:+.4f} CI={r['delta_acc_ci95']}) | "
            f"30s={r['acc_30s_cum']:.4f} | ΔCE={r['delta_ce_bits_gain']:+.4f} | "
            f"fix={r['fixed_count']} brk={r['broken_count']} net={r['net_gain_windows']:+d} | "
            f"subj={r['subjects_improved']}/16"
        )
    print("Fold learned lambdas:", out["fold_lambdas"])


if __name__ == "__main__":
    main()
