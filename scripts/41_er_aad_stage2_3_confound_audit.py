"""ER-AAD Stage 2.3: Initial Pose & Gyroscope Confound Audit.

Fast CPU-only audit (reuses cached `imu_stage1_features.npz`, `stage2_2_yaw_vel_stats.npz`,
and exported `H1b-Causal v2` logits) to answer:
1. Does `ExpA_InitialPoseOnly` (starting posture from `pos 0`) already carry the signal?
2. Does `RawGyro` (`ExpB` / `ExpD`) outperform bias-corrected `CorrGyro` (`ExpC` / `ExpE`)
   with a paired `D - E` 95% content-cluster CI?
3. What is the **paired 30 s content-cluster 95% CI** for `StaticDOA(-psi)` vs frozen EEG-only?
4. Per-participant gyroscope bias analysis (`gy_raw` vs `gy_corr` mean/std across S01..S16).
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
    compute_candidate_spatial_features,
    compute_egocentric_relative_azimuth,
)
from src.preprocessing.imu_preprocessing import IMU_FEATURE_NAMES  # noqa: E402

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("er_aad_stage2_3")

ORACLE_SPEAKER_AZIMUTHS_DEG = np.array([-67.5, -22.5, 22.5, 67.5], dtype=np.float64)


def _slots_to_canonical_batch(slot_logits: np.ndarray, spk_of_slot: np.ndarray) -> np.ndarray:
    n = slot_logits.shape[0]
    canon = np.empty_like(slot_logits, dtype=np.float64)
    canon[np.arange(n)[:, None], spk_of_slot] = slot_logits
    return canon


def _cluster_bootstrap_delta(diff: np.ndarray, groups: np.ndarray, n_boot: int = 2000, seed: int = 42) -> tuple[float, float, float]:
    rng = np.random.default_rng(int(seed))
    ug = np.unique(groups)
    g_map = {g: np.where(groups == g)[0] for g in ug}
    g_means = np.array([float(np.mean(diff[g_map[g]])) for g in ug], dtype=np.float64)
    g_counts = np.array([len(g_map[g]) for g in ug], dtype=np.float64)
    obs = float(np.mean(diff))
    boots = np.empty(n_boot, dtype=np.float64)
    n_g = len(ug)
    for b in range(n_boot):
        idx = rng.integers(0, n_g, size=n_g)
        boots[b] = float(np.sum(g_means[idx] * g_counts[idx]) / np.sum(g_counts[idx]))
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return obs, float(lo), float(hi)


def _trial_30s_cum_ok(logits: np.ndarray, y: np.ndarray, trial_ids: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    tids = np.unique(trial_ids)
    ok = np.zeros(len(tids), dtype=np.float64)
    for i, t in enumerate(tids):
        m = trial_ids == t
        ok[i] = float(int(np.argmax(logits[m].sum(axis=0))) == int(y[m][0]))
    return ok, tids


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
        raise RuntimeError(f"Incomplete EEG coverage: {int(seen.sum())}/{n_total}")
    return eeg_canon, y_spk, fold_of_win


def _fit_direct_fusion(eeg_tr: np.ndarray, x_tr: np.ndarray, y_tr: np.ndarray, l2_reg: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n_f = x_tr.shape[-1]
    mean = x_tr.reshape(-1, n_f).mean(axis=0)
    std = np.maximum(x_tr.reshape(-1, n_f).std(axis=0), 1e-6)
    xs = (x_tr - mean) / std

    def _loss(w: np.ndarray) -> float:
        z = eeg_tr + np.tensordot(xs, w, axes=([-1], [0]))
        z = z - np.max(z, axis=1, keepdims=True)
        lp = z - np.log(np.sum(np.exp(z), axis=1, keepdims=True))
        return -float(np.mean(lp[np.arange(len(y_tr)), y_tr])) + l2_reg * float(np.sum(w * w))

    res = minimize(_loss, np.zeros(n_f, dtype=np.float64), method="L-BFGS-B")
    return res.x, mean, std


def _run_cv_fusion(eeg_lg: np.ndarray, cand_x: np.ndarray, y: np.ndarray, fold_of_win: np.ndarray, l2_reg: float) -> np.ndarray:
    fus_lg = eeg_lg.copy()
    for fnum in range(5):
        te = fold_of_win == fnum
        tr = ~te
        w, mean, std = _fit_direct_fusion(eeg_lg[tr], cand_x[tr], y[tr], l2_reg=l2_reg)
        fus_lg[te] = eeg_lg[te] + np.tensordot((cand_x[te] - mean) / std, w, axes=([-1], [0]))
    return fus_lg


def _run_cv_initial_pose_imu_only(
    X_pose: np.ndarray,
    y: np.ndarray,
    valid: np.ndarray,
    fold_of_win: np.ndarray,
    win_pos: np.ndarray,
    content_tid: np.ndarray,
    seed: int = 42,
) -> dict[str, Any]:
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    preds = np.zeros(len(y), dtype=np.int64)
    for fnum in range(5):
        te = (fold_of_win == fnum) & valid
        tr = (fold_of_win != fnum) & valid
        sc = StandardScaler().fit(X_pose[tr])
        clf = LogisticRegression(C=0.1, max_iter=2000, random_state=seed).fit(sc.transform(X_pose[tr]), y[tr])
        preds[te] = clf.predict(sc.transform(X_pose[te]))
    ok = (preds == y).astype(np.float64)
    acc, lo, hi = _cluster_bootstrap_delta(ok[valid], content_tid[valid], seed=seed)
    return {
        "acc_10s": round(acc, 4),
        "ci95_10s": [round(lo, 4), round(hi, 4)],
        "pos0_acc": round(float(np.mean(ok[valid & (win_pos == 0)])), 4),
        "pos1_4_acc": round(float(np.mean(ok[valid & (win_pos >= 1)])), 4),
    }


def main() -> None:
    p = argparse.ArgumentParser(description="ER-AAD Stage 2.3: Initial Pose & Gyroscope Confound Audit")
    p.add_argument("--eeg-logits-dir", required=True)
    p.add_argument("--imu-stage1-dir", default="/kaggle/working/imu_stage1_audit")
    p.add_argument("--stage2-2-dir", default="/kaggle/working/er_aad_stage2_2")
    p.add_argument("--l2-reg", type=float, default=0.05)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out-dir", default="/kaggle/working/er_aad_stage2_3")
    args = p.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    z1 = np.load(Path(args.imu_stage1_dir) / "imu_stage1_features.npz", allow_pickle=True)
    z2 = np.load(Path(args.stage2_2_dir) / "stage2_2_yaw_vel_stats.npz", allow_pickle=False)
    X_s1 = z1["X"].astype(np.float64)
    y_imu = z1["y"].astype(np.int64)
    content_tid = z1["content_tid"].astype(str)
    trial_ids = z1["trial_id_num"].astype(np.int64)
    subjects = z1["subject"].astype(np.int64)
    win_pos = z1["win_pos"].astype(np.int64)
    valid = z2["valid"].astype(bool)
    n_total = len(y_imu)

    eeg_lg, y_eeg, fold_of_win = _load_frozen_eeg_outer_logits(Path(args.eeg_logits_dir), n_total)
    assert np.array_equal(y_eeg, y_imu)

    # 1. Per-participant gyroscope bias analysis (gy_raw_mean vs gy_corr_mean)
    gy_raw_mean = z2["gy_raw_q"][:, 0].astype(np.float64)
    gy_corr_mean = z2["gy_corr_q"][:, 0].astype(np.float64)
    print("\n=== PER-PARTICIPANT GYROSCOPE BIAS ANALYSIS (S01..S16) ===")
    print(f"{'Subj':>4s} | {'raw_mean':>9s} {'raw_std':>8s} | {'corr_mean':>9s} {'corr_std':>8s} | {'r(raw,y)':>8s} {'r(corr,y)':>9s}")
    print("-" * 74)
    bias_rows = []
    for s in range(1, 17):
        m = (subjects == s) & valid
        r_raw = float(np.corrcoef(gy_raw_mean[m], y_eeg[m])[0, 1]) if np.std(gy_raw_mean[m]) > 1e-12 else 0.0
        r_corr = float(np.corrcoef(gy_corr_mean[m], y_eeg[m])[0, 1]) if np.std(gy_corr_mean[m]) > 1e-12 else 0.0
        row = {
            "subject": f"S{s:02d}",
            "raw_mean": round(float(np.mean(gy_raw_mean[m])), 3),
            "raw_std": round(float(np.std(gy_raw_mean[m])), 3),
            "corr_mean": round(float(np.mean(gy_corr_mean[m])), 3),
            "corr_std": round(float(np.std(gy_corr_mean[m])), 3),
            "corr_raw_with_label": round(r_raw, 4),
            "corr_corr_with_label": round(r_corr, 4),
        }
        bias_rows.append(row)
        print(
            f"{row['subject']:>4s} | {row['raw_mean']:9.3f} {row['raw_std']:8.3f} | "
            f"{row['corr_mean']:9.3f} {row['corr_std']:8.3f} | {row['corr_raw_with_label']:+8.4f} {row['corr_corr_with_label']:+9.4f}"
        )

    # 2. Exp A: Initial-pose-only (pos 0 static tilt features broadcast across trial)
    fidx = {n: i for i, n in enumerate(IMU_FEATURE_NAMES)}
    pose_cols = [fidx[k] for k in ("ax_mean", "ay_mean", "az_mean", "pitch_deg_mean", "roll_deg_mean")]
    X_pose_init = np.zeros((n_total, len(pose_cols)), dtype=np.float64)
    for t in np.unique(trial_ids):
        m = trial_ids == t
        m0 = m & (win_pos == 0)
        if np.any(m0):
            X_pose_init[m] = X_s1[m0][:, pose_cols][0]
    exp_a_pose = _run_cv_initial_pose_imu_only(X_pose_init, y_eeg, valid, fold_of_win, win_pos, content_tid, seed=args.seed)
    print(f"\n=== EXP A: INITIAL POSE ONLY (pos0 tilt broadcast to all 5 windows, IMU-only) ===")
    print(f"  10s={exp_a_pose['acc_10s']:.4f} CI={exp_a_pose['ci95_10s']} | pos0={exp_a_pose['pos0_acc']:.4f} | pos1-4={exp_a_pose['pos1_4_acc']:.4f}")

    # 3. Fusion matrix with paired 10s AND 30s content-cluster 95% CIs + paired (D - E) comparison
    theta_w = np.broadcast_to(ORACLE_SPEAKER_AZIMUTHS_DEG[None, :], (n_total, 4))
    d_prev = compute_egocentric_relative_azimuth(theta_w, z2["yaw_start"].astype(np.float64)[:, None])
    d_curr = compute_egocentric_relative_azimuth(theta_w, z2["yaw_end"].astype(np.float64)[:, None])
    sin_prev = np.sin(np.deg2rad(d_prev))[:, :, None]
    raw_f = compute_candidate_spatial_features(d_prev, d_curr, z2["omega_slope"].astype(np.float64)[:, None], valid.astype(np.float64)[:, None])
    vg = valid.astype(np.float64)[:, None, None]

    x_static = raw_f[:, :, [0, 1, 3]] * vg
    x_raw = (sin_prev * z2["gy_raw_q"].astype(np.float64)[:, None, :]) * vg
    x_corr = (sin_prev * z2["gy_corr_q"].astype(np.float64)[:, None, :]) * vg

    configs = [
        ("StaticDOA_only", x_static),
        ("ExpB_RawGyro_only", x_raw),
        ("ExpC_CorrGyro_only", x_corr),
        ("ExpD_Static_Plus_RawGyro", np.concatenate([x_static, x_raw], axis=-1)),
        ("ExpE_Static_Plus_CorrGyro", np.concatenate([x_static, x_corr], axis=-1)),
    ]

    eeg_ok10 = (np.argmax(eeg_lg, axis=1) == y_eeg).astype(np.float64)
    eeg_ok30, tids = _trial_30s_cum_ok(eeg_lg, y_eeg, trial_ids)
    t_content = np.array([content_tid[trial_ids == t][0] for t in tids])

    print(f"\n=== EXP B-E: PAIRED 10s AND 30s CONTENT-CLUSTER CIs (Baseline EEG 10s={np.mean(eeg_ok10):.4f}, 30s={np.mean(eeg_ok30):.4f}) ===")
    fused_store: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    fus_summary = []
    for name, xt in configs:
        flg = _run_cv_fusion(eeg_lg, xt, y_eeg, fold_of_win, l2_reg=args.l2_reg)
        ok10 = (np.argmax(flg, axis=1) == y_eeg).astype(np.float64)
        ok30, _ = _trial_30s_cum_ok(flg, y_eeg, trial_ids)
        d10, lo10, hi10 = _cluster_bootstrap_delta(ok10 - eeg_ok10, content_tid, seed=args.seed)
        d30, lo30, hi30 = _cluster_bootstrap_delta(ok30 - eeg_ok30, t_content, seed=args.seed)
        pm = compute_prob_metrics(flg, y_eeg)
        fused_store[name] = (ok10, ok30)
        row = {
            "name": name,
            "acc_10s": round(float(np.mean(ok10)), 4),
            "delta_10s": round(d10, 5),
            "ci95_10s": [round(lo10, 5), round(hi10, 5)],
            "acc_30s": round(float(np.mean(ok30)), 4),
            "delta_30s": round(d30, 5),
            "ci95_30s": [round(lo30, 5), round(hi30, 5)],
            "pos0": round(float(np.mean(ok10[win_pos == 0])), 4),
            "brier": round(pm["brier_score"], 4),
        }
        fus_summary.append(row)
        print(
            f"  {name:26s} | 10s={row['acc_10s']:.4f} (Δ={row['delta_10s']:+.4f} CI={row['ci95_10s']}) | "
            f"30s={row['acc_30s']:.4f} (Δ={row['delta_30s']:+.4f} CI={row['ci95_30s']}) | pos0={row['pos0']:.4f}"
        )

    # Direct paired comparison: Exp D (Raw) minus Exp E (Corrected)
    d10_de, lo10_de, hi10_de = _cluster_bootstrap_delta(
        fused_store["ExpD_Static_Plus_RawGyro"][0] - fused_store["ExpE_Static_Plus_CorrGyro"][0], content_tid, seed=args.seed
    )
    d30_de, lo30_de, hi30_de = _cluster_bootstrap_delta(
        fused_store["ExpD_Static_Plus_RawGyro"][1] - fused_store["ExpE_Static_Plus_CorrGyro"][1], t_content, seed=args.seed
    )
    pair_de = {
        "delta_10s_D_minus_E": round(d10_de, 5),
        "ci95_10s": [round(lo10_de, 5), round(hi10_de, 5)],
        "delta_30s_D_minus_E": round(d30_de, 5),
        "ci95_30s": [round(lo30_de, 5), round(hi30_de, 5)],
    }
    print(f"\n=== PAIRED D (Raw) minus E (Corrected) ===")
    print(f"  10s Δ={pair_de['delta_10s_D_minus_E']:+.5f} CI={pair_de['ci95_10s']} | 30s Δ={pair_de['delta_30s_D_minus_E']:+.5f} CI={pair_de['ci95_30s']}")

    out_p = out_dir / "er_aad_stage2_3_summary.json"
    out_p.write_text(
        json.dumps(
            {
                "per_subject_gyro_bias": bias_rows,
                "exp_a_initial_pose_only": exp_a_pose,
                "fusion_experiments": fus_summary,
                "paired_D_minus_E": pair_de,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    logger.info("Saved Stage 2.3 summary -> %s", out_p)


if __name__ == "__main__":
    main()
