"""ER-AAD Stage 2.2: Candidate-Conditioned Signed Angular Velocity Fusion.

Tests the focused hypothesis:
    Candidate-conditioned signed, bias-corrected head angular velocity provides additional
    early spatial-orienting evidence (`pos 0`) beyond static head-relative direction and
    frozen `H1b-Causal v2` EEG predictions — without speaker-ID parameters.

For every candidate `k`:
    `R_k^{(q)} = sin(Δθ_k(t - τ)) * Q_q(ω_h)`   for `q ∈ {mean, p10, p50, p90}`
where `ω_h(t) = -gy_corr(t)` (bias-corrected) vs `-gy_raw(t)` (raw) vs `|gy_corr(t)|` (unsigned).

Stage 2.2 Experiment Matrix (identical windows, labels, and 5 content-disjoint folds):
- Baseline: Frozen `H1b-Causal v2` EEG-only (unchanged)
- Exp A: Static DOA only (`sin, cos, |Δθ|`)
- Exp B: Existing turn alignment (`angular_progress, turn_alignment_signed`)
- Exp C: Bias-corrected signed yaw quantiles only (`R_k` from `-gy_corr`)
- Exp D: Static DOA + bias-corrected signed yaw quantiles
- Exp E: Static DOA + raw signed yaw quantiles (tests persistent bias vs. real motion)
- Exp F: Static DOA + absolute yaw-rate quantiles (tests signed direction vs. unsigned speed)
- Neg Ctrl: `same_subj_diff_trial` donor IMU evaluated on frozen Exp D scorers
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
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

from src.data.hf_streaming import DEFAULT_REPO_ID, get_default_cache_dir  # noqa: E402
from src.data.trial_loader import load_metadata_bundle, load_timing_json  # noqa: E402
from src.evaluation.information_screen import compute_prob_metrics  # noqa: E402
from src.models.er_aad_spatial import (  # noqa: E402
    compute_candidate_spatial_features,
    compute_egocentric_relative_azimuth,
)
from src.preprocessing.imu_preprocessing import (  # noqa: E402
    load_and_clean_imu_trial,
    run_causal_imu_kinematics,
)
from src.synchronization.timing_parser import parse_timing_json  # noqa: E402

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("er_aad_stage2_2")

ORACLE_SPEAKER_AZIMUTHS_DEG = np.array([-67.5, -22.5, 22.5, 67.5], dtype=np.float64)


def _extract_trial_yaw_vel_stats(task: tuple[str, str, str, str]) -> dict[str, Any]:
    """Extract causal per-window yaw quantiles (corrected, raw, abs) and relative yaw endpoints."""
    sid, tid, repo_id, cdir_s = task
    cdir = Path(cdir_s)
    tinfo = parse_timing_json(load_timing_json(sid, tid, repo_id=repo_id, cache_dir=cdir))
    cleaned = load_and_clean_imu_trial(sid, tid, repo_id=repo_id, cache_dir=cdir)

    out = {
        "valid": np.zeros(5, dtype=bool),
        "yaw_start": np.zeros(5, dtype=np.float32),
        "yaw_end": np.zeros(5, dtype=np.float32),
        "omega_slope": np.zeros(5, dtype=np.float32),
        "stat_frac": np.ones(5, dtype=np.float32),
        "gy_corr_q": np.zeros((5, 4), dtype=np.float32),  # mean, p10, p50, p90 of -gy_corr
        "gy_raw_q": np.zeros((5, 4), dtype=np.float32),   # mean, p10, p50, p90 of -gy_raw
        "gy_abs_q": np.zeros((5, 4), dtype=np.float32),   # mean, p10, p50, p90 of |gy_corr|
    }
    if not cleaned.get("has_imu", False):
        return out

    t = cleaned["t"]
    t_rel = (tinfo.tobii_recording_start_unix + t) - tinfo.anchor_unix if tinfo.tobii_recording_start_unix is not None else (t - t[0])
    m_pos = (t_rel >= -0.5) & (t_rel <= 30.05)
    if int(np.sum(m_pos)) < 10:
        return out

    kin = run_causal_imu_kinematics(t_rel[m_pos], cleaned["acc"][m_pos], cleaned["gyro"][m_pos])
    tr = kin["t_rel"]
    gy_corr = -kin["gyro_corr"][:, 1]  # calibrated sign convention tested vs. MAESTRO azimuth
    gy_raw = -kin["gyro"][:, 1]
    gy_abs = np.abs(kin["gyro_corr"][:, 1])
    gcm = kin["g_corr_mag"]
    yw = -kin["yaw_deg"]

    def _q4(arr: np.ndarray) -> np.ndarray:
        return np.array([np.mean(arr), np.percentile(arr, 10), np.percentile(arr, 50), np.percentile(arr, 90)], dtype=np.float32)

    for wp in range(5):
        w0, w1 = float(wp * 5.0), float(wp * 5.0 + 10.0)
        mw = (tr >= w0) & (tr <= w1)
        if int(np.sum(mw)) < 10:
            continue
        out["valid"][wp] = True
        tw = tr[mw]
        dt_w = max(float(tw[-1] - tw[0]), 1e-6)
        out["yaw_start"][wp] = float(yw[mw][0])
        out["yaw_end"][wp] = float(yw[mw][-1])
        out["omega_slope"][wp] = float((yw[mw][-1] - yw[mw][0]) / dt_w)
        out["stat_frac"][wp] = float(np.mean(gcm[mw] <= 2.0))
        out["gy_corr_q"][wp] = _q4(gy_corr[mw])
        out["gy_raw_q"][wp] = _q4(gy_raw[mw])
        out["gy_abs_q"][wp] = _q4(gy_abs[mw])
    return out


def _softmax(x: np.ndarray) -> np.ndarray:
    z = x - np.max(x, axis=-1, keepdims=True)
    ez = np.exp(z)
    return ez / np.sum(ez, axis=-1, keepdims=True)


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


def _eval_exp(
    name: str,
    eeg_lg: np.ndarray,
    cand_x: np.ndarray,
    y: np.ndarray,
    fold_of_win: np.ndarray,
    content_tid: np.ndarray,
    trial_ids: np.ndarray,
    subjects: np.ndarray,
    win_pos: np.ndarray,
    l2_reg: float = 0.05,
    seed: int = 42,
    donor_idx: np.ndarray | None = None,
) -> dict[str, Any]:
    fus_lg = eeg_lg.copy()
    for fnum in range(5):
        te = fold_of_win == fnum
        tr = ~te
        w, mean, std = _fit_direct_fusion(eeg_lg[tr], cand_x[tr], y[tr], l2_reg=l2_reg)
        x_te = cand_x[te] if donor_idx is None else cand_x[donor_idx[te]]
        fus_lg[te] = eeg_lg[te] + np.tensordot((x_te - mean) / std, w, axes=([-1], [0]))

    eeg_ok = (np.argmax(eeg_lg, axis=1) == y).astype(np.float64)
    fus_ok = (np.argmax(fus_lg, axis=1) == y).astype(np.float64)
    d10, lo10, hi10 = _cluster_bootstrap_delta(fus_ok - eeg_ok, content_tid, seed=seed)

    t_ok_eeg, tids = _trial_30s_cum_ok(eeg_lg, y, trial_ids)
    t_ok_fus, _ = _trial_30s_cum_ok(fus_lg, y, trial_ids)
    t_content = np.array([content_tid[trial_ids == t][0] for t in tids])
    d30, lo30, hi30 = _cluster_bootstrap_delta(t_ok_fus - t_ok_eeg, t_content, seed=seed)

    pm = compute_prob_metrics(fus_lg, y)
    p_eeg = np.clip(_softmax(eeg_lg)[np.arange(len(y)), y], 1e-12, 1.0)
    p_fus = np.clip(_softmax(fus_lg)[np.arange(len(y)), y], 1e-12, 1.0)
    d_ce, ce_lo, ce_hi = _cluster_bootstrap_delta((-np.log2(p_eeg)) - (-np.log2(p_fus)), content_tid, seed=seed)
    subj_d = [float(np.mean(fus_ok[subjects == s]) - np.mean(eeg_ok[subjects == s])) for s in np.unique(subjects)]
    return {
        "name": name,
        "acc_10s": round(float(np.mean(fus_ok)), 4),
        "delta_10s": round(d10, 5),
        "ci95_10s": [round(lo10, 5), round(hi10, 5)],
        "acc_30s": round(float(np.mean(t_ok_fus)), 4),
        "delta_30s": round(d30, 5),
        "ci95_30s": [round(lo30, 5), round(hi30, 5)],
        "pos0_acc": round(float(np.mean(fus_ok[win_pos == 0])), 4),
        "pos1_4_acc": round(float(np.mean(fus_ok[win_pos >= 1])), 4),
        "delta_ce_bits": round(d_ce, 5),
        "ci95_ce_bits": [round(ce_lo, 5), round(ce_hi, 5)],
        "brier": round(pm["brier_score"], 4),
        "fixed": int(np.sum((eeg_ok == 0) & (fus_ok == 1))),
        "broken": int(np.sum((eeg_ok == 1) & (fus_ok == 0))),
        "net": int(np.sum((eeg_ok == 0) & (fus_ok == 1)) - np.sum((eeg_ok == 1) & (fus_ok == 0))),
        "subj_improved": int(sum(d > 0 for d in subj_d)),
    }


def main() -> None:
    p = argparse.ArgumentParser(description="ER-AAD Stage 2.2: Candidate-Conditioned Signed Angular Velocity Fusion")
    p.add_argument("--eeg-logits-dir", required=True)
    p.add_argument("--imu-stage1-dir", default="/kaggle/working/imu_stage1_audit")
    p.add_argument("--cache-dir", default="/kaggle/working/maestro_cache")
    p.add_argument("--repo-id", default=DEFAULT_REPO_ID)
    p.add_argument("--num-workers", type=int, default=8)
    p.add_argument("--l2-reg", type=float, default=0.05)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out-dir", default="/kaggle/working/er_aad_stage2_2")
    args = p.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cdir = get_default_cache_dir(args.cache_dir)

    z_s1 = np.load(Path(args.imu_stage1_dir) / "imu_stage1_features.npz", allow_pickle=True)
    y_imu = z_s1["y"].astype(np.int64)
    content_tid = z_s1["content_tid"].astype(str)
    trial_ids = z_s1["trial_id_num"].astype(np.int64)
    subjects = z_s1["subject"].astype(np.int64)
    win_pos = z_s1["win_pos"].astype(np.int64)
    n_total = len(y_imu)

    cache_p = out_dir / "stage2_2_yaw_vel_stats.npz"
    if cache_p.exists():
        logger.info("Loading cached Stage 2.2 yaw velocity stats from %s", cache_p)
        zc = np.load(cache_p, allow_pickle=False)
        valid = zc["valid"].astype(bool)
        yaw_start = zc["yaw_start"].astype(np.float64)
        yaw_end = zc["yaw_end"].astype(np.float64)
        omega_slope = zc["omega_slope"].astype(np.float64)
        stat_frac = zc["stat_frac"].astype(np.float64)
        gy_corr_q = zc["gy_corr_q"].astype(np.float64)
        gy_raw_q = zc["gy_raw_q"].astype(np.float64)
        gy_abs_q = zc["gy_abs_q"].astype(np.float64)
    else:
        meta = load_metadata_bundle(repo_id=args.repo_id, cache_dir=cdir)
        trials_df = meta["trials"]
        if "kind" in trials_df.columns:
            trials_df = trials_df[trials_df["kind"] == "main"].reset_index(drop=True)
        subj_list = [f"S{i:02d}" for i in range(1, 17)]
        tasks = [(sid, str(r["trial_id"]), args.repo_id, str(cdir)) for sid in subj_list for _, r in trials_df.iterrows()]
        logger.info("Extracting signed yaw velocity quantiles across %d trials (%d workers)...", len(tasks), args.num_workers)
        with ProcessPoolExecutor(max_workers=int(args.num_workers)) as pool:
            recs = list(pool.map(_extract_trial_yaw_vel_stats, tasks))
        valid = np.concatenate([r["valid"] for r in recs], axis=0)
        yaw_start = np.concatenate([r["yaw_start"] for r in recs], axis=0).astype(np.float64)
        yaw_end = np.concatenate([r["yaw_end"] for r in recs], axis=0).astype(np.float64)
        omega_slope = np.concatenate([r["omega_slope"] for r in recs], axis=0).astype(np.float64)
        stat_frac = np.concatenate([r["stat_frac"] for r in recs], axis=0).astype(np.float64)
        gy_corr_q = np.concatenate([r["gy_corr_q"] for r in recs], axis=0).astype(np.float64)
        gy_raw_q = np.concatenate([r["gy_raw_q"] for r in recs], axis=0).astype(np.float64)
        gy_abs_q = np.concatenate([r["gy_abs_q"] for r in recs], axis=0).astype(np.float64)
        np.savez_compressed(
            cache_p, valid=valid, yaw_start=yaw_start.astype(np.float32), yaw_end=yaw_end.astype(np.float32),
            omega_slope=omega_slope.astype(np.float32), stat_frac=stat_frac.astype(np.float32),
            gy_corr_q=gy_corr_q.astype(np.float32), gy_raw_q=gy_raw_q.astype(np.float32), gy_abs_q=gy_abs_q.astype(np.float32),
        )

    eeg_lg, y_eeg, fold_of_win = _load_frozen_eeg_outer_logits(Path(args.eeg_logits_dir), n_total)
    assert np.array_equal(y_eeg, y_imu)

    theta_w = np.broadcast_to(ORACLE_SPEAKER_AZIMUTHS_DEG[None, :], (n_total, 4))
    d_prev = compute_egocentric_relative_azimuth(theta_w, yaw_start[:, None])
    d_curr = compute_egocentric_relative_azimuth(theta_w, yaw_end[:, None])
    sin_prev = np.sin(np.deg2rad(d_prev))[:, :, None]  # (N, 4, 1)

    raw_f = compute_candidate_spatial_features(d_prev, d_curr, omega_slope[:, None], valid.astype(np.float64)[:, None])
    valid_g = valid.astype(np.float64)[:, None, None]
    motion_g = (valid & (stat_frac < 0.95)).astype(np.float64)[:, None, None]

    x_static = raw_f[:, :, [0, 1, 3]] * valid_g
    x_turn_old = raw_f[:, :, [2, 4]] * motion_g
    x_corr_q = (sin_prev * gy_corr_q[:, None, :]) * valid_g
    x_raw_q = (sin_prev * gy_raw_q[:, None, :]) * valid_g
    x_abs_q = (np.abs(sin_prev) * gy_abs_q[:, None, :]) * valid_g

    # Donor permutation for negative control (same subject, different attended speaker)
    rng = np.random.default_rng(args.seed)
    donor_idx = np.arange(n_total)
    for s in np.unique(subjects):
        s_tids = np.unique(trial_ids[subjects == s])
        t_y = {int(t): int(y_eeg[trial_ids == t][0]) for t in s_tids}
        for dt in s_tids:
            donors = [int(t) for t in s_tids if t_y[int(t)] != t_y[int(dt)]]
            if donors:
                st = donors[int(rng.integers(0, len(donors)))]
                src_i, dst_i = np.where(trial_ids == st)[0], np.where(trial_ids == dt)[0]
                if len(src_i) == len(dst_i):
                    donor_idx[dst_i] = src_i

    experiments = [
        ("ExpA_StaticDOA", x_static, None),
        ("ExpB_OldTurnAlign", x_turn_old, None),
        ("ExpC_CorrSignedYawQ", x_corr_q, None),
        ("ExpD_Static_Plus_CorrYawQ", np.concatenate([x_static, x_corr_q], axis=-1), None),
        ("ExpE_Static_Plus_RawYawQ", np.concatenate([x_static, x_raw_q], axis=-1), None),
        ("ExpF_Static_Plus_AbsYawQ", np.concatenate([x_static, x_abs_q], axis=-1), None),
        ("NegCtrl_ExpD_SameSubjDiffTrial", np.concatenate([x_static, x_corr_q], axis=-1), donor_idx),
    ]

    eeg_ok = (np.argmax(eeg_lg, axis=1) == y_eeg).astype(np.float64)
    eeg_t_ok, _ = _trial_30s_cum_ok(eeg_lg, y_eeg, trial_ids)
    print(
        f"\n=== ER-AAD STAGE 2.2: SIGNED ANGULAR VELOCITY FUSION ===\n"
        f"Baseline Frozen EEG | 10s={float(np.mean(eeg_ok)):.4f} | 30s={float(np.mean(eeg_t_ok)):.4f} | "
        f"pos0={float(np.mean(eeg_ok[win_pos==0])):.4f} | pos1-4={float(np.mean(eeg_ok[win_pos>=1])):.4f}\n"
        f"(Note: frozen EEG checkpoints are preserved unchanged; full nested inner-OOF EEG retraining is separate.)\n"
    )
    rows = []
    for name, xt, d_idx in experiments:
        r = _eval_exp(name, eeg_lg, xt, y_eeg, fold_of_win, content_tid, trial_ids, subjects, win_pos, l2_reg=args.l2_reg, seed=args.seed, donor_idx=d_idx)
        rows.append(r)
        print(
            f"  {r['name']:30s} | 10s={r['acc_10s']:.4f} (Δ={r['delta_10s']:+.4f} CI={r['ci95_10s']}) | "
            f"30s={r['acc_30s']:.4f} (Δ={r['delta_30s']:+.4f}) | pos0={r['pos0_acc']:.4f} | pos1-4={r['pos1_4_acc']:.4f} | "
            f"ΔCE={r['delta_ce_bits']:+.4f} | net={r['net']:+d} | subj={r['subj_improved']}/16"
        )

    out_p = out_dir / "er_aad_stage2_2_summary.json"
    out_p.write_text(json.dumps({"experiments": rows}, indent=2), encoding="utf-8")
    logger.info("Saved Stage 2.2 summary -> %s", out_p)


if __name__ == "__main__":
    main()
