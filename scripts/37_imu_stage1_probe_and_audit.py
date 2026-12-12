"""Stage 1 Causal IMU-Only Diagnostic Probe, Feature-Group Ablation & Residual-Value Audit.

1. Extracts strictly causal Tobii IMU features across all 1,600 main trials (8,000 windows),
   gracefully marking the 2 missing HF trials (`S02/eval_077`, `S02/eval_078`) with `has_imu=False`.
2. Evaluates 5 official within-subject content-disjoint folds AND Leave-One-Subject-Out (LOSO)
   across isolated feature groups (`motion_only`, `raw_acc_tilt`, `rel_yaw_only`, `raw_gyro_stats`,
   `motion_plus_rel_yaw`, `no_raw_gyro`, `all_causal_imu`) to separate room-layout memorization
   from genuine dynamic head-motion evidence.
3. Runs all required negative controls (`zero_imu`, `shuffled_imu`, `same_subj_diff_trial_imu`,
   `time_shift_imu`) plus window-position (`pos 0..4`) breakdown.
4. Optionally loads frozen `H1b-Causal v2` fold logits (`--eeg-logits-dir`) and computes exact
   cross-fitted residual-value fusion metrics (`fixed_count`, `broken_count`, `net_gain`,
   `delta_acc`, `delta_ce_bits`, Brier, ECE, and paired content-cluster 95% CIs).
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
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data.hf_streaming import DEFAULT_REPO_ID, get_default_cache_dir  # noqa: E402
from src.data.trial_loader import load_metadata_bundle, load_timing_json  # noqa: E402
from src.evaluation.information_screen import compute_prob_metrics  # noqa: E402
from src.preprocessing.imu_preprocessing import (  # noqa: E402
    IMU_FEATURE_NAMES,
    IMU_GROUP_INDICES,
    extract_causal_imu_window_features,
    load_and_clean_imu_trial,
)
from src.splits.official_split_loader import load_within_splits  # noqa: E402
from src.synchronization.timing_parser import parse_timing_json  # noqa: E402

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("imu_stage1")


def _extract_one_trial(task: tuple[str, str, int, str, str]) -> dict[str, Any]:
    sid, tid, att_idx, repo_id, cdir_s = task
    cdir = Path(cdir_s)
    tinfo = parse_timing_json(load_timing_json(sid, tid, repo_id=repo_id, cache_dir=cdir))
    cleaned = load_and_clean_imu_trial(sid, tid, repo_id=repo_id, cache_dir=cdir)
    feats, valid = extract_causal_imu_window_features(cleaned, tinfo, window_sec=10.0, hop_sec=5.0, n_windows=5)
    return {
        "sid": sid,
        "tid": tid,
        "subject": int(sid.lstrip("S")),
        "att_idx": int(att_idx),
        "feats": feats,
        "valid": valid,
        "has_imu": bool(cleaned.get("has_imu", False)),
        "n_dropped": int(cleaned.get("n_dropped", 0)),
        "median_fs_hz": float(cleaned.get("median_fs_hz", 0.0)),
    }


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


def _eval_logreg_cv(
    X: np.ndarray,
    y: np.ndarray,
    valid: np.ndarray,
    folds_masks: list[tuple[np.ndarray, np.ndarray]],
    *,
    C: float = 0.1,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, list[float]]:
    n = len(y)
    oof_logits = np.zeros((n, 4), dtype=np.float64)
    oof_pred = np.zeros(n, dtype=np.int64)
    fold_accs: list[float] = []
    for tr_m, te_m in folds_masks:
        tr = tr_m & valid
        te = te_m & valid
        sc = StandardScaler().fit(X[tr])
        clf = LogisticRegression(C=C, max_iter=2000, random_state=seed)
        clf.fit(sc.transform(X[tr]), y[tr])
        if np.any(te):
            dec = clf.decision_function(sc.transform(X[te]))
            if dec.ndim == 1:
                dec = np.stack([-dec, dec], axis=1)
            oof_logits[te] = dec
            oof_pred[te] = np.argmax(dec, axis=1)
            fold_accs.append(float(np.mean(oof_pred[te] == y[te])))
        else:
            fold_accs.append(float("nan"))
    return oof_logits, oof_pred, fold_accs


def _build_neg_control_features(
    X: np.ndarray,
    y: np.ndarray,
    subjects: np.ndarray,
    trial_ids: np.ndarray,
    win_pos: np.ndarray,
    mode: str,
    seed: int = 42,
) -> np.ndarray:
    rng = np.random.default_rng(int(seed))
    if mode == "zero_imu":
        return np.zeros_like(X)
    if mode == "shuffled_imu":
        perm = rng.permutation(len(X))
        return X[perm].copy()
    if mode == "time_shift_imu":
        # Cyclically shift window position within each trial (breaks temporal alignment; preserves static trial posture)
        out = X.copy()
        for tid in np.unique(trial_ids):
            idx = np.where(trial_ids == tid)[0]
            if len(idx) >= 2:
                order = idx[np.argsort(win_pos[idx])]
                out[order] = X[np.roll(order, shift=2)]
        return out
    if mode == "same_subj_diff_trial_imu":
        # Donor trial from same subject with a DIFFERENT attended-speaker label (breaks trial-specific label link)
        out = X.copy()
        for s in np.unique(subjects):
            s_tids = np.unique(trial_ids[subjects == s])
            t_labels = {int(t): int(y[trial_ids == t][0]) for t in s_tids}
            for dst_t in s_tids:
                dst_y = t_labels[int(dst_t)]
                donors = [int(t) for t in s_tids if t_labels[int(t)] != dst_y]
                if not donors:
                    continue
                src_t = int(donors[int(rng.integers(0, len(donors)))])
                src_i = np.where(trial_ids == src_t)[0]
                dst_i = np.where(trial_ids == dst_t)[0]
                if len(src_i) == len(dst_i):
                    out[dst_i] = X[src_i]
        return out
    raise ValueError(f"Unknown negative control mode: {mode}")


def _eval_logreg_frozen_neg_controls(
    X: np.ndarray,
    y: np.ndarray,
    valid: np.ndarray,
    subjects: np.ndarray,
    trial_ids: np.ndarray,
    win_pos: np.ndarray,
    folds_masks: list[tuple[np.ndarray, np.ndarray]],
    *,
    C: float = 0.1,
    seed: int = 42,
    n_seeds_donor: int = 5,
) -> dict[str, Any]:
    """Train fold classifiers on REAL uncorrupted data, freeze them, and evaluate on corrupted TEST IMU."""
    # Fit one frozen (scaler, clf) per fold on real training data
    fold_models: list[tuple[StandardScaler, LogisticRegression, np.ndarray]] = []
    for tr_m, te_m in folds_masks:
        tr = tr_m & valid
        te = te_m & valid
        sc = StandardScaler().fit(X[tr])
        clf = LogisticRegression(C=C, max_iter=2000, random_state=seed).fit(sc.transform(X[tr]), y[tr])
        fold_models.append((sc, clf, te))

    def _score_corrupted(X_corr: np.ndarray) -> float:
        preds = np.zeros(len(y), dtype=np.int64)
        for sc, clf, te in fold_models:
            if np.any(te):
                preds[te] = clf.predict(sc.transform(X_corr[te]))
        return float(np.mean(preds[valid] == y[valid]))

    out: dict[str, Any] = {}
    for nc in ("zero_imu", "shuffled_imu", "time_shift_imu"):
        X_nc = _build_neg_control_features(X, y, subjects, trial_ids, win_pos, nc, seed=seed)
        out[nc] = round(_score_corrupted(X_nc), 4)

    # Multi-seed donor replacement for same_subj_diff_trial_imu
    ssdt_accs = [
        _score_corrupted(
            _build_neg_control_features(X, y, subjects, trial_ids, win_pos, "same_subj_diff_trial_imu", seed=seed + k)
        )
        for k in range(n_seeds_donor)
    ]
    out["same_subj_diff_trial_imu"] = round(float(np.mean(ssdt_accs)), 4)
    out["same_subj_diff_trial_imu_seeds"] = [round(a, 4) for a in ssdt_accs]
    return out


def _softmax(x: np.ndarray) -> np.ndarray:
    z = x - np.max(x, axis=1, keepdims=True)
    ez = np.exp(z)
    return ez / np.sum(ez, axis=1, keepdims=True)


def _compute_residual_audit(
    eeg_logits: np.ndarray,
    imu_logits: np.ndarray,
    y: np.ndarray,
    valid: np.ndarray,
    content_groups: np.ndarray,
    folds_masks: list[tuple[np.ndarray, np.ndarray]],
    n_boot: int = 2000,
    seed: int = 42,
) -> dict[str, Any]:
    """Cross-fitted linear logit fusion (w_eeg * eeg_logits + w_imu * imu_logits) strictly out-of-fold."""
    n = len(y)
    fused_logits = eeg_logits.copy()
    best_alphas: list[float] = []
    alpha_grid = np.linspace(0.0, 1.0, 41)

    for tr_m, te_m in folds_masks:
        tr = tr_m & valid
        best_ce = 1e9
        best_a = 0.0
        for a in alpha_grid:
            comb = (1.0 - a) * eeg_logits[tr] + a * imu_logits[tr]
            m = compute_prob_metrics(comb, y[tr])
            if m["ce_bits"] < best_ce:
                best_ce = m["ce_bits"]
                best_a = float(a)
        best_alphas.append(best_a)
        te_v = te_m & valid
        fused_logits[te_v] = (1.0 - best_a) * eeg_logits[te_v] + best_a * imu_logits[te_v]
        # Exact fallback to EEG-only on missing IMU windows (`~valid`)

    eeg_m = compute_prob_metrics(eeg_logits, y)
    fus_m = compute_prob_metrics(fused_logits, y)
    imu_m = compute_prob_metrics(imu_logits[valid], y[valid])

    eeg_ok = (np.argmax(eeg_logits, axis=1) == y).astype(np.float64)
    fus_ok = (np.argmax(fused_logits, axis=1) == y).astype(np.float64)
    fixed = int(np.sum((eeg_ok == 0) & (fus_ok == 1)))
    broken = int(np.sum((eeg_ok == 1) & (fus_ok == 0)))
    d_acc, d_acc_lo, d_acc_hi = _cluster_bootstrap_delta(fus_ok - eeg_ok, content_groups, n_boot=n_boot, seed=seed)

    # Per-window CE bits difference (positive = fusion better, lower CE)
    p_eeg = np.clip(_softmax(eeg_logits)[np.arange(n), y], 1e-12, 1.0)
    p_fus = np.clip(_softmax(fused_logits)[np.arange(n), y], 1e-12, 1.0)
    ce_gain_win = (-np.log2(p_eeg)) - (-np.log2(p_fus))
    d_ce, d_ce_lo, d_ce_hi = _cluster_bootstrap_delta(ce_gain_win, content_groups, n_boot=n_boot, seed=seed)

    return {
        "cross_fitted_imu_alphas": best_alphas,
        "eeg_only": eeg_m,
        "imu_only_valid": imu_m,
        "fused_all_8000": fus_m,
        "fixed_count": fixed,
        "broken_count": broken,
        "net_gain_windows": fixed - broken,
        "delta_acc": round(d_acc, 5),
        "delta_acc_ci95": [round(d_acc_lo, 5), round(d_acc_hi, 5)],
        "delta_ce_bits_gain": round(d_ce, 5),
        "delta_ce_ci95": [round(d_ce_lo, 5), round(d_ce_hi, 5)],
    }


def main() -> None:
    p = argparse.ArgumentParser(description="Stage 1 Causal IMU diagnostic probe & residual-value audit.")
    p.add_argument("--cache-dir", default="/kaggle/working/maestro_cache")
    p.add_argument("--repo-id", default=DEFAULT_REPO_ID)
    p.add_argument("--num-workers", type=int, default=8)
    p.add_argument("--C", type=float, default=0.1)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--eeg-logits-dir", default=None, help="Optional dir with frozen H1b-Causal v2 fold_XX logits .npz")
    p.add_argument("--out-dir", default="/kaggle/working/imu_stage1_audit")
    args = p.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cdir = get_default_cache_dir(args.cache_dir)

    meta = load_metadata_bundle(repo_id=args.repo_id, cache_dir=cdir)
    trials_df = meta["trials"]
    if "kind" in trials_df.columns:
        trials_df = trials_df[trials_df["kind"] == "main"].reset_index(drop=True)
    subj_list = [f"S{i:02d}" for i in range(1, 17)]
    tasks = [
        (sid, str(r["trial_id"]), int(r["attended_speaker"]) - 1, args.repo_id, str(cdir))
        for sid in subj_list
        for _, r in trials_df.iterrows()
    ]

    feat_cache = out_dir / "imu_stage1_features.npz"
    if feat_cache.exists():
        logger.info("Loading cached IMU Stage 1 features from %s", feat_cache)
        z = np.load(feat_cache, allow_pickle=True)
        X_all = z["X"].astype(np.float64)
        y_all = z["y"].astype(np.int64)
        valid_all = z["valid"].astype(bool)
        subj_all = z["subject"].astype(np.int64)
        tid_all = z["content_tid"].astype(str)
        trial_id_num = z["trial_id_num"].astype(np.int64)
        win_pos_all = z["win_pos"].astype(np.int64)
        missing_trials = json.loads(str(z["missing_trials_json"].item()))
    else:
        logger.info("Extracting causal IMU features for %d trials across %d workers...", len(tasks), args.num_workers)
        with ProcessPoolExecutor(max_workers=int(args.num_workers)) as pool:
            results = list(pool.map(_extract_one_trial, tasks))

        X_l, y_l, v_l, s_l, tid_l, tnum_l, wp_l = [], [], [], [], [], [], []
        missing_trials = []
        for idx_t, r in enumerate(results):
            if not r["has_imu"]:
                missing_trials.append(f"{r['sid']}/{r['tid']}")
            X_l.append(r["feats"])
            y_l.append(np.full(5, r["att_idx"], dtype=np.int64))
            v_l.append(r["valid"])
            s_l.append(np.full(5, r["subject"], dtype=np.int64))
            tid_l.append(np.full(5, r["tid"], dtype=object))
            tnum_l.append(np.full(5, idx_t, dtype=np.int64))
            wp_l.append(np.arange(5, dtype=np.int64))

        X_all = np.concatenate(X_l, axis=0).astype(np.float64)
        y_all = np.concatenate(y_l, axis=0)
        valid_all = np.concatenate(v_l, axis=0)
        subj_all = np.concatenate(s_l, axis=0)
        tid_all = np.concatenate(tid_l, axis=0).astype(str)
        trial_id_num = np.concatenate(tnum_l, axis=0)
        win_pos_all = np.concatenate(wp_l, axis=0)

        np.savez_compressed(
            feat_cache,
            X=X_all.astype(np.float32),
            y=y_all,
            valid=valid_all,
            subject=subj_all,
            content_tid=tid_all,
            trial_id_num=trial_id_num,
            win_pos=win_pos_all,
            feature_names=np.array(IMU_FEATURE_NAMES),
            missing_trials_json=np.array(json.dumps(missing_trials)),
        )
        logger.info("Saved %s | X=%s | valid=%d/%d | missing=%s", feat_cache.name, X_all.shape, int(valid_all.sum()), len(valid_all), missing_trials)

    # Build official 5 within-subject content-disjoint folds
    folds = load_within_splits(cache_dir=cdir)
    within_masks: list[tuple[np.ndarray, np.ndarray]] = []
    fold_id_of_win = np.full(len(y_all), -1, dtype=np.int64)
    for fi in folds:
        fnum = int(fi["fold"])
        tr_tids = set(str(x) for x in fi["train_trials"])
        te_tids = set(str(x) for x in fi["test_trials"])
        tr_m = np.isin(tid_all, list(tr_tids))
        te_m = np.isin(tid_all, list(te_tids))
        assert not np.any(tr_m & te_m), f"Content overlap in fold {fnum}"
        within_masks.append((tr_m, te_m))
        fold_id_of_win[te_m] = fnum

    # Build LOSO (16-fold) masks
    loso_masks: list[tuple[np.ndarray, np.ndarray]] = []
    for s in range(1, 17):
        te_m = subj_all == s
        loso_masks.append((~te_m, te_m))

    # 1. Feature-group ablation (Within-5fold + LOSO)
    ablation_rows: dict[str, Any] = {}
    oof_logits_by_group: dict[str, np.ndarray] = {}
    print("\n=== STAGE 1 IMU-ONLY FEATURE-GROUP ABLATION (valid windows = {}/{}) ===".format(int(valid_all.sum()), len(valid_all)))
    print(f"{'Feature Group':22s} | {'n_f':>3s} | {'Within 10s':>10s} | {'CI95':>19s} | {'CE(bits)':>8s} | {'LOSO 10s':>8s}")
    print("-" * 82)
    for grp, idxs in IMU_GROUP_INDICES.items():
        Xg = X_all[:, idxs]
        lg_w, pr_w, faccs_w = _eval_logreg_cv(Xg, y_all, valid_all, within_masks, C=args.C, seed=args.seed)
        _, pr_l, _ = _eval_logreg_cv(Xg, y_all, valid_all, loso_masks, C=args.C, seed=args.seed)
        ok_w = (pr_w[valid_all] == y_all[valid_all]).astype(np.float64)
        w_acc, w_lo, w_hi = _cluster_bootstrap_delta(ok_w, tid_all[valid_all], seed=args.seed)
        loso_acc = float(np.mean(pr_l[valid_all] == y_all[valid_all]))
        pm = compute_prob_metrics(lg_w[valid_all], y_all[valid_all])
        ablation_rows[grp] = {
            "n_features": int(len(idxs)),
            "within_10s_acc": round(w_acc, 4),
            "within_ci95": [round(w_lo, 4), round(w_hi, 4)],
            "within_fold_accs": [round(a, 4) for a in faccs_w],
            "within_ce_bits": round(pm["ce_bits"], 4),
            "within_skill_bits": round(2.0 - pm["ce_bits"], 4),
            "within_brier": round(pm["brier_score"], 4),
            "loso_10s_acc": round(loso_acc, 4),
        }
        oof_logits_by_group[grp] = lg_w
        print(
            f"{grp:22s} | {len(idxs):3d} | {w_acc:10.4f} | [{w_lo:.4f}, {w_hi:.4f}] | "
            f"{pm['ce_bits']:8.4f} | {loso_acc:8.4f}"
        )

    # Save aligned OOF logits for `all_causal_imu` and `motion_only`
    for save_grp in ("all_causal_imu", "motion_only", "motion_plus_rel_yaw"):
        np.savez_compressed(
            out_dir / f"imu_stage1_{save_grp}_oof_logits.npz",
            logits=oof_logits_by_group[save_grp].astype(np.float32),
            true_slot=y_all,
            valid=valid_all,
            subject=subj_all,
            content_tid=tid_all,
            trial_id_num=trial_id_num,
            window_pos=win_pos_all,
            fold=fold_id_of_win,
        )

    # 2. Window-position profile for `all_causal_imu` and `motion_only`
    pos_profile: dict[str, dict[str, float]] = {}
    print("\n=== WINDOW POSITION PROFILE (Within 5-Fold) ===")
    for grp in ("motion_only", "rel_yaw_only", "all_causal_imu"):
        pr = np.argmax(oof_logits_by_group[grp], axis=1)
        pos_profile[grp] = {}
        vals_str = []
        for wp in range(5):
            m = valid_all & (win_pos_all == wp)
            acc_wp = float(np.mean(pr[m] == y_all[m]))
            pos_profile[grp][f"pos_{wp}"] = round(acc_wp, 4)
            vals_str.append(f"p{wp}={acc_wp:.4f}")
        print(f"  {grp:18s}: " + "  ".join(vals_str))

    # 3. Frozen-model negative controls for `all_causal_imu` (train on real, corrupt TEST only)
    print("\n=== FROZEN-MODEL NEGATIVE CONTROLS (all_causal_imu, Within 5-Fold) ===")
    neg_controls = _eval_logreg_frozen_neg_controls(
        X_all, y_all, valid_all, subj_all, trial_id_num, win_pos_all, within_masks, C=args.C, seed=args.seed
    )
    for nc in ("zero_imu", "shuffled_imu", "time_shift_imu", "same_subj_diff_trial_imu"):
        extra = f" (seeds={neg_controls['same_subj_diff_trial_imu_seeds']})" if nc == "same_subj_diff_trial_imu" else ""
        print(f"  {nc:26s}: {neg_controls[nc]:.4f}{extra}")

    # 4. Optional residual-value audit against frozen EEG logits
    residual_audit = None
    if args.eeg_logits_dir:
        ldir = Path(args.eeg_logits_dir)
        eeg_lg = np.zeros((len(y_all), 4), dtype=np.float64)
        loaded_n = 0
        for fi in folds:
            fnum = int(fi["fold"])
            p_cand = sorted(ldir.glob(f"*fold_{fnum:02d}_logits.npz"))
            if not p_cand:
                raise FileNotFoundError(f"No fold_{fnum:02d}_logits.npz found in {ldir}")
            z_e = np.load(p_cand[0], allow_pickle=True)
            mask = z_e["split"] == "outer_test"
            g_idx = z_e["window_index"][mask]
            eeg_lg[g_idx] = z_e["logits"][mask]
            loaded_n += int(np.sum(mask))
        logger.info("Loaded %d outer_test EEG logits from %s", loaded_n, ldir)
        residual_audit = {
            grp: _compute_residual_audit(
                eeg_lg, oof_logits_by_group[grp], y_all, valid_all, tid_all, within_masks, seed=args.seed
            )
            for grp in ("motion_only", "rel_yaw_only", "motion_plus_rel_yaw", "all_causal_imu")
        }
        print("\n=== RESIDUAL-VALUE FUSION AUDIT (Cross-Fitted vs Frozen EEG) ===")
        print(json.dumps(residual_audit, indent=2))

    summary = {
        "missing_trials": missing_trials,
        "n_valid_windows": int(valid_all.sum()),
        "n_total_windows": int(len(valid_all)),
        "ablation": ablation_rows,
        "window_position_profile": pos_profile,
        "negative_controls_all_causal_imu": neg_controls,
        "residual_value_fusion_audit": residual_audit,
    }
    (out_dir / "imu_stage1_audit_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    logger.info("Saved Stage 1 IMU summary -> %s", out_dir / "imu_stage1_audit_summary.json")


if __name__ == "__main__":
    main()
