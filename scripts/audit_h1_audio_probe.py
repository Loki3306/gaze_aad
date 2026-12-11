"""Forensic re-audit of the Exp H1 multi-band audio-only shortcut probe.

Read-only diagnostic script covering Phases 1-6:
1. Exact reproduction of the 8-band Gammatone audio-only probe.
2. GroupKFold grouping, candidate ordering, and label alignment audit.
3. Mathematical qmatch audit across all windows & bands on the real H1 cache.
4. shape_features() decomposition (distribution vs modulation subbands) per band & combined.
5. Statistical robustness (fold-wise, multi-seed content-shuffled GroupKFold,
   content-cluster bootstrap 95% CI, 500-rep group-preserving permutation test,
   and nested group-disjoint inner-CV regularization sweep).
6. Fair side-by-side Broadband vs Gammatone8 comparison on identical groups & splits.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import kurtosis, skew
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data.maestro_builder import build_eeg_subset_dataset
from src.preprocessing.audio_preprocessing import make_candidate_bank, shape_features
from src.preprocessing.multiband_audio import (
    make_multiband_candidate_bank,
    quantile_match_multiband_candidates,
)
from src.preprocessing.windowing import content_per_window, subject_per_window

FEATURE_NAMES: tuple[str, ...] = (
    "kurtosis",
    "skew",
    "p95_p5",
    "neg_frac",
    "mod_0.5_4",
    "mod_4_8",
    "mod_8_20",
    "gini",
)
FEATURE_GROUPS: dict[str, tuple[int, ...]] = {
    "dist_only": (0, 1, 2, 3, 7),
    "mod_only": (4, 5, 6),
    "mod_0.5_4_only": (4,),
    "mod_4_8_only": (5,),
    "mod_8_20_only": (6,),
    "all_features": (0, 1, 2, 3, 4, 5, 6, 7),
}


def _run_probe_matrix(
    X: np.ndarray,
    labels: np.ndarray,
    groups: np.ndarray,
    *,
    K: int = 4,
    n_splits: int = 5,
    C: float = 1.0,
    seed: int = 42,
) -> dict[str, Any]:
    N = len(labels)
    y = np.zeros(N * K, dtype=np.int64)
    y[np.arange(N) * K + labels] = 1
    g = np.repeat(groups, K)

    oof = np.zeros(N * K, dtype=np.float64)
    fold_accs: list[float] = []
    fold_overlaps: list[int] = []
    for tr, te in GroupKFold(n_splits=n_splits).split(X, y, groups=g):
        tr_win = np.unique(tr // K)
        te_win = np.unique(te // K)
        overlap = len(set(groups[tr_win].tolist()) & set(groups[te_win].tolist()))
        fold_overlaps.append(int(overlap))

        sc = StandardScaler().fit(X[tr])
        clf = LogisticRegression(C=float(C), max_iter=2000, random_state=seed).fit(sc.transform(X[tr]), y[tr])
        oof[te] = clf.predict_proba(sc.transform(X[te]))[:, 1]

        te_preds = oof.reshape(N, K)[te_win].argmax(1)
        fold_accs.append(float((te_preds == labels[te_win]).mean()))

    preds = oof.reshape(N, K).argmax(1)
    correct = (preds == labels).astype(np.float64)
    return {
        "accuracy": float(correct.mean()),
        "fold_accs": fold_accs,
        "fold_mean": float(np.mean(fold_accs)),
        "fold_std": float(np.std(fold_accs)),
        "max_group_overlap": int(max(fold_overlaps)),
        "correct_vec": correct,
        "preds": preds,
    }


def _cluster_bootstrap_ci(
    correct: np.ndarray,
    groups: np.ndarray,
    *,
    n_boot: int = 2000,
    seed: int = 42,
) -> dict[str, float]:
    uniq = np.unique(groups)
    n_g = len(uniq)
    grp_means = np.array([correct[groups == u].mean() for u in uniq], dtype=np.float64)
    rng = np.random.default_rng(seed)
    boots = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        pick = rng.integers(0, n_g, size=n_g)
        boots[b] = grp_means[pick].mean()
    return {
        "mean": float(correct.mean()),
        "ci_low": float(np.percentile(boots, 2.5)),
        "ci_high": float(np.percentile(boots, 97.5)),
        "n_groups": int(n_g),
        "n_boot": int(n_boot),
    }


def _permutation_test_grouped(
    X: np.ndarray,
    labels: np.ndarray,
    groups: np.ndarray,
    observed_acc: float,
    *,
    K: int = 4,
    n_splits: int = 5,
    C: float = 1.0,
    n_perm: int = 500,
    seed: int = 42,
) -> dict[str, Any]:
    """Permute attended speaker labels at the content-group level using fixed OOF candidate scores."""
    N = len(labels)
    # Precompute OOF probabilities once? No — permuting labels changes y during LogisticRegression fit!
    # For 500 permutations fast enough? Let's check: 1 fit on (32000, 64) takes ~0.1s -> 500 * 5 * 0.1s = 250s.
    # Instead, use warm/fast L-BFGS or subsampled/exact GroupKFold: 500 reps with max_iter=300 on float32/64.
    # Actually let's time 5 perms; for 500 reps, precomputing SVD or Ridge/LogisticRegression(tol=1e-3, max_iter=300) is ~30s!
    rng = np.random.default_rng(seed)
    uniq = np.unique(groups)
    grp_to_idx = [np.where(groups == u)[0] for u in uniq]
    # Canonical label per content group
    grp_labels = np.array([int(labels[idx[0]]) for idx in grp_to_idx], dtype=np.int64)

    g = np.repeat(groups, K)
    splits = list(GroupKFold(n_splits=n_splits).split(X, np.zeros(N * K), groups=g))
    # Pre-scale each fold once (X does not change across permutations!)
    scaled_splits = []
    for tr, te in splits:
        sc = StandardScaler().fit(X[tr])
        te_win = np.unique(te // K)
        scaled_splits.append((tr, te, sc.transform(X[tr]), sc.transform(X[te]), te_win))

    null_accs = np.empty(n_perm, dtype=np.float64)
    for p in range(n_perm):
        perm_grp_lbl = rng.permutation(grp_labels)
        lbl_p = np.empty(N, dtype=np.int64)
        for idx, gl in zip(grp_to_idx, perm_grp_lbl):
            lbl_p[idx] = gl
        y_p = np.zeros(N * K, dtype=np.int64)
        y_p[np.arange(N) * K + lbl_p] = 1
        oof = np.zeros(N * K, dtype=np.float64)
        for tr, te, X_tr, X_te, _ in scaled_splits:
            clf = LogisticRegression(C=float(C), max_iter=300, tol=1e-3, random_state=seed)
            clf.fit(X_tr, y_p[tr])
            oof[te] = clf.predict_proba(X_te)[:, 1]
        preds = oof.reshape(N, K).argmax(1)
        null_accs[p] = float((preds == lbl_p).mean())

    p_val = float((np.sum(null_accs >= observed_acc) + 1) / (n_perm + 1))
    return {
        "observed_acc": float(observed_acc),
        "null_mean": float(null_accs.mean()),
        "null_std": float(null_accs.std()),
        "null_p95": float(np.percentile(null_accs, 95)),
        "null_max": float(null_accs.max()),
        "p_value": p_val,
        "n_perm": int(n_perm),
    }


def _audit_qmatch(A_raw: np.ndarray, A_qm: np.ndarray) -> dict[str, Any]:
    """Audit cross-candidate equality of A_qm across all windows and bands."""
    N, K, T, M = A_qm.shape
    max_sorted_diff = 0.0
    mean_sorted_diff_acc = 0.0
    max_mean_diff = 0.0
    max_std_diff = 0.0
    max_rms_diff = 0.0
    max_q_diff = 0.0
    max_kurt_diff = 0.0
    max_skew_diff = 0.0
    max_gini_diff = 0.0
    max_hist_l1 = 0.0
    raw_rms_diffs = []

    ar = np.arange(1, T + 1, dtype=np.float64)
    for m in range(M):
        qm = A_qm[:, :, :, m].astype(np.float64)
        rw = A_raw[:, :, :, m].astype(np.float64)
        raw_rms = np.sqrt(np.mean(rw ** 2, axis=2))
        raw_rms_diffs.append(float(np.mean(raw_rms.max(axis=1) - raw_rms.min(axis=1))))

        s_qm = np.sort(qm, axis=2)
        s_diff = np.max(np.abs(s_qm - s_qm[:, :1, :]), axis=(1, 2))
        max_sorted_diff = max(max_sorted_diff, float(s_diff.max()))
        mean_sorted_diff_acc += float(s_diff.mean()) / M

        mu = qm.mean(axis=2)
        sd = qm.std(axis=2)
        rms = np.sqrt(np.mean(qm ** 2, axis=2))
        qs = np.percentile(qm, [10, 50, 90], axis=2)  # (3, N, K)
        ku = kurtosis(qm, axis=2)
        sk = skew(qm, axis=2)
        a_abs = np.sort(np.abs(qm), axis=2)
        gini = 2.0 * (a_abs * ar).sum(axis=2) / (T * a_abs.sum(axis=2) + 1e-12) - (T + 1) / T

        max_mean_diff = max(max_mean_diff, float((mu.max(1) - mu.min(1)).max()))
        max_std_diff = max(max_std_diff, float((sd.max(1) - sd.min(1)).max()))
        max_rms_diff = max(max_rms_diff, float((rms.max(1) - rms.min(1)).max()))
        max_q_diff = max(max_q_diff, float((qs.max(2) - qs.min(2)).max()))
        max_kurt_diff = max(max_kurt_diff, float((ku.max(1) - ku.min(1)).max()))
        max_skew_diff = max(max_skew_diff, float((sk.max(1) - sk.min(1)).max()))
        max_gini_diff = max(max_gini_diff, float((gini.max(1) - gini.min(1)).max()))

        # Sample 200 windows for 10-bin histogram L1 distance
        edges = np.linspace(-4.0, 4.0, 11)
        for i in range(0, N, max(1, N // 200)):
            h0, _ = np.histogram(qm[i, 0], bins=edges, density=True)
            for k in range(1, K):
                hk, _ = np.histogram(qm[i, k], bins=edges, density=True)
                max_hist_l1 = max(max_hist_l1, float(np.sum(np.abs(h0 - hk)) * (edges[1] - edges[0])))

    return {
        "n_windows": int(N),
        "n_bands": int(M),
        "raw_mean_rms_spread": float(np.mean(raw_rms_diffs)),
        "max_sorted_val_diff": max_sorted_diff,
        "mean_sorted_val_diff": mean_sorted_diff_acc,
        "max_mean_diff": max_mean_diff,
        "max_std_diff": max_std_diff,
        "max_rms_diff": max_rms_diff,
        "max_quantile_diff_p10_p50_p90": max_q_diff,
        "max_kurtosis_diff": max_kurt_diff,
        "max_skew_diff": max_skew_diff,
        "max_gini_diff": max_gini_diff,
        "max_hist_l1_dist": max_hist_l1,
    }


def main(argv: list[str] | None = None) -> dict[str, Any]:
    p = argparse.ArgumentParser(description="Forensic audit of Exp H1 audio-only probe")
    p.add_argument("--cache-dir", required=True)
    p.add_argument("--out-json", default=None)
    p.add_argument("--n-perm", type=int, default=500)
    p.add_argument("--n-boot", type=int, default=2000)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args(argv)

    cdir = Path(args.cache_dir)
    data_mb = build_eeg_subset_dataset(
        montage="temporal_6ch_fc_cp",
        ref_mode="good_subset_car",
        window_sec=10.0,
        hop_sec=5.0,
        cache_dir=cdir,
        align_mode="legacy",
        cache_version="v2_repaired",
        bad_ch_policy="keep",
        audio_feature_type="gammatone8",
        n_audio_bands=8,
    )
    win_content = content_per_window(data_mb)
    win_subjects = subject_per_window(data_mb)
    bank_raw = make_multiband_candidate_bank(data_mb, construction="raw")
    bank_qm = make_multiband_candidate_bank(data_mb, construction="qmatch")
    A_qm = bank_qm["A"]
    labels = bank_qm["pos"]
    N, K, T, M = A_qm.shape

    # Phase 1 & 2: Exact reproduction + grouping audit
    band_feats = [shape_features(A_qm[:, :, :, m].reshape(N * K, T)) for m in range(M)]
    X_all = np.concatenate(band_feats, axis=1)
    repro = _run_probe_matrix(X_all, labels, win_content, K=K, n_splits=5, C=1.0, seed=args.seed)

    # Check if np.arange(N)//5 matches actual (subject, trial_id) or content_tid
    _, trial_counts = np.unique(data_mb["trial_ids"], return_counts=True)
    _, content_counts = np.unique(win_content, return_counts=True)
    grouping_audit = {
        "n_trials": int(len(data_mb["trial_meta_ids"])),
        "n_windows": int(N),
        "n_candidates": int(K),
        "n_bands": int(M),
        "n_content_ids": int(len(np.unique(win_content))),
        "n_subjects": int(len(np.unique(win_subjects))),
        "windows_per_trial_min_max": [int(trial_counts.min()), int(trial_counts.max())],
        "windows_per_content_min_max": [int(content_counts.min()), int(content_counts.max())],
        "att_dist": {int(k): int(v) for k, v in zip(*np.unique(labels, return_counts=True))},
        "X_shape": list(X_all.shape),
        "max_content_group_overlap": int(repro["max_group_overlap"]),
    }

    # Phase 3: Mathematical qmatch audit
    qmatch_audit = _audit_qmatch(bank_raw["A"], A_qm)

    # Phase 4: Feature & band decomposition
    ablation_combined: dict[str, dict[str, Any]] = {}
    for gname, f_idx in FEATURE_GROUPS.items():
        cols = [bf[:, list(f_idx)] for bf in band_feats]
        Xg = np.concatenate(cols, axis=1)
        r = _run_probe_matrix(Xg, labels, win_content, K=K, n_splits=5, C=1.0, seed=args.seed)
        ablation_combined[gname] = {"accuracy": r["accuracy"], "fold_std": r["fold_std"], "fold_accs": r["fold_accs"]}

    ablation_per_band: dict[str, dict[str, float]] = {}
    for m in range(M):
        ablation_per_band[f"band_{m}"] = {}
        for gname, f_idx in FEATURE_GROUPS.items():
            Xm = band_feats[m][:, list(f_idx)]
            r = _run_probe_matrix(Xm, labels, win_content, K=K, n_splits=5, C=1.0, seed=args.seed)
            ablation_per_band[f"band_{m}"][gname] = r["accuracy"]

    # Phase 5: Statistical robustness & nested-CV regularization sweep
    boot_mb = _cluster_bootstrap_ci(repro["correct_vec"], win_content, n_boot=args.n_boot, seed=args.seed)
    perm_mb = _permutation_test_grouped(
        X_all, labels, win_content, repro["accuracy"],
        K=K, n_splits=5, C=1.0, n_perm=args.n_perm, seed=args.seed,
    )

    # Multi-seed content-order shuffling for 5 distinct GroupKFold partitions
    uniq_c = np.unique(win_content)
    seed_accs: list[float] = []
    for s in [42, 43, 44, 45, 46]:
        rng_s = np.random.default_rng(s)
        shuf_c = rng_s.permutation(uniq_c)
        c_to_int = {c: i for i, c in enumerate(shuf_c)}
        g_s = np.array([c_to_int[c] for c in win_content], dtype=np.int64)
        rs = _run_probe_matrix(X_all, labels, g_s, K=K, n_splits=5, C=1.0, seed=s)
        seed_accs.append(rs["accuracy"])

    # Nested group-disjoint regularization sweep
    c_grid = [0.0001, 0.001, 0.01, 0.1, 1.0, 10.0]
    reg_outer_accs = {
        str(c): _run_probe_matrix(X_all, labels, win_content, K=K, n_splits=5, C=c, seed=args.seed)["accuracy"]
        for c in c_grid
    }
    # Nested inner-CV selection
    y_all = np.zeros(N * K, dtype=np.int64)
    y_all[np.arange(N) * K + labels] = 1
    g_rep = np.repeat(win_content, K)
    nested_preds = np.zeros(N, dtype=np.int64)
    selected_cs: list[float] = []
    for tr, te in GroupKFold(n_splits=5).split(X_all, y_all, groups=g_rep):
        tr_win = np.unique(tr // K)
        te_win = np.unique(te // K)
        X_tr_win = X_all[tr].reshape(len(tr_win) * K, -1)
        best_c, best_inner = c_grid[0], -1.0
        for c in c_grid:
            r_in = _run_probe_matrix(
                X_tr_win, labels[tr_win], win_content[tr_win], K=K, n_splits=4, C=c, seed=args.seed
            )
            if r_in["accuracy"] > best_inner:
                best_inner = r_in["accuracy"]
                best_c = c
        selected_cs.append(best_c)
        sc = StandardScaler().fit(X_all[tr])
        clf = LogisticRegression(C=best_c, max_iter=2000, random_state=args.seed).fit(sc.transform(X_all[tr]), y_all[tr])
        oof_te = clf.predict_proba(sc.transform(X_all[te]))[:, 1].reshape(len(te_win), K)
        nested_preds[te_win] = oof_te.argmax(1)
    nested_acc = float((nested_preds == labels).mean())

    # Phase 6: Fair Broadband vs Gammatone8 comparison
    bb_res: dict[str, Any] | None = None
    bb_dir = cdir / "preprocessed_64hz_v2_temporal_6ch_fc_cp_good_subset_car"
    if bb_dir.exists():
        # Check if aud_0 exists in v2_repaired npz
        first_npz = next(bb_dir.glob("*.npz"), None)
        if first_npz is not None:
            z0 = np.load(first_npz, allow_pickle=False)
            if "aud_0" in z0:
                data_bb = build_eeg_subset_dataset(
                    montage="temporal_6ch_fc_cp",
                    ref_mode="good_subset_car",
                    window_sec=10.0,
                    hop_sec=5.0,
                    cache_dir=cdir,
                    align_mode="legacy",
                    cache_version="v2_repaired",
                    bad_ch_policy="keep",
                    audio_feature_type="broadband",
                )
                bank_bb = make_candidate_bank(data_bb, construction="qmatch", window_sec=10.0, hop_sec=5.0, seed=args.seed)
                X_bb = shape_features(bank_bb["A"].reshape(N * K, T))
                r_bb = _run_probe_matrix(X_bb, bank_bb["pos"], content_per_window(data_bb), K=K, n_splits=5, C=1.0, seed=args.seed)
                boot_bb = _cluster_bootstrap_ci(r_bb["correct_vec"], content_per_window(data_bb), n_boot=args.n_boot, seed=args.seed)
                perm_bb = _permutation_test_grouped(
                    X_bb, bank_bb["pos"], content_per_window(data_bb), r_bb["accuracy"],
                    K=K, n_splits=5, C=1.0, n_perm=args.n_perm, seed=args.seed,
                )
                bb_res = {
                    "accuracy": r_bb["accuracy"],
                    "fold_mean": r_bb["fold_mean"],
                    "fold_std": r_bb["fold_std"],
                    "fold_accs": r_bb["fold_accs"],
                    "bootstrap_ci": boot_bb,
                    "permutation_test": perm_bb,
                }

    report = {
        "phase1_reproduction": {
            "accuracy": repro["accuracy"],
            "fold_accs": repro["fold_accs"],
            "fold_mean": repro["fold_mean"],
            "fold_std": repro["fold_std"],
        },
        "phase2_grouping_audit": grouping_audit,
        "phase3_qmatch_audit": qmatch_audit,
        "phase4_ablation_combined": ablation_combined,
        "phase4_ablation_per_band": ablation_per_band,
        "phase5_statistical_robustness": {
            "bootstrap_ci": boot_mb,
            "permutation_test": perm_mb,
            "multi_seed_content_shuffles": {
                "accs": seed_accs,
                "mean": float(np.mean(seed_accs)),
                "std": float(np.std(seed_accs)),
            },
            "regularization_sweep_outer": reg_outer_accs,
            "nested_cv_selected_cs": selected_cs,
            "nested_cv_accuracy": nested_acc,
        },
        "phase6_broadband_comparison": bb_res,
    }
    out_txt = json.dumps(report, indent=2)
    if args.out_json:
        Path(args.out_json).write_text(out_txt, encoding="utf-8")
    print(out_txt)
    return report


if __name__ == "__main__":
    main()
