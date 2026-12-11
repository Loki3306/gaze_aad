"""Exp H1b: Estimator calibration (sklearn vs GPU batched logreg) and 5,000-perm validation of Order C."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.audit_h1_audio_probe import (
    FEATURE_GROUPS,
    _cluster_bootstrap_ci,
    _gpu_batched_logreg_shard,
    _permutation_test_grouped,
    _run_probe_matrix,
)
from scripts.audit_h1_modulation_validation import equalize_modulation_4_8_hz
from src.data.maestro_builder import build_eeg_subset_dataset
from src.preprocessing.audio_preprocessing import shape_features
from src.preprocessing.multiband_audio import (
    make_multiband_candidate_bank,
    quantile_match_multiband_candidates,
)
from src.preprocessing.windowing import content_per_window


def calibrate_sklearn_vs_gpu(
    X: np.ndarray,
    labels: np.ndarray,
    groups: np.ndarray,
    lbl_perms: np.ndarray,
    Y_perms: np.ndarray,
    *,
    K: int = 4,
    C: float = 1.0,
    steps_list: tuple[int, ...] = (160, 400, 800),
    seed: int = 42,
) -> dict[str, Any]:
    """Compare sklearn LogisticRegression against _gpu_batched_logreg_shard on identical folds & permutations."""
    import torch

    n_cal = int(lbl_perms.shape[0])
    N = len(labels)
    g = np.repeat(groups, K)
    splits = list(GroupKFold(n_splits=5).split(X, np.zeros(N * K), groups=g))

    # 1. Run exact sklearn on the n_cal permutations
    sk_probs = np.zeros((N * K, n_cal), dtype=np.float32)
    for tr, te in splits:
        sc = StandardScaler().fit(X[tr])
        X_tr = sc.transform(X[tr])
        X_te = sc.transform(X[te])
        for p in range(n_cal):
            clf = LogisticRegression(C=float(C), max_iter=2000, random_state=seed)
            clf.fit(X_tr, Y_perms[tr, p].astype(np.int64))
            sk_probs[te, p] = clf.predict_proba(X_te)[:, 1].astype(np.float32)
    sk_preds = sk_probs.reshape(N, K, n_cal).argmax(axis=1)
    sk_accs = (sk_preds == lbl_perms.T).mean(axis=0)

    dev = "cuda:0" if torch.cuda.is_available() else "cpu"
    results: dict[str, Any] = {
        "n_cal_perms": n_cal,
        "device": dev,
        "sklearn": {
            "null_mean": float(sk_accs.mean()),
            "null_std": float(sk_accs.std()),
            "null_p95": float(np.percentile(sk_accs, 95)),
        },
        "gpu_by_steps": {},
    }

    for steps in steps_list:
        gpu_probs = np.zeros((N * K, n_cal), dtype=np.float32)
        for tr, te in splits:
            sc = StandardScaler().fit(X[tr])
            X_tr = sc.transform(X[tr]).astype(np.float32)
            X_te = sc.transform(X[te]).astype(np.float32)
            gpu_probs[te] = _gpu_batched_logreg_shard(X_tr, X_te, Y_perms[tr], C, dev, steps=steps)
        gpu_preds = gpu_probs.reshape(N, K, n_cal).argmax(axis=1)
        gpu_accs = (gpu_preds == lbl_perms.T).mean(axis=0)

        prob_diff = np.abs(gpu_probs - sk_probs)
        acc_diff = gpu_accs - sk_accs
        results["gpu_by_steps"][str(steps)] = {
            "mean_abs_prob_diff": float(prob_diff.mean()),
            "max_abs_prob_diff": float(prob_diff.max()),
            "pred_agreement_rate": float((gpu_preds == sk_preds).mean()),
            "null_mean": float(gpu_accs.mean()),
            "null_std": float(gpu_accs.std()),
            "mean_abs_acc_diff": float(np.abs(acc_diff).mean()),
            "max_abs_acc_diff": float(np.abs(acc_diff).max()),
        }
    return results


def main(argv: list[str] | None = None) -> dict[str, Any]:
    t0 = time.time()
    p = argparse.ArgumentParser(description="Exp H1b calibration and 5,000-perm validation of Order C")
    p.add_argument("--cache-dir", required=True)
    p.add_argument("--out-json", default=None)
    p.add_argument("--n-cal", type=int, default=100)
    p.add_argument("--n-perm", type=int, default=5000)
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
    bank_raw = make_multiband_candidate_bank(data_mb, construction="raw")
    A_raw = bank_raw["A"]
    labels = bank_raw["pos"]
    N, K, T, M = A_raw.shape

    # Order C: 4-8 Hz modulation equalization -> per-band qmatch
    A_order_c = quantile_match_multiband_candidates(
        equalize_modulation_4_8_hz(A_raw, fs=64.0, low_hz=4.0, high_hz=8.0, taper_hz=1.0)
    )
    with ThreadPoolExecutor(max_workers=min(M, os.cpu_count() or 4)) as ex:
        band_feats = list(ex.map(lambda m: shape_features(A_order_c[:, :, :, m].reshape(N * K, T)), range(M)))

    X_all = np.concatenate(band_feats, axis=1)
    X_mod48 = np.concatenate([bf[:, [5]] for bf in band_feats], axis=1)
    X_dist = np.concatenate([bf[:, list(FEATURE_GROUPS["dist_only"])] for bf in band_feats], axis=1)
    X_mod = np.concatenate([bf[:, list(FEATURE_GROUPS["mod_only"])] for bf in band_feats], axis=1)

    # Pre-generate n_perm grouped permutations
    uniq = np.unique(win_content)
    grp_to_idx = [np.where(win_content == u)[0] for u in uniq]
    grp_labels = np.array([int(labels[idx[0]]) for idx in grp_to_idx], dtype=np.int64)
    rng = np.random.default_rng(args.seed)
    lbl_perms = np.empty((args.n_perm, N), dtype=np.int64)
    Y_perms = np.zeros((N * K, args.n_perm), dtype=np.float32)
    win_offsets = np.arange(N) * K
    for pi in range(args.n_perm):
        perm_grp_lbl = rng.permutation(grp_labels)
        for idx, gl in zip(grp_to_idx, perm_grp_lbl):
            lbl_perms[pi, idx] = gl
        Y_perms[win_offsets + lbl_perms[pi], pi] = 1.0

    # 1. Calibration on first n_cal permutations (on X_all)
    cal = calibrate_sklearn_vs_gpu(
        X_all, labels, win_content, lbl_perms[: args.n_cal], Y_perms[:, : args.n_cal],
        K=K, C=1.0, steps_list=(160, 400, 800), seed=args.seed,
    )

    # 2. 5,000 grouped permutations + 2,000 cluster bootstrap on Order C
    order_c_stats: dict[str, Any] = {}
    for name, X_mat in (
        ("all_features", X_all),
        ("mod_4_8_only", X_mod48),
        ("dist_only", X_dist),
        ("mod_only", X_mod),
    ):
        obs = _run_probe_matrix(X_mat, labels, win_content, K=K, n_splits=5, C=1.0, seed=args.seed)
        perm = _permutation_test_grouped(
            X_mat, labels, win_content, obs["accuracy"],
            K=K, n_splits=5, C=1.0, n_perm=args.n_perm, seed=args.seed,
            lbl_perms=lbl_perms, Y_perms=Y_perms,
        )
        boot = _cluster_bootstrap_ci(obs["correct_vec"], win_content, n_boot=args.n_boot, seed=args.seed)
        order_c_stats[name] = {
            "observed_acc": obs["accuracy"],
            "fold_accs": obs["fold_accs"],
            "fold_std": obs["fold_std"],
            "bootstrap_ci": boot,
            "permutation": perm,
        }

    report = {
        "runtime_sec": round(time.time() - t0, 2),
        "calibration_100_perms": cal,
        "order_c_5000_perm_validation": order_c_stats,
    }
    out_txt = json.dumps(report, indent=2)
    if args.out_json:
        Path(args.out_json).write_text(out_txt, encoding="utf-8")
    print(out_txt)
    return report


if __name__ == "__main__":
    main()
