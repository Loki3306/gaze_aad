"""Forensic re-audit of the Exp H1 multi-band audio-only shortcut probe.

Read-only diagnostic script covering Phases 1-6 (parallelized for multi-CPU + multi-GPU):
1. Exact reproduction of the 8-band Gammatone audio-only probe.
2. GroupKFold grouping, candidate ordering, and label alignment audit.
3. Mathematical qmatch audit across all windows & bands on the real H1 cache.
4. shape_features() decomposition (distribution vs modulation subbands) per band & combined.
5. Statistical robustness (fold-wise, multi-seed content-shuffled GroupKFold,
   content-cluster bootstrap 95% CI, 500-rep group-preserving permutation test on GPU,
   and nested group-disjoint inner-CV regularization sweep).
6. Fair side-by-side Broadband vs Gammatone8 comparison on identical groups & splits.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from scipy.stats import kurtosis, skew
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data.audio_loader import load_trial_audio_files
from src.data.dataset_access import fetch_json_file
from src.data.hf_streaming import DEFAULT_REPO_ID
from src.data.maestro_builder import (
    _load_or_compute_multiband_audio_64hz,
    _load_or_compute_subset_trial_64hz,
    build_eeg_subset_dataset,
)
from src.data.trial_loader import load_eeg_trial, load_metadata_bundle, load_timing_json
from src.preprocessing.audio_preprocessing import make_candidate_bank, shape_features
from src.preprocessing.montage import resolve_montage_channels
from src.preprocessing.multiband_audio import make_multiband_candidate_bank
from src.preprocessing.windowing import content_per_window, subject_per_window

FEATURE_GROUPS: dict[str, tuple[int, ...]] = {
    "dist_only": (0, 1, 2, 3, 7),
    "mod_only": (4, 5, 6),
    "mod_0.5_4_only": (4,),
    "mod_4_8_only": (5,),
    "mod_8_20_only": (6,),
    "mod_all": (4, 5, 6),
    "all_features": (0, 1, 2, 3, 4, 5, 6, 7),
}


def _download_trial_assets(
    tid: str,
    subjects: list[str],
    audio_manifest: dict[str, dict[str, str]],
    cdir: Path,
) -> None:
    load_trial_audio_files(tid, audio_manifest, repo_id=DEFAULT_REPO_ID, cache_dir=cdir)
    for sid in subjects:
        load_timing_json(sid, tid, repo_id=DEFAULT_REPO_ID, cache_dir=cdir)
        load_eeg_trial(sid, tid, repo_id=DEFAULT_REPO_ID, cache_dir=cdir)


def _process_subject_chunk(args_tuple: tuple[str, list[str], str]) -> int:
    sid, tids, cache_dir_str = args_tuple
    cdir = Path(cache_dir_str)
    meta = load_metadata_bundle(repo_id=DEFAULT_REPO_ID, cache_dir=cdir)
    audio_manifest = fetch_json_file("metadata/audio_manifest.json", repo_id=DEFAULT_REPO_ID, cache_dir=cdir)
    selected = resolve_montage_channels("temporal_6ch_fc_cp")
    eeg_mem: dict[tuple[str, str, str], list[np.ndarray]] = {}
    mb_mem: dict[tuple[str, str, str, str, int], list[np.ndarray]] = {}
    for tid in tids:
        _load_or_compute_subset_trial_64hz(
            sid=sid,
            tid=tid,
            montage_key="temporal_6ch_fc_cp",
            montage=selected,
            ref_mode="good_subset_car",
            audio_layout=meta["audio_layout"],
            audio_manifest=audio_manifest,
            repo_id=DEFAULT_REPO_ID,
            cache_dir=cdir,
            audio_env_mem=eeg_mem,
            align_mode="legacy",
            cache_version="v2_repaired",
            bad_ch_policy="keep",
        )
        _load_or_compute_multiband_audio_64hz(
            sid=sid,
            tid=tid,
            audio_layout=meta["audio_layout"],
            audio_manifest=audio_manifest,
            repo_id=DEFAULT_REPO_ID,
            cache_dir=cdir,
            audio_mb_mem=mb_mem,
            align_mode="legacy",
            audio_feature_type="gammatone8",
            n_audio_bands=8,
        )
    return len(tids)


def _prewarm_cache_parallel(cdir: Path) -> None:
    """Download HF assets in parallel threads, then build v2_repaired + gammatone8 caches across all CPU cores."""
    mb_dir = cdir / "preprocessed_64hz_mb_gammatone8"
    bb_dir = cdir / "preprocessed_64hz_v2_temporal_6ch_fc_cp_good_subset_car"
    if mb_dir.exists() and len(list(mb_dir.glob("*.npz"))) >= 1600 and bb_dir.exists() and len(list(bb_dir.glob("*.npz"))) >= 1600:
        print("[prewarm] Both v2_repaired and gammatone8 caches already have >=1600 .npz files; skipping.", flush=True)
        return

    t0 = time.time()
    meta = load_metadata_bundle(repo_id=DEFAULT_REPO_ID, cache_dir=cdir)
    audio_manifest = fetch_json_file("metadata/audio_manifest.json", repo_id=DEFAULT_REPO_ID, cache_dir=cdir)
    trials_df = meta["trials"]
    tids = [str(x) for x in trials_df[trials_df["kind"] == "main"]["trial_id"].tolist()]
    subjects = [f"S{i:02d}" for i in range(1, 17)]

    print(f"[prewarm] Downloading assets for {len(tids)} trials x {len(subjects)} subjects (8 threads)...", flush=True)
    with ThreadPoolExecutor(max_workers=8) as tex:
        list(tex.map(lambda tid: _download_trial_assets(tid, subjects, audio_manifest, cdir), tids))
    print(f"[prewarm] Downloads ready in {time.time() - t0:.1f}s. Extracting caches across {os.cpu_count()} CPUs...", flush=True)

    t1 = time.time()
    tasks = [(sid, tids, str(cdir)) for sid in subjects]
    with ProcessPoolExecutor(max_workers=min(len(subjects), os.cpu_count() or 4)) as pex:
        list(pex.map(_process_subject_chunk, tasks))
    print(f"[prewarm] Parallel cache extraction finished in {time.time() - t1:.1f}s.", flush=True)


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
    picks = rng.integers(0, n_g, size=(n_boot, n_g))
    boots = grp_means[picks].mean(axis=1)
    return {
        "mean": float(correct.mean()),
        "ci_low": float(np.percentile(boots, 2.5)),
        "ci_high": float(np.percentile(boots, 97.5)),
        "n_groups": int(n_g),
        "n_boot": int(n_boot),
    }


def _gpu_batched_logreg_shard(
    X_tr_np: np.ndarray,
    X_te_np: np.ndarray,
    Y_tr_np: np.ndarray,
    C: float,
    device_str: str,
    steps: int = 160,
) -> np.ndarray:
    """Fit P binary L2-regularized logistic regressions simultaneously on one GPU/CPU."""
    device = torch.device(device_str)
    X_tr = torch.from_numpy(X_tr_np).to(device=device, dtype=torch.float32)
    X_te = torch.from_numpy(X_te_np).to(device=device, dtype=torch.float32)
    Y_tr = torch.from_numpy(Y_tr_np).to(device=device, dtype=torch.float32)  # (N_tr, P)
    n_feat = X_tr.shape[1]
    n_perm = Y_tr.shape[1]

    W = torch.zeros((n_feat, n_perm), device=device, dtype=torch.float32, requires_grad=True)
    b = torch.zeros((1, n_perm), device=device, dtype=torch.float32, requires_grad=True)
    opt = torch.optim.Adam([W, b], lr=0.15)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)
    l2_coef = 0.5 / float(C)

    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        logits = X_tr @ W + b
        loss = F.binary_cross_entropy_with_logits(logits, Y_tr, reduction="sum") + l2_coef * (W * W).sum()
        loss.backward()
        opt.step()
        sched.step()

    with torch.no_grad():
        probs = torch.sigmoid(X_te @ W + b).cpu().numpy()
    return probs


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
    lbl_perms: np.ndarray | None = None,
    Y_perms: np.ndarray | None = None,
    return_null_accs: bool = False,
) -> dict[str, Any]:
    """Group-preserving permutation test parallelized across available GPUs (or CPU fallback)."""
    N = len(labels)
    uniq = np.unique(groups)
    grp_to_idx = [np.where(groups == u)[0] for u in uniq]
    att_constant_per_group = all(len(np.unique(labels[idx])) == 1 for idx in grp_to_idx)
    if lbl_perms is None or Y_perms is None:
        rng = np.random.default_rng(seed)
        grp_labels = np.array([int(labels[idx[0]]) for idx in grp_to_idx], dtype=np.int64)
        lbl_perms = np.empty((n_perm, N), dtype=np.int64)
        Y_perms = np.zeros((N * K, n_perm), dtype=np.float32)
        win_offsets = np.arange(N) * K
        for p in range(n_perm):
            perm_grp_lbl = rng.permutation(grp_labels)
            for idx, gl in zip(grp_to_idx, perm_grp_lbl):
                lbl_perms[p, idx] = gl
            Y_perms[win_offsets + lbl_perms[p], p] = 1.0
    else:
        n_perm = int(lbl_perms.shape[0])

    n_gpus = torch.cuda.device_count()
    devices = [f"cuda:{i}" for i in range(n_gpus)] if n_gpus > 0 else ["cpu"]
    shards = np.array_split(np.arange(n_perm), len(devices))

    g = np.repeat(groups, K)
    oof_probs = np.zeros((N * K, n_perm), dtype=np.float32)
    for tr, te in GroupKFold(n_splits=n_splits).split(X, np.zeros(N * K), groups=g):
        sc = StandardScaler().fit(X[tr])
        X_tr = sc.transform(X[tr]).astype(np.float32)
        X_te = sc.transform(X[te]).astype(np.float32)
        if len(devices) > 1:
            with ThreadPoolExecutor(max_workers=len(devices)) as ex:
                futs = [
                    ex.submit(_gpu_batched_logreg_shard, X_tr, X_te, Y_perms[tr][:, sh], C, dev)
                    for sh, dev in zip(shards, devices)
                ]
                for sh, fut in zip(shards, futs):
                    oof_probs[np.ix_(te, sh)] = fut.result()
        else:
            oof_probs[te] = _gpu_batched_logreg_shard(X_tr, X_te, Y_perms[tr], C, devices[0])

    preds = oof_probs.reshape(N, K, n_perm).argmax(axis=1)  # (N, n_perm)
    null_accs = (preds == lbl_perms.T).mean(axis=0)
    p_val = float((np.sum(null_accs >= observed_acc) + 1) / (n_perm + 1))
    out: dict[str, Any] = {
        "observed_acc": float(observed_acc),
        "null_mean": float(null_accs.mean()),
        "null_std": float(null_accs.std()),
        "null_p95": float(np.percentile(null_accs, 95)),
        "null_p99": float(np.percentile(null_accs, 99)),
        "null_max": float(null_accs.max()),
        "p_value": p_val,
        "n_perm": int(n_perm),
        "att_constant_per_group": bool(att_constant_per_group),
        "devices_used": devices,
    }
    if return_null_accs:
        out["null_accs"] = null_accs
    return out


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
        qs = np.percentile(qm, [10, 50, 90], axis=2)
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
    t_start = time.time()
    p = argparse.ArgumentParser(description="Forensic audit of Exp H1 audio-only probe")
    p.add_argument("--cache-dir", required=True)
    p.add_argument("--out-json", default=None)
    p.add_argument("--n-perm", type=int, default=500)
    p.add_argument("--n-boot", type=int, default=2000)
    p.add_argument("--skip-prewarm", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args(argv)

    cdir = Path(args.cache_dir)
    if not args.skip_prewarm:
        _prewarm_cache_parallel(cdir)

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

    # Parallel shape_features across the 8 bands
    with ThreadPoolExecutor(max_workers=min(M, os.cpu_count() or 4)) as ex:
        band_feats = list(ex.map(lambda m: shape_features(A_qm[:, :, :, m].reshape(N * K, T)), range(M)))
    X_all = np.concatenate(band_feats, axis=1)

    repro = _run_probe_matrix(X_all, labels, win_content, K=K, n_splits=5, C=1.0, seed=args.seed)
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

    qmatch_audit = _audit_qmatch(bank_raw["A"], A_qm)

    # Parallelize ablations & C-sweep across CPU threads
    n_workers = min(8, os.cpu_count() or 4)
    with ThreadPoolExecutor(max_workers=n_workers) as ex:
        comb_futs = {
            gname: ex.submit(
                _run_probe_matrix,
                np.concatenate([bf[:, list(f_idx)] for bf in band_feats], axis=1),
                labels,
                win_content,
                K=K,
                n_splits=5,
                C=1.0,
                seed=args.seed,
            )
            for gname, f_idx in FEATURE_GROUPS.items()
        }
        band_futs = {
            (m, gname): ex.submit(
                _run_probe_matrix,
                band_feats[m][:, list(f_idx)],
                labels,
                win_content,
                K=K,
                n_splits=5,
                C=1.0,
                seed=args.seed,
            )
            for m in range(M)
            for gname, f_idx in FEATURE_GROUPS.items()
        }
        c_grid = [0.0001, 0.001, 0.01, 0.1, 1.0, 10.0]
        reg_futs = {
            str(c): ex.submit(_run_probe_matrix, X_all, labels, win_content, K=K, n_splits=5, C=c, seed=args.seed)
            for c in c_grid
        }

        ablation_combined = {
            gname: {
                "accuracy": f.result()["accuracy"],
                "fold_std": f.result()["fold_std"],
                "fold_accs": f.result()["fold_accs"],
            }
            for gname, f in comb_futs.items()
        }
        ablation_per_band = {
            f"band_{m}": {gname: band_futs[(m, gname)].result()["accuracy"] for gname in FEATURE_GROUPS}
            for m in range(M)
        }
        reg_outer_accs = {c_str: f.result()["accuracy"] for c_str, f in reg_futs.items()}

    boot_mb = _cluster_bootstrap_ci(repro["correct_vec"], win_content, n_boot=args.n_boot, seed=args.seed)
    perm_mb = _permutation_test_grouped(
        X_all, labels, win_content, repro["accuracy"],
        K=K, n_splits=5, C=1.0, n_perm=args.n_perm, seed=args.seed,
    )

    uniq_c = np.unique(win_content)
    seed_accs: list[float] = []
    for s in [42, 43, 44, 45, 46]:
        shuf_c = np.random.default_rng(s).permutation(uniq_c)
        c_to_int = {c: i for i, c in enumerate(shuf_c)}
        g_s = np.array([c_to_int[c] for c in win_content], dtype=np.int64)
        seed_accs.append(_run_probe_matrix(X_all, labels, g_s, K=K, n_splits=5, C=1.0, seed=s)["accuracy"])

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
        nested_preds[te_win] = clf.predict_proba(sc.transform(X_all[te]))[:, 1].reshape(len(te_win), K).argmax(1)
    nested_acc = float((nested_preds == labels).mean())

    bb_res: dict[str, Any] | None = None
    bb_dir = cdir / "preprocessed_64hz_v2_temporal_6ch_fc_cp_good_subset_car"
    if bb_dir.exists():
        first_npz = next(bb_dir.glob("*.npz"), None)
        if first_npz is not None and "aud_0" in np.load(first_npz, allow_pickle=False):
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
        "runtime_sec": round(time.time() - t_start, 2),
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
