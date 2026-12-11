"""Exp H1: Grouped permutation validation, paired broadband vs Gammatone8 bootstrap, and 4-8 Hz modulation equalization diagnostic.

Strictly read-only on production code and existing caches.
"""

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

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.audit_h1_audio_probe import (
    FEATURE_GROUPS,
    _audit_qmatch,
    _permutation_test_grouped,
    _prewarm_cache_parallel,
    _run_probe_matrix,
)
from src.data.maestro_builder import build_eeg_subset_dataset
from src.preprocessing.audio_preprocessing import make_candidate_bank, shape_features
from src.preprocessing.multiband_audio import (
    make_multiband_candidate_bank,
    quantile_match_multiband_candidates,
)
from src.preprocessing.windowing import content_per_window


def smooth_band_mask(
    freqs_hz: np.ndarray,
    low_hz: float = 4.0,
    high_hz: float = 8.0,
    taper_hz: float = 1.0,
) -> np.ndarray:
    """Smooth raised-cosine frequency mask on [low_hz - taper_hz, high_hz + taper_hz] with 0 at DC."""
    f = np.asarray(freqs_hz, dtype=np.float64)
    w = np.zeros_like(f, dtype=np.float64)
    lo0 = low_hz - taper_hz
    hi1 = high_hz + taper_hz
    in_pass = (f >= low_hz) & (f <= high_hz)
    w[in_pass] = 1.0
    if taper_hz > 0.0:
        in_up = (f > lo0) & (f < low_hz)
        w[in_up] = 0.5 * (1.0 - np.cos(np.pi * (f[in_up] - lo0) / taper_hz))
        in_dn = (f > high_hz) & (f < hi1)
        w[in_dn] = 0.5 * (1.0 + np.cos(np.pi * (f[in_dn] - high_hz) / taper_hz))
    w[f <= 0.0] = 0.0
    return w


def equalize_modulation_4_8_hz(
    A_mb: np.ndarray,
    *,
    fs: float = 64.0,
    low_hz: float = 4.0,
    high_hz: float = 8.0,
    taper_hz: float = 1.0,
) -> np.ndarray:
    """Equalize 4-8 Hz modulation Fourier magnitudes across the 4 candidates per window & band, preserving phase."""
    if A_mb.ndim != 4:
        raise ValueError(f"Expected 4D (N, K, T, M), got {A_mb.shape}")
    N, K, T, M = A_mb.shape
    x = np.transpose(A_mb.astype(np.float64), (0, 3, 1, 2))  # (N, M, K, T)
    Z = np.fft.rfft(x, axis=-1)
    freqs = np.fft.rfftfreq(T, d=1.0 / float(fs))
    w = smooth_band_mask(freqs, low_hz=low_hz, high_hz=high_hz, taper_hz=taper_hz)[None, None, None, :]

    mag = np.abs(Z)
    phase = np.where(mag > 1e-12, Z / np.maximum(mag, 1e-12), 0.0 + 0.0j)
    mag_target = mag.mean(axis=2, keepdims=True)
    mag_new = (1.0 - w) * mag + w * mag_target
    x_eq = np.fft.irfft(mag_new * phase, n=T, axis=-1)
    out = np.transpose(x_eq, (0, 2, 3, 1)).astype(np.float32)
    assert out.shape == (N, K, T, M) and np.all(np.isfinite(out))
    return out


def paired_cluster_bootstrap(
    correct_a: np.ndarray,
    correct_b: np.ndarray,
    groups: np.ndarray,
    *,
    n_boot: int = 2000,
    seed: int = 42,
) -> dict[str, Any]:
    """Paired content-cluster bootstrap for accuracy(A) - accuracy(B)."""
    uniq = np.unique(groups)
    n_g = len(uniq)
    grp_a = np.array([correct_a[groups == u].mean() for u in uniq], dtype=np.float64)
    grp_b = np.array([correct_b[groups == u].mean() for u in uniq], dtype=np.float64)
    diff_g = grp_a - grp_b
    rng = np.random.default_rng(seed)
    picks = rng.integers(0, n_g, size=(n_boot, n_g))
    deltas = diff_g[picks].mean(axis=1)
    return {
        "acc_a": float(correct_a.mean()),
        "acc_b": float(correct_b.mean()),
        "mean_paired_diff": float(deltas.mean()),
        "observed_diff": float(correct_a.mean() - correct_b.mean()),
        "ci_low": float(np.percentile(deltas, 2.5)),
        "ci_high": float(np.percentile(deltas, 97.5)),
        "frac_a_better": float(np.mean(deltas > 0.0)),
        "n_groups": int(n_g),
        "n_boot": int(n_boot),
    }


def holm_bonferroni(pvals: list[float]) -> list[float]:
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.empty(m, dtype=np.float64)
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, (m - rank) * pvals[idx])
        running_max = max(running_max, val)
        adj[idx] = running_max
    return [float(x) for x in adj.tolist()]


def _eval_transformed_bank(
    A_raw: np.ndarray,
    A_trans: np.ndarray,
    labels: np.ndarray,
    groups: np.ndarray,
    seed: int,
) -> dict[str, Any]:
    N, K, T, M = A_trans.shape
    with ThreadPoolExecutor(max_workers=min(M, os.cpu_count() or 4)) as ex:
        band_feats = list(ex.map(lambda m: shape_features(A_trans[:, :, :, m].reshape(N * K, T)), range(M)))

    probes: dict[str, Any] = {}
    for gname in ("all_features", "dist_only", "mod_only", "mod_0.5_4_only", "mod_4_8_only", "mod_8_20_only"):
        Xg = np.concatenate([bf[:, list(FEATURE_GROUPS[gname])] for bf in band_feats], axis=1)
        r = _run_probe_matrix(Xg, labels, groups, K=K, n_splits=5, C=1.0, seed=seed)
        probes[gname] = {"accuracy": r["accuracy"], "fold_std": r["fold_std"], "fold_accs": r["fold_accs"]}

    # Per-band modulation power cross-candidate spread
    mod_spread: dict[str, dict[str, float]] = {}
    for m in range(M):
        bf_m = band_feats[m].reshape(N, K, 8)
        mod_spread[f"band_{m}"] = {
            "mod_0.5_4_mean_spread": float(np.mean(bf_m[:, :, 4].max(1) - bf_m[:, :, 4].min(1))),
            "mod_4_8_mean_spread": float(np.mean(bf_m[:, :, 5].max(1) - bf_m[:, :, 5].min(1))),
            "mod_8_20_mean_spread": float(np.mean(bf_m[:, :, 6].max(1) - bf_m[:, :, 6].min(1))),
        }

    return {
        "probes": probes,
        "qmatch_audit": _audit_qmatch(A_raw, A_trans),
        "mod_spread": mod_spread,
    }


def main(argv: list[str] | None = None) -> dict[str, Any]:
    t0 = time.time()
    p = argparse.ArgumentParser(description="Exp H1 grouped permutation validation & 4-8 Hz equalization diagnostic")
    p.add_argument("--cache-dir", required=True)
    p.add_argument("--out-json", default=None)
    p.add_argument("--n-perm", type=int, default=1000)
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
    bank_raw = make_multiband_candidate_bank(data_mb, construction="raw")
    bank_qm = make_multiband_candidate_bank(data_mb, construction="qmatch")
    A_raw = bank_raw["A"]
    A_qm = bank_qm["A"]
    labels = bank_qm["pos"]
    N, K, T, M = A_qm.shape

    with ThreadPoolExecutor(max_workers=min(M, os.cpu_count() or 4)) as ex:
        band_feats = list(ex.map(lambda m: shape_features(A_qm[:, :, :, m].reshape(N * K, T)), range(M)))
    X_all = np.concatenate(band_feats, axis=1)
    X_mod48 = np.concatenate([bf[:, [5]] for bf in band_feats], axis=1)

    # Pre-generate shared grouped permutations across the 100 content groups
    uniq = np.unique(win_content)
    grp_to_idx = [np.where(win_content == u)[0] for u in uniq]
    att_constant = all(len(np.unique(labels[idx])) == 1 for idx in grp_to_idx)
    assert att_constant, "Expected constant attended label within each content_tid"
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

    # Phase 1: Combined 8-band & 4-8 Hz modulation-only grouped permutation tests
    obs_all = _run_probe_matrix(X_all, labels, win_content, K=K, n_splits=5, C=1.0, seed=args.seed)
    perm_all = _permutation_test_grouped(
        X_all, labels, win_content, obs_all["accuracy"],
        K=K, n_splits=5, C=1.0, n_perm=args.n_perm, seed=args.seed,
        lbl_perms=lbl_perms, Y_perms=Y_perms,
    )
    obs_m48 = _run_probe_matrix(X_mod48, labels, win_content, K=K, n_splits=5, C=1.0, seed=args.seed)
    perm_m48 = _permutation_test_grouped(
        X_mod48, labels, win_content, obs_m48["accuracy"],
        K=K, n_splits=5, C=1.0, n_perm=args.n_perm, seed=args.seed,
        lbl_perms=lbl_perms, Y_perms=Y_perms,
    )

    # 24 (band x mod_range) tests + max-stat FWER correction
    mod_cols = [("mod_0.5_4", 4), ("mod_4_8", 5), ("mod_8_20", 6)]
    grid_entries: list[dict[str, Any]] = []
    null_matrix = np.empty((M * len(mod_cols), args.n_perm), dtype=np.float64)
    row_i = 0
    for m in range(M):
        for mname, col_idx in mod_cols:
            Xm = band_feats[m][:, [col_idx]]
            obs_m = _run_probe_matrix(Xm, labels, win_content, K=K, n_splits=5, C=1.0, seed=args.seed)
            pm = _permutation_test_grouped(
                Xm, labels, win_content, obs_m["accuracy"],
                K=K, n_splits=5, C=1.0, n_perm=args.n_perm, seed=args.seed,
                lbl_perms=lbl_perms, Y_perms=Y_perms, return_null_accs=True,
            )
            null_matrix[row_i] = pm.pop("null_accs")
            grid_entries.append({"band": m, "mod_range": mname, **pm})
            row_i += 1

    max_null = null_matrix.max(axis=0)
    raw_pvals = [e["p_value"] for e in grid_entries]
    holm_pvals = holm_bonferroni(raw_pvals)
    for e, hp in zip(grid_entries, holm_pvals):
        e["p_holm"] = hp
        e["p_maxstat"] = float((1 + np.sum(max_null >= e["observed_acc"])) / (args.n_perm + 1))

    # Phase 2: Paired Broadband vs Gammatone8 bootstrap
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
    obs_bb = _run_probe_matrix(X_bb, bank_bb["pos"], content_per_window(data_bb), K=K, n_splits=5, C=1.0, seed=args.seed)
    perm_bb = _permutation_test_grouped(
        X_bb, bank_bb["pos"], content_per_window(data_bb), obs_bb["accuracy"],
        K=K, n_splits=5, C=1.0, n_perm=args.n_perm, seed=args.seed,
        lbl_perms=lbl_perms, Y_perms=Y_perms,
    )
    paired_boot = paired_cluster_bootstrap(
        obs_all["correct_vec"], obs_bb["correct_vec"], win_content, n_boot=args.n_boot, seed=args.seed
    )

    # Phase 3 & 4: Offline 4-8 Hz modulation equalization in both orders
    A_order_a = equalize_modulation_4_8_hz(A_qm, fs=64.0, low_hz=4.0, high_hz=8.0, taper_hz=1.0)
    A_order_b = quantile_match_multiband_candidates(
        equalize_modulation_4_8_hz(A_raw, fs=64.0, low_hz=4.0, high_hz=8.0, taper_hz=1.0)
    )
    res_order_a = _eval_transformed_bank(A_raw, A_order_a, labels, win_content, args.seed)
    res_order_b = _eval_transformed_bank(A_raw, A_order_b, labels, win_content, args.seed)

    report = {
        "runtime_sec": round(time.time() - t0, 2),
        "n_perm": int(args.n_perm),
        "n_boot": int(args.n_boot),
        "att_constant_per_content_group": bool(att_constant),
        "phase1_permutation": {
            "combined_8band": perm_all,
            "mod_4_8_only": perm_m48,
            "broadband": perm_bb,
            "maxstat_null_p95": float(np.percentile(max_null, 95)),
            "maxstat_null_p99": float(np.percentile(max_null, 99)),
            "band_x_mod_grid": grid_entries,
        },
        "phase2_paired_gammatone8_vs_broadband": paired_boot,
        "phase4_order_a_qmatch_then_modeq": res_order_a,
        "phase4_order_b_modeq_then_qmatch": res_order_b,
    }
    out_txt = json.dumps(report, indent=2)
    if args.out_json:
        Path(args.out_json).write_text(out_txt, encoding="utf-8")
    print(out_txt)
    return report


if __name__ == "__main__":
    main()
