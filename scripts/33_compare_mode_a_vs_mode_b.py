"""Post-processing comparison of Mode A (`predictions.csv`) vs Mode B (`predictions_mode_b.csv`).

No retraining or GPU inference required: matches all rows by `window_index`,
verifies label alignment, and reports overall, per-position, and per-subject
paired accuracy differences with content-cluster bootstrap 95% CIs.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _cluster_bootstrap_delta(
    corr_a: np.ndarray,
    corr_b: np.ndarray,
    groups: np.ndarray,
    *,
    n_boot: int = 2000,
    seed: int = 42,
) -> dict[str, Any]:
    uniq = np.unique(groups)
    n_g = len(uniq)
    g_deltas = np.array([float(np.mean(corr_b[groups == u] - corr_a[groups == u])) for u in uniq], dtype=np.float64)
    obs = float(np.mean(g_deltas))
    rng = np.random.default_rng(seed)
    picks = rng.integers(0, n_g, size=(n_boot, n_g))
    boot = g_deltas[picks].mean(axis=1)
    return {
        "delta_b_minus_a": round(obs, 4),
        "ci_low": round(float(np.percentile(boot, 2.5)), 4),
        "ci_high": round(float(np.percentile(boot, 97.5)), 4),
        "n_groups": int(n_g),
    }


def compare_mode_a_and_b(mode_a_csv: Path, mode_b_csv: Path, n_boot: int = 2000, seed: int = 42) -> dict[str, Any]:
    df_a = pd.read_csv(mode_a_csv)
    df_b = pd.read_csv(mode_b_csv)
    merged = pd.merge(df_a, df_b, on="window_index", suffixes=("_a", "_b"), validate="one_to_one")
    if len(merged) == 0:
        raise ValueError("No overlapping window_index rows between Mode A and Mode B CSVs.")
    if not np.array_equal(merged["true_speaker_a"].to_numpy(), merged["true_speaker_b"].to_numpy()):
        raise ValueError("true_speaker mismatch between Mode A and Mode B!")
    if not np.array_equal(merged["true_slot_a"].to_numpy(), merged["true_slot_b"].to_numpy()):
        raise ValueError("true_slot mismatch between Mode A and Mode B!")

    ca = merged["correct_a"].to_numpy(dtype=np.float64)
    cb = merged["correct_b"].to_numpy(dtype=np.float64)
    pa = merged["pred_speaker_a"].to_numpy(dtype=np.int64)
    pb = merged["pred_speaker_b"].to_numpy(dtype=np.int64)
    ctids = merged["content_tid_a"].to_numpy()
    subjs = merged["subject_id_a"].to_numpy()
    wpos = merged["win_pos_in_trial_a"].to_numpy(dtype=np.int64)

    overall_boot = _cluster_bootstrap_delta(ca, cb, ctids, n_boot=n_boot, seed=seed)
    fixed = int(np.sum((ca == 0) & (cb == 1)))
    broken = int(np.sum((ca == 1) & (cb == 0)))
    both_right = int(np.sum((ca == 1) & (cb == 1)))
    both_wrong = int(np.sum((ca == 0) & (cb == 0)))

    by_pos = []
    for p in sorted(np.unique(wpos).tolist()):
        m = wpos == p
        b_pos = _cluster_bootstrap_delta(ca[m], cb[m], ctids[m], n_boot=n_boot, seed=seed + int(p))
        by_pos.append({
            "win_pos": int(p),
            "n_windows": int(np.sum(m)),
            "acc_mode_a": round(float(ca[m].mean()), 4),
            "acc_mode_b": round(float(cb[m].mean()), 4),
            "pred_agreement": round(float(np.mean(pa[m] == pb[m])), 4),
            **b_pos,
        })

    by_subj = []
    for s in sorted(np.unique(subjs).tolist()):
        m = subjs == s
        by_subj.append({
            "subject_id": str(s),
            "n_windows": int(np.sum(m)),
            "acc_mode_a": round(float(ca[m].mean()), 4),
            "acc_mode_b": round(float(cb[m].mean()), 4),
            "delta_b_minus_a": round(float(cb[m].mean() - ca[m].mean()), 4),
            "pred_agreement": round(float(np.mean(pa[m] == pb[m])), 4),
        })

    return {
        "n_shared_windows": int(len(merged)),
        "acc_mode_a": round(float(ca.mean()), 4),
        "acc_mode_b": round(float(cb.mean()), 4),
        "pred_agreement": round(float(np.mean(pa == pb)), 4),
        "contingency": {
            "both_right": both_right,
            "mode_b_fixed": fixed,
            "mode_b_broken": broken,
            "both_wrong": both_wrong,
        },
        "paired_content_cluster_bootstrap": overall_boot,
        "by_window_position": by_pos,
        "by_subject": by_subj,
    }


def main() -> None:
    p = argparse.ArgumentParser(description="Paired Mode A vs Mode B CSV comparison")
    p.add_argument("--mode-a-csv", type=Path, required=True)
    p.add_argument("--mode-b-csv", type=Path, required=True)
    p.add_argument("--n-boot", type=int, default=2000)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out-json", type=Path, default=None)
    args = p.parse_args()
    res = compare_mode_a_and_b(args.mode_a_csv, args.mode_b_csv, n_boot=args.n_boot, seed=args.seed)
    print(json.dumps(res, indent=2))
    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(res, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
