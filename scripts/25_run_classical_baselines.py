"""Run classical linear AAD baselines (Backward Ridge, Forward TRF, Regularized CCA).

Uses the exact same 5 official within-subject folds, `temporal_6ch_fc_cp`,
`qmatch` candidate bank, and negative controls (`zero_eeg`, `shuffled_eeg`,
`mismatched_audio`) as Ref-C.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data.hf_streaming import get_default_cache_dir
from src.data.maestro_builder import build_eeg_subset_dataset
from src.evaluation.temporal_artifact_analysis import paired_delta_group_bootstrap
from src.models.classical_baselines import build_classical_decoder
from src.preprocessing.audio_preprocessing import audio_only_probe, make_candidate_bank
from src.preprocessing.windowing import (
    carve_inner_val_content,
    content_per_window,
    get_official_split_windows,
    subject_per_window,
)
from src.splits.official_split_loader import load_within_splits
from src.utils.logging import get_logger
from src.utils.reproducibility import set_seed

logger = get_logger("classical_baselines")


def run_classical_baseline(args: argparse.Namespace) -> dict[str, Any]:
    t0 = time.time()
    set_seed(args.seed)
    cdir = get_default_cache_dir(args.cache_dir)
    data = build_eeg_subset_dataset(
        montage=args.montage,
        ref_mode=args.ref_mode,
        window_sec=args.window_sec,
        hop_sec=args.hop_sec,
        cache_dir=cdir,
        align_mode=args.align_mode,
        cache_version=args.cache_version,
        bad_ch_policy=args.bad_ch_policy,
    )
    bank = make_candidate_bank(
        data,
        construction="qmatch",
        window_sec=args.window_sec,
        hop_sec=args.hop_sec,
        seed=args.seed,
    )
    win_content = content_per_window(data)
    win_subjects = subject_per_window(data)
    probe = audio_only_probe(bank, win_content, seed=args.seed)
    assert probe["accuracy"] <= 0.28, f"Audio-only probe failed: {probe['accuracy']:.4f}"

    folds = load_within_splits(cache_dir=cdir)
    if args.folds is not None:
        fset = set(args.folds)
        folds = [f for f in folds if int(f["fold"]) in fset]

    methods = [args.method] if args.method != "all" else ["ridge", "forward_trf", "cca"]
    results: dict[str, Any] = {}
    out_root = Path(args.out_dir) if args.out_dir else (REPO_ROOT / "outputs")
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_dir = out_root / f"classical_{args.method}_{args.cache_version}_{args.align_mode}_s{args.seed}_{ts}"
    out_dir.mkdir(parents=True, exist_ok=True)

    for method in methods:
        pooled_y, pooled_g, pooled_s = [], [], []
        pooled_real, pooled_zero, pooled_shuf, pooled_mis = [], [], [], []
        fold_rows = []

        for f_info in folds:
            f_num = int(f_info["fold"])
            tr_idx, te_idx = get_official_split_windows(data, f_info)
            inner_tr, inner_vl = carve_inner_val_content(data, tr_idx, val_frac=0.2, seed=args.seed + f_num)

            rng_vl = np.random.default_rng(args.seed + f_num + 100)
            vl_perms = np.stack([rng_vl.permutation(4) for _ in range(len(inner_vl))], axis=0)
            vl_cands = np.take_along_axis(bank["A"][inner_vl], vl_perms[:, :, None], axis=1)
            vl_labels = np.argmax(vl_perms == bank["pos"][inner_vl][:, None], axis=1)

            rng_te = np.random.default_rng(args.seed + f_num + 200)
            te_perms = np.stack([rng_te.permutation(4) for _ in range(len(te_idx))], axis=0)
            te_cands = np.take_along_axis(bank["A"][te_idx], te_perms[:, :, None], axis=1)
            te_labels = np.argmax(te_perms == bank["pos"][te_idx][:, None], axis=1)

            att_tr = np.take_along_axis(
                bank["A"][inner_tr], bank["pos"][inner_tr][:, None, None], axis=1
            )[:, 0, :]

            dec = build_classical_decoder(method)
            dec.fit(
                eeg_tr=data["eeg"][inner_tr],
                att_env_tr=att_tr,
                eeg_vl=data["eeg"][inner_vl],
                cands_vl=vl_cands,
                labels_vl=vl_labels,
            )

            eeg_te = data["eeg"][te_idx]
            sc_real = dec.score_candidates(eeg_te, te_cands)
            sc_zero = dec.score_candidates(np.zeros_like(eeg_te), te_cands)
            shuf_idx = rng_te.permutation(len(te_idx))
            sc_shuf = dec.score_candidates(eeg_te[shuf_idx], te_cands)
            mis_shift = max(1, len(te_idx) // 3)
            sc_mis = dec.score_candidates(eeg_te, np.roll(te_cands, shift=mis_shift, axis=0))

            p_real = np.argmax(sc_real, axis=1)
            p_zero = np.argmax(sc_zero, axis=1)
            p_shuf = np.argmax(sc_shuf, axis=1)
            p_mis = np.argmax(sc_mis, axis=1)

            pooled_y.append(te_labels)
            pooled_g.append(win_content[te_idx])
            pooled_s.append(win_subjects[te_idx])
            pooled_real.append(p_real)
            pooled_zero.append(p_zero)
            pooled_shuf.append(p_shuf)
            pooled_mis.append(p_mis)

            fold_rows.append({
                "fold": f_num,
                "real_acc": float(np.mean(p_real == te_labels)),
                "zero_acc": float(np.mean(p_zero == te_labels)),
                "shuffled_acc": float(np.mean(p_shuf == te_labels)),
                "mismatched_acc": float(np.mean(p_mis == te_labels)),
            })

        all_y = np.concatenate(pooled_y)
        all_g = np.concatenate(pooled_g)
        all_real = np.concatenate(pooled_real)
        all_zero = np.concatenate(pooled_zero)
        all_shuf = np.concatenate(pooled_shuf)
        all_mis = np.concatenate(pooled_mis)

        boot_z = paired_delta_group_bootstrap(
            (all_real == all_y).astype(np.float64),
            (all_zero == all_y).astype(np.float64),
            all_g,
            n_boot=args.n_boot,
            seed=args.seed,
        )
        results[method] = {
            "real_acc": float(np.mean(all_real == all_y)),
            "zero_acc": float(np.mean(all_zero == all_y)),
            "shuffled_acc": float(np.mean(all_shuf == all_y)),
            "mismatched_acc": float(np.mean(all_mis == all_y)),
            "boot_real_vs_zero": boot_z,
            "folds": fold_rows,
        }
        logger.info(
            "Classical %s | real=%.4f zero=%.4f shuf=%.4f mis=%.4f",
            method,
            results[method]["real_acc"],
            results[method]["zero_acc"],
            results[method]["shuffled_acc"],
            results[method]["mismatched_acc"],
        )

    out_summary = {
        "run_dir": str(out_dir),
        "cache_version": args.cache_version,
        "align_mode": args.align_mode,
        "bad_ch_policy": args.bad_ch_policy,
        "audio_only_probe": probe,
        "elapsed_sec": round(time.time() - t0, 2),
        "results": results,
    }
    (out_dir / "classical_baselines_summary.json").write_text(json.dumps(out_summary, indent=2), encoding="utf-8")
    return out_summary


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run classical Ridge / Forward TRF / CCA AAD baselines")
    p.add_argument("--method", default="all", choices=["all", "ridge", "forward_trf", "cca"])
    p.add_argument("--montage", default="temporal_6ch_fc_cp")
    p.add_argument("--ref-mode", default="good_subset_car")
    p.add_argument("--align-mode", default="legacy", choices=["legacy", "anchor_pad", "abs_time_pad"])
    p.add_argument("--cache-version", default="v2_repaired", choices=["v1_legacy", "v2_repaired"])
    p.add_argument("--bad-ch-policy", default="keep", choices=["keep", "mask_zero", "exclude_trial"])
    p.add_argument("--window-sec", type=float, default=10.0)
    p.add_argument("--hop-sec", type=float, default=5.0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--n-boot", type=int, default=500)
    p.add_argument("--folds", type=int, nargs="+", default=None)
    p.add_argument("--cache-dir", default=None)
    p.add_argument("--out-dir", default=None)
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> dict[str, Any]:
    return run_classical_baseline(parse_args(argv))


if __name__ == "__main__":
    main()
