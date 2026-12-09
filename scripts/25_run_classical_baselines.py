"""Run classical linear AAD baselines (Backward Ridge, Forward TRF, Regularized CCA).

Uses the exact same 5 official within-subject folds, `temporal_6ch_fc_cp`,
`qmatch` candidate bank, and negative controls (`zero_eeg`, `shuffled_eeg`,
`mismatched_audio`) as Ref-C, with full Phase 1-6 forensic diagnostics.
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
from src.models.classical_baselines import DEFAULT_BASIL_LAGS, build_classical_decoder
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


def _classification_diagnostics(y: np.ndarray, p: np.ndarray, n_classes: int = 4) -> dict[str, Any]:
    y_i = np.asarray(y, dtype=np.int64)
    p_i = np.asarray(p, dtype=np.int64)
    cm = np.zeros((n_classes, n_classes), dtype=np.int64)
    for yt, yp in zip(y_i, p_i):
        if 0 <= yt < n_classes and 0 <= yp < n_classes:
            cm[yt, yp] += 1

    recalls = []
    f1s = []
    for c in range(n_classes):
        tp = float(cm[c, c])
        fn = float(cm[c, :].sum() - tp)
        fp = float(cm[:, c].sum() - tp)
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        recalls.append(rec)
        f1s.append(f1)

    label_counts = {int(c): int((y_i == c).sum()) for c in range(n_classes)}
    pred_counts = {int(c): int((p_i == c).sum()) for c in range(n_classes)}
    n_tot = max(1, len(y_i))
    return {
        "n": int(len(y_i)),
        "accuracy": float(np.mean(p_i == y_i)) if len(y_i) else 0.0,
        "balanced_accuracy": float(np.mean(recalls)),
        "macro_f1": float(np.mean(f1s)),
        "majority_class_baseline": float(max(label_counts.values()) / n_tot),
        "label_dist": label_counts,
        "pred_dist": pred_counts,
        "confusion_matrix": cm.tolist(),
    }


def _compute_eeg_signal_summary(data: dict[str, Any]) -> dict[str, Any]:
    eeg = np.asarray(data["eeg"], dtype=np.float64)  # (N, T, C)
    n_ch = eeg.shape[2]
    flat = eeg.reshape(-1, n_ch)
    ch_mean = flat.mean(axis=0).tolist()
    ch_std = flat.std(axis=0).tolist()
    ch_rms = np.sqrt(np.mean(flat ** 2, axis=0)).tolist()
    ch_zero_frac = (np.abs(flat) <= 1e-12).mean(axis=0).tolist()
    bmask = data.get("bad_channels_mask")
    bad_counts = np.asarray(bmask, dtype=np.int64).sum(axis=0).tolist() if bmask is not None and len(bmask) else [0] * n_ch
    return {
        "n_windows": int(eeg.shape[0]),
        "n_time": int(eeg.shape[1]),
        "n_channels": int(n_ch),
        "selected_channels": list(data.get("selected_channels", [])),
        "n_excluded_bad_trials": int(data.get("n_excluded_bad_trials", 0)),
        "ch_mean": ch_mean,
        "ch_std": ch_std,
        "ch_rms": ch_rms,
        "ch_exact_zero_frac": ch_zero_frac,
        "bad_channel_trial_counts": bad_counts,
    }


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

    eeg_quality = _compute_eeg_signal_summary(data)
    folds = load_within_splits(cache_dir=cdir)
    if args.folds is not None:
        fset = set(args.folds)
        folds = [f for f in folds if int(f["fold"]) in fset]

    methods = [args.method] if args.method != "all" else ["ridge", "forward_trf", "cca"]
    fit_mode = getattr(args, "fit_mode", "pooled")
    results: dict[str, Any] = {}
    out_root = Path(args.out_dir) if args.out_dir else (REPO_ROOT / "outputs")
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_dir = out_root / f"classical_{args.method}_{fit_mode}_{args.cache_version}_{args.align_mode}_s{args.seed}_{ts}"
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

            eeg_te = data["eeg"][te_idx]
            shuf_idx = rng_te.permutation(len(te_idx))
            mis_shift = max(1, len(te_idx) // 3)
            cands_mis = np.roll(te_cands, shift=mis_shift, axis=0)

            sc_real = np.zeros((len(te_idx), 4), dtype=np.float64)
            sc_zero = np.zeros((len(te_idx), 4), dtype=np.float64)
            sc_shuf = np.zeros((len(te_idx), 4), dtype=np.float64)
            sc_mis = np.zeros((len(te_idx), 4), dtype=np.float64)

            fold_hyperparams: dict[str, Any] = {}
            if fit_mode == "per_subject":
                tr_subjs = win_subjects[inner_tr]
                vl_subjs = win_subjects[inner_vl]
                te_subjs = win_subjects[te_idx]
                for s_val in np.unique(te_subjs):
                    m_tr = tr_subjs == s_val
                    m_vl = vl_subjs == s_val
                    m_te = te_subjs == s_val
                    if not np.any(m_tr):
                        continue
                    idx_tr_s = inner_tr[m_tr]
                    att_tr_s = np.take_along_axis(
                        bank["A"][idx_tr_s], bank["pos"][idx_tr_s][:, None, None], axis=1
                    )[:, 0, :]
                    dec = build_classical_decoder(method)
                    dec.fit(
                        eeg_tr=data["eeg"][idx_tr_s],
                        att_env_tr=att_tr_s,
                        eeg_vl=data["eeg"][inner_vl[m_vl]] if np.any(m_vl) else None,
                        cands_vl=vl_cands[m_vl] if np.any(m_vl) else None,
                        labels_vl=vl_labels[m_vl] if np.any(m_vl) else None,
                    )
                    hp_val = getattr(dec, "best_alpha", getattr(dec, "best_reg", None))
                    fold_hyperparams[f"S{int(s_val):02d}"] = {
                        "selected_hyperparam": float(hp_val) if hp_val is not None else None,
                        "val_curve": {str(k): float(v) for k, v in getattr(dec, "val_curve", {}).items()},
                    }
                    sc_real[m_te] = dec.score_candidates(eeg_te[m_te], te_cands[m_te])
                    sc_zero[m_te] = dec.score_candidates(np.zeros_like(eeg_te[m_te]), te_cands[m_te])
                    sc_shuf[m_te] = dec.score_candidates(eeg_te[shuf_idx][m_te], te_cands[m_te])
                    sc_mis[m_te] = dec.score_candidates(eeg_te[m_te], cands_mis[m_te])
            else:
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
                hp_val = getattr(dec, "best_alpha", getattr(dec, "best_reg", None))
                fold_hyperparams["pooled"] = {
                    "selected_hyperparam": float(hp_val) if hp_val is not None else None,
                    "val_curve": {str(k): float(v) for k, v in getattr(dec, "val_curve", {}).items()},
                }
                sc_real = dec.score_candidates(eeg_te, te_cands)
                sc_zero = dec.score_candidates(np.zeros_like(eeg_te), te_cands)
                sc_shuf = dec.score_candidates(eeg_te[shuf_idx], te_cands)
                sc_mis = dec.score_candidates(eeg_te, cands_mis)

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

            fold_diag_real = _classification_diagnostics(te_labels, p_real)
            fold_diag_zero = _classification_diagnostics(te_labels, p_zero)
            fold_rows.append({
                "fold": f_num,
                "real_acc": fold_diag_real["accuracy"],
                "real_balanced_acc": fold_diag_real["balanced_accuracy"],
                "zero_acc": fold_diag_zero["accuracy"],
                "zero_balanced_acc": fold_diag_zero["balanced_accuracy"],
                "slot0_label_freq": float(np.mean(te_labels == 0)),
                "shuffled_acc": float(np.mean(p_shuf == te_labels)),
                "mismatched_acc": float(np.mean(p_mis == te_labels)),
                "label_dist": fold_diag_real["label_dist"],
                "hyperparams": fold_hyperparams,
            })

        all_y = np.concatenate(pooled_y)
        all_g = np.concatenate(pooled_g)
        all_s = np.concatenate(pooled_s)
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
        boot_shuf = paired_delta_group_bootstrap(
            (all_real == all_y).astype(np.float64),
            (all_shuf == all_y).astype(np.float64),
            all_g,
            n_boot=args.n_boot,
            seed=args.seed + 1,
        )
        boot_mis = paired_delta_group_bootstrap(
            (all_real == all_y).astype(np.float64),
            (all_mis == all_y).astype(np.float64),
            all_g,
            n_boot=args.n_boot,
            seed=args.seed + 2,
        )

        by_listener = []
        for s_val in sorted(np.unique(all_s).tolist()):
            ms = all_s == s_val
            d_r = _classification_diagnostics(all_y[ms], all_real[ms])
            acc_z = float(np.mean(all_zero[ms] == all_y[ms]))
            acc_sh = float(np.mean(all_shuf[ms] == all_y[ms]))
            acc_mi = float(np.mean(all_mis[ms] == all_y[ms]))
            by_listener.append({
                "subject": f"S{int(s_val):02d}",
                "n_windows": int(ms.sum()),
                "real_acc": d_r["accuracy"],
                "real_balanced_acc": d_r["balanced_accuracy"],
                "zero_acc": acc_z,
                "shuffled_acc": acc_sh,
                "mismatched_acc": acc_mi,
                "delta_vs_zero": float(d_r["accuracy"] - acc_z),
                "delta_vs_shuffled": float(d_r["accuracy"] - acc_sh),
                "delta_vs_mismatched": float(d_r["accuracy"] - acc_mi),
            })

        results[method] = {
            "real_acc": float(np.mean(all_real == all_y)),
            "zero_acc": float(np.mean(all_zero == all_y)),
            "shuffled_acc": float(np.mean(all_shuf == all_y)),
            "mismatched_acc": float(np.mean(all_mis == all_y)),
            "real_diagnostics": _classification_diagnostics(all_y, all_real),
            "zero_diagnostics": _classification_diagnostics(all_y, all_zero),
            "shuffled_diagnostics": _classification_diagnostics(all_y, all_shuf),
            "mismatched_diagnostics": _classification_diagnostics(all_y, all_mis),
            "boot_real_vs_zero": boot_z,
            "boot_real_vs_shuffled": boot_shuf,
            "boot_real_vs_mismatched": boot_mis,
            "folds": fold_rows,
            "by_listener": by_listener,
        }
        logger.info(
            "Classical %s [%s] | real=%.4f (bal=%.4f) zero=%.4f (bal=%.4f) shuf=%.4f mis=%.4f",
            method,
            fit_mode,
            results[method]["real_acc"],
            results[method]["real_diagnostics"]["balanced_accuracy"],
            results[method]["zero_acc"],
            results[method]["zero_diagnostics"]["balanced_accuracy"],
            results[method]["shuffled_acc"],
            results[method]["mismatched_acc"],
        )

    out_summary = {
        "run_dir": str(out_dir),
        "config": {
            "method": args.method,
            "fit_mode": fit_mode,
            "montage": args.montage,
            "ref_mode": args.ref_mode,
            "cache_version": args.cache_version,
            "align_mode": args.align_mode,
            "bad_ch_policy": args.bad_ch_policy,
            "window_sec": args.window_sec,
            "hop_sec": args.hop_sec,
            "lags": list(DEFAULT_BASIL_LAGS),
            "seed": args.seed,
        },
        "cache_version": args.cache_version,
        "align_mode": args.align_mode,
        "bad_ch_policy": args.bad_ch_policy,
        "eeg_signal_quality": eeg_quality,
        "audio_only_probe": probe,
        "elapsed_sec": round(time.time() - t0, 2),
        "results": results,
    }
    (out_dir / "classical_baselines_summary.json").write_text(json.dumps(out_summary, indent=2), encoding="utf-8")
    return out_summary


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run classical Ridge / Forward TRF / CCA AAD baselines")
    p.add_argument("--method", default="all", choices=["all", "ridge", "forward_trf", "cca"])
    p.add_argument("--fit-mode", default="pooled", choices=["pooled", "per_subject"])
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
