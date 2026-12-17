"""Controlled 1-Factor Ablation: Strictly Causal 6-ch EEG Euclidean Alignment (EA).

Tests whether causal per-subject trailing spatial covariance whitening
(`C_tilde^{-1/2} X_t`) improves unseen-subject (LOSO) and unseen-subject+story
(DD-LOSO) 4-way & 2-way accuracy over the identical `RefCAADModel` baseline,
using lock-free multi-GPU VRAM-resident parallel training (`scripts/80`).

Usage:
  # Smoke test (< 15 s)
  python -u scripts/87_causal_ea_ablation.py --b2-npz ... --manifest ... --smoke
  # Full 8000-window LOTO + 16-fold LOSO + 16-fold DD-LOSO ablation
  python -u scripts/87_causal_ea_ablation.py --b2-npz ... --manifest ...
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import argparse
import importlib
import json
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.preprocessing.causal_ea import causal_euclidean_align_windows

s80 = importlib.import_module("scripts.80_loso_eeg_truth_study")


def _run_one_arm(
    *,
    arm_name: str,
    eeg_np: np.ndarray,
    aud_np: np.ndarray,
    y_all: np.ndarray,
    subjects: np.ndarray,
    trial_ids: np.ndarray,
    contents: np.ndarray,
    manifest: dict[str, Any] | None,
    epochs: int,
    patience: int,
    batch_size: int,
    streams_per_gpu: int,
    seed: int,
    devices: list[str],
    out_dir: Path | None = None,
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Run LOTO, LOSO, and DD-LOSO for one arm (`baseline` or `causal_ea`)."""
    t0 = time.perf_counter()
    aud_bkmt = np.ascontiguousarray(np.transpose(aud_np, (0, 1, 3, 2)))

    vram_banks: dict[str, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
    worker_slots: list[tuple[str, Any]] = []
    for d in devices:
        dev = torch.device(d)
        dt = torch.float16 if dev.type == "cuda" else torch.float32
        vram_banks[d] = (
            torch.from_numpy(np.ascontiguousarray(eeg_np)).to(device=dev, dtype=dt),
            torch.from_numpy(aud_bkmt).to(device=dev, dtype=dt),
            torch.from_numpy(np.ascontiguousarray(y_all)).to(device=dev, dtype=torch.long),
        )
        if dev.type == "cuda":
            for _ in range(max(1, int(streams_per_gpu))):
                worker_slots.append((d, torch.cuda.Stream(device=dev)))
        else:
            for _ in range(min(4, max(1, (os.cpu_count() or 2) // 2))):
                worker_slots.append((d, None))

    # 1. 5-Fold LOTO (if manifest matches N)
    loto_logits = np.zeros((len(y_all), 4), dtype=np.float32)
    has_loto = False
    if manifest and "folds" in manifest and max(max(f["outer_test_gidx"]) for f in manifest["folds"]) < len(y_all):
        has_loto = True
        folds = manifest["folds"]

        def _loto_job(f_idx: int, dev_str: str, stream_obj: Any) -> None:
            f_obj = folds[f_idx]
            tr_key = "train_gidx" if "train_gidx" in f_obj else "train_52_gidx"
            va_key = "inner_val_gidx" if "inner_val_gidx" in f_obj else "val_12_gidx"
            tr_idx = np.asarray(f_obj[tr_key], dtype=np.int64)
            va_idx = np.asarray(f_obj[va_key], dtype=np.int64)
            te_idx = np.asarray(f_obj["outer_test_gidx"], dtype=np.int64)
            eeg_d, aud_d, y_d = vram_banks[dev_str]
            te_lg, _ = s80._train_pure_coupling_vram(
                eeg_dev=eeg_d,
                aud_bkmt_dev=aud_d,
                y_dev=y_d,
                tr_idx=tr_idx,
                va_idx=va_idx,
                te_idx=te_idx,
                cuda_stream=stream_obj,
                epochs=epochs,
                patience=patience,
                batch_size=batch_size,
                seed=seed + f_idx * 17,
            )
            loto_logits[te_idx] = te_lg

        s80._run_jobs_lockfree(len(folds), worker_slots, _loto_job)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        m_loto = s80.compute_4way_and_2way_metrics(loto_logits, y_all, subjects, trial_ids)
        s80._log(
            f"[{arm_name}] LOTO complete ({time.perf_counter() - t0:.1f}s) | "
            f"4w_10s={m_loto['acc_4way_10s']:.4f} 4w_30s={m_loto['acc_4way_30s']:.4f} | "
            f"2w_10s={m_loto['acc_2way_10s']:.4f} 2w_30s={m_loto['acc_2way_30s']:.4f}"
        )
        if out_dir is not None:
            (out_dir / f"{arm_name}_loto_checkpoint.json").write_text(json.dumps(m_loto, indent=2), encoding="utf-8")

    # 2. Strict LOSO
    uniq_subjs = sorted(int(s) for s in np.unique(subjects))
    n_subj = len(uniq_subjs)
    loso_logits = np.zeros((len(y_all), 4), dtype=np.float32)

    def _loso_job(s_idx: int, dev_str: str, stream_obj: Any) -> None:
        s_test = uniq_subjs[s_idx]
        n_val_s = 2 if n_subj >= 6 else 1
        val_subjs = {uniq_subjs[(s_idx + 1 + k) % n_subj] for k in range(n_val_s)}
        te_idx = np.where(subjects == s_test)[0]
        va_idx = np.where(np.isin(subjects, list(val_subjs)))[0]
        tr_idx = np.where((subjects != s_test) & (~np.isin(subjects, list(val_subjs))))[0]
        s80.verify_disjoint_indices(tr_idx, va_idx, te_idx, subjects, contents, require_content_disjoint=False)
        eeg_d, aud_d, y_d = vram_banks[dev_str]
        te_lg, _ = s80._train_pure_coupling_vram(
            eeg_dev=eeg_d,
            aud_bkmt_dev=aud_d,
            y_dev=y_d,
            tr_idx=tr_idx,
            va_idx=va_idx,
            te_idx=te_idx,
            cuda_stream=stream_obj,
            epochs=epochs,
            patience=patience,
            batch_size=batch_size,
            seed=seed + s_test * 13,
        )
        loso_logits[te_idx] = te_lg

    s80._run_jobs_lockfree(n_subj, worker_slots, _loso_job)
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    m_loso = s80.compute_4way_and_2way_metrics(loso_logits, y_all, subjects, trial_ids)
    s80._log(
        f"[{arm_name}] LOSO complete ({time.perf_counter() - t0:.1f}s) | "
        f"4w_10s={m_loso['acc_4way_10s']:.4f} 4w_30s={m_loso['acc_4way_30s']:.4f} | "
        f"2w_10s={m_loso['acc_2way_10s']:.4f} 2w_30s={m_loso['acc_2way_30s']:.4f}"
    )
    if out_dir is not None:
        (out_dir / f"{arm_name}_loso_checkpoint.json").write_text(json.dumps(m_loso, indent=2), encoding="utf-8")

    # 3. Strict Doubly-Disjoint (Unseen Subject x Unseen Content)
    uniq_cont = sorted(set(contents.tolist()))
    n_cont = len(uniq_cont)
    dd_logits = np.zeros((len(y_all), 4), dtype=np.float32)
    dd_mask = np.zeros(len(y_all), dtype=bool)
    if n_subj >= 3 and n_cont >= 3:
        te_cont_set = set(uniq_cont[: max(1, n_cont // 4)])
        va_cont_set = set(uniq_cont[max(1, n_cont // 4) : max(2, n_cont // 2)])
        tr_cont_set = set(uniq_cont) - te_cont_set - va_cont_set

        def _dd_job(s_idx: int, dev_str: str, stream_obj: Any) -> None:
            s_test = uniq_subjs[s_idx]
            n_val_s = 2 if n_subj >= 6 else 1
            val_subjs = {uniq_subjs[(s_idx + 1 + k) % n_subj] for k in range(n_val_s)}
            te_idx = np.where((subjects == s_test) & np.isin(contents, list(te_cont_set)))[0]
            va_idx = np.where(np.isin(subjects, list(val_subjs)) & np.isin(contents, list(va_cont_set)))[0]
            tr_idx = np.where((subjects != s_test) & (~np.isin(subjects, list(val_subjs))) & np.isin(contents, list(tr_cont_set)))[0]
            if len(te_idx) == 0 or len(va_idx) == 0 or len(tr_idx) == 0:
                return
            s80.verify_disjoint_indices(tr_idx, va_idx, te_idx, subjects, contents, require_content_disjoint=True)
            eeg_d, aud_d, y_d = vram_banks[dev_str]
            te_lg, _ = s80._train_pure_coupling_vram(
                eeg_dev=eeg_d,
                aud_bkmt_dev=aud_d,
                y_dev=y_d,
                tr_idx=tr_idx,
                va_idx=va_idx,
                te_idx=te_idx,
                cuda_stream=stream_obj,
                epochs=epochs,
                patience=patience,
                batch_size=batch_size,
                seed=seed + s_test * 31,
            )
            dd_logits[te_idx] = te_lg
            dd_mask[te_idx] = True

        s80._run_jobs_lockfree(n_subj, worker_slots, _dd_job)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        if np.any(dd_mask):
            m_dd = s80.compute_4way_and_2way_metrics(
                dd_logits[dd_mask], y_all[dd_mask], subjects[dd_mask], trial_ids[dd_mask]
            )
            s80._log(
                f"[{arm_name}] DD-LOSO complete ({time.perf_counter() - t0:.1f}s) | "
                f"4w_10s={m_dd['acc_4way_10s']:.4f} 4w_30s={m_dd['acc_4way_30s']:.4f} | "
                f"2w_10s={m_dd['acc_2way_10s']:.4f} 2w_30s={m_dd['acc_2way_30s']:.4f}"
            )
            if out_dir is not None:
                (out_dir / f"{arm_name}_dd_loso_checkpoint.json").write_text(json.dumps(m_dd, indent=2), encoding="utf-8")

    metrics: dict[str, Any] = {}
    if has_loto:
        metrics["loto"] = s80.compute_4way_and_2way_metrics(loto_logits, y_all, subjects, trial_ids)
    metrics["loso"] = s80.compute_4way_and_2way_metrics(loso_logits, y_all, subjects, trial_ids)
    if np.any(dd_mask):
        metrics["dd_loso"] = s80.compute_4way_and_2way_metrics(
            dd_logits[dd_mask], y_all[dd_mask], subjects[dd_mask], trial_ids[dd_mask]
        )

    logits_out = {"loso_logits": loso_logits, "dd_logits": dd_logits, "dd_mask": dd_mask}
    if has_loto:
        logits_out["loto_logits"] = loto_logits
    return metrics, logits_out


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Controlled 1-factor Causal Euclidean Alignment ablation")
    p.add_argument("--b2-npz", type=Path, required=True)
    p.add_argument("--oof-npz", type=Path, default=None)
    p.add_argument("--meta-npz", type=Path, default=None)
    p.add_argument("--manifest", type=Path, default=None)
    p.add_argument("--out-dir", type=Path, default=REPO_ROOT / "outputs" / "causal_ea_ablation")
    p.add_argument("--ema-alpha", type=float, default=0.08)
    p.add_argument("--shrinkage", type=float, default=0.05)
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--patience", type=int, default=8)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--streams-per-gpu", type=int, default=2)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--skip-baseline", action="store_true", help="Compare Causal-EA against pinned Script 80/81 baseline")
    p.add_argument("--smoke", action="store_true", help="Fast 3-subject, 2-epoch smoke test")
    args = p.parse_args(argv)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    prev_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        with np.load(str(args.b2_npz), allow_pickle=True) as z:
            eeg_raw = np.asarray(z["eeg"], dtype=np.float32)
            aud_key = "audio" if "audio" in z.files else "aud"
            aud_np = np.asarray(z[aud_key], dtype=np.float32)
            y_all = np.asarray(z["y_all" if "y_all" in z.files else "y"], dtype=np.int64) if ("y" in z.files or "y_all" in z.files) else None
            subjects = np.asarray(z["subjects"], dtype=np.int64) if "subjects" in z.files else None
            trial_ids = np.asarray(z["trial_ids"], dtype=np.int64) if "trial_ids" in z.files else None
            contents = np.asarray(z["content_id" if "content_id" in z.files else "contents"], dtype=np.int64) if ("contents" in z.files or "content_id" in z.files) else None

        if args.oof_npz is not None and args.oof_npz.exists():
            with np.load(str(args.oof_npz), allow_pickle=True) as zo:
                if y_all is None:
                    y_all = np.asarray(zo["y_all"], dtype=np.int64)
                if subjects is None:
                    subjects = np.asarray(zo["subjects"], dtype=np.int64)
                if trial_ids is None:
                    trial_ids = np.asarray(zo["trial_ids"], dtype=np.int64)

        if args.meta_npz is not None and args.meta_npz.exists():
            with np.load(str(args.meta_npz), allow_pickle=False) as zm:
                if contents is None and "content_id" in zm.files:
                    contents = np.asarray(zm["content_id"], dtype=np.int64)

        if y_all is None or subjects is None or trial_ids is None:
            raise KeyError("Missing y_all/subjects/trial_ids; pass --oof-npz stage3_6_oof_predictions.npz")
        if contents is None:
            contents = trial_ids.copy()

        manifest = json.loads(args.manifest.read_text(encoding="utf-8")) if args.manifest and args.manifest.exists() else None
        epochs, patience = int(args.epochs), int(args.patience)

        if args.smoke:
            keep_s = sorted(int(s) for s in np.unique(subjects))[:4]
            m = np.isin(subjects, keep_s)
            eeg_raw, aud_np, y_all = eeg_raw[m], aud_np[m], y_all[m]
            subjects, trial_ids, contents = subjects[m], trial_ids[m], contents[m]
            manifest = None
            epochs, patience = 2, 2
            s80._log(f"[SMOKE] Subset to {len(y_all)} windows across {len(keep_s)} subjects, epochs={epochs}")

        devices = [f"cuda:{i}" for i in range(torch.cuda.device_count())] if torch.cuda.is_available() else ["cpu"]

        t_ea = time.perf_counter()
        # b2_packed stores eeg as (N, T=640, C=6); align in (N, C, T) then transpose back
        eeg_nct = np.transpose(eeg_raw, (0, 2, 1)) if eeg_raw.shape[-1] in (6, 30) else eeg_raw
        eeg_ea_nct = causal_euclidean_align_windows(
            eeg_nct, subjects, trial_ids, ema_alpha=args.ema_alpha, shrinkage=args.shrinkage
        )
        eeg_ea = np.ascontiguousarray(np.transpose(eeg_ea_nct, (0, 2, 1))) if eeg_raw.shape[-1] in (6, 30) else eeg_ea_nct
        if eeg_raw.shape[1] in (6, 30) and eeg_raw.shape[2] == 640:
            eeg_raw = np.ascontiguousarray(np.transpose(eeg_raw, (0, 2, 1)))
            eeg_ea = np.ascontiguousarray(np.transpose(eeg_ea, (0, 2, 1)))
        s80._log(f"Causal Euclidean Alignment computed in {time.perf_counter() - t_ea:.2f}s (N={len(y_all)})")

        if args.skip_baseline:
            # Verified Script 80 / Script 81 EEG-only RefCAADModel baseline on the exact same 8000 windows
            base_m = {
                "loto": {"acc_4way_10s": 0.4144, "acc_2way_10s": 0.6495},
                "loso": {"acc_4way_10s": 0.3797, "acc_2way_10s": 0.6195},
                "dd_loso": {"acc_4way_10s": 0.3450, "acc_2way_10s": 0.5794},
            }
        else:
            base_m, _ = _run_one_arm(
                arm_name="baseline", eeg_np=eeg_raw, aud_np=aud_np, y_all=y_all,
                subjects=subjects, trial_ids=trial_ids, contents=contents, manifest=manifest,
                epochs=epochs, patience=patience, batch_size=args.batch_size,
                streams_per_gpu=args.streams_per_gpu, seed=args.seed, devices=devices, out_dir=args.out_dir,
            )
        ea_m, ea_logits = _run_one_arm(
            arm_name="causal_ea", eeg_np=eeg_ea, aud_np=aud_np, y_all=y_all,
            subjects=subjects, trial_ids=trial_ids, contents=contents, manifest=manifest,
            epochs=epochs, patience=patience, batch_size=args.batch_size,
            streams_per_gpu=args.streams_per_gpu, seed=args.seed, devices=devices, out_dir=args.out_dir,
        )

        summary = {
            "smoke": bool(args.smoke),
            "ema_alpha": args.ema_alpha,
            "shrinkage": args.shrinkage,
            "baseline": base_m,
            "causal_ea": ea_m,
        }
        (args.out_dir / "ea_ablation_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        np.savez_compressed(str(args.out_dir / "causal_ea_logits.npz"), **ea_logits)

        print("\n=== CAUSAL EUCLIDEAN ALIGNMENT (1-FACTOR ABLATION) ===")
        for reg in ("loto", "loso", "dd_loso"):
            if reg in base_m and reg in ea_m:
                b4, e4 = base_m[reg]["acc_4way_10s"], ea_m[reg]["acc_4way_10s"]
                b2, e2 = base_m[reg]["acc_2way_10s"], ea_m[reg]["acc_2way_10s"]
                print(
                    f"  {reg.upper():7s} | 4w_10s: {b4:.4f} -> {e4:.4f} ({e4-b4:+.4f}) | "
                    f"2w_10s: {b2:.4f} -> {e2:.4f} ({e2-b2:+.4f})"
                )
    finally:
        torch.set_num_threads(prev_threads)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
