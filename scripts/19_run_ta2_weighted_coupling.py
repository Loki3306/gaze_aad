"""Run TA2 (EEG-Conditioned Weighted Coupling) on Ref-B / E0.

Uses the official MAESTRO dataset/candidate-bank/split/SubjectBatchSampler/Evaluator
pipeline with:
  - Frozen E0/Ref-B backbone by default (--backbone-mode frozen_backbone)
  - Exact <= 1e-6 initial equivalence check against Ref-B
  - Inner-validation 4-class accuracy checkpoint selection + negative-control guard
"""
from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data.hf_streaming import get_default_cache_dir
from src.data.maestro_builder import build_eeg_subset_dataset
from src.evaluation.maestro_evaluator import Evaluator
from src.evaluation.montage_comparison import compute_per_subject_accuracy
from src.models.e7_e8_residual_model import extract_e0_state_dict
from src.models.maestro_classification import AADModel
from src.models.maestro_losses import total_loss
from src.models.ta2_weighted_coupling import (
    TA2WeightedCouplingAADModel,
    verify_ta2_initial_equivalence,
)
from src.preprocessing.audio_preprocessing import audio_only_probe, make_candidate_bank
from src.preprocessing.montage import resolve_montage_channels
from src.preprocessing.windowing import (
    SubjectBatchSampler,
    carve_inner_val,
    carve_inner_val_content,
    compute_global_content_holdout,
    content_per_window,
    get_official_split_windows,
    subject_per_window,
)
from src.splits.official_split_loader import load_loso_splits, load_within_splits
from src.utils.logging import get_logger
from src.utils.reproducibility import collect_environment_metadata, set_seed

logger = get_logger("ta2_weighted_coupling")


def _load_h12():
    p = REPO_ROOT / "scripts" / "12_run_official_benchmark.py"
    spec = importlib.util.spec_from_file_location("official_benchmark_12_ta2", p)
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(mod)
    return mod


def _train_one_epoch(
    model: TA2WeightedCouplingAADModel,
    tr_gpu: Any,
    sampler: SubjectBatchSampler,
    optimizer: torch.optim.Optimizer,
) -> float:
    model.train(True)
    total_l, nb = 0.0, 0
    for idx_list in sampler:
        b = torch.tensor(idx_list, dtype=torch.long, device=tr_gpu.device)
        bsz = b.numel()
        perm = torch.argsort(torch.rand(bsz, tr_gpu.K, device=tr_gpu.device), dim=1)
        idx_exp = perm.unsqueeze(-1).expand(-1, -1, tr_gpu.T)
        cands = torch.gather(tr_gpu.A[b], 1, idx_exp).unsqueeze(-1)
        label = (perm == tr_gpu.pos[b].unsqueeze(1)).nonzero(as_tuple=False)[:, 1]

        out = model(
            eeg=tr_gpu.eeg[b],
            audio=[cands[:, k] for k in range(tr_gpu.K)],
            spk_of_slot=perm,
        )
        loss, _ = total_loss(out, label, tr_gpu.subj[b], model.head, spk_label=tr_gpu.att[b])
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        total_l += float(loss.detach())
        nb += 1
    return total_l / max(nb, 1)


@torch.no_grad()
def _eval_acc(model: torch.nn.Module, sp_gpu: Any, batch_size: int = 256) -> float:
    model.eval()
    correct, total = 0, 0
    for eeg, _, _, _, audio, label, spk_of_slot, _, _ in sp_gpu.iter_eval_batches(batch_size):
        out = model(eeg=eeg, audio=audio, spk_of_slot=spk_of_slot)
        preds = out["logits"].argmax(dim=1)
        correct += int((preds == label).sum().item())
        total += int(label.numel())
    return correct / max(total, 1)


def run_ta2_experiment(args: argparse.Namespace) -> dict[str, Any]:
    t_start = time.time()
    set_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    cdir = get_default_cache_dir(args.cache_dir)
    h12 = _load_h12()
    selected_channels = resolve_montage_channels(args.montage)
    subjects = args.subjects.split(",") if args.subjects else None

    data = build_eeg_subset_dataset(
        montage=args.montage,
        ref_mode=args.ref_mode,
        subjects=subjects,
        window_sec=args.window_sec,
        hop_sec=args.hop_sec,
        cache_dir=cdir,
    )
    bank = make_candidate_bank(
        data,
        construction="qmatch",
        window_sec=args.window_sec,
        hop_sec=args.hop_sec,
        seed=args.seed,
    )
    probe = audio_only_probe(bank, content_per_window(data), seed=args.seed)

    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_id = (
        f"ta2_{args.backbone_mode}_{args.montage}_{args.ref_mode}_"
        f"{args.split_mode}_w{args.window_sec:g}_h{args.hop_sec:g}_s{args.seed}_{ts}"
    )
    out_root = Path(args.out_dir) if args.out_dir else (REPO_ROOT / "outputs")
    run_dir = out_root / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    logger.info(
        "Starting %s | ref_mode=%s | mode=%s | probe=%.4f | base_dir=%s | device=%s",
        run_id, args.ref_mode, args.backbone_mode, probe["accuracy"], args.base_dir, device,
    )

    folds = (
        load_loso_splits(cache_dir=cdir)
        if args.split_mode == "loso"
        else load_within_splits(cache_dir=cdir)
    )
    if args.folds is not None:
        fset = set(args.folds)
        folds = [f for f in folds if int(f["fold"]) in fset]

    win_content = content_per_window(data)
    win_subjects = subject_per_window(data)
    train_content = heldout_content = None
    if args.split_mode == "loso":
        train_content, heldout_content = compute_global_content_holdout(
            data, held_out_content_frac=0.2, seed=args.seed
        )

    base_dir = Path(args.base_dir) if args.base_dir else None
    fold_results: dict[int, dict[str, Any]] = {}
    csv_rows: list[dict[str, Any]] = []

    for fold_info in folds:
        fold_num = int(fold_info["fold"])
        tr_idx, te_idx = get_official_split_windows(data, fold_info)
        if args.split_mode == "loso":
            tr_idx = tr_idx[np.isin(win_content[tr_idx], list(train_content))]
            te_idx = te_idx[np.isin(win_content[te_idx], list(heldout_content))]
            inner_tr, inner_vl = carve_inner_val(data, tr_idx, val_frac=0.2, seed=args.seed + fold_num)
        else:
            inner_tr, inner_vl = carve_inner_val_content(data, tr_idx, val_frac=0.2, seed=args.seed + fold_num)

        tr_gpu = h12.GPUSplitTensors(data, bank, inner_tr, device, train=True)
        vl_gpu = h12.GPUSplitTensors(data, bank, inner_vl, device, train=False)
        te_gpu = h12.GPUSplitTensors(data, bank, te_idx, device, train=False)
        sampler = SubjectBatchSampler(win_subjects[inner_tr], args.batch_size, seed=args.seed + fold_num)

        set_seed(h12._mode_seed(args.seed + fold_num, "eeg"))
        model = TA2WeightedCouplingAADModel(
            n_eeg_ch=len(selected_channels),
            attn_hidden=args.attn_hidden,
        ).to(device)

        base_test_acc = None
        eq_metrics: dict[str, float] | None = None
        if base_dir is not None:
            ckpt_base = base_dir / f"fold_{fold_num:02d}.pt"
            if not ckpt_base.exists():
                raise FileNotFoundError(f"Missing base checkpoint: {ckpt_base}")
            model.load_base_checkpoint(ckpt_base, map_location=device)
            base_model = AADModel(mode="eeg", n_eeg_ch=len(selected_channels)).to(device)
            base_model.load_state_dict(
                extract_e0_state_dict(torch.load(ckpt_base, map_location=device)),
                strict=True,
            )
            n_eq = min(16, vl_gpu.N)
            eq_metrics = verify_ta2_initial_equivalence(
                model,
                base_model,
                vl_gpu.eeg[:n_eq],
                [vl_gpu.eval_cands[:n_eq, k] for k in range(vl_gpu.K)],
                spk_of_slot=vl_gpu.eval_perm[:n_eq],
                atol=1e-6,
            )
            base_test_acc = _eval_acc(base_model, te_gpu)

        base_val_acc = _eval_acc(model, vl_gpu)
        base_val_contrib = h12._fast_val_contribution(model, vl_gpu, n_shuffle=3, seed=7)
        min_valid_contrib = max(0.0, base_val_contrib - args.contrib_tol)

        model.set_training_mode(args.backbone_mode)
        opt = torch.optim.AdamW(
            model.get_optimizer_param_groups(
                backbone_lr=args.backbone_lr,
                attn_lr=args.attn_lr,
                weight_decay=args.weight_decay,
            )
        )
        sch = torch.optim.lr_scheduler.ReduceLROnPlateau(
            opt, mode="max", factor=0.5, patience=5, min_lr=1e-6
        )

        ckpt_out = run_dir / f"fold_{fold_num:02d}.pt"
        # Fallback to initial Ref-B-equivalent checkpoint
        torch.save(model.state_dict(), ckpt_out)
        best_val_acc = base_val_acc
        best_val_contrib = base_val_contrib
        bad = 0

        for epoch in range(1, args.epochs + 1):
            tr_loss = _train_one_epoch(model, tr_gpu, sampler, opt)
            val_acc = _eval_acc(model, vl_gpu)
            val_contrib = h12._fast_val_contribution(model, vl_gpu, n_shuffle=3, seed=7)
            sch.step(val_acc)

            passed_guard = val_contrib >= min_valid_contrib
            improved = passed_guard and (
                (val_acc > best_val_acc + 1e-6)
                or (abs(val_acc - best_val_acc) <= 1e-6 and val_contrib > best_val_contrib)
            )
            if improved:
                best_val_acc = val_acc
                best_val_contrib = val_contrib
                torch.save(model.state_dict(), ckpt_out)
                bad = 0
            else:
                bad += 1

            if epoch == 1 or epoch % 5 == 0 or bad == 0:
                logger.info(
                    "fold=%02d ep=%02d | tr_loss=%.4f | val_acc=%.4f | val_contrib=%+.4f | "
                    "alpha_H=%.3f | alpha_max=%.4f | guard=%s",
                    fold_num,
                    epoch,
                    tr_loss,
                    val_acc,
                    val_contrib,
                    model.head._last_alpha_entropy,
                    model.head._last_alpha_max,
                    "ok" if passed_guard else "REJECT",
                )
            if bad >= args.patience:
                break

        model.load_state_dict(torch.load(ckpt_out, map_location=device), strict=True)
        ev = Evaluator(
            model,
            list(te_gpu.iter_eval_batches(256)),
            device,
            strata={"trial": data["trial_ids"][te_idx]},
        )
        res = ev.battery(n_shuffle=20, include_metrics=True)
        y_pred = ev.logits().argmax(1).cpu().numpy()
        y_true = ev.labels.cpu().numpy()
        res["per_subject_accuracy"] = compute_per_subject_accuracy(y_true, y_pred, win_subjects[te_idx])
        res["best_val_acc"] = float(best_val_acc)
        res["best_val_contribution"] = float(best_val_contrib)
        res["base_test_acc"] = base_test_acc
        res["paired_vs_base"] = (
            float(res["accuracy"] - base_test_acc) if base_test_acc is not None else None
        )
        fold_results[fold_num] = res

        csv_rows.append({
            "fold": fold_num,
            "accuracy": res["accuracy"],
            "base_test_acc": base_test_acc,
            "paired_vs_base": res["paired_vs_base"],
            "best_val_acc": float(best_val_acc),
            "best_val_contrib": float(best_val_contrib),
            "macro_f1": res["classification_metrics"]["macro_f1"],
            "null_mean": res["null_mean"],
            "null_trial": res.get("null_trial", float("nan")),
            "contribution": res["contribution"],
            "zeros_accuracy": res["zeros_accuracy"],
            "flip_rate": res["flip_rate"],
            "collapse": res["collapse"],
            "alpha_entropy": model.head._last_alpha_entropy,
            "alpha_max": model.head._last_alpha_max,
            "eq_brain_diff": eq_metrics["brain_max_diff"] if eq_metrics else None,
            "eq_couple_diff": eq_metrics["couple_max_diff"] if eq_metrics else None,
        })
        logger.info(
            "Fold %02d | acc=%.4f | base=%s | delta=%s | null=%.4f | contrib=%+.4f",
            fold_num,
            res["accuracy"],
            f"{base_test_acc:.4f}" if base_test_acc is not None else "n/a",
            f"{res['paired_vs_base']:+.4f}" if res["paired_vs_base"] is not None else "n/a",
            res["null_mean"],
            res["contribution"],
        )

    agg = h12.aggregate_fold_results(fold_results)
    deltas = [r["paired_vs_base"] for r in csv_rows if r["paired_vs_base"] is not None]
    summary = {
        "run_id": run_id,
        "exp": "TA2",
        "backbone_mode": args.backbone_mode,
        "montage": args.montage,
        "ref_mode": args.ref_mode,
        "split_mode": args.split_mode,
        "base_dir": str(base_dir) if base_dir else None,
        "audio_probe_accuracy": probe["accuracy"],
        "mean_paired_vs_base": float(np.mean(deltas)) if deltas else None,
        "aggregate": agg,
        "folds": csv_rows,
        "elapsed_sec": round(time.time() - t_start, 2),
        "env": collect_environment_metadata(str(REPO_ROOT)),
    }

    with open(run_dir / "fold_metrics.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
        writer.writeheader()
        writer.writerows(csv_rows)

    with open(run_dir / "ta2_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    logger.info(
        "DONE TA2 | acc=%.4f +/- %.4f | contrib=%+.4f | mean_paired_vs_base=%s | out=%s",
        agg["accuracy"]["mean"],
        agg["accuracy"]["std"],
        agg["contribution"]["mean"],
        f"{summary['mean_paired_vs_base']:+.4f}" if summary["mean_paired_vs_base"] is not None else "n/a",
        run_dir,
    )
    return summary


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run TA2 EEG-conditioned weighted coupling on Ref-B/E0")
    p.add_argument("--base-dir", default=None, help="Directory with Ref-B or E0 fold_XX.pt checkpoints")
    p.add_argument("--montage", default="temporal_6ch_fc_cp")
    p.add_argument("--ref-mode", default="good_subset_car")
    p.add_argument("--backbone-mode", default="frozen_backbone", choices=["frozen_backbone", "finetune"])
    p.add_argument("--split-mode", default="within", choices=["within", "loso"])
    p.add_argument("--window-sec", type=float, default=10.0)
    p.add_argument("--hop-sec", type=float, default=5.0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--patience", type=int, default=12)
    p.add_argument("--backbone-lr", type=float, default=5e-5)
    p.add_argument("--attn-lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--attn-hidden", type=int, default=16)
    p.add_argument("--contrib-tol", type=float, default=0.03)
    p.add_argument("--folds", type=int, nargs="+", default=None)
    p.add_argument("--subjects", default=None)
    p.add_argument("--cache-dir", default=None)
    p.add_argument("--out-dir", default=None)
    p.add_argument("--cpu", action="store_true")
    return p.parse_args(argv)


if __name__ == "__main__":
    run_ta2_experiment(parse_args())
