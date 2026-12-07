"""E6 runner: Backbone-preserving residual fusion on top of pretrained E0 checkpoints.

Supports E6a (bilateral residual), E6b (1-8 Hz spectral residual), and E6c (both),
in either `frozen_backbone` or `finetune` (differential LR) mode. Never modifies
E0-E5 code or artifacts.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data.hf_streaming import DEFAULT_REPO_ID, PINNED_REVISION, get_default_cache_dir
from src.data.maestro_builder import build_eeg_subset_dataset
from src.data.trial_loader import load_metadata_bundle
from src.evaluation.maestro_evaluator import Evaluator
from src.evaluation.montage_comparison import (
    compare_summaries_paired,
    compute_per_subject_accuracy,
)
from src.models.maestro_classification import AADModel
from src.models.maestro_losses import total_loss
from src.models.near_ear_residual_fusion import (
    E6_EXP_CONFIGS,
    NearEarResidualFusionAADModel,
)
from src.preprocessing.audio_preprocessing import audio_only_probe, make_candidate_bank
from src.preprocessing.montage import MONTAGE_REGISTRY, resolve_montage_channels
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

logger = get_logger("near_ear_residual_e6")


def _load_mod(rel_path: str, name: str):
    path = REPO_ROOT / rel_path
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to load {path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _grad_norm(module: torch.nn.Module | None) -> float:
    if module is None:
        return 0.0
    sq = 0.0
    for p in module.parameters():
        if p.grad is not None:
            sq += float(p.grad.detach().pow(2).sum())
    return float(sq ** 0.5)


@torch.no_grad()
def verify_initial_e0_equivalence(
    e6_model: NearEarResidualFusionAADModel,
    e0_ckpt: Path,
    te_gpu: Any,
    device: torch.device,
    tol: float = 1e-6,
) -> dict[str, float]:
    """Verify E6 at `gamma=0` matches loaded E0 embeddings and coupling logits."""
    e0_ref = AADModel(mode="eeg", n_eeg_ch=e6_model.n_eeg_ch).to(device)
    e0_ref.load_state_dict(torch.load(e0_ckpt, map_location=device), strict=True)
    e0_ref.eval()
    e6_model.eval()

    n_chk = min(64, te_gpu.N)
    eeg_b = te_gpu.eeg[:n_chk]
    cands_b = [te_gpu.eval_cands[:n_chk, k] for k in range(te_gpu.K)]
    perm_b = te_gpu.eval_perm[:n_chk]

    out_e0 = e0_ref(eeg=eeg_b, audio=cands_b, spk_of_slot=perm_b)
    out_e6 = e6_model(eeg=eeg_b, audio=cands_b, spk_of_slot=perm_b)

    emb_diff = float((out_e6["brain_enc"] - out_e0["brain_enc"]).abs().max())
    logit_diff = float((out_e6["couple_logits"] - out_e0["couple_logits"]).abs().max())
    if emb_diff > tol or logit_diff > tol:
        raise AssertionError(
            f"Initial E6/E0 equivalence failed: emb_diff={emb_diff:.3e}, logit_diff={logit_diff:.3e} > {tol}"
        )

    e0_eval = Evaluator(e0_ref, list(te_gpu.iter_eval_batches(256)), device)
    e0_acc = e0_eval.accuracy(e0_eval.logits())
    return {
        "init_e0_test_acc": float(e0_acc),
        "init_emb_max_diff": emb_diff,
        "init_logit_max_diff": logit_diff,
    }


@torch.no_grad()
def _residual_norm_ratios(model: NearEarResidualFusionAADModel, eeg_sample: torch.Tensor) -> tuple[float, float]:
    model.eval()
    parts = model.encode_with_parts(eeg_sample)
    e0_norm = float(parts["e0_emb"].norm(dim=-1).mean()) + 1e-8
    rb = (
        float((model.gamma_b * parts["res_b"]).norm(dim=-1).mean()) / e0_norm
        if parts["res_b"] is not None and model.gamma_b is not None
        else 0.0
    )
    rs = (
        float((model.gamma_s * parts["res_s"]).norm(dim=-1).mean()) / e0_norm
        if parts["res_s"] is not None and model.gamma_s is not None
        else 0.0
    )
    return rb, rs


def _run_e6_epoch(
    model: NearEarResidualFusionAADModel,
    tr_gpu: Any,
    sampler: SubjectBatchSampler,
    optimizer: torch.optim.Optimizer,
) -> dict[str, float]:
    model.train(True)
    total_l, nb = 0.0, 0
    gb_norms, gs_norms = [], []
    batches = [torch.tensor(idx_list, dtype=torch.long, device=tr_gpu.device) for idx_list in sampler]
    for b in batches:
        B = b.numel()
        perm = torch.argsort(torch.rand(B, tr_gpu.K, device=tr_gpu.device), dim=1)
        cands = torch.gather(tr_gpu.A[b], 1, perm.unsqueeze(-1).expand(-1, -1, tr_gpu.T)).unsqueeze(-1)
        label = (perm == tr_gpu.pos[b].unsqueeze(1)).nonzero(as_tuple=False)[:, 1]
        out = model(eeg=tr_gpu.eeg[b], audio=[cands[:, k] for k in range(tr_gpu.K)], spk_of_slot=perm)
        loss, _ = total_loss(out, label, tr_gpu.subj[b], model.head, spk_label=tr_gpu.att[b])
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        gb_norms.append(_grad_norm(model.bilateral_branch))
        gs_norms.append(_grad_norm(model.spectral_branch))
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        total_l += float(loss.detach())
        nb += 1
    return {
        "train_loss": total_l / max(nb, 1),
        "bilateral_grad_norm": float(np.mean(gb_norms)) if gb_norms else 0.0,
        "spectral_grad_norm": float(np.mean(gs_norms)) if gs_norms else 0.0,
    }


def run_residual_fusion(
    exp_id: str,
    e0_dir: Path,
    split_setting: str,
    window_sec: float,
    hop_sec: float | None = None,
    montage: str = "temporal_6ch_fc_cp",
    cohort: str | None = None,
    allow_bad_mastoids: bool = False,
    ref_mode: str = "subset_car",
    backbone_mode: str = "frozen_backbone",
    backbone_lr_scale: float = 0.1,
    epochs: int = 50,
    batch_size: int = 32,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    patience: int = 12,
    seed: int = 42,
    folds_filter: list[int] | None = None,
    repo_id: str = DEFAULT_REPO_ID,
    cache_dir: str | None = None,
    output_dir: Path | None = None,
) -> dict[str, Any]:
    if exp_id not in E6_EXP_CONFIGS:
        raise ValueError(f"Unknown E6 experiment '{exp_id}'. Choose from {sorted(E6_EXP_CONFIGS)}")

    e0_dir = Path(e0_dir)
    if not e0_dir.exists():
        raise FileNotFoundError(f"E0 checkpoint directory does not exist: {e0_dir}")

    t_start = time.time()
    start_utc = datetime.now(timezone.utc).isoformat()
    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cdir = get_default_cache_dir(cache_dir)

    selected_channels = resolve_montage_channels(montage)
    if cohort is None:
        uses_mastoids = any(ch in ("M1", "M2") for ch in selected_channels) and montage != "full_32ch"
        cohort = "clean_mastoid" if uses_mastoids else "all"

    h12 = _load_mod("scripts/12_run_official_benchmark.py", "official_benchmark_12")
    h13 = _load_mod("scripts/13_run_near_ear_benchmark.py", "near_ear_benchmark_13")

    meta = load_metadata_bundle(repo_id=repo_id, cache_dir=cdir)
    subjects_retained, subjects_excluded, bad_policy = h13.resolve_cohort_subjects(
        montage=montage,
        cohort=cohort,
        bad_ch_df=meta["bad_channels"],
        allow_bad_mastoids=allow_bad_mastoids,
    )

    hop_eff = hop_sec if hop_sec is not None else (window_sec / 2.0 if window_sec < 30.0 else 15.0)
    run_id = (
        f"e6_{exp_id}_{backbone_mode}_{montage}_{cohort}_{split_setting}_w{window_sec:g}_h{hop_eff:g}"
        f"_s{seed}_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}"
    )
    run_dir = (output_dir or (REPO_ROOT / "outputs")) / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    logger.info(
        "Starting %s | exp=%s | mode=%s | e0_dir=%s | device=%s",
        run_id, exp_id, backbone_mode, e0_dir, device,
    )

    data = build_eeg_subset_dataset(
        montage=montage,
        subjects=subjects_retained,
        window_sec=window_sec,
        hop_sec=hop_eff,
        repo_id=repo_id,
        cache_dir=cdir,
        ref_mode=ref_mode,
    )
    bank = make_candidate_bank(data, construction="qmatch", window_sec=window_sec, hop_sec=hop_eff, seed=seed)
    probe = audio_only_probe(bank, content_per_window(data), seed=seed)
    logger.info("Audio-only probe (qmatch): %.4f (chance=0.25)", probe["accuracy"])

    folds = (
        load_loso_splits(repo_id=repo_id, cache_dir=cdir)
        if split_setting == "loso"
        else load_within_splits(repo_id=repo_id, cache_dir=cdir)
    )
    retained_set = set(subjects_retained)
    if split_setting == "loso":
        folds = [f for f in folds if set(f["test_subjects"]) & retained_set]
    if folds_filter is not None:
        fset = set(folds_filter)
        folds = [f for f in folds if int(f["fold"]) in fset]

    win_content = content_per_window(data)
    win_subjects = subject_per_window(data)
    train_content = heldout_content = None
    if split_setting == "loso":
        train_content, heldout_content = compute_global_content_holdout(data, held_out_content_frac=0.2, seed=seed)

    exp_cfg = E6_EXP_CONFIGS[exp_id]
    fold_results: dict[int, dict[str, Any]] = {}
    n_params_total = 0

    for fold_info in folds:
        fold_num = int(fold_info["fold"])
        e0_ckpt = e0_dir / f"fold_{fold_num:02d}.pt"
        if not e0_ckpt.exists():
            raise FileNotFoundError(f"Missing pretrained E0 checkpoint for fold {fold_num:02d}: {e0_ckpt}")

        tr_idx, te_idx = get_official_split_windows(data, fold_info)
        if split_setting == "loso":
            tr_idx = tr_idx[np.isin(win_content[tr_idx], list(train_content))]
            te_idx = te_idx[np.isin(win_content[te_idx], list(heldout_content))]
            inner_tr, inner_vl = carve_inner_val(data, tr_idx, val_frac=0.2, seed=seed + fold_num)
        else:
            inner_tr, inner_vl = carve_inner_val_content(data, tr_idx, val_frac=0.2, seed=seed + fold_num)

        assert len(set(inner_tr) & set(inner_vl)) == 0
        assert len(set(inner_tr) & set(te_idx)) == 0
        assert len(set(inner_vl) & set(te_idx)) == 0

        tr_gpu = h12.GPUSplitTensors(data, bank, inner_tr, device, train=True)
        vl_gpu = h12.GPUSplitTensors(data, bank, inner_vl, device, train=False)
        te_gpu = h12.GPUSplitTensors(data, bank, te_idx, device, train=False)
        sampler = SubjectBatchSampler(win_subjects[inner_tr], batch_size, seed=seed + fold_num)

        set_seed(h12._mode_seed(seed + fold_num, "eeg"))
        model = NearEarResidualFusionAADModel(
            n_eeg_ch=len(selected_channels),
            channel_names=selected_channels,
            use_bilateral=exp_cfg["use_bilateral"],
            use_spectral=exp_cfg["use_spectral"],
            backbone_mode=backbone_mode,
        ).to(device)
        model.load_e0_checkpoint(e0_ckpt, map_location=device)
        n_params_total = sum(p.numel() for p in model.parameters())

        init_diag = verify_initial_e0_equivalence(model, e0_ckpt, te_gpu, device)
        logger.info(
            "Fold %02d init verified | E0 test_acc=%.4f | emb_diff=%.2e | logit_diff=%.2e",
            fold_num, init_diag["init_e0_test_acc"], init_diag["init_emb_max_diff"], init_diag["init_logit_max_diff"],
        )

        param_groups = model.get_optimizer_param_groups(lr=lr, backbone_lr_scale=backbone_lr_scale)
        opt = torch.optim.AdamW(param_groups, weight_decay=weight_decay)
        sch = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", factor=0.5, patience=5, min_lr=1e-6)

        ckpt_path = run_dir / f"fold_{fold_num:02d}.pt"
        best_contrib = h12._fast_val_contribution(model, vl_gpu, n_shuffle=3, seed=7)
        torch.save(model.state_dict(), ckpt_path)
        bad = 0
        history: list[dict[str, float]] = []
        eeg_sample = vl_gpu.eeg[: min(128, vl_gpu.N)]

        for ep in range(1, epochs + 1):
            ep_stats = _run_e6_epoch(model, tr_gpu, sampler, opt)
            val_contrib = h12._fast_val_contribution(model, vl_gpu, n_shuffle=3, seed=7)
            rb_ratio, rs_ratio = _residual_norm_ratios(model, eeg_sample)
            sch.step(val_contrib)
            history.append({
                "epoch": ep,
                "train_loss": ep_stats["train_loss"],
                "val_contrib": float(val_contrib),
                "gamma_b": float(model.gamma_b.detach()) if model.gamma_b is not None else 0.0,
                "gamma_s": float(model.gamma_s.detach()) if model.gamma_s is not None else 0.0,
                "bilateral_grad_norm": ep_stats["bilateral_grad_norm"],
                "spectral_grad_norm": ep_stats["spectral_grad_norm"],
                "res_to_e0_norm_ratio_b": rb_ratio,
                "res_to_e0_norm_ratio_s": rs_ratio,
            })
            if val_contrib > best_contrib:
                best_contrib = val_contrib
                torch.save(model.state_dict(), ckpt_path)
                bad = 0
            else:
                bad += 1
            if bad >= patience:
                break

        model.load_state_dict(torch.load(ckpt_path, map_location=device))
        evaluator = Evaluator(
            model,
            list(te_gpu.iter_eval_batches(256)),
            device,
            strata={"trial": data["trial_ids"][te_idx]},
        )
        res = evaluator.battery(n_shuffle=20, include_metrics=True)
        y_pred = evaluator.logits().argmax(1).cpu().numpy()
        y_true = evaluator.labels.cpu().numpy()
        res["per_subject_accuracy"] = compute_per_subject_accuracy(y_true, y_pred, win_subjects[te_idx])
        res.update(init_diag)
        res["final_gamma_b"] = float(model.gamma_b.detach()) if model.gamma_b is not None else 0.0
        res["final_gamma_s"] = float(model.gamma_s.detach()) if model.gamma_s is not None else 0.0
        res["history"] = history
        res["best_val_contribution"] = float(best_contrib)
        res["n_inner_train"] = int(len(inner_tr))
        res["n_inner_val"] = int(len(inner_vl))
        res["test_speaker_dist"] = dict(sorted(Counter(data["att_idxs"][te_idx].tolist()).items()))
        fold_results[fold_num] = res
        logger.info(
            "Fold %02d | acc=%.4f (E0=%.4f) null=%.4f contrib=%+.4f gb=%+.4f gs=%+.4f",
            fold_num, res["accuracy"], init_diag["init_e0_test_acc"],
            res["null_mean"], res["contribution"], res["final_gamma_b"], res["final_gamma_s"],
        )

    agg = h12.aggregate_fold_results(fold_results)
    summary: dict[str, Any] = {
        "run_id": run_id,
        "exp_id": exp_id,
        "exp_config": exp_cfg,
        "backbone_mode": backbone_mode,
        "backbone_lr_scale": backbone_lr_scale,
        "e0_dir": str(e0_dir),
        "total_params": int(n_params_total),
        "montage": montage,
        "selected_channels": selected_channels,
        "n_eeg_ch": len(selected_channels),
        "ref_mode": ref_mode,
        "cohort": cohort,
        "subjects_retained": subjects_retained,
        "subjects_excluded": subjects_excluded,
        "bad_channel_policy": bad_policy,
        "environment": collect_environment_metadata(str(REPO_ROOT)),
        "torch_version": torch.__version__,
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "hf_revision_pinned": PINNED_REVISION,
        "start_time_utc": start_utc,
        "end_time_utc": datetime.now(timezone.utc).isoformat(),
        "runtime_sec": time.time() - t_start,
        "config": {
            "split_setting": split_setting,
            "window_sec": window_sec,
            "hop_sec": hop_eff,
            "epochs": epochs,
            "batch_size": batch_size,
            "lr": lr,
            "weight_decay": weight_decay,
            "patience": patience,
            "seed": seed,
            "folds_filter": folds_filter,
        },
        "audio_only_probe_qmatch": probe,
        "aggregate": agg,
        "folds": {str(k): v for k, v in sorted(fold_results.items())},
    }

    e0_summary_path = e0_dir / "fusion_summary.json"
    if e0_summary_path.exists():
        with open(e0_summary_path, encoding="utf-8") as fh:
            e0_sum = json.load(fh)
        summary["paired_vs_e0"] = compare_summaries_paired(summary, e0_sum, seed=seed)

    jpath = run_dir / "e6_summary.json"
    with open(jpath, "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)

    acc_m = agg.get("accuracy", {}).get("mean", 0.0)
    acc_s = agg.get("accuracy", {}).get("std", 0.0)
    logger.info("DONE %s | Accuracy = %.4f +- %.4f -> %s", run_id, acc_m, acc_s, jpath)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run E6 backbone-preserving residual fusion (E6a/E6b/E6c).")
    parser.add_argument("--exp", choices=sorted(E6_EXP_CONFIGS), required=True)
    parser.add_argument("--e0-dir", type=Path, required=True, help="Directory with trained E0 fold_XX.pt checkpoints.")
    parser.add_argument("--split-setting", choices=["within", "loso"], required=True)
    parser.add_argument("--window-sec", type=float, required=True)
    parser.add_argument("--hop-sec", type=float, default=None)
    parser.add_argument("--montage", choices=sorted(MONTAGE_REGISTRY), default="temporal_6ch_fc_cp")
    parser.add_argument("--cohort", choices=["all", "clean_mastoid"], default=None)
    parser.add_argument("--allow-bad-mastoids", action="store_true")
    parser.add_argument("--ref-mode", choices=["subset_car", "none"], default="subset_car")
    parser.add_argument("--backbone-mode", choices=["frozen_backbone", "finetune"], default="frozen_backbone")
    parser.add_argument("--backbone-lr-scale", type=float, default=0.1)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--folds", type=int, nargs="+", default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cache-dir", default=None)
    parser.add_argument("--output-dir", type=Path, default=REPO_ROOT / "outputs")
    args = parser.parse_args()
    run_residual_fusion(
        exp_id=args.exp,
        e0_dir=args.e0_dir,
        split_setting=args.split_setting,
        window_sec=args.window_sec,
        hop_sec=args.hop_sec,
        montage=args.montage,
        cohort=args.cohort,
        allow_bad_mastoids=args.allow_bad_mastoids,
        ref_mode=args.ref_mode,
        backbone_mode=args.backbone_mode,
        backbone_lr_scale=args.backbone_lr_scale,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        folds_filter=args.folds,
        seed=args.seed,
        cache_dir=args.cache_dir,
        output_dir=args.output_dir,
    )


if __name__ == "__main__":
    main()
