"""Controlled 6-channel EEG-only fusion ablation runner (E0-E7).

Runs E0 (frozen `AADModel` baseline) or E1-E7 (`NearEarFusionAADModel`) on
`temporal_6ch_fc_cp` using identical splits, candidate banks, seeds, and
evaluation protocols without touching frozen baseline scripts or artifacts.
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
from src.models.near_ear_fusion import (
    EXP_CONFIGS,
    NearEarFusionAADModel,
    fusion_total_loss,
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

logger = get_logger("near_ear_fusion_ablation")


def _load_mod(rel_path: str, name: str):
    path = REPO_ROOT / rel_path
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to load {path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def build_model_for_experiment(exp_id: str, n_eeg_ch: int) -> tuple[torch.nn.Module, dict[str, Any]]:
    if exp_id not in EXP_CONFIGS:
        raise ValueError(f"Unknown experiment '{exp_id}'. Choose from {sorted(EXP_CONFIGS)}")
    cfg = dict(EXP_CONFIGS[exp_id])
    if cfg["model_type"] == "frozen_baseline":
        return AADModel(mode="eeg", n_eeg_ch=n_eeg_ch), cfg
    model = NearEarFusionAADModel(
        n_eeg_ch=n_eeg_ch,
        use_temporal=cfg["use_temporal"],
        use_spectral=cfg["use_spectral"],
        use_bilateral=cfg["use_bilateral"],
        fusion_mode=cfg["fusion_mode"],
    )
    return model, cfg


def _run_fusion_epoch(
    model: torch.nn.Module,
    tr_gpu: Any,
    sampler: SubjectBatchSampler,
    optimizer: torch.optim.Optimizer,
    lambda_att_unatt: float = 0.0,
    lambda_div: float = 0.0,
) -> float:
    model.train(True)
    total, nb = 0.0, 0
    batches = [torch.tensor(idx_list, dtype=torch.long, device=tr_gpu.device) for idx_list in sampler]
    for b in batches:
        B = b.numel()
        perm = torch.argsort(torch.rand(B, tr_gpu.K, device=tr_gpu.device), dim=1)
        cands = torch.gather(tr_gpu.A[b], 1, perm.unsqueeze(-1).expand(-1, -1, tr_gpu.T)).unsqueeze(-1)
        label = (perm == tr_gpu.pos[b].unsqueeze(1)).nonzero(as_tuple=False)[:, 1]
        out = model(eeg=tr_gpu.eeg[b], audio=[cands[:, k] for k in range(tr_gpu.K)], spk_of_slot=perm)
        loss, _ = fusion_total_loss(
            out,
            label,
            tr_gpu.subj[b],
            model.head,
            spk_label=tr_gpu.att[b],
            lambda_att_unatt=lambda_att_unatt,
            lambda_div=lambda_div,
        )
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        total += float(loss.detach())
        nb += 1
    return total / max(nb, 1)


@torch.no_grad()
def _compute_mean_gate_weights(model: torch.nn.Module, eeg_tensor: torch.Tensor, chunk: int = 512) -> list[float] | None:
    if not isinstance(model, NearEarFusionAADModel) or model.gate_fusion is None:
        return None
    model.eval()
    ws = []
    for s0 in range(0, len(eeg_tensor), chunk):
        _, _, alphas = model.encode_branches(eeg_tensor[s0 : min(s0 + chunk, len(eeg_tensor))])
        if alphas is not None:
            ws.append(alphas.cpu())
    if not ws:
        return None
    return torch.cat(ws, dim=0).mean(dim=0).tolist()


def run_fusion_ablation(
    exp_id: str,
    split_setting: str,
    window_sec: float,
    hop_sec: float | None = None,
    montage: str = "temporal_6ch_fc_cp",
    cohort: str | None = None,
    allow_bad_mastoids: bool = False,
    ref_mode: str = "subset_car",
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
    baseline_json: Path | None = None,
) -> dict[str, Any]:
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
        f"fusion_{exp_id}_{montage}_{cohort}_{split_setting}_w{window_sec:g}_h{hop_eff:g}"
        f"_s{seed}_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}"
    )
    run_dir = (output_dir or (REPO_ROOT / "outputs")) / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    logger.info(
        "Starting %s | exp=%s | montage=%s (%dch) | cohort=%s (%d/16 subjects) | device=%s",
        run_id, exp_id, montage, len(selected_channels), cohort, len(subjects_retained), device,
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

    fold_results: dict[int, dict[str, Any]] = {}
    exp_cfg_saved: dict[str, Any] = {}
    n_params_saved = 0

    for fold_info in folds:
        fold_num = int(fold_info["fold"])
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
        model, exp_cfg_saved = build_model_for_experiment(exp_id, len(selected_channels))
        model = model.to(device)
        n_params_saved = sum(p.numel() for p in model.parameters() if p.requires_grad)

        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
        sch = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", factor=0.5, patience=5, min_lr=1e-6)

        ckpt_path = run_dir / f"fold_{fold_num:02d}.pt"
        best_contrib, bad = -9e9, 0
        for _ in range(1, epochs + 1):
            _run_fusion_epoch(
                model,
                tr_gpu,
                sampler,
                opt,
                lambda_att_unatt=float(exp_cfg_saved.get("lambda_att_unatt", 0.0)),
                lambda_div=float(exp_cfg_saved.get("lambda_div", 0.0)),
            )
            val_contrib = h12._fast_val_contribution(model, vl_gpu, n_shuffle=3, seed=7)
            sch.step(val_contrib)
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
        gate_w = _compute_mean_gate_weights(model, te_gpu.eeg)
        if gate_w is not None:
            res["mean_gate_weights"] = gate_w
        res["best_val_contribution"] = float(best_contrib)
        res["n_inner_train"] = int(len(inner_tr))
        res["n_inner_val"] = int(len(inner_vl))
        res["test_speaker_dist"] = dict(sorted(Counter(data["att_idxs"][te_idx].tolist()).items()))
        fold_results[fold_num] = res
        logger.info(
            "Fold %02d | acc=%.4f null=%.4f contrib=%+.4f macro_f1=%.4f",
            fold_num, res["accuracy"], res["null_mean"], res["contribution"],
            res["classification_metrics"]["macro_f1"],
        )

    agg = h12.aggregate_fold_results(fold_results)
    summary: dict[str, Any] = {
        "run_id": run_id,
        "exp_id": exp_id,
        "exp_config": exp_cfg_saved,
        "trainable_params": int(n_params_saved),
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

    if baseline_json is not None and Path(baseline_json).exists():
        with open(baseline_json, encoding="utf-8") as fh:
            base_sum = json.load(fh)
        summary["paired_vs_e0"] = compare_summaries_paired(summary, base_sum, seed=seed)

    jpath = run_dir / "fusion_summary.json"
    with open(jpath, "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)

    acc_m = agg.get("accuracy", {}).get("mean", 0.0)
    acc_s = agg.get("accuracy", {}).get("std", 0.0)
    logger.info("DONE %s | Accuracy = %.4f +- %.4f -> %s", run_id, acc_m, acc_s, jpath)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Controlled 6-channel EEG-only fusion ablation runner (E0-E7).")
    parser.add_argument("--exp", choices=sorted(EXP_CONFIGS), required=True)
    parser.add_argument("--split-setting", choices=["within", "loso"], required=True)
    parser.add_argument("--window-sec", type=float, required=True)
    parser.add_argument("--hop-sec", type=float, default=None)
    parser.add_argument("--montage", choices=sorted(MONTAGE_REGISTRY), default="temporal_6ch_fc_cp")
    parser.add_argument("--cohort", choices=["all", "clean_mastoid"], default=None)
    parser.add_argument("--allow-bad-mastoids", action="store_true")
    parser.add_argument("--ref-mode", choices=["subset_car", "none"], default="subset_car")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--folds", type=int, nargs="+", default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cache-dir", default=None)
    parser.add_argument("--output-dir", type=Path, default=REPO_ROOT / "outputs")
    parser.add_argument("--baseline-json", type=Path, default=None)
    args = parser.parse_args()
    run_fusion_ablation(
        exp_id=args.exp,
        split_setting=args.split_setting,
        window_sec=args.window_sec,
        hop_sec=args.hop_sec,
        montage=args.montage,
        cohort=args.cohort,
        allow_bad_mastoids=args.allow_bad_mastoids,
        ref_mode=args.ref_mode,
        epochs=args.epochs,
        batch_size=args.batch_size,
        folds_filter=args.folds,
        seed=args.seed,
        cache_dir=args.cache_dir,
        output_dir=args.output_dir,
        baseline_json=args.baseline_json,
    )


if __name__ == "__main__":
    main()
