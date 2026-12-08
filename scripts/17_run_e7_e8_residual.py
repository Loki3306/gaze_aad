"""Run E7 (Multiband EEG Residual) and E8 (6-Node GAT Residual) on Ref-B / E0.

Uses the exact official MAESTRO dataset/candidate-bank/split/SubjectBatchSampler/Evaluator
pipeline from scripts/12_run_official_benchmark.py and scripts/16_run_wave1_experiments.py.

Supports separate controlled evaluations:
  - Ref-B + E7       (--exp E7)
  - Ref-B + E8       (--exp E8)
  - Ref-B + E7 + E8  (--exp E7_E8)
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

from src.data.dataset_access import fetch_json_file
from src.data.hf_streaming import DEFAULT_REPO_ID, get_default_cache_dir
from src.data.maestro_builder import (
    _load_or_compute_subset_trial_64hz,
    build_eeg_subset_dataset,
)
from src.data.trial_loader import load_metadata_bundle
from src.evaluation.maestro_evaluator import Evaluator
from src.evaluation.montage_comparison import compute_per_subject_accuracy
from src.splits.official_split_loader import load_loso_splits, load_within_splits
from src.models.e7_e8_residual_model import (
    E7E8ResidualAADModel,
    extract_e0_state_dict,
    verify_initial_equivalence,
)
from src.models.maestro_classification import AADModel
from src.models.maestro_losses import total_loss
from src.models.multiband_eeg_residual import E7_BAND_NAMES, decompose_trial_multiband_sos
from src.preprocessing.audio_preprocessing import (
    N_SPEAKERS,
    audio_only_probe,
    make_candidate_bank,
)
from src.preprocessing.montage import resolve_montage_channels
from src.preprocessing.windowing import (
    SubjectBatchSampler,
    carve_inner_val,
    carve_inner_val_content,
    compute_global_content_holdout,
    content_per_window,
    get_official_split_windows,
    subject_per_window,
    window_trial_arrays,
)
from src.utils.logging import get_logger
from src.utils.reproducibility import collect_environment_metadata, set_seed

logger = get_logger("e7_e8_residual")

EXP_CONFIGS: dict[str, dict[str, bool]] = {
    "E7": {"use_e7": True, "use_e8": False},
    "E8": {"use_e7": False, "use_e8": True},
    "E7_E8": {"use_e7": True, "use_e8": True},
}


def _load_h12():
    p = REPO_ROOT / "scripts" / "12_run_official_benchmark.py"
    spec = importlib.util.spec_from_file_location("official_benchmark_12", p)
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(mod)
    return mod


def build_e7_multiband_dataset(
    montage: str = "temporal_6ch_fc_cp",
    ref_mode: str = "good_subset_car",
    subjects: list[str] | None = None,
    trial_ids: list[str] | None = None,
    window_sec: float = 10.0,
    hop_sec: float = 5.0,
    repo_id: str = DEFAULT_REPO_ID,
    cache_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Build dataset with trial-level SOS multiband features computed BEFORE windowing."""
    selected_channels = resolve_montage_channels(montage)
    montage_key = montage if isinstance(montage, str) else "_".join(selected_channels)
    cdir = get_default_cache_dir(str(cache_dir) if cache_dir else None)
    meta = load_metadata_bundle(repo_id=repo_id, cache_dir=cdir)
    audio_manifest = fetch_json_file("metadata/audio_manifest.json", repo_id=repo_id, cache_dir=cdir)

    trials_df = meta["trials"]
    trials_df = trials_df[trials_df["kind"] == "main"].copy()
    if trial_ids is not None:
        tset = set(trial_ids)
        trials_df = trials_df[trials_df["trial_id"].isin(tset)].copy()

    subj_list = subjects or [f"S{i:02d}" for i in range(1, 17)]
    audio_env_mem: dict[str, list[np.ndarray]] = {}

    all_eeg: list[np.ndarray] = []
    all_audio: list[list[np.ndarray]] = [[] for _ in range(N_SPEAKERS)]
    all_att_idxs: list[np.ndarray] = []
    all_trial_ids: list[np.ndarray] = []
    trial_meta: list[dict[str, Any]] = []
    tid_ctr = 0

    for sid in subj_list:
        s_int = int(sid.lstrip("S"))
        for _, row in trials_df.iterrows():
            tid = str(row["trial_id"])
            att_spk = int(row["attended_speaker"])
            eeg_proc, envs = _load_or_compute_subset_trial_64hz(
                sid=sid,
                tid=tid,
                montage_key=montage_key,
                montage=selected_channels,
                ref_mode=ref_mode,
                audio_layout=meta["audio_layout"],
                audio_manifest=audio_manifest,
                repo_id=repo_id,
                cache_dir=cdir,
                audio_env_mem=audio_env_mem,
            )
            # Filter complete trial BEFORE windowing.
            bands_tcb = decompose_trial_multiband_sos(eeg_proc, fs=64.0)
            t_len, n_ch, n_bands = bands_tcb.shape
            eeg_packed = np.concatenate(
                [eeg_proc.astype(np.float32), bands_tcb.reshape(t_len, n_ch * n_bands)],
                axis=1,
            )
            w = window_trial_arrays(
                eeg_packed, envs, att_spk, window_sec=window_sec, hop_sec=hop_sec
            )
            if w is None:
                continue

            n_win = w["n_windows"]
            all_eeg.append(w["eeg"])
            for k in range(N_SPEAKERS):
                all_audio[k].append(w["audio"][k])
            all_att_idxs.append(w["att_idxs"])
            all_trial_ids.append(np.full(n_win, tid_ctr, dtype=np.int64))
            trial_meta.append({
                "trial_id": tid_ctr,
                "att_idx": att_spk - 1,
                "subject": s_int,
                "tid": tid,
            })
            tid_ctr += 1
        logger.info("Loaded %s [%s+E7] (%d trials cumulative)", sid, montage_key, tid_ctr)

    return {
        "eeg": np.concatenate(all_eeg, axis=0),
        "video": None,
        "gaze": None,
        "imu": None,
        "audio": [np.concatenate(all_audio[k], axis=0) for k in range(N_SPEAKERS)],
        "att_idxs": np.concatenate(all_att_idxs, axis=0),
        "trial_ids": np.concatenate(all_trial_ids, axis=0),
        "trial_meta_ids": np.array([m["trial_id"] for m in trial_meta], dtype=np.int64),
        "trial_meta_att_idx": np.array([m["att_idx"] for m in trial_meta], dtype=np.int64),
        "trial_meta_subject": np.array([m["subject"] for m in trial_meta], dtype=np.int64),
        "trial_meta_tid": np.array([m["tid"] for m in trial_meta], dtype=object),
        "selected_channels": selected_channels,
        "montage": montage_key,
    }


def _train_one_epoch(
    model: E7E8ResidualAADModel,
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
def _eval_acc(
    model: torch.nn.Module,
    sp_gpu: Any,
    raw_only_6ch: bool = False,
    batch_size: int = 256,
) -> float:
    model.eval()
    correct, total = 0, 0
    for eeg, _, _, _, audio, label, spk_of_slot, _, _ in sp_gpu.iter_eval_batches(batch_size):
        eeg_in = eeg[:, :, :6] if raw_only_6ch else eeg
        out = model(eeg=eeg_in, audio=audio, spk_of_slot=spk_of_slot)
        preds = out["logits"].argmax(dim=1)
        correct += int((preds == label).sum().item())
        total += int(label.numel())
    return correct / max(total, 1)


def run_e7_e8_experiment(args: argparse.Namespace) -> dict[str, Any]:
    t_start = time.time()
    set_seed(args.seed)
    exp_cfg = EXP_CONFIGS[args.exp]
    use_e7 = exp_cfg["use_e7"]
    use_e8 = exp_cfg["use_e8"]

    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    cdir = get_default_cache_dir(args.cache_dir)
    h12 = _load_h12()
    selected_channels = resolve_montage_channels(args.montage)
    subjects = args.subjects.split(",") if args.subjects else None

    if use_e7:
        data = build_e7_multiband_dataset(
            montage=args.montage,
            ref_mode=args.ref_mode,
            subjects=subjects,
            window_sec=args.window_sec,
            hop_sec=args.hop_sec,
            cache_dir=cdir,
        )
    else:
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
        f"e7_e8_{args.exp}_{args.backbone_mode}_{args.montage}_{args.ref_mode}_"
        f"{args.split_mode}_w{args.window_sec:g}_h{args.hop_sec:g}_s{args.seed}_{ts}"
    )
    out_root = Path(args.out_dir) if args.out_dir else (REPO_ROOT / "outputs")
    run_dir = out_root / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    logger.info(
        "Starting %s | exp=%s | ref_mode=%s | mode=%s | probe=%.4f | base_dir=%s | device=%s",
        run_id, args.exp, args.ref_mode, args.backbone_mode, probe["accuracy"], args.base_dir, device,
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
        model = E7E8ResidualAADModel(
            use_e7=use_e7,
            use_e8=use_e8,
            n_eeg_ch=len(selected_channels),
            band_width=args.band_width,
            graph_node_dim=args.graph_node_dim,
            graph_heads=args.graph_heads,
            dropout=args.dropout,
            ch_names=selected_channels,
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
            eq_metrics = verify_initial_equivalence(
                model,
                base_model,
                vl_gpu.eeg[:n_eq],
                [vl_gpu.eval_cands[:n_eq, k] for k in range(vl_gpu.K)],
                spk_of_slot=vl_gpu.eval_perm[:n_eq],
                atol=1e-6,
            )
            base_test_acc = _eval_acc(base_model, te_gpu, raw_only_6ch=True)

        model.set_training_mode(args.backbone_mode)
        opt = torch.optim.AdamW(
            model.get_optimizer_param_groups(
                backbone_lr=args.backbone_lr,
                residual_lr=args.residual_lr,
                weight_decay=args.weight_decay,
            )
        )
        sch = torch.optim.lr_scheduler.ReduceLROnPlateau(
            opt, mode="max", factor=0.5, patience=5, min_lr=1e-6
        )

        ckpt_out = run_dir / f"fold_{fold_num:02d}.pt"
        best_contrib, bad = -9e9, 0
        for epoch in range(1, args.epochs + 1):
            tr_loss = _train_one_epoch(model, tr_gpu, sampler, opt)
            val_contrib = h12._fast_val_contribution(model, vl_gpu, n_shuffle=3, seed=7)
            sch.step(val_contrib)
            if val_contrib > best_contrib:
                best_contrib = val_contrib
                torch.save(model.state_dict(), ckpt_out)
                bad = 0
            else:
                bad += 1
            if epoch == 1 or epoch % 5 == 0 or bad == 0:
                gs = float(model.gamma_s.item()) if model.gamma_s is not None else 0.0
                gg = float(model.gamma_g.item()) if model.gamma_g is not None else 0.0
                logger.info(
                    "fold=%02d ep=%02d | tr_loss=%.4f | val_contrib=%+.4f | gamma_s=%+.4f | gamma_g=%+.4f",
                    fold_num, epoch, tr_loss, val_contrib, gs, gg,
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
        res["best_val_contribution"] = float(best_contrib)
        res["base_test_acc"] = base_test_acc
        res["paired_vs_base"] = (
            float(res["accuracy"] - base_test_acc) if base_test_acc is not None else None
        )
        fold_results[fold_num] = res

        band_weights_dict = {}
        if model.spectral_branch is not None:
            w = model.spectral_branch.band_weights().detach().cpu().tolist()
            band_weights_dict = {name: float(val) for name, val in zip(E7_BAND_NAMES, w)}

        csv_rows.append({
            "fold": fold_num,
            "accuracy": res["accuracy"],
            "base_test_acc": base_test_acc,
            "paired_vs_base": res["paired_vs_base"],
            "macro_f1": res["classification_metrics"]["macro_f1"],
            "null_mean": res["null_mean"],
            "null_trial": res.get("null_trial", float("nan")),
            "contribution": res["contribution"],
            "zeros_accuracy": res["zeros_accuracy"],
            "flip_rate": res["flip_rate"],
            "collapse": res["collapse"],
            "gamma_s": float(model.gamma_s.item()) if model.gamma_s is not None else None,
            "gamma_g": float(model.gamma_g.item()) if model.gamma_g is not None else None,
            "band_weights": json.dumps(band_weights_dict),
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
        "exp": args.exp,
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

    with open(run_dir / "e7_e8_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    logger.info(
        "DONE %s | acc=%.4f +/- %.4f | contrib=%+.4f | mean_paired_vs_base=%s | out=%s",
        args.exp,
        agg["accuracy"]["mean"],
        agg["accuracy"]["std"],
        agg["contribution"]["mean"],
        f"{summary['mean_paired_vs_base']:+.4f}" if summary["mean_paired_vs_base"] is not None else "n/a",
        run_dir,
    )
    return summary


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run E7/E8 residual experiments on Ref-B/E0")
    p.add_argument("--exp", required=True, choices=list(EXP_CONFIGS.keys()))
    p.add_argument("--base-dir", default=None, help="Directory with Ref-B or E0 fold_XX.pt checkpoints")
    p.add_argument("--montage", default="temporal_6ch_fc_cp")
    p.add_argument("--ref-mode", default="good_subset_car")
    p.add_argument("--backbone-mode", default="finetune", choices=["frozen_backbone", "finetune"])
    p.add_argument("--split-mode", default="within", choices=["within", "loso"])
    p.add_argument("--window-sec", type=float, default=10.0)
    p.add_argument("--hop-sec", type=float, default=5.0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--patience", type=int, default=12)
    p.add_argument("--backbone-lr", type=float, default=3e-4)
    p.add_argument("--residual-lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--band-width", type=int, default=6)
    p.add_argument("--graph-node-dim", type=int, default=8)
    p.add_argument("--graph-heads", type=int, default=2)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--folds", type=int, nargs="+", default=None)
    p.add_argument("--subjects", default=None, help="Optional comma-separated subjects for smoke test")
    p.add_argument("--cache-dir", default=None)
    p.add_argument("--out-dir", default=None)
    p.add_argument("--cpu", action="store_true")
    return p.parse_args(argv)


if __name__ == "__main__":
    run_e7_e8_experiment(parse_args())
