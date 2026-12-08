"""Run E7 (Multiband EEG Residual) and E8 (6-Node GAT Residual) on Ref-B / E0.

Supports separate controlled evaluations:
  - Ref-B + E7       (--exp E7)
  - Ref-B + E8       (--exp E8)
  - Ref-B + E7 + E8  (--exp E7_E8)
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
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
from src.models.e7_e8_residual_model import (
    E7E8ResidualAADModel,
    verify_initial_equivalence,
)
from src.models.maestro_classification import AADModel
from src.models.maestro_losses import total_loss
from src.models.multiband_eeg_residual import E7_BAND_NAMES, decompose_trial_multiband_sos
from src.preprocessing.audio_preprocessing import N_SPEAKERS
from src.preprocessing.montage import resolve_montage_channels
from src.preprocessing.windowing import (
    carve_inner_val_content,
    get_official_split_windows,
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


class GPUSplitTensors:
    """Slice of dataset tensors resident on the target compute device."""

    def __init__(
        self,
        data: dict[str, Any],
        indices: np.ndarray,
        device: torch.device,
        eval_batch_size: int = 128,
    ) -> None:
        idx = np.asarray(indices, dtype=np.int64)
        self.eeg = torch.from_numpy(data["eeg"][idx]).to(device=device, dtype=torch.float32)
        self.audio = [
            torch.from_numpy(data["audio"][k][idx]).to(device=device, dtype=torch.float32)
            for k in range(N_SPEAKERS)
        ]
        self.labels = torch.from_numpy(data["labels"][idx]).to(device=device, dtype=torch.long)
        self.subjects = torch.from_numpy(data["subjects"][idx]).to(device=device, dtype=torch.long)
        self.spk_of_slot = torch.from_numpy(data["spk_of_slot"][idx]).to(device=device, dtype=torch.long)
        self.att_speakers = torch.gather(
            self.spk_of_slot, 1, self.labels.unsqueeze(1)
        ).squeeze(1)
        self.trial_ids = torch.from_numpy(data["trial_ids"][idx]).to(device=device, dtype=torch.long)
        self.n = int(len(idx))
        self.eval_batch_size = int(eval_batch_size)

    def __iter__(self):
        for s in range(0, self.n, self.eval_batch_size):
            e = min(s + self.eval_batch_size, self.n)
            yield (
                self.eeg[s:e],
                None,
                None,
                None,
                [a[s:e] for a in self.audio],
                self.labels[s:e],
                self.spk_of_slot[s:e],
                self.att_speakers[s:e],
                self.subjects[s:e],
            )


def build_e7_multiband_dataset(
    montage_key: str = "temporal_6ch_fc_cp",
    ref_mode: str = "good_subset_car",
    subjects: list[str] | None = None,
    trial_ids: list[str] | None = None,
    window_sec: float = 10.0,
    hop_sec: float = 5.0,
    repo_id: str = DEFAULT_REPO_ID,
    cache_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Build dataset with trial-level SOS multiband features computed BEFORE windowing."""
    cdir = get_default_cache_dir(str(cache_dir) if cache_dir else None)
    meta = load_metadata_bundle(repo_id=repo_id, cache_dir=cdir)
    audio_manifest = fetch_json_file("metadata/audio_manifest.json", repo_id=repo_id, cache_dir=cdir)
    audio_layout = meta["audio_layout"]
    montage = resolve_montage_channels(montage_key)

    trials_df = meta["trials"]
    trials_df = trials_df[trials_df["kind"] == "main"].copy()
    if trial_ids is not None:
        tset = set(trial_ids)
        trials_df = trials_df[trials_df["trial_id"].isin(tset)].copy()

    subj_list = subjects or [f"S{i:02d}" for i in range(1, 17)]
    audio_env_mem: dict[str, list[np.ndarray]] = {}

    all_eeg: list[np.ndarray] = []
    all_audio: list[list[np.ndarray]] = [[] for _ in range(N_SPEAKERS)]
    all_labels: list[np.ndarray] = []
    all_subjects: list[np.ndarray] = []
    all_trial_ids: list[np.ndarray] = []
    all_spk_slot: list[np.ndarray] = []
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
                montage=montage,
                ref_mode=ref_mode,
                audio_layout=audio_layout,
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
                eeg_packed,
                envs,
                attended_speaker=att_spk,
                window_sec=window_sec,
                hop_sec=hop_sec,
                target_fs=64,
            )
            nw = int(w["n_windows"])
            if nw == 0:
                continue
            all_eeg.append(w["eeg"])
            for k in range(N_SPEAKERS):
                all_audio[k].append(w["audio"][k])
            all_labels.append(w["att_idxs"])
            all_subjects.append(np.full(nw, s_int - 1, dtype=np.int64))
            all_trial_ids.append(np.full(nw, tid_ctr, dtype=np.int64))
            all_spk_slot.append(
                np.tile(np.arange(N_SPEAKERS, dtype=np.int64), (nw, 1))
            )
            trial_meta.append(
                {
                    "trial_idx": tid_ctr,
                    "subject_id": sid,
                    "trial_id": tid,
                    "attended_speaker": att_spk,
                    "n_windows": nw,
                }
            )
            tid_ctr += 1

    return {
        "eeg": np.concatenate(all_eeg, axis=0),
        "audio": [np.concatenate(all_audio[k], axis=0) for k in range(N_SPEAKERS)],
        "labels": np.concatenate(all_labels, axis=0),
        "subjects": np.concatenate(all_subjects, axis=0),
        "trial_ids": np.concatenate(all_trial_ids, axis=0),
        "spk_of_slot": np.concatenate(all_spk_slot, axis=0),
        "ch_names": list(montage),
        "trial_meta": trial_meta,
        "window_sec": float(window_sec),
        "hop_sec": float(hop_sec),
        "target_fs": 64,
        "montage_key": montage_key,
        "ref_mode": ref_mode,
    }


def _train_one_epoch(
    model: E7E8ResidualAADModel,
    tr_t: GPUSplitTensors,
    optimizer: torch.optim.Optimizer,
    batch_size: int,
    rng: np.random.Generator,
) -> float:
    model.train()
    perm = torch.from_numpy(rng.permutation(tr_t.n)).to(tr_t.eeg.device)
    total_loss_val = 0.0
    n_batches = 0
    for start in range(0, tr_t.n, batch_size):
        b_idx = perm[start : start + batch_size]
        if b_idx.numel() < 2:
            continue
        optimizer.zero_grad(set_to_none=True)
        eeg_b = tr_t.eeg[b_idx]
        aud_b = [a[b_idx] for a in tr_t.audio]
        lbl_b = tr_t.labels[b_idx]
        sub_b = tr_t.subjects[b_idx]
        spk_slot_b = tr_t.spk_of_slot[b_idx]
        spk_lbl = torch.gather(spk_slot_b, 1, lbl_b.unsqueeze(1)).squeeze(1)

        out = model(eeg=eeg_b, audio=aud_b, spk_of_slot=spk_slot_b)
        loss, _ = total_loss(out, lbl_b, sub_b, head=model.head, cfg=None, spk_label=spk_lbl)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
        optimizer.step()

        total_loss_val += float(loss.item())
        n_batches += 1
    return total_loss_val / max(1, n_batches)


@torch.no_grad()
def _eval_split(
    model: torch.nn.Module,
    sp_t: GPUSplitTensors,
    batch_size: int = 128,
    raw_only_6ch: bool = False,
) -> tuple[float, float]:
    model.eval()
    correct = 0
    total_loss_val = 0.0
    n_batches = 0
    for start in range(0, sp_t.n, batch_size):
        end = min(start + batch_size, sp_t.n)
        eeg_b = sp_t.eeg[start:end, :, :6] if raw_only_6ch else sp_t.eeg[start:end]
        aud_b = [a[start:end] for a in sp_t.audio]
        lbl_b = sp_t.labels[start:end]
        sub_b = sp_t.subjects[start:end]
        spk_slot_b = sp_t.spk_of_slot[start:end]
        spk_lbl = torch.gather(spk_slot_b, 1, lbl_b.unsqueeze(1)).squeeze(1)

        out = model(eeg=eeg_b, audio=aud_b, spk_of_slot=spk_slot_b)
        loss, _ = total_loss(out, lbl_b, sub_b, head=model.head, cfg=None, spk_label=spk_lbl)
        preds = out["couple_logits"].argmax(dim=-1)
        correct += int((preds == lbl_b).sum().item())
        total_loss_val += float(loss.item())
        n_batches += 1
    return correct / max(1, sp_t.n), total_loss_val / max(1, n_batches)


def run_e7_e8_experiment(args: argparse.Namespace) -> dict[str, Any]:
    set_seed(args.seed)
    exp_cfg = EXP_CONFIGS[args.exp]
    use_e7 = exp_cfg["use_e7"]
    use_e8 = exp_cfg["use_e8"]

    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    subjects = args.subjects.split(",") if args.subjects else None

    if use_e7:
        data = build_e7_multiband_dataset(
            montage_key=args.montage,
            ref_mode=args.ref_mode,
            subjects=subjects,
            window_sec=args.window_sec,
            hop_sec=args.hop_sec,
            cache_dir=args.cache_dir,
        )
    else:
        data = build_eeg_subset_dataset(
            montage_key=args.montage,
            ref_mode=args.ref_mode,
            subjects=subjects,
            window_sec=args.window_sec,
            hop_sec=args.hop_sec,
            cache_dir=args.cache_dir,
        )

    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_name = (
        f"e7_e8_{args.exp}_{args.backbone_mode}_{args.montage}_{args.ref_mode}_"
        f"{args.split_mode}_w{int(args.window_sec)}_h{int(args.hop_sec)}_s{args.seed}_{ts}"
    )
    out_root = Path(args.out_dir) if args.out_dir else (REPO_ROOT.parent / "gaze_aad_outputs")
    run_dir = out_root / run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    logger.info(
        f"Starting {run_name} | exp={args.exp} | ref_mode={args.ref_mode} | "
        f"mode={args.backbone_mode} | base_dir={args.base_dir} | device={device}"
    )

    fold_rows: list[dict[str, Any]] = []
    rng = np.random.default_rng(args.seed)
    base_dir = Path(args.base_dir) if args.base_dir else None

    for fold_idx in range(args.n_folds):
        tr_idx, te_idx = get_official_split_windows(
            data, fold_idx=fold_idx, mode=args.split_mode
        )
        tr_inner, val_inner = carve_inner_val_content(
            data, tr_idx, val_frac=0.15, seed=args.seed + fold_idx
        )
        tr_t = GPUSplitTensors(data, tr_inner, device)
        val_t = GPUSplitTensors(data, val_inner, device)
        te_t = GPUSplitTensors(data, te_idx, device)

        model = E7E8ResidualAADModel(
            use_e7=use_e7,
            use_e8=use_e8,
            n_eeg_ch=6,
            band_width=args.band_width,
            graph_node_dim=args.graph_node_dim,
            graph_heads=args.graph_heads,
            dropout=args.dropout,
            ch_names=data["ch_names"],
        ).to(device)

        base_test_acc = None
        eq_metrics: dict[str, float] | None = None
        if base_dir is not None:
            ckpt_path = base_dir / f"fold_{fold_idx:02d}.pt"
            if not ckpt_path.exists():
                raise FileNotFoundError(f"Missing base checkpoint: {ckpt_path}")
            model.load_base_checkpoint(ckpt_path, map_location=device)
            base_model = AADModel(mode="eeg", n_eeg_ch=6).to(device)
            base_model.load_state_dict(torch.load(ckpt_path, map_location=device), strict=True)
            eq_metrics = verify_initial_equivalence(
                model,
                base_model,
                val_t.eeg[: min(16, val_t.n)],
                [a[: min(16, val_t.n)] for a in val_t.audio],
                spk_of_slot=val_t.spk_of_slot[: min(16, val_t.n)],
                atol=1e-6,
            )
            base_test_acc, _ = _eval_split(base_model, te_t, raw_only_6ch=True)

        model.set_training_mode(args.backbone_mode)
        optimizer = torch.optim.AdamW(
            model.get_optimizer_param_groups(
                backbone_lr=args.backbone_lr,
                residual_lr=args.residual_lr,
                weight_decay=args.weight_decay,
            )
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

        best_val_acc = -1.0
        best_val_loss = float("inf")
        patience_ctr = 0
        ckpt_out = run_dir / f"fold_{fold_idx:02d}.pt"

        for epoch in range(1, args.epochs + 1):
            tr_loss = _train_one_epoch(model, tr_t, optimizer, args.batch_size, rng)
            val_acc, val_loss = _eval_split(model, val_t)
            scheduler.step()

            improved = (val_acc > best_val_acc) or (
                abs(val_acc - best_val_acc) < 1e-9 and val_loss < best_val_loss
            )
            if improved:
                best_val_acc = val_acc
                best_val_loss = val_loss
                patience_ctr = 0
                torch.save(model.state_dict(), ckpt_out)
            else:
                patience_ctr += 1

            if epoch == 1 or epoch % 5 == 0 or patience_ctr == 0:
                gs = float(model.gamma_s.item()) if model.gamma_s is not None else 0.0
                gg = float(model.gamma_g.item()) if model.gamma_g is not None else 0.0
                logger.info(
                    f"fold={fold_idx} ep={epoch:02d} | tr_loss={tr_loss:.4f} | "
                    f"val_acc={val_acc:.4f} | gamma_s={gs:+.4f} | gamma_g={gg:+.4f}"
                )
            if patience_ctr >= args.patience:
                break

        model.load_state_dict(torch.load(ckpt_out, map_location=device), strict=True)
        ev = Evaluator(model, te_t, device).battery(n_shuffle=20, include_metrics=True)
        acc = float(ev["accuracy"])
        null_mean = float(ev["null_mean"])
        zeros_acc = float(ev["zeros_accuracy"])
        contrib = acc - null_mean
        paired_delta = (acc - base_test_acc) if base_test_acc is not None else None

        band_weights_dict = {}
        if model.spectral_branch is not None:
            w = model.spectral_branch.band_weights().detach().cpu().tolist()
            band_weights_dict = {name: float(val) for name, val in zip(E7_BAND_NAMES, w)}

        row = {
            "fold": fold_idx,
            "test_acc": acc,
            "base_test_acc": base_test_acc,
            "paired_vs_base": paired_delta,
            "best_val_acc": float(best_val_acc),
            "null_mean": null_mean,
            "zeros_acc": zeros_acc,
            "contrib": contrib,
            "gamma_s": float(model.gamma_s.item()) if model.gamma_s is not None else None,
            "gamma_g": float(model.gamma_g.item()) if model.gamma_g is not None else None,
            "band_weights": json.dumps(band_weights_dict),
            "eq_brain_diff": eq_metrics["brain_max_diff"] if eq_metrics else None,
            "eq_couple_diff": eq_metrics["couple_max_diff"] if eq_metrics else None,
        }
        fold_rows.append(row)
        logger.info(
            f"[Fold {fold_idx}] acc={acc:.4f} | base={base_test_acc} | "
            f"delta={paired_delta} | null={null_mean:.4f} | contrib={contrib:+.4f}"
        )

    accs = [r["test_acc"] for r in fold_rows]
    contribs = [r["contrib"] for r in fold_rows]
    deltas = [r["paired_vs_base"] for r in fold_rows if r["paired_vs_base"] is not None]
    summary = {
        "exp": args.exp,
        "backbone_mode": args.backbone_mode,
        "montage": args.montage,
        "ref_mode": args.ref_mode,
        "split_mode": args.split_mode,
        "base_dir": str(base_dir) if base_dir else None,
        "mean_acc": float(np.mean(accs)),
        "std_acc": float(np.std(accs)),
        "mean_contrib": float(np.mean(contribs)),
        "mean_paired_vs_base": float(np.mean(deltas)) if deltas else None,
        "folds": fold_rows,
        "env": collect_environment_metadata(str(REPO_ROOT)),
    }

    with open(run_dir / "fold_metrics.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(fold_rows[0].keys()))
        writer.writeheader()
        writer.writerows(fold_rows)

    with open(run_dir / "e7_e8_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    logger.info(
        f"DONE {args.exp} | mean_acc={summary['mean_acc']:.4f} +/- {summary['std_acc']:.4f} | "
        f"mean_contrib={summary['mean_contrib']:+.4f} | "
        f"mean_paired_vs_base={summary['mean_paired_vs_base']}"
    )
    return summary


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run E7/E8 residual experiments on Ref-B/E0")
    p.add_argument("--exp", required=True, choices=list(EXP_CONFIGS.keys()))
    p.add_argument("--base-dir", default=None, help="Directory with Ref-B or E0 fold_XX.pt checkpoints")
    p.add_argument("--montage", default="temporal_6ch_fc_cp")
    p.add_argument("--ref-mode", default="good_subset_car")
    p.add_argument("--backbone-mode", default="finetune", choices=["frozen_backbone", "finetune"])
    p.add_argument("--split-mode", default="within", choices=["within", "cross"])
    p.add_argument("--window-sec", type=float, default=10.0)
    p.add_argument("--hop-sec", type=float, default=5.0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--epochs", type=int, default=25)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--patience", type=int, default=8)
    p.add_argument("--backbone-lr", type=float, default=3e-4)
    p.add_argument("--residual-lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--band-width", type=int, default=6)
    p.add_argument("--graph-node-dim", type=int, default=8)
    p.add_argument("--graph-heads", type=int, default=2)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--n-folds", type=int, default=5)
    p.add_argument("--subjects", default=None, help="Optional comma-separated subjects for smoke test")
    p.add_argument("--cache-dir", default=None)
    p.add_argument("--out-dir", default=None)
    p.add_argument("--cpu", action="store_true")
    return p.parse_args(argv)


if __name__ == "__main__":
    run_e7_e8_experiment(parse_args())
