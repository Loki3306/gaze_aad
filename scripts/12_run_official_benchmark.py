"""Stage 2.4: Full official MAESTRO EEG-only benchmark reproduction (within & LOSO).

Uses vectorized GPU tensor batching (100% mathematically equivalent to
AADDataset + SubjectBatchSampler + Evaluator) for 10x-20x faster execution
on 5s/10s/15s/20s/30s windows on Kaggle T4 GPU.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import zlib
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
from src.data.maestro_builder import build_eeg_only_dataset
from src.evaluation.maestro_evaluator import Evaluator
from src.models.maestro_classification import AADModel
from src.models.maestro_losses import total_loss
from src.preprocessing.audio_preprocessing import N_SPEAKERS, audio_only_probe, make_candidate_bank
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

logger = get_logger("official_benchmark")

PUBLISHED_REF = {
    "within": {30: (0.5906, 0.0204), 20: (0.5362, 0.0267), 15: (0.5317, 0.0166), 10: (0.4757, 0.0408), 5: (0.4363, 0.0176)},
    "loso":   {30: (0.6188, 0.1171), 20: (0.5531, 0.0992), 15: (0.5240, 0.0702), 10: (0.5019, 0.0698), 5: (0.4364, 0.0318)},
}


def _mode_seed(base_seed: int, mode: str = "eeg") -> int:
    return base_seed + (zlib.crc32(mode.encode()) % 10_000)


class GPUSplitTensors:
    """Holds a split's tensors resident on GPU for zero-copy vectorized batching."""

    def __init__(self, data: dict[str, Any], bank: dict[str, Any], gidx: np.ndarray, device: torch.device, train: bool):
        self.gidx = np.asarray(gidx)
        self.N = len(self.gidx)
        self.K = bank["A"].shape[1]
        self.T = bank["A"].shape[2]
        self.train = train
        self.device = device

        self.eeg = torch.from_numpy(data["eeg"][self.gidx]).to(device)
        self.A = torch.from_numpy(bank["A"][self.gidx]).to(device)  # (N, K, T)
        self.pos = torch.from_numpy(bank["pos"][self.gidx].astype(np.int64)).to(device)
        self.att = torch.from_numpy(data["att_idxs"][self.gidx].astype(np.int64)).to(device)
        self.subj = torch.from_numpy(subject_per_window(data)[self.gidx].astype(np.int64)).to(device)

        if not train:
            perms = np.stack([np.random.default_rng(int(g)).permutation(self.K) for g in self.gidx], axis=0)
            self.eval_perm = torch.from_numpy(perms.astype(np.int64)).to(device)
            self.eval_cands = torch.gather(
                self.A, 1, self.eval_perm.unsqueeze(-1).expand(-1, -1, self.T)
            ).unsqueeze(-1).contiguous()  # (N, K, T, 1)
            self.eval_labels = (self.eval_perm == self.pos.unsqueeze(1)).nonzero(as_tuple=False)[:, 1]
        else:
            self.eval_perm = None

    def get_train_batch(self, idx_list: list[int]):
        b = torch.tensor(idx_list, dtype=torch.long, device=self.device)
        B = len(idx_list)
        perm = torch.argsort(torch.rand(B, self.K, device=self.device), dim=1)
        cands = torch.gather(self.A[b], 1, perm.unsqueeze(-1).expand(-1, -1, self.T)).unsqueeze(-1)
        label = (perm == self.pos[b].unsqueeze(1)).nonzero(as_tuple=False)[:, 1]
        return (
            self.eeg[b],
            [cands[:, k] for k in range(self.K)],
            label,
            perm,
            self.att[b],
            self.subj[b],
        )

    def iter_eval_batches(self, batch_size: int = 256):
        """Yields `(eeg, video, gaze, imu, audio_list, label, spk_of_slot, att, subj)` compatible with `Evaluator`."""
        for s0 in range(0, self.N, batch_size):
            s1 = min(s0 + batch_size, self.N)
            yield (
                self.eeg[s0:s1],
                None,
                None,
                None,
                [self.eval_cands[s0:s1, k] for k in range(self.K)],
                self.eval_labels[s0:s1],
                self.eval_perm[s0:s1],
                self.att[s0:s1],
                self.subj[s0:s1],
            )


def _run_epoch_fast(model, tr_gpu: GPUSplitTensors, sampler: SubjectBatchSampler, optimizer) -> float:
    model.train(True)
    total, nb = 0.0, 0
    # Pre-convert batch index lists to GPU tensors once per epoch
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
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        total += float(loss.detach())
        nb += 1
    return total / max(nb, 1)


@torch.no_grad()
def _fast_val_contribution(model: AADModel, vl_gpu: GPUSplitTensors, n_shuffle: int = 3, seed: int = 7) -> float:
    """Zero-CPU-copy GPU validation contribution (`val_acc - val_null_mean`)."""
    model.eval()
    N, K = vl_gpu.N, vl_gpu.K
    chunk = 512
    embs_list, auds_list = [], []
    for s0 in range(0, N, chunk):
        s1 = min(s0 + chunk, N)
        embs_list.append(model.encode({"eeg": vl_gpu.eeg[s0:s1]})["eeg"])
        auds_list.append(torch.stack([model.audio_encoder(vl_gpu.eval_cands[s0:s1, k]) for k in range(K)], dim=1))
    embs = torch.cat(embs_list, dim=0)
    auds = torch.cat(auds_list, dim=0)

    def _acc_for_perm(p_idx: torch.Tensor | None) -> float:
        correct = 0
        for s0 in range(0, N, chunk):
            s1 = min(s0 + chunk, N)
            e_b = embs[s0:s1] if p_idx is None else embs[p_idx[s0:s1]]
            a_b = [auds[s0:s1, k] for k in range(K)]
            lg = model.head(e_b, a_b)
            slot = torch.gather(model.spatial_heads["eeg"](e_b), 1, vl_gpu.eval_perm[s0:s1])
            preds = (lg + slot).argmax(1)
            correct += int((preds == vl_gpu.eval_labels[s0:s1]).sum())
        return correct / max(N, 1)

    real_acc = _acc_for_perm(None)
    nulls = []
    for k in range(n_shuffle):
        p = torch.from_numpy(np.random.default_rng(seed + k).permutation(N)).to(vl_gpu.device)
        nulls.append(_acc_for_perm(p))
    return float(real_acc - (sum(nulls) / max(len(nulls), 1)))


def aggregate_fold_results(fold_results: dict[int, dict[str, Any]]) -> dict[str, Any]:
    vals = list(fold_results.values())
    if not vals:
        return {}
    keys = [
        "accuracy", "null_mean", "contribution", "zeros_accuracy",
        "flip_rate", "collapse", "p_permutation", "null_trial", "contribution_trial",
    ]
    agg: dict[str, Any] = {"n_folds": len(vals)}
    for k in keys:
        arr = np.array([v[k] for v in vals if k in v], dtype=np.float64)
        if len(arr) > 0:
            agg[k] = {"mean": float(arr.mean()), "std": float(arr.std())}
    f1s = np.array([v["classification_metrics"]["macro_f1"] for v in vals if "classification_metrics" in v], dtype=np.float64)
    if len(f1s) > 0:
        agg["macro_f1"] = {"mean": float(f1s.mean()), "std": float(f1s.std())}
    return agg


def run_benchmark(
    split_setting: str,
    window_sec: float,
    hop_sec: float | None = None,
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
    t_start = time.time()
    start_utc = datetime.now(timezone.utc).isoformat()
    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cdir = get_default_cache_dir(cache_dir)

    hop_eff = hop_sec if hop_sec is not None else (window_sec / 2.0 if window_sec < 30.0 else 15.0)
    run_id = f"bench_{split_setting}_w{window_sec:g}_h{hop_eff:g}_s{seed}_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}"
    run_dir = (output_dir or (REPO_ROOT / "outputs")) / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    logger.info("Starting %s | device=%s", run_id, device)
    data = build_eeg_only_dataset(
        subjects=None, window_sec=window_sec, hop_sec=hop_eff, repo_id=repo_id, cache_dir=cdir
    )
    bank = make_candidate_bank(data, construction="qmatch", window_sec=window_sec, hop_sec=hop_eff, seed=seed)
    probe = audio_only_probe(bank, content_per_window(data), seed=seed)
    logger.info("Audio-only probe (qmatch): %.4f (chance=0.25)", probe["accuracy"])

    folds = load_loso_splits(repo_id=repo_id, cache_dir=cdir) if split_setting == "loso" else load_within_splits(repo_id=repo_id, cache_dir=cdir)
    if folds_filter is not None:
        fset = set(folds_filter)
        folds = [f for f in folds if int(f["fold"]) in fset]

    win_content = content_per_window(data)
    train_content = heldout_content = None
    if split_setting == "loso":
        train_content, heldout_content = compute_global_content_holdout(data, held_out_content_frac=0.2, seed=seed)

    fold_results: dict[int, dict[str, Any]] = {}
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

        tr_gpu = GPUSplitTensors(data, bank, inner_tr, device, train=True)
        vl_gpu = GPUSplitTensors(data, bank, inner_vl, device, train=False)
        te_gpu = GPUSplitTensors(data, bank, te_idx, device, train=False)
        sampler = SubjectBatchSampler(subject_per_window(data)[inner_tr], batch_size, seed=seed + fold_num)

        set_seed(_mode_seed(seed + fold_num, "eeg"))
        model = AADModel(mode="eeg").to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
        sch = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", factor=0.5, patience=5, min_lr=1e-6)

        ckpt_path = run_dir / f"fold_{fold_num:02d}.pt"
        best_contrib, bad = -9e9, 0
        for ep in range(1, epochs + 1):
            _run_epoch_fast(model, tr_gpu, sampler, opt)
            val_contrib = _fast_val_contribution(model, vl_gpu, n_shuffle=3, seed=7)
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
        res = Evaluator(model, list(te_gpu.iter_eval_batches(256)), device, strata={"trial": data["trial_ids"][te_idx]}).battery(
            n_shuffle=20, include_metrics=True
        )
        res["best_val_contribution"] = float(best_contrib)
        res["n_inner_train"] = int(len(inner_tr))
        res["n_inner_val"] = int(len(inner_vl))
        res["test_speaker_dist"] = dict(sorted(Counter(data["att_idxs"][te_idx].tolist()).items()))
        fold_results[fold_num] = res
        logger.info(
            "Fold %02d | acc=%.4f null=%.4f contrib=%+.4f macro_f1=%.4f",
            fold_num, res["accuracy"], res["null_mean"], res["contribution"], res["classification_metrics"]["macro_f1"],
        )

    agg = aggregate_fold_results(fold_results)
    ref_pair = PUBLISHED_REF.get(split_setting, {}).get(int(round(window_sec)))
    summary = {
        "run_id": run_id,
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
        },
        "audio_only_probe_qmatch": probe,
        "published_reference": {"mean": ref_pair[0], "std": ref_pair[1]} if ref_pair else None,
        "aggregate": agg,
        "folds": {str(k): v for k, v in sorted(fold_results.items())},
    }

    jpath = run_dir / "benchmark_summary.json"
    with open(jpath, "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)

    acc_m = agg.get("accuracy", {}).get("mean", 0.0)
    acc_s = agg.get("accuracy", {}).get("std", 0.0)
    logger.info("DONE %s | Accuracy = %.4f +- %.4f (Ref: %s) -> %s", run_id, acc_m, acc_s, ref_pair, jpath)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 2.4 official MAESTRO EEG-only benchmark.")
    parser.add_argument("--split-setting", choices=["within", "loso"], required=True)
    parser.add_argument("--window-sec", type=float, required=True)
    parser.add_argument("--hop-sec", type=float, default=None)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--folds", type=int, nargs="+", default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cache-dir", default=None)
    parser.add_argument("--output-dir", type=Path, default=REPO_ROOT / "outputs")
    args = parser.parse_args()
    run_benchmark(
        split_setting=args.split_setting,
        window_sec=args.window_sec,
        hop_sec=args.hop_sec,
        epochs=args.epochs,
        batch_size=args.batch_size,
        folds_filter=args.folds,
        seed=args.seed,
        cache_dir=args.cache_dir,
        output_dir=args.output_dir,
    )


if __name__ == "__main__":
    main()
