"""Stage 2.2: One-fold GPU smoke test for official MAESTRO EEG-only baseline.

Reproduces `MAESTRO_ref/scripts/train_aad.py` for a single official fold
(`within` fold 0 or `loso` fold 0) with full reproducibility logging.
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
from torch.utils.data import DataLoader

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
    AADDataset,
    SubjectBatchSampler,
    carve_inner_val,
    carve_inner_val_content,
    collate_fn,
    compute_global_content_holdout,
    content_per_window,
    get_official_split_windows,
    subject_per_window,
)
from src.splits.official_split_loader import load_loso_splits, load_within_splits
from src.utils.logging import get_logger
from src.utils.reproducibility import collect_environment_metadata, set_seed

logger = get_logger("smoke_test_eeg")


def _mode_seed(base_seed: int, mode: str = "eeg") -> int:
    return base_seed + (zlib.crc32(mode.encode()) % 10_000)


def _run_epoch(model, loader, head, device, optimizer=None, train: bool = True) -> float:
    model.train(train)
    total, nb = 0.0, 0
    with torch.set_grad_enabled(train):
        for eeg, _, _, _, audio, label, spk_of_slot, att, subj in loader:
            eeg = eeg.to(device)
            audio = [a.to(device) for a in audio]
            label, att = label.to(device), att.to(device)
            spk_of_slot, subj = spk_of_slot.to(device), subj.to(device)

            out = model(eeg=eeg, audio=audio, spk_of_slot=spk_of_slot)
            loss, _ = total_loss(out, label, subj, head, spk_label=att)
            if train:
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
            total += float(loss.detach())
            nb += 1
    return total / max(nb, 1)


def run_smoke_test(
    split_setting: str = "within",
    fold_num: int = 0,
    window_sec: float = 30.0,
    hop_sec: float = 15.0,
    epochs: int = 50,
    batch_size: int = 32,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    patience: int = 12,
    max_subjects: int | None = None,
    seed: int = 42,
    repo_id: str = DEFAULT_REPO_ID,
    cache_dir: str | None = None,
    output_dir: Path | None = None,
) -> dict[str, Any]:
    t0 = time.time()
    start_utc = datetime.now(timezone.utc).isoformat()
    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cdir = get_default_cache_dir(cache_dir)
    out_dir = output_dir or (REPO_ROOT / "outputs")
    out_dir.mkdir(parents=True, exist_ok=True)

    exp_id = f"smoke_{split_setting}_f{fold_num}_w{window_sec:g}_h{hop_sec:g}_s{seed}_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}"
    subjects = [f"S{i:02d}" for i in range(1, (max_subjects or 16) + 1)]
    logger.info("Starting %s | device=%s | subjects=%d | w=%gs h=%gs", exp_id, device, len(subjects), window_sec, hop_sec)

    data = build_eeg_only_dataset(
        subjects=subjects,
        window_sec=window_sec,
        hop_sec=hop_sec,
        repo_id=repo_id,
        cache_dir=cdir,
    )
    bank = make_candidate_bank(data, construction="qmatch", window_sec=window_sec, hop_sec=hop_sec, seed=seed)
    probe = audio_only_probe(bank, content_per_window(data), seed=seed)
    logger.info("Audio-only probe (qmatch): %.4f (chance=0.25)", probe["accuracy"])

    if split_setting == "loso":
        folds = load_loso_splits(repo_id=repo_id, cache_dir=cdir)
    else:
        folds = load_within_splits(repo_id=repo_id, cache_dir=cdir)
    fold_info = [f for f in folds if int(f["fold"]) == fold_num][0]
    tr_idx, te_idx = get_official_split_windows(data, fold_info)

    if split_setting == "loso":
        win_content = content_per_window(data)
        train_content, heldout_content = compute_global_content_holdout(
            data, held_out_content_frac=0.2, seed=seed
        )
        tr_idx = tr_idx[np.isin(win_content[tr_idx], list(train_content))]
        te_idx = te_idx[np.isin(win_content[te_idx], list(heldout_content))]
        inner_tr, inner_vl = carve_inner_val(data, tr_idx, val_frac=0.2, seed=seed + fold_num)
    else:
        inner_tr, inner_vl = carve_inner_val_content(data, tr_idx, val_frac=0.2, seed=seed + fold_num)

    # Assert strict isolation
    assert len(set(inner_tr) & set(inner_vl)) == 0
    assert len(set(inner_tr) & set(te_idx)) == 0
    assert len(set(inner_vl) & set(te_idx)) == 0

    mk = lambda idx, tr: AADDataset(data, idx, bank, train=tr, n_cand=N_SPEAKERS)
    tr_loader = DataLoader(
        mk(inner_tr, True),
        batch_sampler=SubjectBatchSampler(subject_per_window(data)[inner_tr], batch_size, seed=seed + fold_num),
        collate_fn=collate_fn,
        num_workers=0,
    )
    vl_loader = DataLoader(mk(inner_vl, False), batch_size=batch_size, shuffle=False, collate_fn=collate_fn, num_workers=0)
    te_loader = DataLoader(mk(te_idx, False), batch_size=batch_size, shuffle=False, collate_fn=collate_fn, num_workers=0)

    set_seed(_mode_seed(seed + fold_num, "eeg"))
    model = AADModel(mode="eeg").to(device)
    head = model.head
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sch = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", factor=0.5, patience=5, min_lr=1e-6)

    ckpt_path = out_dir / f"{exp_id}.pt"
    best_contrib, bad = -9e9, 0
    history: list[dict[str, Any]] = []

    for ep in range(1, epochs + 1):
        tr_loss = _run_epoch(model, tr_loader, head, device, opt, train=True)
        val_b = Evaluator(model, vl_loader, device).battery(n_shuffle=3, seed=7)
        sch.step(val_b["contribution"])
        if val_b["contribution"] > best_contrib:
            best_contrib = val_b["contribution"]
            torch.save(model.state_dict(), ckpt_path)
            bad = 0
        else:
            bad += 1
        history.append({
            "epoch": ep,
            "train_loss": tr_loss,
            "val_acc": val_b["accuracy"],
            "val_null": val_b["null_mean"],
            "val_contribution": val_b["contribution"],
        })
        if ep == 1 or ep % 5 == 0:
            logger.info(
                "Ep %03d | loss=%.4f val_acc=%.4f val_null=%.4f val_contrib=%+.4f",
                ep, tr_loss, val_b["accuracy"], val_b["null_mean"], val_b["contribution"],
            )
        if bad >= patience:
            logger.info("Early stopping at epoch %d", ep)
            break

    model.load_state_dict(torch.load(ckpt_path, map_location=device))
    strata = {"trial": data["trial_ids"][te_idx]}
    test_res = Evaluator(model, te_loader, device, strata=strata).battery(n_shuffle=20, include_metrics=True)
    runtime_sec = time.time() - t0

    gpu_info = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    report = {
        "exp_id": exp_id,
        "environment": collect_environment_metadata(str(REPO_ROOT)),
        "torch_version": torch.__version__,
        "device": str(device),
        "gpu_name": gpu_info,
        "hf_revision_pinned": PINNED_REVISION,
        "start_time_utc": start_utc,
        "end_time_utc": datetime.now(timezone.utc).isoformat(),
        "runtime_sec": runtime_sec,
        "config": {
            "split_setting": split_setting,
            "fold": fold_num,
            "window_sec": window_sec,
            "hop_sec": hop_sec,
            "epochs": epochs,
            "batch_size": batch_size,
            "lr": lr,
            "weight_decay": weight_decay,
            "patience": patience,
            "n_subjects": len(subjects),
            "seed": seed,
            "checkpoint_selection": "val_contribution",
        },
        "audio_only_probe_qmatch": probe,
        "splits": {
            "n_inner_train_windows": int(len(inner_tr)),
            "n_inner_val_windows": int(len(inner_vl)),
            "n_test_windows": int(len(te_idx)),
            "test_speaker_dist": dict(sorted(Counter(data["att_idxs"][te_idx].tolist()).items())),
        },
        "best_val_contribution": float(best_contrib),
        "test_results": test_res,
        "history": history,
    }

    json_out = out_dir / f"{exp_id}.json"
    with open(json_out, "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2)
    logger.info(
        "Smoke test complete in %.1fs | test_acc=%.4f null=%.4f contrib=%+.4f macro_f1=%.4f -> %s",
        runtime_sec,
        test_res["accuracy"],
        test_res["null_mean"],
        test_res["contribution"],
        test_res["classification_metrics"]["macro_f1"],
        json_out,
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 2.2 one-fold GPU smoke test for MAESTRO EEG-only baseline.")
    parser.add_argument("--split-setting", choices=["within", "loso"], default="within")
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--window-sec", type=float, default=30.0)
    parser.add_argument("--hop-sec", type=float, default=15.0)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--max-subjects", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cache-dir", default=None)
    parser.add_argument("--output-dir", type=Path, default=REPO_ROOT / "outputs")
    args = parser.parse_args()

    run_smoke_test(
        split_setting=args.split_setting,
        fold_num=args.fold,
        window_sec=args.window_sec,
        hop_sec=args.hop_sec,
        epochs=args.epochs,
        batch_size=args.batch_size,
        max_subjects=args.max_subjects,
        seed=args.seed,
        cache_dir=args.cache_dir,
        output_dir=args.output_dir,
    )


if __name__ == "__main__":
    main()
