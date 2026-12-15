"""Fine-tune RefCAADModel purely on `couple_logits` (zero spatial_heads).

Warm-starts from Stage 3.6 H1b checkpoints (or trains from scratch) using ONLY
`forward_candidate_coupling(eeg, audio)` (`include_spatial_head=False`) with
random candidate-slot permutation on every training batch, removing any
spatial-head crutch and lifting the EEG-audio foundation above 41.44%.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import importlib
import json
import logging
import os
from pathlib import Path
import sys
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

s64 = importlib.import_module("scripts.64_extract_pure_h1b_couple_logits")
from src.models.ref_c_aad import RefCAADModel

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("finetune_pure_h1b")


def _load_warmstart(ckpt_path: Path) -> tuple[RefCAADModel, int]:
    raw = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    sd = raw
    if isinstance(sd, dict):
        for key in ("state_dict", "model_state_dict", "model"):
            if key in sd and isinstance(sd[key], dict):
                sd = sd[key]
                break
    n_seg = 1
    if isinstance(sd, dict) and "head.seg_w.weight" in sd:
        d_common = int(sd["head.w.weight"].shape[1]) if "head.w.weight" in sd else 16
        n_seg = max(1, int(sd["head.seg_w.weight"].shape[1]) // max(1, d_common))
    model = s64.build_h1b_model(n_eeg_ch=6, n_segments=n_seg, audio_n_bands=8)
    model.load_state_dict(sd, strict=False)
    return model, n_seg


def _permute_audio_batch(
    audio_b: torch.Tensor, y_b: torch.Tensor
) -> tuple[list[torch.Tensor], torch.Tensor]:
    """Randomly permute the 4 candidate audio streams per sample."""
    bsz, n_cand = audio_b.shape[0], audio_b.shape[1]
    device = audio_b.device
    perm = torch.argsort(torch.rand(bsz, n_cand, device=device), dim=1)
    inv_perm = torch.argsort(perm, dim=1)
    idx_exp = perm.view(bsz, n_cand, 1, 1).expand_as(audio_b)
    aud_p = torch.gather(audio_b, 1, idx_exp)
    y_p = inv_perm[torch.arange(bsz, device=device), y_b]
    return [aud_p[:, k] for k in range(n_cand)], y_p


def _eval_split(
    model: RefCAADModel,
    eeg: torch.Tensor,
    audio: torch.Tensor,
    idx: np.ndarray,
    *,
    batch_size: int = 128,
    device: torch.device,
) -> np.ndarray:
    model.eval()
    out = np.zeros((len(idx), audio.shape[1]), dtype=np.float32)
    with torch.no_grad():
        for s0 in range(0, len(idx), batch_size):
            s1 = min(len(idx), s0 + batch_size)
            sl = idx[s0:s1]
            eb = eeg[sl].to(device, non_blocking=(device.type == "cuda"))
            ab = audio[sl].to(device, non_blocking=(device.type == "cuda"))
            alist = [ab[:, k] for k in range(ab.shape[1])]
            lg = model.forward_candidate_coupling(eb, alist)
            out[s0:s1] = lg.detach().cpu().numpy()
    return out


def _train_fold(
    *,
    fold_idx: int,
    fold_obj: dict[str, Any],
    eeg_cpu: torch.Tensor,
    audio_cpu: torch.Tensor,
    y_cpu: torch.Tensor,
    ckpt_dir: Path | None,
    epochs: int,
    lr: float,
    batch_size: int,
    seed: int,
    device: torch.device,
) -> dict[str, Any]:
    torch.manual_seed(int(seed))
    use_cuda = device.type == "cuda"
    if use_cuda:
        with torch.cuda.device(device):
            torch.cuda.manual_seed_all(int(seed))

    if ckpt_dir is not None:
        ckpt_p = ckpt_dir / f"fold_{fold_idx:02d}.pt"
        if not ckpt_p.exists():
            ckpt_p = ckpt_dir / f"fold_{fold_idx}.pt"
        model, _ = _load_warmstart(ckpt_p)
    else:
        model = s64.build_h1b_model(n_eeg_ch=6, n_segments=1, audio_n_bands=8)
    model = model.to(device)

    tr = np.asarray(fold_obj["train_gidx"], dtype=np.int64)
    va = np.asarray(fold_obj["inner_val_gidx"], dtype=np.int64)
    te = np.asarray(fold_obj["outer_test_gidx"], dtype=np.int64)

    opt = torch.optim.AdamW(model.parameters(), lr=float(lr), weight_decay=1e-2)
    scaler = torch.amp.GradScaler("cuda", enabled=use_cuda)

    best_score = (-1.0, -1e9)
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    y_va = y_cpu[va].numpy()
    for ep in range(int(epochs)):
        model.train()
        perm_idx = tr[np.random.default_rng(seed + ep).permutation(len(tr))]
        for s0 in range(0, len(perm_idx), batch_size):
            sl = perm_idx[s0 : s0 + batch_size]
            eb = eeg_cpu[sl].to(device, non_blocking=use_cuda)
            ab = audio_cpu[sl].to(device, non_blocking=use_cuda)
            yb = y_cpu[sl].to(device, non_blocking=use_cuda)
            alist, yp = _permute_audio_batch(ab, yb)

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_cuda):
                lg = model.forward_candidate_coupling(eb, alist)
                loss = F.cross_entropy(lg.float(), yp)
            scaler.scale(loss).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            scaler.step(opt)
            scaler.update()

        va_lg = _eval_split(model, eeg_cpu, audio_cpu, va, batch_size=128, device=device)
        va_acc = float(np.mean(va_lg.argmax(axis=1) == y_va))
        va_ce = float(F.cross_entropy(torch.from_numpy(va_lg), torch.from_numpy(y_va)).item())
        score = (round(va_acc, 6), -va_ce)
        if score > best_score:
            best_score = score
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    te_lg = _eval_split(model, eeg_cpu, audio_cpu, te, batch_size=128, device=device)
    te_acc = float(np.mean(te_lg.argmax(axis=1) == y_cpu[te].numpy()))
    logger.info("Fold %d: best_val_acc=%.4f | outer_test_acc=%.4f", fold_idx, best_score[0], te_acc)
    return {
        "fold": fold_idx,
        "te_idx": te,
        "te_logits": te_lg,
        "te_acc": te_acc,
        "state_dict": best_state,
    }


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Fine-tune pure RefCAADModel couple_logits (zero spatial_heads).")
    p.add_argument("--b2-packed-npz", type=Path, default=None)
    p.add_argument("--oof-npz", type=Path, default=None)
    p.add_argument("--split-manifest", type=Path, default=None)
    p.add_argument("--warmstart-ckpt-dir", type=Path, default=None)
    p.add_argument("--epochs", type=int, default=15)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out-dir", type=Path, default=REPO_ROOT / "outputs" / "stage1_pure_couple_finetuned")
    p.add_argument("--synthetic-smoke", action="store_true")
    args = p.parse_args(argv)

    if args.synthetic_smoke:
        n = 60
        eeg = torch.randn(n, 640, 6)
        aud = torch.randn(n, 4, 640, 8)
        y = torch.randint(0, 4, (n,))
        fold = {"fold": 0, "train_gidx": list(range(36)), "inner_val_gidx": list(range(36, 48)), "outer_test_gidx": list(range(48, 60))}
        res = _train_fold(
            fold_idx=0, fold_obj=fold, eeg_cpu=eeg, audio_cpu=aud, y_cpu=y,
            ckpt_dir=None, epochs=2, lr=1e-3, batch_size=16, seed=42, device=torch.device("cpu"),
        )
        print(f"[SMOKE_OK] te_logits={res['te_logits'].shape} te_acc={res['te_acc']:.4f}")
        return 0

    if not (args.b2_packed_npz and args.oof_npz and args.split_manifest):
        raise ValueError("--b2-packed-npz, --oof-npz, and --split-manifest are required")

    torch.set_num_threads(max(1, os.cpu_count() or 4))
    use_cuda = torch.cuda.is_available()
    if use_cuda:
        torch.backends.cudnn.benchmark = True
    n_gpus = torch.cuda.device_count() if use_cuda else 0

    zb = np.load(str(args.b2_packed_npz), allow_pickle=False)
    eeg_cpu = torch.from_numpy(zb["eeg"].astype(np.float32))
    audio_cpu = torch.from_numpy(zb["audio"].astype(np.float32))
    zo = np.load(str(args.oof_npz), allow_pickle=True)
    y_all = np.asarray(zo["y_all"], dtype=np.int64)
    y_cpu = torch.from_numpy(y_all)
    manifest = json.loads(args.split_manifest.read_text(encoding="utf-8"))
    folds = manifest["folds"]

    def _job(fi: int) -> dict[str, Any]:
        dev = torch.device(f"cuda:{fi % n_gpus}") if n_gpus > 1 else torch.device("cuda:0" if use_cuda else "cpu")
        return _train_fold(
            fold_idx=fi,
            fold_obj=folds[fi],
            eeg_cpu=eeg_cpu,
            audio_cpu=audio_cpu,
            y_cpu=y_cpu,
            ckpt_dir=args.warmstart_ckpt_dir,
            epochs=args.epochs,
            lr=args.lr,
            batch_size=args.batch_size,
            seed=args.seed + fi * 17,
            device=dev,
        )

    if n_gpus > 1:
        with ThreadPoolExecutor(max_workers=n_gpus) as ex:
            outs = list(ex.map(_job, range(len(folds))))
    else:
        outs = [_job(fi) for fi in range(len(folds))]

    args.out_dir.mkdir(parents=True, exist_ok=True)
    couple_logits = np.zeros((len(y_all), 4), dtype=np.float32)
    for o in outs:
        couple_logits[o["te_idx"]] = o["te_logits"]
        torch.save(o["state_dict"], args.out_dir / f"pure_h1b_fold_{o['fold']:02d}.pt")

    acc = float(np.mean(couple_logits.argmax(axis=1) == y_all))
    np.savez_compressed(args.out_dir / "pure_couple_logits.npz", couple_logits=couple_logits, y_all=y_all)
    (args.out_dir / "summary.json").write_text(
        json.dumps({"pure_ea_acc": acc, "fold_accs": [o["te_acc"] for o in outs]}, indent=2),
        encoding="utf-8",
    )
    logger.info("Fine-tuned pure couple_logits outer_test acc = %.4f (%.2f%%)", acc, acc * 100.0)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
