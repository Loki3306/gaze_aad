"""Fast 5-Fold LOTO Gate (and optional LOSO) for `MultiLagOnsetAADNet`.

Tests Experiment B: Causal 18-ch Onset-Augmented Audio + 0-437.5 ms Multi-Lag TRF
against our pinned `RefCAADModel` 6-ch EEG baseline (`LOTO 4w_10s=0.4144, 2w_10s=0.6495`).
Logs per-fold live timestamps and ETA; runs LOTO first (~5-7 min on T4 x2) so we
only invest in 16-fold LOSO if LOTO beats baseline.

Usage:
  python -u scripts/88_multilag_onset_aad.py --b2-npz ... --oof-npz ... --manifest ... --smoke
  python -u scripts/88_multilag_onset_aad.py --b2-npz ... --oof-npz ... --manifest ...
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import argparse
from contextlib import nullcontext
import importlib
import json
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.models.multilag_onset_aad import MultiLagOnsetAADNet

s80 = importlib.import_module("scripts.80_loso_eeg_truth_study")


def _train_multilag_vram(
    *,
    eeg_dev: torch.Tensor,
    aud_bkmt_dev: torch.Tensor,
    y_dev: torch.Tensor,
    tr_idx: np.ndarray,
    va_idx: np.ndarray,
    te_idx: np.ndarray,
    cuda_stream: Any = None,
    epochs: int = 28,
    patience: int = 7,
    batch_size: int = 128,
    lr: float = 1.2e-3,
    weight_decay: float = 2e-4,
    seg_loss_w: float = 0.35,
    seed: int = 42,
) -> tuple[np.ndarray, dict[str, torch.Tensor]]:
    device = eeg_dev.device
    use_cuda = device.type == "cuda"
    stream_ctx = torch.cuda.stream(cuda_stream) if (use_cuda and cuda_stream is not None) else nullcontext()

    with stream_ctx:
        gen = torch.Generator(device=device)
        gen.manual_seed(int(seed))
        torch.manual_seed(int(seed))

        model = MultiLagOnsetAADNet().to(device)
        opt = s80._make_fused_adamw(model.parameters(), lr=lr, weight_decay=weight_decay, use_cuda=use_cuda)
        scaler = torch.amp.GradScaler("cuda", enabled=use_cuda)

        tr_t = torch.from_numpy(tr_idx).to(device=device, dtype=torch.long, non_blocking=use_cuda)
        va_t = torch.from_numpy(va_idx).to(device=device, dtype=torch.long, non_blocking=use_cuda)
        te_t = torch.from_numpy(te_idx).to(device=device, dtype=torch.long, non_blocking=use_cuda)

        best_score = (-1.0, -1e9)
        best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        bad = 0
        n_tr = tr_t.numel()

        for _ in range(int(epochs)):
            model.train()
            perm_order = tr_t[torch.randperm(n_tr, generator=gen, device=device)]
            for s0 in range(0, n_tr, batch_size):
                b = perm_order[s0 : s0 + batch_size]
                bsz = b.numel()
                eb = eeg_dev[b]
                ab = aud_bkmt_dev[b]
                yb = y_dev[b]

                # Slot permutation invariance
                slot_perm = torch.argsort(torch.rand((bsz, 4), generator=gen, device=device), dim=1)
                inv_perm = torch.argsort(slot_perm, dim=1)
                ab_p = torch.gather(ab, 1, slot_perm.view(bsz, 4, 1, 1).expand_as(ab))
                yp = inv_perm[torch.arange(bsz, device=device), yb]

                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_cuda):
                    lg, seg_lg = model.forward_with_segments(eb.float(), ab_p.float())
                    loss_main = F.cross_entropy(lg.float(), yp, label_smoothing=0.05)
                    # Multi-scale 2 s segment supervision
                    bs, n_s, kc = seg_lg.shape
                    loss_seg = F.cross_entropy(
                        seg_lg.float().reshape(bs * n_s, kc),
                        yp[:, None].expand(bs, n_s).reshape(bs * n_s),
                        label_smoothing=0.05,
                    )
                    loss = loss_main + float(seg_loss_w) * loss_seg
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()

            model.eval()
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_cuda):
                va_outs = [
                    model(eeg_dev[va_t[s0 : s0 + 128]].float(), aud_bkmt_dev[va_t[s0 : s0 + 128]].float()).float()
                    for s0 in range(0, va_t.numel(), 128)
                ]
                va_lg = torch.cat(va_outs, dim=0)
                va_y = y_dev[va_t]
                va_acc = float((va_lg.argmax(dim=1) == va_y).float().mean().item())
                va_ce = float(F.cross_entropy(va_lg, va_y).item())

            sc = (round(va_acc, 5), -va_ce)
            if sc > best_score:
                best_score = sc
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
                bad = 0
            else:
                bad += 1
                if bad >= int(patience):
                    break

        model.load_state_dict(best_state)
        model.eval()
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_cuda):
            te_outs = [
                model(eeg_dev[te_t[s0 : s0 + 128]].float(), aud_bkmt_dev[te_t[s0 : s0 + 128]].float()).float()
                for s0 in range(0, te_t.numel(), 128)
            ]
            te_lg = torch.cat(te_outs, dim=0).detach().cpu().numpy().astype(np.float32)

        cpu_state = {k: v.detach().cpu() for k, v in best_state.items()}
        if use_cuda and cuda_stream is not None:
            cuda_stream.synchronize()
        return te_lg, cpu_state


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="MultiLagOnsetAADNet 5-Fold LOTO Gate")
    p.add_argument("--b2-npz", type=Path, required=True)
    p.add_argument("--oof-npz", type=Path, default=None)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, default=REPO_ROOT / "outputs" / "multilag_onset_aad")
    p.add_argument("--epochs", type=int, default=28)
    p.add_argument("--patience", type=int, default=7)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--streams-per-gpu", type=int, default=2)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--run-loso", action="store_true", help="Also run 16-fold LOSO after LOTO")
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args(argv)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    prev_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    t_all = time.perf_counter()
    try:
        with np.load(str(args.b2_npz), allow_pickle=True) as z:
            eeg_np = np.asarray(z["eeg"], dtype=np.float32)
            aud_np = np.asarray(z["audio" if "audio" in z.files else "aud"], dtype=np.float32)
            y_all = np.asarray(z["y_all" if "y_all" in z.files else "y"], dtype=np.int64) if ("y" in z.files or "y_all" in z.files) else None
            subjects = np.asarray(z["subjects"], dtype=np.int64) if "subjects" in z.files else None
            trial_ids = np.asarray(z["trial_ids"], dtype=np.int64) if "trial_ids" in z.files else None

        if args.oof_npz is not None and args.oof_npz.exists():
            with np.load(str(args.oof_npz), allow_pickle=True) as zo:
                if y_all is None:
                    y_all = np.asarray(zo["y_all"], dtype=np.int64)
                if subjects is None:
                    subjects = np.asarray(zo["subjects"], dtype=np.int64)
                if trial_ids is None:
                    trial_ids = np.asarray(zo["trial_ids"], dtype=np.int64)

        if y_all is None or subjects is None or trial_ids is None:
            raise KeyError("Missing y_all/subjects/trial_ids; pass --oof-npz stage3_6_oof_predictions.npz")

        manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
        folds = manifest["folds"]
        epochs, patience = (2, 2) if args.smoke else (int(args.epochs), int(args.patience))
        if args.smoke:
            folds = folds[:1]

        devices = [f"cuda:{i}" for i in range(torch.cuda.device_count())] if torch.cuda.is_available() else ["cpu"]
        aud_bkmt = np.ascontiguousarray(np.transpose(aud_np, (0, 1, 3, 2)))  # (N, 4, 8, 640)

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
                for _ in range(max(1, int(args.streams_per_gpu))):
                    worker_slots.append((d, torch.cuda.Stream(device=dev)))
            else:
                for _ in range(min(4, max(1, (os.cpu_count() or 2) // 2))):
                    worker_slots.append((d, None))

        # 5-Fold LOTO Gate
        loto_logits = np.zeros((len(y_all), 4), dtype=np.float32)
        te_mask = np.zeros(len(y_all), dtype=bool)
        done_folds: list[int] = []
        t_loto0 = time.perf_counter()

        def _loto_job(f_idx: int, dev_str: str, stream_obj: Any) -> None:
            tf0 = time.perf_counter()
            f_obj = folds[f_idx]
            tr_key = "train_gidx" if "train_gidx" in f_obj else "train_52_gidx"
            va_key = "inner_val_gidx" if "inner_val_gidx" in f_obj else "val_12_gidx"
            tr_idx = np.asarray(f_obj[tr_key], dtype=np.int64)
            va_idx = np.asarray(f_obj[va_key], dtype=np.int64)
            te_idx = np.asarray(f_obj["outer_test_gidx"], dtype=np.int64)
            eeg_d, aud_d, y_d = vram_banks[dev_str]
            te_lg, _ = _train_multilag_vram(
                eeg_dev=eeg_d,
                aud_bkmt_dev=aud_d,
                y_dev=y_d,
                tr_idx=tr_idx,
                va_idx=va_idx,
                te_idx=te_idx,
                cuda_stream=stream_obj,
                epochs=epochs,
                patience=patience,
                batch_size=args.batch_size,
                seed=args.seed + f_idx * 17,
            )
            loto_logits[te_idx] = te_lg
            te_mask[te_idx] = True
            done_folds.append(f_idx)
            m_f = s80.compute_4way_and_2way_metrics(te_lg, y_all[te_idx], subjects[te_idx], trial_ids[te_idx])
            el = time.perf_counter() - t_loto0
            eta = (el / max(1, len(done_folds))) * (len(folds) - len(done_folds))
            s80._log(
                f"LOTO Fold {len(done_folds)}/{len(folds)} ({dev_str}, {time.perf_counter()-tf0:.1f}s) | "
                f"4w_10s={m_f['acc_4way_10s']:.4f} 2w_10s={m_f['acc_2way_10s']:.4f} | ETA ~{eta:.0f}s"
            )

        s80._log(f"Starting MultiLagOnsetAADNet LOTO ({len(folds)} folds across {devices}, slots={len(worker_slots)})")
        s80._run_jobs_lockfree(len(folds), worker_slots, _loto_job)
        loto_m = s80.compute_4way_and_2way_metrics(
            loto_logits[te_mask], y_all[te_mask], subjects[te_mask], trial_ids[te_mask]
        )

        summary: dict[str, Any] = {
            "smoke": bool(args.smoke),
            "baseline_ref_caad_loto": {"acc_4way_10s": 0.4144, "acc_4way_30s": 0.5369, "acc_2way_10s": 0.6495, "acc_2way_30s": 0.7538},
            "loto": loto_m,
            "elapsed_sec": round(time.perf_counter() - t_all, 1),
        }
        (args.out_dir / "multilag_onset_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        np.savez_compressed(str(args.out_dir / "multilag_onset_loto_logits.npz"), loto_logits=loto_logits, te_mask=te_mask)

        print("\n=== MULTILAG-ONSET-AAD vs REF-CAAD BASELINE (LOTO) ===")
        print(
            f"  4w_10s: 0.4144 -> {loto_m['acc_4way_10s']:.4f} ({loto_m['acc_4way_10s']-0.4144:+.4f}) | "
            f"4w_30s: 0.5369 -> {loto_m['acc_4way_30s']:.4f} ({loto_m['acc_4way_30s']-0.5369:+.4f})"
        )
        print(
            f"  2w_10s: 0.6495 -> {loto_m['acc_2way_10s']:.4f} ({loto_m['acc_2way_10s']-0.6495:+.4f}) | "
            f"2w_30s: 0.7538 -> {loto_m['acc_2way_30s']:.4f} ({loto_m['acc_2way_30s']-0.7538:+.4f})"
        )
    finally:
        torch.set_num_threads(prev_threads)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
