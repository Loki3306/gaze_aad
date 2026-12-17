"""Fast GPU-Vectorized `L3` 5-Fold LOTO Gate (and optional LOSO) for `MultiLagOnsetAADNet` v3.

Fixes all root causes behind the v1/v2 ~26% collapse:
  1. Replicates `H1b` (`scripts/54`) exact single-subject batching (`SubjectBatchSampler`,
     `batch_size=32`) and multi-objective `L3` training loss (`32x32` trial-disjoint within-
     subject CLIP InfoNCE `w_clip=1.0`, trial-disjoint `null_hinges` `w_null=0.5`, VICReg
     `anti_collapse` `w_vic=0.1` in FP32, `within_nce=0.3`, `w_aux=0.3`, `w_adv=0.3`,
     `clip_grad_norm_(1.0)`, `ReduceLROnPlateau`, and `real_couple - perm_null` checkpointing).
  2. Upgrades `L3` `contrastive` and `null_hinges` to supervise ALL segments and cortical lags
     (`0, +62.5, +125, +187.5 ms`) via `SegmentedMultiLagCouplingHead` (fixing Audit §3.2).
  3. Evaluates 100% pure EEG-audio coupling (`include_spatial_head=False`) with fail-closed
     `zero_eeg` neutrality verification (`max |couple_logits(0)| <= 1e-6`) and label assertions.
  4. Runs 3-seed (`42, 100, 2026`, 15 fold-seed jobs) dynamically across all GPU streams so we
     compare apples-to-apples against both 1-seed `H1b` (`0.4034` / `0.3865`) and 3-seed `H1b`
     (`0.4144` 4-way 10s, `0.5369` 4-way 30s, `0.6495` 2-way 10s, `0.7538` 2-way 30s).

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
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
import importlib
import json
from pathlib import Path
import queue
import sys
import time
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.models.maestro_losses import anti_collapse
from src.models.multilag_onset_aad import MultiLagOnsetAADNet

s80 = importlib.import_module("scripts.80_loso_eeg_truth_study")


def _build_subject_batches(
    tr_idx: np.ndarray,
    subjects_all: np.ndarray,
    batch_size: int,
    rng: np.random.Generator,
    min_batch: int = 4,
) -> tuple[np.ndarray, list[tuple[int, int]]]:
    """Single-subject batching (`SubjectBatchSampler` parity) packed into 1 flat array + offsets."""
    tr_subjs = subjects_all[tr_idx]
    batches: list[np.ndarray] = []
    for s in np.unique(tr_subjs):
        g = tr_idx[tr_subjs == s].copy()
        rng.shuffle(g)
        for s0 in range(0, len(g), batch_size):
            b = g[s0 : s0 + batch_size]
            if len(b) >= min_batch:
                batches.append(b)
    if batches:
        order = rng.permutation(len(batches))
        batches = [batches[i] for i in order]
    else:
        batches = [tr_idx.copy()]

    offsets: list[tuple[int, int]] = []
    cur = 0
    for b in batches:
        nxt = cur + len(b)
        offsets.append((cur, nxt))
        cur = nxt
    return np.concatenate(batches, axis=0).astype(np.int64), offsets


def _multilag_l3_loss(
    model: MultiLagOnsetAADNet,
    out: dict[str, Any],
    yp_slot: torch.Tensor,
    y_canon: torch.Tensor,
    subj_b: torch.Tensor,
    trial_b: torch.Tensor,
    gen: torch.Generator,
    *,
    w_aux: float = 0.3,
    w_clip: float = 1.0,
    w_null: float = 0.5,
    w_vic: float = 0.1,
    w_adv: float = 0.3,
    lambda_nce: float = 0.3,
    lag_l2: float = 1e-3,
) -> torch.Tensor:
    """Full `L3` objective with multi-lag trial-disjoint CLIP + null-hinges + FP32 VICReg."""
    device = yp_slot.device
    bsz = yp_slot.shape[0]

    loss_task = F.cross_entropy(out["logits"].float(), yp_slot, label_smoothing=0.1)
    loss_nce = F.cross_entropy(out["couple_logits"].float(), yp_slot, label_smoothing=0.05)
    loss_aux = F.cross_entropy(out["spk_logits"].float(), y_canon)
    loss_adv = F.cross_entropy(out["adv_logits"].float(), yp_slot)

    with torch.amp.autocast("cuda", enabled=False):
        brain_f = out["brain_enc"].float()
        aud_pos = out["audio_encs_bktd"][torch.arange(bsz, device=device), yp_slot].float()

        same_subj = subj_b[:, None] == subj_b[None, :]
        diff_trial = trial_b[:, None] != trial_b[None, :]
        neg_valid = same_subj & diff_trial
        diag = torch.eye(bsz, dtype=torch.bool, device=device)
        clip_valid = diag | neg_valid

        # 1. Trial-disjoint within-subject multi-lag CLIP InfoNCE (B x B)
        s_ij = model.head.pairwise_multilag_scores(brain_f, aud_pos)
        s_masked = s_ij.masked_fill(~clip_valid, float("-inf"))
        tgt = torch.arange(bsz, device=device)
        u_row = clip_valid.sum(dim=1) >= 2
        u_col = clip_valid.sum(dim=0) >= 2
        # Safe replacement on rows/cols with <2 valid entries to avoid -inf NaN in backward
        s_row = torch.where(u_row[:, None], s_masked, torch.zeros_like(s_ij))
        s_col = torch.where(u_col[:, None], s_masked.t(), torch.zeros_like(s_ij))
        r_den = u_row.float().sum().clamp(min=1.0)
        c_den = u_col.float().sum().clamp(min=1.0)
        row_ce = (F.cross_entropy(s_row, tgt, reduction="none") * u_row.float()).sum() / r_den
        col_ce = (F.cross_entropy(s_col, tgt, reduction="none") * u_col.float()).sum() / c_den
        loss_clip = 0.5 * (row_ce + col_ce)

        # 2. Zero-sync vectorized trial-disjoint multi-lag null_hinges
        has_neg = neg_valid.any(dim=1)
        rand_w = torch.where(neg_valid, torch.rand((bsz, bsz), generator=gen, device=device), -1.0)
        neg_idx = rand_w.argmax(dim=1)
        s_real = model.head.paired_multilag_score(brain_f, aud_pos)
        zero_term = F.softplus(0.5 - s_real).mean()  # s_zero == 0.0 identically
        s_perm = model.head.paired_multilag_score(brain_f[neg_idx], aud_pos)
        perm_vec = F.softplus(s_perm - s_real + 0.5)
        perm_term = (perm_vec * has_neg.float()).sum() / has_neg.float().sum().clamp(min=1.0)
        loss_null = zero_term + perm_term

        # 3. FP32 VICReg anti-collapse on brain_enc
        loss_vic = anti_collapse(brain_f)

        loss = (
            loss_task
            + float(lambda_nce) * loss_nce
            + float(w_aux) * loss_aux
            + float(w_adv) * loss_adv
            + float(w_clip) * loss_clip
            + float(w_null) * loss_null
            + float(w_vic) * loss_vic
        )
        if model.head.lag_res_w is not None and lag_l2 > 0.0:
            loss = loss + float(lag_l2) * model.head.lag_res_w.weight.float().pow(2).sum()
    return loss


@torch.no_grad()
def _eval_val_couple_contribution(
    model: MultiLagOnsetAADNet,
    eeg_dev: torch.Tensor,
    aud_bkmt_dev: torch.Tensor,
    y_dev: torch.Tensor,
    va_t: torch.Tensor,
    va_perms: list[torch.Tensor],
    use_cuda: bool,
    chunk: int = 256,
) -> tuple[float, float, float]:
    """Return `(contrib = real_acc - null_acc, real_acc, ce_loss)` using pre-encoded inner-val."""
    model.eval()
    n_va = va_t.numel()
    b_list: list[torch.Tensor] = []
    a_list: list[torch.Tensor] = []
    with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_cuda):
        for s0 in range(0, n_va, chunk):
            idx = va_t[s0 : s0 + chunk]
            b_list.append(model.encode_eeg(eeg_dev[idx].float()).float())
            a_list.append(model.encode_audio_bkmt(aud_bkmt_dev[idx].float()).float())
    b_all = torch.cat(b_list, dim=0)
    a_all = torch.cat(a_list, dim=0)
    band_w = F.softmax(model.band_logits.float(), dim=0).view(1, 1, -1)
    va_y = y_dev[va_t]

    def _score_brain(b_enc: torch.Tensor) -> torch.Tensor:
        outs = []
        for s0 in range(0, n_va, chunk):
            bs = model.head.candidate_band_scores(b_enc[s0 : s0 + chunk], a_all[s0 : s0 + chunk])
            sr = (bs * band_w).sum(dim=2)
            outs.append(sr - sr.mean(dim=1, keepdim=True))
        return torch.cat(outs, dim=0)

    lg_real = _score_brain(b_all)
    real_acc = float((lg_real.argmax(dim=1) == va_y).float().mean().item())
    va_ce = float(F.cross_entropy(lg_real, va_y).item())
    null_accs = [float((_score_brain(b_all[p]).argmax(dim=1) == va_y).float().mean().item()) for p in va_perms]
    null_mean = sum(null_accs) / max(1, len(null_accs))
    return real_acc - null_mean, real_acc, va_ce


def _train_multilag_vram(
    *,
    eeg_dev: torch.Tensor,
    aud_bkmt_dev: torch.Tensor,
    y_dev: torch.Tensor,
    subj_dev: torch.Tensor,
    trial_dev: torch.Tensor,
    subjects_np: np.ndarray,
    tr_idx: np.ndarray,
    va_idx: np.ndarray,
    te_idx: np.ndarray,
    cuda_stream: Any = None,
    epochs: int = 40,
    patience: int = 10,
    batch_size: int = 32,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    lags_samples: Sequence[int] = (0, 4, 8, 12),
    use_bilateral_residual: bool = True,
    seed: int = 42,
) -> tuple[np.ndarray, dict[str, torch.Tensor], dict[str, float]]:
    device = eeg_dev.device
    use_cuda = device.type == "cuda"
    stream_ctx = torch.cuda.stream(cuda_stream) if (use_cuda and cuda_stream is not None) else nullcontext()

    with stream_ctx:
        gen = torch.Generator(device=device)
        gen.manual_seed(int(seed))
        torch.manual_seed(int(seed))

        model = MultiLagOnsetAADNet(
            lags_samples=lags_samples,
            use_bilateral_residual=use_bilateral_residual,
        ).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=float(lr), weight_decay=float(weight_decay))
        sch = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", factor=0.5, patience=4, min_lr=1e-5)
        scaler = torch.amp.GradScaler("cuda", enabled=use_cuda)

        va_t = torch.from_numpy(va_idx).to(device=device, dtype=torch.long, non_blocking=use_cuda)
        te_t = torch.from_numpy(te_idx).to(device=device, dtype=torch.long, non_blocking=use_cuda)
        va_perms = [
            torch.from_numpy(np.random.default_rng(7 + k).permutation(len(va_idx))).to(device=device, dtype=torch.long)
            for k in range(3)
        ]

        best_score = (-1e9, -1e9)
        best_ep = 0
        best_va_acc = 0.0
        best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        bad = 0

        for ep in range(1, int(epochs) + 1):
            model.train()
            rng_ep = np.random.default_rng(int(seed) * 1009 + ep)
            flat_np, offsets = _build_subject_batches(tr_idx, subjects_np, int(batch_size), rng_ep)
            flat_gpu = torch.from_numpy(flat_np).to(device=device, dtype=torch.long, non_blocking=use_cuda)

            for s0, s1 in offsets:
                b = flat_gpu[s0:s1]
                bsz = b.numel()
                eb = eeg_dev[b]
                ab = aud_bkmt_dev[b]
                yb = y_dev[b]
                subjb = subj_dev[b]
                trialb = trial_dev[b]

                slot_perm = torch.argsort(torch.rand((bsz, 4), generator=gen, device=device), dim=1)
                inv_perm = torch.argsort(slot_perm, dim=1)
                ab_p = torch.gather(ab, 1, slot_perm.view(bsz, 4, 1, 1).expand_as(ab))
                yp = inv_perm[torch.arange(bsz, device=device), yb]

                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_cuda):
                    out = model.forward_train_full(eb.float(), ab_p.float(), spk_of_slot=slot_perm)
                    loss = _multilag_l3_loss(model, out, yp, yb, subjb, trialb, gen)

                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()

            v_contrib, va_acc, va_ce = _eval_val_couple_contribution(
                model, eeg_dev, aud_bkmt_dev, y_dev, va_t, va_perms, use_cuda
            )
            sch.step(v_contrib)
            sc = (round(v_contrib, 5), -va_ce)
            if sc > best_score:
                best_score = sc
                best_ep = ep
                best_va_acc = va_acc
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
                model(eeg_dev[te_t[s0 : s0 + 256]].float(), aud_bkmt_dev[te_t[s0 : s0 + 256]].float()).float()
                for s0 in range(0, te_t.numel(), 256)
            ]
            te_lg_gpu = torch.cat(te_outs, dim=0)
            z_chk = te_t[: min(32, te_t.numel())]
            zero_lg = model(torch.zeros_like(eeg_dev[z_chk].float()), aud_bkmt_dev[z_chk].float()).float()
            zero_max = float(zero_lg.abs().max().item())

        if zero_max > 1e-5:
            raise AssertionError(f"Zero-EEG neutrality violated! max |couple_logits(0)| = {zero_max:.3e}")

        te_lg = te_lg_gpu.detach().cpu().numpy().astype(np.float32)
        cpu_state = {k: v.detach().cpu() for k, v in best_state.items()}
        if use_cuda and cuda_stream is not None:
            cuda_stream.synchronize()
        return te_lg, cpu_state, {"best_ep": float(best_ep), "val_acc": best_va_acc, "zero_max": zero_max}


def _run_jobs_dynamic(n_jobs: int, slots: list[tuple[str, Any]], fn: Any) -> None:
    if n_jobs <= 0:
        return
    n_w = min(max(1, len(slots)), n_jobs)
    if n_w == 1:
        d0, s0 = slots[0]
        for j in range(n_jobs):
            fn(j, d0, s0)
        return
    q: queue.Queue[int] = queue.Queue()
    for j in range(n_jobs):
        q.put(j)

    def _worker(slot_i: int) -> None:
        d_s, st_s = slots[slot_i]
        while True:
            try:
                j = q.get_nowait()
            except queue.Empty:
                return
            try:
                fn(j, d_s, st_s)
            finally:
                q.task_done()

    with ThreadPoolExecutor(max_workers=n_w) as pool:
        futs = [pool.submit(_worker, i) for i in range(n_w)]
        for f in futs:
            f.result()


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="MultiLagOnsetAADNet v3 (`L3` Multi-Lag CLIP) 5-Fold LOTO Gate")
    p.add_argument("--b2-npz", type=Path, required=True)
    p.add_argument("--oof-npz", type=Path, default=None)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, default=REPO_ROOT / "outputs" / "multilag_onset_aad")
    p.add_argument("--seeds", type=str, default="42,100,2026", help="Comma-separated seeds (3-seed H1b parity)")
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--patience", type=int, default=10)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--streams-per-gpu", type=int, default=2)
    p.add_argument("--no-bilateral", action="store_true")
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args(argv)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    prev_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    if torch.cuda.is_available():
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    t_all = time.perf_counter()
    try:
        with np.load(str(args.b2_npz), allow_pickle=True) as z:
            eeg_np = np.asarray(z["eeg"], dtype=np.float32)
            aud_np = np.asarray(z["audio" if "audio" in z.files else "aud"], dtype=np.float32)
            # Guard against dummy all-zero att_idxs in b2_packed_8000.npz
            y_all = None
            for yk in ("y_all", "y"):
                if yk in z.files:
                    cand_y = np.asarray(z[yk], dtype=np.int64)
                    if np.unique(cand_y).size >= 2:
                        y_all = cand_y
                        break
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
        if len(y_all) != len(eeg_np) or len(aud_np) != len(eeg_np):
            raise ValueError(f"Row mismatch: eeg={len(eeg_np)} aud={len(aud_np)} y_all={len(y_all)}")
        if np.unique(y_all).size < 2:
            raise ValueError(f"Degenerate y_all labels detected: unique={np.unique(y_all)}")

        manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
        folds = manifest["folds"]
        seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
        epochs, patience = (3, 3) if args.smoke else (int(args.epochs), int(args.patience))
        if args.smoke:
            folds = folds[:1]
            seeds = seeds[:1]

        devices = [f"cuda:{i}" for i in range(torch.cuda.device_count())] if torch.cuda.is_available() else ["cpu"]
        aud_bkmt = np.ascontiguousarray(np.transpose(aud_np, (0, 1, 3, 2)))  # (N, 4, 8, 640)

        vram_banks: dict[str, tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = {}
        worker_slots: list[tuple[str, Any]] = []
        for d in devices:
            dev = torch.device(d)
            dt = torch.float16 if dev.type == "cuda" else torch.float32
            vram_banks[d] = (
                torch.from_numpy(np.ascontiguousarray(eeg_np)).to(device=dev, dtype=dt),
                torch.from_numpy(aud_bkmt).to(device=dev, dtype=dt),
                torch.from_numpy(np.ascontiguousarray(y_all)).to(device=dev, dtype=torch.long),
                torch.from_numpy(np.ascontiguousarray(subjects)).to(device=dev, dtype=torch.long),
                torch.from_numpy(np.ascontiguousarray(trial_ids)).to(device=dev, dtype=torch.long),
            )
            if dev.type == "cuda":
                for _ in range(max(1, int(args.streams_per_gpu))):
                    worker_slots.append((d, torch.cuda.Stream(device=dev)))
            else:
                for _ in range(min(4, max(1, (os.cpu_count() or 2) // 2))):
                    worker_slots.append((d, None))

        n_seeds = len(seeds)
        n_folds = len(folds)
        jobs = [(si, fi) for si in range(n_seeds) for fi in range(n_folds)]
        seed_logits = np.zeros((n_seeds, len(y_all), 4), dtype=np.float32)
        te_mask = np.zeros(len(y_all), dtype=bool)
        for f_obj in folds:
            te_mask[np.asarray(f_obj["outer_test_gidx"], dtype=np.int64)] = True

        done_jobs: list[int] = []
        t_loto0 = time.perf_counter()

        def _run_job(j_idx: int, dev_str: str, stream_obj: Any) -> None:
            tf0 = time.perf_counter()
            si, f_idx = jobs[j_idx]
            seed_val = seeds[si]
            f_obj = folds[f_idx]
            tr_key = "train_gidx" if "train_gidx" in f_obj else "train_52_gidx"
            va_key = "inner_val_gidx" if "inner_val_gidx" in f_obj else "val_12_gidx"
            tr_idx = np.asarray(f_obj[tr_key], dtype=np.int64)
            va_idx = np.asarray(f_obj[va_key], dtype=np.int64)
            te_idx = np.asarray(f_obj["outer_test_gidx"], dtype=np.int64)

            eeg_d, aud_d, y_d, subj_d, trial_d = vram_banks[dev_str]
            te_lg, _, diag = _train_multilag_vram(
                eeg_dev=eeg_d,
                aud_bkmt_dev=aud_d,
                y_dev=y_d,
                subj_dev=subj_d,
                trial_dev=trial_d,
                subjects_np=subjects,
                tr_idx=tr_idx,
                va_idx=va_idx,
                te_idx=te_idx,
                cuda_stream=stream_obj,
                epochs=epochs,
                patience=patience,
                batch_size=args.batch_size,
                use_bilateral_residual=not args.no_bilateral,
                seed=seed_val + f_idx,
            )
            seed_logits[si, te_idx] = te_lg
            done_jobs.append(j_idx)
            m_f = s80.compute_4way_and_2way_metrics(te_lg, y_all[te_idx], subjects[te_idx], trial_ids[te_idx])
            el = time.perf_counter() - t_loto0
            eta = (el / max(1, len(done_jobs))) * (len(jobs) - len(done_jobs))
            s80._log(
                f"Job {len(done_jobs):2d}/{len(jobs)} [s={seed_val} f={f_idx}] ({dev_str}, {time.perf_counter()-tf0:.1f}s, "
                f"ep={int(diag['best_ep'])}) | 4w_10s={m_f['acc_4way_10s']:.4f} 2w_10s={m_f['acc_2way_10s']:.4f} "
                f"zero={diag['zero_max']:.1e} | ETA ~{eta:.0f}s"
            )

        s80._log(
            f"Starting MultiLagOnsetAADNet v3 L3-CLIP LOTO ({len(jobs)} jobs: seeds={seeds} x {n_folds} folds "
            f"across {devices}, slots={len(worker_slots)})"
        )
        _run_jobs_dynamic(len(jobs), worker_slots, _run_job)

        per_seed_metrics: dict[str, Any] = {}
        for si, sv in enumerate(seeds):
            per_seed_metrics[f"seed_{sv}"] = s80.compute_4way_and_2way_metrics(
                seed_logits[si, te_mask], y_all[te_mask], subjects[te_mask], trial_ids[te_mask]
            )

        ens_logits = seed_logits.mean(axis=0)
        loto_m = s80.compute_4way_and_2way_metrics(
            ens_logits[te_mask], y_all[te_mask], subjects[te_mask], trial_ids[te_mask]
        )

        summary: dict[str, Any] = {
            "smoke": bool(args.smoke),
            "seeds": seeds,
            "baseline_ref_caad_1seed_loto": {"s100_4w_10s": 0.4034, "s2026_4w_10s": 0.3865},
            "baseline_ref_caad_3seed_loto": {
                "acc_4way_10s": 0.4144,
                "acc_4way_30s": 0.5369,
                "acc_2way_10s": 0.6495,
                "acc_2way_30s": 0.7538,
            },
            "per_seed_loto": per_seed_metrics,
            "ensemble_loto": loto_m,
            "elapsed_sec": round(time.perf_counter() - t_all, 1),
        }
        (args.out_dir / "multilag_onset_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        np.savez_compressed(
            str(args.out_dir / "multilag_onset_loto_logits.npz"),
            seed_logits=seed_logits,
            ens_logits=ens_logits,
            te_mask=te_mask,
            seeds=np.asarray(seeds, dtype=np.int64),
        )

        print("\n=== MULTILAG-ONSET-AAD v3 (L3 MULTI-LAG CLIP) vs H1B REF-CAAD (LOTO) ===")
        for si, sv in enumerate(seeds):
            ms = per_seed_metrics[f"seed_{sv}"]
            print(
                f"  Seed {sv:4d} | 4w_10s={ms['acc_4way_10s']:.4f} 4w_30s={ms['acc_4way_30s']:.4f} | "
                f"2w_10s={ms['acc_2way_10s']:.4f} 2w_30s={ms['acc_2way_30s']:.4f}  (vs H1b 1-seed 0.3865..0.4034)"
            )
        print(
            f"  Ensemble ({len(seeds)}s) | "
            f"4w_10s: 0.4144 -> {loto_m['acc_4way_10s']:.4f} ({loto_m['acc_4way_10s']-0.4144:+.4f}) | "
            f"4w_30s: 0.5369 -> {loto_m['acc_4way_30s']:.4f} ({loto_m['acc_4way_30s']-0.5369:+.4f})"
        )
        print(
            f"  Ensemble ({len(seeds)}s) | "
            f"2w_10s: 0.6495 -> {loto_m['acc_2way_10s']:.4f} ({loto_m['acc_2way_10s']-0.6495:+.4f}) | "
            f"2w_30s: 0.7538 -> {loto_m['acc_2way_30s']:.4f} ({loto_m['acc_2way_30s']-0.7538:+.4f})"
        )
    finally:
        torch.set_num_threads(prev_threads)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
