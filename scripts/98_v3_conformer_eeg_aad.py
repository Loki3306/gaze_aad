"""V3 Strictly Causal 6-ch Ear-EEG + Audio Conformer AAD Trainer (Multi-Horizon LOTO & LOSO).

Trains `CausalConformerAADNet` (~135k params) across `--regime loto | loso | both`:
  - Multi-horizon training across `T in {128 (2s), 320 (5s), 640 (10s)}`
  - Optional `--calibrate` causal subject whitening (`causal_whiten_batch_64hz`)
  - Single-subject batching (`SubjectBatchSampler` parity) + `L3` trial-disjoint CLIP
    InfoNCE + vectorized `null_hinges` + FP32 `VICReg` anti-collapse + `subject-GRL`
    adversarial invariance (`--adv-subj-weight`)
  - Saves `checkpoints/conformer_s{seed}_fold{fold:02d}.pt` (LOTO) and
    `checkpoints/conformer_loso_s{seed}_S{subj:02d}.pt` (LOSO),
    `v3_conformer_mh_oof.npz`, and `v3_conformer_summary.json`.

Usage:
  python -u scripts/98_v3_conformer_eeg_aad.py --b2-npz ... --oof-npz ... --manifest ... --smoke
  python -u scripts/98_v3_conformer_eeg_aad.py --b2-npz ... --oof-npz ... --manifest ... --regime both --calibrate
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

from src.models.causal_conformer_aad import CausalConformerAADNet
from src.models.maestro_losses import anti_collapse, contrastive

try:
    from src.deployment.subject_calibration import causal_whiten_batch_64hz
except ImportError:  # pragma: no cover - safe fallback if subject_calibration is unavailable
    def causal_whiten_batch_64hz(
        eeg_btc: np.ndarray | torch.Tensor,
        chunk_len: int = 32,
        ema_alpha: float = 0.08,
        ridge_eps: float = 1e-2,
        warmup_chunks: int = 4,
    ) -> np.ndarray | torch.Tensor:
        is_torch = isinstance(eeg_btc, torch.Tensor)
        dev = eeg_btc.device if is_torch else None
        x = (eeg_btc.detach().cpu().to(torch.float64).numpy() if is_torch else np.asarray(eeg_btc, dtype=np.float64))
        n_win, n_t, n_c = x.shape
        out = np.zeros((n_win, n_t, n_c), dtype=np.float32)
        eye = np.eye(n_c, dtype=np.float64)
        mu = np.zeros((n_win, n_c), dtype=np.float64)
        cov = np.broadcast_to(eye, (n_win, n_c, n_c)).copy()
        init = np.zeros((n_win,), dtype=bool)
        n_smp = np.zeros((n_win,), dtype=np.int64)
        warm_smp = int(warmup_chunks) * int(chunk_len)
        for s0 in range(0, n_t, int(chunk_len)):
            s1 = min(n_t, s0 + int(chunk_len))
            xc_raw = x[:, s0:s1, :]
            nz = np.any(xc_raw != 0.0, axis=(1, 2))
            if not np.any(nz):
                continue
            cm = np.mean(xc_raw, axis=1)
            mu[nz & ~init] = cm[nz & ~init]
            mu[nz & init] = (1.0 - ema_alpha) * mu[nz & init] + ema_alpha * cm[nz & init]
            xc = xc_raw - mu[:, None, :]
            cc = np.einsum("nti,ntj->nij", xc, xc) / float(s1 - s0)
            cc = 0.5 * (cc + np.swapaxes(cc, -1, -2))
            cov[nz & ~init] = cc[nz & ~init] + 1e-12 * eye[None]
            cov[nz & init] = 0.5 * (
                (1.0 - ema_alpha) * cov[nz & init] + ema_alpha * cc[nz & init]
                + np.swapaxes((1.0 - ema_alpha) * cov[nz & init] + ema_alpha * cc[nz & init], -1, -2)
            )
            init |= nz
            n_smp[nz] += (s1 - s0)
            idx = np.flatnonzero(nz)
            lam, vec = np.linalg.eigh(cov[idx])
            inv_s = 1.0 / np.sqrt(np.maximum(lam, ridge_eps))
            w_raw = np.einsum("nij,nj,nkj->nik", vec, inv_s, vec)
            blend = np.minimum(1.0, n_smp[idx].astype(np.float64) / max(1.0, float(warm_smp)))[:, None, None]
            w_nz = (1.0 - blend) * eye[None] + blend * w_raw
            out[idx, s0:s1, :] = np.einsum("nti,nij->ntj", xc[idx], w_nz).astype(np.float32)
        if is_torch:
            return torch.from_numpy(out).to(device=dev, dtype=torch.float32)
        return out


s80 = importlib.import_module("scripts.80_loso_eeg_truth_study")
s88 = importlib.import_module("scripts.88_multilag_onset_aad")

HORIZONS_64HZ: tuple[int, ...] = (128, 320, 640)  # 2s, 5s, 10s
HORIZON_PROBS: tuple[float, ...] = (0.25, 0.30, 0.45)


def _fast_null_hinges(
    head: Any,
    brain_enc: torch.Tensor,
    audio_pos: torch.Tensor,
    subj_b: torch.Tensor,
    trial_b: torch.Tensor,
    gen: torch.Generator,
    margin: float = 0.5,
) -> torch.Tensor:
    """Zero-sync GPU-vectorized trial-disjoint `null_hinges`."""
    bsz = brain_enc.shape[0]
    neg_valid = (subj_b[:, None] == subj_b[None, :]) & (trial_b[:, None] != trial_b[None, :])
    has_neg = neg_valid.any(dim=1)
    rand_w = torch.where(neg_valid, torch.rand((bsz, bsz), generator=gen, device=brain_enc.device), -1.0)
    neg_idx = rand_w.argmax(dim=1)

    s_real = head.score_from_corr(head.corr(brain_enc, audio_pos))
    zero_term = F.softplus(margin - s_real).mean()
    s_perm = head.score_from_corr(head.corr(brain_enc[neg_idx], audio_pos))
    perm_vec = F.softplus(s_perm - s_real + margin)
    perm_term = (perm_vec * has_neg.float()).sum() / has_neg.float().sum().clamp(min=1.0)
    return zero_term + perm_term


def _conformer_l3_loss(
    model: CausalConformerAADNet,
    out: dict[str, Any],
    yp_slot: torch.Tensor,
    y_canon: torch.Tensor,
    subj_b: torch.Tensor,
    subj_idx_b: torch.Tensor,
    trial_b: torch.Tensor,
    gen: torch.Generator,
    *,
    adv_subj_weight: float = 0.2,
) -> torch.Tensor:
    device = yp_slot.device
    bsz = yp_slot.shape[0]
    row_idx = torch.arange(bsz, device=device)

    loss = torch.zeros((), device=device, dtype=torch.float32)
    loss = loss + 0.3 * F.cross_entropy(out["couple_logits"].float(), yp_slot, label_smoothing=0.05)

    for name in model.BRANCH_NAMES:
        br = model.branches[name]
        s_m = out["branch_logits"][name].float()
        f_m = out["branch_fused_logits"][name].float()
        sp_m = out["branch_spk_logits"][name].float()
        adv_m = out["branch_adv_logits"][name].float()

        loss = loss + F.cross_entropy(f_m, yp_slot, label_smoothing=0.1)
        loss = loss + 0.3 * F.cross_entropy(s_m, yp_slot, label_smoothing=0.05)
        loss = loss + 0.3 * F.cross_entropy(sp_m, y_canon)
        loss = loss + 0.3 * F.cross_entropy(adv_m, yp_slot)

        with torch.amp.autocast("cuda", enabled=False):
            b_enc = out["branch_brain"][name].float()
            a_pos = out["branch_aud"][name][row_idx, yp_slot].float()
            l_clip = contrastive(br.head, b_enc, a_pos, subj_b, trial_id=trial_b)
            l_null = _fast_null_hinges(br.head, b_enc, a_pos, subj_b, trial_b, gen, margin=0.5)
            l_vic = anti_collapse(b_enc)
            loss = loss + 1.0 * l_clip + 0.5 * l_null + 0.1 * l_vic

    if float(adv_subj_weight) > 0.0 and "subj_adv_logits" in out:
        loss = loss + float(adv_subj_weight) * F.cross_entropy(out["subj_adv_logits"].float(), subj_idx_b)
    return loss


def _train_conformer_fold(
    *,
    eeg_dev: torch.Tensor,
    aud_bkmt_dev: torch.Tensor,
    y_dev: torch.Tensor,
    subj_dev: torch.Tensor,
    subj_idx_dev: torch.Tensor,
    trial_dev: torch.Tensor,
    subjects_np: np.ndarray,
    tr_idx: np.ndarray,
    va_idx: np.ndarray,
    te_idx: np.ndarray,
    n_classes: int = 4,
    n_subjects: int = 20,
    cuda_stream: Any = None,
    epochs: int = 36,
    patience: int = 9,
    batch_size: int = 32,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    adv_subj_weight: float = 0.2,
    seed: int = 42,
) -> tuple[dict[int, np.ndarray], dict[str, torch.Tensor], dict[str, float]]:
    device = eeg_dev.device
    use_cuda = device.type == "cuda"
    stream_ctx = torch.cuda.stream(cuda_stream) if (use_cuda and cuda_stream is not None) else nullcontext()

    with stream_ctx:
        gen = torch.Generator(device=device)
        gen.manual_seed(int(seed))
        torch.manual_seed(int(seed))

        model = CausalConformerAADNet(
            n_eeg_ch=int(eeg_dev.shape[-1]),
            audio_n_bands=int(aud_bkmt_dev.shape[2]),
            n_classes=int(n_classes),
            n_subjects=int(n_subjects),
        ).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=float(lr), weight_decay=float(weight_decay))
        sch = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", factor=0.5, patience=4, min_lr=1e-5)
        scaler = torch.amp.GradScaler("cuda", enabled=use_cuda)

        va_t = torch.from_numpy(va_idx).to(device=device, dtype=torch.long, non_blocking=use_cuda)
        te_t = torch.from_numpy(te_idx).to(device=device, dtype=torch.long, non_blocking=use_cuda)
        va_y = y_dev[va_t]

        best_score = (-1e9, -1e9)
        best_ep = 0
        best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        bad = 0

        for ep in range(1, int(epochs) + 1):
            model.train()
            rng_ep = np.random.default_rng(int(seed) * 1009 + ep)
            flat_np, offsets = s88._build_subject_batches(tr_idx, subjects_np, int(batch_size), rng_ep)
            flat_gpu = torch.from_numpy(flat_np).to(device=device, dtype=torch.long, non_blocking=use_cuda)
            adv_lam = min(1.0, float(ep) / max(1.0, 0.25 * float(epochs)))

            for s0, s1 in offsets:
                b = flat_gpu[s0:s1]
                bsz = b.numel()
                t_h = int(rng_ep.choice(HORIZONS_64HZ, p=HORIZON_PROBS))
                eb = eeg_dev[b, :t_h, :]
                ab = aud_bkmt_dev[b, :, :, :t_h]
                yb = y_dev[b]

                slot_perm = torch.argsort(torch.rand((bsz, n_classes), generator=gen, device=device), dim=1)
                inv_perm = torch.argsort(slot_perm, dim=1)
                ab_p = torch.gather(ab, 1, slot_perm.view(bsz, n_classes, 1, 1).expand_as(ab))
                yp = inv_perm[torch.arange(bsz, device=device), yb]

                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_cuda):
                    out = model.forward_detailed(
                        eb.float(),
                        ab_p.float(),
                        spk_of_slot=slot_perm,
                        subj_ids=subj_dev[b],
                        adv_lam=adv_lam,
                        include_train_heads=True,
                    )
                    loss = _conformer_l3_loss(
                        model,
                        out,
                        yp,
                        yb,
                        subj_dev[b],
                        subj_idx_dev[b],
                        trial_dev[b],
                        gen,
                        adv_subj_weight=adv_subj_weight,
                    )

                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()

            model.eval()
            accs: list[float] = []
            ces: list[float] = []
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_cuda):
                for t_h in HORIZONS_64HZ:
                    outs_h = [
                        model(
                            eeg_dev[va_t[s0 : s0 + 128], :t_h].float(),
                            aud_bkmt_dev[va_t[s0 : s0 + 128], :, :, :t_h].float(),
                        ).float()
                        for s0 in range(0, va_t.numel(), 128)
                    ]
                    lg_h = torch.cat(outs_h, dim=0)
                    accs.append(float((lg_h.argmax(dim=1) == va_y).float().mean().item()))
                    ces.append(float(F.cross_entropy(lg_h, va_y).item()))

            mean_acc = sum(accs) / len(HORIZONS_64HZ)
            mean_ce = sum(ces) / len(HORIZONS_64HZ)
            sch.step(mean_acc)
            sc = (round(mean_acc, 5), -mean_ce)
            if sc > best_score:
                best_score = sc
                best_ep = ep
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
                bad = 0
            else:
                bad += 1
                if bad >= int(patience):
                    break

        model.load_state_dict(best_state)
        model.eval()

        te_by_h: dict[int, np.ndarray] = {}
        zero_max = 0.0
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_cuda):
            for t_h in HORIZONS_64HZ:
                outs = [
                    model(
                        eeg_dev[te_t[s0 : s0 + 128], :t_h].float(),
                        aud_bkmt_dev[te_t[s0 : s0 + 128], :, :, :t_h].float(),
                    ).float()
                    for s0 in range(0, te_t.numel(), 128)
                ]
                te_by_h[t_h] = torch.cat(outs, dim=0).detach().cpu().numpy().astype(np.float32)

                z_chk = te_t[: min(16, te_t.numel())]
                z_lg = model(
                    torch.zeros_like(eeg_dev[z_chk, :t_h].float()),
                    aud_bkmt_dev[z_chk, :, :, :t_h].float(),
                ).float()
                zero_max = max(zero_max, float(z_lg.abs().max().item()))

        if zero_max > 1e-6:
            raise AssertionError(f"Zero-EEG neutrality violated: max={zero_max:.3e}")

        cpu_state = {k: v.detach().cpu() for k, v in best_state.items()}
        if use_cuda and cuda_stream is not None:
            cuda_stream.synchronize()
        return te_by_h, cpu_state, {"best_ep": float(best_ep), "val_acc": float(best_score[0]), "zero_max": zero_max}


def _eval_ckpt_horizons(
    ckpt_p: Path,
    eeg_d: torch.Tensor,
    aud_d: torch.Tensor,
    te_idx: np.ndarray,
    dev_t: torch.device,
    *,
    n_classes: int,
    n_subjects: int,
) -> dict[int, np.ndarray]:
    st_cpu = torch.load(str(ckpt_p), map_location="cpu", weights_only=True)
    m_eval = CausalConformerAADNet(
        n_eeg_ch=int(eeg_d.shape[-1]),
        audio_n_bands=int(aud_d.shape[2]),
        n_classes=int(n_classes),
        n_subjects=int(n_subjects),
    ).to(dev_t)
    m_eval.load_state_dict(st_cpu)
    m_eval.eval()
    te_t = torch.from_numpy(te_idx).to(device=dev_t, dtype=torch.long)
    te_h: dict[int, np.ndarray] = {}
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16, enabled=(dev_t.type == "cuda")):
        for t_h in HORIZONS_64HZ:
            te_h[t_h] = (
                torch.cat(
                    [
                        m_eval(
                            eeg_d[te_t[s0 : s0 + 128], :t_h].float(),
                            aud_d[te_t[s0 : s0 + 128], :, :, :t_h].float(),
                        ).float()
                        for s0 in range(0, te_t.numel(), 128)
                    ],
                    dim=0,
                )
                .detach()
                .cpu()
                .numpy()
                .astype(np.float32)
            )
    return te_h


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="V3 CausalConformerAADNet Multi-Horizon LOTO & LOSO Trainer")
    p.add_argument("--b2-npz", type=Path, required=True)
    p.add_argument("--oof-npz", type=Path, default=None)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, default=REPO_ROOT / "outputs" / "v3_conformer_eeg_aad")
    p.add_argument("--regime", choices=["loto", "loso", "both"], default="loto")
    p.add_argument("--calibrate", action="store_true", help="Apply causal_whiten_batch_64hz to EEG")
    p.add_argument("--seeds", type=str, default="42,100,2026")
    p.add_argument("--epochs", type=int, default=36)
    p.add_argument("--patience", type=int, default=9)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--adv-subj-weight", type=float, default=0.2)
    p.add_argument("--streams-per-gpu", type=int, default=2)
    p.add_argument("--resume", action="store_true", help="Reuse existing checkpoints in --out-dir/checkpoints")
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args(argv)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = args.out_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    prev_threads = torch.get_num_threads()
    if torch.cuda.is_available():
        torch.set_num_threads(1)
        torch.backends.cudnn.benchmark = False
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    t_all = time.perf_counter()
    try:
        with np.load(str(args.b2_npz), allow_pickle=True) as z:
            eeg_np = np.asarray(z["eeg"], dtype=np.float32)
            aud_np = np.asarray(z["audio" if "audio" in z.files else "aud"], dtype=np.float32)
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

        if args.calibrate:
            s80._log("Applying strictly causal subject whitening (causal_whiten_batch_64hz)...")
            eeg_np = np.asarray(causal_whiten_batch_64hz(eeg_np), dtype=np.float32)

        manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
        folds = manifest["folds"]
        seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
        epochs, patience = (2, 2) if args.smoke else (int(args.epochs), int(args.patience))
        if args.smoke:
            folds = folds[:1]
            seeds = seeds[:1]

        uniq_subjs = sorted(int(s) for s in np.unique(subjects))
        subj_to_idx = {s: i for i, s in enumerate(uniq_subjs)}
        subj_idx_np = np.array([subj_to_idx[int(s)] for s in subjects], dtype=np.int64)
        n_subjects = max(20, len(uniq_subjs))
        n_classes = int(aud_np.shape[1])

        devices = [f"cuda:{i}" for i in range(torch.cuda.device_count())] if torch.cuda.is_available() else ["cpu"]
        aud_bkmt = np.ascontiguousarray(np.transpose(aud_np, (0, 1, 3, 2)))  # (N, K, M, T)

        vram_banks: dict[str, tuple[torch.Tensor, ...]] = {}
        worker_slots: list[tuple[str, Any]] = []
        for d in devices:
            dev = torch.device(d)
            dt = torch.float16 if dev.type == "cuda" else torch.float32
            vram_banks[d] = (
                torch.from_numpy(np.ascontiguousarray(eeg_np)).to(device=dev, dtype=dt),
                torch.from_numpy(aud_bkmt).to(device=dev, dtype=dt),
                torch.from_numpy(np.ascontiguousarray(y_all)).to(device=dev, dtype=torch.long),
                torch.from_numpy(np.ascontiguousarray(subjects)).to(device=dev, dtype=torch.long),
                torch.from_numpy(np.ascontiguousarray(subj_idx_np)).to(device=dev, dtype=torch.long),
                torch.from_numpy(np.ascontiguousarray(trial_ids)).to(device=dev, dtype=torch.long),
            )
            if dev.type == "cuda":
                for _ in range(max(1, int(args.streams_per_gpu))):
                    worker_slots.append((d, torch.cuda.Stream(device=dev)))
            else:
                worker_slots.append((d, None))

        oof_payload: dict[str, Any] = {}
        loto_metrics: dict[str, Any] = {}
        loso_metrics: dict[str, Any] = {}

        if args.regime in ("loto", "both"):
            jobs = [(si, fi) for si in range(len(seeds)) for fi in range(len(folds))]
            ea_by_h = {h: np.zeros((len(seeds), len(y_all), n_classes), dtype=np.float32) for h in HORIZONS_64HZ}
            te_mask = np.zeros(len(y_all), dtype=bool)
            for f_obj in folds:
                te_mask[np.asarray(f_obj["outer_test_gidx"], dtype=np.int64)] = True

            done_jobs: list[int] = []
            t_loto = time.perf_counter()

            def _loto_job(j_idx: int, dev_str: str, stream_obj: Any) -> None:
                tf0 = time.perf_counter()
                si, f_idx = jobs[j_idx]
                sv = seeds[si]
                f_obj = folds[f_idx]
                fold_id = int(f_obj["fold"])
                tr_idx = np.asarray(f_obj["train_gidx" if "train_gidx" in f_obj else "train_52_gidx"], dtype=np.int64)
                va_idx = np.asarray(f_obj["inner_val_gidx" if "inner_val_gidx" in f_obj else "val_12_gidx"], dtype=np.int64)
                te_idx = np.asarray(f_obj["outer_test_gidx"], dtype=np.int64)

                eeg_d, aud_d, y_d, subj_d, subj_idx_d, trial_d = vram_banks[dev_str]
                ckpt_p = ckpt_dir / f"conformer_s{sv}_fold{fold_id:02d}.pt"
                if args.resume and ckpt_p.is_file():
                    te_h = _eval_ckpt_horizons(
                        ckpt_p, eeg_d, aud_d, te_idx, torch.device(dev_str),
                        n_classes=n_classes, n_subjects=n_subjects,
                    )
                    diag = {"best_ep": 0.0, "zero_max": 0.0}
                else:
                    te_h, st, diag = _train_conformer_fold(
                        eeg_dev=eeg_d,
                        aud_bkmt_dev=aud_d,
                        y_dev=y_d,
                        subj_dev=subj_d,
                        subj_idx_dev=subj_idx_d,
                        trial_dev=trial_d,
                        subjects_np=subjects,
                        tr_idx=tr_idx,
                        va_idx=va_idx,
                        te_idx=te_idx,
                        n_classes=n_classes,
                        n_subjects=n_subjects,
                        cuda_stream=stream_obj,
                        epochs=epochs,
                        patience=patience,
                        batch_size=args.batch_size,
                        lr=args.lr,
                        weight_decay=args.weight_decay,
                        adv_subj_weight=args.adv_subj_weight,
                        seed=sv + f_idx,
                    )
                    torch.save(st, ckpt_p)
                for h in HORIZONS_64HZ:
                    ea_by_h[h][si, te_idx] = te_h[h]
                done_jobs.append(j_idx)
                m10 = s80.compute_4way_and_2way_metrics(te_h[640], y_all[te_idx], subjects[te_idx], trial_ids[te_idx])
                m2 = s80.compute_4way_and_2way_metrics(te_h[128], y_all[te_idx], subjects[te_idx], trial_ids[te_idx])
                el = time.perf_counter() - t_loto
                eta = (el / max(1, len(done_jobs))) * (len(jobs) - len(done_jobs))
                s80._log(
                    f"LOTO {len(done_jobs):2d}/{len(jobs)} [s={sv} f={fold_id}] ({dev_str}, {time.perf_counter()-tf0:.1f}s) | "
                    f"2s={m2['acc_4way_10s']:.4f} 10s={m10['acc_4way_10s']:.4f} zero={diag['zero_max']:.1e} | ETA ~{eta:.0f}s"
                )

            s80._log(f"LOTO CausalConformerAADNet ({len(jobs)} jobs across {devices})")
            s88._run_jobs_dynamic(len(jobs), worker_slots, _loto_job)

            ea_ens = {h: ea_by_h[h].mean(axis=0) for h in HORIZONS_64HZ}
            loto_metrics = {
                f"{h}_samples": s80.compute_4way_and_2way_metrics(
                    ea_ens[h][te_mask], y_all[te_mask], subjects[te_mask], trial_ids[te_mask]
                )
                for h in HORIZONS_64HZ
            }
            oof_payload.update(
                {
                    "ea_128": ea_ens[128],
                    "ea_320": ea_ens[320],
                    "ea_640": ea_ens[640],
                    "te_mask": te_mask,
                }
            )

        if args.regime in ("loso", "both"):
            loso_subjs = uniq_subjs[:1] if args.smoke else uniq_subjs
            n_subj_total = len(uniq_subjs)
            loso_jobs = [(si, s_idx) for si in range(len(seeds)) for s_idx in range(len(loso_subjs))]
            loso_by_h = {h: np.zeros((len(seeds), len(y_all), n_classes), dtype=np.float32) for h in HORIZONS_64HZ}
            loso_mask = np.zeros(len(y_all), dtype=bool)
            for s_test in loso_subjs:
                loso_mask[subjects == s_test] = True

            done_loso: list[int] = []
            t_loso = time.perf_counter()

            def _loso_job(j_idx: int, dev_str: str, stream_obj: Any) -> None:
                tf0 = time.perf_counter()
                si, s_pos = loso_jobs[j_idx]
                sv = seeds[si]
                s_test = loso_subjs[s_pos]
                orig_idx = uniq_subjs.index(s_test)
                n_val_s = 2 if n_subj_total >= 6 else 1
                val_subjs = {uniq_subjs[(orig_idx + 1 + k) % n_subj_total] for k in range(n_val_s)}
                te_idx = np.where(subjects == s_test)[0]
                va_idx = np.where(np.isin(subjects, list(val_subjs)))[0]
                tr_idx = np.where((subjects != s_test) & (~np.isin(subjects, list(val_subjs))))[0]
                s80.verify_disjoint_indices(tr_idx, va_idx, te_idx, subjects, require_content_disjoint=False)

                eeg_d, aud_d, y_d, subj_d, subj_idx_d, trial_d = vram_banks[dev_str]
                ckpt_p = ckpt_dir / f"conformer_loso_s{sv}_S{s_test:02d}.pt"
                if args.resume and ckpt_p.is_file():
                    te_h = _eval_ckpt_horizons(
                        ckpt_p, eeg_d, aud_d, te_idx, torch.device(dev_str),
                        n_classes=n_classes, n_subjects=n_subjects,
                    )
                    diag = {"best_ep": 0.0, "zero_max": 0.0}
                else:
                    te_h, st, diag = _train_conformer_fold(
                        eeg_dev=eeg_d,
                        aud_bkmt_dev=aud_d,
                        y_dev=y_d,
                        subj_dev=subj_d,
                        subj_idx_dev=subj_idx_d,
                        trial_dev=trial_d,
                        subjects_np=subjects,
                        tr_idx=tr_idx,
                        va_idx=va_idx,
                        te_idx=te_idx,
                        n_classes=n_classes,
                        n_subjects=n_subjects,
                        cuda_stream=stream_obj,
                        epochs=epochs,
                        patience=patience,
                        batch_size=args.batch_size,
                        lr=args.lr,
                        weight_decay=args.weight_decay,
                        adv_subj_weight=args.adv_subj_weight,
                        seed=sv + 700 + s_test * 13,
                    )
                    torch.save(st, ckpt_p)
                for h in HORIZONS_64HZ:
                    loso_by_h[h][si, te_idx] = te_h[h]
                done_loso.append(j_idx)
                m10 = s80.compute_4way_and_2way_metrics(te_h[640], y_all[te_idx], subjects[te_idx], trial_ids[te_idx])
                m2 = s80.compute_4way_and_2way_metrics(te_h[128], y_all[te_idx], subjects[te_idx], trial_ids[te_idx])
                el = time.perf_counter() - t_loso
                eta = (el / max(1, len(done_loso))) * (len(loso_jobs) - len(done_loso))
                s80._log(
                    f"LOSO {len(done_loso):2d}/{len(loso_jobs)} [s={sv} S{s_test:02d}] ({dev_str}, {time.perf_counter()-tf0:.1f}s) | "
                    f"2s={m2['acc_4way_10s']:.4f} 10s={m10['acc_4way_10s']:.4f} zero={diag['zero_max']:.1e} | ETA ~{eta:.0f}s"
                )

            s80._log(f"LOSO CausalConformerAADNet ({len(loso_jobs)} jobs across {devices})")
            s88._run_jobs_dynamic(len(loso_jobs), worker_slots, _loso_job)

            loso_ens = {h: loso_by_h[h].mean(axis=0) for h in HORIZONS_64HZ}
            loso_metrics = {
                f"{h}_samples": s80.compute_4way_and_2way_metrics(
                    loso_ens[h][loso_mask], y_all[loso_mask], subjects[loso_mask], trial_ids[loso_mask]
                )
                for h in HORIZONS_64HZ
            }
            if args.regime == "loso":
                oof_payload.update(
                    {
                        "ea_128": loso_ens[128],
                        "ea_320": loso_ens[320],
                        "ea_640": loso_ens[640],
                        "te_mask": loso_mask,
                    }
                )
            else:
                oof_payload.update(
                    {
                        "loso_ea_128": loso_ens[128],
                        "loso_ea_320": loso_ens[320],
                        "loso_ea_640": loso_ens[640],
                        "loso_te_mask": loso_mask,
                    }
                )

        np.savez_compressed(str(args.out_dir / "v3_conformer_mh_oof.npz"), **oof_payload)

        param_count = sum(p.numel() for p in CausalConformerAADNet(n_classes=n_classes, n_subjects=n_subjects).parameters())
        summary = {
            "smoke": bool(args.smoke),
            "regime": args.regime,
            "calibrated": bool(args.calibrate),
            "seeds": seeds,
            "adv_subj_weight": float(args.adv_subj_weight),
            "param_count": int(param_count),
            "loto": loto_metrics,
            "loso": loso_metrics,
            "elapsed_sec": round(time.perf_counter() - t_all, 1),
        }
        (args.out_dir / "v3_conformer_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

        print("\n=== V3 CAUSAL CONFORMER EEG AAD ===")
        for label, met in (("LOTO", loto_metrics), ("LOSO", loso_metrics)):
            if not met:
                continue
            for h, sec in ((128, "2s"), (320, "5s"), (640, "10s")):
                m = met[f"{h}_samples"]
                print(f"  [{label}] {sec:3s} | 4w={m['acc_4way_10s']:.4f} 2w={m['acc_2way_10s']:.4f}")
    finally:
        torch.set_num_threads(prev_threads)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
