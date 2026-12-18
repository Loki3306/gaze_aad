"""Multi-Horizon (`2s + 5s + 10s`) Lightweight `Gammatone + Causal Onset` + Multimodal Selector.

Stage 1 (EEG+Audio, ~20k params, iOS/real-time ready, zero WavLM):
  Trains 3-seed (`42, 100, 2026`) x 5-fold LOTO `GammatoneOnsetAADNet` with `SubjectBatchSampler`
  + `L3` trial-disjoint CLIP + `null_hinges` + FP32 VICReg across random causal horizons
  `T in {128 (2s), 320 (5s), 640 (10s)}`. Saves checkpoints + `2s/5s/10s` OOF logits.

Stage 2 (Multimodal `EEG + Gaze + IMU` Fast-Lock Selector):
  Computes causal `rel_feats` (14-dim) and `rel_seq` (9-dim) at `2s`, `5s`, and `10s`, and trains
  `DynamicCandidateAADNet` jointly on all 3 horizons (`5-fold LOTO`), saving
  `dynamic_candidate_mh_fold{0..4}.pt` and reporting `2s`, `5s`, `10s` accuracy (`4w` & `2w`).

Usage:
  python -u scripts/90_multihorizon_gammatone_onset_aad.py --b2-npz ... --oof-npz ... --manifest ... --smoke
  python -u scripts/90_multihorizon_gammatone_onset_aad.py --b2-npz ... --oof-npz ... --manifest ... --imu-npz ... --gaze-npz ...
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

from src.data.imu_sequence_builder import ACC_SCALE_MPS2, GYRO_SCALE_DPS
from src.models.dynamic_candidate_aad import DynamicCandidateAADNet
from src.models.gammatone_onset_aad import GammatoneOnsetAADNet
from src.models.maestro_losses import anti_collapse, contrastive
from src.preprocessing.candidate_relative_geometry import (
    MAESTRO_SPEAKER_AZIMUTH_DEG,
    azimuth_deg_to_head_unit_vec,
    compute_candidate_relative_features,
    compute_candidate_relative_sequence,
    extract_headset_gaze_unit_vectors,
)

s80 = importlib.import_module("scripts.80_loso_eeg_truth_study")
s81 = importlib.import_module("scripts.81_full_6mod_loto_loso_dd_benchmark")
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
    """Zero-sync GPU-vectorized trial-disjoint `null_hinges` (eliminates `torch.nonzero` syncs)."""
    bsz = brain_enc.shape[0]
    neg_valid = (subj_b[:, None] == subj_b[None, :]) & (trial_b[:, None] != trial_b[None, :])
    has_neg = neg_valid.any(dim=1)
    rand_w = torch.where(neg_valid, torch.rand((bsz, bsz), generator=gen, device=brain_enc.device), -1.0)
    neg_idx = rand_w.argmax(dim=1)

    s_real = head.score_from_corr(head.corr(brain_enc, audio_pos))
    zero_term = F.softplus(margin - s_real).mean()  # corr(0, a) == 0 -> s_zero == 0
    s_perm = head.score_from_corr(head.corr(brain_enc[neg_idx], audio_pos))
    perm_vec = F.softplus(s_perm - s_real + margin)
    perm_term = (perm_vec * has_neg.float()).sum() / has_neg.float().sum().clamp(min=1.0)
    return zero_term + perm_term


def _go_l3_loss(
    model: GammatoneOnsetAADNet,
    out: dict[str, Any],
    yp_slot: torch.Tensor,
    y_canon: torch.Tensor,
    subj_b: torch.Tensor,
    trial_b: torch.Tensor,
    gen: torch.Generator,
) -> torch.Tensor:
    device = yp_slot.device
    bsz = yp_slot.shape[0]
    row_idx = torch.arange(bsz, device=device)

    loss = torch.zeros((), device=device, dtype=torch.float32)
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
    return loss


def _train_go_fold(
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
    epochs: int = 36,
    patience: int = 9,
    batch_size: int = 32,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    seed: int = 42,
) -> tuple[dict[int, np.ndarray], dict[str, torch.Tensor], dict[str, float]]:
    device = eeg_dev.device
    use_cuda = device.type == "cuda"
    stream_ctx = torch.cuda.stream(cuda_stream) if (use_cuda and cuda_stream is not None) else nullcontext()

    with stream_ctx:
        gen = torch.Generator(device=device)
        gen.manual_seed(int(seed))
        torch.manual_seed(int(seed))

        model = GammatoneOnsetAADNet().to(device)
        branch_opts = {
            n: torch.optim.AdamW(model.branches[n].parameters(), lr=float(lr), weight_decay=float(weight_decay))
            for n in model.BRANCH_NAMES
        }
        schs = {
            n: torch.optim.lr_scheduler.ReduceLROnPlateau(branch_opts[n], mode="max", factor=0.5, patience=4, min_lr=1e-5)
            for n in model.BRANCH_NAMES
        }
        scaler = torch.amp.GradScaler("cuda", enabled=use_cuda)

        va_t = torch.from_numpy(va_idx).to(device=device, dtype=torch.long, non_blocking=use_cuda)
        te_t = torch.from_numpy(te_idx).to(device=device, dtype=torch.long, non_blocking=use_cuda)
        va_y = y_dev[va_t]

        best_score = {n: (-1e9, -1e9) for n in model.BRANCH_NAMES}
        best_ep = {n: 0 for n in model.BRANCH_NAMES}
        best_state = {
            n: {k: v.detach().clone() for k, v in model.branches[n].state_dict().items()}
            for n in model.BRANCH_NAMES
        }
        bad = {n: 0 for n in model.BRANCH_NAMES}

        for ep in range(1, int(epochs) + 1):
            model.train()
            rng_ep = np.random.default_rng(int(seed) * 1009 + ep)
            flat_np, offsets = s88._build_subject_batches(tr_idx, subjects_np, int(batch_size), rng_ep)
            flat_gpu = torch.from_numpy(flat_np).to(device=device, dtype=torch.long, non_blocking=use_cuda)

            for s0, s1 in offsets:
                b = flat_gpu[s0:s1]
                bsz = b.numel()
                t_h = int(rng_ep.choice(HORIZONS_64HZ, p=HORIZON_PROBS))
                eb = eeg_dev[b, :t_h, :]
                ab = aud_bkmt_dev[b, :, :, :t_h]
                yb = y_dev[b]

                slot_perm = torch.argsort(torch.rand((bsz, 4), generator=gen, device=device), dim=1)
                inv_perm = torch.argsort(slot_perm, dim=1)
                ab_p = torch.gather(ab, 1, slot_perm.view(bsz, 4, 1, 1).expand_as(ab))
                yp = inv_perm[torch.arange(bsz, device=device), yb]

                for bo in branch_opts.values():
                    bo.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_cuda):
                    out = model.forward_detailed(eb.float(), ab_p.float(), spk_of_slot=slot_perm, include_train_heads=True)
                    loss = _go_l3_loss(model, out, yp, yb, subj_dev[b], trial_dev[b], gen)

                scaler.scale(loss).backward()
                for n, bo in branch_opts.items():
                    scaler.unscale_(bo)
                    torch.nn.utils.clip_grad_norm_(model.branches[n].parameters(), 1.0)
                    scaler.step(bo)
                scaler.update()

            # Multi-horizon inner_val selection (average acc across 2s, 5s, 10s)
            model.eval()
            br_accs: dict[str, list[float]] = {n: [] for n in model.BRANCH_NAMES}
            br_ces: dict[str, list[float]] = {n: [] for n in model.BRANCH_NAMES}
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_cuda):
                for t_h in HORIZONS_64HZ:
                    outs_n: dict[str, list[torch.Tensor]] = {n: [] for n in model.BRANCH_NAMES}
                    for s0 in range(0, va_t.numel(), 128):
                        idx = va_t[s0 : s0 + 128]
                        det = model.forward_detailed(eeg_dev[idx, :t_h].float(), aud_bkmt_dev[idx, :, :, :t_h].float())
                        for n in model.BRANCH_NAMES:
                            outs_n[n].append(det["branch_logits"][n].float())
                    for n in model.BRANCH_NAMES:
                        lg_n = torch.cat(outs_n[n], dim=0)
                        br_accs[n].append(float((lg_n.argmax(dim=1) == va_y).float().mean().item()))
                        br_ces[n].append(float(F.cross_entropy(lg_n, va_y).item()))

            for n in model.BRANCH_NAMES:
                mean_acc = sum(br_accs[n]) / len(HORIZONS_64HZ)
                mean_ce = sum(br_ces[n]) / len(HORIZONS_64HZ)
                schs[n].step(mean_acc)
                sc_n = (round(mean_acc, 5), -mean_ce)
                if sc_n > best_score[n]:
                    best_score[n] = sc_n
                    best_ep[n] = ep
                    best_state[n] = {k: v.detach().clone() for k, v in model.branches[n].state_dict().items()}
                    bad[n] = 0
                else:
                    bad[n] += 1

            if all(bad[n] >= int(patience) for n in model.BRANCH_NAMES):
                break

        for n in model.BRANCH_NAMES:
            model.branches[n].load_state_dict(best_state[n])
        model.eval()

        te_by_h: dict[int, np.ndarray] = {}
        zero_max = 0.0
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_cuda):
            for t_h in HORIZONS_64HZ:
                outs = [
                    model(eeg_dev[te_t[s0 : s0 + 128], :t_h].float(), aud_bkmt_dev[te_t[s0 : s0 + 128], :, :, :t_h].float()).float()
                    for s0 in range(0, te_t.numel(), 128)
                ]
                te_by_h[t_h] = torch.cat(outs, dim=0).detach().cpu().numpy().astype(np.float32)

                z_chk = te_t[: min(16, te_t.numel())]
                z_lg = model(
                    torch.zeros_like(eeg_dev[z_chk, :t_h].float()),
                    aud_bkmt_dev[z_chk, :, :, :t_h].float(),
                ).float()
                zero_max = max(zero_max, float(z_lg.abs().max().item()))

        if zero_max > 1e-5:
            raise AssertionError(f"Zero-EEG neutrality violated: max={zero_max:.3e}")

        cpu_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
        if use_cuda and cuda_stream is not None:
            cuda_stream.synchronize()
        return te_by_h, cpu_state, {"best_ep": float(best_ep["gammatone"]), "zero_max": zero_max}


def _compute_multimodal_horizon_tensors(
    seq_c: np.ndarray,
    imu_s: np.ndarray,
    imu_f: np.ndarray,
    has_imu: np.ndarray,
    t_h: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute `(rel_feats (N, 4, 14), rel_seq (N, 4, 9, T_h//4))` for causal horizon `[:t_h]`."""
    sc = seq_c[:, :t_h]
    imf = imu_f[:, :t_h]
    ims = imu_s[:, :t_h]
    g_unit, g_val = extract_headset_gaze_unit_vectors(sc)
    n_win = len(sc)
    c_dirs = np.broadcast_to(
        azimuth_deg_to_head_unit_vec(np.array(MAESTRO_SPEAKER_AZIMUTH_DEG, dtype=np.float32))[None],
        (n_win, 4, 3),
    ).copy()
    doa_c = np.ones((n_win, 4), dtype=np.float32)
    ig = np.deg2rad(
        imf[:, :, [s81._F_IDX["gx_corr_s"], s81._F_IDX["gy_corr_s"], s81._F_IDX["gz_corr_s"]]] * float(GYRO_SCALE_DPS)
    ).astype(np.float32)
    ia = (
        imf[:, :, [s81._F_IDX["acc_dyn_x_s"], s81._F_IDX["acc_dyn_y_s"], s81._F_IDX["acc_dyn_z_s"]]] * float(ACC_SCALE_MPS2)
    ).astype(np.float32)
    iv = (ims[:, :, s81._S_IDX["sample_valid"]] > 0.5).astype(np.float32)
    iv[~has_imu] = 0.0

    rel_np = compute_candidate_relative_features(
        torch.from_numpy(g_unit),
        torch.from_numpy(g_val.astype(np.float32)),
        torch.from_numpy(c_dirs),
        torch.from_numpy(doa_c),
        imu_gyro_head=torch.from_numpy(ig),
        imu_acc_head=torch.from_numpy(ia),
        imu_valid=torch.from_numpy(iv),
        fs=64.0,
    ).numpy().astype(np.float32)

    lp, rp = sc[:, :, s81._G_IDX["L_pupil"]], sc[:, :, s81._G_IDX["R_pupil"]]
    lpv, rpv = sc[:, :, s81._G_IDX["L_pupil_valid"]] > 0.5, sc[:, :, s81._G_IDX["R_pupil_valid"]] > 0.5
    p_mean = np.where(lpv & rpv, 0.5 * (lp + rp), np.where(lpv, lp, np.where(rpv, rp, 0.0))).astype(np.float32)
    p_valid = (lpv | rpv).astype(np.float32)

    rel_seq_parts = [
        compute_candidate_relative_sequence(
            torch.from_numpy(g_unit[s0 : s0 + 2000]),
            torch.from_numpy(g_val[s0 : s0 + 2000].astype(np.float32)),
            torch.from_numpy(c_dirs[s0 : s0 + 2000]),
            torch.from_numpy(doa_c[s0 : s0 + 2000]),
            imu_gyro_head=torch.from_numpy(ig[s0 : s0 + 2000]),
            imu_acc_head=torch.from_numpy(ia[s0 : s0 + 2000]),
            imu_valid=torch.from_numpy(iv[s0 : s0 + 2000]),
            pupil_mean=torch.from_numpy(p_mean[s0 : s0 + 2000]),
            pupil_valid=torch.from_numpy(p_valid[s0 : s0 + 2000]),
            include_gaze_speed=True,
            fs=64.0,
            stride=4,
        ).numpy()
        for s0 in range(0, n_win, 2000)
    ]
    return rel_np, np.concatenate(rel_seq_parts, axis=0).astype(np.float32)


def _train_mh_selector_fold(
    *,
    ea_by_h_dev: dict[int, torch.Tensor],
    rel_by_h_dev: dict[int, torch.Tensor],
    rseq_by_h_dev: dict[int, torch.Tensor],
    imu_s_dev: torch.Tensor,
    imu_f_dev: torch.Tensor,
    has_imu_dev: torch.Tensor,
    y_dev: torch.Tensor,
    tr_idx: np.ndarray,
    va_idx: np.ndarray,
    te_idx: np.ndarray,
    cuda_stream: Any = None,
    epochs: int = 30,
    patience: int = 8,
    batch_size: int = 128,
    lr: float = 1e-3,
    seed: int = 42,
) -> tuple[dict[int, np.ndarray], dict[str, torch.Tensor]]:
    device = imu_s_dev.device
    use_cuda = device.type == "cuda"
    s_ctx = torch.cuda.stream(cuda_stream) if (use_cuda and cuda_stream is not None) else nullcontext()

    with s_ctx:
        torch.manual_seed(int(seed))
        gen = torch.Generator(device=device)
        gen.manual_seed(int(seed))

        rel_ch = int(rseq_by_h_dev[HORIZONS_64HZ[0]].shape[2])
        sel = DynamicCandidateAADNet(rel_dim=14, use_imu_encoder=True, use_rel_tcn=True, rel_seq_ch=rel_ch).to(device)
        opt = s80._make_fused_adamw(sel.parameters(), lr=lr, weight_decay=1e-4, use_cuda=use_cuda)
        scaler = torch.amp.GradScaler("cuda", enabled=use_cuda)

        tr_t = torch.from_numpy(tr_idx).to(device=device, dtype=torch.long)
        va_t = torch.from_numpy(va_idx).to(device=device, dtype=torch.long)
        te_t = torch.from_numpy(te_idx).to(device=device, dtype=torch.long)

        best_score = (-1.0, -1e9)
        best_state = {k: v.detach().clone() for k, v in sel.state_dict().items()}
        bad = 0
        n_tr = tr_t.numel()

        for ep in range(1, int(epochs) + 1):
            sel.train()
            rng_ep = np.random.default_rng(int(seed) * 977 + ep)
            perm = tr_t[torch.randperm(n_tr, generator=gen, device=device)]
            for s0 in range(0, n_tr, batch_size):
                b = perm[s0 : s0 + batch_size]
                t_h = int(rng_ep.choice(HORIZONS_64HZ, p=HORIZON_PROBS))
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_cuda):
                    out = sel(
                        ea_logits=ea_by_h_dev[t_h][b].float(),
                        rel_feats=rel_by_h_dev[t_h][b].float(),
                        rel_seq=rseq_by_h_dev[t_h][b].float(),
                        imu_slow=imu_s_dev[b, :t_h].float(),
                        imu_fast=imu_f_dev[b, :t_h].float(),
                        has_imu=has_imu_dev[b],
                    )
                    loss = F.cross_entropy(out["logits"].float(), y_dev[b])
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()

            sel.eval()
            accs, ces = [], []
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_cuda):
                for t_h in HORIZONS_64HZ:
                    va_lg = torch.cat(
                        [
                            sel(
                                ea_logits=ea_by_h_dev[t_h][va_t[s0 : s0 + 512]].float(),
                                rel_feats=rel_by_h_dev[t_h][va_t[s0 : s0 + 512]].float(),
                                rel_seq=rseq_by_h_dev[t_h][va_t[s0 : s0 + 512]].float(),
                                imu_slow=imu_s_dev[va_t[s0 : s0 + 512], :t_h].float(),
                                imu_fast=imu_f_dev[va_t[s0 : s0 + 512], :t_h].float(),
                                has_imu=has_imu_dev[va_t[s0 : s0 + 512]],
                            )["logits"].float()
                            for s0 in range(0, va_t.numel(), 512)
                        ],
                        dim=0,
                    )
                    accs.append(float((va_lg.argmax(dim=1) == y_dev[va_t]).float().mean().item()))
                    ces.append(float(F.cross_entropy(va_lg, y_dev[va_t]).item()))
            sc = (round(sum(accs) / len(accs), 5), -(sum(ces) / len(ces)))
            if sc > best_score:
                best_score = sc
                best_state = {k: v.detach().clone() for k, v in sel.state_dict().items()}
                bad = 0
            else:
                bad += 1
                if bad >= int(patience):
                    break

        sel.load_state_dict(best_state)
        sel.eval()
        te_by_h: dict[int, np.ndarray] = {}
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_cuda):
            for t_h in HORIZONS_64HZ:
                te_lg = torch.cat(
                    [
                        sel(
                            ea_logits=ea_by_h_dev[t_h][te_t[s0 : s0 + 512]].float(),
                            rel_feats=rel_by_h_dev[t_h][te_t[s0 : s0 + 512]].float(),
                            rel_seq=rseq_by_h_dev[t_h][te_t[s0 : s0 + 512]].float(),
                            imu_slow=imu_s_dev[te_t[s0 : s0 + 512], :t_h].float(),
                            imu_fast=imu_f_dev[te_t[s0 : s0 + 512], :t_h].float(),
                            has_imu=has_imu_dev[te_t[s0 : s0 + 512]],
                        )["logits"].float()
                        for s0 in range(0, te_t.numel(), 512)
                    ],
                    dim=0,
                )
                te_by_h[t_h] = te_lg.detach().cpu().numpy().astype(np.float32)
        cpu_state = {k: v.detach().cpu() for k, v in best_state.items()}
        if use_cuda and cuda_stream is not None:
            cuda_stream.synchronize()
        return te_by_h, cpu_state


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Multi-Horizon (2s+5s+10s) Gammatone+Onset & Multimodal Selector")
    p.add_argument("--b2-npz", type=Path, required=True)
    p.add_argument("--oof-npz", type=Path, required=True)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--imu-npz", type=Path, default=None)
    p.add_argument("--gaze-npz", type=Path, default=None)
    p.add_argument("--out-dir", type=Path, default=REPO_ROOT / "outputs" / "multihorizon_gammatone_onset")
    p.add_argument("--seeds", type=str, default="42,100,2026")
    p.add_argument("--epochs", type=int, default=36)
    p.add_argument("--patience", type=int, default=9)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--streams-per-gpu", type=int, default=3)
    p.add_argument("--resume", action="store_true", help="Reuse existing Stage 1 checkpoints in --out-dir")
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args(argv)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = args.out_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    prev_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    if torch.cuda.is_available():
        torch.backends.cudnn.benchmark = False
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    t_all = time.perf_counter()
    try:
        with np.load(str(args.b2_npz), allow_pickle=True) as z:
            eeg_np = np.asarray(z["eeg"], dtype=np.float32)
            aud_np = np.asarray(z["audio" if "audio" in z.files else "aud"], dtype=np.float32)
        with np.load(str(args.oof_npz), allow_pickle=True) as zo:
            y_all = np.asarray(zo["y_all"], dtype=np.int64)
            subjects = np.asarray(zo["subjects"], dtype=np.int64)
            trial_ids = np.asarray(zo["trial_ids"], dtype=np.int64)

        manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
        folds = manifest["folds"]
        seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
        epochs, patience = (2, 2) if args.smoke else (int(args.epochs), int(args.patience))
        if args.smoke:
            folds = folds[:1]
            seeds = seeds[:1]

        devices = [f"cuda:{i}" for i in range(torch.cuda.device_count())] if torch.cuda.is_available() else ["cpu"]
        aud_bkmt = np.ascontiguousarray(np.transpose(aud_np, (0, 1, 3, 2)))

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
                torch.from_numpy(np.ascontiguousarray(trial_ids)).to(device=dev, dtype=torch.long),
            )
            if dev.type == "cuda":
                for _ in range(max(1, int(args.streams_per_gpu))):
                    worker_slots.append((d, torch.cuda.Stream(device=dev)))
            else:
                for _ in range(min(4, max(1, (os.cpu_count() or 2) // 2))):
                    worker_slots.append((d, None))

        jobs = [(si, fi) for si in range(len(seeds)) for fi in range(len(folds))]
        ea_by_h = {h: np.zeros((len(seeds), len(y_all), 4), dtype=np.float32) for h in HORIZONS_64HZ}
        te_mask = np.zeros(len(y_all), dtype=bool)
        for f_obj in folds:
            te_mask[np.asarray(f_obj["outer_test_gidx"], dtype=np.int64)] = True

        done_jobs: list[int] = []
        t_s1 = time.perf_counter()

        def _s1_job(j_idx: int, dev_str: str, stream_obj: Any) -> None:
            tf0 = time.perf_counter()
            si, f_idx = jobs[j_idx]
            sv = seeds[si]
            f_obj = folds[f_idx]
            tr_idx = np.asarray(f_obj["train_gidx" if "train_gidx" in f_obj else "train_52_gidx"], dtype=np.int64)
            va_idx = np.asarray(f_obj["inner_val_gidx" if "inner_val_gidx" in f_obj else "val_12_gidx"], dtype=np.int64)
            te_idx = np.asarray(f_obj["outer_test_gidx"], dtype=np.int64)

            eeg_d, aud_d, y_d, subj_d, trial_d = vram_banks[dev_str]
            ckpt_p = ckpt_dir / f"gammatone_onset_s{sv}_fold{int(f_obj['fold']):02d}.pt"
            if args.resume and ckpt_p.is_file():
                dev_t = torch.device(dev_str)
                st_cpu = torch.load(str(ckpt_p), map_location="cpu", weights_only=True)
                m_eval = GammatoneOnsetAADNet().to(dev_t)
                m_eval.load_state_dict(st_cpu)
                m_eval.eval()
                te_t = torch.from_numpy(te_idx).to(device=dev_t, dtype=torch.long)
                te_h = {}
                with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16, enabled=(dev_t.type == "cuda")):
                    for t_h in HORIZONS_64HZ:
                        te_h[t_h] = torch.cat(
                            [m_eval(eeg_d[te_t[s0 : s0 + 128], :t_h].float(), aud_d[te_t[s0 : s0 + 128], :, :, :t_h].float()).float()
                             for s0 in range(0, te_t.numel(), 128)], dim=0
                        ).detach().cpu().numpy().astype(np.float32)
                diag = {"best_ep": 0.0, "zero_max": 0.0}
            else:
                te_h, st, diag = _train_go_fold(
                    eeg_dev=eeg_d, aud_bkmt_dev=aud_d, y_dev=y_d, subj_dev=subj_d, trial_dev=trial_d,
                    subjects_np=subjects, tr_idx=tr_idx, va_idx=va_idx, te_idx=te_idx,
                    cuda_stream=stream_obj, epochs=epochs, patience=patience, batch_size=args.batch_size, seed=sv + f_idx,
                )
                torch.save(st, ckpt_p)
            for h in HORIZONS_64HZ:
                ea_by_h[h][si, te_idx] = te_h[h]
            done_jobs.append(j_idx)
            m10 = s80.compute_4way_and_2way_metrics(te_h[640], y_all[te_idx], subjects[te_idx], trial_ids[te_idx])
            m2 = s80.compute_4way_and_2way_metrics(te_h[128], y_all[te_idx], subjects[te_idx], trial_ids[te_idx])
            el = time.perf_counter() - t_s1
            eta = (el / max(1, len(done_jobs))) * (len(jobs) - len(done_jobs))
            s80._log(
                f"Stage1 {len(done_jobs):2d}/{len(jobs)} [s={sv} f={f_idx}] ({dev_str}, {time.perf_counter()-tf0:.1f}s) | "
                f"2s={m2['acc_4way_10s']:.4f} 10s={m10['acc_4way_10s']:.4f} zero={diag['zero_max']:.1e} | ETA ~{eta:.0f}s"
            )

        s80._log(f"Stage 1: Multi-Horizon Gammatone+Onset ({len(jobs)} jobs across {devices})")
        s88._run_jobs_dynamic(len(jobs), worker_slots, _s1_job)

        ea_ens = {h: ea_by_h[h].mean(axis=0) for h in HORIZONS_64HZ}
        eeg_only_metrics = {
            f"{h}_samples": s80.compute_4way_and_2way_metrics(ea_ens[h][te_mask], y_all[te_mask], subjects[te_mask], trial_ids[te_mask])
            for h in HORIZONS_64HZ
        }
        np.savez_compressed(
            str(args.out_dir / "gammatone_onset_mh_oof.npz"),
            ea_128=ea_ens[128], ea_320=ea_ens[320], ea_640=ea_ens[640], te_mask=te_mask,
        )

        mm_metrics: dict[str, Any] = {}
        if args.imu_npz is not None and args.gaze_npz is not None:
            s80._log("Stage 2: Computing multi-horizon (2s/5s/10s) Gaze+IMU features & training DynamicCandidateAADNet...")
            with np.load(str(args.imu_npz)) as zi:
                imu_s = zi["slow_v2" if "slow_v2" in zi.files else "slow"].astype(np.float32)
                imu_f = zi["fast_v2" if "fast_v2" in zi.files else "fast"].astype(np.float32)
                has_imu = zi["has_imu"].astype(bool)
            with np.load(str(args.gaze_npz)) as zg:
                seq_c = zg["seq_causal"].astype(np.float32)

            rel_np_h: dict[int, np.ndarray] = {}
            rseq_np_h: dict[int, np.ndarray] = {}
            for h in HORIZONS_64HZ:
                rel_np_h[h], rseq_np_h[h] = _compute_multimodal_horizon_tensors(seq_c, imu_s, imu_f, has_imu, h)

            mm_vram: dict[str, tuple[Any, ...]] = {}
            for d in devices:
                dev = torch.device(d)
                dt = torch.float16 if dev.type == "cuda" else torch.float32
                mm_vram[d] = (
                    {h: torch.from_numpy(ea_ens[h]).to(device=dev, dtype=dt) for h in HORIZONS_64HZ},
                    {h: torch.from_numpy(rel_np_h[h]).to(device=dev, dtype=dt) for h in HORIZONS_64HZ},
                    {h: torch.from_numpy(rseq_np_h[h]).to(device=dev, dtype=dt) for h in HORIZONS_64HZ},
                    torch.from_numpy(imu_s).to(device=dev, dtype=dt),
                    torch.from_numpy(imu_f).to(device=dev, dtype=dt),
                    torch.from_numpy(has_imu).to(device=dev, dtype=torch.bool),
                    torch.from_numpy(y_all).to(device=dev, dtype=torch.long),
                )

            mm_ens = {h: np.zeros((len(y_all), 4), dtype=np.float32) for h in HORIZONS_64HZ}

            def _s2_job(f_idx: int, dev_str: str, stream_obj: Any) -> None:
                f_obj = folds[f_idx]
                tr_idx = np.asarray(f_obj["train_gidx" if "train_gidx" in f_obj else "train_52_gidx"], dtype=np.int64)
                va_idx = np.asarray(f_obj["inner_val_gidx" if "inner_val_gidx" in f_obj else "val_12_gidx"], dtype=np.int64)
                te_idx = np.asarray(f_obj["outer_test_gidx"], dtype=np.int64)
                ea_d, rel_d, rs_d, is_d, if_d, hi_d, y_d = mm_vram[dev_str]
                te_h, st = _train_mh_selector_fold(
                    ea_by_h_dev=ea_d, rel_by_h_dev=rel_d, rseq_by_h_dev=rs_d,
                    imu_s_dev=is_d, imu_f_dev=if_d, has_imu_dev=hi_d, y_dev=y_d,
                    tr_idx=tr_idx, va_idx=va_idx, te_idx=te_idx, cuda_stream=stream_obj,
                    epochs=(3 if args.smoke else 30), patience=(3 if args.smoke else 8), seed=42 + f_idx,
                )
                for h in HORIZONS_64HZ:
                    mm_ens[h][te_idx] = te_h[h]
                torch.save(st, ckpt_dir / f"dynamic_candidate_mh_fold{int(f_obj['fold'])}.pt")

            s88._run_jobs_dynamic(len(folds), worker_slots, _s2_job)
            mm_metrics = {
                f"{h}_samples": s80.compute_4way_and_2way_metrics(mm_ens[h][te_mask], y_all[te_mask], subjects[te_mask], trial_ids[te_mask])
                for h in HORIZONS_64HZ
            }
            np.savez_compressed(
                str(args.out_dir / "multimodal_mh_oof.npz"),
                mm_128=mm_ens[128], mm_320=mm_ens[320], mm_640=mm_ens[640], te_mask=te_mask,
            )

        summary = {
            "smoke": bool(args.smoke),
            "seeds": seeds,
            "eeg_only_gammatone_onset": eeg_only_metrics,
            "multimodal_eeg_gaze_imu": mm_metrics,
            "elapsed_sec": round(time.perf_counter() - t_all, 1),
        }
        (args.out_dir / "multihorizon_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

        print("\n=== MULTI-HORIZON GAMMATONE+ONSET & MULTIMODAL (LOTO) ===")
        for h, sec in ((128, "2s"), (320, "5s"), (640, "10s")):
            em = eeg_only_metrics[f"{h}_samples"]
            line = f"  {sec:3s} | EEG-Only (Gam+Ons): 4w={em['acc_4way_10s']:.4f} 2w={em['acc_2way_10s']:.4f}"
            if mm_metrics:
                mm = mm_metrics[f"{h}_samples"]
                line += f" | Multimodal (EEG+Gaze+IMU): 4w={mm['acc_4way_10s']:.4f} 2w={mm['acc_2way_10s']:.4f}"
            print(line)
    finally:
        torch.set_num_threads(prev_threads)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
