"""Fast (~2-3 min) Cross-Modal Multimodal Upgrade (`CrossModalDynamicAADNet`) over saved OOFs.

Reuses `/kaggle/working/mh_gam_ons_3seed/gammatone_onset_mh_oof.npz` (zero EEG retraining!),
adds 8-ch `imu_rel_seq` (with `imu_rel_yaw`), dynamic `ea_reliability_gate`, and candidate-
equivariant Cross-Modal Self-Attention trained with `CrossEntropy + Pairwise Margin Ranking`
across `2s`, `5s`, and `10s`.

Usage:
  python -u scripts/91_crossmodal_multimodal_upgrade.py --mh-oof ... --oof-npz ... --manifest ... --imu-npz ... --gaze-npz ...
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
from src.models.cross_modal_dynamic_aad import CrossModalDynamicAADNet
from src.preprocessing.candidate_relative_geometry import (
    MAESTRO_SPEAKER_AZIMUTH_DEG,
    azimuth_deg_to_head_unit_vec,
    compute_candidate_relative_features,
    compute_candidate_relative_sequence,
    compute_imu_candidate_relative_sequence,
    extract_headset_gaze_unit_vectors,
)

s80 = importlib.import_module("scripts.80_loso_eeg_truth_study")
s81 = importlib.import_module("scripts.81_full_6mod_loto_loso_dd_benchmark")
s88 = importlib.import_module("scripts.88_multilag_onset_aad")

HORIZONS_64HZ: tuple[int, ...] = (128, 320, 640)
HORIZON_PROBS: tuple[float, ...] = (0.25, 0.30, 0.45)


def _pairwise_margin_loss(logits: torch.Tensor, y: torch.Tensor, margin: float = 0.6) -> torch.Tensor:
    bsz, k = logits.shape
    pos = logits[torch.arange(bsz, device=logits.device), y].unsqueeze(1)
    mask = F.one_hot(y, num_classes=k).bool()
    neg = logits.masked_select(~mask).view(bsz, k - 1)
    return F.softplus(margin - (pos - neg)).mean()


def _compute_all_horizon_features(
    seq_c: np.ndarray,
    imu_s: np.ndarray,
    imu_f: np.ndarray,
    has_imu: np.ndarray,
    t_h: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    sc = seq_c[:, :t_h]
    ims = imu_s[:, :t_h]
    imf = imu_f[:, :t_h]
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
    rel_yaw = (ims[:, :, s81._S_IDX["rel_yaw_rad"]] - ims[:, 0:1, s81._S_IDX["rel_yaw_rad"]]).astype(np.float32)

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

    rseq_parts, imuseq_parts = [], []
    for s0 in range(0, n_win, 2000):
        s1 = min(s0 + 2000, n_win)
        rseq_parts.append(
            compute_candidate_relative_sequence(
                torch.from_numpy(g_unit[s0:s1]),
                torch.from_numpy(g_val[s0:s1].astype(np.float32)),
                torch.from_numpy(c_dirs[s0:s1]),
                torch.from_numpy(doa_c[s0:s1]),
                imu_gyro_head=torch.from_numpy(ig[s0:s1]),
                imu_acc_head=torch.from_numpy(ia[s0:s1]),
                imu_valid=torch.from_numpy(iv[s0:s1]),
                pupil_mean=torch.from_numpy(p_mean[s0:s1]),
                pupil_valid=torch.from_numpy(p_valid[s0:s1]),
                include_gaze_speed=True,
                fs=64.0,
                stride=4,
            ).numpy()
        )
        imuseq_parts.append(
            compute_imu_candidate_relative_sequence(
                torch.from_numpy(ig[s0:s1]),
                torch.from_numpy(ia[s0:s1]),
                torch.from_numpy(iv[s0:s1]),
                torch.from_numpy(c_dirs[s0:s1]),
                torch.from_numpy(doa_c[s0:s1]),
                imu_rel_yaw=torch.from_numpy(rel_yaw[s0:s1]),
                fs=64.0,
                stride=4,
            ).numpy()
        )
    return (
        rel_np,
        np.concatenate(rseq_parts, axis=0).astype(np.float32),
        np.concatenate(imuseq_parts, axis=0).astype(np.float32),
    )


def _compute_trailing_rel_features(
    seq_c: np.ndarray,
    imu_s: np.ndarray,
    imu_f: np.ndarray,
    has_imu: np.ndarray,
    t_h: int,
    fast_len: int = 128,
) -> np.ndarray:
    """Compute trailing `fast_len` (2.0s) `rel_feats` ending at `t_h` to match real-time `[-128:]`."""
    s0 = max(0, int(t_h) - int(fast_len))
    sc = seq_c[:, s0:t_h]
    ims = imu_s[:, s0:t_h]
    imf = imu_f[:, s0:t_h]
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
    return compute_candidate_relative_features(
        torch.from_numpy(g_unit),
        torch.from_numpy(g_val.astype(np.float32)),
        torch.from_numpy(c_dirs),
        torch.from_numpy(doa_c),
        imu_gyro_head=torch.from_numpy(ig),
        imu_acc_head=torch.from_numpy(ia),
        imu_valid=torch.from_numpy(iv),
        fs=64.0,
    ).numpy().astype(np.float32)


def _build_steady_ea_mh(ea_by_h: dict[int, torch.Tensor], t_h: int, idx: torch.Tensor) -> torch.Tensor:
    e2 = ea_by_h[128][idx].float()
    if t_h <= 128:
        return torch.stack([e2, e2, e2], dim=-1)
    e5 = ea_by_h[320][idx].float()
    if t_h <= 320:
        return torch.stack([e2, e5, e5], dim=-1)
    e10 = ea_by_h[640][idx].float()
    return torch.stack([e2, e5, e10], dim=-1)


def _make_spliced_batch(
    *,
    a_idx: torch.Tensor,
    b_idx: torch.Tensor,
    tau_sec: float,
    ea_by_h: dict[int, torch.Tensor],
    rel_by_h: dict[int, torch.Tensor],
    rel_fast_by_h: dict[int, torch.Tensor],
    rseq_by_h: dict[int, torch.Tensor],
    imuseq_by_h: dict[int, torch.Tensor],
    imu_s_dev: torch.Tensor,
    imu_f_dev: torch.Tensor,
    has_imu_dev: torch.Tensor,
) -> dict[str, torch.Tensor]:
    n_new_64 = max(32, min(576, int(round(float(tau_sec) * 64.0))))
    n_old_64 = 640 - n_new_64
    n_new_16 = max(8, min(144, int(round(float(tau_sec) * 16.0))))
    n_old_16 = 160 - n_new_16
    f10 = float(n_new_64) / 640.0
    f5 = min(1.0, float(n_new_64) / 320.0)
    f2 = min(1.0, float(n_new_64) / 128.0)

    ea_10 = (1.0 - f10) * ea_by_h[640][a_idx].float() + f10 * ea_by_h[640][b_idx].float()
    ea_5 = (1.0 - f5) * ea_by_h[320][a_idx].float() + f5 * ea_by_h[320][b_idx].float()
    ea_2 = (1.0 - f2) * ea_by_h[128][a_idx].float() + f2 * ea_by_h[128][b_idx].float()

    return {
        "ea_logits": ea_10,
        "ea_logits_mh": torch.stack([ea_2, ea_5, ea_10], dim=-1),
        "rel_feats": (1.0 - f10) * rel_by_h[640][a_idx].float() + f10 * rel_by_h[640][b_idx].float(),
        "rel_feats_fast": (1.0 - f2) * rel_fast_by_h[640][a_idx].float() + f2 * rel_fast_by_h[640][b_idx].float(),
        "rel_seq": torch.cat(
            [rseq_by_h[640][a_idx, :, :, :n_old_16].float(), rseq_by_h[640][b_idx, :, :, -n_new_16:].float()],
            dim=-1,
        ),
        "imu_rel_seq": torch.cat(
            [imuseq_by_h[640][a_idx, :, :, :n_old_16].float(), imuseq_by_h[640][b_idx, :, :, -n_new_16:].float()],
            dim=-1,
        ),
        "imu_slow": torch.cat([imu_s_dev[a_idx, :n_old_64].float(), imu_s_dev[b_idx, -n_new_64:].float()], dim=1),
        "imu_fast": torch.cat([imu_f_dev[a_idx, :n_old_64].float(), imu_f_dev[b_idx, -n_new_64:].float()], dim=1),
        "has_imu": has_imu_dev[a_idx] & has_imu_dev[b_idx],
    }


def _train_cm_fold(
    *,
    ea_by_h: dict[int, torch.Tensor],
    rel_by_h: dict[int, torch.Tensor],
    rel_fast_by_h: dict[int, torch.Tensor],
    rseq_by_h: dict[int, torch.Tensor],
    imuseq_by_h: dict[int, torch.Tensor],
    imu_s_dev: torch.Tensor,
    imu_f_dev: torch.Tensor,
    has_imu_dev: torch.Tensor,
    y_dev: torch.Tensor,
    tr_idx: np.ndarray,
    va_idx: np.ndarray,
    te_idx: np.ndarray,
    cuda_stream: Any = None,
    epochs: int = 36,
    patience: int = 10,
    batch_size: int = 128,
    lr: float = 1e-3,
    seed: int = 42,
    use_switch_head: bool = True,
    switch_batch_prob: float = 0.35,
) -> tuple[dict[int, np.ndarray], np.ndarray, dict[str, torch.Tensor]]:
    device = imu_s_dev.device
    use_cuda = device.type == "cuda"
    s_ctx = torch.cuda.stream(cuda_stream) if (use_cuda and cuda_stream is not None) else nullcontext()

    with s_ctx:
        torch.manual_seed(int(seed))
        gen = torch.Generator(device=device)
        gen.manual_seed(int(seed))

        rel_seq_ch = int(rseq_by_h[HORIZONS_64HZ[0]].shape[2])
        imu_seq_ch = int(imuseq_by_h[HORIZONS_64HZ[0]].shape[2])
        model = CrossModalDynamicAADNet(
            rel_dim=14,
            rel_seq_ch=rel_seq_ch,
            imu_rel_seq_ch=imu_seq_ch,
            use_switch_head=bool(use_switch_head),
        ).to(device)
        opt = s80._make_fused_adamw(model.parameters(), lr=lr, weight_decay=2e-4, use_cuda=use_cuda)
        sch = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", factor=0.5, patience=4, min_lr=1e-5)
        scaler = torch.amp.GradScaler("cuda", enabled=use_cuda)

        tr_t = torch.from_numpy(tr_idx).to(device=device, dtype=torch.long)
        va_t = torch.from_numpy(va_idx).to(device=device, dtype=torch.long)
        te_t = torch.from_numpy(te_idx).to(device=device, dtype=torch.long)

        # Deterministic validation & test pre-switch partners (guaranteed different speaker where possible)
        def _make_partner_idx(idx_t: torch.Tensor) -> torch.Tensor:
            n_i = idx_t.numel()
            partner = torch.roll(idx_t, shifts=max(1, n_i // 3))
            for sh in (5, 13, 29, 53, 97):
                same = y_dev[partner] == y_dev[idx_t]
                if not bool(same.any()):
                    break
                alt = torch.roll(idx_t, shifts=sh % max(1, n_i))
                partner = torch.where(same, alt, partner)
            return partner

        va_partner_t = _make_partner_idx(va_t)
        te_partner_t = _make_partner_idx(te_t)

        best_score = (-1.0, -1e9)
        best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        bad = 0
        n_tr = tr_t.numel()

        for ep in range(1, int(epochs) + 1):
            model.train()
            rng_ep = np.random.default_rng(int(seed) * 991 + ep)
            perm = tr_t[torch.randperm(n_tr, generator=gen, device=device)]
            for s0 in range(0, n_tr, batch_size):
                b = perm[s0 : s0 + batch_size]
                bsz = b.numel()
                yb = y_dev[b]
                is_sw_batch = bool(use_switch_head and bsz >= 2 and rng_ep.random() < float(switch_batch_prob))

                if is_sw_batch:
                    a = tr_t[torch.randint(0, n_tr, (bsz,), generator=gen, device=device)]
                    for _ in range(3):
                        same_m = y_dev[a] == yb
                        if not bool(same_m.any()):
                            break
                        a_alt = tr_t[torch.randint(0, n_tr, (bsz,), generator=gen, device=device)]
                        a = torch.where(same_m, a_alt, a)
                    sw_target = (y_dev[a] != yb).float()
                    tau_sec = float(rng_ep.choice([1.5, 2.0, 2.5, 3.5, 5.0]))
                    sp = _make_spliced_batch(
                        a_idx=a,
                        b_idx=b,
                        tau_sec=tau_sec,
                        ea_by_h=ea_by_h,
                        rel_by_h=rel_by_h,
                        rel_fast_by_h=rel_fast_by_h,
                        rseq_by_h=rseq_by_h,
                        imuseq_by_h=imuseq_by_h,
                        imu_s_dev=imu_s_dev,
                        imu_f_dev=imu_f_dev,
                        has_imu_dev=has_imu_dev,
                    )
                    cand_mask = None
                    if rng_ep.random() < 0.5:
                        k_keep = int(rng_ep.choice([2, 3]))
                        scores = torch.rand((bsz, 4), generator=gen, device=device)
                        scores[torch.arange(bsz, device=device), y_dev[a]] = 1.9
                        scores[torch.arange(bsz, device=device), yb] = 2.0
                        topk_idx = torch.topk(scores, k=k_keep, dim=1).indices
                        cand_mask = torch.zeros((bsz, 4), dtype=torch.bool, device=device)
                        cand_mask.scatter_(1, topk_idx, True)

                    opt.zero_grad(set_to_none=True)
                    with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_cuda):
                        out = model(
                            ea_logits=sp["ea_logits"],
                            ea_logits_mh=sp["ea_logits_mh"],
                            rel_feats=sp["rel_feats"],
                            rel_feats_fast=sp["rel_feats_fast"],
                            rel_seq=sp["rel_seq"],
                            imu_rel_seq=sp["imu_rel_seq"],
                            imu_slow=sp["imu_slow"],
                            imu_fast=sp["imu_fast"],
                            has_imu=sp["has_imu"],
                            cand_mask=cand_mask,
                        )
                        lg = out["logits"].float()
                        loss = F.cross_entropy(lg, yb, label_smoothing=0.03) + 0.25 * _pairwise_margin_loss(lg, yb)
                        if "switch_logit" in out:
                            loss = loss + 0.35 * F.binary_cross_entropy_with_logits(out["switch_logit"].float(), sw_target)
                else:
                    t_h = int(rng_ep.choice(HORIZONS_64HZ, p=HORIZON_PROBS))
                    cand_mask = None
                    if rng_ep.random() < 0.5:
                        k_keep = int(rng_ep.choice([2, 3]))
                        scores = torch.rand((bsz, 4), generator=gen, device=device)
                        scores[torch.arange(bsz, device=device), yb] = 2.0
                        topk_idx = torch.topk(scores, k=k_keep, dim=1).indices
                        cand_mask = torch.zeros((bsz, 4), dtype=torch.bool, device=device)
                        cand_mask.scatter_(1, topk_idx, True)

                    ea_mh_st = _build_steady_ea_mh(ea_by_h, t_h, b)
                    if use_switch_head and rng_ep.random() < 0.25:
                        # Hard-negative 2s EEG jitter during steady state -> must NOT trigger switch_prob
                        jit = 0.18 * torch.randn(ea_mh_st[:, :, 0].shape, generator=gen, device=device, dtype=ea_mh_st.dtype)
                        ea_mh_st = ea_mh_st.clone()
                        ea_mh_st[:, :, 0] = ea_mh_st[:, :, 0] + jit

                    opt.zero_grad(set_to_none=True)
                    with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_cuda):
                        out = model(
                            ea_logits=ea_by_h[t_h][b].float(),
                            ea_logits_mh=(ea_mh_st if use_switch_head else None),
                            rel_feats=rel_by_h[t_h][b].float(),
                            rel_feats_fast=(rel_fast_by_h[t_h][b].float() if use_switch_head else None),
                            rel_seq=rseq_by_h[t_h][b].float(),
                            imu_rel_seq=imuseq_by_h[t_h][b].float(),
                            imu_slow=imu_s_dev[b, :t_h].float(),
                            imu_fast=imu_f_dev[b, :t_h].float(),
                            has_imu=has_imu_dev[b],
                            cand_mask=cand_mask,
                        )
                        lg = out["logits"].float()
                        loss = F.cross_entropy(lg, yb, label_smoothing=0.03) + 0.25 * _pairwise_margin_loss(lg, yb)
                        if "switch_logit" in out:
                            sw_zero = torch.zeros(bsz, device=device, dtype=torch.float32)
                            loss = loss + 0.35 * F.binary_cross_entropy_with_logits(out["switch_logit"].float(), sw_zero)

                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()

            model.eval()
            accs, ces = [], []
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_cuda):
                for t_h in HORIZONS_64HZ:
                    va_lg = torch.cat(
                        [
                            model(
                                ea_logits=ea_by_h[t_h][va_t[s0 : s0 + 512]].float(),
                                ea_logits_mh=(_build_steady_ea_mh(ea_by_h, t_h, va_t[s0 : s0 + 512]) if use_switch_head else None),
                                rel_feats=rel_by_h[t_h][va_t[s0 : s0 + 512]].float(),
                                rel_feats_fast=(rel_fast_by_h[t_h][va_t[s0 : s0 + 512]].float() if use_switch_head else None),
                                rel_seq=rseq_by_h[t_h][va_t[s0 : s0 + 512]].float(),
                                imu_rel_seq=imuseq_by_h[t_h][va_t[s0 : s0 + 512]].float(),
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

                va_sw_acc = 0.0
                if use_switch_head and va_t.numel() > 0:
                    va_sw_parts = []
                    for s0 in range(0, va_t.numel(), 512):
                        sl_a = va_partner_t[s0 : s0 + 512]
                        sl_b = va_t[s0 : s0 + 512]
                        sp_v = _make_spliced_batch(
                            a_idx=sl_a, b_idx=sl_b, tau_sec=2.0,
                            ea_by_h=ea_by_h, rel_by_h=rel_by_h, rel_fast_by_h=rel_fast_by_h,
                            rseq_by_h=rseq_by_h, imuseq_by_h=imuseq_by_h,
                            imu_s_dev=imu_s_dev, imu_f_dev=imu_f_dev, has_imu_dev=has_imu_dev,
                        )
                        va_sw_parts.append(
                            model(
                                ea_logits=sp_v["ea_logits"],
                                ea_logits_mh=sp_v["ea_logits_mh"],
                                rel_feats=sp_v["rel_feats"],
                                rel_feats_fast=sp_v["rel_feats_fast"],
                                rel_seq=sp_v["rel_seq"],
                                imu_rel_seq=sp_v["imu_rel_seq"],
                                imu_slow=sp_v["imu_slow"],
                                imu_fast=sp_v["imu_fast"],
                                has_imu=sp_v["has_imu"],
                            )["logits"].float()
                        )
                    va_sw_lg = torch.cat(va_sw_parts, dim=0)
                    va_sw_acc = float((va_sw_lg.argmax(dim=1) == y_dev[va_t]).float().mean().item())

            mean_acc = sum(accs) / len(accs)
            sel_metric = 0.78 * mean_acc + 0.22 * va_sw_acc if use_switch_head else mean_acc
            sch.step(sel_metric)
            sc = (round(sel_metric, 5), -(sum(ces) / len(ces)))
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
        te_by_h: dict[int, np.ndarray] = {}
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_cuda):
            for t_h in HORIZONS_64HZ:
                te_lg = torch.cat(
                    [
                        model(
                            ea_logits=ea_by_h[t_h][te_t[s0 : s0 + 512]].float(),
                            ea_logits_mh=(_build_steady_ea_mh(ea_by_h, t_h, te_t[s0 : s0 + 512]) if use_switch_head else None),
                            rel_feats=rel_by_h[t_h][te_t[s0 : s0 + 512]].float(),
                            rel_feats_fast=(rel_fast_by_h[t_h][te_t[s0 : s0 + 512]].float() if use_switch_head else None),
                            rel_seq=rseq_by_h[t_h][te_t[s0 : s0 + 512]].float(),
                            imu_rel_seq=imuseq_by_h[t_h][te_t[s0 : s0 + 512]].float(),
                            imu_slow=imu_s_dev[te_t[s0 : s0 + 512], :t_h].float(),
                            imu_fast=imu_f_dev[te_t[s0 : s0 + 512], :t_h].float(),
                            has_imu=has_imu_dev[te_t[s0 : s0 + 512]],
                        )["logits"].float()
                        for s0 in range(0, te_t.numel(), 512)
                    ],
                    dim=0,
                )
                te_by_h[t_h] = te_lg.detach().cpu().numpy().astype(np.float32)

            te_sw_parts = []
            for s0 in range(0, te_t.numel(), 512):
                sl_a = te_partner_t[s0 : s0 + 512]
                sl_b = te_t[s0 : s0 + 512]
                sp_t = _make_spliced_batch(
                    a_idx=sl_a, b_idx=sl_b, tau_sec=2.0,
                    ea_by_h=ea_by_h, rel_by_h=rel_by_h, rel_fast_by_h=rel_fast_by_h,
                    rseq_by_h=rseq_by_h, imuseq_by_h=imuseq_by_h,
                    imu_s_dev=imu_s_dev, imu_f_dev=imu_f_dev, has_imu_dev=has_imu_dev,
                )
                te_sw_parts.append(
                    model(
                        ea_logits=sp_t["ea_logits"],
                        ea_logits_mh=(sp_t["ea_logits_mh"] if use_switch_head else None),
                        rel_feats=sp_t["rel_feats"],
                        rel_feats_fast=(sp_t["rel_feats_fast"] if use_switch_head else None),
                        rel_seq=sp_t["rel_seq"],
                        imu_rel_seq=sp_t["imu_rel_seq"],
                        imu_slow=sp_t["imu_slow"],
                        imu_fast=sp_t["imu_fast"],
                        has_imu=sp_t["has_imu"],
                    )["logits"].float()
                )
            te_sw_np = torch.cat(te_sw_parts, dim=0).detach().cpu().numpy().astype(np.float32)

        cpu_state = {k: v.detach().cpu() for k, v in best_state.items()}
        if use_cuda and cuda_stream is not None:
            cuda_stream.synchronize()
        return te_by_h, te_sw_np, cpu_state


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="CrossModalDynamicAADNet Multi-Horizon Upgrade (~2-3 min)")
    p.add_argument("--mh-oof", type=Path, required=True, help="gammatone_onset_mh_oof.npz")
    p.add_argument("--oof-npz", type=Path, required=True)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--imu-npz", type=Path, required=True)
    p.add_argument("--gaze-npz", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, default=REPO_ROOT / "outputs" / "crossmodal_mh_upgrade")
    p.add_argument("--seeds", type=str, default="42,100,2026")
    p.add_argument("--switch-aware", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--switch-batch-prob", type=float, default=0.35)
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args(argv)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = args.out_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    with np.load(str(args.mh_oof)) as zm:
        ea_np = {128: zm["ea_128"].astype(np.float32), 320: zm["ea_320"].astype(np.float32), 640: zm["ea_640"].astype(np.float32)}
    with np.load(str(args.oof_npz), allow_pickle=True) as zo:
        y_all = np.asarray(zo["y_all"], dtype=np.int64)
        subjects = np.asarray(zo["subjects"], dtype=np.int64)
        trial_ids = np.asarray(zo["trial_ids"], dtype=np.int64)
    with np.load(str(args.imu_npz)) as zi:
        imu_s = zi["slow_v2" if "slow_v2" in zi.files else "slow"].astype(np.float32)
        imu_f = zi["fast_v2" if "fast_v2" in zi.files else "fast"].astype(np.float32)
        has_imu = zi["has_imu"].astype(bool)
    with np.load(str(args.gaze_npz)) as zg:
        seq_c = zg["seq_causal"].astype(np.float32)

    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    folds = manifest["folds"][:1] if args.smoke else manifest["folds"]
    seeds = [42] if args.smoke else [int(s.strip()) for s in args.seeds.split(",") if s.strip()]

    s80._log("Computing 2s/5s/10s Gaze + 8-ch IMU-rel features...")
    rel_h, rel_fast_h, rseq_h, imuseq_h = {}, {}, {}, {}
    for h in HORIZONS_64HZ:
        rel_h[h], rseq_h[h], imuseq_h[h] = _compute_all_horizon_features(seq_c, imu_s, imu_f, has_imu, h)
        rel_fast_h[h] = rel_h[h] if h <= 128 else _compute_trailing_rel_features(seq_c, imu_s, imu_f, has_imu, h, fast_len=128)

    devices = [f"cuda:{i}" for i in range(torch.cuda.device_count())] if torch.cuda.is_available() else ["cpu"]
    vram: dict[str, tuple[Any, ...]] = {}
    slots: list[tuple[str, Any]] = []
    for d in devices:
        dev = torch.device(d)
        dt = torch.float16 if dev.type == "cuda" else torch.float32
        vram[d] = (
            {h: torch.from_numpy(ea_np[h]).to(device=dev, dtype=dt) for h in HORIZONS_64HZ},
            {h: torch.from_numpy(rel_h[h]).to(device=dev, dtype=dt) for h in HORIZONS_64HZ},
            {h: torch.from_numpy(rel_fast_h[h]).to(device=dev, dtype=dt) for h in HORIZONS_64HZ},
            {h: torch.from_numpy(rseq_h[h]).to(device=dev, dtype=dt) for h in HORIZONS_64HZ},
            {h: torch.from_numpy(imuseq_h[h]).to(device=dev, dtype=dt) for h in HORIZONS_64HZ},
            torch.from_numpy(imu_s).to(device=dev, dtype=dt),
            torch.from_numpy(imu_f).to(device=dev, dtype=dt),
            torch.from_numpy(has_imu).to(device=dev, dtype=torch.bool),
            torch.from_numpy(y_all).to(device=dev, dtype=torch.long),
        )
        if dev.type == "cuda":
            for _ in range(3):
                slots.append((d, torch.cuda.Stream(device=dev)))
        else:
            slots.append((d, None))

    jobs = [(si, fi) for si in range(len(seeds)) for fi in range(len(folds))]
    ens = {h: np.zeros((len(seeds), len(y_all), 4), dtype=np.float32) for h in HORIZONS_64HZ}
    ens_sw2s = np.zeros((len(seeds), len(y_all), 4), dtype=np.float32)
    te_mask = np.zeros(len(y_all), dtype=bool)
    for f_obj in folds:
        te_mask[np.asarray(f_obj["outer_test_gidx"], dtype=np.int64)] = True

    def _job(j_idx: int, dev_str: str, stream_obj: Any) -> None:
        si, fi = jobs[j_idx]
        sv = seeds[si]
        f_obj = folds[fi]
        tr_idx = np.asarray(f_obj["train_gidx" if "train_gidx" in f_obj else "train_52_gidx"], dtype=np.int64)
        va_idx = np.asarray(f_obj["inner_val_gidx" if "inner_val_gidx" in f_obj else "val_12_gidx"], dtype=np.int64)
        te_idx = np.asarray(f_obj["outer_test_gidx"], dtype=np.int64)
        ea_d, rel_d, rfast_d, rs_d, imrs_d, is_d, if_d, hi_d, y_d = vram[dev_str]
        te_h, te_sw, st = _train_cm_fold(
            ea_by_h=ea_d, rel_by_h=rel_d, rel_fast_by_h=rfast_d, rseq_by_h=rs_d, imuseq_by_h=imrs_d,
            imu_s_dev=is_d, imu_f_dev=if_d, has_imu_dev=hi_d, y_dev=y_d,
            tr_idx=tr_idx, va_idx=va_idx, te_idx=te_idx, cuda_stream=stream_obj,
            epochs=(2 if args.smoke else 36), patience=(2 if args.smoke else 10), seed=sv + fi * 13,
            use_switch_head=bool(args.switch_aware), switch_batch_prob=float(args.switch_batch_prob),
        )
        for h in HORIZONS_64HZ:
            ens[h][si, te_idx] = te_h[h]
        ens_sw2s[si, te_idx] = te_sw
        torch.save(st, ckpt_dir / f"crossmodal_mh_s{sv}_fold{int(f_obj['fold'])}.pt")

    s80._log(f"Training CrossModalDynamicAADNet (switch_aware={args.switch_aware}, {len(jobs)} jobs across {devices})...")
    s88._run_jobs_dynamic(len(jobs), slots, _job)

    metrics = {
        f"{h}_samples": s80.compute_4way_and_2way_metrics(ens[h].mean(axis=0)[te_mask], y_all[te_mask], subjects[te_mask], trial_ids[te_mask])
        for h in HORIZONS_64HZ
    }
    sw_2s_metrics = s80.compute_4way_and_2way_metrics(ens_sw2s.mean(axis=0)[te_mask], y_all[te_mask], subjects[te_mask], trial_ids[te_mask])
    metrics["switch_2s_post"] = sw_2s_metrics
    (args.out_dir / "crossmodal_summary.json").write_text(
        json.dumps({"switch_aware": bool(args.switch_aware), "metrics": metrics, "elapsed_sec": round(time.perf_counter() - t0, 1)}, indent=2)
    )
    np.savez_compressed(
        str(args.out_dir / "crossmodal_mh_oof.npz"),
        mm_128=ens[128].mean(axis=0),
        mm_320=ens[320].mean(axis=0),
        mm_640=ens[640].mean(axis=0),
        mm_switch_2s=ens_sw2s.mean(axis=0),
        te_mask=te_mask,
    )

    print(f"\n=== CROSS-MODAL DYNAMIC AAD v2 (switch_aware={args.switch_aware}, {time.perf_counter()-t0:.1f}s) ===")
    for h, sec, base4, base2 in ((128, "2s", 0.3736, 0.6218), (320, "5s", 0.4546, 0.7006), (640, "10s", 0.4948, 0.7344)):
        m = metrics[f"{h}_samples"]
        print(f"  {sec:3s} | 4w={m['acc_4way_10s']:.4f} ({m['acc_4way_10s']-base4:+.4f}) | 2w={m['acc_2way_10s']:.4f} ({m['acc_2way_10s']-base2:+.4f}) | 30s: 4w={m['acc_4way_30s']:.4f} 2w={m['acc_2way_30s']:.4f}")
    print(f"  SW2s| 4w={sw_2s_metrics['acc_4way_10s']:.4f} | 2w={sw_2s_metrics['acc_2way_10s']:.4f}  (2.0s post-switch inside 10s window)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
