"""Arm 2: Causal GRU Sequence Switcher (`CausalSwitchGRUHead`) over 0.5s hop trajectories.

Trains a strictly causal, candidate-permutation-equivariant 2-layer GRU + SetAttention
sequence switcher over 60-hop (30s at 0.5s hop) trajectories constructed from cached
10s OOF windows (50% steady-state 30s trials, 50% spliced switch trajectories with
`t_switch` in `[8s, 22s]` and smooth cosine turn kinematics).

Usage:
  python -u scripts/94_causal_gru_sequence_switcher.py --mh-oof ... --oof-npz ... --manifest ... --imu-npz ... --gaze-npz ...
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
import math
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

from src.data.imu_sequence_builder import GYRO_SCALE_DPS
from src.models.causal_switch_gru import CAUSAL_SWITCH_GRU_FEATURES, CausalSwitchGRUHead
from src.preprocessing.candidate_relative_geometry import (
    MAESTRO_SPEAKER_AZIMUTH_DEG,
    azimuth_deg_to_head_unit_vec,
    extract_headset_gaze_unit_vectors,
)

s80 = importlib.import_module("scripts.80_loso_eeg_truth_study")
s81 = importlib.import_module("scripts.81_full_6mod_loto_loso_dd_benchmark")
s88 = importlib.import_module("scripts.88_multilag_onset_aad")

HOP_SAMPLES_64HZ = 32  # 0.5s at 64 Hz
HOPS_PER_10S = 20
HOPS_PER_30S = 60
POST_SWITCH_HOPS = 5  # 2.5s at 0.5s hop


def _compute_window_hop_features(
    ea_np: dict[int, np.ndarray],
    seq_c: np.ndarray,
    imu_s: np.ndarray,
    imu_f: np.ndarray,
    has_imu: np.ndarray,
) -> np.ndarray:
    """Compute `(N, 20, 4, 9)` per-hop candidate features for all cached 10s windows."""
    n_win = len(seq_c)
    g_unit, g_val = extract_headset_gaze_unit_vectors(seq_c)  # (N, 640, 3), (N, 640)
    c_dirs = azimuth_deg_to_head_unit_vec(np.array(MAESTRO_SPEAKER_AZIMUTH_DEG, dtype=np.float32))  # (4, 3)

    ig = np.deg2rad(
        imu_f[:, :, [s81._F_IDX["gx_corr_s"], s81._F_IDX["gy_corr_s"], s81._F_IDX["gz_corr_s"]]] * float(GYRO_SCALE_DPS)
    ).astype(np.float32)
    iv = (imu_s[:, :, s81._S_IDX["sample_valid"]] > 0.5) & has_imu[:, None]

    # Per-sample gaze cosine alignment & head-turn rate toward each candidate
    cos_t = np.einsum("ntd,kd->ntk", g_unit, c_dirs).astype(np.float32)  # (N, 640, 4)
    g_cross_d = np.cross(g_unit[:, :, None, :], c_dirs[None, None, :, :])  # (N, 640, 4, 3)
    hm_t = np.einsum("ntd,ntkd->ntk", ig, g_cross_d).astype(np.float32)
    yaw_hm_t = (ig[:, :, 1:2] * c_dirs[None, None, :, 0]).astype(np.float32)
    turn_t = np.where(g_val[:, :, None], hm_t, yaw_hm_t)

    gv_h = g_val.reshape(n_win, HOPS_PER_10S, HOP_SAMPLES_64HZ).astype(np.float32)
    iv_h = iv.reshape(n_win, HOPS_PER_10S, HOP_SAMPLES_64HZ).astype(np.float32)

    gv_sum = np.maximum(gv_h.sum(axis=2, keepdims=True), 1.0)
    iv_sum = np.maximum(iv_h.sum(axis=2, keepdims=True), 1.0)

    gaze_cos_05s = (cos_t.reshape(n_win, HOPS_PER_10S, HOP_SAMPLES_64HZ, 4) * gv_h[:, :, :, None]).sum(axis=2) / gv_sum
    imu_turn_05s = (turn_t.reshape(n_win, HOPS_PER_10S, HOP_SAMPLES_64HZ, 4) * iv_h[:, :, :, None]).sum(axis=2) / iv_sum

    q_gaze = np.broadcast_to(gv_h.mean(axis=2, keepdims=True), (n_win, HOPS_PER_10S, 4)).copy()
    q_imu = np.broadcast_to(iv_h.mean(axis=2, keepdims=True), (n_win, HOPS_PER_10S, 4)).copy()
    q_doa = np.ones((n_win, HOPS_PER_10S, 4), dtype=np.float32)

    # Causal 2.0s (4-hop) trailing average of gaze_cos_0.5s
    gaze_cos_2s = np.zeros_like(gaze_cos_05s)
    for j in range(HOPS_PER_10S):
        j0 = max(0, j - 3)
        w = q_gaze[:, j0 : j + 1, :]
        gaze_cos_2s[:, j, :] = (gaze_cos_05s[:, j0 : j + 1, :] * w).sum(axis=1) / np.maximum(w.sum(axis=1), 1.0)

    s_ea_2s = np.broadcast_to(ea_np[128][:, None, :], (n_win, HOPS_PER_10S, 4)).copy()
    s_ea_5s = np.broadcast_to(ea_np[320][:, None, :], (n_win, HOPS_PER_10S, 4)).copy()
    s_ea_10s = np.broadcast_to(ea_np[640][:, None, :], (n_win, HOPS_PER_10S, 4)).copy()

    feats = np.stack(
        [s_ea_2s, s_ea_5s, s_ea_10s, gaze_cos_05s, gaze_cos_2s, imu_turn_05s, q_gaze, q_doa, q_imu],
        axis=-1,
    ).astype(np.float32)
    return feats


def _causal_2s_gaze_torch(gaze_cos_05s: torch.Tensor, q_gaze: torch.Tensor) -> torch.Tensor:
    """Compute causal 4-hop (2.0s) trailing weighted mean of `gaze_cos_0.5s` on `(B, T, K)`."""
    bsz, t_hops, n_cand = gaze_cos_05s.shape
    num = gaze_cos_05s * q_gaze
    pad_n = F.pad(num.permute(0, 2, 1), (3, 0)).reshape(bsz * n_cand, 1, t_hops + 3)
    pad_w = F.pad(q_gaze.permute(0, 2, 1), (3, 0)).reshape(bsz * n_cand, 1, t_hops + 3)
    k_ones = torch.ones((1, 1, 4), device=gaze_cos_05s.device, dtype=gaze_cos_05s.dtype)
    sum_n = F.conv1d(pad_n, k_ones).reshape(bsz, n_cand, t_hops).permute(0, 2, 1)
    sum_w = F.conv1d(pad_w, k_ones).reshape(bsz, n_cand, t_hops).permute(0, 2, 1)
    return sum_n / sum_w.clamp(min=1.0)


def _build_trial_trajectories(
    win_feats: np.ndarray,
    y_all: np.ndarray,
    subjects: np.ndarray,
    trial_ids: np.ndarray,
    indices: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Assemble 60-hop (30s) steady-state trial trajectories `(M, 60, 4, 9)` from window indices."""
    groups: dict[tuple[int, int], list[int]] = {}
    for gidx in np.asarray(indices, dtype=np.int64):
        key = (int(subjects[gidx]), int(trial_ids[gidx]))
        groups.setdefault(key, []).append(int(gidx))

    n_trials = len(groups)
    x_trials = np.zeros((n_trials, HOPS_PER_30S, 4, len(CAUSAL_SWITCH_GRU_FEATURES)), dtype=np.float32)
    y_trials = np.zeros(n_trials, dtype=np.int64)
    subj_trials = np.zeros(n_trials, dtype=np.int64)
    tid_trials = np.zeros(n_trials, dtype=np.int64)

    for ti, ((subj, tid), w_list) in enumerate(sorted(groups.items())):
        m = len(w_list)
        y_trials[ti] = int(y_all[w_list[0]])
        subj_trials[ti] = subj
        tid_trials[ti] = tid
        for h in range(HOPS_PER_30S):
            w_pos = min(m - 1, (h * m) // HOPS_PER_30S)
            lh = h % HOPS_PER_10S
            x_trials[ti, h] = win_feats[w_list[w_pos], lh]

    # Recompute causal 2.0s gaze cosine cleanly across the 60-hop sequence
    g05 = torch.from_numpy(x_trials[:, :, :, 3])
    qg = torch.from_numpy(x_trials[:, :, :, 6])
    x_trials[:, :, :, 4] = _causal_2s_gaze_torch(g05, qg).numpy()
    return x_trials, y_trials, subj_trials, tid_trials


def _make_spliced_trajectories(
    x_a: torch.Tensor,
    y_a: torch.Tensor,
    x_b: torch.Tensor,
    y_b: torch.Tensor,
    h_switch: torch.Tensor,
    az_rad: torch.Tensor,
    turn_dur_sec: float = 1.5,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build 60-hop spliced switch trajectories with smooth cosine turn kinematics.

    Returns `(x_traj, y_hops, sw_target, ce_weight)` with shapes
    `(B, 60, 4, 9)`, `(B, 60)`, `(B, 60)`, `(B, 60)`.
    """
    bsz, t_hops, n_cand, _ = x_a.shape
    device = x_a.device
    dtype = x_a.dtype

    h_grid = torch.arange(t_hops, device=device).unsqueeze(0).expand(bsz, t_hops)  # (B, 60)
    sw_mask = h_grid >= h_switch.unsqueeze(1)  # (B, 60)
    dt = (h_grid - h_switch.unsqueeze(1) + 0.5).to(dtype) * 0.5  # seconds post-switch

    x_traj = torch.where(sw_mask.unsqueeze(-1).unsqueeze(-1), x_b, x_a).clone()

    # Causal overlap of 2s, 5s, 10s EEG attention scores across switch boundary
    f2 = (dt / 2.0).clamp(0.0, 1.0).unsqueeze(-1)
    f5 = (dt / 5.0).clamp(0.0, 1.0).unsqueeze(-1)
    f10 = (dt / 10.0).clamp(0.0, 1.0).unsqueeze(-1)
    for ch_idx, f_w in ((0, f2), (1, f5), (2, f10)):
        blended = (1.0 - f_w) * x_a[:, :, :, ch_idx] + f_w * x_b[:, :, :, ch_idx]
        x_traj[:, :, :, ch_idx] = torch.where(sw_mask.unsqueeze(-1), blended, x_a[:, :, :, ch_idx])

    # Smooth cosine turn kinematics in [t_switch, t_switch + turn_dur_sec]
    in_turn = sw_mask & (dt <= float(turn_dur_sec))
    u = (dt / float(turn_dur_sec)).clamp(0.0, 1.0)
    az_start = az_rad[y_a].unsqueeze(1)  # (B, 1)
    az_end = az_rad[y_b].unsqueeze(1)  # (B, 1)
    delta_az = az_end - az_start
    theta = az_start + delta_az * 0.5 * (1.0 - torch.cos(math.pi * u))
    dtheta_dt = delta_az * (math.pi / (2.0 * float(turn_dur_sec))) * torch.sin(math.pi * u)

    az_cand = az_rad.view(1, 1, n_cand)
    turn_gaze_cos = torch.cos(theta.unsqueeze(-1) - az_cand).to(dtype)
    turn_imu_rate = (dtheta_dt.unsqueeze(-1) * torch.sin(az_cand - theta.unsqueeze(-1))).to(dtype)

    in_turn_exp = in_turn.unsqueeze(-1)
    x_traj[:, :, :, 3] = torch.where(in_turn_exp, turn_gaze_cos, x_traj[:, :, :, 3])
    x_traj[:, :, :, 5] = torch.where(in_turn_exp, turn_imu_rate, x_traj[:, :, :, 5])
    x_traj[:, :, :, 6] = torch.where(in_turn_exp, torch.ones_like(x_traj[:, :, :, 6]), x_traj[:, :, :, 6])
    x_traj[:, :, :, 8] = torch.where(in_turn_exp, torch.ones_like(x_traj[:, :, :, 8]), x_traj[:, :, :, 8])

    # Recompute causal 2.0s gaze cosine across the spliced trajectory
    x_traj[:, :, :, 4] = _causal_2s_gaze_torch(x_traj[:, :, :, 3], x_traj[:, :, :, 6])

    y_hops = torch.where(sw_mask, y_b.unsqueeze(1).expand(bsz, t_hops), y_a.unsqueeze(1).expand(bsz, t_hops))

    is_real_switch = (y_a != y_b).unsqueeze(1)
    post_win = is_real_switch & (h_grid >= h_switch.unsqueeze(1)) & (h_grid < (h_switch + POST_SWITCH_HOPS).unsqueeze(1))
    sw_target = post_win.to(dtype)
    ce_weight = torch.where(post_win, torch.full((bsz, t_hops), 3.0, device=device, dtype=dtype), torch.ones((bsz, t_hops), device=device, dtype=dtype))
    return x_traj, y_hops, sw_target, ce_weight


def _train_gru_fold(
    *,
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    x_va: np.ndarray,
    y_va: np.ndarray,
    x_te: np.ndarray,
    y_te: np.ndarray,
    device: torch.device,
    cuda_stream: Any = None,
    epochs: int = 40,
    patience: int = 10,
    batch_size: int = 64,
    lr: float = 1.5e-3,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int, dict[str, torch.Tensor]]:
    use_cuda = device.type == "cuda"
    s_ctx = torch.cuda.stream(cuda_stream) if (use_cuda and cuda_stream is not None) else nullcontext()

    with s_ctx:
        torch.manual_seed(int(seed))
        gen = torch.Generator(device=device)
        gen.manual_seed(int(seed))

        model = CausalSwitchGRUHead().to(device)
        opt = s80._make_fused_adamw(model.parameters(), lr=lr, weight_decay=2e-4, use_cuda=use_cuda)
        sch = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", factor=0.5, patience=4, min_lr=1e-5)
        scaler = torch.amp.GradScaler("cuda", enabled=use_cuda)

        x_tr_t = torch.from_numpy(x_tr).to(device=device, dtype=torch.float32)
        y_tr_t = torch.from_numpy(y_tr).to(device=device, dtype=torch.long)
        x_va_t = torch.from_numpy(x_va).to(device=device, dtype=torch.float32)
        y_va_t = torch.from_numpy(y_va).to(device=device, dtype=torch.long)
        x_te_t = torch.from_numpy(x_te).to(device=device, dtype=torch.float32)
        y_te_t = torch.from_numpy(y_te).to(device=device, dtype=torch.long)

        az_rad = torch.deg2rad(torch.tensor(MAESTRO_SPEAKER_AZIMUTH_DEG, device=device, dtype=torch.float32))

        def _make_partner(y_vec: torch.Tensor) -> torch.Tensor:
            n_m = y_vec.numel()
            idx = torch.arange(n_m, device=device)
            partner = torch.roll(idx, shifts=max(1, n_m // 3))
            for sh in (1, 2, 5, 11, 23):
                same = y_vec[partner] == y_vec
                if not bool(same.any()):
                    break
                alt = torch.roll(idx, shifts=sh % max(1, n_m))
                partner = torch.where(same, alt, partner)
            return partner

        va_partner = _make_partner(y_va_t)
        te_partner = _make_partner(y_te_t)

        n_tr = x_tr_t.shape[0]
        best_score = (-1.0, -1e9)
        best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        bad = 0

        for ep in range(1, int(epochs) + 1):
            model.train()
            rng_ep = np.random.default_rng(int(seed) * 997 + ep)
            perm = torch.randperm(n_tr, generator=gen, device=device)

            for s0 in range(0, n_tr, batch_size):
                b_idx = perm[s0 : s0 + batch_size]
                bsz = b_idx.numel()
                is_sw = bool(bsz >= 2 and rng_ep.random() < 0.5)

                if is_sw:
                    a_idx = torch.randint(0, n_tr, (bsz,), generator=gen, device=device)
                    for _ in range(4):
                        same = y_tr_t[a_idx] == y_tr_t[b_idx]
                        if not bool(same.any()):
                            break
                        alt = torch.randint(0, n_tr, (bsz,), generator=gen, device=device)
                        a_idx = torch.where(same, alt, a_idx)
                    # t_switch in [8s, 22s] -> hop in [16, 44]
                    h_sw = torch.randint(16, 45, (bsz,), generator=gen, device=device)
                    x_in, y_hops, sw_tgt, ce_w = _make_spliced_trajectories(
                        x_tr_t[a_idx], y_tr_t[a_idx], x_tr_t[b_idx], y_tr_t[b_idx], h_sw, az_rad
                    )
                else:
                    x_in = x_tr_t[b_idx]
                    y_hops = y_tr_t[b_idx].unsqueeze(1).expand(bsz, HOPS_PER_30S)
                    sw_tgt = torch.zeros((bsz, HOPS_PER_30S), device=device, dtype=torch.float32)
                    ce_w = torch.ones((bsz, HOPS_PER_30S), device=device, dtype=torch.float32)

                cand_mask = None
                if rng_ep.random() < 0.4:
                    k_keep = int(rng_ep.choice([2, 3]))
                    scores = torch.rand((bsz, 4), generator=gen, device=device)
                    scores[torch.arange(bsz, device=device), y_tr_t[b_idx]] = 2.0
                    if is_sw:
                        scores[torch.arange(bsz, device=device), y_tr_t[a_idx]] = 1.9
                    topk_idx = torch.topk(scores, k=k_keep, dim=1).indices
                    cand_mask = torch.zeros((bsz, 4), dtype=torch.bool, device=device)
                    cand_mask.scatter_(1, topk_idx, True)

                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_cuda):
                    out = model.forward_sequence(x_in, cand_mask=cand_mask)
                    lg = out["logits"].float()
                    ce_raw = F.cross_entropy(lg.reshape(-1, 4), y_hops.reshape(-1), reduction="none").reshape(bsz, HOPS_PER_30S)
                    ce_loss = (ce_raw * ce_w).sum() / ce_w.sum().clamp(min=1.0)
                    sw_loss = F.binary_cross_entropy_with_logits(out["switch_logit"].float(), sw_tgt)
                    loss = ce_loss + 0.5 * sw_loss

                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()

            model.eval()
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_cuda):
                va_out = model.forward_sequence(x_va_t)
                va_lg = va_out["logits"].float()
                va_y = y_va_t.unsqueeze(1).expand(x_va_t.shape[0], HOPS_PER_30S)
                va_acc = float((va_lg.argmax(dim=-1) == va_y).float().mean().item())
                va_ce = float(F.cross_entropy(va_lg.reshape(-1, 4), va_y.reshape(-1)).item())

                h_sw_va = torch.full((x_va_t.shape[0],), 30, device=device, dtype=torch.long)
                x_va_sw, y_va_sw, _, _ = _make_spliced_trajectories(
                    x_va_t[va_partner], y_va_t[va_partner], x_va_t, y_va_t, h_sw_va, az_rad
                )
                va_sw_lg = model.forward_sequence(x_va_sw)["logits"].float()
                va_sw_acc = float(
                    (va_sw_lg[:, 30 : 30 + POST_SWITCH_HOPS].argmax(dim=-1) == y_va_sw[:, 30 : 30 + POST_SWITCH_HOPS])
                    .float()
                    .mean()
                    .item()
                )

            sel = 0.70 * va_acc + 0.30 * va_sw_acc
            sch.step(sel)
            sc = (round(sel, 5), -va_ce)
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
            te_out = model.forward_sequence(x_te_t)
            te_lg = te_out["logits"].float().cpu().numpy().astype(np.float32)
            te_sw_prob = te_out["switch_prob"].float().cpu().numpy().astype(np.float32)

            h_sw_te = torch.full((x_te_t.shape[0],), 30, device=device, dtype=torch.long)
            x_te_sw, _, _, _ = _make_spliced_trajectories(
                x_te_t[te_partner], y_te_t[te_partner], x_te_t, y_te_t, h_sw_te, az_rad
            )
            te_sw_out = model.forward_sequence(x_te_sw)
            te_sw_lg = te_sw_out["logits"].float().cpu().numpy().astype(np.float32)
            te_sw_prob_sw = te_sw_out["switch_prob"].float().cpu().numpy().astype(np.float32)

        n_params = sum(p.numel() for p in model.parameters())
        cpu_state = {k: v.detach().cpu() for k, v in best_state.items()}
        if use_cuda and cuda_stream is not None:
            cuda_stream.synchronize()
        return te_lg, te_sw_prob, te_sw_lg, te_sw_prob_sw, n_params, cpu_state


def _compute_sequence_metrics(
    lg_steady: np.ndarray,
    sw_prob_steady: np.ndarray,
    lg_switch: np.ndarray,
    sw_prob_switch: np.ndarray,
    y_trials: np.ndarray,
) -> dict[str, float]:
    """Compute steady-state and post-switch 4-way/2-way accuracy + switch detection F1."""
    n_tr = len(y_trials)
    y_hops = np.broadcast_to(y_trials[:, None], (n_tr, HOPS_PER_30S))
    comp = np.where(y_trials == 0, 1, 0)

    acc_4w_hop = float(np.mean(lg_steady.argmax(axis=-1) == y_hops))
    tgt_h = lg_steady[np.arange(n_tr)[:, None], np.arange(HOPS_PER_30S)[None, :], y_trials[:, None]]
    cmp_h = lg_steady[np.arange(n_tr)[:, None], np.arange(HOPS_PER_30S)[None, :], comp[:, None]]
    acc_2w_hop = float(np.mean(tgt_h > cmp_h) + 0.5 * np.mean(tgt_h == cmp_h))

    lg_30s = lg_steady.mean(axis=1)
    acc_4w_30s = float(np.mean(lg_30s.argmax(axis=-1) == y_trials))
    tgt_30 = lg_30s[np.arange(n_tr), y_trials]
    cmp_30 = lg_30s[np.arange(n_tr), comp]
    acc_2w_30s = float(np.mean(tgt_30 > cmp_30) + 0.5 * np.mean(tgt_30 == cmp_30))

    # Post-switch 2.5s (hops 30..34)
    post_lg = lg_switch[:, 30 : 30 + POST_SWITCH_HOPS]
    post_y = np.broadcast_to(y_trials[:, None], (n_tr, POST_SWITCH_HOPS))
    sw_4w_25s = float(np.mean(post_lg.argmax(axis=-1) == post_y))
    tgt_sw = post_lg[np.arange(n_tr)[:, None], np.arange(POST_SWITCH_HOPS)[None, :], y_trials[:, None]]
    cmp_sw = post_lg[np.arange(n_tr)[:, None], np.arange(POST_SWITCH_HOPS)[None, :], comp[:, None]]
    sw_2w_25s = float(np.mean(tgt_sw > cmp_sw) + 0.5 * np.mean(tgt_sw == cmp_sw))

    # Switch detection F1 (post-switch 2.5s vs steady-state)
    y_det = np.concatenate([np.zeros(sw_prob_steady.size), np.ones(sw_prob_switch[:, 30 : 30 + POST_SWITCH_HOPS].size)])
    p_det = np.concatenate([sw_prob_steady.ravel(), sw_prob_switch[:, 30 : 30 + POST_SWITCH_HOPS].ravel()])
    pred_det = (p_det >= 0.5).astype(np.float64)
    tp = float(np.sum((pred_det == 1) & (y_det == 1)))
    fp = float(np.sum((pred_det == 1) & (y_det == 0)))
    fn = float(np.sum((pred_det == 0) & (y_det == 1)))
    sw_f1 = (2.0 * tp) / max(1.0, 2.0 * tp + fp + fn)

    return {
        "n_trials": int(n_tr),
        "acc_4way_hop": acc_4w_hop,
        "acc_2way_hop": acc_2w_hop,
        "acc_4way_30s": acc_4w_30s,
        "acc_2way_30s": acc_2w_30s,
        "switch_2_5s_post_4way": sw_4w_25s,
        "switch_2_5s_post_2way": sw_2w_25s,
        "switch_det_f1": sw_f1,
        "steady_false_alarm_rate": float(np.mean(sw_prob_steady >= 0.5)),
    }


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="CausalSwitchGRUHead Sequence Switcher (Arm 2)")
    p.add_argument("--mh-oof", type=Path, required=True, help="gammatone_onset_mh_oof.npz")
    p.add_argument("--oof-npz", type=Path, required=True)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--imu-npz", type=Path, required=True)
    p.add_argument("--gaze-npz", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, default=REPO_ROOT / "outputs" / "causal_gru_switcher")
    p.add_argument("--seeds", type=str, default="42,100,2026")
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=1.5e-3)
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args(argv)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = args.out_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    with np.load(str(args.mh_oof)) as zm:
        ea_np = {
            128: zm["ea_128"].astype(np.float32),
            320: zm["ea_320"].astype(np.float32),
            640: zm["ea_640"].astype(np.float32),
        }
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
    n_epochs = 2 if args.smoke else int(args.epochs)
    patience = 2 if args.smoke else 10

    s80._log("Computing 0.5s hop candidate features (9-dim)...")
    win_feats = _compute_window_hop_features(ea_np, seq_c, imu_s, imu_f, has_imu)

    devices = [f"cuda:{i}" for i in range(torch.cuda.device_count())] if torch.cuda.is_available() else ["cpu"]
    slots: list[tuple[str, Any]] = []
    for d in devices:
        dev = torch.device(d)
        if dev.type == "cuda":
            for _ in range(3):
                slots.append((d, torch.cuda.Stream(device=dev)))
        else:
            slots.append((d, None))

    fold_data = []
    for f_obj in folds:
        tr_idx = np.asarray(f_obj["train_gidx" if "train_gidx" in f_obj else "train_52_gidx"], dtype=np.int64)
        va_idx = np.asarray(f_obj["inner_val_gidx" if "inner_val_gidx" in f_obj else "val_12_gidx"], dtype=np.int64)
        te_idx = np.asarray(f_obj["outer_test_gidx"], dtype=np.int64)
        x_tr, y_tr, _, _ = _build_trial_trajectories(win_feats, y_all, subjects, trial_ids, tr_idx)
        x_va, y_va, _, _ = _build_trial_trajectories(win_feats, y_all, subjects, trial_ids, va_idx)
        x_te, y_te, s_te, t_te = _build_trial_trajectories(win_feats, y_all, subjects, trial_ids, te_idx)
        fold_data.append((int(f_obj["fold"]), x_tr, y_tr, x_va, y_va, x_te, y_te, s_te, t_te))

    jobs = [(si, fi) for si in range(len(seeds)) for fi in range(len(fold_data))]
    te_lg_by_sf: dict[tuple[int, int], np.ndarray] = {}
    te_swp_by_sf: dict[tuple[int, int], np.ndarray] = {}
    te_sw_lg_by_sf: dict[tuple[int, int], np.ndarray] = {}
    te_sw_swp_by_sf: dict[tuple[int, int], np.ndarray] = {}
    n_params_ref = [0]

    def _job(j_idx: int, dev_str: str, stream_obj: Any) -> None:
        si, fi = jobs[j_idx]
        sv = seeds[si]
        fold_id, x_tr, y_tr, x_va, y_va, x_te, y_te, _, _ = fold_data[fi]
        te_lg, te_swp, te_sw_lg, te_sw_swp, n_params, st = _train_gru_fold(
            x_tr=x_tr,
            y_tr=y_tr,
            x_va=x_va,
            y_va=y_va,
            x_te=x_te,
            y_te=y_te,
            device=torch.device(dev_str),
            cuda_stream=stream_obj,
            epochs=n_epochs,
            patience=patience,
            batch_size=int(args.batch_size),
            lr=float(args.lr),
            seed=sv + fold_id * 13,
        )
        n_params_ref[0] = n_params
        te_lg_by_sf[(si, fi)] = te_lg
        te_swp_by_sf[(si, fi)] = te_swp
        te_sw_lg_by_sf[(si, fi)] = te_sw_lg
        te_sw_swp_by_sf[(si, fi)] = te_sw_swp
        torch.save(st, ckpt_dir / f"gru_sw_s{sv}_fold{fold_id}.pt")

    s80._log(f"Training CausalSwitchGRUHead ({len(jobs)} jobs across {devices})...")
    s88._run_jobs_dynamic(len(jobs), slots, _job)

    all_lg_steady, all_swp_steady, all_lg_sw, all_swp_sw, all_y_te = [], [], [], [], []
    for fi, (_, _, _, _, _, _, y_te, _, _) in enumerate(fold_data):
        all_lg_steady.append(np.mean([te_lg_by_sf[(si, fi)] for si in range(len(seeds))], axis=0))
        all_swp_steady.append(np.mean([te_swp_by_sf[(si, fi)] for si in range(len(seeds))], axis=0))
        all_lg_sw.append(np.mean([te_sw_lg_by_sf[(si, fi)] for si in range(len(seeds))], axis=0))
        all_swp_sw.append(np.mean([te_sw_swp_by_sf[(si, fi)] for si in range(len(seeds))], axis=0))
        all_y_te.append(y_te)

    metrics = _compute_sequence_metrics(
        np.concatenate(all_lg_steady, axis=0),
        np.concatenate(all_swp_steady, axis=0),
        np.concatenate(all_lg_sw, axis=0),
        np.concatenate(all_swp_sw, axis=0),
        np.concatenate(all_y_te, axis=0),
    )
    summary = {
        "model": "CausalSwitchGRUHead",
        "n_params": int(n_params_ref[0]),
        "features": list(CAUSAL_SWITCH_GRU_FEATURES),
        "seeds": seeds,
        "n_folds": len(fold_data),
        "metrics": metrics,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    (args.out_dir / "gru_switch_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(
        f"\n=== CAUSAL SWITCH GRU ({n_params_ref[0]} params, {summary['elapsed_sec']:.1f}s) ===\n"
        f"  Steady | hop 4w={metrics['acc_4way_hop']:.4f} 2w={metrics['acc_2way_hop']:.4f} | "
        f"30s 4w={metrics['acc_4way_30s']:.4f} 2w={metrics['acc_2way_30s']:.4f}\n"
        f"  SW2.5s | 4w={metrics['switch_2_5s_post_4way']:.4f} 2w={metrics['switch_2_5s_post_2way']:.4f} | "
        f"det_f1={metrics['switch_det_f1']:.4f} (FA={metrics['steady_false_alarm_rate']:.4f})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
