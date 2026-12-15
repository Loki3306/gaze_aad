"""Train DynamicCandidateAADNet with pure EEG-Audio coupling + Gaze + Dual-Path IMU.

Trains on the locked 52/12/16/20 split (inner_val selects checkpoints, `calibration_16`
fits the temperature T, `outer_test_20` is evaluated once) with:
  - Random candidate stream permutation per batch
  - Variable candidate count K_t in {2,3,4,5,6} via `cand_mask` (padded to K_max = 6;
    K_t > 4 uses SYNTHETIC distractor slots cloned from real non-target slots, because
    MAESTRO only has 4 real loudspeakers)
  - Modality dropout (no_gaze, no_doa, no_imu) so every fallback path is calibrated
  - Pure `couple_logits` ONLY (`include_spatial_head=False`, extracted by Stage 1 /
    scripts/64). NO distillation teacher: `probs_stage3_6_full` is spatial-head
    contaminated (fixed-layout logits) and is intentionally not read here.
  - Temperature T > 0 fit strictly on `calibration_gidx` (never on test/val/train)
  - Content- AND subject-clustered bootstrap 95% CIs + has_gaze/has_imu missingness audit

DOA caveat: `MAESTRO_SPEAKER_AZIMUTH_DEG` supplies candidate directions from the known
loudspeaker layout. This is an ORACLE-DOA PROXY (perfect, fixed-room DOA), not an
estimated DOA; reported numbers must be labelled accordingly.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import logging
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data.imu_sequence_builder import FAST_CHANNELS, GYRO_SCALE_DPS, ACC_SCALE_MPS2, SLOW_CHANNELS
from src.models.dynamic_candidate_aad import DynamicCandidateAADNet
from src.preprocessing.candidate_relative_geometry import (
    MAESTRO_SPEAKER_AZIMUTH_DEG,
    azimuth_deg_to_head_unit_vec,
    compute_candidate_relative_features,
    compute_candidate_relative_sequence,
    compute_imu_candidate_relative_sequence,
    extract_headset_gaze_unit_vectors,
)
from src.preprocessing.gaze_preprocessing import CAUSAL_GAZE_CHANNELS, TARGET_FS

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("dynamic_candidate_train")

_F_IDX = {name: i for i, name in enumerate(FAST_CHANNELS)}
_S_IDX = {name: i for i, name in enumerate(SLOW_CHANNELS)}

K_T_CHOICES: tuple[int, ...] = (2, 3, 4, 5, 6)
K_MAX_TRAIN: int = 6
DOA_SOURCE_LABEL = "ORACLE_DOA_PROXY: MAESTRO_SPEAKER_AZIMUTH_DEG (known loudspeaker layout, not estimated DOA)"
TEACHER_POLICY = "none: probs_stage3_6_full KL teacher dropped (spatial-head contaminated); pure couple_logits only"


def _variable_k_mask_and_pad(
    ea_lg: torch.Tensor,
    rel_feats: torch.Tensor,
    y: torch.Tensor,
    *,
    rel_seq: torch.Tensor | None = None,
    imu_rel_seq: torch.Tensor | None = None,
    k_max: int = K_MAX_TRAIN,
    k_choices: tuple[int, ...] = K_T_CHOICES,
    full_k_prob: float = 0.5,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    """Pad K real slots to `k_max` and activate a random K_t per window (target always active)."""
    bsz, n_real, d = rel_feats.shape
    device = rel_feats.device
    k_max = max(int(k_max), n_real)
    ar = torch.arange(bsz, device=device)

    ea_p = torch.zeros(bsz, k_max, device=device, dtype=ea_lg.dtype)
    rel_p = torch.zeros(bsz, k_max, d, device=device, dtype=rel_feats.dtype)
    ea_p[:, :n_real] = ea_lg
    rel_p[:, :n_real] = rel_feats
    rs_p: torch.Tensor | None = None
    if rel_seq is not None:
        _, _, c_seq, t_seq = rel_seq.shape
        rs_p = torch.zeros(bsz, k_max, c_seq, t_seq, device=device, dtype=rel_seq.dtype)
        rs_p[:, :n_real] = rel_seq
    irs_p: torch.Tensor | None = None
    if imu_rel_seq is not None:
        _, _, ci_seq, ti_seq = imu_rel_seq.shape
        irs_p = torch.zeros(bsz, k_max, ci_seq, ti_seq, device=device, dtype=imu_rel_seq.dtype)
        irs_p[:, :n_real] = imu_rel_seq

    # Synthetic distractors cloned from random non-target real slots.
    if k_max > n_real:
        pick = torch.randint(0, max(n_real - 1, 1), (bsz, k_max - n_real), device=device)
        pick = pick + (pick >= y.unsqueeze(1)).long()  # skip the target slot
        pick = pick.clamp(max=n_real - 1)
        ea_p[:, n_real:] = torch.gather(ea_lg, 1, pick) + 0.1 * torch.randn_like(pick, dtype=ea_lg.dtype)
        rel_p[:, n_real:] = torch.gather(rel_feats, 1, pick.unsqueeze(-1).expand(bsz, k_max - n_real, d))
        if rs_p is not None and rel_seq is not None:
            rs_p[:, n_real:] = torch.gather(
                rel_seq, 1, pick.unsqueeze(-1).unsqueeze(-1).expand(bsz, k_max - n_real, c_seq, t_seq)
            )
        if irs_p is not None and imu_rel_seq is not None:
            irs_p[:, n_real:] = torch.gather(
                imu_rel_seq, 1, pick.unsqueeze(-1).unsqueeze(-1).expand(bsz, k_max - n_real, ci_seq, ti_seq)
            )

    # Rank slots: target first, then real non-targets, then synthetic distractors.
    prio = torch.rand(bsz, k_max, device=device)
    prio[:, n_real:] += 1.0
    prio[ar, y] = -1.0
    rank = torch.argsort(torch.argsort(prio, dim=1), dim=1)
    choices = torch.tensor(k_choices, device=device)
    k_t = choices[torch.randint(0, len(k_choices), (bsz,), device=device)]
    full = torch.rand(bsz, device=device) < float(full_k_prob)
    k_t = torch.where(full, torch.full_like(k_t, n_real), k_t)
    mask = rank < k_t.unsqueeze(1)
    rel_p = rel_p * mask.unsqueeze(-1).to(rel_p.dtype)
    ea_p = ea_p * mask.to(ea_p.dtype)
    if rs_p is not None:
        rs_p = rs_p * mask.unsqueeze(-1).unsqueeze(-1).to(rs_p.dtype)
    if irs_p is not None:
        irs_p = irs_p * mask.unsqueeze(-1).unsqueeze(-1).to(irs_p.dtype)
    return ea_p, rel_p, y, mask, rs_p, irs_p


def _permute_and_augment_batch(
    ea_lg: torch.Tensor,
    rel_feats: torch.Tensor,
    y: torch.Tensor,
    *,
    rel_seq: torch.Tensor | None = None,
    imu_rel_seq: torch.Tensor | None = None,
    imu_slow: torch.Tensor | None = None,
    imu_fast: torch.Tensor | None = None,
    has_imu: torch.Tensor | None = None,
    dropout_prob: float = 0.25,
    variable_k: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
    """Variable-K_t masking, random slot permutation and independent modality dropout."""
    bsz, n_cand, _ = rel_feats.shape
    device = rel_feats.device

    if variable_k:
        ea_lg, rel_feats, y, mask, rel_seq, imu_rel_seq = _variable_k_mask_and_pad(
            ea_lg, rel_feats, y, rel_seq=rel_seq, imu_rel_seq=imu_rel_seq
        )
        n_cand = rel_feats.shape[1]
    else:
        mask = torch.ones(bsz, n_cand, dtype=torch.bool, device=device)

    noise = torch.rand(bsz, n_cand, device=device)
    perm = torch.argsort(noise, dim=1)
    inv_perm = torch.argsort(perm, dim=1)

    ea_p = torch.gather(ea_lg, 1, perm)
    rel_p = torch.gather(rel_feats, 1, perm.unsqueeze(-1).expand(bsz, n_cand, rel_feats.shape[-1])).clone()
    rs_p: torch.Tensor | None = None
    if rel_seq is not None:
        _, _, c_seq, t_seq = rel_seq.shape
        rs_p = torch.gather(
            rel_seq, 1, perm.unsqueeze(-1).unsqueeze(-1).expand(bsz, n_cand, c_seq, t_seq)
        ).clone()
    irs_p: torch.Tensor | None = None
    if imu_rel_seq is not None:
        _, _, ci_seq, ti_seq = imu_rel_seq.shape
        irs_p = torch.gather(
            imu_rel_seq, 1, perm.unsqueeze(-1).unsqueeze(-1).expand(bsz, n_cand, ci_seq, ti_seq)
        ).clone()
    m_p = torch.gather(mask, 1, perm)
    y_p = inv_perm[torch.arange(bsz, device=device), y]

    s_p = imu_slow.clone() if imu_slow is not None else None
    f_p = imu_fast.clone() if imu_fast is not None else None
    hi_p = has_imu.clone() if has_imu is not None else None

    if dropout_prob > 0.0:
        drop_doa = (torch.rand(bsz, 1, device=device) < dropout_prob).float()
        drop_gaze = (torch.rand(bsz, 1, device=device) < (0.5 * dropout_prob)).float()
        drop_imu = (torch.rand(bsz, 1, device=device) < (0.5 * dropout_prob)).float()

        # Gaze features (0..5) disabled when gaze or DOA dropped
        keep_gd = (1.0 - drop_doa) * (1.0 - drop_gaze)
        rel_p[:, :, :6] *= keep_gd.unsqueeze(-1)
        rel_p[:, :, 11] *= (1.0 - drop_gaze)  # gaze_conf
        rel_p[:, :, 12] *= (1.0 - drop_doa)   # doa_conf

        # IMU directional features (6,7) need gaze+imu+doa; (8) needs imu+doa; (9,10) need imu
        rel_p[:, :, 6:8] *= ((1.0 - drop_gaze) * (1.0 - drop_imu) * (1.0 - drop_doa)).unsqueeze(-1)
        rel_p[:, :, 8] *= ((1.0 - drop_imu) * (1.0 - drop_doa))
        rel_p[:, :, 9:11] *= (1.0 - drop_imu).unsqueeze(-1)
        rel_p[:, :, 13] *= (1.0 - drop_imu)   # imu_conf

        if rs_p is not None:
            rs_p[:, :, :6, :] *= keep_gd.view(bsz, 1, 1, 1)
            rs_p[:, :, 6, :] *= ((1.0 - drop_gaze) * (1.0 - drop_imu) * (1.0 - drop_doa)).view(bsz, 1, 1)
            rs_p[:, :, 7, :] *= ((1.0 - drop_imu) * (1.0 - drop_doa)).view(bsz, 1, 1)
            if rs_p.shape[2] > 8:
                rs_p[:, :, 8:, :] *= keep_gd.view(bsz, 1, 1, 1)

        if irs_p is not None:
            irs_p *= ((1.0 - drop_imu) * (1.0 - drop_doa)).view(bsz, 1, 1, 1)

        if s_p is not None and f_p is not None and hi_p is not None:
            keep_imu_b = (1.0 - drop_imu).view(bsz, 1, 1)
            s_p *= keep_imu_b
            f_p *= keep_imu_b
            hi_p = hi_p & (drop_imu.view(bsz) < 0.5)

    return ea_p, rel_p, y_p, m_p, s_p, f_p, hi_p, rs_p, irs_p


def _mask_rel_seq_modality(
    rel_seq: torch.Tensor | None, *, keep_gaze: bool, keep_imu: bool, keep_doa: bool
) -> torch.Tensor | None:
    if rel_seq is None:
        return None
    out = rel_seq.clone()
    if not keep_doa:
        out.zero_()
        return out
    if not keep_gaze:
        out[:, :, :7, :] = 0.0
        if out.shape[2] > 8:
            out[:, :, 8:, :] = 0.0
    if not keep_imu:
        out[:, :, 6:8, :] = 0.0
    return out


def _mask_rel_modality(rel: torch.Tensor, *, keep_gaze: bool, keep_imu: bool, keep_doa: bool) -> torch.Tensor:
    out = rel.clone()
    if not keep_doa:
        out[:, :, :9] = 0.0
        out[:, :, 12] = 0.0
        if out.shape[-1] >= 16:
            out[:, :, 14:16] = 0.0
    if not keep_gaze:
        out[:, :, :8] = 0.0
        out[:, :, 11] = 0.0
    if not keep_imu:
        out[:, :, 6:11] = 0.0
        out[:, :, 13] = 0.0
        if out.shape[-1] >= 16:
            out[:, :, 14:16] = 0.0
    return out


def _train_single_fold(
    ea_all: np.ndarray,
    rel_all: np.ndarray,
    y_all: np.ndarray,
    imu_slow_all: np.ndarray | None,
    imu_fast_all: np.ndarray | None,
    has_imu_all: np.ndarray | None,
    f: dict[str, Any],
    *,
    epochs: int,
    seed: int,
    device: torch.device,
    batch_size: int = 512,
    variable_k: bool = True,
    rel_seq_all: np.ndarray | None = None,
    use_rel_tcn: bool = False,
    imu_rel_seq_all: np.ndarray | None = None,
    use_imu_rel_tcn: bool = False,
) -> dict[str, Any]:
    torch.manual_seed(int(seed))
    use_cuda = device.type == "cuda"
    if use_cuda:
        with torch.cuda.device(device):
            torch.cuda.manual_seed_all(int(seed))

    tr = np.asarray(f["train_gidx"], dtype=np.int64)
    va = np.asarray(f["inner_val_gidx"], dtype=np.int64)
    te = np.asarray(f["outer_test_gidx"], dtype=np.int64)
    cal = np.asarray(f.get("calibration_gidx", []), dtype=np.int64)
    if cal.size and (set(cal.tolist()) & (set(tr.tolist()) | set(va.tolist()) | set(te.tolist()))):
        raise ValueError("calibration_gidx must be disjoint from train / inner_val / outer_test")

    use_imu = imu_slow_all is not None and imu_fast_all is not None and has_imu_all is not None
    model = DynamicCandidateAADNet(
        rel_dim=rel_all.shape[-1],
        use_imu_encoder=use_imu,
        slow_in_ch=imu_slow_all.shape[-1] if use_imu else 8,
        fast_in_ch=imu_fast_all.shape[-1] if use_imu else 10,
        imu_embed_dim=16,
        hidden_dim=32,
        dropout=0.2,
        use_rel_tcn=bool(use_rel_tcn and rel_seq_all is not None),
        rel_seq_ch=int(rel_seq_all.shape[2]) if rel_seq_all is not None else 8,
        use_imu_rel_tcn=bool(use_imu_rel_tcn and imu_rel_seq_all is not None),
        imu_rel_seq_ch=int(imu_rel_seq_all.shape[2]) if imu_rel_seq_all is not None else 6,
    ).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-3)
    scaler = torch.amp.GradScaler("cuda", enabled=use_cuda)

    def _to(a: np.ndarray | None, idx: np.ndarray) -> torch.Tensor | None:
        return torch.from_numpy(a[idx]).to(device, non_blocking=use_cuda) if a is not None else None

    ea_tr, rel_tr, y_tr = _to(ea_all, tr), _to(rel_all, tr), _to(y_all, tr)
    ea_va, rel_va, y_va = _to(ea_all, va), _to(rel_all, va), _to(y_all, va)
    ea_te, rel_te = _to(ea_all, te), _to(rel_all, te)
    ea_ca, rel_ca, y_ca = (_to(ea_all, cal), _to(rel_all, cal), _to(y_all, cal)) if cal.size else (None, None, None)
    rs_tr = _to(rel_seq_all, tr) if rel_seq_all is not None else None
    rs_va = _to(rel_seq_all, va) if rel_seq_all is not None else None
    rs_te = _to(rel_seq_all, te) if rel_seq_all is not None else None
    rs_ca = _to(rel_seq_all, cal) if (rel_seq_all is not None and cal.size) else None
    irs_tr = _to(imu_rel_seq_all, tr) if imu_rel_seq_all is not None else None
    irs_va = _to(imu_rel_seq_all, va) if imu_rel_seq_all is not None else None
    irs_te = _to(imu_rel_seq_all, te) if imu_rel_seq_all is not None else None
    irs_ca = _to(imu_rel_seq_all, cal) if (imu_rel_seq_all is not None and cal.size) else None
    if use_imu:
        s_tr, f_tr, hi_tr = _to(imu_slow_all, tr), _to(imu_fast_all, tr), _to(has_imu_all, tr)
        s_va, f_va, hi_va = _to(imu_slow_all, va), _to(imu_fast_all, va), _to(has_imu_all, va)
        s_te, f_te, hi_te = _to(imu_slow_all, te), _to(imu_fast_all, te), _to(has_imu_all, te)
        s_ca, f_ca, hi_ca = (_to(imu_slow_all, cal), _to(imu_fast_all, cal), _to(has_imu_all, cal)) if cal.size else (None, None, None)
    else:
        s_tr = f_tr = hi_tr = s_va = f_va = hi_va = s_te = f_te = hi_te = s_ca = f_ca = hi_ca = None

    n_tr = len(ea_tr)
    bs = min(int(batch_size), max(n_tr, 1))
    best_score = (-1.0, -1e9)
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    for _ in range(int(epochs)):
        model.train()
        perm = torch.randperm(n_tr, device=device)
        for s in range(0, n_tr, bs):
            idx = perm[s:s + bs]
            eb, rb, yb, mb, sb, fb, hib, rsb, irsb = _permute_and_augment_batch(
                ea_tr[idx],
                rel_tr[idx],
                y_tr[idx],
                rel_seq=rs_tr[idx] if rs_tr is not None else None,
                imu_rel_seq=irs_tr[idx] if irs_tr is not None else None,
                imu_slow=s_tr[idx] if s_tr is not None else None,
                imu_fast=f_tr[idx] if f_tr is not None else None,
                has_imu=hi_tr[idx] if hi_tr is not None else None,
                variable_k=variable_k,
            )
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_cuda):
                out = model(
                    rel_feats=rb, ea_logits=eb, imu_slow=sb, imu_fast=fb,
                    has_imu=hib, cand_mask=mb, rel_seq=rsb, imu_rel_seq=irsb,
                )
                loss = F.cross_entropy(out["logits"].float(), yb)  # pure CE on couple_logits path; no KL teacher
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()

        model.eval()
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_cuda):
            v_out = model(
                rel_feats=rel_va, ea_logits=ea_va, imu_slow=s_va, imu_fast=f_va,
                has_imu=hi_va, rel_seq=rs_va, imu_rel_seq=irs_va,
            )
            v_lg = v_out["logits"].float()
            v_acc = float((torch.argmax(v_lg, dim=-1) == y_va).float().mean().item())
            v_ce = float(F.cross_entropy(v_lg, y_va).item())
        score = (round(v_acc, 6), -v_ce)
        if score > best_score:
            best_score = score
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    model.eval()

    # Temperature T fit STRICTLY on calibration_16 (never on train / inner_val / outer_test).
    t_fit, t_split = 1.0, "none (no calibration_gidx supplied; T=1)"
    if ea_ca is not None:
        with torch.no_grad():
            c_out = model(
                rel_feats=rel_ca, ea_logits=ea_ca, imu_slow=s_ca, imu_fast=f_ca,
                has_imu=hi_ca, rel_seq=rs_ca, imu_rel_seq=irs_ca,
            )
        t_fit = model.fit_temperature(c_out["logits"], y_ca)
        t_split = "calibration_gidx"
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    with torch.no_grad():
        te_full = model(
            rel_feats=rel_te, ea_logits=ea_te, imu_slow=s_te, imu_fast=f_te,
            has_imu=hi_te, rel_seq=rs_te, imu_rel_seq=irs_te,
        )
        te_ea_gaze = model(
            rel_feats=_mask_rel_modality(rel_te, keep_gaze=True, keep_imu=False, keep_doa=True),
            ea_logits=ea_te,
            rel_seq=_mask_rel_seq_modality(rs_te, keep_gaze=True, keep_imu=False, keep_doa=True),
        )
        te_ea_imu = model(
            rel_feats=_mask_rel_modality(rel_te, keep_gaze=False, keep_imu=True, keep_doa=True),
            ea_logits=ea_te,
            imu_slow=s_te,
            imu_fast=f_te,
            has_imu=hi_te,
            rel_seq=_mask_rel_seq_modality(rs_te, keep_gaze=False, keep_imu=True, keep_doa=True),
            imu_rel_seq=irs_te,
        )
        te_ea_only = model(
            rel_feats=_mask_rel_modality(rel_te, keep_gaze=True, keep_imu=True, keep_doa=False),
            ea_logits=ea_te,
            imu_slow=s_te,
            imu_fast=f_te,
            has_imu=hi_te,
            rel_seq=_mask_rel_seq_modality(rs_te, keep_gaze=True, keep_imu=True, keep_doa=False),
        )

    return {
        "fold": int(f.get("fold", 0)),
        "te_idx": te,
        "temperature": float(t_fit),
        "temperature_fit_split": t_split,
        "probs_full": te_full["probs"].cpu().numpy(),
        "logits_full": te_full["logits"].cpu().numpy(),
        "alpha_full": te_full["alpha"].cpu().numpy(),
        "alpha_gaze": te_full["alpha_gaze"].cpu().numpy(),
        "alpha_imu": te_full["alpha_imu"].cpu().numpy(),
        "probs_ea_gaze": te_ea_gaze["probs"].cpu().numpy(),
        "probs_ea_imu": te_ea_imu["probs"].cpu().numpy(),
        "probs_ea_fallback": te_ea_only["probs"].cpu().numpy(),
        "state_dict": best_state,
    }


# ----------------------------------------------------------------------------------------
# Statistics: content- AND subject-clustered bootstrap + missingness audit (GEMINI.md §3)
# ----------------------------------------------------------------------------------------
def clustered_bootstrap_ci(
    values: np.ndarray,
    groups: np.ndarray,
    *,
    n_boot: int = 2000,
    seed: int = 42,
) -> dict[str, float | int]:
    """Percentile 95% CI of the mean, resampling whole clusters (`groups`) with replacement."""
    v = np.asarray(values, dtype=np.float64)
    g = np.asarray(groups)
    uniq, inv = np.unique(g, return_inverse=True)
    n_g = len(uniq)
    sums = np.bincount(inv, weights=v, minlength=n_g)
    cnts = np.bincount(inv, minlength=n_g).astype(np.float64)
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, n_g, size=(int(n_boot), n_g))
    means = sums[draws].sum(axis=1) / np.maximum(cnts[draws].sum(axis=1), 1.0)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return {"mean": float(v.mean()), "ci95_lo": float(lo), "ci95_hi": float(hi), "n_clusters": int(n_g), "n_windows": int(len(v))}


def bootstrap_report(
    correct: np.ndarray,
    *,
    content_ids: np.ndarray | None,
    subject_ids: np.ndarray | None,
    n_boot: int = 2000,
    seed: int = 42,
) -> dict[str, Any]:
    """Content-clustered AND subject-clustered CIs (window-level p-values are nominal only)."""
    rep: dict[str, Any] = {"note": "overlapping windows share content/subjects: window-level CIs/p-values are nominal only"}
    for name, ids in (("content_clustered", content_ids), ("subject_clustered", subject_ids)):
        rep[name] = (
            clustered_bootstrap_ci(correct, ids, n_boot=n_boot, seed=seed) if ids is not None else "unavailable: cluster ids not provided"
        )
    return rep


def missingness_audit(
    has_gaze_w: np.ndarray,
    has_imu: np.ndarray,
    *,
    subject_ids: np.ndarray | None = None,
    trial_ids: np.ndarray | None = None,
    window_idx: np.ndarray | None = None,
    attended: np.ndarray | None = None,
    split: np.ndarray | None = None,
) -> dict[str, Any]:
    """Window-validity (not file-presence) coverage stratified by subject/trial/window/speaker/split."""
    gz = np.asarray(has_gaze_w, dtype=bool)
    im = np.asarray(has_imu, dtype=bool)
    out: dict[str, Any] = {
        "n_windows": int(len(gz)),
        "has_gaze_w_frac": float(gz.mean()),
        "has_imu_frac": float(im.mean()),
        "has_both_frac": float((gz & im).mean()),
    }
    strata = {"subject": subject_ids, "trial": trial_ids, "window_idx": window_idx, "attended_speaker": attended, "split": split}
    for name, ids in strata.items():
        if ids is None:
            out[f"by_{name}"] = "unavailable: ids not provided"
            continue
        ids = np.asarray(ids)
        out[f"by_{name}"] = {
            str(u): {"n": int((ids == u).sum()), "has_gaze_w": float(gz[ids == u].mean()), "has_imu": float(im[ids == u].mean())}
            for u in np.unique(ids)
        }
    return out


def run_dynamic_candidate_training(
    *,
    ea_logits: np.ndarray,
    rel_feats: np.ndarray,
    y_all: np.ndarray,
    folds: list[dict[str, Any]],
    out_dir: Path,
    imu_slow: np.ndarray | None = None,
    imu_fast: np.ndarray | None = None,
    has_imu: np.ndarray | None = None,
    epochs: int = 25,
    seed: int = 42,
    content_ids: np.ndarray | None = None,
    subject_ids: np.ndarray | None = None,
    audit_meta: dict[str, np.ndarray] | None = None,
    has_gaze_w: np.ndarray | None = None,
    n_boot: int = 2000,
    doa_source_label: str = DOA_SOURCE_LABEL,
    rel_seq: np.ndarray | None = None,
    use_rel_tcn: bool = False,
    imu_rel_seq: np.ndarray | None = None,
    use_imu_rel_tcn: bool = False,
) -> dict[str, Any]:
    """Train per-fold models on pure `couple_logits` (ea_logits) with no KL teacher."""
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(max(1, os.cpu_count() or 4))
    use_cuda = torch.cuda.is_available()
    if use_cuda:
        torch.backends.cudnn.benchmark = True
    n_gpus = torch.cuda.device_count() if use_cuda else 0

    def _job(fi_f: tuple[int, dict[str, Any]]) -> dict[str, Any]:
        fi, f = fi_f
        dev = torch.device(f"cuda:{fi % n_gpus}") if n_gpus > 1 else torch.device("cuda:0" if use_cuda else "cpu")
        return _train_single_fold(
            ea_logits, rel_feats, y_all, imu_slow, imu_fast, has_imu, f,
            epochs=epochs, seed=seed + fi * 17, device=dev,
            rel_seq_all=rel_seq, use_rel_tcn=use_rel_tcn,
            imu_rel_seq_all=imu_rel_seq, use_imu_rel_tcn=use_imu_rel_tcn,
        )

    if n_gpus > 1 and len(folds) > 1:
        with ThreadPoolExecutor(max_workers=n_gpus) as ex:
            fold_outs = list(ex.map(_job, enumerate(folds)))
    else:
        fold_outs = [_job(item) for item in enumerate(folds)]

    n_total, n_cand = ea_logits.shape
    oof_probs_full = np.full((n_total, n_cand), 1.0 / n_cand, dtype=np.float64)
    oof_logits_full = np.zeros((n_total, n_cand), dtype=np.float64)
    oof_alpha = np.zeros((n_total, n_cand), dtype=np.float64)
    oof_alpha_gaze = np.zeros((n_total, n_cand), dtype=np.float64)
    oof_alpha_imu = np.zeros((n_total, n_cand), dtype=np.float64)
    oof_probs_ea_gaze = np.full((n_total, n_cand), 1.0 / n_cand, dtype=np.float64)
    oof_probs_ea_imu = np.full((n_total, n_cand), 1.0 / n_cand, dtype=np.float64)
    oof_probs_fallback = np.full((n_total, n_cand), 1.0 / n_cand, dtype=np.float64)
    covered = np.zeros(n_total, dtype=bool)

    for fo in fold_outs:
        te = fo["te_idx"]
        covered[te] = True
        oof_probs_full[te] = fo["probs_full"]
        oof_logits_full[te] = fo["logits_full"]
        oof_alpha[te] = fo["alpha_full"]
        oof_alpha_gaze[te] = fo["alpha_gaze"]
        oof_alpha_imu[te] = fo["alpha_imu"]
        oof_probs_ea_gaze[te] = fo["probs_ea_gaze"]
        oof_probs_ea_imu[te] = fo["probs_ea_imu"]
        oof_probs_fallback[te] = fo["probs_ea_fallback"]
        torch.save(fo["state_dict"], out_dir / f"dynamic_candidate_fold{fo['fold']}.pt")

    acc_ea_raw = float(np.mean(np.argmax(ea_logits, axis=-1) == y_all))
    acc_fallback = float(np.mean(np.argmax(oof_probs_fallback, axis=-1) == y_all))
    acc_ea_gaze = float(np.mean(np.argmax(oof_probs_ea_gaze, axis=-1) == y_all))
    acc_ea_imu = float(np.mean(np.argmax(oof_probs_ea_imu, axis=-1) == y_all))
    correct_full = (np.argmax(oof_probs_full, axis=-1) == y_all)
    acc_full = float(correct_full.mean())

    np.savez_compressed(
        out_dir / "dynamic_candidate_oof.npz",
        y_all=y_all,
        probs_full=oof_probs_full,
        logits_full=oof_logits_full,
        alpha_full=oof_alpha,
        alpha_gaze=oof_alpha_gaze,
        alpha_imu=oof_alpha_imu,
        probs_ea_gaze=oof_probs_ea_gaze,
        probs_ea_imu=oof_probs_ea_imu,
        probs_ea_fallback=oof_probs_fallback,
        ea_logits_raw=ea_logits,
        covered=covered,
    )

    cov = covered if covered.any() else np.ones(n_total, dtype=bool)
    boot = bootstrap_report(
        correct_full[cov],
        content_ids=None if content_ids is None else np.asarray(content_ids)[cov],
        subject_ids=None if subject_ids is None else np.asarray(subject_ids)[cov],
        n_boot=n_boot,
        seed=seed,
    )
    miss = None
    if has_gaze_w is not None or has_imu is not None:
        gz = np.ones(n_total, dtype=bool) if has_gaze_w is None else np.asarray(has_gaze_w, dtype=bool)
        im = np.ones(n_total, dtype=bool) if has_imu is None else np.asarray(has_imu, dtype=bool)
        miss = missingness_audit(gz, im, **(audit_meta or {}))

    summary = {
        "n_windows": int(n_total),
        "n_windows_evaluated_outer_test": int(cov.sum()),
        "n_candidates": int(n_cand),
        "imu_integrated": bool(imu_slow is not None),
        "acc_ea_raw": acc_ea_raw,
        "acc_ea_fallback_no_doa": acc_fallback,
        "acc_ea_plus_gaze": acc_ea_gaze,
        "acc_ea_plus_imu": acc_ea_imu,
        "acc_ea_plus_gaze_plus_imu": acc_full,
        "mean_gate_alpha_gaze": float(np.mean(oof_alpha_gaze)),
        "mean_gate_alpha_imu": float(np.mean(oof_alpha_imu)),
        "epochs": int(epochs),
        "n_gpus_used": int(n_gpus),
        "doa_source": doa_source_label,
        "teacher_policy": TEACHER_POLICY,
        "training_k_t_choices": list(K_T_CHOICES),
        "training_k_max": K_MAX_TRAIN,
        "temperature_per_fold": {int(fo["fold"]): fo["temperature"] for fo in fold_outs},
        "temperature_fit_split": sorted({fo["temperature_fit_split"] for fo in fold_outs}),
        "bootstrap_acc_ea_plus_gaze_plus_imu": boot,
        "missingness_audit": miss,
    }
    (out_dir / "dynamic_candidate_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    logger.info(
        "DynamicCandidateAAD complete [%s]: ea=%.4f | ea+gaze=%.4f | ea+imu=%.4f | ea+gaze+imu=%.4f",
        "oracle-DOA proxy", acc_fallback, acc_ea_gaze, acc_ea_imu, acc_full,
    )
    return summary


def _build_synthetic_inputs(
    n_win: int = 200, n_cand: int = 4, seed: int = 42
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[dict[str, Any]]]:
    rng = np.random.default_rng(seed)
    y = rng.integers(0, n_cand, size=n_win, dtype=np.int64)
    ea = rng.normal(0.0, 0.5, size=(n_win, n_cand)).astype(np.float32)
    ea[np.arange(n_win), y] += 0.9

    cand_dirs = azimuth_deg_to_head_unit_vec(np.array(MAESTRO_SPEAKER_AZIMUTH_DEG[:n_cand], dtype=np.float32))
    t_len = 64
    g_seq = np.zeros((n_win, t_len, 3), dtype=np.float32)
    gyro = rng.normal(0.0, 0.05, size=(n_win, t_len, 3)).astype(np.float32)
    acc = rng.normal(0.0, 0.05, size=(n_win, t_len, 3)).astype(np.float32)
    for i in range(n_win):
        base = cand_dirs[y[i]][None, :] + rng.normal(0.0, 0.15, size=(t_len, 3)).astype(np.float32)
        g_seq[i] = base / np.maximum(np.linalg.norm(base, axis=-1, keepdims=True), 1e-6)
        acc[i] += 0.1 * cand_dirs[y[i]][None, :]

    g_val = np.ones((n_win, t_len), dtype=np.float32)
    imu_val = np.ones((n_win, t_len), dtype=np.float32)
    c_dirs_b = np.broadcast_to(cand_dirs[None, :, :], (n_win, n_cand, 3)).copy()
    doa_c = np.ones((n_win, n_cand), dtype=np.float32)

    rel = compute_candidate_relative_features(
        torch.from_numpy(g_seq),
        torch.from_numpy(g_val),
        torch.from_numpy(c_dirs_b),
        torch.from_numpy(doa_c),
        imu_gyro_head=torch.from_numpy(gyro),
        imu_acc_head=torch.from_numpy(acc),
        imu_valid=torch.from_numpy(imu_val),
        fs=TARGET_FS,
    ).numpy()

    imu_slow = rng.normal(0.0, 0.1, size=(n_win, t_len, len(SLOW_CHANNELS))).astype(np.float32)
    imu_fast = rng.normal(0.0, 0.1, size=(n_win, t_len, len(FAST_CHANNELS))).astype(np.float32)
    has_imu = np.ones(n_win, dtype=bool)

    folds = []
    fsz = n_win // 5
    for k in range(5):
        te = np.arange(k * fsz, (k + 1) * fsz)
        rem = np.setdiff1d(np.arange(n_win), te)
        va = rem[:fsz]
        cal = rem[fsz:2 * fsz]
        tr = rem[2 * fsz:]
        folds.append({
            "fold": k, "train_gidx": tr.tolist(), "inner_val_gidx": va.tolist(),
            "calibration_gidx": cal.tolist(), "outer_test_gidx": te.tolist(),
        })
    return ea, rel, y, imu_slow, imu_fast, has_imu, folds


def _load_cluster_meta(path: Path | None, n_win: int) -> dict[str, np.ndarray]:
    """Optional per-window ids: subject_id, content_id, trial_id, window_idx, (has_gaze_w)."""
    if path is None:
        return {}
    with np.load(path, allow_pickle=False) as z:
        meta = {k: np.asarray(z[k]) for k in z.files}
    for k, v in meta.items():
        if len(v) != n_win:
            raise ValueError(f"meta array {k!r} has length {len(v)} != n_windows {n_win}")
    return meta


def main() -> None:
    parser = argparse.ArgumentParser(description="Train DynamicCandidateAADNet with Gaze + IMU (pure couple_logits, no KL teacher)")
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "outputs" / "dynamic_candidate_aad")
    parser.add_argument("--gaze-cache-npz", type=Path, default=None)
    parser.add_argument("--imu-seq-npz", type=Path, default=None)
    parser.add_argument(
        "--pure-couple-logits-npz", type=Path, default=None,
        help="Stage-1 output (scripts/64): keys `couple_logits` (N,4) from include_spatial_head=False and `y_all`.",
    )
    parser.add_argument("--meta-npz", type=Path, default=None,
                        help="per-window ids: subject_id, content_id (required for clustered CIs), trial_id, window_idx, attended")
    parser.add_argument("--split-manifest", type=Path, default=None)
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--n-boot", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--gaze-free-imu", action="store_true",
                        help="Include gaze-free horizontal yaw-toward-candidate IMU features (rel_dim=16).")
    parser.add_argument("--use-rel-tcn", action="store_true",
                        help="Enable CandidateRelativeTemporalTCN over temporal candidate-relative gaze+IMU sequence.")
    parser.add_argument("--use-imu-rel-tcn", action="store_true",
                        help="Enable gaze-free CandidateRelativeTemporalTCN over IMU-to-candidate yaw/turn/acc sequence.")
    parser.add_argument("--synthetic-smoke", action="store_true")
    args = parser.parse_args()

    if args.synthetic_smoke:
        ea, rel, y, s_w, f_w, hi, folds = _build_synthetic_inputs()
        run_dynamic_candidate_training(
            ea_logits=ea, rel_feats=rel, y_all=y, folds=folds, out_dir=args.out_dir,
            imu_slow=s_w, imu_fast=f_w, has_imu=hi, epochs=5, seed=args.seed,
            doa_source_label="SYNTHETIC_SMOKE (not MAESTRO; CI plumbing only)",
        )
        return

    if args.gaze_cache_npz is None or args.pure_couple_logits_npz is None or args.split_manifest is None:
        raise ValueError("--gaze-cache-npz, --pure-couple-logits-npz, and --split-manifest are required")

    manifest = json.loads(args.split_manifest.read_text(encoding="utf-8"))
    for fo in manifest["folds"]:
        if "calibration_gidx" not in fo:
            raise ValueError("split manifest folds must contain `calibration_gidx` (calibration_16) for temperature fitting")
    with np.load(args.gaze_cache_npz, allow_pickle=False) as zg:
        seq_causal = zg["seq_causal"].astype(np.float32)
    with np.load(args.pure_couple_logits_npz, allow_pickle=False) as zp:
        key = "couple_logits" if "couple_logits" in zp.files else "pure_couple_logits"
        if key not in zp.files:
            raise ValueError("pure-couple-logits npz must contain `couple_logits` (include_spatial_head=False)")
        ea_logits = zp[key].astype(np.float32)
        y_all = zp["y_all"].astype(np.int64)

    meta = _load_cluster_meta(args.meta_npz, len(y_all))
    if "subject_id" not in meta or "content_id" not in meta:
        raise ValueError("--meta-npz with `subject_id` and `content_id` is required for clustered bootstrap CIs")

    imu_slow = imu_fast = has_imu = imu_gyro_rad = imu_acc_mps2 = imu_valid = None
    if args.imu_seq_npz is not None and args.imu_seq_npz.exists():
        with np.load(args.imu_seq_npz, allow_pickle=False) as zi:
            imu_slow = zi["slow" if "slow" in zi.files else "slow_w"].astype(np.float32)
            imu_fast = zi["fast" if "fast" in zi.files else "fast_w"].astype(np.float32)
            has_imu = zi["has_imu"].astype(bool)
        imu_gyro_rad = np.deg2rad(
            imu_fast[:, :, [_F_IDX["gx_corr_s"], _F_IDX["gy_corr_s"], _F_IDX["gz_corr_s"]]] * float(GYRO_SCALE_DPS)
        ).astype(np.float32)
        # acc_dyn_* = gravity-removed linear acceleration (validated by compute_candidate_relative_features)
        imu_acc_mps2 = (
            imu_fast[:, :, [_F_IDX["acc_dyn_x_s"], _F_IDX["acc_dyn_y_s"], _F_IDX["acc_dyn_z_s"]]] * float(ACC_SCALE_MPS2)
        ).astype(np.float32)
        imu_valid = (imu_slow[:, :, _S_IDX["sample_valid"]] > 0.5).astype(np.float32)
        imu_valid[~has_imu] = 0.0

    g_unit, g_val = extract_headset_gaze_unit_vectors(seq_causal)
    # ORACLE-DOA PROXY: perfect known loudspeaker azimuths, not an estimated DOA.
    cand_dirs = azimuth_deg_to_head_unit_vec(np.array(MAESTRO_SPEAKER_AZIMUTH_DEG, dtype=np.float32))
    n_win = len(y_all)
    c_dirs_b = np.broadcast_to(cand_dirs[None, :, :], (n_win, 4, 3)).copy()
    doa_c = np.ones((n_win, 4), dtype=np.float32)

    rel_feats = compute_candidate_relative_features(
        torch.from_numpy(g_unit),
        torch.from_numpy(g_val.astype(np.float32)),
        torch.from_numpy(c_dirs_b),
        torch.from_numpy(doa_c),
        imu_gyro_head=torch.from_numpy(imu_gyro_rad) if imu_gyro_rad is not None else None,
        imu_acc_head=torch.from_numpy(imu_acc_mps2) if imu_acc_mps2 is not None else None,
        imu_valid=torch.from_numpy(imu_valid) if imu_valid is not None else None,
        fs=TARGET_FS,
        include_gaze_free_yaw=bool(args.gaze_free_imu),
    ).numpy()

    split = np.full(n_win, "unassigned", dtype=object)
    f0 = manifest["folds"][0]
    for name, key in (("train_52", "train_gidx"), ("inner_val_12", "inner_val_gidx"),
                      ("calibration_16", "calibration_gidx"), ("outer_test_20", "outer_test_gidx")):
        split[np.asarray(f0[key], dtype=np.int64)] = name  # fold-0 labels (contents are partitioned per fold)

    rel_seq = None
    if args.use_rel_tcn:
        g_idx = {n: i for i, n in enumerate(CAUSAL_GAZE_CHANNELS)}
        lp = seq_causal[:, :, g_idx["L_pupil"]]
        rp = seq_causal[:, :, g_idx["R_pupil"]]
        lpv = seq_causal[:, :, g_idx["L_pupil_valid"]] > 0.5
        rpv = seq_causal[:, :, g_idx["R_pupil_valid"]] > 0.5
        p_valid = (lpv | rpv).astype(np.float32)
        p_mean = np.where(lpv & rpv, 0.5 * (lp + rp), np.where(lpv, lp, np.where(rpv, rp, 0.0))).astype(np.float32)
        chunks = []
        for s0 in range(0, n_win, 1000):
            s1 = min(n_win, s0 + 1000)
            chunks.append(
                compute_candidate_relative_sequence(
                    torch.from_numpy(g_unit[s0:s1]),
                    torch.from_numpy(g_val[s0:s1].astype(np.float32)),
                    torch.from_numpy(c_dirs_b[s0:s1]),
                    torch.from_numpy(doa_c[s0:s1]),
                    imu_gyro_head=torch.from_numpy(imu_gyro_rad[s0:s1]) if imu_gyro_rad is not None else None,
                    imu_acc_head=torch.from_numpy(imu_acc_mps2[s0:s1]) if imu_acc_mps2 is not None else None,
                    imu_valid=torch.from_numpy(imu_valid[s0:s1]) if imu_valid is not None else None,
                    pupil_mean=torch.from_numpy(p_mean[s0:s1]),
                    pupil_valid=torch.from_numpy(p_valid[s0:s1]),
                    include_gaze_speed=True,
                    fs=TARGET_FS,
                    stride=4,
                ).numpy()
            )
        rel_seq = np.concatenate(chunks, axis=0)
        logger.info("Computed rel_seq shape=%s (%.1f MB)", tuple(rel_seq.shape), rel_seq.nbytes / 1e6)

    imu_rel_seq = None
    if args.use_imu_rel_tcn and imu_gyro_rad is not None and imu_acc_mps2 is not None and imu_valid is not None:
        imu_rel_yaw = imu_slow[:, :, _S_IDX["rel_yaw_rad"]] if imu_slow is not None else None
        ichunks = []
        for s0 in range(0, n_win, 1000):
            s1 = min(n_win, s0 + 1000)
            ichunks.append(
                compute_imu_candidate_relative_sequence(
                    torch.from_numpy(imu_gyro_rad[s0:s1]),
                    torch.from_numpy(imu_acc_mps2[s0:s1]),
                    torch.from_numpy(imu_valid[s0:s1]),
                    torch.from_numpy(c_dirs_b[s0:s1]),
                    torch.from_numpy(doa_c[s0:s1]),
                    imu_rel_yaw=torch.from_numpy(imu_rel_yaw[s0:s1]) if imu_rel_yaw is not None else None,
                    fs=TARGET_FS,
                    stride=4,
                ).numpy()
            )
        imu_rel_seq = np.concatenate(ichunks, axis=0)
        logger.info("Computed imu_rel_seq shape=%s (%.1f MB)", tuple(imu_rel_seq.shape), imu_rel_seq.nbytes / 1e6)

    run_dynamic_candidate_training(
        ea_logits=ea_logits,
        rel_feats=rel_feats,
        y_all=y_all,
        folds=manifest["folds"],
        out_dir=args.out_dir,
        imu_slow=imu_slow,
        imu_fast=imu_fast,
        has_imu=has_imu,
        epochs=args.epochs,
        seed=args.seed,
        rel_seq=rel_seq,
        use_rel_tcn=bool(args.use_rel_tcn),
        imu_rel_seq=imu_rel_seq,
        use_imu_rel_tcn=bool(args.use_imu_rel_tcn),
        content_ids=meta["content_id"],
        subject_ids=meta["subject_id"],
        has_gaze_w=(g_val.any(axis=1)),
        audit_meta={
            "subject_ids": meta.get("subject_id"),
            "trial_ids": meta.get("trial_id"),
            "window_idx": meta.get("window_idx"),
            "attended": y_all,
            "split": split.astype(str),
        },
        n_boot=args.n_boot,
    )
    # has_imu is passed to the audit through run_dynamic_candidate_training(has_imu=...)


if __name__ == "__main__":
    main()
