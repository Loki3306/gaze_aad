"""Headset-frame candidate-relative spatial & behavioral geometry features.

Computes SO(3) rotation-invariant, candidate-permutation-equivariant
relationship vectors `r_k` for arbitrary K candidate audio sources in the
user's headset coordinate frame:
  - Never uses world-frame yaw as a fixed-room speaker shortcut.
  - Never assumes fixed speaker count (works for any K >= 2).
  - Cleanly disables DOA-dependent features when `doa_conf == 0`, and
    disables gaze/IMU features independently when those modalities are missing.
"""

from __future__ import annotations

import math

import numpy as np
import torch

from src.preprocessing.gaze_preprocessing import CAUSAL_GAZE_CHANNELS, TARGET_FS

_CH = {name: i for i, name in enumerate(CAUSAL_GAZE_CHANNELS)}

# Standard MAESTRO 4 loudspeaker azimuths in degrees (only used to construct
# headset-frame candidate unit vectors during MAESTRO training/simulation)
MAESTRO_SPEAKER_AZIMUTH_DEG: tuple[float, ...] = (-67.5, -22.5, 22.5, 67.5)

CANDIDATE_REL_FEATURE_NAMES: tuple[str, ...] = (
    "cos_align_mean",
    "cos_align_last",
    "cross_norm_mean",
    "gaze_vel_toward_cand",
    "dwell_near_cand",
    "align_stability",
    "head_motion_toward_cand",
    "head_motion_toward_cand_abs",
    "head_acc_toward_cand",
    "imu_gyro_mag_mean",
    "imu_acc_mag_mean",
    "gaze_conf",
    "doa_conf",
    "imu_conf",
)

GAZE_FREE_IMU_FEATURE_NAMES: tuple[str, ...] = (
    "imu_yaw_toward_cand",
    "imu_yaw_toward_cand_abs",
)
CANDIDATE_REL_16_FEATURE_NAMES: tuple[str, ...] = CANDIDATE_REL_FEATURE_NAMES + GAZE_FREE_IMU_FEATURE_NAMES


def azimuth_deg_to_head_unit_vec(az_deg: np.ndarray | torch.Tensor) -> np.ndarray | torch.Tensor:
    """Convert horizontal azimuth angle(s) in degrees (+right, 0=front) to unit vectors `(..., 3)`."""
    if isinstance(az_deg, torch.Tensor):
        rad = torch.deg2rad(az_deg.float())
        return torch.stack([torch.sin(rad), torch.zeros_like(rad), torch.cos(rad)], dim=-1)
    rad = np.deg2rad(np.asarray(az_deg, dtype=np.float32))
    return np.stack([np.sin(rad), np.zeros_like(rad, dtype=np.float32), np.cos(rad)], axis=-1).astype(np.float32)


def extract_headset_gaze_unit_vectors(
    seq_causal_w: np.ndarray,
    *,
    fresh_gap_sec: float = 0.06,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract headset-frame gaze unit vectors `(N, T, 3)` and freshness mask `(N, T)`."""
    arr = np.asarray(seq_causal_w, dtype=np.float32)
    g3 = arr[:, :, [_CH["gaze3d_x"], _CH["gaze3d_y"], _CH["gaze3d_z"]]]
    v3 = (arr[:, :, _CH["gaze3d_valid"]] > 0.5) & (arr[:, :, _CH["gaze3d_gap_sec"]] <= float(fresh_gap_sec))
    norm = np.linalg.norm(g3, axis=-1, keepdims=True)
    valid = v3 & (norm[..., 0] > 1e-6)
    g_unit = np.where(norm > 1e-6, g3 / np.maximum(norm, 1e-6), 0.0).astype(np.float32)
    g_unit[~valid] = 0.0
    return g_unit, valid


# Gravity-removed linear acceleration contract: a gravity-contaminated accelerometer
# has a DC component of ~9.81 m/s^2 along the (head-frame) gravity direction, which
# would leak a head-pitch/roll-dependent, candidate-projected bias into
# `head_acc_toward_cand`. Mean valid |a| above this bound is rejected.
MAX_LINEAR_ACC_MEAN_NORM_MPS2: float = 4.0


def validate_gravity_removed_linear_acc(
    imu_acc_head: torch.Tensor,
    imu_valid: torch.Tensor | None = None,
    *,
    max_mean_norm: float = MAX_LINEAR_ACC_MEAN_NORM_MPS2,
) -> None:
    """Raise ValueError if `imu_acc_head` (B, T, 3, m/s^2) looks gravity-contaminated."""
    if imu_acc_head.ndim != 3 or imu_acc_head.shape[-1] != 3:
        raise ValueError(f"imu_acc_head must be (B, T, 3), got {tuple(imu_acc_head.shape)}")
    mag = torch.linalg.norm(imu_acc_head.float(), dim=-1)  # (B, T)
    if imu_valid is None:
        w = torch.ones_like(mag)
    else:
        w = imu_valid.float()
    mean_mag = (mag * w).sum(dim=1) / w.sum(dim=1).clamp(min=1.0)
    worst = float(mean_mag.max().item()) if mean_mag.numel() else 0.0
    if worst > float(max_mean_norm):
        raise ValueError(
            f"imu_acc_head must be gravity-removed linear acceleration; mean |a|={worst:.2f} m/s^2 "
            f"exceeds {max_mean_norm} (looks like raw specific force incl. ~9.81 m/s^2 gravity)."
        )


def compute_candidate_relative_features(
    gaze_dir_head: torch.Tensor,
    gaze_valid: torch.Tensor,
    cand_dir_head: torch.Tensor,
    doa_conf: torch.Tensor,
    *,
    imu_gyro_head: torch.Tensor | None = None,
    imu_acc_head: torch.Tensor | None = None,
    imu_valid: torch.Tensor | None = None,
    fs: float = TARGET_FS,
    dwell_deg: float = 15.0,
    cand_mask: torch.Tensor | None = None,
    validate_linear_acc: bool = True,
    include_gaze_free_yaw: bool = False,
) -> torch.Tensor:
    """Compute SO(3)-invariant candidate-relative relationship tensor `(B, K_max, 14)`.

    All directional inputs (`gaze_dir_head`, `cand_dir_head`, `imu_gyro_head`,
    `imu_acc_head`) are strictly in the headset coordinate frame.

    `imu_acc_head` MUST be gravity-removed linear acceleration in m/s^2 (e.g. the
    `acc_dyn_*` channels, or VQF/strapdown output after gravity subtraction). It is
    validated (disable with `validate_linear_acc=False`).

    `cand_mask` (B, K_max) bool: True = active candidate slot. Features are computed
    independently per candidate, so active-slot features are exactly invariant to the
    padding content/size; inactive slots are returned as all-zero rows (including the
    confidences). `None` means all slots active (backward compatible).
    """
    bsz, t_len, _ = gaze_dir_head.shape
    n_cand = cand_dir_head.shape[1]
    device = gaze_dir_head.device
    dtype = gaze_dir_head.dtype
    if cand_mask is not None:
        cand_mask = cand_mask.to(device=device).bool()
        if tuple(cand_mask.shape) != (bsz, n_cand):
            raise ValueError(f"cand_mask must be (B, K)={(bsz, n_cand)}, got {tuple(cand_mask.shape)}")
        doa_conf = doa_conf * cand_mask.to(doa_conf.dtype)
    if imu_acc_head is not None and validate_linear_acc:
        validate_gravity_removed_linear_acc(imu_acc_head, imu_valid)

    if cand_dir_head.ndim == 3:
        d_k = cand_dir_head.unsqueeze(2).expand(bsz, n_cand, t_len, 3)
    else:
        d_k = cand_dir_head
    d_norm = torch.linalg.norm(d_k, dim=-1, keepdim=True).clamp(min=1e-6)
    d_unit = d_k / d_norm  # (B, K, T, 3)

    g_exp = gaze_dir_head.unsqueeze(1).expand(bsz, n_cand, t_len, 3)  # (B, K, T, 3)
    gv = gaze_valid.float()  # (B, T)
    gaze_conf = gv.mean(dim=1, keepdim=True).expand(bsz, n_cand)  # (B, K)
    doa_c = doa_conf.float().clamp(0.0, 1.0)  # (B, K)
    gaze_doa_ok = ((gaze_conf > 0.0) & (doa_c > 0.0)).float()

    gv_exp = gv.unsqueeze(1)  # (B, 1, T)
    gv_sum = gv.sum(dim=1, keepdim=True).clamp(min=1.0)  # (B, 1)

    # 1. Gaze-source alignment & cross-product norm (SO(3)-invariant)
    cos_t = (g_exp * d_unit).sum(dim=-1)  # (B, K, T)
    cos_mean = (cos_t * gv_exp).sum(dim=-1) / gv_sum
    idx_t = torch.arange(t_len, device=device, dtype=torch.long).unsqueeze(0).expand(bsz, t_len)
    last_idx = torch.where(gv > 0.5, idx_t, torch.zeros_like(idx_t)).argmax(dim=1)
    cos_last = cos_t[torch.arange(bsz, device=device), :, last_idx]

    cross_t = torch.linalg.cross(g_exp, d_unit, dim=-1)
    cross_norm = torch.linalg.norm(cross_t, dim=-1)
    cross_mean = (cross_norm * gv_exp).sum(dim=-1) / gv_sum

    # 2. Gaze velocity toward candidate k
    if t_len >= 2:
        dg = (gaze_dir_head[:, 1:, :] - gaze_dir_head[:, :-1, :]) * float(fs)
        gv_pair = (gv[:, 1:] * gv[:, :-1]).unsqueeze(1)
        g_vel_proj = (dg.unsqueeze(1) * d_unit[:, :, 1:, :]).sum(dim=-1)
        vel_toward = (g_vel_proj * gv_pair).sum(dim=-1) / gv_pair.sum(dim=-1).clamp(min=1.0)
    else:
        vel_toward = torch.zeros((bsz, n_cand), device=device, dtype=dtype)

    # 3. Gaze dwell & stability near candidate k
    cos_thresh = math.cos(math.radians(float(dwell_deg)))
    dwell_near = (((cos_t >= cos_thresh).float()) * gv_exp).sum(dim=-1) / gv_sum
    diff_sq = ((cos_t - cos_mean.unsqueeze(-1)) ** 2) * gv_exp
    align_std = torch.sqrt((diff_sq.sum(dim=-1) / gv_sum).clamp(min=0.0))
    align_stab = torch.where(gaze_doa_ok > 0.5, 1.0 / (1.0 + align_std), torch.zeros_like(align_std))

    # 4. Candidate-relative IMU features in headset frame (all SO(3)-invariant)
    if imu_gyro_head is not None and imu_valid is not None:
        iv = imu_valid.float()
        imu_conf = iv.mean(dim=1, keepdim=True).expand(bsz, n_cand)
        imu_ok = (imu_conf > 0.0).float()
        imu_doa_ok = ((imu_conf > 0.0) & (doa_c > 0.0)).float()
        all_ok = ((gaze_conf > 0.0) & (imu_conf > 0.0) & (doa_c > 0.0)).float()

        iv_sum = iv.sum(dim=1, keepdim=True).clamp(min=1.0)
        gyro_mag = torch.linalg.norm(imu_gyro_head, dim=-1)  # (B, T)
        imu_gyro_mag_mean = ((gyro_mag * iv).sum(dim=1, keepdim=True) / iv_sum).expand(bsz, n_cand) * imu_ok

        # Angular velocity projected onto relative gaze-source axis: dot(omega, cross(g, d_k))
        g_cross_d = torch.linalg.cross(g_exp, d_unit, dim=-1)  # (B, K, T, 3)
        hm_t = (imu_gyro_head.unsqueeze(1) * g_cross_d).sum(dim=-1)  # (B, K, T)
        giv = (gv * iv).unsqueeze(1)
        giv_sum = giv.sum(dim=-1).clamp(min=1.0)
        head_toward = ((hm_t * giv).sum(dim=-1) / giv_sum) * all_ok
        head_toward_abs = ((torch.abs(hm_t) * giv).sum(dim=-1) / giv_sum) * all_ok

        if imu_acc_head is not None:
            acc_mag = torch.linalg.norm(imu_acc_head, dim=-1)
            imu_acc_mag_mean = ((acc_mag * iv).sum(dim=1, keepdim=True) / iv_sum).expand(bsz, n_cand) * imu_ok
            acc_proj = (imu_acc_head.unsqueeze(1) * d_unit).sum(dim=-1)  # (B, K, T)
            head_acc_toward = ((acc_proj * iv.unsqueeze(1)).sum(dim=-1) / iv_sum) * imu_doa_ok
        else:
            imu_acc_mag_mean = torch.zeros((bsz, n_cand), device=device, dtype=dtype)
            head_acc_toward = torch.zeros((bsz, n_cand), device=device, dtype=dtype)
        # Gaze-free horizontal head-turn alignment: omega_y * d_k_x (gated only by imu_doa_ok)
        yaw_hm_t = imu_gyro_head[:, :, 1].unsqueeze(1) * d_unit[:, :, :, 0]  # (B, K, T)
        imu_yaw_toward = ((yaw_hm_t * iv.unsqueeze(1)).sum(dim=-1) / iv_sum) * imu_doa_ok
        imu_yaw_toward_abs = ((torch.abs(yaw_hm_t) * iv.unsqueeze(1)).sum(dim=-1) / iv_sum) * imu_doa_ok
    else:
        imu_conf = torch.zeros((bsz, n_cand), device=device, dtype=dtype)
        head_toward = torch.zeros((bsz, n_cand), device=device, dtype=dtype)
        head_toward_abs = torch.zeros((bsz, n_cand), device=device, dtype=dtype)
        head_acc_toward = torch.zeros((bsz, n_cand), device=device, dtype=dtype)
        imu_gyro_mag_mean = torch.zeros((bsz, n_cand), device=device, dtype=dtype)
        imu_acc_mag_mean = torch.zeros((bsz, n_cand), device=device, dtype=dtype)
        imu_yaw_toward = torch.zeros((bsz, n_cand), device=device, dtype=dtype)
        imu_yaw_toward_abs = torch.zeros((bsz, n_cand), device=device, dtype=dtype)

    feat_list = [
        cos_mean * gaze_doa_ok,
        cos_last * gaze_doa_ok,
        cross_mean * gaze_doa_ok,
        vel_toward * gaze_doa_ok,
        dwell_near * gaze_doa_ok,
        align_stab * gaze_doa_ok,
        head_toward,
        head_toward_abs,
        head_acc_toward,
        imu_gyro_mag_mean,
        imu_acc_mag_mean,
        gaze_conf,
        doa_c,
        imu_conf,
    ]
    if include_gaze_free_yaw:
        feat_list.extend([imu_yaw_toward, imu_yaw_toward_abs])
    feats = torch.stack(feat_list, dim=-1)
    feats = torch.nan_to_num(feats, nan=0.0, posinf=0.0, neginf=0.0)
    if cand_mask is not None:
        feats = feats * cand_mask.unsqueeze(-1).to(feats.dtype)
    return feats


CANDIDATE_REL_SEQ_CHANNELS: tuple[str, ...] = (
    "cos_align_t",
    "sin_align_t",
    "d_cos_align_t",
    "dwell_15_t",
    "dwell_30_t",
    "gaze_valid_t",
    "head_motion_toward_cand_t",
    "head_acc_toward_cand_t",
)


def compute_candidate_relative_sequence(
    gaze_dir_head: torch.Tensor,
    gaze_valid: torch.Tensor,
    cand_dir_head: torch.Tensor,
    doa_conf: torch.Tensor,
    *,
    imu_gyro_head: torch.Tensor | None = None,
    imu_acc_head: torch.Tensor | None = None,
    imu_valid: torch.Tensor | None = None,
    pupil_mean: torch.Tensor | None = None,
    pupil_valid: torch.Tensor | None = None,
    include_gaze_speed: bool = False,
    fs: float = TARGET_FS,
    stride: int = 4,
    cand_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute SO(3)-invariant, permutation-equivariant temporal features `(B, K, 8, T_sub)`.

    Strictly causal (backward finite difference only) and zero-preserving when
    `doa_conf == 0` or modalities are invalid.
    """
    bsz, n_steps, _ = gaze_dir_head.shape
    n_cand = cand_dir_head.shape[1]
    device = gaze_dir_head.device
    dtype = gaze_dir_head.dtype
    s = max(1, int(stride))

    g_sub = gaze_dir_head[:, ::s, :]
    gv_sub = gaze_valid[:, ::s].to(dtype)
    t_sub = g_sub.shape[1]
    fs_sub = float(fs) / float(s)

    g_norm = torch.linalg.norm(g_sub, dim=-1, keepdim=True).clamp(min=1e-6)
    g_unit = torch.where(gv_sub.unsqueeze(-1) > 0.5, g_sub / g_norm, torch.zeros_like(g_sub))
    d_norm = torch.linalg.norm(cand_dir_head, dim=-1, keepdim=True).clamp(min=1e-6)
    d_unit = (cand_dir_head / d_norm).unsqueeze(2)  # (B, K, 1, 3)
    g_exp = g_unit.unsqueeze(1)  # (B, 1, T_sub, 3)

    doa_c = doa_conf.clamp(0.0, 1.0).unsqueeze(-1)  # (B, K, 1)
    gv_k = gv_sub.unsqueeze(1)  # (B, 1, T_sub)
    gaze_ok = gv_k * (doa_c > 0.0).to(dtype) * doa_c

    cos_t = (g_exp * d_unit).sum(dim=-1) * gaze_ok  # (B, K, T_sub)
    sin_t = torch.linalg.norm(torch.linalg.cross(g_exp, d_unit, dim=-1), dim=-1) * gaze_ok

    d_cos = torch.zeros_like(cos_t)
    if t_sub > 1:
        both_v = gv_k[:, :, 1:] * gv_k[:, :, :-1]
        d_cos[:, :, 1:] = (cos_t[:, :, 1:] - cos_t[:, :, :-1]) * fs_sub * both_v * (doa_c > 0.0).to(dtype) * doa_c

    dwell_15 = (cos_t >= math.cos(math.radians(15.0))).to(dtype) * gaze_ok
    dwell_30 = (cos_t >= math.cos(math.radians(30.0))).to(dtype) * gaze_ok

    if imu_gyro_head is not None and imu_valid is not None:
        ig_sub = imu_gyro_head[:, ::s, :]
        iv_sub = imu_valid[:, ::s].to(dtype).unsqueeze(1) * doa_c
        g_cross_d = torch.linalg.cross(g_exp, d_unit, dim=-1)
        hm_t = (ig_sub.unsqueeze(1) * g_cross_d).sum(dim=-1) * gv_k * iv_sub
        if imu_acc_head is not None:
            ia_sub = imu_acc_head[:, ::s, :]
            ha_t = (ia_sub.unsqueeze(1) * d_unit).sum(dim=-1) * iv_sub
        else:
            ha_t = torch.zeros_like(cos_t)
    else:
        hm_t = torch.zeros_like(cos_t)
        ha_t = torch.zeros_like(cos_t)

    chans = [cos_t, sin_t, d_cos, dwell_15, dwell_30, gaze_ok, hm_t, ha_t]
    if include_gaze_speed:
        g_spd = torch.zeros_like(cos_t)
        if t_sub > 1:
            both_v = gv_k[:, :, 1:] * gv_k[:, :, :-1]
            dg = torch.linalg.norm(g_exp[:, :, 1:, :] - g_exp[:, :, :-1, :], dim=-1)
            g_spd[:, :, 1:] = dg * fs_sub * both_v * (doa_c > 0.0).to(dtype) * doa_c
        chans.append(g_spd)
    if pupil_mean is not None and pupil_valid is not None:
        p_sub = pupil_mean[:, ::s].to(dtype)
        pv_sub = pupil_valid[:, ::s].to(dtype)
        pv_sum = pv_sub.sum(dim=-1, keepdim=True).clamp(min=1.0)
        p_mu = (p_sub * pv_sub).sum(dim=-1, keepdim=True) / pv_sum
        p_var = (((p_sub - p_mu) ** 2) * pv_sub).sum(dim=-1, keepdim=True) / pv_sum
        p_z = torch.where(pv_sub > 0.5, (p_sub - p_mu) / torch.sqrt(p_var + 1e-4), torch.zeros_like(p_sub))
        p_z = p_z.unsqueeze(1) * gaze_ok
        dp = torch.zeros_like(cos_t)
        if t_sub > 1:
            pv_both = (pv_sub[:, 1:] * pv_sub[:, :-1]).unsqueeze(1) * (doa_c > 0.0).to(dtype) * doa_c
            dp[:, :, 1:] = (p_z[:, :, 1:] - p_z[:, :, :-1]) * fs_sub * pv_both
        chans.extend([p_z, dp])

    seq = torch.stack(chans, dim=2)  # (B, K, C_seq, T_sub)
    seq = torch.nan_to_num(seq, nan=0.0, posinf=0.0, neginf=0.0)
    if cand_mask is not None:
        seq = seq * cand_mask.unsqueeze(-1).unsqueeze(-1).to(dtype)
    return seq


IMU_CANDIDATE_REL_SEQ_CHANNELS: tuple[str, ...] = (
    "imu_yaw_rate_toward_cand_t",
    "imu_yaw_rate_toward_cand_abs_t",
    "imu_delta_yaw_proj_t",
    "imu_acc_toward_cand_t",
    "imu_gyro_mag_t",
    "imu_valid_t",
)


def compute_imu_candidate_relative_sequence(
    imu_gyro_head: torch.Tensor,
    imu_acc_head: torch.Tensor,
    imu_valid: torch.Tensor,
    cand_dir_head: torch.Tensor,
    doa_conf: torch.Tensor,
    *,
    imu_rel_yaw: torch.Tensor | None = None,
    fs: float = TARGET_FS,
    stride: int = 4,
    cand_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute gaze-free, causal, permutation-equivariant IMU-to-candidate sequence `(B, K, 6, T_sub)`."""
    s = max(1, int(stride))
    dtype = imu_gyro_head.dtype
    fs_sub = float(fs) / float(s)

    ig_sub = imu_gyro_head[:, ::s, :]  # (B, T_sub, 3)
    ia_sub = imu_acc_head[:, ::s, :]   # (B, T_sub, 3)
    iv_sub = imu_valid[:, ::s].to(dtype)  # (B, T_sub)

    d_norm = torch.linalg.norm(cand_dir_head, dim=-1, keepdim=True).clamp(min=1e-6)
    d_unit = cand_dir_head / d_norm  # (B, K, 3)
    doa_c = doa_conf.clamp(0.0, 1.0).unsqueeze(-1)  # (B, K, 1)
    iv_k = iv_sub.unsqueeze(1) * (doa_c > 0.0).to(dtype) * doa_c  # (B, K, T_sub)

    # 1. Instantaneous horizontal yaw rate toward candidate k: omega_y * d_k_x
    yaw_rate = ig_sub[:, :, 1].unsqueeze(1) * d_unit[:, :, 0:1] * iv_k  # (B, K, T_sub)
    yaw_rate_abs = torch.abs(yaw_rate)

    # 2. Causal within-window integrated head turn projected onto candidate azimuth
    delta_yaw = torch.cumsum((ig_sub[:, :, 1] * iv_sub) / fs_sub, dim=-1).unsqueeze(1)  # (B, 1, T_sub)
    delta_yaw_proj = (
        torch.sin(delta_yaw) * d_unit[:, :, 0:1] + (torch.cos(delta_yaw) - 1.0) * d_unit[:, :, 2:3]
    ) * iv_k

    # 3. Linear acceleration toward candidate k & rotation speed
    acc_proj = (ia_sub.unsqueeze(1) * d_unit.unsqueeze(2)).sum(dim=-1) * iv_k
    gyro_mag = torch.linalg.norm(ig_sub, dim=-1).unsqueeze(1) * iv_k

    chans = [yaw_rate, yaw_rate_abs, delta_yaw_proj, acc_proj, gyro_mag, iv_k]
    if imu_rel_yaw is not None:
        ry_sub = imu_rel_yaw[:, ::s].to(dtype).unsqueeze(1)  # (B, 1, T_sub)
        # Project held head yaw relative to t=0 onto candidate azimuth d_k = [sin(az), 0, cos(az)]
        ry_cos_align = (torch.sin(ry_sub) * d_unit[:, :, 0:1] + torch.cos(ry_sub) * d_unit[:, :, 2:3]) * iv_k
        ry_sin_align = (torch.cos(ry_sub) * d_unit[:, :, 0:1] - torch.sin(ry_sub) * d_unit[:, :, 2:3]) * iv_k
        chans.extend([ry_cos_align, ry_sin_align])

    seq = torch.stack(chans, dim=2)
    seq = torch.nan_to_num(seq, nan=0.0, posinf=0.0, neginf=0.0)
    if cand_mask is not None:
        seq = seq * cand_mask.unsqueeze(-1).unsqueeze(-1).to(dtype)
    return seq
