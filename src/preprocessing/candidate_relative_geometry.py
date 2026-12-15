"""Headset-frame candidate-relative spatial & behavioral geometry features.

Computes SO(3) rotation-invariant, candidate-permutation-equivariant
relationship vectors `r_k` for arbitrary K candidate audio sources in the
user's headset coordinate frame:
  - Never uses world-frame yaw as a fixed-room speaker shortcut.
  - Never assumes fixed speaker count (works for any K >= 2).
  - Cleanly zeros directional terms when gaze or DOA confidence is zero.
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
    "head_motion_toward_cand",
    "dwell_near_cand",
    "align_stability",
    "gaze_conf",
    "doa_conf",
    "imu_conf",
)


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


def compute_candidate_relative_features(
    gaze_dir_head: torch.Tensor,
    gaze_valid: torch.Tensor,
    cand_dir_head: torch.Tensor,
    doa_conf: torch.Tensor,
    *,
    imu_gyro_head: torch.Tensor | None = None,
    imu_valid: torch.Tensor | None = None,
    fs: float = TARGET_FS,
    dwell_deg: float = 15.0,
) -> torch.Tensor:
    """Compute SO(3)-invariant candidate-relative relationship tensor `(B, K, 10)`.

    Args:
        gaze_dir_head: `(B, T, 3)` unit gaze vectors in headset frame.
        gaze_valid: `(B, T)` float/bool mask in `{0, 1}`.
        cand_dir_head: `(B, K, T, 3)` or `(B, K, 3)` candidate unit vectors in headset frame.
        doa_conf: `(B, K)` candidate DOA confidence in `[0, 1]`.
        imu_gyro_head: Optional `(B, T, 3)` angular velocity in headset frame.
        imu_valid: Optional `(B, T)` IMU validity mask.
    Returns:
        `(B, K, 10)` matching `CANDIDATE_REL_FEATURE_NAMES`.
    """
    bsz, t_len, _ = gaze_dir_head.shape
    n_cand = cand_dir_head.shape[1]
    device = gaze_dir_head.device
    dtype = gaze_dir_head.dtype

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
    both_ok = ((gaze_conf > 0.0) & (doa_c > 0.0)).float()  # (B, K)

    gv_exp = gv.unsqueeze(1)  # (B, 1, T)
    gv_sum = gv.sum(dim=1, keepdim=True).clamp(min=1.0)  # (B, 1)

    # 1. Cosine alignment (SO(3)-invariant)
    cos_t = (g_exp * d_unit).sum(dim=-1)  # (B, K, T)
    cos_mean = (cos_t * gv_exp).sum(dim=-1) / gv_sum
    # Last valid sample alignment (strictly causal)
    idx_t = torch.arange(t_len, device=device, dtype=torch.long).unsqueeze(0).expand(bsz, t_len)
    last_idx = torch.where(gv > 0.5, idx_t, torch.zeros_like(idx_t)).argmax(dim=1)  # (B,)
    cos_last = cos_t[torch.arange(bsz, device=device), :, last_idx]  # (B, K)

    # 2. Cross-product magnitude ||g x d_k|| (SO(3)-invariant)
    cross_t = torch.linalg.cross(g_exp, d_unit, dim=-1)
    cross_norm = torch.linalg.norm(cross_t, dim=-1)
    cross_mean = (cross_norm * gv_exp).sum(dim=-1) / gv_sum

    # 3. Gaze velocity toward candidate k
    if t_len >= 2:
        dg = (gaze_dir_head[:, 1:, :] - gaze_dir_head[:, :-1, :]) * float(fs)  # (B, T-1, 3)
        gv_pair = (gv[:, 1:] * gv[:, :-1]).unsqueeze(1)  # (B, 1, T-1)
        g_vel_proj = (dg.unsqueeze(1) * d_unit[:, :, 1:, :]).sum(dim=-1)  # (B, K, T-1)
        vel_toward = (g_vel_proj * gv_pair).sum(dim=-1) / gv_pair.sum(dim=-1).clamp(min=1.0)
    else:
        vel_toward = torch.zeros((bsz, n_cand), device=device, dtype=dtype)

    # 4. Head angular motion toward candidate k: det([omega, g, d_k]) = (omega x g) . d_k
    if imu_gyro_head is not None and imu_valid is not None:
        iv = imu_valid.float()
        imu_conf = iv.mean(dim=1, keepdim=True).expand(bsz, n_cand)
        w_cross_g = torch.linalg.cross(imu_gyro_head, gaze_dir_head, dim=-1).unsqueeze(1)  # (B, 1, T, 3)
        hm_t = (w_cross_g * d_unit).sum(dim=-1)  # (B, K, T)
        giv = (gv * iv).unsqueeze(1)
        head_toward = (hm_t * giv).sum(dim=-1) / giv.sum(dim=-1).clamp(min=1.0)
    else:
        imu_conf = torch.zeros((bsz, n_cand), device=device, dtype=dtype)
        head_toward = torch.zeros((bsz, n_cand), device=device, dtype=dtype)

    # 5. Dwell fraction near candidate k
    cos_thresh = math.cos(math.radians(float(dwell_deg)))
    dwell_near = (((cos_t >= cos_thresh).float()) * gv_exp).sum(dim=-1) / gv_sum

    # 6. Alignment stability: 1 / (1 + std(cos_t))
    diff_sq = ((cos_t - cos_mean.unsqueeze(-1)) ** 2) * gv_exp
    align_std = torch.sqrt((diff_sq.sum(dim=-1) / gv_sum).clamp(min=0.0))
    align_stab = torch.where(both_ok > 0.5, 1.0 / (1.0 + align_std), torch.zeros_like(align_std))

    feats = torch.stack(
        [
            cos_mean * both_ok,
            cos_last * both_ok,
            cross_mean * both_ok,
            vel_toward * both_ok,
            head_toward * both_ok,
            dwell_near * both_ok,
            align_stab * both_ok,
            gaze_conf,
            doa_c,
            imu_conf,
        ],
        dim=-1,
    )
    return torch.nan_to_num(feats, nan=0.0, posinf=0.0, neginf=0.0)
