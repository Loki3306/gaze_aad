"""ER-AAD (Egocentric Reliability-Gated AAD) Spatial Geometry & Candidate-Shared Fusion.

Separates spatial geometry from cognitive attention decoding:
- Coordinate transform: `Δθ_k(t) = wrap(θ_k^W(t) - ψ(t) - β)` (or `wrap(θ_k^A(t) - β)` for
  head-mounted array-relative DOA).
- Shared candidate spatial features (identical function applied to every candidate `k` in `0..K-1`,
  supporting variable `K = 2, 4, 6, ...` with ZERO speaker-ID-specific parameters):
  `[sin(Δθ_k), cos(Δθ_k), angular_progress A_k, |Δθ_k|/180, signed_turn_alignment, reliability q]`.
- Reliability-gated late fusion on top of frozen `H1b-Causal v2` EEG logits:
  `Z_k = Z_k^{EEG} + λ(t) * S_k^{IMU}`, with `0 <= λ(t) <= λ_max` and exact `λ(t) = 0` when
  IMU is missing, unreliable, or stationary (exact EEG-only fallback).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

ER_AAD_CANDIDATE_FEATURE_NAMES: tuple[str, ...] = (
    "sin_delta_theta",
    "cos_delta_theta",
    "angular_progress_deg_norm",
    "abs_delta_theta_norm",
    "turn_alignment_signed",
    "reliability_q",
)


def wrap_angle_deg(angle_deg: np.ndarray | float) -> np.ndarray:
    """Wrap angle(s) in degrees to `[-180, +180)`."""
    a = np.asarray(angle_deg, dtype=np.float64)
    return ((a + 180.0) % 360.0) - 180.0


def compute_egocentric_relative_azimuth(
    theta_world_deg: np.ndarray,
    head_heading_deg: np.ndarray | float,
    boresight_deg: float = 0.0,
) -> np.ndarray:
    """Compute head-relative candidate azimuth `Δθ_k(t) = wrap(θ_k^W(t) - ψ(t) - β)`."""
    th = np.asarray(theta_world_deg, dtype=np.float64)
    psi = np.asarray(head_heading_deg, dtype=np.float64)
    return wrap_angle_deg(th - psi - float(boresight_deg))


def compute_array_relative_azimuth(
    theta_array_deg: np.ndarray,
    boresight_deg: float = 0.0,
) -> np.ndarray:
    """Compute head-relative candidate azimuth from head-mounted array DOA `wrap(θ_k^A(t) - β)`."""
    th = np.asarray(theta_array_deg, dtype=np.float64)
    return wrap_angle_deg(th - float(boresight_deg))


def compute_candidate_spatial_features(
    delta_theta_prev_deg: np.ndarray,
    delta_theta_curr_deg: np.ndarray,
    omega_dps: np.ndarray | float,
    reliability_q: np.ndarray | float,
) -> np.ndarray:
    """Build shared per-candidate spatial feature tensor `(..., K, 6)` with zero speaker-ID parameters.

    Args:
        delta_theta_prev_deg: `(..., K)` head-relative azimuth at `t - τ` (deg).
        delta_theta_curr_deg: `(..., K)` head-relative azimuth at `t` (deg).
        omega_dps: `(..., 1)` or scalar yaw angular velocity `dψ/dt` (deg/s).
        reliability_q: `(..., 1)` or scalar IMU reliability `q ∈ [0, 1]` (`0` if missing/stationary).
    """
    d_prev = wrap_angle_deg(delta_theta_prev_deg)
    d_curr = wrap_angle_deg(delta_theta_curr_deg)
    if d_prev.shape != d_curr.shape:
        raise ValueError(f"Shape mismatch: prev={d_prev.shape}, curr={d_curr.shape}")

    rad = np.deg2rad(d_curr)
    sin_d = np.sin(rad)
    cos_d = np.cos(rad)
    # Angular progress A_k = |Δθ_k(t - τ)| - |Δθ_k(t)| (> 0 means turned closer to candidate k)
    ang_prog = (np.abs(d_prev) - np.abs(d_curr)) / 180.0
    abs_norm = np.abs(d_curr) / 180.0

    om = np.broadcast_to(np.asarray(omega_dps, dtype=np.float64), d_curr.shape)
    q = np.clip(np.broadcast_to(np.asarray(reliability_q, dtype=np.float64), d_curr.shape), 0.0, 1.0)
    # Positive when turning toward candidate k (sign(Δθ_prev) matches sign(ω))
    turn_align = np.tanh((np.sign(d_prev) * om) / 30.0)

    return np.stack([sin_d, cos_d, ang_prog, abs_norm, turn_align, q], axis=-1).astype(np.float64)


@dataclass
class SharedCandidateSpatialScorer:
    """Candidate-shared linear scorer `S_k^{IMU} = w^T x_k` (variable `K`, permutation-equivariant)."""

    weights: np.ndarray  # (6,)

    def __post_init__(self) -> None:
        self.weights = np.asarray(self.weights, dtype=np.float64).reshape(-1)
        if self.weights.shape[0] != len(ER_AAD_CANDIDATE_FEATURE_NAMES):
            raise ValueError(f"Expected {len(ER_AAD_CANDIDATE_FEATURE_NAMES)} weights, got {self.weights.shape[0]}")

    def score(self, cand_feats: np.ndarray) -> np.ndarray:
        """Score `(..., K, 6)` candidate features -> `(..., K)` spatial logits."""
        x = np.asarray(cand_feats, dtype=np.float64)
        if x.shape[-1] != self.weights.shape[0]:
            raise ValueError(f"Expected last dim {self.weights.shape[0]}, got {x.shape[-1]}")
        return np.tensordot(x, self.weights, axes=([-1], [0]))


def reliability_gated_late_fusion(
    eeg_logits: np.ndarray,
    spatial_scores: np.ndarray,
    reliability_q: np.ndarray | float,
    *,
    lambda_max: float = 0.5,
    stationary_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Fuse frozen EEG logits with bounded, reliability-gated spatial scores.

    `Z_k = Z_k^{EEG} + λ(t) * S_k^{IMU}`, where `λ(t) = λ_max * clip(q, 0, 1)`.
    When `q == 0` or `stationary_mask` is True, `λ(t) == 0` -> exact EEG-only fallback.
    """
    z_eeg = np.asarray(eeg_logits, dtype=np.float64)
    s_imu = np.asarray(spatial_scores, dtype=np.float64)
    if z_eeg.shape != s_imu.shape:
        raise ValueError(f"Shape mismatch: eeg_logits={z_eeg.shape}, spatial_scores={s_imu.shape}")

    q = np.clip(np.asarray(reliability_q, dtype=np.float64), 0.0, 1.0)
    if q.ndim == z_eeg.ndim - 1:
        q = q[..., np.newaxis]
    lam = float(lambda_max) * np.broadcast_to(q, z_eeg.shape)
    if stationary_mask is not None:
        sm = np.asarray(stationary_mask, dtype=bool)
        if sm.ndim == z_eeg.ndim - 1:
            sm = sm[..., np.newaxis]
        lam = np.where(np.broadcast_to(sm, z_eeg.shape), 0.0, lam)
    return z_eeg + lam * s_imu
