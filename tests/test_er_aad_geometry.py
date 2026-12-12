"""Unit tests for ER-AAD egocentric geometry, equivariance, and reliability-gated fallback."""
from __future__ import annotations

from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.models.er_aad_spatial import (  # noqa: E402
    SharedCandidateSpatialScorer,
    compute_candidate_spatial_features,
    compute_egocentric_relative_azimuth,
    reliability_gated_late_fusion,
    wrap_angle_deg,
)


def test_coordinate_frame_global_rotation_invariance() -> None:
    """Rotating all speaker world angles and head heading by arbitrary φ must leave Δθ and scores identical."""
    theta_w = np.array([-67.5, -22.5, 22.5, 67.5], dtype=np.float64)
    psi_prev, psi_curr = 5.0, 35.0
    scorer = SharedCandidateSpatialScorer(np.array([0.1, 0.8, 1.2, -0.5, 0.4, 0.2]))

    d_prev_0 = compute_egocentric_relative_azimuth(theta_w, psi_prev, boresight_deg=3.0)
    d_curr_0 = compute_egocentric_relative_azimuth(theta_w, psi_curr, boresight_deg=3.0)
    f0 = compute_candidate_spatial_features(d_prev_0, d_curr_0, omega_dps=15.0, reliability_q=0.9)
    s0 = scorer.score(f0)

    for phi in (-173.4, -90.0, 45.0, 127.8, 360.0):
        d_prev_r = compute_egocentric_relative_azimuth(theta_w + phi, psi_prev + phi, boresight_deg=3.0)
        d_curr_r = compute_egocentric_relative_azimuth(theta_w + phi, psi_curr + phi, boresight_deg=3.0)
        fr = compute_candidate_spatial_features(d_prev_r, d_curr_r, omega_dps=15.0, reliability_q=0.9)
        sr = scorer.score(fr)
        np.testing.assert_allclose(d_curr_r, d_curr_0, atol=1e-12)
        np.testing.assert_allclose(sr, s0, atol=1e-12)


def test_candidate_permutation_equivariance_variable_K() -> None:
    """Permuting candidates and their DOAs must permute scores and fused logits identically for K=2,4,6."""
    rng = np.random.default_rng(123)
    scorer = SharedCandidateSpatialScorer(np.array([0.05, 0.9, 1.5, -0.4, 0.3, 0.1]))

    for K in (2, 4, 6):
        theta_w = rng.uniform(-180.0, 180.0, size=(8, K))
        psi_prev = rng.uniform(-90.0, 90.0, size=(8, 1))
        psi_curr = psi_prev + rng.uniform(-40.0, 40.0, size=(8, 1))
        omega = rng.uniform(-30.0, 30.0, size=(8, 1))
        q = rng.uniform(0.2, 1.0, size=(8, 1))
        eeg_lg = rng.normal(0.0, 1.0, size=(8, K))

        f = compute_candidate_spatial_features(
            compute_egocentric_relative_azimuth(theta_w, psi_prev),
            compute_egocentric_relative_azimuth(theta_w, psi_curr),
            omega,
            q,
        )
        z = reliability_gated_late_fusion(eeg_lg, scorer.score(f), q, lambda_max=0.4)

        perm = rng.permutation(K)
        f_p = compute_candidate_spatial_features(
            compute_egocentric_relative_azimuth(theta_w[:, perm], psi_prev),
            compute_egocentric_relative_azimuth(theta_w[:, perm], psi_curr),
            omega,
            q,
        )
        z_p = reliability_gated_late_fusion(eeg_lg[:, perm], scorer.score(f_p), q, lambda_max=0.4)
        np.testing.assert_allclose(z_p, z[:, perm], atol=1e-12)


def test_exact_eeg_fallback_when_unreliable_or_stationary() -> None:
    eeg_lg = np.array([[0.2, -0.1, 0.9, 0.3], [0.5, 0.4, -0.2, 0.1]], dtype=np.float64)
    s_imu = np.array([[5.0, -5.0, 0.0, 0.0], [0.0, 0.0, 5.0, -5.0]], dtype=np.float64)
    # Row 0: q=0 (missing IMU); Row 1: q=1 but stationary=True
    z = reliability_gated_late_fusion(
        eeg_lg, s_imu, reliability_q=np.array([0.0, 1.0]), lambda_max=0.5, stationary_mask=np.array([False, True])
    )
    np.testing.assert_array_equal(z, eeg_lg)


def test_wrap_angle_boundary() -> None:
    assert abs(float(wrap_angle_deg(185.0)) - (-175.0)) < 1e-12
    assert abs(float(wrap_angle_deg(-185.0)) - 175.0) < 1e-12
