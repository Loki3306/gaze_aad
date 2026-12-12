"""Unit tests for causal confidence-controlled gain steering (`ConfidenceGainController`)."""
from __future__ import annotations

import numpy as np

from src.deployment.confidence_gain import (
    VALID_CONFIDENCE_MODES,
    ConfidenceGainConfig,
    ConfidenceGainController,
)


def test_uniform_and_tied_probs_abstain_in_gated_modes() -> None:
    uniform = np.array([0.25, 0.25, 0.25, 0.25])
    two_way_tie = np.array([0.42, 0.40, 0.10, 0.08])

    for mode in ("margin", "hysteresis", "hybrid"):
        ctrl = ConfidenceGainController(ConfidenceGainConfig(mode=mode))
        out_u = ctrl.step(uniform)
        assert out_u["abstained"] is True
        np.testing.assert_allclose(out_u["target_gains"], np.ones(4), atol=1e-6)

        ctrl.reset()
        out_t = ctrl.step(two_way_tie)
        assert out_t["abstained"] is True
        np.testing.assert_allclose(out_t["target_gains"], np.ones(4), atol=1e-6)


def test_sticky_hysteresis_holds_lock_during_brief_dip() -> None:
    ctrl = ConfidenceGainController(
        ConfidenceGainConfig(mode="hybrid", hyst_high=0.45, hyst_low=0.30, margin_low=0.10, margin_high=0.30, ewma_alpha=1.0)
    )
    # Lock speaker 1 strongly
    s1 = ctrl.step(np.array([0.10, 0.65, 0.15, 0.10]))
    assert s1["locked_speaker"] == 1
    assert s1["target_gains"][1] > 2.5
    assert s1["target_gains"][0] < 0.2

    # Brief dip above hyst_low=0.30 -> MUST stay locked on speaker 1
    s2 = ctrl.step(np.array([0.20, 0.40, 0.20, 0.20]))
    assert s2["locked_speaker"] == 1
    assert ctrl.n_switches == 0

    # Deep drop below hyst_low=0.30 -> releases lock to neutral
    s3 = ctrl.step(np.array([0.26, 0.24, 0.25, 0.25]))
    assert s3["locked_speaker"] is None
    assert s3["abstained"] is True
    np.testing.assert_allclose(s3["target_gains"], np.ones(4), atol=1e-6)


def test_all_modes_emit_finite_bounded_gains() -> None:
    p = np.array([0.05, 0.70, 0.15, 0.10])
    for mode in VALID_CONFIDENCE_MODES:
        ctrl = ConfidenceGainController(ConfidenceGainConfig(mode=mode, g_min=0.03, g_max=3.0))
        out = ctrl.step(p)
        g = out["target_gains"]
        assert g.shape == (4,)
        assert np.all(np.isfinite(g))
        assert float(g.min()) >= 0.03 - 1e-6
        assert float(g.max()) <= 3.0 + 1e-6
