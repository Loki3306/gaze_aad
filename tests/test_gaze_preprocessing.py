"""Unit tests for `src.preprocessing.gaze_preprocessing`."""

from __future__ import annotations

import numpy as np

from src.preprocessing.gaze_preprocessing import (
    CAUSAL_GAZE_CHANNELS,
    preprocess_gaze_causal,
    preprocess_gaze_offline_compat,
)


def _make_gaze_trial(seed: int = 123) -> dict:
    rng = np.random.default_rng(seed)
    t = np.arange(-0.5, 30.1, 0.02)
    n = len(t)
    return {
        "has_gaze": True,
        "t": t,
        "t_rel": t,
        "gaze2d": np.column_stack([
            0.5 + 0.1 * np.sin(0.5 * t) + rng.normal(0, 0.005, n),
            0.5 + 0.05 * np.cos(0.4 * t) + rng.normal(0, 0.005, n),
        ]),
        "gaze3d": np.column_stack([
            0.1 * np.sin(0.5 * t),
            0.05 * np.cos(0.4 * t),
            np.ones(n),
        ]),
        "L_pupil": 3.4 + 0.1 * np.sin(0.2 * t),
        "R_pupil": 3.5 + 0.1 * np.sin(0.2 * t),
    }


def test_causal_preprocessing_strict_prefix_invariance() -> None:
    g1 = _make_gaze_trial()
    g2 = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in g1.items()}

    # Perturb all future samples strictly after t_rel > 12.0 s
    fut = g2["t_rel"] > 12.0
    g2["gaze2d"][fut] += 0.4
    g2["L_pupil"][fut] += 2.0

    c1 = preprocess_gaze_causal(g1)
    c2 = preprocess_gaze_causal(g2)

    cutoff_idx = int(12.0 * 64)
    np.testing.assert_allclose(c1["seq_64hz"][:cutoff_idx], c2["seq_64hz"][:cutoff_idx], atol=0.0, rtol=0.0)
    # Offline compat IS non-causal (full-trial zscore + sosfiltfilt)
    o1 = preprocess_gaze_offline_compat(g1)
    o2 = preprocess_gaze_offline_compat(g2)
    assert not np.allclose(o1["seq_64hz"][:cutoff_idx], o2["seq_64hz"][:cutoff_idx], atol=1e-4)


def test_causal_gap_handling_and_missing_trial() -> None:
    g = _make_gaze_trial()
    # Create a 1.5s dropout in gaze2d between t=10.0 and t=11.5
    drop = (g["t_rel"] >= 10.0) & (g["t_rel"] <= 11.5)
    g["gaze2d"][drop] = np.nan

    out = preprocess_gaze_causal(g, max_hold_sec=0.5)
    v2_idx = CAUSAL_GAZE_CHANNELS.index("gaze2d_valid")
    # At t=11.0 (1.0s into dropout > 0.5s max_hold), gaze2d_valid must be 0
    assert out["seq_64hz"][int(11.0 * 64), v2_idx] == 0.0
    # At t=5.0 (normal), gaze2d_valid must be 1
    assert out["seq_64hz"][int(5.0 * 64), v2_idx] == 1.0

    empty = preprocess_gaze_causal({"has_gaze": False})
    assert empty["seq_w"].shape == (5, 640, len(CAUSAL_GAZE_CHANNELS))
    assert not np.any(empty["has_gaze_w"])
    assert np.all(empty["seq_w"] == 0.0)
