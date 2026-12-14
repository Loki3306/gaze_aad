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


def test_b1_post_dropout_iir_recovery_and_gap_tracking() -> None:
    # Start t_rel at +0.5s so [0.0, 0.5) has !has_past
    t = np.arange(0.5, 30.1, 0.02)
    n = len(t)
    g = {
        "has_gaze": True,
        "t": t,
        "t_rel": t,
        "gaze2d": np.column_stack([np.full(n, 0.4), np.full(n, 0.6)]),
        "gaze3d": np.column_stack([np.zeros(n), np.zeros(n), np.ones(n)]),
        "L_pupil": np.full(n, 3.5),
        "R_pupil": np.full(n, 3.6),
    }

    # 1.2s (> 0.5s) dropout in gaze2d and L_pupil over [10.0, 11.2)
    drop_both = (t >= 10.0) & (t < 11.2)
    g["gaze2d"][drop_both] = np.nan
    g["L_pupil"][drop_both] = np.nan

    # Pupil-only NaN dropout over [18.0, 19.5) while gaze2d remains valid at 50 Hz
    drop_pupil_only = (t >= 18.0) & (t < 19.5)
    g["L_pupil"][drop_pupil_only] = np.nan
    g["R_pupil"][drop_pupil_only] = np.nan

    out = preprocess_gaze_causal(g, max_hold_sec=0.5)
    seq = out["seq_64hz"]
    ch = {name: i for i, name in enumerate(CAUSAL_GAZE_CHANNELS)}

    # 1) !has_past initializes gap_sec == 5.0 and signals == 0.0
    pre_first = slice(0, int(0.45 * 64))
    assert np.all(seq[pre_first, ch["gap_sec"]] == 5.0)
    assert np.all(seq[pre_first, ch["gaze2d_valid"]] == 0.0)
    assert np.all(seq[pre_first, ch["L_pupil"]] == 0.0)

    # 2) Inside >0.5s dropout (e.g. [10.6, 11.15]), invalid samples must be exact 0.0
    mid_drop = slice(int(10.6 * 64), int(11.15 * 64))
    assert np.all(seq[mid_drop, ch["gaze2d_valid"]] == 0.0)
    assert np.all(seq[mid_drop, ch["L_pupil_valid"]] == 0.0)
    assert np.all(seq[mid_drop, ch["L_pupil"]] == 0.0)
    assert np.all(seq[mid_drop, ch["gaze2d_x"]] == 0.0)
    assert np.all(seq[mid_drop, ch["gaze2d_y"]] == 0.0)

    # 3) Post-dropout recovery [11.2, 15.0]: zero 0.0 ringing transient on valid samples
    post_slice = slice(int(np.ceil(11.2 * 64)), int(15.0 * 64))
    lp_post = seq[post_slice, ch["L_pupil"]]
    lp_post_v = seq[post_slice, ch["L_pupil_valid"]] > 0.5
    g2x_post = seq[post_slice, ch["gaze2d_x"]]
    g2y_post = seq[post_slice, ch["gaze2d_y"]]
    g2_post_v = seq[post_slice, ch["gaze2d_valid"]] > 0.5
    assert np.all(lp_post_v)
    assert np.all(g2_post_v)
    assert np.max(np.abs(lp_post[lp_post_v] - 3.5)) < 1e-4
    assert np.max(np.abs(g2x_post[g2_post_v] - 0.4)) < 1e-4
    assert np.max(np.abs(g2y_post[g2_post_v] - 0.6)) < 1e-4

    # 4) Pupil-only NaNs must NOT inflate gap_sec beyond 0.025s when gaze2d is valid
    pupil_only_slice = slice(int(18.6 * 64), int(19.4 * 64))
    assert np.all(seq[pupil_only_slice, ch["L_pupil_valid"]] == 0.0)
    assert np.all(seq[pupil_only_slice, ch["R_pupil_valid"]] == 0.0)
    assert np.all(seq[pupil_only_slice, ch["gaze2d_valid"]] == 1.0)
    assert np.max(seq[pupil_only_slice, ch["gap_sec"]]) <= 0.025

    # 5) Strict prefix causality across a dropout boundary (atol=0.0, rtol=0.0)
    g_fut = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in g.items()}
    fut_mask = g_fut["t_rel"] > 11.15
    g_fut["L_pupil"][fut_mask] += 1.8
    g_fut["gaze2d"][fut_mask] += 0.35
    out_fut = preprocess_gaze_causal(g_fut, max_hold_sec=0.5)
    cutoff = int(11.15 * 64)
    np.testing.assert_allclose(seq[:cutoff], out_fut["seq_64hz"][:cutoff], atol=0.0, rtol=0.0)


def test_causal_max_hold_sec_sensitivity() -> None:
    g = _make_gaze_trial(seed=42)
    # 0.35s dropout over [10.0, 10.35)
    drop = (g["t_rel"] >= 10.0) & (g["t_rel"] < 10.35)
    g["gaze2d"][drop] = np.nan

    out_short = preprocess_gaze_causal(g, max_hold_sec=0.2)
    out_long = preprocess_gaze_causal(g, max_hold_sec=0.5)
    ch = {name: i for i, name in enumerate(CAUSAL_GAZE_CHANNELS)}

    # At t=10.30s (0.30s into dropout): invalid at max_hold_sec=0.2, held valid at 0.5
    idx = int(round(10.30 * 64))
    assert out_short["seq_64hz"][idx, ch["gaze2d_valid"]] == 0.0
    assert out_short["seq_64hz"][idx, ch["gaze2d_x"]] == 0.0
    assert out_long["seq_64hz"][idx, ch["gaze2d_valid"]] == 1.0
    assert out_long["seq_64hz"][idx, ch["gap_sec"]] > 0.25


def test_per_channel_gap_tracking_and_recovery() -> None:
    t = np.arange(-0.5, 30.1, 0.02)
    n = len(t)
    g = {
        "has_gaze": True,
        "t": t,
        "t_rel": t,
        "gaze2d": np.column_stack([np.full(n, 0.4), np.full(n, 0.5)]),
        "gaze3d": np.column_stack([np.full(n, 0.1), np.full(n, 0.0), np.ones(n)]),
        "L_pupil": np.full(n, 3.5),
        "R_pupil": np.full(n, 3.6),
    }

    # 1) 200ms pupil-only dropout [4.0, 4.2): gaze2d & gaze3d stay valid
    p_drop = (t >= 4.0) & (t < 4.2)
    g["L_pupil"][p_drop] = np.nan
    g["R_pupil"][p_drop] = np.nan

    # 2) 200ms single-pupil dropout [8.0, 8.2): only L_pupil drops
    lp_drop = (t >= 8.0) & (t < 8.2)
    g["L_pupil"][lp_drop] = np.nan

    # 3) 200ms gaze-only dropout [12.0, 12.2): gaze2d & gaze3d drop, pupils stay valid
    g_drop = (t >= 12.0) & (t < 12.2)
    g["gaze2d"][g_drop] = np.nan
    g["gaze3d"][g_drop] = np.nan
    # Post-dropout gaze jump after recovery
    g["gaze2d"][t >= 12.2, 0] = 0.7

    out = preprocess_gaze_causal(g, max_hold_sec=0.5)
    seq = out["seq_64hz"]
    ch = {name: i for i, name in enumerate(CAUSAL_GAZE_CHANNELS)}

    # gap_sec must match gaze2d_gap_sec identically
    np.testing.assert_allclose(seq[:, ch["gap_sec"]], seq[:, ch["gaze2d_gap_sec"]], atol=0.0, rtol=0.0)

    # During pupil-only dropout: L/R pupil gaps climb while gaze2d/gaze3d gaps stay <= 0.025
    idx_p = int(round(4.18 * 64))
    assert seq[idx_p, ch["L_pupil_valid"]] == 1.0
    assert seq[idx_p, ch["R_pupil_valid"]] == 1.0
    assert seq[idx_p, ch["L_pupil_gap_sec"]] > 0.15
    assert seq[idx_p, ch["R_pupil_gap_sec"]] > 0.15
    assert seq[idx_p, ch["gaze2d_gap_sec"]] <= 0.025
    assert seq[idx_p, ch["gaze3d_gap_sec"]] <= 0.025

    # During single-pupil dropout: only L_pupil_gap_sec climbs
    idx_lp = int(round(8.18 * 64))
    assert seq[idx_lp, ch["L_pupil_gap_sec"]] > 0.15
    assert seq[idx_lp, ch["R_pupil_gap_sec"]] <= 0.025
    assert seq[idx_lp, ch["gaze2d_gap_sec"]] <= 0.025

    # During gaze-only dropout: gaze2d/gaze3d gaps climb while pupil gaps stay <= 0.025
    idx_g = int(round(12.18 * 64))
    assert seq[idx_g, ch["gaze2d_gap_sec"]] > 0.15
    assert seq[idx_g, ch["gaze3d_gap_sec"]] > 0.15
    assert seq[idx_g, ch["L_pupil_gap_sec"]] <= 0.025
    assert seq[idx_g, ch["R_pupil_gap_sec"]] <= 0.025

    # Post-dropout recovery: all gaps return to <= 0.025 and gaze2d_x settles to 0.7
    recov_slice = slice(int(round(12.4 * 64)), int(round(13.0 * 64)))
    assert np.max(seq[recov_slice, ch["gaze2d_gap_sec"]]) <= 0.025
    assert np.max(seq[recov_slice, ch["gaze3d_gap_sec"]]) <= 0.025
    assert np.max(np.abs(seq[recov_slice, ch["gaze2d_x"]] - 0.7)) < 1e-3
