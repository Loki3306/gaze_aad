"""Unit tests for `src.preprocessing.gaze_features`."""

from __future__ import annotations

import numpy as np
import pytest

from src.preprocessing.gaze_features import (
    GAZE_FEATURE_GROUPS,
    GAZE_FEATURE_NAMES,
    extract_trial_gaze_features,
    extract_window_gaze_features,
    select_feature_groups,
)
from src.preprocessing.gaze_preprocessing import CAUSAL_GAZE_CHANNELS, preprocess_gaze_causal

_CH = {name: i for i, name in enumerate(CAUSAL_GAZE_CHANNELS)}


def _make_synthetic_window(with_saccade: bool = False) -> np.ndarray:
    w = np.zeros((640, len(CAUSAL_GAZE_CHANNELS)), dtype=np.float32)
    w[:, _CH["gaze2d_x"]] = 0.35
    w[:, _CH["gaze2d_y"]] = 0.50
    w[:, _CH["gaze3d_x"]] = -0.2
    w[:, _CH["gaze3d_z"]] = 1.0
    w[:, _CH["L_pupil"]] = 3.2
    w[:, _CH["R_pupil"]] = 3.6
    w[:, _CH["gaze2d_valid"]] = 1.0
    w[:, _CH["gaze3d_valid"]] = 1.0
    w[:, _CH["L_pupil_valid"]] = 1.0
    w[:, _CH["R_pupil_valid"]] = 1.0
    if with_saccade:
        # Inject two crisp rightward saccades
        w[100:110, _CH["gaze2d_x"]] = np.linspace(0.35, 0.70, 10)
        w[110:300, _CH["gaze2d_x"]] = 0.70
        w[300:310, _CH["gaze2d_x"]] = np.linspace(0.70, 0.85, 10)
        w[310:, _CH["gaze2d_x"]] = 0.85
    return w


def test_feature_groups_and_pupil_separation() -> None:
    w1 = _make_synthetic_window(with_saccade=False)
    w2 = w1.copy()
    w2[:, _CH["L_pupil"]] = 4.5  # change only L_pupil

    f1 = extract_window_gaze_features(w1)
    f2 = extract_window_gaze_features(w2)
    assert f1.shape == (len(GAZE_FEATURE_NAMES),)
    assert np.all(np.isfinite(f1))

    # R_pupil_mean must be unchanged when only L_pupil changes
    r_idx = GAZE_FEATURE_NAMES.index("R_pupil_mean")
    l_idx = GAZE_FEATURE_NAMES.index("L_pupil_mean")
    assert np.isclose(f1[r_idx], f2[r_idx])
    assert not np.isclose(f1[l_idx], f2[l_idx])

    X = extract_trial_gaze_features(np.stack([w1, w2], axis=0))
    Xg, names = select_feature_groups(X, ["G1_spatial", "G6_quality"])
    assert Xg.shape == (2, len(GAZE_FEATURE_GROUPS["G1_spatial"]) + len(GAZE_FEATURE_GROUPS["G6_quality"]))
    assert len(names) == Xg.shape[1]


def test_fixation_and_saccade_detection() -> None:
    w_fix = _make_synthetic_window(with_saccade=False)
    w_sacc = _make_synthetic_window(with_saccade=True)
    f_fix = extract_window_gaze_features(w_fix)
    f_sacc = extract_window_gaze_features(w_sacc)

    sacc_idx = GAZE_FEATURE_NAMES.index("sacc_count")
    asym_idx = GAZE_FEATURE_NAMES.index("sacc_dir_asym")
    assert f_fix[sacc_idx] == 0.0
    assert f_sacc[sacc_idx] >= 2.0
    assert f_sacc[asym_idx] > 0.0  # rightward saccades


def _make_50hz_steady_trial() -> dict:
    t = np.arange(-0.5, 30.1, 0.02)
    n = len(t)
    return {
        "has_gaze": True,
        "t": t,
        "t_rel": t,
        "gaze2d": np.column_stack([np.full(n, 0.4), np.full(n, 0.5)]),
        "gaze3d": np.column_stack([np.zeros(n), np.zeros(n), np.ones(n)]),
        "L_pupil": np.full(n, 3.5),
        "R_pupil": np.full(n, 3.5),
    }


def test_b2_blink_burst_detected_when_zoh_held_and_not_counted_as_fixation() -> None:
    clean_trial = _make_50hz_steady_trial()
    clean_out = preprocess_gaze_causal(clean_trial, max_hold_sec=0.5)
    f_clean = extract_window_gaze_features(clean_out["seq_w"][0])

    # Inject a 200 ms blink burst: 10 consecutive missing samples at 50 Hz (dt=0.02s)
    blink_trial = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in clean_trial.items()}
    t = blink_trial["t_rel"]
    start_idx = int(np.argmin(np.abs(t - 4.0)))
    blink_slice = slice(start_idx, start_idx + 10)
    blink_trial["gaze2d"][blink_slice] = np.nan
    blink_trial["gaze3d"][blink_slice] = np.nan
    blink_trial["L_pupil"][blink_slice] = np.nan
    blink_trial["R_pupil"][blink_slice] = np.nan

    blink_out = preprocess_gaze_causal(blink_trial, max_hold_sec=0.5)
    win0 = blink_out["seq_w"][0]
    # Even when ZOH holds validity == 1.0 across the 200 ms blink at max_hold_sec=0.5:
    assert np.all(win0[:, _CH["gaze2d_valid"]] == 1.0)

    f_blink = extract_window_gaze_features(win0)
    blink_cnt_idx = GAZE_FEATURE_NAMES.index("blink_burst_count")
    fix_cnt_idx = GAZE_FEATURE_NAMES.index("fix_count")
    fix_frac_idx = GAZE_FEATURE_NAMES.index("fix_frac")

    assert f_blink[blink_cnt_idx] >= 1.0
    # Blink splits the steady gaze trial into two separate fixations rather than counting as a fixation
    assert f_clean[fix_cnt_idx] == 1.0
    assert f_blink[fix_cnt_idx] >= 2.0
    assert f_blink[fix_frac_idx] < f_clean[fix_frac_idx] - 0.01


def test_b2_all_nan_pupils_preserve_g3_fixation() -> None:
    trial = _make_50hz_steady_trial()
    trial["L_pupil"][:] = np.nan
    trial["R_pupil"][:] = np.nan

    out = preprocess_gaze_causal(trial, max_hold_sec=0.5)
    f = extract_window_gaze_features(out["seq_w"][0])

    lp_v_idx = GAZE_FEATURE_NAMES.index("L_pupil_valid_frac")
    rp_v_idx = GAZE_FEATURE_NAMES.index("R_pupil_valid_frac")
    g2_v_idx = GAZE_FEATURE_NAMES.index("gaze2d_valid_frac")
    gap_max_idx = GAZE_FEATURE_NAMES.index("gap_max_sec")
    fix_cnt_idx = GAZE_FEATURE_NAMES.index("fix_count")
    fix_frac_idx = GAZE_FEATURE_NAMES.index("fix_frac")

    assert f[lp_v_idx] == 0.0
    assert f[rp_v_idx] == 0.0
    assert f[g2_v_idx] == 1.0
    assert f[gap_max_idx] <= 0.025
    assert f[fix_cnt_idx] >= 1.0
    assert f[fix_frac_idx] > 0.9


@pytest.mark.parametrize("dur_sec", [0.10, 0.20, 0.40])
def test_pupil_only_dropouts_100ms_200ms_400ms(dur_sec: float) -> None:
    trial = _make_50hz_steady_trial()
    t = trial["t_rel"]
    drop = (t >= 4.0) & (t < 4.0 + dur_sec)
    trial["L_pupil"][drop] = np.nan
    trial["R_pupil"][drop] = np.nan

    out = preprocess_gaze_causal(trial, max_hold_sec=0.5)
    f = extract_window_gaze_features(out["seq_w"][0])

    idx = {name: i for i, name in enumerate(GAZE_FEATURE_NAMES)}
    # Validity stays 1.0 (held <= 0.5s), but freshness drops for L & R pupils only
    assert f[idx["gaze2d_valid_frac"]] == 1.0
    assert f[idx["L_pupil_valid_frac"]] == 1.0
    assert f[idx["R_pupil_valid_frac"]] == 1.0
    assert f[idx["gaze2d_fresh_frac"]] == 1.0
    assert f[idx["L_pupil_fresh_frac"]] < 1.0
    assert f[idx["R_pupil_fresh_frac"]] < 1.0

    # Per-channel gap stats reflect pupil dropout without inflating gaze2d gap
    assert f[idx["gap_max_sec"]] <= 0.025
    assert f[idx["L_pupil_gap_max_sec"]] >= dur_sec - 0.025
    assert f[idx["R_pupil_gap_max_sec"]] >= dur_sec - 0.025

    # Blink/dropout heuristic detects the pupil-only dropout; G3 fixation preserved
    assert f[idx["blink_burst_count"]] >= 1.0
    assert f[idx["fix_count"]] >= 1.0
    assert f[idx["fix_frac"]] > 0.9


def test_single_pupil_dropout() -> None:
    trial = _make_50hz_steady_trial()
    t = trial["t_rel"]
    drop = (t >= 4.0) & (t < 4.2)
    trial["L_pupil"][drop] = np.nan

    out = preprocess_gaze_causal(trial, max_hold_sec=0.5)
    f = extract_window_gaze_features(out["seq_w"][0])
    idx = {name: i for i, name in enumerate(GAZE_FEATURE_NAMES)}

    assert f[idx["L_pupil_fresh_frac"]] < 1.0
    assert f[idx["R_pupil_fresh_frac"]] == 1.0
    assert f[idx["gaze2d_fresh_frac"]] == 1.0
    assert f[idx["L_pupil_gap_max_sec"]] >= 0.17
    assert f[idx["R_pupil_gap_max_sec"]] <= 0.025
    assert f[idx["blink_burst_count"]] >= 1.0
    assert np.isclose(f[idx["R_pupil_mean"]], 3.5, atol=1e-3)


def test_gaze_only_dropout_and_post_dropout_recovery() -> None:
    trial = _make_50hz_steady_trial()
    t = trial["t_rel"]
    drop = (t >= 4.0) & (t < 4.2)
    trial["gaze2d"][drop] = np.nan
    trial["gaze3d"][drop] = np.nan
    # Gaze shifts after recovery; post-gap jump must not be counted as a saccade
    trial["gaze2d"][t >= 4.2, 0] = 0.8

    out = preprocess_gaze_causal(trial, max_hold_sec=0.5)
    f = extract_window_gaze_features(out["seq_w"][0])
    idx = {name: i for i, name in enumerate(GAZE_FEATURE_NAMES)}

    assert f[idx["gaze2d_fresh_frac"]] < 1.0
    assert f[idx["gaze3d_fresh_frac"]] < 1.0
    assert f[idx["L_pupil_fresh_frac"]] == 1.0
    assert f[idx["R_pupil_fresh_frac"]] == 1.0
    assert f[idx["gap_max_sec"]] >= 0.17
    assert f[idx["L_pupil_gap_max_sec"]] <= 0.025
    assert f[idx["blink_burst_count"]] >= 1.0
    assert f[idx["fix_count"]] >= 2.0
    assert f[idx["sacc_count"]] == 0.0
    # Mean g2x reflects ~40% at 0.4 and ~60% at 0.8 -> ~0.64 (fresh samples only)
    assert 0.60 < f[idx["g2x_mean"]] < 0.68
    assert np.all(np.isfinite(f))
