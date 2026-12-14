"""Unit tests for `src.preprocessing.gaze_features`."""

from __future__ import annotations

import numpy as np

from src.preprocessing.gaze_features import (
    GAZE_FEATURE_GROUPS,
    GAZE_FEATURE_NAMES,
    extract_trial_gaze_features,
    extract_window_gaze_features,
    select_feature_groups,
)
from src.preprocessing.gaze_preprocessing import CAUSAL_GAZE_CHANNELS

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
