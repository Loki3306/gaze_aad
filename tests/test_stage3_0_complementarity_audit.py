"""Unit tests for Stage 3.0 EEG–IMU complementarity & hierarchical spatial audit."""
from __future__ import annotations

import importlib.util
from pathlib import Path
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _load_m42():
    p = ROOT / "scripts" / "42_stage3_0_eeg_imu_complementarity_audit.py"
    spec = importlib.util.spec_from_file_location("m42_test", str(p))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["m42_test"] = mod
    spec.loader.exec_module(mod)
    return mod


def test_nested_complementarity_zero_leakage_and_missing_imu_fallback() -> None:
    m42 = _load_m42()
    rng = np.random.default_rng(123)

    # 25 content trials (5 per outer fold), 4 windows each -> 100 windows
    n_trials = 25
    n_win_per_t = 4
    n = n_trials * n_win_per_t
    content_tid = np.repeat([f"eval_{i:03d}" for i in range(n_trials)], n_win_per_t)
    fold_of_win = np.repeat(np.arange(n_trials) % 5, n_win_per_t)
    win_pos = np.tile(np.arange(n_win_per_t), n_trials)
    y = np.repeat(np.arange(n_trials) % 4, n_win_per_t)

    # Construct complementary synthetic signals:
    # - EEG strong on pos >= 1, weak/noisy on pos == 0
    # - IMU strong on pos == 0 (moving), noisy when stationary
    eeg_outer = rng.normal(0.0, 0.7, size=(n, 4))
    eeg_outer[win_pos >= 1, y[win_pos >= 1]] += 1.6

    X_imu = rng.normal(0.0, 0.5, size=(n, 12))
    for k in range(4):
        m_k = (y == k) & (win_pos == 0)
        X_imu[m_k, k] += 3.0
        m_k_late = (y == k) & (win_pos >= 1)
        X_imu[m_k_late, k] += 0.9

    stat_frac = np.where(win_pos == 0, 0.2, 0.95)
    valid_imu = np.ones(n, dtype=bool)
    valid_imu[:4] = False  # First trial missing IMU -> must fall back exactly to calibrated EEG

    # Build strictly disjoint calibration splits (1 content trial per fold from non-test trials)
    cal_by_fold = {}
    for fnum in range(5):
        non_te_tids = [f"eval_{i:03d}" for i in range(n_trials) if (i % 5) != fnum]
        # Pick 4 calibration trials disjoint from outer_test
        cal_tids = set(non_te_tids[:4])
        cal_gidx = np.where(np.isin(content_tid, list(cal_tids)))[0]
        cal_by_fold[fnum] = {
            "gidx": cal_gidx,
            "eeg_canon_logits": eeg_outer[cal_gidx].copy(),
            "y_spk": y[cal_gidx].copy(),
            "content_tid": content_tid[cal_gidx].copy(),
        }

    res = m42.run_strictly_nested_complementarity_models(
        eeg_outer=eeg_outer,
        y_outer=y,
        fold_of_win=fold_of_win,
        cal_by_fold=cal_by_fold,
        X_imu=X_imu,
        valid_imu=valid_imu,
        content_tid=content_tid,
        win_pos=win_pos,
        stat_frac=stat_frac,
        seed=42,
    )

    # Missing IMU windows must fall back bit-for-bit to calibrated EEG probabilities
    np.testing.assert_allclose(res["probs_static_fus"][~valid_imu], res["probs_eeg_cal"][~valid_imu], atol=1e-12)
    np.testing.assert_allclose(res["probs_gated_fus"][~valid_imu], res["probs_eeg_cal"][~valid_imu], atol=1e-12)
    assert np.all(res["gate_eff_weight"][~valid_imu] == 0.0)

    # Check stratum mathematical identities
    st = m42.summarize_stratum(
        np.ones(n, dtype=bool),
        y=y,
        valid_imu=valid_imu,
        content_tid=content_tid,
        probs_eeg=res["probs_eeg_cal"],
        probs_imu=res["probs_imu_cal"],
        probs_static=res["probs_static_fus"],
        probs_gated=res["probs_gated_fus"],
        with_ci=True,
    )
    tot_frac = st["both_correct_frac"] + st["eeg_only_correct_frac"] + st["imu_only_correct_frac"] + st["both_wrong_frac"]
    assert abs(tot_frac - 1.0) < 1e-3
    # Identity: oracle_union == eeg_acc + (1 - eeg_acc) * P(IMU ✓ | EEG ✗)
    expected_union = st["eeg_acc"] + (1.0 - st["eeg_acc"]) * st["p_imu_correct_given_eeg_wrong"]
    assert abs(st["oracle_union_acc"] - expected_union) < 2e-3
    assert st["delta_logloss_gated_bits"] > 0.0

    # Verify leakage assertion triggers if calibration accidentally overlaps outer_test
    bad_cal = {k: dict(v) for k, v in cal_by_fold.items()}
    te0_idx = np.where(fold_of_win == 0)[0][:2]
    bad_cal[0] = {
        "gidx": te0_idx,
        "eeg_canon_logits": eeg_outer[te0_idx],
        "y_spk": y[te0_idx],
        "content_tid": content_tid[te0_idx],
    }
    with pytest.raises(AssertionError, match="overlaps outer_test"):
        m42.run_strictly_nested_complementarity_models(
            eeg_outer=eeg_outer,
            y_outer=y,
            fold_of_win=fold_of_win,
            cal_by_fold=bad_cal,
            X_imu=X_imu,
            valid_imu=valid_imu,
            content_tid=content_tid,
            win_pos=win_pos,
            stat_frac=stat_frac,
        )


def test_hierarchical_spatial_specialization_identifies_hemisphere_vs_within_hem() -> None:
    m42 = _load_m42()
    # Suppose IMU knows Left {0,1} vs Right {2,3} perfectly, but guesses 50/50 within hemisphere;
    # EEG knows Outer {0,3} vs Inner {1,2} perfectly, but guesses 50/50 on Left vs Right!
    y = np.tile(np.array([0, 1, 2, 3], dtype=np.int64), 20)
    n = len(y)
    valid = np.ones(n, dtype=bool)
    ctid = np.repeat([f"t_{i}" for i in range(20)], 4)

    p_imu = np.zeros((n, 4), dtype=np.float64)
    p_eeg = np.zeros((n, 4), dtype=np.float64)
    for i, yi in enumerate(y):
        if yi in (0, 1):
            p_imu[i] = [0.48, 0.48, 0.02, 0.02]
        else:
            p_imu[i] = [0.02, 0.02, 0.48, 0.48]
        if yi in (0, 3):  # Outer
            p_eeg[i] = [0.48, 0.02, 0.02, 0.48]
        else:             # Inner
            p_eeg[i] = [0.02, 0.48, 0.48, 0.02]

    # Product of independent complementary experts resolves all 4 speakers perfectly!
    p_fus = p_eeg * p_imu
    p_fus = p_fus / p_fus.sum(axis=1, keepdims=True)

    hier = m42.compute_hierarchical_spatial_specialization(y, valid, ctid, p_eeg, p_imu, p_fus)
    assert hier["hemisphere_left_vs_right"]["imu_acc"] == 1.0
    assert hier["eccentricity_inner_vs_outer"]["eeg_acc"] == 1.0
    assert hier["within_true_hemisphere_speaker_resolution"]["eeg_acc"] == 1.0
    assert hier["hemisphere_left_vs_right"]["gated_fus_acc"] == 1.0
