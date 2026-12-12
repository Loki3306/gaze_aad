"""Unit tests for Stage 3.1A temporal, motion, and EEG-quality reliability fusion."""
from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest

SCRIPT_PATH = Path(__file__).resolve().parent.parent / "scripts" / "43_stage3_1a_temporal_reliability_fusion.py"


def _load_module():
    spec = importlib.util.spec_from_file_location("stage3_1a", SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_eeg_window_quality_features_detect_artifacts():
    mod = _load_module()
    rng = np.random.default_rng(0)
    t = np.arange(640) / 64.0
    # Clean 10 Hz alpha-like signal
    clean = np.sin(2.0 * np.pi * 10.0 * t)[:, None] + 0.1 * rng.standard_normal((640, 6))
    # High-frequency + large-spike artifact window
    hf_art = clean.copy()
    hf_art += 1.5 * np.sin(2.0 * np.pi * 24.0 * t)[:, None]
    hf_art[100:110, 0] = 6.0
    # Low-frequency drift artifact window
    lf_art = clean.copy()
    lf_art += 2.0 * np.sin(2.0 * np.pi * 1.0 * t)[:, None]

    feats = mod.compute_eeg_window_quality_features(np.stack([clean, hf_art, lf_art], axis=0), fs_hz=64.0)
    assert feats.shape == (3, len(mod.EEG_QUALITY_FEATURE_NAMES))
    assert np.all(np.isfinite(feats))

    name_idx = {k: i for i, k in enumerate(mod.EEG_QUALITY_FEATURE_NAMES)}
    # Artifact window should have much higher max_abs, hf_ratio, diff_std, clip_frac
    assert feats[1, name_idx["eeg_max_abs"]] > feats[0, name_idx["eeg_max_abs"]]
    assert feats[1, name_idx["eeg_hf_ratio"]] > feats[0, name_idx["eeg_hf_ratio"]]
    assert feats[1, name_idx["eeg_diff_std"]] > feats[0, name_idx["eeg_diff_std"]]
    assert feats[1, name_idx["eeg_clip_frac"]] > feats[0, name_idx["eeg_clip_frac"]]
    # Drift window should have much higher lf_ratio
    assert feats[2, name_idx["eeg_lf_ratio"]] > feats[0, name_idx["eeg_lf_ratio"]]


def test_monotonic_time_gate_is_non_increasing_and_recovers_decay():
    mod = _load_module()
    rng = np.random.default_rng(7)
    n = 1500
    y = rng.integers(0, 4, size=n)
    t_norm = rng.choice([0.0, 0.25, 0.5, 0.75, 1.0], size=n)

    # Construct synthetic logits where IMU is strong at t=0 and weak at t=1
    z_eeg = rng.normal(0.0, 1.0, size=(n, 4))
    z_imu = rng.normal(0.0, 1.0, size=(n, 4))
    for i in range(n):
        z_eeg[i, y[i]] += 0.3 + 1.5 * t_norm[i]
        z_imu[i, y[i]] += 1.8 * (1.0 - t_norm[i])

    params = mod._fit_monotonic_time_gate(z_eeg, z_imu, t_norm, y, monotonic=True)
    assert params["b"] >= 0.0
    ts = np.array([0.0, 0.25, 0.5, 0.75, 1.0])
    _, ws = mod._apply_monotonic_time_gate(np.zeros((5, 4)), np.zeros((5, 4)), ts, params)
    assert np.all(np.diff(ws) <= 1e-12), f"Expected non-increasing weights, got {ws}"
    assert ws[0] > ws[-1], f"Expected strict decay when IMU decays over time, got {ws}"


def test_nested_suite_synthetic_end_to_end_zero_leakage():
    mod = _load_module()
    rng = np.random.default_rng(42)
    n_content = 100
    n_win = n_content * 5
    content_tid = np.repeat([f"eval_{i:03d}" for i in range(n_content)], 5)
    win_pos = np.tile(np.arange(5, dtype=np.int64), n_content)
    fold_of_win = np.repeat(np.arange(n_content) % 5, 5)
    y_outer = rng.integers(0, 4, size=n_win)

    n_imu_f = len(mod.IMU_FEATURE_NAMES)
    X_imu = rng.normal(0.0, 1.0, size=(n_win, n_imu_f))
    X_imu[np.arange(n_win), y_outer] += 1.0 * (1.0 - win_pos / 4.0)
    eeg_outer = rng.normal(0.0, 1.0, size=(n_win, 4))
    eeg_outer[np.arange(n_win), y_outer] += 1.0
    valid_imu = np.ones(n_win, dtype=bool)
    valid_imu[:5] = False  # Simulate missing trial fallback

    Q_eeg = rng.normal(0.0, 1.0, size=(n_win, len(mod.EEG_QUALITY_FEATURE_NAMES)))
    valid_eq = np.ones(n_win, dtype=bool)

    cal_by_fold = {}
    for f in range(5):
        # Pick 16 content items from non-test folds (disjoint from outer_test f)
        non_test_c = [c for c in range(n_content) if (c % 5) != f]
        cal_c = non_test_c[:16]
        cal_gidx = np.where(np.isin(np.repeat(np.arange(n_content), 5), cal_c))[0]
        cal_by_fold[f] = {
            "gidx": cal_gidx,
            "eeg_canon_logits": eeg_outer[cal_gidx].copy(),
            "y_spk": y_outer[cal_gidx].copy(),
            "content_tid": content_tid[cal_gidx].copy(),
        }

    res = mod.run_stage3_1a_nested_suite(
        eeg_outer=eeg_outer,
        y_outer=y_outer,
        fold_of_win=fold_of_win,
        cal_by_fold=cal_by_fold,
        X_imu=X_imu,
        valid_imu=valid_imu,
        Q_eeg=Q_eeg,
        valid_eq=valid_eq,
        content_tid=content_tid,
        win_pos=win_pos,
        seed=42,
    )
    assert res["has_eeg_quality"] is True
    for mn in ("A_Static_Cal", "B_MonoTime", "C_MotionOrient", "D_ConfOnly", "D_EEGQualOnly", "D_QualAndConf", "E_Combined_Full"):
        assert mn in res["probs_by_model"]
        p = res["probs_by_model"][mn]
        assert p.shape == (n_win, 4)
        assert np.allclose(np.sum(p, axis=1), 1.0, atol=1e-6)
        # Missing IMU trial must fall back to exact calibrated EEG-only
        assert np.allclose(p[:5], res["probs_eeg_cal"][:5], atol=1e-9)
