"""Unit tests for Stage 3.2 gravity-aligned world-vertical yaw and causal 6-ch EEG lateralization."""
from __future__ import annotations

import importlib.util
from pathlib import Path
import sys

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _load_mod():
    script_p = REPO_ROOT / "scripts" / "48_stage3_2_world_yaw_and_eeg_lat.py"
    spec = importlib.util.spec_from_file_location("script48", script_p)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_world_vertical_yaw_recovers_full_rotation_under_45deg_pitch():
    mod = _load_mod()
    # 2 trials x 5 windows; trial 0 valid, trial 1 missing
    n_win = 10
    slow = np.zeros((n_win, 640, 8), dtype=np.float32)
    fast = np.zeros((n_win, 640, 10), dtype=np.float32)
    has_imu = np.array([True] * 5 + [False] * 5, dtype=bool)
    trial_ids = np.repeat([0, 1], 5)
    win_pos = np.tile(np.arange(5, dtype=np.int64), 2)

    # Head pitched 45 deg: gravity vector is [0, cos(45), sin(45)]
    c45 = float(np.cos(np.pi / 4.0))
    slow[:5, :, 1] = c45
    slow[:5, :, 2] = c45
    slow[:5, :, 7] = 1.0  # sample_valid
    # Pure world-vertical rotation of 30 deg/s (= 1.0 scaled) projects equally onto gy & gz
    fast[:5, :, 1] = c45
    fast[:5, :, 2] = c45

    sv2, fv2 = mod.compute_world_vertical_yaw_features(slow, fast, has_imu, trial_ids, win_pos)
    assert sv2.shape == (10, 640, 9)
    assert fv2.shape == (10, 640, 12)
    # omega_up_s must equal exact 1.0 (whereas sensor-frame gy alone only saw 0.707!)
    assert np.allclose(fv2[:5, :, 10], 1.0, atol=1e-4)
    # Continuous integration across overlapping windows must match bit-for-bit
    assert np.array_equal(sv2[0, 320:, 8], sv2[1, :320, 8])
    # After 30 s at 30 deg/s = 900 deg = 5*pi rad
    assert abs(float(sv2[4, -1, 8]) - (5.0 * np.pi)) < 0.05
    # Missing trial must remain exact zero
    assert float(np.max(np.abs(sv2[5:]))) == 0.0
    assert float(np.max(np.abs(fv2[5:]))) == 0.0


def test_eeg_spectral_lateralization_detects_left_right_asymmetry():
    mod = _load_mod()
    t = np.arange(640) / 64.0
    alpha = np.sin(2.0 * np.pi * 10.0 * t)
    eeg = np.zeros((2, 640, 6), dtype=np.float32)
    # Window 0: strong alpha on Left (0,1,2)
    eeg[0, :, 0:3] = alpha[:, None] * 2.0
    eeg[0, :, 3:6] = alpha[:, None] * 0.2
    # Window 1: strong alpha on Right (3,4,5)
    eeg[1, :, 0:3] = alpha[:, None] * 0.2
    eeg[1, :, 3:6] = alpha[:, None] * 2.0

    feats = mod.compute_eeg_spectral_lat_features(eeg, fs_hz=64.0)
    assert feats.shape == (2, 24)
    assert np.all(np.isfinite(feats))
    # Alpha band index=1, stride=6 features/band, mean asymmetry at offset 3 -> col 9
    assert float(feats[0, 9]) > 0.8
    assert float(feats[1, 9]) < -0.8


def test_train_m1v2_fold_seed_smoke():
    mod = _load_mod()
    rng = np.random.default_rng(11)
    n_content = 20
    n_win = n_content * 5
    content_tid = np.repeat([f"eval_{i:03d}" for i in range(n_content)], 5)
    fold_of_win = np.repeat(np.arange(n_content, dtype=np.int64) % 5, 5)
    y_all = rng.integers(0, 4, size=n_win)
    has_imu = np.ones(n_win, dtype=bool)
    sv2 = rng.normal(0.0, 0.2, size=(n_win, 640, 9)).astype(np.float32)
    fv2 = rng.normal(0.0, 0.2, size=(n_win, 640, 12)).astype(np.float32)
    cal_c = [c for c in range(n_content) if (c % 5) != 0][:4]
    cal_gidx = np.where(np.isin(np.repeat(np.arange(n_content), 5), cal_c))[0]

    res = mod.train_m1v2_fold_seed(
        slow_v2=sv2,
        fast_v2=fv2,
        has_imu=has_imu,
        y_all=y_all,
        fold_of_win=fold_of_win,
        cal_gidx=cal_gidx,
        content_tid=content_tid,
        fnum=0,
        seed=42,
        device=torch.device("cpu"),
        epochs=2,
        batch_size=32,
        patience=2,
    )
    assert res["te_lg"].shape[1] == 4
    assert res["zero_max_abs"] == 0.0
