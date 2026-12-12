"""Unit tests for Stage 3.1C IMU path ablation and hybrid accuracy boost script."""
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
    script_p = REPO_ROOT / "scripts" / "47_stage3_1c_imu_path_ablation_and_boost.py"
    spec = importlib.util.spec_from_file_location("script47", script_p)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_single_path_zero_neutrality_and_horizon_helper():
    mod = _load_mod()
    net = mod.SinglePathCausalIMUTCN(in_channels=8, kernel_sizes=(7, 15, 31)).eval()
    with torch.no_grad():
        out = net(torch.zeros(2, 640, 8))
    assert float(out["logits_spk"].abs().max().item()) == 0.0

    # Horizon accuracy helper sanity on 4 trials x 5 windows
    rng = np.random.default_rng(0)
    trial_ids = np.repeat(np.arange(4, dtype=np.int64), 5)
    win_pos = np.tile(np.arange(5, dtype=np.int64), 4)
    y = np.repeat(np.array([0, 1, 2, 3], dtype=np.int64), 5)
    probs = np.full((20, 4), 0.1, dtype=np.float64)
    probs[np.arange(20), y] = 0.7
    h = mod._eval_horizon_accs(probs, y, trial_ids, win_pos, ewma_decay=0.8)
    assert h == {"10s": 1.0, "15s": 1.0, "20s": 1.0, "25s": 1.0, "30s": 1.0}


def test_train_single_path_fold_seed_smoke():
    mod = _load_mod()
    rng = np.random.default_rng(3)
    n_content = 20
    n_win = n_content * 5
    content_tid = np.repeat([f"eval_{i:03d}" for i in range(n_content)], 5)
    fold_of_win = np.repeat(np.arange(n_content, dtype=np.int64) % 5, 5)
    y_all = rng.integers(0, 4, size=n_win)
    has_imu = np.ones(n_win, dtype=bool)
    x_all = rng.normal(0.0, 0.2, size=(n_win, 640, 7)).astype(np.float32)
    cal_c = [c for c in range(n_content) if (c % 5) != 0][:4]
    cal_gidx = np.where(np.isin(np.repeat(np.arange(n_content), 5), cal_c))[0]

    res = mod.train_single_path_fold_seed(
        x_all=x_all,
        unscaled_idx=(6,),
        kernel_sizes=(7, 15, 31),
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
    assert 0.0 <= res["rev_acc"] <= 1.0
