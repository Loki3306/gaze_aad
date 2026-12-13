"""Local smoke test for Stage 3.5 warm-started joint cross-modal script."""
from __future__ import annotations

import importlib.util
from pathlib import Path
import sys

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def test_stage3_5_warm_joint_fold_seed_smoke():
    p = REPO_ROOT / "scripts" / "52_stage3_5_warm_joint_and_stack.py"
    spec = importlib.util.spec_from_file_location("script52", p)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    rng = np.random.default_rng(19)
    nc = 25
    nw = nc * 5
    content_tid = np.repeat([f"eval_{i:03d}" for i in range(nc)], 5)
    fold_of_win = np.repeat(np.arange(nc, dtype=np.int64) % 5, 5)
    y_all = rng.integers(0, 4, size=nw)
    has_imu = np.ones(nw, dtype=bool)
    has_imu[:5] = False
    eeg_all = rng.normal(0.0, 0.3, size=(nw, 640, 6)).astype(np.float32)
    sv2 = rng.normal(0.0, 0.2, size=(nw, 640, 9)).astype(np.float32)
    fv2 = rng.normal(0.0, 0.2, size=(nw, 640, 12)).astype(np.float32)
    sv2[:5] = 0.0
    fv2[:5] = 0.0
    cal_c = [c for c in range(nc) if (c % 5) != 0][:4]
    cal_gidx = np.where(np.isin(np.repeat(np.arange(nc), 5), cal_c))[0]

    res = mod.run_warm_joint_fold_seed(
        eeg_all=eeg_all, sv2=sv2, fv2=fv2, has_imu=has_imu, y_all=y_all,
        fold_of_win=fold_of_win, cal_gidx=cal_gidx, content_tid=content_tid,
        fnum=0, seed=42, device=torch.device("cpu"),
        pre_ep_eeg=2, pre_ep_imu=2, ft_ep=2, patience=2, batch_size=32,
    )
    assert res["zero_max"] == 0.0
    assert res["j_te"]["joint"].shape[1] == 4
    assert res["eeg_te"]["hemi"].shape[1] == 2
    assert res["imu_te"]["ecc"].shape[1] == 2
