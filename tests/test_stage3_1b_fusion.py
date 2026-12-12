"""Unit tests for Stage 3.1B Phase B residual fusion models (M2, M3, M4) and training script."""
from __future__ import annotations

import importlib.util
from pathlib import Path
import sys

import numpy as np
import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data.imu_sequence_builder import FAST_CHANNELS, SLOW_CHANNELS  # noqa: E402
from src.models.imu_dual_path_tcn import DualPathCausalIMUTCN  # noqa: E402
from src.models.stage3_1b_fusion import build_stage3_1b_fusion_model  # noqa: E402


@pytest.mark.parametrize("variant", ["m2_concat", "m3_gate", "m4_film"])
def test_exact_eeg_fallback_under_zero_imu_and_missing_mask(variant: str):
    torch.manual_seed(0)
    enc = DualPathCausalIMUTCN()
    model = build_stage3_1b_fusion_model(variant, enc).eval()
    z_eeg = torch.randn(4, 4)
    t_norm = torch.tensor([0.0, 0.25, 0.75, 1.0])

    # Case 1: zero IMU tensors (even with has_imu=1)
    zs = torch.zeros(4, 640, len(SLOW_CHANNELS))
    zf = torch.zeros(4, 640, len(FAST_CHANNELS))
    with torch.no_grad():
        out_z = model(z_eeg, zs, zf, t_norm, has_imu=torch.ones(4))
    assert float((out_z["logits_fused"] - model.w_eeg * z_eeg).abs().max().item()) == 0.0
    assert float(out_z["delta_z"].abs().max().item()) == 0.0

    # Case 2: non-zero IMU tensors with has_imu=0 on rows 1 and 3
    ns = torch.randn(4, 640, len(SLOW_CHANNELS))
    nf = torch.randn(4, 640, len(FAST_CHANNELS))
    mask = torch.tensor([1.0, 0.0, 1.0, 0.0])
    with torch.no_grad():
        out_m = model(z_eeg, ns, nf, t_norm, has_imu=mask)
    assert float((out_m["logits_fused"][1] - model.w_eeg * z_eeg[1]).abs().max().item()) == 0.0
    assert float((out_m["logits_fused"][3] - model.w_eeg * z_eeg[3]).abs().max().item()) == 0.0


def test_m3_temporal_prior_initializes_decaying_gate():
    torch.manual_seed(1)
    enc = DualPathCausalIMUTCN()
    model = build_stage3_1b_fusion_model("m3_gate", enc).eval()
    z_eeg = torch.zeros(2, 4)
    s = torch.randn(1, 640, len(SLOW_CHANNELS)).repeat(2, 1, 1)
    f = torch.randn(1, 640, len(FAST_CHANNELS)).repeat(2, 1, 1)
    t_norm = torch.tensor([0.0, 1.0])
    with torch.no_grad():
        out = model(z_eeg, s, f, t_norm, has_imu=torch.ones(2))
    assert float(out["gate_eff"][0].item()) > float(out["gate_eff"][1].item())


@pytest.mark.parametrize("variant", ["m2_concat", "m3_gate", "m4_film"])
def test_script46_train_fusion_fold_seed_smoke(variant: str):
    script_p = REPO_ROOT / "scripts" / "46_train_stage3_1b_fusion_m2_m3_m4.py"
    spec = importlib.util.spec_from_file_location("script46", script_p)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    rng = np.random.default_rng(7)
    n_content = 25
    n_win = n_content * 5
    content_tid = np.repeat([f"eval_{i:03d}" for i in range(n_content)], 5)
    trial_ids = np.repeat(np.arange(n_content, dtype=np.int64), 5)
    subjects = np.repeat(np.arange(1, n_content + 1, dtype=np.int64) % 4 + 1, 5)
    win_pos = np.tile(np.arange(5, dtype=np.int64), n_content)
    fold_of_win = np.repeat(np.arange(n_content, dtype=np.int64) % 5, 5)
    y_all = rng.integers(0, 4, size=n_win)
    has_imu = np.ones(n_win, dtype=bool)
    has_imu[:5] = False
    slow_all = rng.normal(0.0, 0.2, size=(n_win, 640, len(SLOW_CHANNELS))).astype(np.float32)
    fast_all = rng.normal(0.0, 0.2, size=(n_win, 640, len(FAST_CHANNELS))).astype(np.float32)
    slow_all[:5] = 0.0
    fast_all[:5] = 0.0
    eeg_outer = rng.normal(0.0, 1.0, size=(n_win, 4))
    cal_c = [c for c in range(n_content) if (c % 5) != 0][:4]
    cal_gidx = np.where(np.isin(np.repeat(np.arange(n_content), 5), cal_c))[0]

    enc = DualPathCausalIMUTCN()
    m1_ckpt = {
        "state_dict": enc.state_dict(),
        "slow_scale": np.ones(len(SLOW_CHANNELS), dtype=np.float32),
        "fast_scale": np.ones(len(FAST_CHANNELS), dtype=np.float32),
        "path_dim": 16,
        "embed_dim": 16,
        "dropout": 0.25,
    }
    res = mod.train_fusion_fold_seed(
        variant=variant,
        fnum=0,
        seed=42,
        m1_ckpt=m1_ckpt,
        eeg_outer=eeg_outer,
        cal_eeg_lg=eeg_outer[cal_gidx].copy(),
        cal_gidx=cal_gidx,
        slow_all=slow_all,
        fast_all=fast_all,
        has_imu=has_imu,
        y_all=y_all,
        fold_of_win=fold_of_win,
        subjects=subjects,
        trial_ids=trial_ids,
        win_pos=win_pos,
        content_tid=content_tid,
        device=torch.device("cpu"),
        epochs=2,
        batch_size=32,
        patience=2,
    )
    assert res["te_logits"].shape[1] == 4
    assert res["zero_imu_max_diff"] == 0.0
