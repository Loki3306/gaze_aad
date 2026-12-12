"""Unit tests for Stage 3.1B DualPathCausalIMUTCN and M1 training script."""
from __future__ import annotations

import importlib.util
from pathlib import Path
import sys

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data.imu_sequence_builder import FAST_CHANNELS, SLOW_CHANNELS  # noqa: E402
from src.models.imu_dual_path_tcn import DualPathCausalIMUTCN  # noqa: E402


def test_strict_zero_input_and_missing_mask_neutrality():
    torch.manual_seed(0)
    m = DualPathCausalIMUTCN().eval()
    zs = torch.zeros(4, 640, len(SLOW_CHANNELS))
    zf = torch.zeros(4, 640, len(FAST_CHANNELS))
    with torch.no_grad():
        out = m(zs, zf)
    assert float(out["logits_spk"].abs().max().item()) == 0.0
    assert float(out["logits_hemi"].abs().max().item()) == 0.0
    assert float(out["logits_ecc"].abs().max().item()) == 0.0
    assert float(out["h_imu"].abs().max().item()) == 0.0

    # Non-zero inputs with has_imu=False must still produce exact zero logits
    ns = torch.randn(4, 640, len(SLOW_CHANNELS))
    nf = torch.randn(4, 640, len(FAST_CHANNELS))
    mask = torch.tensor([1.0, 0.0, 1.0, 0.0])
    with torch.no_grad():
        out_m = m(ns, nf, has_imu=mask)
    assert float(out_m["logits_spk"][1].abs().max().item()) == 0.0
    assert float(out_m["logits_spk"][3].abs().max().item()) == 0.0
    assert float(out_m["logits_spk"][0].abs().max().item()) > 0.0


def test_strict_temporal_causality():
    torch.manual_seed(1)
    m = DualPathCausalIMUTCN().eval()
    s_a = torch.randn(2, 640, len(SLOW_CHANNELS))
    f_a = torch.randn(2, 640, len(FAST_CHANNELS))
    s_b = s_a.clone()
    f_b = f_a.clone()
    t_cut = 300
    s_b[:, t_cut + 1 :, :] += 10.0
    f_b[:, t_cut + 1 :, :] -= 10.0

    with torch.no_grad():
        hs_a = m.slow_path.forward_temporal(s_a)
        hs_b = m.slow_path.forward_temporal(s_b)
        hf_a = m.fast_path.forward_temporal(f_a)
        hf_b = m.fast_path.forward_temporal(f_b)

    assert torch.allclose(hs_a[:, :, : t_cut + 1], hs_b[:, :, : t_cut + 1], atol=1e-6)
    assert torch.allclose(hf_a[:, :, : t_cut + 1], hf_b[:, :, : t_cut + 1], atol=1e-6)
    assert not torch.allclose(hs_a[:, :, t_cut + 1 :], hs_b[:, :, t_cut + 1 :])
    assert not torch.allclose(hf_a[:, :, t_cut + 1 :], hf_b[:, :, t_cut + 1 :])


def test_compact_parameter_budget():
    m = DualPathCausalIMUTCN()
    n_params = sum(p.numel() for p in m.parameters() if p.requires_grad)
    assert 5_000 < n_params < 40_000, f"Unexpected parameter count: {n_params}"


def test_script45_train_one_fold_seed_smoke():
    script_p = REPO_ROOT / "scripts" / "45_train_stage3_1b_m1_imu_tcn.py"
    spec = importlib.util.spec_from_file_location("script45", script_p)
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
    has_imu[:5] = False  # Simulate missing trial

    slow_all = rng.normal(0.0, 0.2, size=(n_win, 640, len(SLOW_CHANNELS))).astype(np.float32)
    fast_all = rng.normal(0.0, 0.2, size=(n_win, 640, len(FAST_CHANNELS))).astype(np.float32)
    slow_all[:5] = 0.0
    fast_all[:5] = 0.0
    cal_c = [c for c in range(n_content) if (c % 5) != 0][:4]
    cal_gidx = np.where(np.isin(np.repeat(np.arange(n_content), 5), cal_c))[0]

    res = mod.train_one_fold_seed(
        fnum=0,
        seed=42,
        slow_all=slow_all,
        fast_all=fast_all,
        has_imu=has_imu,
        y_all=y_all,
        fold_of_win=fold_of_win,
        cal_gidx=cal_gidx,
        subjects=subjects,
        trial_ids=trial_ids,
        win_pos=win_pos,
        content_tid=content_tid,
        device=torch.device("cpu"),
        epochs=2,
        batch_size=32,
        lr=1e-3,
        weight_decay=1e-2,
        dropout=0.2,
        label_smoothing=0.05,
        lambda_hier=0.2,
        patience=2,
        path_dim=16,
        embed_dim=16,
    )
    assert res["te_logits"].shape[1] == 4
    assert float(np.max(np.abs(res["neg_zero_logits"]))) == 0.0
    # Missing trial in fold 0 (indices 0..4) must have exact zero logits
    assert float(np.max(np.abs(res["te_logits"][:5]))) == 0.0
