"""Unit tests for Stage 3.4 JointTemporalCrossModalNet and strict 4-way training script."""
from __future__ import annotations

import importlib.util
from pathlib import Path
import sys

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.models.joint_cross_modal_aad import JointTemporalCrossModalNet  # noqa: E402


def test_zero_input_and_missing_imu_mask():
    torch.manual_seed(0)
    net = JointTemporalCrossModalNet().eval()
    ze = torch.zeros(2, 640, 6)
    zs = torch.zeros(2, 640, 9)
    zf = torch.zeros(2, 640, 12)
    with torch.no_grad():
        out = net(ze, zs, zf)
    for k in ("logits_joint", "logits_4spk", "logits_hemi", "logits_ecc", "logits_eeg_aux", "logits_imu_aux"):
        assert float(out[k].abs().max().item()) == 0.0

    # has_imu=0 must match zero_imu bit-for-bit even with random IMU tensors
    re = torch.randn(2, 640, 6)
    rs = torch.randn(2, 640, 9)
    rf = torch.randn(2, 640, 12)
    with torch.no_grad():
        o_zero = net(re, zs, zf, has_imu=torch.ones(2))
        o_mask = net(re, rs, rf, has_imu=torch.zeros(2))
    assert torch.allclose(o_zero["logits_joint"], o_mask["logits_joint"], atol=1e-7)
    assert float(o_mask["logits_imu_aux"].abs().max().item()) == 0.0


def test_strict_segment_causality_in_cross_modal_attention():
    torch.manual_seed(2)
    net = JointTemporalCrossModalNet().eval()
    ea = torch.randn(2, 640, 6)
    sa = torch.randn(2, 640, 9)
    fa = torch.randn(2, 640, 12)
    eb, sb, fb = ea.clone(), sa.clone(), fa.clone()
    # Perturb only the last 2.5 s segment [480:640]
    eb[:, 480:, :] += 5.0
    sb[:, 480:, :] -= 5.0
    fb[:, 480:, :] += 5.0

    with torch.no_grad():
        # Hook to verify causal token attention output at segments 0..2 is unchanged
        tok_a, tok_b = [], []
        h = net.temporal_attn.register_forward_hook(lambda _m, _i, o: tok_a.append(o))
        net(ea, sa, fa)
        h.remove()
        h = net.temporal_attn.register_forward_hook(lambda _m, _i, o: tok_b.append(o))
        net(eb, sb, fb)
        h.remove()

    assert torch.allclose(tok_a[0][:, :3, :], tok_b[0][:, :3, :], atol=1e-5)
    assert not torch.allclose(tok_a[0][:, 3, :], tok_b[0][:, 3, :])


def test_script51_train_joint_strict_4way_smoke():
    script_p = REPO_ROOT / "scripts" / "51_train_stage3_4_joint_cross_modal.py"
    spec = importlib.util.spec_from_file_location("script51", script_p)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    rng = np.random.default_rng(13)
    n_content = 25
    n_win = n_content * 5
    content_tid = np.repeat([f"eval_{i:03d}" for i in range(n_content)], 5)
    fold_of_win = np.repeat(np.arange(n_content, dtype=np.int64) % 5, 5)
    y_all = rng.integers(0, 4, size=n_win)
    has_imu = np.ones(n_win, dtype=bool)
    has_imu[:5] = False
    eeg_all = rng.normal(0.0, 0.3, size=(n_win, 640, 6)).astype(np.float32)
    sv2 = rng.normal(0.0, 0.2, size=(n_win, 640, 9)).astype(np.float32)
    fv2 = rng.normal(0.0, 0.2, size=(n_win, 640, 12)).astype(np.float32)
    sv2[:5] = 0.0
    fv2[:5] = 0.0
    cal_c = [c for c in range(n_content) if (c % 5) != 0][:4]
    cal_gidx = np.where(np.isin(np.repeat(np.arange(n_content), 5), cal_c))[0]

    res = mod.train_joint_fold_seed(
        eeg_all=eeg_all, slow_v2=sv2, fast_v2=fv2, has_imu=has_imu,
        y_all=y_all, fold_of_win=fold_of_win, cal_gidx=cal_gidx, content_tid=content_tid,
        fnum=0, seed=42, device=torch.device("cpu"), epochs=2, batch_size=32, patience=2,
    )
    assert res["n_tr_c"] >= 10 and res["n_iv_c"] >= 1
    assert res["zero_both_max"] == 0.0
    assert res["te_out"]["joint"].shape[1] == 4
