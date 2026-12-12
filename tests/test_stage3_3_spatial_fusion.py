"""Unit tests for Stage 3.3 BilateralSpatialEEGNet, rich spatial EEG features, and factorized decoder."""
from __future__ import annotations

import importlib.util
from pathlib import Path
import sys

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.models.eeg_spatial_net import BilateralSpatialEEGNet  # noqa: E402


def _load_mod():
    script_p = REPO_ROOT / "scripts" / "49_stage3_3_spatial_factorized_fusion.py"
    spec = importlib.util.spec_from_file_location("script49", script_p)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_bilateral_spatial_eeg_net_zero_and_causality():
    torch.manual_seed(0)
    net = BilateralSpatialEEGNet(hemi_dim=12).eval()
    n_params = sum(p.numel() for p in net.parameters() if p.requires_grad)
    assert 3_000 < n_params < 25_000, f"Unexpected param count: {n_params}"

    with torch.no_grad():
        out_z = net(torch.zeros(2, 640, 6))
    assert float(out_z["logits_spk"].abs().max().item()) == 0.0
    assert float(out_z["logits_hemi"].abs().max().item()) == 0.0
    assert float(out_z["logits_ecc"].abs().max().item()) == 0.0

    # Strict temporal causality check on shared L/R encoder
    xa = torch.randn(2, 640, 3)
    xb = xa.clone()
    xb[:, 301:, :] += 10.0
    with torch.no_grad():
        ha = net.hemi_encoder.forward_temporal(xa)
        hb = net.hemi_encoder.forward_temporal(xb)
    assert torch.allclose(ha[:, :, :301], hb[:, :, :301], atol=1e-6)
    assert not torch.allclose(ha[:, :, 301:], hb[:, :, 301:])


def test_factorized_spatial_lattice_exact_mapping():
    mod = _load_mod()
    # [S1=(L,Out), S2=(L,In), S3=(R,In), S4=(R,Out)]
    cases = [
        (-4.0, +4.0, 0),  # Left + Outer -> S1
        (-4.0, -4.0, 1),  # Left + Inner -> S2
        (+4.0, -4.0, 2),  # Right + Inner -> S3
        (+4.0, +4.0, 3),  # Right + Outer -> S4
    ]
    for hd, ed, expected_spk in cases:
        z4 = mod.factorized_to_canonical_4spk(np.array([hd]), np.array([ed]))
        assert int(np.argmax(z4[0])) == expected_spk


def test_rich_eeg_features_shape_and_finite():
    mod = _load_mod()
    t = np.arange(640) / 64.0
    eeg = np.zeros((3, 640, 6), dtype=np.float32)
    alpha = np.sin(2.0 * np.pi * 10.0 * t)
    eeg[0, :, 0:3] = alpha[:, None] * 2.0 + 0.05 * np.random.default_rng(0).standard_normal((640, 3))
    eeg[0, :, 3:6] = alpha[:, None] * 0.2 + 0.05 * np.random.default_rng(1).standard_normal((640, 3))
    eeg[1] = np.random.default_rng(2).standard_normal((640, 6))
    # Window 2: constant zero channels -> must still be finite (no NaN corr)
    rich, per_band = mod.compute_rich_eeg_spatial_features(eeg, fs_hz=64.0)
    assert rich.shape == (3, 96)
    assert np.all(np.isfinite(rich))
    assert set(per_band.keys()) == {"theta", "alpha", "lbeta", "hbeta"}
    assert per_band["alpha"].shape == (3, 10)
    # Alpha mean asymmetry col 9 must be strongly positive for window 0
    assert float(per_band["alpha"][0, 9]) > 0.8


def test_script49_train_bieeg_smoke():
    mod = _load_mod()
    rng = np.random.default_rng(5)
    n_content = 20
    n_win = n_content * 5
    content_tid = np.repeat([f"eval_{i:03d}" for i in range(n_content)], 5)
    fold_of_win = np.repeat(np.arange(n_content, dtype=np.int64) % 5, 5)
    y_all = rng.integers(0, 4, size=n_win)
    eeg_all = rng.normal(0.0, 0.5, size=(n_win, 640, 6)).astype(np.float32)
    cal_c = [c for c in range(n_content) if (c % 5) != 0][:4]
    cal_gidx = np.where(np.isin(np.repeat(np.arange(n_content), 5), cal_c))[0]

    res = mod.train_bieeg_fold_seed(
        eeg_all, y_all, fold_of_win, cal_gidx, content_tid,
        fnum=0, seed=42, device=torch.device("cpu"), epochs=2, batch_size=32, patience=2,
    )
    assert res["te"]["spk"].shape[1] == 4
    assert res["te"]["hemi"].shape[1] == 2
    assert res["te"]["ecc"].shape[1] == 2
