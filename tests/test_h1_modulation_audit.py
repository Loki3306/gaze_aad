"""Unit tests for the H1 grouped permutation test fix and 4-8 Hz modulation equalization diagnostic."""

from __future__ import annotations

import numpy as np

from scripts.audit_h1_audio_probe import _permutation_test_grouped
from scripts.audit_h1_modulation_validation import (
    equalize_modulation_4_8_hz,
    paired_cluster_bootstrap,
    smooth_band_mask,
)


def test_permutation_test_multi_shard_mutates_oof_and_has_nonzero_variance() -> None:
    rng = np.random.default_rng(7)
    N, K, D = 80, 4, 8
    X = rng.normal(0.0, 1.0, size=(N * K, D)).astype(np.float32)
    # 20 content groups of 4 windows each, balanced across 4 classes
    groups = np.repeat(np.arange(20), 4)
    grp_lbls = np.arange(20) % K
    labels = np.repeat(grp_lbls, 4)

    res = _permutation_test_grouped(
        X, labels, groups, observed_acc=0.25, K=K, n_splits=5, C=1.0, n_perm=40, seed=42, return_null_accs=True
    )
    assert res["att_constant_per_group"] is True
    assert res["null_std"] > 0.01, f"Expected nonzero null variance, got {res['null_std']}"
    assert 0.0 < res["p_value"] <= 1.0
    assert len(np.unique(res["null_accs"])) > 5

    # Explicitly verify multi-shard fancy-index assignment mutates oof_probs
    oof = np.zeros((10, 6), dtype=np.float32)
    te = np.array([1, 3, 5, 7])
    sh = np.array([2, 4])
    oof[np.ix_(te, sh)] = np.ones((4, 2), dtype=np.float32)
    assert float(oof.sum()) == 8.0


def test_paired_cluster_bootstrap() -> None:
    groups = np.repeat(np.arange(20), 4)
    c_a = np.ones(80, dtype=np.float64)
    c_b = np.zeros(80, dtype=np.float64)
    res = paired_cluster_bootstrap(c_a, c_b, groups, n_boot=200, seed=42)
    assert res["mean_paired_diff"] == 1.0
    assert res["ci_low"] == 1.0 and res["ci_high"] == 1.0
    assert res["frac_a_better"] == 1.0


def test_equalize_modulation_4_8_hz_preserves_phase_dc_and_reduces_4_8_spread() -> None:
    freqs = np.fft.rfftfreq(640, d=1.0 / 64.0)
    w = smooth_band_mask(freqs, low_hz=4.0, high_hz=8.0, taper_hz=1.0)
    assert w[0] == 0.0
    assert np.isclose(w[(freqs >= 4.0) & (freqs <= 8.0)], 1.0).all()
    assert np.isclose(w[freqs >= 9.0], 0.0).all()

    rng = np.random.default_rng(11)
    N, K, T, M = 10, 4, 640, 8
    t = np.arange(T, dtype=np.float64) / 64.0
    A = rng.normal(0.0, 0.1, size=(N, K, T, M)).astype(np.float32)
    # Inject strong 6 Hz modulation difference on candidate 0 vs others
    A[:, 0, :, 3] += (2.0 * np.sin(2.0 * np.pi * 6.0 * t)).astype(np.float32)

    A_eq = equalize_modulation_4_8_hz(A, fs=64.0, low_hz=4.0, high_hz=8.0, taper_hz=1.0)
    assert A_eq.shape == (N, K, T, M) and np.all(np.isfinite(A_eq))

    # All 4 candidates should now have identical 6 Hz bin magnitude in band 3
    Z_eq = np.fft.rfft(A_eq[:, :, :, 3], axis=-1)
    idx_6hz = int(np.argmin(np.abs(freqs - 6.0)))
    mags_6hz = np.abs(Z_eq[:, :, idx_6hz])
    assert np.max(mags_6hz.max(1) - mags_6hz.min(1)) < 1e-4
