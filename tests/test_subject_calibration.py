"""Tests for strictly causal online & batch subject calibration (src/deployment/subject_calibration.py)."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from src.deployment.subject_calibration import (
    CausalSubjectCalibrator,
    causal_whiten_batch_64hz,
)


def test_strict_causality_chunked_and_sample_streaming() -> None:
    rng = np.random.default_rng(42)
    T = 320
    eeg = rng.normal(loc=1.5, scale=2.0, size=(T, 6)).astype(np.float32)

    # 1. Chunk-level causality (chunk_len=32, T0 = 160 = 5 chunks)
    T0 = 160
    eeg_pert = eeg.copy()
    eeg_pert[T0:] += 50.0 * rng.normal(size=(T - T0, 6)).astype(np.float32)

    cal1 = CausalSubjectCalibrator(ema_alpha=0.08, warmup_samples=128, ridge_eps=1e-2)
    cal2 = CausalSubjectCalibrator(ema_alpha=0.08, warmup_samples=128, ridge_eps=1e-2)
    out1 = cal1.calibrate_trial_causal(eeg, chunk_len=32)
    out2 = cal2.calibrate_trial_causal(eeg_pert, chunk_len=32)
    assert float(np.max(np.abs(out1[:T0] - out2[:T0]))) == 0.0
    assert float(np.max(np.abs(out1[T0:] - out2[T0:]))) > 1.0

    # 2. Sample-by-sample streaming causality (arbitrary T0 = 173)
    T0_s = 173
    eeg_pert_s = eeg.copy()
    eeg_pert_s[T0_s + 1 :] *= -20.0
    cal_s1 = CausalSubjectCalibrator(ema_alpha=0.08, warmup_samples=128, ridge_eps=1e-2)
    cal_s2 = CausalSubjectCalibrator(ema_alpha=0.08, warmup_samples=128, ridge_eps=1e-2)
    stream1 = np.concatenate([cal_s1.whiten_eeg_chunk(eeg[t : t + 1]) for t in range(T)], axis=0)
    stream2 = np.concatenate([cal_s2.whiten_eeg_chunk(eeg_pert_s[t : t + 1]) for t in range(T)], axis=0)
    assert float(np.max(np.abs(stream1[: T0_s + 1] - stream2[: T0_s + 1]))) == 0.0

    # 3. Batch causality + zero cross-trial leakage
    N = 4
    batch = rng.normal(size=(N, T, 6)).astype(np.float32)
    batch_pert = batch.copy()
    batch_pert[:, T0:, :] += 100.0
    batch_pert[2, :T0, :] *= 30.0  # Perturb trial 2 before T0 too

    b_out1 = causal_whiten_batch_64hz(batch, chunk_len=32, ema_alpha=0.08, ridge_eps=1e-2, warmup_chunks=4)
    b_out2 = causal_whiten_batch_64hz(batch_pert, chunk_len=32, ema_alpha=0.08, ridge_eps=1e-2, warmup_chunks=4)

    # Trials 0, 1, 3 are exact 0.0 diff up to T0 (zero future AND zero cross-trial leakage)
    for idx in (0, 1, 3):
        assert float(np.max(np.abs(b_out1[idx, :T0, :] - b_out2[idx, :T0, :]))) == 0.0


@pytest.mark.parametrize("T,chunk_len,warmup_chunks", [(640, 32, 4), (655, 32, 4), (300, 16, 3), (128, 32, 0)])
def test_streaming_vs_batch_numerical_equivalence(T: int, chunk_len: int, warmup_chunks: int) -> None:
    rng = np.random.default_rng(123 + T + chunk_len)
    N = 5
    mix = rng.normal(size=(6, 6))
    raw = rng.normal(size=(N, T, 6))
    eeg_btc = (raw @ mix.T + rng.normal(size=(N, 1, 6))).astype(np.float32)

    ema_alpha = 0.08
    ridge_eps = 1e-2
    warmup_samples = warmup_chunks * chunk_len

    # 1. Batch helper (NumPy)
    out_batch = causal_whiten_batch_64hz(
        eeg_btc,
        chunk_len=chunk_len,
        ema_alpha=ema_alpha,
        ridge_eps=ridge_eps,
        warmup_chunks=warmup_chunks,
    )
    assert out_batch.shape == eeg_btc.shape
    assert out_batch.dtype == np.float32
    assert np.all(np.isfinite(out_batch))

    # 2. Batch helper (PyTorch Tensor)
    out_batch_pt = causal_whiten_batch_64hz(
        torch.from_numpy(eeg_btc),
        chunk_len=chunk_len,
        ema_alpha=ema_alpha,
        ridge_eps=ridge_eps,
        warmup_chunks=warmup_chunks,
    )
    assert isinstance(out_batch_pt, torch.Tensor)
    assert float(np.max(np.abs(out_batch - out_batch_pt.numpy()))) < 1e-5

    # 3. Calibrator calibrate_trial_causal (3D and 2D) & manual chunk-by-chunk whiten_eeg_chunk
    cal = CausalSubjectCalibrator(
        ema_alpha=ema_alpha,
        warmup_samples=warmup_samples,
        ridge_eps=ridge_eps,
    )
    out_cal_3d = cal.calibrate_trial_causal(eeg_btc, chunk_len=chunk_len)
    assert float(np.max(np.abs(out_batch - out_cal_3d))) < 1e-5

    for b in range(N):
        out_cal_2d = cal.calibrate_trial_causal(eeg_btc[b], chunk_len=chunk_len)
        assert float(np.max(np.abs(out_batch[b] - out_cal_2d))) < 1e-5

        cal_stream = CausalSubjectCalibrator(
            ema_alpha=ema_alpha,
            warmup_samples=warmup_samples,
            ridge_eps=ridge_eps,
        )
        chunks = [
            cal_stream.whiten_eeg_chunk(eeg_btc[b, s : s + chunk_len])
            for s in range(0, T, chunk_len)
        ]
        out_stream = np.concatenate(chunks, axis=0)
        assert float(np.max(np.abs(out_stream - out_cal_2d))) < 1e-5
        assert float(np.max(np.abs(out_stream - out_batch[b]))) < 1e-5


def test_zero_eeg_neutrality() -> None:
    rng = np.random.default_rng(77)

    # 1. All-zero trial & batch
    z_tc = np.zeros((256, 6), dtype=np.float32)
    z_btc = np.zeros((3, 256, 6), dtype=np.float32)

    cal = CausalSubjectCalibrator()
    out_z_tc = cal.calibrate_trial_causal(z_tc, chunk_len=32)
    assert np.array_equal(out_z_tc, np.zeros_like(z_tc))
    assert cal.n_eeg_samples == 0
    np.testing.assert_array_equal(cal.mu, np.zeros(6))
    np.testing.assert_array_equal(cal.cov, np.eye(6))

    out_z_btc = causal_whiten_batch_64hz(z_btc, chunk_len=32)
    assert np.array_equal(out_z_btc, np.zeros_like(z_btc))

    # 2. Zero dropout chunk after non-zero chunks keeps exact zeros and preserves stats
    x1 = rng.normal(loc=2.0, scale=1.5, size=(64, 6)).astype(np.float32)
    _ = cal.whiten_eeg_chunk(x1[:32])
    _ = cal.whiten_eeg_chunk(x1[32:])
    mu_before = cal.mu.copy()
    cov_before = cal.cov.copy()
    n_before = cal.n_eeg_samples

    out_drop = cal.whiten_eeg_chunk(np.zeros((32, 6), dtype=np.float32))
    assert np.array_equal(out_drop, np.zeros((32, 6), dtype=np.float32))
    np.testing.assert_array_equal(cal.mu, mu_before)
    np.testing.assert_array_equal(cal.cov, cov_before)
    assert cal.n_eeg_samples == n_before

    # 3. Leading zero-padded chunks + mixed chunk row-level zero neutrality
    eeg_mixed = np.zeros((3, 192, 6), dtype=np.float32)
    eeg_mixed[0, 64:, :] = rng.normal(size=(128, 6)).astype(np.float32)
    eeg_mixed[1, 32:48, :] = rng.normal(size=(16, 6)).astype(np.float32)  # half-zero chunk
    # trial 2 remains all zeros
    out_mixed = causal_whiten_batch_64hz(eeg_mixed, chunk_len=32)
    assert np.all(out_mixed[0, :64, :] == 0.0)
    assert np.all(out_mixed[1, :32, :] == 0.0)
    assert np.all(out_mixed[1, 48:, :] == 0.0)
    assert np.all(out_mixed[2] == 0.0)


def test_cross_subject_covariance_normalization() -> None:
    rng = np.random.default_rng(2026)
    T = 1920  # 30 s @ 64 Hz

    # Subject A: large scale, positively correlated channels, positive DC offset
    M_a = np.array(
        [
            [3.5, 1.2, 0.8, 0.3, 0.1, 0.0],
            [1.2, 3.0, 1.0, 0.4, 0.2, 0.1],
            [0.8, 1.0, 2.8, 0.5, 0.3, 0.2],
            [0.3, 0.4, 0.5, 2.5, 0.9, 0.5],
            [0.1, 0.2, 0.3, 0.9, 3.2, 1.1],
            [0.0, 0.1, 0.2, 0.5, 1.1, 2.7],
        ],
        dtype=np.float64,
    )
    offset_a = np.array([3.0, -2.5, 1.8, -1.2, 2.0, -3.0], dtype=np.float64)

    # Subject B: smaller scale, anti-correlated pairs, different DC offset
    M_b = np.array(
        [
            [0.6, -0.3, 0.2, 0.0, 0.1, -0.1],
            [-0.3, 0.8, -0.2, 0.2, 0.0, 0.1],
            [0.2, -0.2, 0.7, -0.25, 0.15, 0.0],
            [0.0, 0.2, -0.25, 0.9, -0.3, 0.2],
            [0.1, 0.0, 0.15, -0.3, 0.65, -0.2],
            [-0.1, 0.1, 0.0, 0.2, -0.2, 0.75],
        ],
        dtype=np.float64,
    )
    offset_b = np.array([-4.0, 3.5, -2.0, 2.5, -1.5, 1.0], dtype=np.float64)

    z_a = rng.normal(size=(T, 6))
    z_b = rng.normal(size=(T, 6))
    x_a = (z_a @ M_a.T + offset_a).astype(np.float32)
    x_b = (z_b @ M_b.T + offset_b).astype(np.float32)

    cal_a = CausalSubjectCalibrator(ema_alpha=0.08, warmup_samples=128, ridge_eps=1e-2)
    cal_b = CausalSubjectCalibrator(ema_alpha=0.08, warmup_samples=128, ridge_eps=1e-2)

    # Verify SPD invariant on every chunk during streaming
    y_a_chunks = []
    y_b_chunks = []
    for s in range(0, T, 32):
        y_a_chunks.append(cal_a.whiten_eeg_chunk(x_a[s : s + 32]))
        y_b_chunks.append(cal_b.whiten_eeg_chunk(x_b[s : s + 32]))
        np.testing.assert_allclose(cal_a.cov, cal_a.cov.T, atol=1e-10)
        np.testing.assert_allclose(cal_b.cov, cal_b.cov.T, atol=1e-10)
        assert float(np.min(np.linalg.eigvalsh(cal_a.cov))) > 0.0
        assert float(np.min(np.linalg.eigvalsh(cal_b.cov))) > 0.0

    y_a = np.concatenate(y_a_chunks, axis=0)
    y_b = np.concatenate(y_b_chunks, axis=0)

    # Evaluate post-warmup region (t >= 320, after 5 seconds)
    tail = slice(320, T)
    assert float(np.max(np.abs(np.mean(y_a[tail], axis=0)))) < 0.25
    assert float(np.max(np.abs(np.mean(y_b[tail], axis=0)))) < 0.25

    cov_raw_a = np.cov(x_a[tail].T)
    cov_raw_b = np.cov(x_b[tail].T)
    cov_cal_a = np.cov(y_a[tail].T)
    cov_cal_b = np.cov(y_b[tail].T)

    eye = np.eye(6)
    err_raw_a = float(np.linalg.norm(cov_raw_a - eye, ord="fro"))
    err_raw_b = float(np.linalg.norm(cov_raw_b - eye, ord="fro"))
    err_cal_a = float(np.linalg.norm(cov_cal_a - eye, ord="fro"))
    err_cal_b = float(np.linalg.norm(cov_cal_b - eye, ord="fro"))

    assert err_cal_a < 0.2 * err_raw_a
    assert err_cal_b < 0.5 * err_raw_b
    assert err_cal_a < 1.2
    assert err_cal_b < 1.2

    cross_diff_raw = float(np.linalg.norm(cov_raw_a - cov_raw_b, ord="fro"))
    cross_diff_cal = float(np.linalg.norm(cov_cal_a - cov_cal_b, ord="fro"))
    assert cross_diff_cal < 0.1 * cross_diff_raw


def test_gaze_and_gyro_bias_tracking_and_reset() -> None:
    cal = CausalSubjectCalibrator(
        gaze_ema_alpha=0.2,
        gaze_motion_thresh_dps=5.0,
        gyro_ema_alpha=0.2,
    )

    # Low-motion valid gaze updates bias
    for _ in range(25):
        cal.update_gaze_bias(az=3.5, el=-2.0, valid=True, motion_dps=1.2)
    np.testing.assert_allclose(cal.gaze_bias, [3.5, -2.0], atol=1e-3)

    # High motion and invalid gaze are ignored
    bias_before = cal.gaze_bias.copy()
    cal.update_gaze_bias(az=40.0, el=30.0, valid=True, motion_dps=25.0)
    cal.update_gaze_bias(az=40.0, el=30.0, valid=False, motion_dps=0.5)
    np.testing.assert_allclose(cal.gaze_bias, bias_before, atol=1e-12)

    # Array gaze update with mixed validity/motion
    az_arr = np.array([3.5, 50.0, 3.5, -90.0])
    el_arr = np.array([-2.0, 50.0, -2.0, 90.0])
    val_arr = np.array([True, True, True, False])
    mot_arr = np.array([1.0, 20.0, 2.0, 0.5])
    cal.update_gaze_bias(az_arr, el_arr, val_arr, mot_arr)
    np.testing.assert_allclose(cal.gaze_bias, [3.5, -2.0], atol=1e-3)

    # center_gaze works for scalars, numpy arrays, and torch tensors
    az_c, el_c = cal.center_gaze(13.5, 3.0)
    assert abs(az_c - 10.0) < 1e-3
    assert abs(el_c - 5.0) < 1e-3

    az_np, el_np = cal.center_gaze(np.array([3.5, 8.5]), np.array([-2.0, 0.0]))
    np.testing.assert_allclose(az_np, [0.0, 5.0], atol=1e-3)
    np.testing.assert_allclose(el_np, [0.0, 2.0], atol=1e-3)

    az_pt, el_pt = cal.center_gaze(torch.tensor([3.5]), torch.tensor([-2.0]))
    assert isinstance(az_pt, torch.Tensor) and isinstance(el_pt, torch.Tensor)
    assert float(az_pt.abs().max()) < 1e-3 and float(el_pt.abs().max()) < 1e-3

    # Gyro bias updates only when stationary
    true_gyro_bias = np.array([0.4, -0.7, 0.25], dtype=np.float64)
    for _ in range(25):
        cal.update_gyro_bias(true_gyro_bias, is_stationary=True)
    np.testing.assert_allclose(cal.gyro_bias, true_gyro_bias, atol=1e-3)

    # Non-stationary movement is ignored
    cal.update_gyro_bias(np.array([120.0, -80.0, 60.0]), is_stationary=False)
    np.testing.assert_allclose(cal.gyro_bias, true_gyro_bias, atol=1e-3)

    # Chunked gyro with boolean mask
    gyro_chunk = np.array([[0.4, -0.7, 0.25], [90.0, 90.0, 90.0]], dtype=np.float32)
    cal.update_gyro_bias(gyro_chunk, is_stationary=np.array([True, False]))
    np.testing.assert_allclose(cal.gyro_bias, true_gyro_bias, atol=1e-3)
    np.testing.assert_allclose(cal.center_gyro(true_gyro_bias), np.zeros(3), atol=1e-3)

    # reset() clears everything
    cal.whiten_eeg_chunk(np.ones((32, 6), dtype=np.float32) * 3.0)
    assert cal.n_eeg_samples == 32
    cal.reset()
    assert cal.n_eeg_samples == 0
    np.testing.assert_array_equal(cal.mu, np.zeros(6))
    np.testing.assert_array_equal(cal.cov, np.eye(6))
    np.testing.assert_array_equal(cal.gaze_bias, np.zeros(2))
    np.testing.assert_array_equal(cal.gyro_bias, np.zeros(3))


def test_empty_nonfinite_and_invalid_inputs() -> None:
    cal = CausalSubjectCalibrator()
    empty_2d = cal.whiten_eeg_chunk(np.zeros((0, 6), dtype=np.float32))
    assert empty_2d.shape == (0, 6)

    empty_batch = causal_whiten_batch_64hz(np.zeros((0, 64, 6), dtype=np.float32))
    assert empty_batch.shape == (0, 64, 6)

    # Non-finite values are sanitized cleanly without NaN propagation
    x_bad = np.ones((32, 6), dtype=np.float32)
    x_bad[0, 0] = np.nan
    x_bad[1, 2] = np.inf
    out_bad = cal.whiten_eeg_chunk(x_bad)
    assert np.all(np.isfinite(out_bad))

    with pytest.raises(ValueError):
        cal.whiten_eeg_chunk(np.zeros((32, 4), dtype=np.float32))
    with pytest.raises(ValueError):
        cal.calibrate_trial_causal(np.zeros((32,), dtype=np.float32))
    with pytest.raises(ValueError):
        causal_whiten_batch_64hz(np.zeros((32, 6), dtype=np.float32))
    with pytest.raises(ValueError):
        CausalSubjectCalibrator(ema_alpha=0.0)
    with pytest.raises(ValueError):
        CausalSubjectCalibrator(ridge_eps=-1.0)
