"""Stage 3 tests: causal 6D VQF orientation + causal HMM/EMA temporal attention filter."""

from __future__ import annotations

import numpy as np

from src.deployment.imu_streaming_preprocessor import (
    TOBII_SENSOR_TO_BODY,
    CausalVQF6D,
    StatefulCausalIMUPreprocessor,
    _q_to_R,
    _rotvec_to_q,
    _qmul,
)
from src.deployment.temporal_attention_filter import CausalTemporalAttentionFilter

FS = 120.0
G = 9.80665
EYE = np.eye(3)


def _synth_profile(dur=60.0, bias_dps=(0.5, -0.3, 0.2), seed=0, lin_acc_amp=2.0, noise=True):
    """Body-frame (z up) gyro/acc from a known trajectory with dynamic linear acceleration."""
    rng = np.random.default_rng(seed)
    n = int(dur * FS)
    t = np.arange(n) / FS
    # body angular velocity (deg/s): slow roll/pitch sway + yaw turns
    wb = np.stack(
        [
            15.0 * np.sin(2 * np.pi * 0.15 * t),
            12.0 * np.cos(2 * np.pi * 0.11 * t),
            25.0 * np.sin(2 * np.pi * 0.05 * t) ** 3,
        ],
        axis=1,
    )
    q = np.array([1.0, 0.0, 0.0, 0.0])
    up_true = np.zeros((n, 3))
    acc = np.zeros((n, 3))
    lin_w = np.stack(
        [
            lin_acc_amp * np.sin(2 * np.pi * 0.7 * t),
            lin_acc_amp * np.sin(2 * np.pi * 1.3 * t + 1.0),
            0.5 * lin_acc_amp * np.sin(2 * np.pi * 0.9 * t),
        ],
        axis=1,
    )
    for i in range(n):
        if i > 0:
            q = _qmul(q, _rotvec_to_q(np.radians(wb[i]) / FS))
            q /= np.linalg.norm(q)
        R = _q_to_R(q)
        up_true[i] = R.T @ np.array([0.0, 0.0, 1.0])
        acc[i] = R.T @ (lin_w[i] + np.array([0.0, 0.0, G]))
    gyro = wb + np.asarray(bias_dps)
    if noise:
        acc = acc + rng.normal(0, 0.05, acc.shape)
        gyro = gyro + rng.normal(0, 0.1, gyro.shape)
    return t, acc, gyro, up_true


def _run(vqf, t, acc, gyro):
    ups = np.zeros((len(t), 3))
    for i in range(len(t)):
        vqf.update(t[i], acc[i], gyro[i])
        ups[i] = vqf.up_in_body()
    return ups


def _angle_deg(a, b):
    c = np.clip(np.sum(a * b, axis=1), -1, 1)
    return np.degrees(np.arccos(c))


def test_vqf_inclination_error_dynamic_acceleration():
    t, acc, gyro, up_true = _synth_profile()
    vqf = CausalVQF6D(sensor_to_body=EYE)
    ups = _run(vqf, t, acc, gyro)
    err = _angle_deg(ups, up_true)
    settled = err[int(15 * FS):]
    assert np.all(np.isfinite(err))
    assert settled.max() < 1.5, f"max inclination err {settled.max():.3f} deg"


def test_vqf_online_bias_tracking():
    bias = np.array([0.5, -0.3, 0.2])
    n = int(60 * FS)
    t = np.arange(n) / FS
    acc = np.tile([0.0, 0.0, G], (n, 1))
    gyro = np.tile(bias, (n, 1)) + np.random.default_rng(1).normal(0, 0.1, (n, 3))
    # a 5 s head-turn burst in the middle must not corrupt the estimate
    gyro[int(25 * FS): int(30 * FS), 2] += 40.0
    vqf = CausalVQF6D(sensor_to_body=EYE)
    _run(vqf, t, acc, gyro)
    assert np.max(np.abs(vqf.bias_dps - bias)) < 0.1, vqf.bias_dps


def test_vqf_relative_yaw_short_horizon_only():
    n = int(30 * FS)
    t = np.arange(n) / FS
    acc = np.tile([0.0, 0.0, G], (n, 1))
    gyro = np.tile([0.0, 0.0, 10.0], (n, 1))
    vqf = CausalVQF6D(sensor_to_body=EYE, rest_min_sec=1e9)  # disable bias update
    _run(vqf, t, acc, gyro)
    assert abs(np.degrees(vqf.relative_yaw_rad(5.0)) - 50.0) < 1.0
    # horizon is clamped to 10 s: asking for 25 s still only reports ~100 deg
    assert abs(np.degrees(vqf.relative_yaw_rad(25.0)) - 100.0) < 1.5


def test_vqf_strict_causality_bit_exact():
    t, acc, gyro, _ = _synth_profile(dur=20.0)
    cut = int(8 * FS)
    a = CausalVQF6D(sensor_to_body=EYE)
    ua = _run(a, t, acc, gyro)
    acc2, gyro2 = acc.copy(), gyro.copy()
    rng = np.random.default_rng(5)
    acc2[cut + 1:] += rng.normal(0, 5.0, acc2[cut + 1:].shape)
    gyro2[cut + 1:] += rng.normal(0, 50.0, gyro2[cut + 1:].shape)
    b = CausalVQF6D(sensor_to_body=EYE)
    ub = _run(b, t, acc2, gyro2)
    assert np.max(np.abs(ua[: cut + 1] - ub[: cut + 1])) == 0.0
    assert np.max(np.abs(ua[cut + 5:] - ub[cut + 5:])) > 0.0  # perturbation does matter later


def test_preprocessor_vqf_causal_and_ring_outputs_unchanged():
    rng = np.random.default_rng(3)
    n = int(12 * 120.612)
    t = np.arange(n) / 120.612
    raw = np.column_stack([t, rng.normal(0, 0.2, n), G + rng.normal(0, 0.2, n), rng.normal(0, 0.2, n),
                           rng.normal(0, 1.0, (n, 3))])

    def run(mat, enable):
        p = StatefulCausalIMUPreprocessor(enable_vqf=enable)
        p.reset(anchor_unix=0.0, tobii_recording_start_unix=0.0)
        qs = []
        for i in range(0, len(mat), 12):
            p.push_raw_packet(mat[i: i + 12])
            if p.vqf is not None:
                qs.append(p.vqf.q.copy())
        p.advance_clock_to(10.0)
        return p, np.array(qs) if qs else None

    p_on, q_on = run(raw, True)
    p_off, _ = run(raw, False)
    assert np.array_equal(p_on.slow_ring.read_window_ending_at(p_on.slow_ring.total_written, 600),
                          p_off.slow_ring.read_window_ending_at(p_off.slow_ring.total_written, 600))
    raw2 = raw.copy()
    cut_pkt = 40  # packets of 12 rows
    raw2[cut_pkt * 12:, 1:] += rng.normal(0, 20.0, raw2[cut_pkt * 12:, 1:].shape)
    _, q2 = run(raw2, True)
    assert np.max(np.abs(q_on[:cut_pkt] - q2[:cut_pkt])) == 0.0
    assert TOBII_SENSOR_TO_BODY.shape == (3, 3)
    assert abs(np.linalg.det(TOBII_SENSOR_TO_BODY) - 1.0) < 1e-12


# ----------------------------- attention filter -----------------------------

def _sim_scores(rng, T, k, target_fn, snr=1.0, sigma=1.0):
    s = rng.normal(0, sigma, (T, k))
    for i in range(T):
        s[i, target_fn(i)] += snr
    return s


def test_hmm_birth_death_renormalization():
    f = CausalTemporalAttentionFilter(4, mode="hmm")
    rng = np.random.default_rng(0)
    act_seq = [
        [1, 1, 0, 0], [1, 1, 1, 0], [1, 1, 1, 1], [0, 1, 1, 1], [0, 0, 1, 0],
        [0, 0, 1, 1], [1, 0, 0, 1], [0, 0, 0, 0], [0, 1, 0, 0],
    ]
    for act in act_seq:
        act = np.array(act, dtype=bool)
        p = f.step(rng.normal(size=4), act)
        assert np.all(np.isfinite(p))
        if act.any():
            assert abs(p[act].sum() - 1.0) < 1e-12
            assert np.all(p[~act] == 0.0)
            assert np.all(p[act] > 0.0)
        else:
            assert p.sum() == 0.0
    # ema mode obeys the same invariants
    f = CausalTemporalAttentionFilter(4, mode="ema")
    for act in act_seq:
        act = np.array(act, dtype=bool)
        p = f.step(rng.normal(size=4), act)
        assert np.all(np.isfinite(p))
        if act.any():
            assert abs(p[act].sum() - 1.0) < 1e-12


def test_filter_strict_causality_bit_exact():
    rng = np.random.default_rng(2)
    s = rng.normal(size=(40, 3))
    for mode in ("ema", "hmm"):
        s2 = s.copy()
        s2[21:] += rng.normal(0, 10.0, s2[21:].shape)
        fa, fb = CausalTemporalAttentionFilter(3, mode=mode), CausalTemporalAttentionFilter(3, mode=mode)
        pa = np.array([fa.step(x) for x in s])
        pb = np.array([fb.step(x) for x in s2])
        assert np.max(np.abs(pa[:21] - pb[:21])) == 0.0


def _latency_and_false_switches(mode, seeds, onset=False):
    T, T_sw, k = 40, 10, 2
    lats, fs_rate = [], []
    for sd in seeds:
        rng = np.random.default_rng(sd)
        sc = _sim_scores(rng, T, k, lambda i: 0 if i < T_sw else 1, snr=1.5)
        f = CausalTemporalAttentionFilter(k, mode=mode, dt_sec=1.0, ema_tau_sec=4.0, beta=1.0,
                                          switch_hazard=0.02)
        dec = []
        for i in range(T):
            f.step(sc[i], onset=1.0 if (onset and i == T_sw) else 0.0)
            dec.append(f.decision())
        dec = np.array(dec)
        post = np.flatnonzero(dec[T_sw:] == 1)
        lats.append(post[0] if post.size else T - T_sw)
        # stationary trial: attention never switches
        sc0 = _sim_scores(rng, 300, k, lambda i: 0, snr=1.5)
        f0 = CausalTemporalAttentionFilter(k, mode=mode, dt_sec=1.0, ema_tau_sec=4.0, switch_hazard=0.02)
        d0 = np.array([(f0.step(x), f0.decision())[1] for x in sc0])
        fs_rate.append(float(np.mean(d0[10:] != 0)))
    return float(np.mean(lats)), float(np.mean(fs_rate))


def test_hmm_reduces_switch_latency_without_more_false_switches():
    seeds = range(60)
    lat_ema, fs_ema = _latency_and_false_switches("ema", seeds)
    lat_hmm, fs_hmm = _latency_and_false_switches("hmm", seeds)
    lat_on, fs_on = _latency_and_false_switches("hmm", seeds, onset=True)
    print(f"EMA lat={lat_ema:.2f}s fs={fs_ema:.4f} | HMM lat={lat_hmm:.2f}s fs={fs_hmm:.4f} | "
          f"HMM+onset lat={lat_on:.2f}s")
    assert lat_hmm < lat_ema
    assert fs_hmm <= fs_ema + 1e-12
    assert lat_on <= lat_hmm
