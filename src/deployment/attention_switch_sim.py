"""Strictly causal Dynamic Attention Switch simulator and evaluator for 2-speaker real-time AAD."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from src.deployment.audio_controller import compute_si_sdr_db

_DEFAULT_SWITCH_AZ_DEG = (-45.0, 45.0)


def _az_to_dir(az_deg: float) -> np.ndarray:
    r = math.radians(float(az_deg))
    return np.array([math.sin(r), 0.0, math.cos(r)], dtype=np.float64)


def _enforce_strictly_monotonic(
    times: np.ndarray,
    *arrays: np.ndarray,
) -> tuple[np.ndarray, ...]:
    """Filter out any non-increasing timestamps so `times` is strictly increasing."""
    if times.size == 0:
        return (times, *arrays)
    keep = np.empty(times.shape[0], dtype=bool)
    keep[0] = True
    prev = float(times[0])
    for idx in range(1, times.shape[0]):
        cur = float(times[idx])
        if cur > prev:
            keep[idx] = True
            prev = cur
        else:
            keep[idx] = False
    return (times[keep], *(arr[keep] for arr in arrays))


def _splice_timed_streams(
    t_a: np.ndarray,
    arrays_a: tuple[np.ndarray, ...],
    t_b: np.ndarray,
    arrays_b: tuple[np.ndarray, ...],
    *,
    t_switch_sec: float,
    total_sec: float,
) -> tuple[np.ndarray, ...]:
    """Splice `[0, t_switch_sec)` from A and `[0, total_sec - t_switch_sec)` from B."""
    t_a_f = np.asarray(t_a, dtype=np.float64)
    t_b_f = np.asarray(t_b, dtype=np.float64)
    rem_sec = float(total_sec) - float(t_switch_sec)

    mask_a = (t_a_f >= 0.0) & (t_a_f < float(t_switch_sec))
    mask_b = (t_b_f >= 0.0) & (t_b_f < rem_sec)

    t_cat = np.concatenate([t_a_f[mask_a], t_b_f[mask_b] + float(t_switch_sec)], axis=0)
    arrays_cat = tuple(
        np.concatenate([np.asarray(arr_a)[mask_a], np.asarray(arr_b)[mask_b]], axis=0)
        for arr_a, arr_b in zip(arrays_a, arrays_b)
    )
    return _enforce_strictly_monotonic(t_cat, *arrays_cat)


def build_spliced_switch_trial(
    trial_a: dict[str, Any],
    trial_b: dict[str, Any],
    t_switch_sec: float = 15.0,
    crossfade_ms: float = 50.0,
) -> dict[str, Any]:
    """Splice two trials into a continuous 30 s attention-switch trial.

    Takes `[0, t_switch_sec)` from `trial_a` (attending speaker 0) and
    `[0, 30.0 - t_switch_sec)` from `trial_b` (attending speaker 1), returning
    a dict compatible with `scripts/71_realtime_neural_aad_e2e.py:run_realtime_neural_aad_e2e`.
    `gaze_t` and `imu_t` are shifted and filtered to remain strictly monotonic across
    the splice, and `aud_16khz` uses a smooth cosine crossfade of `crossfade_ms`.
    """
    total_sec = 30.0
    t_sw = float(t_switch_sec)
    if not (0.0 < t_sw < total_sec):
        raise ValueError(f"t_switch_sec must be in (0, {total_sec}), got {t_switch_sec}")
    if float(crossfade_ms) < 0.0:
        raise ValueError(f"crossfade_ms must be >= 0, got {crossfade_ms}")

    rem_sec = total_sec - t_sw

    # 1. EEG (500 Hz)
    n_eeg_a = int(round(t_sw * 500.0))
    n_eeg_b = int(round(rem_sec * 500.0))
    eeg_a = np.asarray(trial_a["eeg_500hz"], dtype=np.float32)
    eeg_b = np.asarray(trial_b["eeg_500hz"], dtype=np.float32)
    if eeg_a.shape[0] < n_eeg_a or eeg_b.shape[0] < n_eeg_b:
        raise ValueError(
            f"Insufficient EEG length: need ({n_eeg_a}, {n_eeg_b}), "
            f"got ({eeg_a.shape[0]}, {eeg_b.shape[0]})"
        )
    eeg_500hz = np.concatenate([eeg_a[:n_eeg_a], eeg_b[:n_eeg_b]], axis=0)

    # 2. Audio (16 kHz) with smooth cosine crossfade at the splice
    sr_aud = 16000
    n_aud_a = int(round(t_sw * sr_aud))
    n_aud_b = int(round(rem_sec * sr_aud))
    aud_a = np.asarray(trial_a["aud_16khz"], dtype=np.float64)
    aud_b = np.asarray(trial_b["aud_16khz"], dtype=np.float64)
    n_ch = min(aud_a.shape[0], aud_b.shape[0])
    if aud_a.shape[1] < n_aud_a or aud_b.shape[1] < n_aud_b:
        raise ValueError(
            f"Insufficient audio length: need ({n_aud_a}, {n_aud_b}), "
            f"got ({aud_a.shape[1]}, {aud_b.shape[1]})"
        )

    aud_out = np.concatenate([aud_a[:n_ch, :n_aud_a], aud_b[:n_ch, :n_aud_b]], axis=1)
    n_cf = min(int(round((float(crossfade_ms) / 1000.0) * sr_aud)), n_aud_a, n_aud_b)
    if n_cf > 0:
        w = 0.5 * (1.0 - np.cos(np.linspace(0.0, math.pi, n_cf, dtype=np.float64)))
        if aud_a.shape[1] >= n_aud_a + n_cf:
            aud_out[:, n_aud_a : n_aud_a + n_cf] = (
                (1.0 - w)[None, :] * aud_a[:n_ch, n_aud_a : n_aud_a + n_cf]
                + w[None, :] * aud_b[:n_ch, :n_cf]
            )
        else:
            aud_out[:, n_aud_a - n_cf : n_aud_a] *= (1.0 - w)[None, :]
            aud_out[:, n_aud_a : n_aud_a + n_cf] *= w[None, :]

    # 3. Gaze (~50 Hz) & IMU (~64 Hz)
    gaze_t, gaze_xyz, gaze_valid = _splice_timed_streams(
        trial_a["gaze_t"],
        (
            np.asarray(trial_a["gaze_xyz"], dtype=np.float32),
            np.asarray(trial_a["gaze_valid"], dtype=bool),
        ),
        trial_b["gaze_t"],
        (
            np.asarray(trial_b["gaze_xyz"], dtype=np.float32),
            np.asarray(trial_b["gaze_valid"], dtype=bool),
        ),
        t_switch_sec=t_sw,
        total_sec=total_sec,
    )

    imu_t, imu_acc, imu_gyro = _splice_timed_streams(
        trial_a["imu_t"],
        (
            np.asarray(trial_a["imu_acc"], dtype=np.float32),
            np.asarray(trial_a["imu_gyro"], dtype=np.float32),
        ),
        trial_b["imu_t"],
        (
            np.asarray(trial_b["imu_acc"], dtype=np.float32),
            np.asarray(trial_b["imu_gyro"], dtype=np.float32),
        ),
        t_switch_sec=t_sw,
        total_sec=total_sec,
    )

    return {
        "eeg_500hz": eeg_500hz,
        "aud_16khz": aud_out,
        "gaze_t": gaze_t,
        "gaze_xyz": gaze_xyz,
        "gaze_valid": gaze_valid,
        "imu_t": imu_t,
        "imu_acc": imu_acc,
        "imu_gyro": imu_gyro,
        "target_idx": 0,
        "post_switch_target_idx": 1,
        "switch_t_ms": float(t_sw * 1000.0),
    }


def make_synthetic_switch_trial(
    duration_sec: float = 30.0,
    t_switch_sec: float = 15.0,
    seed: int = 42,
) -> dict[str, Any]:
    """Create a deterministic synthetic 2-speaker attention-switch trial.

    Follows `scripts/67_dynamic_aad_raw_realtime_e2e.py:_make_synthetic_raw_trial`
    conventions: `[0, t_switch_sec)` tracks speaker 0 (-45 deg) and
    `[t_switch_sec, duration_sec)` performs a smooth saccade/head-turn to
    speaker 1 (+45 deg) and tracks speaker 1.
    """
    dur = float(duration_sec)
    t_sw = float(t_switch_sec)
    if not (0.0 < t_sw < dur):
        raise ValueError(f"t_switch_sec must be in (0, {dur}), got {t_switch_sec}")

    rng = np.random.default_rng(seed)
    n_eeg = int(round(dur * 500.0))
    n_aud = int(round(dur * 16000.0))
    n_gaze = int(round(dur * 50.0))
    n_imu = int(round(dur * 64.0))

    eeg_500 = (15.0 * rng.standard_normal((n_eeg, 6))).astype(np.float32)

    t_aud = np.arange(n_aud, dtype=np.float64) / 16000.0
    aud_16k = np.stack(
        [
            0.2 * np.sin(2.0 * math.pi * (170.0 + 65.0 * k) * t_aud)
            + 0.02 * rng.standard_normal(n_aud)
            for k in range(2)
        ],
        axis=0,
    )

    az0, az1 = _DEFAULT_SWITCH_AZ_DEG
    turn_dur_sec = min(0.6, max(0.1, dur - t_sw))

    gaze_t = (np.arange(n_gaze, dtype=np.float64) + 0.5) / 50.0
    u_gaze = np.clip((gaze_t - t_sw) / turn_dur_sec, 0.0, 1.0)
    alpha_gaze = 0.5 * (1.0 - np.cos(math.pi * u_gaze))
    az_gaze_rad = np.radians(az0 + (az1 - az0) * alpha_gaze)
    gaze_dir = np.stack(
        [np.sin(az_gaze_rad), np.zeros_like(az_gaze_rad), np.cos(az_gaze_rad)],
        axis=1,
    ).astype(np.float32)
    gaze_xyz = gaze_dir + 0.02 * rng.standard_normal((n_gaze, 3)).astype(np.float32)
    gaze_valid = np.ones(n_gaze, dtype=bool)

    imu_t = (np.arange(n_imu, dtype=np.float64) + 0.5) / 64.0
    imu_acc = np.tile(np.array([0.0, 9.81, 0.0], dtype=np.float32), (n_imu, 1))
    imu_gyro = np.zeros((n_imu, 3), dtype=np.float32)
    in_turn = (imu_t >= t_sw) & (imu_t <= t_sw + turn_dur_sec)
    u_imu = np.clip((imu_t[in_turn] - t_sw) / turn_dur_sec, 0.0, 1.0)
    d_az_rad_dt = (
        math.radians(az1 - az0) * 0.5 * (math.pi / turn_dur_sec) * np.sin(math.pi * u_imu)
    )
    imu_gyro[in_turn, 1] = d_az_rad_dt.astype(np.float32)

    return {
        "eeg_500hz": eeg_500,
        "aud_16khz": aud_16k,
        "gaze_t": gaze_t,
        "gaze_xyz": gaze_xyz,
        "gaze_valid": gaze_valid,
        "imu_t": imu_t,
        "imu_acc": imu_acc,
        "imu_gyro": imu_gyro,
        "target_idx": 0,
        "post_switch_target_idx": 1,
        "switch_t_ms": float(t_sw * 1000.0),
        "azimuths_deg": [float(az0), float(az1)],
    }


def _extract_hop_t_ms(ev: dict[str, Any]) -> float:
    if "t_ms" in ev:
        return float(ev["t_ms"])
    if "t_sec" in ev:
        return float(ev["t_sec"]) * 1000.0
    raise KeyError("Hop event dict must contain 't_ms' or 't_sec'.")


def _extract_chosen_speaker(ev: dict[str, Any]) -> str | None:
    if "chosen_speaker" in ev:
        return ev["chosen_speaker"]
    return ev.get("chosen_spk")


def _extract_sep_gain_db(ev: dict[str, Any], speaker_key: str = "sep_1") -> float:
    gains_db = ev.get("gains_db")
    if isinstance(gains_db, dict) and speaker_key in gains_db:
        return float(gains_db[speaker_key])
    gains_lin = ev.get("target_gains_lin")
    if isinstance(gains_lin, dict) and speaker_key in gains_lin:
        return 20.0 * float(math.log10(max(float(gains_lin[speaker_key]), 1e-6)))
    flat_key = f"{speaker_key}_gain_db"
    if flat_key in ev:
        return float(ev[flat_key])
    return float("nan")


def _lag_aligned_si_sdr_db(est: np.ndarray, ref: np.ndarray, max_lag: int = 12000) -> float:
    """SI-SDR after compensating causal output delay d in [0, max_lag] samples."""
    e = np.asarray(est, dtype=np.float64)
    r = np.asarray(ref, dtype=np.float64)
    n = min(len(e), len(r))
    if n <= 2 * 512:
        return compute_si_sdr_db(e[:n], r[:n])
    from scipy.signal import fftconvolve

    lag_lim = int(min(max_lag, n // 4))
    if lag_lim <= 0:
        return compute_si_sdr_db(e[:n], r[:n])
    s_len = int(min(n - lag_lim, 128000))
    r_sl = r[:s_len] - np.mean(r[:s_len])
    e_sl = e[: s_len + lag_lim] - np.mean(e[: s_len + lag_lim])
    xc = fftconvolve(e_sl, r_sl[::-1], mode="valid")
    xc_win = np.abs(xc[: lag_lim + 1])
    best_lag = 0 if xc_win[0] >= 0.999999 * float(np.max(xc_win)) else int(np.argmax(xc_win))
    return compute_si_sdr_db(e[best_lag:n], r[: n - best_lag])


def infer_pre_post_target_speakers(
    sep_streams: np.ndarray,
    tgt0_audio: np.ndarray,
    tgt1_audio: np.ndarray,
    t_switch_ms: float,
    sr_hz: int = 16000,
) -> tuple[str, str]:
    """Identify which separated slot (`sep_k`) holds `tgt0` pre-switch and `tgt1` post-switch."""
    sep = np.asarray(sep_streams, dtype=np.float64)
    if sep.ndim != 2 or sep.shape[0] < 2:
        return "sep_0", "sep_1"
    tgt0 = np.asarray(tgt0_audio, dtype=np.float64)
    tgt1 = np.asarray(tgt1_audio, dtype=np.float64)
    n_common = min(sep.shape[1], tgt0.shape[0], tgt1.shape[0])
    sw_idx = max(0, min(n_common, int(round((float(t_switch_ms) / 1000.0) * float(sr_hz)))))

    n_src = sep.shape[0]
    pre_idx = 0
    if sw_idx >= 2:
        pre_sdrs = [_lag_aligned_si_sdr_db(sep[k, :sw_idx], tgt0[:sw_idx]) for k in range(n_src)]
        pre_idx = int(np.argmax(pre_sdrs))

    post_idx = 1 if n_src > 1 else 0
    if n_common - sw_idx >= 2:
        post_sdrs = [
            _lag_aligned_si_sdr_db(sep[k, sw_idx:n_common], tgt1[sw_idx:n_common])
            for k in range(n_src)
        ]
        post_idx = int(np.argmax(post_sdrs))

    return f"sep_{pre_idx}", f"sep_{post_idx}"


def compute_switch_metrics(
    hop_events: list[dict[str, Any]],
    raw_audio: np.ndarray,
    enh_audio: np.ndarray,
    tgt0_audio: np.ndarray,
    tgt1_audio: np.ndarray,
    t_switch_ms: float,
    sr_hz: int = 16000,
    pre_target_speaker: str = "sep_0",
    post_target_speaker: str = "sep_1",
) -> dict[str, float]:
    """Evaluate causal attention-switch accuracy, latency, and pre/post SI-SDR gain."""
    t_sw_ms = float(t_switch_ms)
    sorted_hops = sorted(hop_events, key=_extract_hop_t_ms)
    slot_switched = str(pre_target_speaker) != str(post_target_speaker)

    pre_hits: list[bool] = []
    post_hits: list[bool] = []
    consec_post = 0
    first_post_t_ms: float | None = None
    switch_detect_latency_ms = float("nan")
    switch_reboost_latency_ms = float("nan")

    for ev in sorted_hops:
        t_ms = _extract_hop_t_ms(ev)
        chosen = _extract_chosen_speaker(ev)
        if t_ms < t_sw_ms:
            pre_hits.append(chosen == pre_target_speaker)
            continue

        post_hits.append(chosen == post_target_speaker)

        if slot_switched and math.isnan(switch_detect_latency_ms):
            if chosen == post_target_speaker:
                if consec_post == 0:
                    first_post_t_ms = t_ms
                consec_post += 1
                if consec_post >= 2 and first_post_t_ms is not None:
                    switch_detect_latency_ms = float(first_post_t_ms - t_sw_ms)
            else:
                consec_post = 0
                first_post_t_ms = None

        if slot_switched and math.isnan(switch_reboost_latency_ms):
            g_post_db = _extract_sep_gain_db(ev, post_target_speaker)
            if not math.isnan(g_post_db) and g_post_db >= 1.0:
                switch_reboost_latency_ms = float(t_ms - t_sw_ms)

    pre_switch_hop_acc = float(np.mean(pre_hits)) if pre_hits else float("nan")
    post_switch_hop_acc = float(np.mean(post_hits)) if post_hits else float("nan")

    raw = np.asarray(raw_audio, dtype=np.float64)
    enh = np.asarray(enh_audio, dtype=np.float64)
    tgt0 = np.asarray(tgt0_audio, dtype=np.float64)
    tgt1 = np.asarray(tgt1_audio, dtype=np.float64)

    n_common = min(raw.shape[0], enh.shape[0], tgt0.shape[0], tgt1.shape[0])
    sw_idx = max(0, min(n_common, int(round((t_sw_ms / 1000.0) * float(sr_hz)))))

    if sw_idx >= 2:
        pre_switch_si_sdr_gain_db = float(
            _lag_aligned_si_sdr_db(enh[:sw_idx], tgt0[:sw_idx])
            - _lag_aligned_si_sdr_db(raw[:sw_idx], tgt0[:sw_idx])
        )
    else:
        pre_switch_si_sdr_gain_db = float("nan")

    if n_common - sw_idx >= 2:
        post_switch_si_sdr_gain_db = float(
            _lag_aligned_si_sdr_db(enh[sw_idx:n_common], tgt1[sw_idx:n_common])
            - _lag_aligned_si_sdr_db(raw[sw_idx:n_common], tgt1[sw_idx:n_common])
        )
    else:
        post_switch_si_sdr_gain_db = float("nan")

    return {
        "pre_switch_hop_acc": pre_switch_hop_acc,
        "post_switch_hop_acc": post_switch_hop_acc,
        "switch_detect_latency_ms": switch_detect_latency_ms,
        "switch_reboost_latency_ms": switch_reboost_latency_ms,
        "pre_switch_si_sdr_gain_db": pre_switch_si_sdr_gain_db,
        "post_switch_si_sdr_gain_db": post_switch_si_sdr_gain_db,
    }
