"""Unit tests for MAESTRO timing parsing, clock alignment, and interval validation."""

from __future__ import annotations

import numpy as np
from scipy.stats import kurtosis

from src.synchronization.clock_alignment import (
    compute_audio_slice_indices,
    get_audio_device_start_unix,
    map_eeg_to_unix,
)
from src.synchronization.interval_validation import validate_eeg_interval
from src.synchronization.timing_parser import parse_timing_json


def _sample_timing_json() -> dict:
    return {
        "align": {
            "anchor_unix": 1700000005.0,
            "end_unix": 1700000035.0,
            "overlap_sec": 29.8,
        },
        "eeg": {
            "first_sample_unix": 1700000000.0,
            "t0_internal_sec": 8931.0,
        },
        "audio": {
            "t0_unix": 1700000004.5,
            "devices": [
                {"device_id_raw": 6, "playback_start_unix": 1700000004.0},
                {"device_id_raw": 5, "playback_start_unix": 1700000004.2},
                {"device_id_raw": 3, "playback_start_unix": 1700000004.3},
            ],
        },
        "tobii": {
            "recording_start_unix": 1700000001.0,
            "gaze_t_first": 0.006,
            "imu_t_first": 0.004,
        },
    }


def test_parse_timing_json_maps_raw_devices():
    info = parse_timing_json(_sample_timing_json())
    assert info.audio_device_t0_unix[1] == 1700000004.0
    assert info.audio_device_t0_unix[2] == 1700000004.2
    assert info.audio_device_t0_unix[3] == 1700000004.3
    assert abs(info.gaze_trim_sec - 4.006) < 1e-9
    assert abs(info.imu_trim_sec - 4.004) < 1e-9


def test_map_eeg_to_unix_and_validate_interval():
    info = parse_timing_json(_sample_timing_json())
    t_sec = 8931.0 + np.arange(0, 36.0, 1.0 / 500.0)
    eeg_unix = map_eeg_to_unix(t_sec, info)
    assert abs(eeg_unix[0] - 1700000000.0) < 1e-9

    val = validate_eeg_interval(t_sec, info)
    assert val["covers_anchor"] is True
    assert val["covers_end"] is True
    assert abs(val["eeg_pre_anchor_sec"] - 5.0) < 1e-6
    assert abs(val["measured_fs_hz"] - 500.0) < 1e-3


def test_audio_device_lookup_and_slice():
    info = parse_timing_json(_sample_timing_json())
    t0, used_fb = get_audio_device_start_unix(2, info)
    assert used_fb is False
    assert t0 == 1700000004.2

    i0, i1, s_u, e_u = compute_audio_slice_indices(
        n_samples=16000 * 35,
        sr=16000,
        audio_t0_unix=t0,
        anchor_unix=info.anchor_unix,
        overlap_sec=info.overlap_sec,
    )
    assert i0 == int(round(0.8 * 16000))
    assert abs((e_u - s_u) - info.overlap_sec) < 1e-3


def test_quantile_match_equalizes_kurtosis():
    from importlib.util import module_from_spec, spec_from_file_location
    from pathlib import Path

    spec = spec_from_file_location(
        "audit_audio",
        Path(__file__).resolve().parents[1] / "scripts" / "04_audit_audio.py",
    )
    mod = module_from_spec(spec)
    spec.loader.exec_module(mod)

    rng = np.random.default_rng(0)
    A = np.vstack([
        rng.normal(0, 1, 1920),
        rng.exponential(1, 1920),
        rng.uniform(-1, 1, 1920),
        rng.laplace(0, 1, 1920),
    ]).astype(np.float32)
    A_qm = mod.quantile_match_4ch(A)
    kurts = [float(kurtosis(A_qm[k])) for k in range(4)]
    assert max(kurts) - min(kurts) < 1e-4
