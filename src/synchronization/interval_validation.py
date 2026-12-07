"""Interval validation and drift checks for EEG-to-audio synchronization."""

from __future__ import annotations

from typing import Any

import numpy as np

from src.synchronization.clock_alignment import (
    compute_audio_slice_indices,
    get_audio_device_start_unix,
    map_eeg_to_unix,
)
from src.synchronization.timing_parser import TrialTimingInfo


def validate_eeg_interval(
    t_sec: np.ndarray,
    timing: TrialTimingInfo,
    nominal_fs: float = 500.0,
    target_fs: int = 64,
) -> dict[str, Any]:
    """Validate EEG Unix time coverage, drift, and sample counts after masking."""
    eeg_unix = map_eeg_to_unix(t_sec, timing)
    anchor = timing.anchor_unix
    end = anchor + timing.overlap_sec

    mask = (eeg_unix >= anchor) & (eeg_unix <= end)
    n_masked = int(mask.sum())

    dt = np.diff(t_sec)
    med_dt = float(np.median(dt)) if len(dt) > 0 else float("nan")
    measured_fs = float(1.0 / med_dt) if med_dt > 0 else float("nan")
    drift_ppm = (
        float(((measured_fs - nominal_fs) / nominal_fs) * 1e6)
        if np.isfinite(measured_fs)
        else float("nan")
    )

    # scipy.signal.resample_poly(x, 64, 500) -> up=16, down=125 -> ceil(n * 16 / 125)
    expected_64hz = int(np.ceil(n_masked * target_fs / nominal_fs))
    return {
        "n_raw_samples": int(len(t_sec)),
        "t_sec_first": float(t_sec[0]),
        "t_sec_last": float(t_sec[-1]),
        "eeg_start_unix": float(eeg_unix[0]),
        "eeg_end_unix": float(eeg_unix[-1]),
        "eeg_pre_anchor_sec": float(anchor - eeg_unix[0]),
        "eeg_post_end_sec": float(eeg_unix[-1] - end),
        "covers_anchor": bool(eeg_unix[0] <= anchor + 1e-3),
        "covers_end": bool(eeg_unix[-1] >= end - 1e-3),
        "n_masked_samples_500hz": n_masked,
        "masked_duration_sec": float(eeg_unix[mask][-1] - eeg_unix[mask][0]) if n_masked > 1 else 0.0,
        "expected_samples_64hz": expected_64hz,
        "measured_fs_hz": measured_fs,
        "clock_drift_ppm_vs_nominal": drift_ppm,
    }


def validate_audio_intervals(
    audio_files: dict[int, dict[str, Any]],
    audio_layout: dict[str, Any],
    timing: TrialTimingInfo,
    target_fs: int = 64,
) -> dict[str, Any]:
    """Validate start/end/overlap for all 6 speaker streams against `[anchor_unix, end_unix]`."""
    spk_meta = {int(s["speaker"]): s for s in audio_layout["speakers"]}
    anchor = timing.anchor_unix
    end = anchor + timing.overlap_sec

    per_speaker: dict[int, dict[str, Any]] = {}
    for spk_num, ainfo in sorted(audio_files.items()):
        meta = spk_meta.get(spk_num, {})
        dev_id = meta.get("device")
        attendable = bool(meta.get("attendable", spk_num <= 4))
        sr = int(ainfo["sample_rate"])
        n_samp = int(ainfo["n_samples"])

        t0_unix, used_fallback = get_audio_device_start_unix(dev_id, timing)
        raw_end_unix = t0_unix + (n_samp / sr)
        i0, i1, aligned_start, aligned_end = compute_audio_slice_indices(
            n_samples=n_samp,
            sr=sr,
            audio_t0_unix=t0_unix,
            anchor_unix=anchor,
            overlap_sec=timing.overlap_sec,
        )
        n_aligned = max(0, i1 - i0)
        per_speaker[spk_num] = {
            "speaker": spk_num,
            "device": dev_id,
            "attendable": attendable,
            "used_t0_fallback": used_fallback,
            "sample_rate_hz": sr,
            "n_raw_samples": n_samp,
            "raw_duration_sec": float(n_samp / sr),
            "playback_start_unix": t0_unix,
            "playback_end_unix": raw_end_unix,
            "pre_anchor_sec": float(anchor - t0_unix),
            "post_end_sec": float(raw_end_unix - end),
            "slice_i0": i0,
            "slice_i1": i1,
            "n_aligned_samples": n_aligned,
            "aligned_duration_sec": float(n_aligned / sr),
            "expected_samples_64hz": int(np.ceil(n_aligned * target_fs / sr)),
            "starts_after_anchor_clamped_i0": bool(t0_unix > anchor + 1e-6),
            "start_offset_from_anchor_ms": float((aligned_start - anchor) * 1000.0),
            "end_offset_from_target_ms": float((aligned_end - end) * 1000.0),
        }

    return per_speaker
