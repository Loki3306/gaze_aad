"""End-to-end single-trial synchronization audit combining EEG, audio, and timing."""

from __future__ import annotations

from typing import Any

import numpy as np

from src.synchronization.interval_validation import (
    validate_audio_intervals,
    validate_eeg_interval,
)
from src.synchronization.timing_parser import parse_timing_json


def audit_trial_synchronization(
    subject_id: str,
    trial_id: str,
    eeg_t_sec: np.ndarray,
    audio_files: dict[int, dict[str, Any]],
    audio_layout: dict[str, Any],
    timing_json: dict[str, Any],
    target_fs: int = 64,
) -> dict[str, Any]:
    """Audit EEG-to-audio synchronization and document Tobii clock offsets."""
    timing = parse_timing_json(timing_json)
    eeg_val = validate_eeg_interval(eeg_t_sec, timing, target_fs=target_fs)
    audio_val = validate_audio_intervals(audio_files, audio_layout, timing, target_fs=target_fs)

    att_64_lens = [v["expected_samples_64hz"] for v in audio_val.values() if v["attendable"]]
    common_64_len = min([eeg_val["expected_samples_64hz"]] + att_64_lens)

    return {
        "subject_id": subject_id,
        "trial_id": trial_id,
        "align": {
            "anchor_unix": timing.anchor_unix,
            "end_unix": timing.end_unix,
            "overlap_sec": timing.overlap_sec,
            "common_samples_64hz": int(common_64_len),
            "common_duration_64hz_sec": float(common_64_len / target_fs),
        },
        "eeg": eeg_val,
        "audio": audio_val,
        "tobii_clock_documentation": {
            "recording_start_unix": timing.tobii_recording_start_unix,
            "gaze_t_first": timing.gaze_t_first,
            "imu_t_first": timing.imu_t_first,
            "gaze_trim_sec": timing.gaze_trim_sec,
            "imu_trim_sec": timing.imu_trim_sec,
            "video_trim_sec": timing.video_trim_sec,
            "note": "Documented for clock-offset understanding only; gaze/IMU/video are excluded from EEG-only model.",
        },
    }
