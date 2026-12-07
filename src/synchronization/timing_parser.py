"""Parser for MAESTRO unified timing JSON files (`media/timing/`)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

# Official mapping from MAESTRO dataloader.py `_load_sync`
RAW_TO_LOGICAL_DEVICE: dict[int, int] = {6: 1, 5: 2, 3: 3}


@dataclass(frozen=True)
class TrialTimingInfo:
    anchor_unix: float
    end_unix: float
    overlap_sec: float
    eeg_first_sample_unix: float
    eeg_t0_internal_sec: float
    audio_t0_unix: float
    audio_device_t0_unix: dict[int, float]
    audio_device_raw_map: dict[int, int]
    tobii_recording_start_unix: float | None
    gaze_t_first: float | None
    imu_t_first: float | None
    gaze_trim_sec: float | None
    imu_trim_sec: float | None
    video_trim_sec: float | None
    raw_json: dict[str, Any]


def parse_timing_json(timing: dict[str, Any]) -> TrialTimingInfo:
    """Parse a MAESTRO `media/timing/` JSON dictionary into structured fields."""
    align = timing["align"]
    eeg = timing["eeg"]
    audio = timing["audio"]
    tobii = timing.get("tobii", {})

    anchor_unix = float(align["anchor_unix"])
    end_unix = float(align["end_unix"])
    overlap_sec = float(align.get("overlap_sec", end_unix - anchor_unix))

    audio_device_t0: dict[int, float] = {}
    raw_map: dict[int, int] = {}
    for dev in audio.get("devices", []):
        if "device_id_raw" in dev and "playback_start_unix" in dev:
            raw_id = int(dev["device_id_raw"])
            logical_id = RAW_TO_LOGICAL_DEVICE.get(raw_id, raw_id)
            audio_device_t0[logical_id] = float(dev["playback_start_unix"])
            raw_map[raw_id] = logical_id

    rec_start = tobii.get("recording_start_unix")
    gaze_t_first = tobii.get("gaze_t_first")
    imu_t_first = tobii.get("imu_t_first")

    gaze_trim = (
        (anchor_unix - float(rec_start)) + float(gaze_t_first or 0.0)
        if rec_start is not None
        else None
    )
    imu_trim = (
        (anchor_unix - float(rec_start)) + float(imu_t_first or 0.0)
        if rec_start is not None
        else None
    )
    video_trim = (anchor_unix - float(rec_start)) if rec_start is not None else None

    return TrialTimingInfo(
        anchor_unix=anchor_unix,
        end_unix=end_unix,
        overlap_sec=overlap_sec,
        eeg_first_sample_unix=float(eeg["first_sample_unix"]),
        eeg_t0_internal_sec=float(eeg["t0_internal_sec"]),
        audio_t0_unix=float(audio["t0_unix"]),
        audio_device_t0_unix=audio_device_t0,
        audio_device_raw_map=raw_map,
        tobii_recording_start_unix=float(rec_start) if rec_start is not None else None,
        gaze_t_first=float(gaze_t_first) if gaze_t_first is not None else None,
        imu_t_first=float(imu_t_first) if imu_t_first is not None else None,
        gaze_trim_sec=gaze_trim,
        imu_trim_sec=imu_trim,
        video_trim_sec=video_trim,
        raw_json=timing,
    )
