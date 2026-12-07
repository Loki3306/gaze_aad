"""Clock alignment math for mapping EEG, audio, and Tobii streams to Unix time."""

from __future__ import annotations

import numpy as np

from src.synchronization.timing_parser import TrialTimingInfo


def map_eeg_to_unix(t_sec: np.ndarray, timing: TrialTimingInfo) -> np.ndarray:
    """Convert EEG internal `t_sec` timestamps to Unix epoch seconds."""
    return timing.eeg_first_sample_unix + (t_sec - timing.eeg_t0_internal_sec)


def get_audio_device_start_unix(device_id: int | None, timing: TrialTimingInfo) -> tuple[float, bool]:
    """Return `(playback_start_unix, used_fallback)` for a logical audio device."""
    if device_id is not None and device_id in timing.audio_device_t0_unix:
        return timing.audio_device_t0_unix[device_id], False
    return timing.audio_t0_unix, True


def compute_audio_slice_indices(
    n_samples: int,
    sr: int,
    audio_t0_unix: float,
    anchor_unix: float,
    overlap_sec: float,
) -> tuple[int, int, float, float]:
    """Compute `[i0, i1)` sample slice and actual aligned start/end Unix timestamps."""
    i0 = max(0, int(round((anchor_unix - audio_t0_unix) * sr)))
    i1_req = int(round((anchor_unix + overlap_sec - audio_t0_unix) * sr))
    i1 = min(n_samples, i1_req)
    aligned_start_unix = audio_t0_unix + (i0 / sr)
    aligned_end_unix = audio_t0_unix + (i1 / sr)
    return i0, i1, aligned_start_unix, aligned_end_unix
