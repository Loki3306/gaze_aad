"""Selective audio loader and official envelope extraction for MAESTRO."""

from __future__ import annotations

from math import gcd
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
from scipy.signal import butter, hilbert, resample_poly, sosfiltfilt

from src.data.hf_streaming import DEFAULT_REPO_ID, download_hf_file

AUDIO_FS_RAW = 16_000
TARGET_FS = 64


def load_trial_audio_files(
    trial_id: str,
    audio_manifest: dict[str, dict[str, str]],
    repo_id: str = DEFAULT_REPO_ID,
    cache_dir: str | Path | None = None,
) -> dict[int, dict[str, Any]]:
    """Selectively download and read all 6 speaker FLAC files for `trial_id`."""
    if trial_id not in audio_manifest:
        raise KeyError(f"trial_id '{trial_id}' not found in metadata/audio_manifest.json")

    spk_map = audio_manifest[trial_id]
    results: dict[int, dict[str, Any]] = {}
    for spk_str, fname in sorted(spk_map.items(), key=lambda kv: int(kv[0])):
        spk_num = int(spk_str)
        rel_path = f"media/audio/{trial_id}/{fname}"
        local_path = download_hf_file(rel_path, repo_id=repo_id, cache_dir=cache_dir)
        wav, sr = sf.read(str(local_path), dtype="float32", always_2d=False)
        n_channels = 1 if wav.ndim == 1 else wav.shape[1]
        n_samples = wav.shape[0]
        rms = float(np.sqrt(np.mean(wav.astype(np.float64) ** 2)))
        peak = float(np.max(np.abs(wav)))
        results[spk_num] = {
            "speaker": spk_num,
            "filename": fname,
            "relative_path": rel_path,
            "waveform": wav,
            "sample_rate": int(sr),
            "n_samples": int(n_samples),
            "n_channels": int(n_channels),
            "duration_sec": float(n_samples / sr),
            "rms": rms,
            "peak": peak,
        }
    return results


def extract_official_envelope(
    waveform: np.ndarray,
    fs_in: int = AUDIO_FS_RAW,
    fs_out: int = TARGET_FS,
) -> np.ndarray:
    """Reproduce official MAESTRO envelope extraction: Hilbert -> 20 Hz LP -> resample -> z-score."""
    audio = waveform.astype(np.float64)
    env = np.abs(hilbert(audio)).astype(np.float32)
    sos = butter(4, 20.0 / (fs_in / 2.0), btype="low", output="sos")
    env = sosfiltfilt(sos, env).astype(np.float32)

    g = gcd(int(round(fs_in)), fs_out)
    up = fs_out // g
    down = int(round(fs_in)) // g
    env = resample_poly(env, up, down, axis=0).astype(np.float32)

    mu = float(env.mean())
    sd = float(env.std()) + 1e-8
    return ((env - mu) / sd).astype(np.float32)
