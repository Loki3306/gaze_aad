"""Official MAESTRO EEG preprocessing parity module.

Reference source of truth:
    ASPIRE-OSU/MAESTRO `scripts/dataloader.py`:
    - `filter_reference_eeg()` (lines 168-226)
    - `_detect_bad_channels()` (lines 145-163)
    - `_resample()` (lines 115-120)
    - `_zscore()` (lines 123-126)
    - `load_trial()` EEG masking & resampling (lines 644-651)
"""

from __future__ import annotations

from math import gcd

import numpy as np
from scipy.signal import butter, filtfilt, iirnotch, resample_poly, sosfiltfilt

from src.synchronization.clock_alignment import map_eeg_to_unix
from src.synchronization.timing_parser import TrialTimingInfo

EEG_FS_RAW = 500
TARGET_FS = 64
N_EEG_CH = 32
MASTOIDS = ("M1", "M2")
ADC_CLIP = 0.0839

try:
    import mne  # type: ignore

    _HAVE_MNE = True
except ImportError:
    _HAVE_MNE = False


def resample_signal(x: np.ndarray, fs_in: float, fs_out: int = TARGET_FS) -> np.ndarray:
    """Polyphase resample along axis 0, matching `dataloader._resample`."""
    fs_in_i = int(round(fs_in))
    g = gcd(fs_in_i, fs_out)
    up = fs_out // g
    down = fs_in_i // g
    return resample_poly(x, up, down, axis=0).astype(np.float32)


def zscore_channels(x: np.ndarray) -> np.ndarray:
    """Per-channel z-score over time, matching `dataloader._zscore`."""
    mu = x.mean(axis=0, keepdims=True)
    std = x.std(axis=0, keepdims=True) + 1e-8
    return ((x - mu) / std).astype(np.float32)


def detect_bad_channels(eeg_tc: np.ndarray, ch_names: list[str]) -> list[str]:
    """Detect flat, ADC-clipped, or MAD-outlier channels (`dataloader._detect_bad_channels`)."""
    data = eeg_tc.T  # (C, T)
    stds = data.std(axis=1)
    sat = (np.abs(data) >= ADC_CLIP).mean(axis=1)
    bad: set[str] = set()
    for i, ch in enumerate(ch_names):
        if stds[i] < 1e-9 or sat[i] >= 0.1:
            bad.add(ch)
    rem = [i for i, ch in enumerate(ch_names) if ch not in bad]
    if len(rem) >= 3:
        ac = np.diff(data[rem], axis=1)
        v = np.var(ac, axis=1)
        med = np.median(v)
        mad = np.median(np.abs(v - med)) or 1e-30
        for j, i in enumerate(rem):
            if abs((v[j] - med) / (1.4826 * mad)) > 6.0:
                bad.add(ch_names[i])
    return sorted(bad)


def filter_reference_eeg(
    eeg_raw: np.ndarray,
    ch_names: list[str],
    fs_in: int = EEG_FS_RAW,
) -> tuple[np.ndarray, list[str], str]:
    """Filter, detect bad channels, re-reference, interpolate, and z-score full trial EEG.

    Returns `(eeg_proc_tc, detected_bads, reference_method)` where `eeg_proc_tc`
    has shape `(T, C)` float32 at `fs_in` Hz (not yet masked or resampled).
    """
    eeg = eeg_raw.astype(np.float64)

    # 60 Hz notch BEFORE 1-40 Hz bandpass, matching official dataloader.py
    b, a = iirnotch(60.0 / (fs_in / 2.0), Q=30)
    eeg = filtfilt(b, a, eeg, axis=0)

    nyq = fs_in / 2.0
    sos = butter(4, [1.0 / nyq, 40.0 / nyq], btype="band", output="sos")
    eeg = sosfiltfilt(sos, eeg, axis=0)

    bads = detect_bad_channels(eeg, ch_names)
    ref_method = "average_fallback"

    if _HAVE_MNE:
        try:
            info = mne.create_info(list(ch_names), fs_in, ch_types="eeg")
            try:
                info.set_montage("standard_1020", match_case=False, on_missing="ignore")
            except Exception:
                pass
            raw = mne.io.RawArray(eeg.T, info, verbose="ERROR")
            raw.info["bads"] = list(bads)

            good_mastoids = [m for m in MASTOIDS if m in ch_names and m not in bads]
            if good_mastoids:
                raw.set_eeg_reference(ref_channels=good_mastoids, verbose="ERROR")
                ref_method = f"mne_mastoids({','.join(good_mastoids)})"
            else:
                raw.set_eeg_reference("average", projection=False, verbose="ERROR")
                ref_method = "mne_average"

            if raw.info["bads"]:
                try:
                    raw.interpolate_bads(reset_bads=True, verbose="ERROR")
                except Exception:
                    pass

            eeg = raw.get_data().T
        except Exception:
            eeg = eeg - eeg.mean(axis=1, keepdims=True)
            ref_method = "average_fallback"
    else:
        eeg = eeg - eeg.mean(axis=1, keepdims=True)
        ref_method = "average_no_mne"

    return zscore_channels(eeg.astype(np.float32)), bads, ref_method


def preprocess_and_align_eeg(
    eeg_raw: np.ndarray,
    ch_names: list[str],
    t_sec: np.ndarray,
    timing: TrialTimingInfo,
    fs_in: int = EEG_FS_RAW,
    target_fs: int = TARGET_FS,
) -> tuple[np.ndarray, dict]:
    """Filter full unmasked EEG, mask to `[anchor_unix, anchor_unix + overlap_sec]`, and resample."""
    eeg_unix = map_eeg_to_unix(t_sec, timing)
    mask = (eeg_unix >= timing.anchor_unix) & (eeg_unix <= timing.anchor_unix + timing.overlap_sec)
    eeg_filtered, bads, ref_method = filter_reference_eeg(eeg_raw, ch_names, fs_in=fs_in)
    eeg_proc = resample_signal(eeg_filtered[mask], fs_in, target_fs)
    info = {
        "detected_bads": bads,
        "reference_method": ref_method,
        "n_raw": int(len(eeg_raw)),
        "n_masked": int(mask.sum()),
        "n_resampled": int(len(eeg_proc)),
    }
    return eeg_proc, info
