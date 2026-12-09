"""Configurable EEG montage selection and leakage-free subset preprocessing."""

from __future__ import annotations

import re
from collections.abc import Sequence
from typing import Any

import numpy as np
from scipy.signal import butter, filtfilt, iirnotch, sosfiltfilt
from scipy.stats import kurtosis

from src.preprocessing.eeg_preprocessing import (
    ADC_CLIP,
    EEG_FS_RAW,
    TARGET_FS,
    detect_bad_channels,
    resample_signal,
    zscore_channels,
)
from src.synchronization.clock_alignment import map_eeg_to_unix
from src.synchronization.timing_parser import TrialTimingInfo

MAESTRO_32_CHANNELS: tuple[str, ...] = (
    "Fp1", "Fpz", "Fp2",
    "F7", "F3", "Fz", "F4", "F8",
    "FC5", "FC1", "FC2", "FC6",
    "M1", "T7", "C3", "Cz", "C4", "T8", "M2",
    "CP5", "CP1", "CP2", "CP6",
    "P7", "P3", "Pz", "P4", "P8",
    "POz",
    "O1", "Oz", "O2",
)

# Note: FT7/TP7/FT8/TP8 do not exist in MAESTRO.
# All reduced montages below are retrospective MAESTRO channel subsets, NOT physical cEEGrid geometry.
MONTAGE_REGISTRY: dict[str, tuple[str, ...]] = {
    "full_32ch": MAESTRO_32_CHANNELS,
    "temporal_6ch_fc_cp": ("FC5", "T7", "CP5", "FC6", "T8", "CP6"),
    "temporal_6ch_1020": ("F7", "T7", "P7", "F8", "T8", "P8"),
    "temporal_8ch_ring_proxy": ("FC5", "T7", "CP5", "M1", "FC6", "T8", "CP6", "M2"),
    "peri_auricular_4ch": ("T7", "M1", "T8", "M2"),
}


def resolve_montage_channels(montage: str | Sequence[str]) -> list[str]:
    """Resolve a named montage or explicit channel sequence to an ordered, unique list of names."""
    if isinstance(montage, str):
        if montage not in MONTAGE_REGISTRY:
            known = ", ".join(sorted(MONTAGE_REGISTRY))
            raise ValueError(f"Unknown montage '{montage}'. Available montages: {known}")
        channels = list(MONTAGE_REGISTRY[montage])
    else:
        channels = [str(ch) for ch in montage]

    if not channels:
        raise ValueError("Montage channel list cannot be empty.")
    if len(set(channels)) != len(channels):
        raise ValueError(f"Duplicate channels in montage specification: {channels}")
    return channels


def select_eeg_channels(
    eeg: np.ndarray,
    ch_names: Sequence[str],
    montage: str | Sequence[str],
) -> tuple[np.ndarray, list[str]]:
    """Slice `(T, N)` EEG array to the ordered channels specified by `montage`."""
    if eeg.ndim != 2:
        raise ValueError(f"Expected 2D EEG array (T, C), got shape {eeg.shape}")
    if eeg.shape[1] != len(ch_names):
        raise ValueError(
            f"EEG channel count ({eeg.shape[1]}) does not match len(ch_names) ({len(ch_names)})."
        )

    target_channels = resolve_montage_channels(montage)
    name_to_idx = {name: idx for idx, name in enumerate(ch_names)}
    missing = [ch for ch in target_channels if ch not in name_to_idx]
    if missing:
        raise ValueError(
            f"Requested montage channels missing from input ch_names: {missing}"
        )

    indices = [name_to_idx[ch] for ch in target_channels]
    return eeg[:, indices].copy(), target_channels


def compute_channel_diagnostics(
    eeg_tc: np.ndarray,
    ch_names: Sequence[str],
    bads: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Compute per-channel artifact, amplitude, kurtosis, MAD, and correlation stats."""
    data = np.asarray(eeg_tc, dtype=np.float64)
    n_t, n_c = data.shape
    stds = data.std(axis=0)
    rms = np.sqrt(np.mean(data ** 2, axis=0))
    kurts = kurtosis(data, axis=0, nan_policy="omit")
    med = np.median(data, axis=0, keepdims=True)
    mads = np.median(np.abs(data - med), axis=0)
    sat_frac = (np.abs(data) >= ADC_CLIP).mean(axis=0)

    flat_chs = [str(ch_names[i]) for i in range(n_c) if stds[i] < 1e-9]
    sat_chs = [str(ch_names[i]) for i in range(n_c) if sat_frac[i] >= 0.1]

    if n_c >= 2 and n_t >= 2:
        centered = data - data.mean(axis=0, keepdims=True)
        norms = np.linalg.norm(centered, axis=0, keepdims=True) + 1e-12
        corr_mat = (centered.T @ centered) / (norms.T @ norms)
        np.fill_diagonal(corr_mat, np.nan)
        mean_inter_corr = np.nanmean(corr_mat, axis=1)
    else:
        mean_inter_corr = np.zeros(n_c, dtype=np.float64)

    bad_set = set(bads or [])
    bad_mask = np.array([1 if str(ch) in bad_set else 0 for ch in ch_names], dtype=np.int64)
    return {
        "flat_channels": flat_chs,
        "saturated_channels": sat_chs,
        "ch_std": stds.astype(np.float32).tolist(),
        "ch_rms": rms.astype(np.float32).tolist(),
        "ch_kurtosis": np.nan_to_num(kurts, nan=0.0).astype(np.float32).tolist(),
        "ch_mad": mads.astype(np.float32).tolist(),
        "mean_inter_ch_corr": np.nan_to_num(mean_inter_corr, nan=0.0).astype(np.float32).tolist(),
        "bad_mask": bad_mask,
    }


def filter_reference_subset_eeg(
    eeg_raw: np.ndarray,
    ch_names: Sequence[str],
    montage: str | Sequence[str],
    fs_in: int = EEG_FS_RAW,
    ref_mode: str = "subset_car",
    bad_ch_policy: str = "keep",
) -> tuple[np.ndarray, list[str], list[str], str]:
    """Subset raw EEG BEFORE filtering/referencing so excluded channels cannot leak.

    Args:
        bad_ch_policy: 'keep' (baseline: exclude bads from CAR, keep all channels),
            or 'mask_zero' (zero detected bad channels after CAR + zscore).

    Returns `(eeg_proc_tc, selected_channels, detected_bads, ref_method)`.
    """
    if bad_ch_policy not in ("keep", "mask_zero"):
        raise ValueError(f"Unsupported bad_ch_policy '{bad_ch_policy}'. Use 'keep' or 'mask_zero'.")
    eeg_sub, selected_channels = select_eeg_channels(eeg_raw, ch_names, montage)
    eeg = eeg_sub.astype(np.float64)

    # 60 Hz notch BEFORE 1-40 Hz bandpass, matching full-montage preprocessing
    b, a = iirnotch(60.0 / (fs_in / 2.0), Q=30)
    eeg = filtfilt(b, a, eeg, axis=0)

    nyq = fs_in / 2.0
    sos = butter(4, [1.0 / nyq, 40.0 / nyq], btype="band", output="sos")
    eeg = sosfiltfilt(sos, eeg, axis=0)

    bads = detect_bad_channels(eeg, selected_channels)

    if ref_mode == "subset_car":
        if eeg.shape[1] > 1:
            eeg = eeg - eeg.mean(axis=1, keepdims=True)
        ref_method = f"subset_car({eeg.shape[1]}ch)"
    elif ref_mode == "good_subset_car":
        good_idx = [i for i, ch in enumerate(selected_channels) if ch not in set(bads)]
        if len(good_idx) >= 2:
            ref_sig = eeg[:, good_idx].mean(axis=1, keepdims=True)
            eeg = eeg - ref_sig
            ref_method = f"good_subset_car({len(good_idx)}/{eeg.shape[1]}ch)"
        elif eeg.shape[1] > 1:
            eeg = eeg - eeg.mean(axis=1, keepdims=True)
            ref_method = f"good_subset_car_fallback({eeg.shape[1]}ch)"
        else:
            ref_method = "good_subset_car(1ch)"
    elif ref_mode == "robust_median_car":
        if eeg.shape[1] > 1:
            eeg = eeg - np.median(eeg, axis=1, keepdims=True)
        ref_method = f"robust_median_car({eeg.shape[1]}ch)"
    elif ref_mode == "none":
        ref_method = "none"
    else:
        raise ValueError(
            f"Unsupported ref_mode '{ref_mode}'. Use 'subset_car', 'good_subset_car', 'robust_median_car', or 'none'."
        )

    out = zscore_channels(eeg.astype(np.float32))
    if bad_ch_policy == "mask_zero" and bads:
        bad_set = set(bads)
        for i, ch in enumerate(selected_channels):
            if ch in bad_set:
                out[:, i] = 0.0
    return out, selected_channels, bads, ref_method


def preprocess_subset_and_align_eeg(
    eeg_raw: np.ndarray,
    ch_names: Sequence[str],
    t_sec: np.ndarray,
    timing: TrialTimingInfo,
    montage: str | Sequence[str],
    fs_in: int = EEG_FS_RAW,
    target_fs: int = TARGET_FS,
    ref_mode: str = "subset_car",
    bad_ch_policy: str = "keep",
) -> tuple[np.ndarray, dict]:
    """Subset raw EEG, filter/reference within subset, mask to overlap, and resample."""
    eeg_unix = map_eeg_to_unix(t_sec, timing)
    mask = (eeg_unix >= timing.anchor_unix) & (eeg_unix <= timing.anchor_unix + timing.overlap_sec)
    eeg_filtered, selected_channels, bads, ref_method = filter_reference_subset_eeg(
        eeg_raw,
        ch_names,
        montage=montage,
        fs_in=fs_in,
        ref_mode=ref_mode,
        bad_ch_policy=bad_ch_policy,
    )
    eeg_proc = resample_signal(eeg_filtered[mask], fs_in, target_fs)
    diag = compute_channel_diagnostics(eeg_proc, selected_channels, bads=bads)
    info = {
        "selected_channels": selected_channels,
        "n_channels": len(selected_channels),
        "detected_bads": bads,
        "bad_mask": diag["bad_mask"],
        "bad_channel_stats": diag,
        "bad_ch_policy": bad_ch_policy,
        "reference_method": ref_method,
        "n_raw": int(len(eeg_raw)),
        "n_masked": int(mask.sum()),
        "n_resampled": int(len(eeg_proc)),
    }
    return eeg_proc, info


def parse_bad_channels_table(bad_ch_df: Any) -> dict[str, set[str]]:
    """Parse `metadata/bad_channels.csv` into `{subject_id: {bad_ch, ...}}`."""
    bad_map: dict[str, set[str]] = {}
    if bad_ch_df is None or len(bad_ch_df) == 0:
        return bad_map

    for _, row in bad_ch_df.iterrows():
        sid = str(row["subject_id"]).strip()
        raw_val = row.get("bad_channels", "")
        if raw_val is None or (isinstance(raw_val, float) and np.isnan(raw_val)):
            tokens: set[str] = set()
        else:
            tokens = {t.strip() for t in re.split(r"[;,\s]+", str(raw_val)) if t.strip() and t.strip().lower() != "none"}
        bad_map[sid] = tokens
    return bad_map


def get_clean_cohort_subjects(
    bad_ch_df: Any,
    required_channels: Sequence[str] = ("M1", "M2"),
    all_subjects: Sequence[str] | None = None,
) -> tuple[list[str], dict[str, list[str]]]:
    """Return `(eligible_subjects, excluded_reasons)` excluding subjects with bad `required_channels`."""
    bad_map = parse_bad_channels_table(bad_ch_df)
    subjects = list(all_subjects) if all_subjects is not None else [f"S{i:02d}" for i in range(1, 17)]
    req = set(required_channels)
    eligible: list[str] = []
    excluded: dict[str, list[str]] = {}
    for sid in subjects:
        bad_req = sorted(bad_map.get(sid, set()) & req)
        if bad_req:
            excluded[sid] = bad_req
        else:
            eligible.append(sid)
    return eligible, excluded

