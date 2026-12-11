"""Multi-band Gammatone speech envelope extraction, per-band qmatch, and probe for Exp H."""

from __future__ import annotations

from functools import lru_cache
from typing import Any

import numpy as np
import torch
from scipy.signal import butter, sosfilt, sosfiltfilt

from src.preprocessing.audio_preprocessing import (
    AUDIO_FS_RAW,
    N_SPEAKERS,
    quantile_match_candidates,
    shape_features,
)
from src.preprocessing.eeg_preprocessing import TARGET_FS, resample_signal, zscore_channels
from src.synchronization.clock_alignment import get_audio_device_start_unix
from src.synchronization.timing_parser import TrialTimingInfo

GAMMATONE_EAR_Q = 9.26449
GAMMATONE_MIN_BW = 24.7
DEFAULT_GAMMATONE_CHANNELS = 28
DEFAULT_GAMMATONE_GROUPS = 8
DEFAULT_F_LOW_HZ = 50.0
DEFAULT_F_HIGH_HZ = 5000.0
DEFAULT_POWER_COMPRESS = 0.6


def gammatone_erb_center_frequencies(
    n_channels: int = DEFAULT_GAMMATONE_CHANNELS,
    f_low: float = DEFAULT_F_LOW_HZ,
    f_high: float = DEFAULT_F_HIGH_HZ,
) -> np.ndarray:
    """Return `n_channels` ascending center frequencies (Hz) uniformly spaced on the ERB scale."""
    if n_channels < 1:
        raise ValueError(f"n_channels must be >= 1, got {n_channels}")
    if not (0.0 < f_low < f_high):
        raise ValueError(f"Require 0 < f_low < f_high, got {f_low}, {f_high}")
    erb_low = GAMMATONE_EAR_Q * np.log(1.0 + f_low / (GAMMATONE_EAR_Q * GAMMATONE_MIN_BW))
    erb_high = GAMMATONE_EAR_Q * np.log(1.0 + f_high / (GAMMATONE_EAR_Q * GAMMATONE_MIN_BW))
    erb_grid = np.linspace(erb_low, erb_high, n_channels, dtype=np.float64)
    cfs = GAMMATONE_EAR_Q * GAMMATONE_MIN_BW * (np.exp(erb_grid / GAMMATONE_EAR_Q) - 1.0)
    return cfs.astype(np.float64)


def gammatone_group_indices(
    n_channels: int = DEFAULT_GAMMATONE_CHANNELS,
    n_groups: int = DEFAULT_GAMMATONE_GROUPS,
) -> list[np.ndarray]:
    """Partition `n_channels` ascending ERB filters into `n_groups` contiguous frequency groups."""
    if n_groups < 1 or n_groups > n_channels:
        raise ValueError(f"n_groups must be in [1, {n_channels}], got {n_groups}")
    return [np.asarray(g, dtype=np.int64) for g in np.array_split(np.arange(n_channels), n_groups)]


def gammatone_group_metadata(
    n_channels: int = DEFAULT_GAMMATONE_CHANNELS,
    n_groups: int = DEFAULT_GAMMATONE_GROUPS,
    f_low: float = DEFAULT_F_LOW_HZ,
    f_high: float = DEFAULT_F_HIGH_HZ,
) -> list[dict[str, Any]]:
    """Return center frequencies and [min_hz, max_hz] bounds for each Gammatone group."""
    cfs = gammatone_erb_center_frequencies(n_channels=n_channels, f_low=f_low, f_high=f_high)
    groups = gammatone_group_indices(n_channels=n_channels, n_groups=n_groups)
    meta: list[dict[str, Any]] = []
    for gi, idx in enumerate(groups):
        g_cfs = cfs[idx]
        meta.append({
            "group_idx": int(gi),
            "channel_indices": [int(i) for i in idx.tolist()],
            "center_freqs_hz": [float(c) for c in g_cfs.tolist()],
            "min_cf_hz": float(g_cfs[0]),
            "max_cf_hz": float(g_cfs[-1]),
            "mean_cf_hz": float(np.mean(g_cfs)),
        })
    return meta


def slaney_gammatone_sos(cf_hz: float, fs: int = AUDIO_FS_RAW) -> np.ndarray:
    """Build 4th-order Slaney (1993) IIR Gammatone bandpass filter as `(4, 6)` SOS matrix."""
    if cf_hz <= 0.0 or cf_hz >= 0.5 * fs:
        raise ValueError(f"Center frequency {cf_hz} Hz must be in (0, {0.5 * fs}) Hz")
    dt = 1.0 / float(fs)
    erb = cf_hz / GAMMATONE_EAR_Q + GAMMATONE_MIN_BW
    b = 1.019 * 2.0 * np.pi * erb
    w = 2.0 * np.pi * cf_hz * dt
    eb = np.exp(-b * dt)
    c = np.cos(w)
    s = np.sin(w)
    s1 = np.sqrt(3.0 + 2.0 ** 1.5)
    s2 = np.sqrt(3.0 - 2.0 ** 1.5)

    a0 = dt
    a2 = 0.0
    b0 = 1.0
    b1 = -2.0 * c * eb
    b2 = np.exp(-2.0 * b * dt)

    a11 = -(2.0 * dt * c * eb + 2.0 * s1 * dt * s * eb) / 2.0
    a12 = -(2.0 * dt * c * eb - 2.0 * s1 * dt * s * eb) / 2.0
    a13 = -(2.0 * dt * c * eb + 2.0 * s2 * dt * s * eb) / 2.0
    a14 = -(2.0 * dt * c * eb - 2.0 * s2 * dt * s * eb) / 2.0

    z = np.exp(1j * w)
    denom = (1.0 + b1 * z ** (-1) + b2 * z ** (-2)) ** 4
    num = (
        (a0 + a11 * z ** (-1) + a2 * z ** (-2))
        * (a0 + a12 * z ** (-1) + a2 * z ** (-2))
        * (a0 + a13 * z ** (-1) + a2 * z ** (-2))
        * (a0 + a14 * z ** (-1) + a2 * z ** (-2))
    )
    gain = float(np.abs(num / denom)) + 1e-12

    sos = np.array(
        [
            [a0 / gain, a11 / gain, a2 / gain, b0, b1, b2],
            [a0, a12, a2, b0, b1, b2],
            [a0, a13, a2, b0, b1, b2],
            [a0, a14, a2, b0, b1, b2],
        ],
        dtype=np.float64,
    )
    return sos


@lru_cache(maxsize=16)
def _cached_gammatone_filterbank(
    fs_in: int,
    n_channels: int,
    n_groups: int,
    f_low: float,
    f_high: float,
) -> tuple[np.ndarray, list[np.ndarray], np.ndarray]:
    """Cache `(n_channels, 4, 6)` SOS filterbank, group indices, and 20 Hz LP SOS."""
    cfs = gammatone_erb_center_frequencies(n_channels=n_channels, f_low=f_low, f_high=f_high)
    sos_all = np.stack([slaney_gammatone_sos(float(c), fs=fs_in) for c in cfs], axis=0)
    groups = gammatone_group_indices(n_channels=n_channels, n_groups=n_groups)
    lp_sos = butter(4, 20.0 / (float(fs_in) / 2.0), btype="low", output="sos")
    return sos_all, groups, lp_sos


def _gammatone_rectified_groups_torch(
    x: np.ndarray,
    sos_all: np.ndarray,
    groups: list[np.ndarray],
    power: float,
    device: torch.device,
) -> np.ndarray:
    """Run 28-channel 4-stage SOS Gammatone + HWR + power compression in parallel via torchaudio."""
    import torchaudio

    n_ch = sos_all.shape[0]
    xt = torch.from_numpy(x).to(device=device, dtype=torch.float64).unsqueeze(0).expand(n_ch, -1).contiguous()
    st = torch.from_numpy(sos_all).to(device=device, dtype=torch.float64)
    y = xt
    for s in range(4):
        y = torchaudio.functional.lfilter(y, st[:, s, 3:6], st[:, s, 0:3], clamp=False)
    rect = torch.clamp(y, min=0.0).pow(float(power))
    grp_means = torch.stack([rect[idx].mean(dim=0) for idx in groups], dim=0)
    return grp_means.detach().cpu().numpy().astype(np.float32)


def extract_gammatone_subband_envelopes(
    audio: np.ndarray,
    fs_in: int = AUDIO_FS_RAW,
    target_rms: float | None = None,
    fs_out: int = TARGET_FS,
    n_channels: int = DEFAULT_GAMMATONE_CHANNELS,
    n_groups: int = DEFAULT_GAMMATONE_GROUPS,
    f_low: float = DEFAULT_F_LOW_HZ,
    f_high: float = DEFAULT_F_HIGH_HZ,
    power: float = DEFAULT_POWER_COMPRESS,
    use_gpu: bool = False,
) -> np.ndarray:
    """Extract `(T_out, n_groups)` float32 power-compressed Gammatone subband envelopes at 64 Hz."""
    x = np.asarray(audio, dtype=np.float64).reshape(-1)
    if target_rms is not None:
        current_rms = float(np.sqrt(np.mean(x ** 2))) + 1e-8
        x = x * (target_rms / current_rms)

    sos_all, groups, lp_sos = _cached_gammatone_filterbank(
        int(fs_in), int(n_channels), int(n_groups), float(f_low), float(f_high)
    )
    if use_gpu:
        grp_means = _gammatone_rectified_groups_torch(
            x, sos_all, groups, power=float(power), device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
        )
        band_envs: list[np.ndarray] = []
        for gi in range(len(groups)):
            env_lp = sosfiltfilt(lp_sos, grp_means[gi]).astype(np.float32)
            env_64 = resample_signal(env_lp, fs_in, fs_out)
            band_envs.append(zscore_channels(env_64))
        return np.stack(band_envs, axis=1).astype(np.float32)

    band_envs = []
    for idx in groups:
        grp_acc: np.ndarray | None = None
        for ch_i in idx:
            sub = sosfilt(sos_all[ch_i], x)
            rect = np.maximum(sub, 0.0) ** float(power)
            grp_acc = rect if grp_acc is None else (grp_acc + rect)
        assert grp_acc is not None
        grp_mean = (grp_acc / float(len(idx))).astype(np.float32)
        env_lp = sosfiltfilt(lp_sos, grp_mean).astype(np.float32)
        env_64 = resample_signal(env_lp, fs_in, fs_out)
        band_envs.append(zscore_channels(env_64))

    return np.stack(band_envs, axis=1).astype(np.float32)


def extract_trial_multiband_envelopes(
    audio_files: dict[int, dict[str, Any]],
    audio_layout: dict[str, Any],
    timing: TrialTimingInfo,
    fs_out: int = TARGET_FS,
    align_mode: str = "legacy",
    n_channels: int = DEFAULT_GAMMATONE_CHANNELS,
    n_groups: int = DEFAULT_GAMMATONE_GROUPS,
) -> list[np.ndarray]:
    """Slice attendable speakers 1-4 (preserving legacy alignment & RMS eq) and extract `(T, n_groups)` bands."""
    if align_mode not in ("legacy", "anchor_pad", "abs_time_pad"):
        raise ValueError(f"Unknown align_mode '{align_mode}'")
    attendable = sorted(
        [spk for spk in audio_layout["speakers"] if spk.get("attendable", True)],
        key=lambda x: int(x["speaker"]),
    )
    anchor_unix = timing.anchor_unix
    trial_end_sec = timing.overlap_sec

    raw_waveforms: list[tuple[np.ndarray, int, int]] = []
    for spk in attendable:
        spk_n = int(spk["speaker"])
        dev_id = spk.get("device")
        audio_t0, _ = get_audio_device_start_unix(dev_id, timing)
        ainfo = audio_files[spk_n]
        wav = ainfo["waveform"]
        sr = int(ainfo["sample_rate"])

        raw_i0 = int(round((anchor_unix - audio_t0) * sr))
        raw_i1 = int(round((anchor_unix + trial_end_sec - audio_t0) * sr))
        i0 = max(0, raw_i0)
        i1 = min(len(wav), raw_i1) if align_mode == "abs_time_pad" else raw_i1
        pad_left = max(0, -raw_i0) if align_mode in ("anchor_pad", "abs_time_pad") else 0
        seg = wav[i0:max(i0, i1)]
        raw_waveforms.append((seg, sr, pad_left))

    valid_rms = [
        float(np.sqrt(np.mean(w.astype(np.float64) ** 2)))
        for w, _, _ in raw_waveforms
        if len(w) > 0
    ]
    trial_target_rms = float(np.mean(valid_rms)) if valid_rms else 1.0
    total_len = max(1, int(round(trial_end_sec * fs_out)))

    envs: list[np.ndarray] = []
    for w, sr, pad_left in raw_waveforms:
        if align_mode == "legacy":
            env = extract_gammatone_subband_envelopes(
                w,
                fs_in=sr,
                target_rms=trial_target_rms,
                fs_out=fs_out,
                n_channels=n_channels,
                n_groups=n_groups,
            )
            envs.append(env)
            continue

        if len(w) == 0:
            envs.append(np.zeros((total_len, n_groups), dtype=np.float32))
            continue
        env_valid = extract_gammatone_subband_envelopes(
            w,
            fs_in=sr,
            target_rms=trial_target_rms,
            fs_out=fs_out,
            n_channels=n_channels,
            n_groups=n_groups,
        )
        start_idx = max(0, int(round((pad_left / float(sr)) * fs_out)))
        grid = np.zeros((total_len, n_groups), dtype=np.float32)
        n_copy = min(len(env_valid), max(0, total_len - start_idx))
        if n_copy > 0:
            grid[start_idx : start_idx + n_copy] = env_valid[:n_copy]
        envs.append(grid)
    return envs


def quantile_match_multiband_candidates(A_mb: np.ndarray, chunk: int = 1000) -> np.ndarray:
    """Apply `quantile_match_candidates` independently per frequency band on `(N, K, T, M)`."""
    if A_mb.ndim != 4:
        raise ValueError(f"Expected 4D (N, K, T, M) array, got shape {A_mb.shape}")
    N, K, T, M = A_mb.shape
    out = np.empty((N, K, T, M), dtype=np.float32)
    for m in range(M):
        out[:, :, :, m] = quantile_match_candidates(A_mb[:, :, :, m], chunk=chunk)
    return out


def smooth_band_mask(
    freqs_hz: np.ndarray,
    low_hz: float = 4.0,
    high_hz: float = 8.0,
    taper_hz: float = 1.0,
) -> np.ndarray:
    """Smooth raised-cosine frequency mask on `[low_hz - taper_hz, high_hz + taper_hz]` with 0 at DC."""
    f = np.asarray(freqs_hz, dtype=np.float64)
    w = np.zeros_like(f, dtype=np.float64)
    lo0 = low_hz - taper_hz
    hi1 = high_hz + taper_hz
    w[(f >= low_hz) & (f <= high_hz)] = 1.0
    if taper_hz > 0.0:
        in_up = (f > lo0) & (f < low_hz)
        w[in_up] = 0.5 * (1.0 - np.cos(np.pi * (f[in_up] - lo0) / taper_hz))
        in_dn = (f > high_hz) & (f < hi1)
        w[in_dn] = 0.5 * (1.0 + np.cos(np.pi * (f[in_dn] - high_hz) / taper_hz))
    w[f <= 0.0] = 0.0
    return w


def equalize_modulation_4_8_hz(
    A_mb: np.ndarray,
    *,
    fs: float = float(TARGET_FS),
    low_hz: float = 4.0,
    high_hz: float = 8.0,
    taper_hz: float = 1.0,
) -> np.ndarray:
    """Equalize 4-8 Hz modulation Fourier magnitudes across the K candidates per window & band, preserving phase."""
    if A_mb.ndim != 4:
        raise ValueError(f"Expected 4D (N, K, T, M) array, got shape {A_mb.shape}")
    N, K, T, M = A_mb.shape
    x = np.transpose(A_mb.astype(np.float64), (0, 3, 1, 2))  # (N, M, K, T)
    Z = np.fft.rfft(x, axis=-1)
    freqs = np.fft.rfftfreq(T, d=1.0 / float(fs))
    w = smooth_band_mask(freqs, low_hz=low_hz, high_hz=high_hz, taper_hz=taper_hz)[None, None, None, :]

    mag = np.abs(Z)
    phase = np.where(mag > 1e-12, Z / np.maximum(mag, 1e-12), 0.0 + 0.0j)
    mag_target = mag.mean(axis=2, keepdims=True)
    mag_new = (1.0 - w) * mag + w * mag_target
    x_eq = np.fft.irfft(mag_new * phase, n=T, axis=-1)
    return np.transpose(x_eq, (0, 2, 3, 1)).astype(np.float32)


def make_multiband_candidate_bank(
    data: dict[str, Any],
    construction: str = "qmatch",
    n_cand: int = N_SPEAKERS,
    equalize_mod_4_8: bool = False,
) -> dict[str, Any]:
    """Assemble `(N, K, T, M)` multi-band candidate bank with optional 4-8 Hz mod equalization -> per-band `qmatch`."""
    if construction not in ("raw", "qmatch"):
        raise ValueError(f"Multi-band bank supports 'raw' or 'qmatch', got '{construction}'")
    A = np.stack([data["audio"][k] for k in range(n_cand)], axis=1).astype(np.float32)
    if A.ndim != 4:
        raise ValueError(f"Expected 4D stacked audio (N, K, T, M), got shape {A.shape}")
    if equalize_mod_4_8:
        A = equalize_modulation_4_8_hz(A, fs=float(TARGET_FS), low_hz=4.0, high_hz=8.0, taper_hz=1.0)
    if construction == "qmatch":
        A = quantile_match_multiband_candidates(A)
    tag = "_modeq4_8" if equalize_mod_4_8 else ""
    return {
        "construction": f"{construction}{tag}_mb{A.shape[-1]}",
        "A": np.ascontiguousarray(A, dtype=np.float32),
        "pos": data["att_idxs"].astype(np.int64),
        "spk_meaningful": True,
        "n_bands": int(A.shape[-1]),
    }


def audio_only_probe_multiband(
    bank: dict[str, Any],
    groups: np.ndarray,
    n_splits: int = 5,
    seed: int = 42,
) -> dict[str, Any]:
    """GroupKFold logistic shortcut probe on concatenated `shape_features` across all frequency bands."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GroupKFold
    from sklearn.preprocessing import StandardScaler

    A_mb, labels = bank["A"], bank["pos"]
    N, K, T, M = A_mb.shape
    feats = [shape_features(A_mb[:, :, :, m].reshape(N * K, T)) for m in range(M)]
    X = np.concatenate(feats, axis=1)
    y = np.zeros(N * K, dtype=np.int64)
    y[np.arange(N) * K + labels] = 1
    g = np.repeat(groups, K)

    oof = np.zeros(N * K, dtype=np.float64)
    for tr, te in GroupKFold(n_splits=n_splits).split(X, y, groups=g):
        sc = StandardScaler().fit(X[tr])
        clf = LogisticRegression(max_iter=2000, random_state=seed).fit(sc.transform(X[tr]), y[tr])
        oof[te] = clf.predict_proba(sc.transform(X[te]))[:, 1]

    preds = oof.reshape(N, K).argmax(1)
    acc = float((preds == labels).mean())
    return {
        "construction": bank["construction"],
        "accuracy": acc,
        "chance_level": 1.0 / K,
        "passed_shortcut_gate": acc <= 0.28,
        "n_windows": int(N),
        "n_candidates": int(K),
        "n_bands": int(M),
        "n_splits": int(n_splits),
        "seed": int(seed),
    }
