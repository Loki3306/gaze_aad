"""Read-only forensic diagnostic & A0-A7 controlled ablation runner for Mode A vs Mode B.

Does NOT modify any production files (`causal_dsp.py`, `streaming_runtime.py`, etc.).
Can run:
1. Default (`--dsp-only`): analytical frequency/phase/group-delay + non-periodic broadband chirp delay audit.
2. `--run-ablations`: controlled A0..A7 + Decision-Causal evaluation on MAESTRO (R1 or R2) with A0 parity gate.
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import torch
from scipy.signal import butter, chirp, filtfilt, freqz, iirnotch, sosfilt, sosfiltfilt, sosfreqz

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.audio_loader import load_trial_audio_files  # noqa: E402
from src.data.dataset_access import fetch_json_file  # noqa: E402
from src.data.hf_streaming import DEFAULT_REPO_ID, get_default_cache_dir  # noqa: E402
from src.data.trial_loader import load_eeg_trial, load_metadata_bundle, load_timing_json  # noqa: E402
from src.deployment.causal_dsp import (  # noqa: E402
    AUDIO_FS_RAW,
    EEG_FS_RAW,
    TARGET_FS,
    CausalOnlineNormalizer,
    StatefulCausalEEGPreprocessor,
    StatefulCausalGammatonePreprocessor,
    StatefulPolyphaseResampler,
)
from src.deployment.h1b_runtime import (  # noqa: E402
    FROZEN_H1B_CHANNELS,
    H1bOfflineRuntime,
    lock_and_load_h1b_checkpoints,
)
from src.deployment.streaming_runtime import BoundedInferenceQueue, ModeBStreamingRuntime  # noqa: E402
from src.deployment.streaming_simulator import build_trial_packet_schedule  # noqa: E402
from src.preprocessing.eeg_preprocessing import detect_bad_channels, resample_signal, zscore_channels  # noqa: E402
from src.preprocessing.montage import select_eeg_channels  # noqa: E402
from src.preprocessing.multiband_audio import (  # noqa: E402
    DEFAULT_F_HIGH_HZ,
    DEFAULT_F_LOW_HZ,
    DEFAULT_GAMMATONE_CHANNELS,
    DEFAULT_GAMMATONE_GROUPS,
    DEFAULT_POWER_COMPRESS,
    _cached_gammatone_filterbank,
    equalize_modulation_4_8_hz,
    quantile_match_multiband_candidates,
)
from src.splits.official_split_loader import load_within_splits  # noqa: E402
from src.synchronization.clock_alignment import get_audio_device_start_unix, map_eeg_to_unix  # noqa: E402
from src.synchronization.timing_parser import parse_timing_json  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)-7s | %(message)s")
logger = logging.getLogger("forensic_mode_b")


def _chirp_lag_ms(sig: np.ndarray, ref: np.ndarray, fs: int = TARGET_FS, max_lag_sec: float = 0.35) -> tuple[float, float]:
    """Overlap-normalized cross-correlation lag on non-periodic signals `(lag_ms_sig_minus_ref, max_r)`."""
    x_full = np.asarray(sig, dtype=np.float64)
    r_full = np.asarray(ref, dtype=np.float64)
    max_lag = int(round(max_lag_sec * fs))
    best_lag = 0
    best_corr = -1e18
    for lag in range(-max_lag, max_lag + 1):
        if lag >= 0:
            xs, rs = x_full[lag:], r_full[: len(x_full) - lag]
        else:
            xs, rs = x_full[: len(x_full) + lag], r_full[-lag:]
        if len(xs) < 16:
            continue
        xs_c = xs - np.mean(xs)
        rs_c = rs - np.mean(rs)
        denom = np.linalg.norm(xs_c) * np.linalg.norm(rs_c)
        if denom < 1e-12:
            continue
        c = float(np.dot(xs_c, rs_c) / denom)
        if c > best_corr:
            best_corr = c
            best_lag = lag
    return 1000.0 * float(best_lag) / float(fs), float(best_corr)


def run_dsp_forensic_audit() -> dict[str, Any]:
    """Analytical frequency-response / unwrapped group-delay + non-periodic broadband chirp audit."""
    # 1. Resampler audit with broadband chirp
    dur_sec = 10.0
    n_500 = int(round(dur_sec * EEG_FS_RAW))
    t_500 = np.arange(n_500, dtype=np.float64) / float(EEG_FS_RAW)
    env_win = np.hanning(n_500)
    sig_500 = (chirp(t_500, f0=1.5, f1=25.0, t1=dur_sec, method="linear") * env_win)[:, None]

    y_ref_poly = resample_signal(sig_500.astype(np.float32), EEG_FS_RAW, TARGET_FS)[:, 0]
    resamp = StatefulPolyphaseResampler(EEG_FS_RAW, TARGET_FS, n_channels=1)
    y_causal_poly = resamp.process(sig_500)[:, 0]
    resamp_c = StatefulPolyphaseResampler(EEG_FS_RAW, TARGET_FS, n_channels=1)
    y_chunked = np.concatenate([resamp_c.process(sig_500[i : i + 25]) for i in range(0, n_500, 25)], axis=0)[:, 0]
    chunk_max_diff = float(np.max(np.abs(y_causal_poly - y_chunked)))
    lag_resamp_ms, corr_resamp_shifted = _chirp_lag_ms(y_causal_poly[64:-64], y_ref_poly[64:-64])
    corr_resamp_zero = float(np.corrcoef(y_causal_poly[64:-64], y_ref_poly[64:-64])[0, 1])

    # 2. Analytical frequency response + unwrapped group delay of Mode B causal EEG IIR vs Mode A zero-phase
    b_n, a_n = iirnotch(60.0 / (EEG_FS_RAW / 2.0), Q=30)
    sos_bp = butter(4, [1.0 / (EEG_FS_RAW / 2.0), 40.0 / (EEG_FS_RAW / 2.0)], btype="band", output="sos")
    freqs_grid = np.linspace(0.5, 45.0, 900)
    _, h_notch = freqz(b_n, a_n, worN=freqs_grid, fs=EEG_FS_RAW)
    _, h_bp = sosfreqz(sos_bp, worN=freqs_grid, fs=EEG_FS_RAW)
    h_causal = h_notch * h_bp
    phase_unwrap = np.unwrap(np.angle(h_causal))
    dw = 2.0 * np.pi * (freqs_grid[1] - freqs_grid[0])
    gd_sec = -np.gradient(phase_unwrap, dw)  # analytical group delay (s)

    eeg_freq_rows = []
    for f_hz in (1.0, 2.0, 4.0, 6.0, 8.0, 10.0, 20.0):
        idx = int(np.argmin(np.abs(freqs_grid - f_hz)))
        ph_rad = float(phase_unwrap[idx])
        # Effective phase delay = -phase / (2*pi*f) in ms (positive = lag, negative = lead)
        phase_delay_ms = -1000.0 * ph_rad / (2.0 * np.pi * f_hz)
        # Mode A applies sosfiltfilt (|H|^2, 0 phase); Mode B applies sosfilt (|H|, ph_rad)
        mag_b = float(np.abs(h_causal[idx]))
        mag_a = mag_b ** 2
        eeg_freq_rows.append({
            "freq_hz": f_hz,
            "causal_phase_rad": round(ph_rad, 4),
            "causal_phase_delay_ms": round(phase_delay_ms, 2),
            "causal_group_delay_ms": round(float(gd_sec[idx]) * 1000.0, 2),
            "zero_lag_cos_phase": round(float(np.cos(ph_rad)), 4),
            "amp_ratio_b_over_a": round(mag_b / max(1e-12, mag_a), 4),
        })

    # 3. Non-periodic broadband chirp end-to-end differential delay (Audio minus EEG)
    dur_d = 12.0
    n_d500 = int(round(dur_d * EEG_FS_RAW))
    n_d16k = int(round(dur_d * AUDIO_FS_RAW))
    t_d500 = np.arange(n_d500, dtype=np.float64) / float(EEG_FS_RAW)
    t_d16k = np.arange(n_d16k, dtype=np.float64) / float(AUDIO_FS_RAW)
    # Non-periodic 1.5 -> 8.0 Hz AM chirp envelope
    mod_500 = chirp(t_d500, f0=1.5, f1=8.0, t1=dur_d, method="linear") * np.hanning(n_d500)
    mod_16k = 0.5 * (1.0 + chirp(t_d16k, f0=1.5, f1=8.0, t1=dur_d, method="linear") * np.hanning(n_d16k))
    carriers = sum(np.sin(2 * np.pi * fc * t_d16k) for fc in (150.0, 400.0, 900.0, 1800.0, 3200.0))

    eeg_in = mod_500[:, None] * np.array([[1.0, 0.5, 0.2, -0.2, -0.5, -1.0]])
    aud_in = np.tile((carriers * mod_16k)[None, :], (4, 1))

    # Mode A path
    ya_eeg = filtfilt(b_n, a_n, eeg_in, axis=0)
    ya_eeg = sosfiltfilt(sos_bp, ya_eeg, axis=0)
    ya_eeg = ya_eeg - ya_eeg.mean(axis=1, keepdims=True)
    ya_eeg64 = zscore_channels(resample_signal(ya_eeg.astype(np.float32), EEG_FS_RAW, TARGET_FS))[-640:]

    sos_all, groups, lp_sos = _cached_gammatone_filterbank(
        AUDIO_FS_RAW, DEFAULT_GAMMATONE_CHANNELS, DEFAULT_GAMMATONE_GROUPS, DEFAULT_F_LOW_HZ, DEFAULT_F_HIGH_HZ
    )
    band_a = []
    for idx in groups:
        acc = sum(np.maximum(sosfilt(sos_all[ci], aud_in[0]), 0.0) ** DEFAULT_POWER_COMPRESS for ci in idx) / len(idx)
        env_lp = sosfiltfilt(lp_sos, acc).astype(np.float32)
        band_a.append(zscore_channels(resample_signal(env_lp, AUDIO_FS_RAW, TARGET_FS)))
    A_a = np.stack(band_a, axis=1)[-640:]

    # Mode B path
    ep = StatefulCausalEEGPreprocessor()
    yb_eeg_raw = ep.process_chunk(eeg_in, emit_64hz=True)
    yb_eeg_w, _ = ep.finalize_window(yb_eeg_raw[-640:], end_sample_64=len(yb_eeg_raw))

    ap = StatefulCausalGammatonePreprocessor()
    yb_aud_raw = ap.process_synchronized_chunk(aud_in, emit_64hz=True)
    yb_aud_w = ap.finalize_candidate_windows([x[-640:] for x in yb_aud_raw])

    diffs_a = [_chirp_lag_ms(A_a[:, b], ya_eeg64[:, 0])[0] for b in range(8)]
    diffs_b = [_chirp_lag_ms(yb_aud_w[0, :, b], yb_eeg_w[:, 0])[0] for b in range(8)]

    return {
        "resampler_audit": {
            "chunk_invariance_max_diff": chunk_max_diff,
            "causal_vs_resample_poly_zero_lag_corr": round(corr_resamp_zero, 6),
            "causal_vs_resample_poly_lag_ms": round(lag_resamp_ms, 2),
            "causal_vs_resample_poly_shifted_corr": round(corr_resamp_shifted, 6),
        },
        "eeg_filter_freq_audit": eeg_freq_rows,
        "broadband_chirp_differential_delay_ms": {
            "mode_a_audio_minus_eeg_by_band": [round(v, 2) for v in diffs_a],
            "mode_b_audio_minus_eeg_by_band": [round(v, 2) for v in diffs_b],
        },
    }


def _pad_to_len(arr: np.ndarray, target_len: int) -> np.ndarray:
    if arr.shape[0] >= target_len:
        return arr[:target_len]
    pad_n = target_len - arr.shape[0]
    pad_shape = (pad_n, *arr.shape[1:])
    return np.concatenate([arr, np.zeros(pad_shape, dtype=arr.dtype)], axis=0)


def _extract_mode_a_eeg(
    eeg_raw: np.ndarray,
    ch_names: list[str],
    t_sec: np.ndarray,
    timing: Any,
    *,
    norm_full: bool = True,
) -> np.ndarray:
    """Mode A EEG preprocessing with optional `norm_full=False` to expose pre-normalized 64 Hz CAR EEG."""
    eeg_sub, selected_channels = select_eeg_channels(eeg_raw, ch_names, FROZEN_H1B_CHANNELS)
    eeg = eeg_sub.astype(np.float64)
    b, a = iirnotch(60.0 / (EEG_FS_RAW / 2.0), Q=30)
    eeg = filtfilt(b, a, eeg, axis=0)
    nyq = EEG_FS_RAW / 2.0
    sos = butter(4, [1.0 / nyq, 40.0 / nyq], btype="band", output="sos")
    eeg = sosfiltfilt(sos, eeg, axis=0)
    bads = detect_bad_channels(eeg, selected_channels)
    good_idx = [i for i, ch in enumerate(selected_channels) if ch not in set(bads)]
    if len(good_idx) >= 2:
        eeg = eeg - eeg[:, good_idx].mean(axis=1, keepdims=True)
    else:
        eeg = eeg - eeg.mean(axis=1, keepdims=True)
    eeg_tc = zscore_channels(eeg.astype(np.float32)) if norm_full else eeg.astype(np.float32)

    eeg_unix = map_eeg_to_unix(t_sec, timing)
    mask = (eeg_unix >= timing.anchor_unix) & (eeg_unix <= timing.anchor_unix + timing.overlap_sec)
    return resample_signal(eeg_tc[mask], EEG_FS_RAW, TARGET_FS)[:1920]


def _extract_mode_a_audio(
    audio_files: dict[int, dict[str, Any]],
    audio_layout: dict[str, Any],
    timing: Any,
    *,
    align_mode: str = "legacy",
    norm_full: bool = True,
) -> list[np.ndarray]:
    """Mode A Gammatone8 extraction matching `h1b_runtime.py` with optional `norm_full=False`."""
    attendable = sorted(
        [spk for spk in audio_layout["speakers"] if spk.get("attendable", True)],
        key=lambda x: int(x["speaker"]),
    )
    raw_waveforms: list[tuple[np.ndarray, int, int]] = []
    for spk in attendable:
        spk_n = int(spk["speaker"])
        audio_t0, _ = get_audio_device_start_unix(spk.get("device"), timing)
        ainfo = audio_files[spk_n]
        wav = ainfo["waveform"]
        sr = int(ainfo["sample_rate"])
        raw_i0 = int(round((timing.anchor_unix - audio_t0) * sr))
        raw_i1 = int(round((timing.anchor_unix + timing.overlap_sec - audio_t0) * sr))
        i0 = max(0, raw_i0)
        i1 = min(len(wav), raw_i1) if align_mode == "abs_time_pad" else raw_i1
        pad_left = max(0, -raw_i0) if align_mode == "abs_time_pad" else 0
        seg = wav[i0 : max(i0, i1)]
        raw_waveforms.append((seg, sr, pad_left))

    valid_rms = [float(np.sqrt(np.mean(w.astype(np.float64) ** 2))) for w, _, _ in raw_waveforms if len(w) > 0]
    trial_target_rms = float(np.mean(valid_rms)) if valid_rms else 1.0
    total_len = max(1, int(round(timing.overlap_sec * TARGET_FS)))

    envs: list[np.ndarray] = []
    for w, sr, pad_left in raw_waveforms:
        if len(w) == 0:
            envs.append(np.zeros((total_len, DEFAULT_GAMMATONE_GROUPS), dtype=np.float32))
            continue
        x = np.asarray(w, dtype=np.float64).reshape(-1)
        x = x * (trial_target_rms / (float(np.sqrt(np.mean(x ** 2))) + 1e-8))
        sos_all, groups, lp_sos = _cached_gammatone_filterbank(
            int(sr), DEFAULT_GAMMATONE_CHANNELS, DEFAULT_GAMMATONE_GROUPS, DEFAULT_F_LOW_HZ, DEFAULT_F_HIGH_HZ
        )
        band_envs = []
        for idx in groups:
            grp_acc = None
            for ch_i in idx:
                rect = np.maximum(sosfilt(sos_all[ch_i], x), 0.0) ** float(DEFAULT_POWER_COMPRESS)
                grp_acc = rect if grp_acc is None else (grp_acc + rect)
            assert grp_acc is not None
            env_lp = sosfiltfilt(lp_sos, (grp_acc / float(len(idx))).astype(np.float32)).astype(np.float32)
            env_64 = resample_signal(env_lp, int(sr), TARGET_FS)
            band_envs.append(zscore_channels(env_64) if norm_full else env_64)
        env_mat = np.stack(band_envs, axis=1).astype(np.float32)
        if align_mode == "legacy":
            envs.append(env_mat[:total_len])
        else:
            start_idx = max(0, int(round((pad_left / float(sr)) * TARGET_FS)))
            grid = np.zeros((total_len, DEFAULT_GAMMATONE_GROUPS), dtype=np.float32)
            n_copy = min(len(env_mat), max(0, total_len - start_idx))
            if n_copy > 0:
                grid[start_idx : start_idx + n_copy] = env_mat[:n_copy]
            envs.append(grid)
    return envs


def _extract_causal_eeg(eeg_raw, ch_names, t_sec, timing, warmup_sec=0.5, norm_mode="rolling_30s"):
    ep = StatefulCausalEEGPreprocessor(ch_names=ch_names, norm_mode=norm_mode)
    eeg_unix = map_eeg_to_unix(t_sec, timing)
    pre_mask = (eeg_unix >= timing.anchor_unix - warmup_sec) & (eeg_unix < timing.anchor_unix)
    act_mask = (eeg_unix >= timing.anchor_unix) & (eeg_unix <= timing.anchor_unix + timing.overlap_sec)
    if np.any(pre_mask):
        ep.process_chunk(eeg_raw[pre_mask], emit_64hz=False)
    eeg_act = eeg_raw[act_mask]
    # Process in decision horizons [0..10s], [10..15s], [15..20s], [20..25s], [25..30s] and snapshot bads at each endpoint
    milestones_500 = [5000, 7500, 10000, 12500, 15000]
    bads_by_pos: list[list[str]] = []
    chunks_64: list[np.ndarray] = []
    prev = 0
    for m_end in milestones_500:
        if prev < len(eeg_act):
            seg = eeg_act[prev : min(len(eeg_act), m_end)]
            if len(seg) > 0:
                chunks_64.append(ep.process_chunk(seg, emit_64hz=True))
            prev = min(len(eeg_act), m_end)
        bads_by_pos.append(ep._bad_tracker.detect_bads(at_sample_500=prev))
    if prev < len(eeg_act):
        chunks_64.append(ep.process_chunk(eeg_act[prev:], emit_64hz=True))
    eeg_64_raw = np.concatenate(chunks_64, axis=0) if chunks_64 else np.zeros((0, 6), dtype=np.float32)
    return ep, eeg_64_raw, bads_by_pos


def _extract_causal_audio_legacy(afiles, audio_layout, timing, norm_mode="rolling_30s", *, equalize_rms: bool = False):
    ap = StatefulCausalGammatonePreprocessor(norm_mode=norm_mode)
    attendable = sorted([s for s in audio_layout["speakers"] if s.get("attendable", True)], key=lambda x: int(x["speaker"]))
    streams_act = []
    for spk in attendable:
        audio_t0, _ = get_audio_device_start_unix(spk.get("device"), timing)
        wav = np.asarray(afiles[int(spk["speaker"])]["waveform"], dtype=np.float64).reshape(-1)
        sr = int(afiles[int(spk["speaker"])]["sample_rate"])
        raw_i0 = int(round((timing.anchor_unix - audio_t0) * sr))
        raw_i1 = raw_i0 + int(round(timing.overlap_sec * sr))
        i0 = max(0, raw_i0)
        streams_act.append(wav[i0 : max(i0, raw_i1)])
    if equalize_rms:
        valid_rms = [float(np.sqrt(np.mean(w ** 2))) for w in streams_act if len(w) > 0]
        target_rms = float(np.mean(valid_rms)) if valid_rms else 1.0
        streams_act = [w * (target_rms / (float(np.sqrt(np.mean(w ** 2))) + 1e-8)) if len(w) > 0 else w for w in streams_act]
    min_act = min(len(a) for a in streams_act)
    aud_64_raw = ap.process_synchronized_chunk(np.stack([a[:min_act] for a in streams_act], axis=0), emit_64hz=True)
    return ap, aud_64_raw


def _paired_cluster_bootstrap(
    corr_a: np.ndarray,
    corr_b: np.ndarray,
    group_ids: np.ndarray,
    *,
    n_boot: int = 1000,
    seed: int = 42,
) -> dict[str, Any]:
    """Paired trial/content-cluster bootstrap CI for `(corr_a - corr_b)`."""
    uniq = np.unique(group_ids)
    n_g = len(uniq)
    g_deltas = np.array([float(np.mean(corr_a[group_ids == u] - corr_b[group_ids == u])) for u in uniq], dtype=np.float64)
    obs = float(np.mean(g_deltas))
    rng = np.random.default_rng(seed)
    picks = rng.integers(0, n_g, size=(n_boot, n_g))
    boot = g_deltas[picks].mean(axis=1)
    return {
        "delta": round(obs, 4),
        "ci_low": round(float(np.percentile(boot, 2.5)), 4),
        "ci_high": round(float(np.percentile(boot, 97.5)), 4),
        "n_groups": int(n_g),
    }


@torch.inference_mode()
def run_ablation_suite(args: argparse.Namespace) -> dict[str, Any]:
    """Run controlled A0..A7 + Decision-Causal (DC) ablations with mandatory A0 parity gate."""
    import importlib.util

    p27 = ROOT / "scripts" / "27_realtime_replay.py"
    spec = importlib.util.spec_from_file_location("m27_ab", str(p27))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load {p27}")
    m27 = importlib.util.module_from_spec(spec)
    sys.modules["m27_ab"] = m27
    spec.loader.exec_module(m27)

    device = torch.device(args.device if (args.device != "cuda" or torch.cuda.is_available()) else "cpu")
    cdir = get_default_cache_dir(args.cache_dir)
    folds_meta = load_within_splits(cache_dir=cdir)
    tid_to_fold = {str(t): int(fm["fold"]) for fm in folds_meta for t in fm["test_trials"]}
    models, _ = lock_and_load_h1b_checkpoints(args.ckpt_dir, device=device, folds=[0, 1, 2, 3, 4])
    meta = load_metadata_bundle(repo_id=args.repo_id, cache_dir=cdir)
    audio_manifest = fetch_json_file("metadata/audio_manifest.json", repo_id=args.repo_id, cache_dir=cdir)
    trials_df = meta["trials"]
    trials_df = trials_df[trials_df["kind"] == "main"].copy()

    all_pairs = []
    g_tid = 0
    for s_int in range(1, 17):
        sid = f"S{s_int:02d}"
        for _, row in trials_df.iterrows():
            tid = str(row["trial_id"])
            all_pairs.append({
                "sid": sid, "subject_int": s_int, "tid": tid,
                "att_spk": int(row["attended_speaker"]), "att_idx": int(row["attended_speaker"]) - 1,
                "fold": tid_to_fold[tid], "global_trial_idx": g_tid,
            })
            g_tid += 1
    selected = m27._select_trials_for_tier(all_pairs, tier=args.tier)

    offline_rt = H1bOfflineRuntime(device=device, use_gpu_gammatone=False)
    conds = {
        "A0_mode_a": (False, False, False, "legacy", False, True),
        "A1_causal_eeg": (True, False, False, "legacy", False, True),
        "A2_causal_audio_rms_eq": (False, True, False, "legacy", False, True),
        "A2_causal_audio_no_rms": (False, True, False, "legacy", False, False),
        "A3_causal_norm": (False, False, True, "legacy", False, True),
        "A4_abs_time_pad": (False, False, False, "abs_time_pad", False, True),
        "A5_causal_eeg_aud": (True, True, False, "legacy", False, True),
        "A6_causal_all_legacy": (True, True, True, "legacy", False, False),
        "A7_legacy": (True, True, True, "legacy", False, False),
        "A7_abs_time_pad": (True, True, True, "abs_time_pad", False, False),
        "DC_decision_causal": (False, False, False, "legacy", True, True),
    }
    stats = {
        k: {
            "correct": 0, "total": 0, "by_pos": [0] * 5, "tot_pos": [0] * 5,
            "win_records": [], "corr_vec": [], "trial_vec": [],
        }
        for k in conds
    }
    alignment_audit_rows: list[dict[str, Any]] = []
    a0_max_logit_diff = 0.0
    a0_pred_matches = 0
    a0_total = 0

    for t_i, item in enumerate(selected):
        sid, tid, att_idx, f_num, g_t = item["sid"], item["tid"], item["att_idx"], item["fold"], item["global_trial_idx"]
        tinfo = parse_timing_json(load_timing_json(sid, tid, repo_id=args.repo_id, cache_dir=cdir))
        eeg_d = load_eeg_trial(sid, tid, repo_id=args.repo_id, cache_dir=cdir)
        afiles = load_trial_audio_files(tid, audio_manifest, repo_id=args.repo_id, cache_dir=cdir)
        model = models[f_num]
        model.eval()
        logger.info("Forensic ablation trial %d/%d (%s %s)", t_i + 1, len(selected), sid, tid)

        # Record per-stream audio_t0 - anchor offset and abs_time_pad zero-padding counts
        attendable = sorted([s for s in meta["audio_layout"]["speakers"] if s.get("attendable", True)], key=lambda x: int(x["speaker"]))
        stream_offsets = []
        for spk in attendable:
            audio_t0, _ = get_audio_device_start_unix(spk.get("device"), tinfo)
            sr = int(afiles[int(spk["speaker"])]["sample_rate"])
            raw_i0 = int(round((tinfo.anchor_unix - audio_t0) * sr))
            pad_left_16k = max(0, -raw_i0)
            stream_offsets.append({
                "speaker": int(spk["speaker"]),
                "audio_t0_minus_anchor_ms": round((audio_t0 - tinfo.anchor_unix) * 1000.0, 2),
                "pad_left_samples_16k": pad_left_16k,
                "pad_left_samples_64hz": round(pad_left_16k * 64.0 / float(sr), 2),
            })
        alignment_audit_rows.append({"sid": sid, "tid": tid, "streams": stream_offsets})

        # Reference Mode A runtime for strict A0 parity gate
        ref_prep = offline_rt.preprocess_raw_trial_timed(
            eeg_raw=eeg_d["eeg_raw"], ch_names=eeg_d["ch_names"], t_sec=eeg_d["t_sec"],
            audio_files=afiles, audio_layout=meta["audio_layout"], timing=tinfo, attended_speaker=item["att_spk"],
        )
        ref_w = ref_prep["windows"]

        # Cache per-trial intermediate features so A0..A6 don't recompute identical Gammatone/EEG passes
        trial_eeg_cache: dict[tuple[bool, bool], Any] = {}
        trial_aud_cache: dict[tuple[bool, bool, str, bool], Any] = {}

        for cname, (e_c, a_c, n_c, al_m, dc_m, rms_eq) in conds.items():
            if cname in ("A7_legacy", "A7_abs_time_pad"):
                # Faithful production Mode B execution via ModeBStreamingRuntime + build_trial_packet_schedule
                q = BoundedInferenceQueue(models, device, maxsize=64, overflow_policy="block", start_worker=False)
                rt_b = ModeBStreamingRuntime(q, ch_names=eeg_d["ch_names"], norm_mode="rolling_30s", gammatone_backend="cpu")
                pkts = build_trial_packet_schedule(
                    eeg_raw=eeg_d["eeg_raw"], t_sec=eeg_d["t_sec"], audio_files=afiles,
                    audio_layout=meta["audio_layout"], timing=tinfo, eeg_chunk_ms=100.0, audio_chunk_ms=100.0,
                    pre_anchor_warmup_sec=0.5, asynchronous_audio_streams=False, arrival_jitter_ms=0.0,
                    align_mode=al_m, seed=42 + g_t,
                )
                rt_b.start_session(
                    session_id=f"{sid}_{tid}", anchor_unix=tinfo.anchor_unix, fold=f_num,
                    base_global_window_index=g_t * 5,
                )
                for pkt in pkts:
                    if pkt.kind == "eeg":
                        rt_b.push_eeg_chunk(pkt.samples, pkt.start_unix)
                    elif pkt.kind == "audio_sync":
                        rt_b.push_synchronized_audio_chunks(pkt.samples, pkt.start_unix)
                    else:
                        rt_b.push_audio_chunk(pkt.stream_idx, pkt.samples, pkt.start_unix)
                while True:
                    ev = q.drain_one_sync()
                    if ev is None:
                        break
                    w_pos = ev.session_window_pos
                    true_slot = int(np.where(ev.perm_slot_to_spk == att_idx)[0][0])
                    is_ok = int(ev.pred_slot == true_slot)
                    stats[cname]["correct"] += is_ok
                    stats[cname]["total"] += 1
                    stats[cname]["by_pos"][w_pos] += is_ok
                    stats[cname]["tot_pos"][w_pos] += 1
                    stats[cname]["corr_vec"].append(is_ok)
                    stats[cname]["trial_vec"].append(g_t)
                    stats[cname]["win_records"].append({
                        "g_win": int(ev.global_window_index), "w_pos": int(w_pos),
                        "pred_slot": int(ev.pred_slot), "true_slot": true_slot, "correct": is_ok,
                        "logits": [round(float(v), 5) for v in ev.slot_logits],
                        "detected_bads": list(getattr(ev, "detected_bads", [])),
                    })
                continue

            if dc_m:
                # Decision-causal: include ALL available pre-anchor EEG history up to t_end (never > t_end)
                eeg_unix = map_eeg_to_unix(eeg_d["t_sec"], tinfo)
                for w_pos in range(5):
                    t_end = tinfo.anchor_unix + 10.0 + 5.0 * w_pos
                    m_prefix = eeg_unix <= t_end
                    m_active = (eeg_unix >= tinfo.anchor_unix) & (eeg_unix <= t_end)
                    n_active_500 = int(np.sum(m_active))
                    eeg_sub, sel_ch = select_eeg_channels(eeg_d["eeg_raw"][m_prefix], eeg_d["ch_names"], FROZEN_H1B_CHANNELS)
                    eeg_f = eeg_sub.astype(np.float64)
                    b_n, a_n = iirnotch(60.0 / (EEG_FS_RAW / 2.0), Q=30)
                    eeg_f = filtfilt(b_n, a_n, eeg_f, axis=0)
                    sos_bp = butter(4, [1.0 / (EEG_FS_RAW / 2.0), 40.0 / (EEG_FS_RAW / 2.0)], btype="band", output="sos")
                    eeg_f = sosfiltfilt(sos_bp, eeg_f, axis=0)
                    bads = detect_bad_channels(eeg_f, sel_ch)
                    good_idx = [i for i, ch in enumerate(sel_ch) if ch not in set(bads)]
                    eeg_f = eeg_f - (eeg_f[:, good_idx].mean(axis=1, keepdims=True) if len(good_idx) >= 2 else eeg_f.mean(axis=1, keepdims=True))
                    eeg_f_z = zscore_channels(eeg_f.astype(np.float32))
                    e64 = _pad_to_len(resample_signal(eeg_f_z[-n_active_500:], EEG_FS_RAW, TARGET_FS), 640)[-640:]

                    t_sub = replace(tinfo, end_unix=t_end, overlap_sec=10.0 + 5.0 * w_pos)
                    a_envs = _extract_mode_a_audio(afiles, meta["audio_layout"], t_sub, align_mode="legacy", norm_full=True)
                    aud_w = np.stack([_pad_to_len(a, 640)[-640:] for a in a_envs], axis=0)
                    A_eq = equalize_modulation_4_8_hz(aud_w[None, ...], fs=float(TARGET_FS), low_hz=4.0, high_hz=8.0, taper_hz=1.0)
                    A_qm = quantile_match_multiband_candidates(A_eq)[0]
                    g_w = g_t * 5 + w_pos
                    perm = np.random.default_rng(g_w).permutation(4).astype(np.int64)
                    true_slot = int(np.where(perm == att_idx)[0][0])
                    eeg_t = torch.from_numpy(e64[None, ...].astype(np.float32)).to(device)
                    aud_t = [torch.from_numpy(A_qm[perm[k]][None, ...].astype(np.float32)).to(device) for k in range(4)]
                    perm_t = torch.from_numpy(perm[None, :]).to(device)
                    logits_np = model(eeg=eeg_t, audio=aud_t, spk_of_slot=perm_t)["logits"].squeeze(0).detach().cpu().numpy()
                    pred = int(np.argmax(logits_np))
                    is_ok = int(pred == true_slot)
                    stats[cname]["correct"] += is_ok
                    stats[cname]["total"] += 1
                    stats[cname]["by_pos"][w_pos] += is_ok
                    stats[cname]["tot_pos"][w_pos] += 1
                    stats[cname]["corr_vec"].append(is_ok)
                    stats[cname]["trial_vec"].append(g_t)
                    stats[cname]["win_records"].append({
                        "g_win": g_w, "w_pos": w_pos, "pred_slot": pred, "true_slot": true_slot,
                        "correct": is_ok, "logits": [round(float(v), 5) for v in logits_np], "detected_bads": list(bads),
                    })
                continue

            # A0..A6
            norm_full_e = not (not e_c and n_c)
            norm_full_a = not (not a_c and n_c)
            ekey = (e_c, norm_full_e)
            if ekey not in trial_eeg_cache:
                if e_c:
                    trial_eeg_cache[ekey] = _extract_causal_eeg(eeg_d["eeg_raw"], eeg_d["ch_names"], eeg_d["t_sec"], tinfo)
                else:
                    trial_eeg_cache[ekey] = _extract_mode_a_eeg(
                        eeg_d["eeg_raw"], eeg_d["ch_names"], eeg_d["t_sec"], tinfo, norm_full=norm_full_e
                    )

            akey = (a_c, norm_full_a, al_m, rms_eq)
            if akey not in trial_aud_cache:
                if a_c:
                    trial_aud_cache[akey] = _extract_causal_audio_legacy(
                        afiles, meta["audio_layout"], tinfo, equalize_rms=rms_eq
                    )
                else:
                    trial_aud_cache[akey] = _extract_mode_a_audio(
                        afiles, meta["audio_layout"], tinfo, align_mode=al_m, norm_full=norm_full_a
                    )

            if e_c:
                ep, e_raw_seq, bads_by_pos = trial_eeg_cache[ekey]
                ep.normalizer.reset()
                e_len_src = e_raw_seq
            else:
                e_len_src = trial_eeg_cache[ekey]
                bads_by_pos = [[] for _ in range(5)]

            if a_c:
                ap, a_raw_seqs = trial_aud_cache[akey]
                for nr in ap.normalizers:
                    nr.reset()
                a_len_srcs = a_raw_seqs
            else:
                a_len_srcs = trial_aud_cache[akey]

            min_len = min(len(e_len_src), *(len(a) for a in a_len_srcs))
            e_aligned = _pad_to_len(e_len_src[:min_len], 1920)
            a_aligned = [_pad_to_len(a[:min_len], 1920) for a in a_len_srcs]
            if e_c:
                e64_raw = e_aligned
            else:
                e64_off = e_aligned
            if a_c:
                a64_raw = a_aligned
            else:
                a64_off = a_aligned

            norm_e = CausalOnlineNormalizer(6, mode="rolling_30s")
            norm_a = [CausalOnlineNormalizer(8, mode="rolling_30s") for _ in range(4)]
            for w_pos in range(5):
                s0, s1 = w_pos * 320, w_pos * 320 + 640
                h0 = 0 if w_pos == 0 else (s1 - 320)
                w_bads = bads_by_pos[w_pos]
                if e_c:
                    raw_ew = e64_raw[s0:s1]
                    good_idx = [i for i, ch in enumerate(ep.selected_channels) if ch not in set(w_bads)]
                    def _car_fn(arr_tc):
                        if len(good_idx) >= 2:
                            return (arr_tc - arr_tc[:, good_idx].mean(axis=1, keepdims=True)).astype(np.float32)
                        return (arr_tc - arr_tc.mean(axis=1, keepdims=True)).astype(np.float32)
                    if n_c:
                        ep.normalizer.update(_car_fn(e64_raw[h0:s1]))
                        eeg_w = ep.normalizer.normalize_window(_car_fn(raw_ew))
                    else:
                        eeg_w = zscore_channels(_car_fn(e64_raw[:1920]))[s0:s1]
                else:
                    if n_c:
                        norm_e.update(e64_off[h0:s1])
                        eeg_w = norm_e.normalize_window(e64_off[s0:s1])
                    else:
                        eeg_w = e64_off[s0:s1]

                if a_c:
                    raw_aws = [a64_raw[k][s0:s1] for k in range(4)]
                    if n_c:
                        aud_w = ap.finalize_candidate_windows(raw_aws, new_hops_ktm=[a64_raw[k][h0:s1] for k in range(4)])
                    else:
                        aud_w = np.stack([zscore_channels(a64_raw[k][:1920])[s0:s1] for k in range(4)], axis=0)
                else:
                    if n_c:
                        for k in range(4):
                            norm_a[k].update(a64_off[k][h0:s1])
                        aud_w = np.stack([norm_a[k].normalize_window(a64_off[k][s0:s1]) for k in range(4)], axis=0)
                    else:
                        aud_w = np.stack([a64_off[k][s0:s1] for k in range(4)], axis=0)

                A_eq = equalize_modulation_4_8_hz(aud_w[None, ...], fs=float(TARGET_FS), low_hz=4.0, high_hz=8.0, taper_hz=1.0)
                A_qm = quantile_match_multiband_candidates(A_eq)[0]
                g_w = g_t * 5 + w_pos
                perm = np.random.default_rng(g_w).permutation(4).astype(np.int64)
                true_slot = int(np.where(perm == att_idx)[0][0])
                eeg_t = torch.from_numpy(eeg_w[None, ...].astype(np.float32)).to(device)
                aud_t = [torch.from_numpy(A_qm[perm[k]][None, ...].astype(np.float32)).to(device) for k in range(4)]
                perm_t = torch.from_numpy(perm[None, :]).to(device)
                logits_np = model(eeg=eeg_t, audio=aud_t, spk_of_slot=perm_t)["logits"].squeeze(0).detach().cpu().numpy()
                pred = int(np.argmax(logits_np))

                if cname == "A0_mode_a":
                    ref_inf = offline_rt.infer_single_window_timed(
                        model, ref_w["eeg"][w_pos], np.stack([ref_w["audio"][k][w_pos] for k in range(4)], axis=0), perm
                    )
                    a0_max_logit_diff = max(a0_max_logit_diff, float(np.max(np.abs(logits_np - ref_inf["logits"]))))
                    a0_pred_matches += int(pred == ref_inf["pred_slot"])
                    a0_total += 1

                is_ok = int(pred == true_slot)
                stats[cname]["correct"] += is_ok
                stats[cname]["total"] += 1
                stats[cname]["by_pos"][w_pos] += is_ok
                stats[cname]["tot_pos"][w_pos] += 1
                stats[cname]["corr_vec"].append(is_ok)
                stats[cname]["trial_vec"].append(g_t)
                stats[cname]["win_records"].append({
                    "g_win": g_w, "w_pos": w_pos, "pred_slot": pred, "true_slot": true_slot,
                    "correct": is_ok, "logits": [round(float(v), 5) for v in logits_np], "detected_bads": list(w_bads),
                })

    if a0_total > 0 and (a0_max_logit_diff > 1e-4 or a0_pred_matches != a0_total):
        raise RuntimeError(
            f"A0 parity gate failed: max_logit_diff={a0_max_logit_diff:.3e}, pred_matches={a0_pred_matches}/{a0_total}"
        )

    def _cvec(name: str) -> np.ndarray:
        return np.asarray(stats[name]["corr_vec"], dtype=np.float64)

    def _tvec(name: str) -> np.ndarray:
        return np.asarray(stats[name]["trial_vec"], dtype=np.int64)

    paired_comparisons = {
        "A7_legacy_minus_A7_abs_time_pad": _paired_cluster_bootstrap(_cvec("A7_legacy"), _cvec("A7_abs_time_pad"), _tvec("A7_legacy")),
        "A0_minus_A7_abs_time_pad": _paired_cluster_bootstrap(_cvec("A0_mode_a"), _cvec("A7_abs_time_pad"), _tvec("A0_mode_a")),
        "A0_minus_A7_legacy": _paired_cluster_bootstrap(_cvec("A0_mode_a"), _cvec("A7_legacy"), _tvec("A0_mode_a")),
        "A2_rms_eq_minus_A2_no_rms": _paired_cluster_bootstrap(_cvec("A2_causal_audio_rms_eq"), _cvec("A2_causal_audio_no_rms"), _tvec("A2_causal_audio_rms_eq")),
    }

    summary = {
        "a0_parity_gate": {
            "n_windows": a0_total,
            "pred_agreement": a0_pred_matches / max(1, a0_total),
            "max_logit_abs_diff": a0_max_logit_diff,
        },
        "paired_trial_bootstrap_comparisons": paired_comparisons,
        "alignment_audit_sample": alignment_audit_rows[:10],
        "conditions": {
            cname: {
                "acc_10s": round(st["correct"] / max(1, st["total"]), 4),
                "n_windows": st["total"],
                "acc_by_pos": [round(st["by_pos"][i] / max(1, st["tot_pos"][i]), 4) for i in range(5)],
                "win_records": st["win_records"],
            }
            for cname, st in stats.items()
        },
    }
    return summary


def main() -> None:
    p = argparse.ArgumentParser(description="Forensic Mode A vs Mode B DSP & ablation diagnostic")
    p.add_argument("--run-ablations", action="store_true")
    p.add_argument("--ckpt-dir", type=str, default=None)
    p.add_argument("--tier", type=str, default="R1", choices=["R0", "R1", "R2"])
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--cache-dir", type=str, default=None)
    p.add_argument("--repo-id", type=str, default=DEFAULT_REPO_ID)
    p.add_argument("--out-json", type=str, default=None)
    args = p.parse_args()
    res: dict[str, Any] = {"dsp_audit": run_dsp_forensic_audit()}
    if args.run_ablations:
        if not args.ckpt_dir:
            raise ValueError("--ckpt-dir required with --run-ablations")
        res["ablations"] = run_ablation_suite(args)
    print(json.dumps(res, indent=2))
    if args.out_json:
        Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out_json).write_text(json.dumps(res, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
