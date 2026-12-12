"""Read-only forensic diagnostic & A0-A7 controlled ablation runner for Mode A vs Mode B.

Does NOT modify any production files (`causal_dsp.py`, `streaming_runtime.py`, etc.).
Can run:
1. `--dsp-only`: fast local/CPU waveform, phase, resampler, and full-pipeline delay audit.
2. `--run-ablations`: controlled A0..A7 + Decision-Causal evaluation on MAESTRO (R1 or R2).
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
from scipy.signal import butter, filtfilt, iirnotch, sosfilt, sosfiltfilt

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.audio_loader import load_trial_audio_files  # noqa: E402
from src.data.dataset_access import fetch_json_file  # noqa: E402
from src.data.hf_streaming import DEFAULT_REPO_ID, get_default_cache_dir  # noqa: E402
from src.data.maestro_builder import window_trial_arrays  # noqa: E402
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
from src.preprocessing.eeg_preprocessing import resample_signal, zscore_channels  # noqa: E402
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
from src.deployment.h1b_runtime import FROZEN_H1B_CHANNELS, lock_and_load_h1b_checkpoints  # noqa: E402
from src.preprocessing.montage import filter_reference_subset_eeg  # noqa: E402
from src.splits.official_split_loader import load_within_splits  # noqa: E402
from src.synchronization.clock_alignment import get_audio_device_start_unix, map_eeg_to_unix  # noqa: E402
from src.synchronization.timing_parser import parse_timing_json  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)-7s | %(message)s")
logger = logging.getLogger("forensic_mode_b")


def _xcorr_lag_ms(sig: np.ndarray, ref: np.ndarray, fs: int = TARGET_FS, max_lag_sec: float = 0.35) -> tuple[float, float]:
    """Return `(lag_ms_sig_minus_ref, max_pearson_r)`."""
    x = np.asarray(sig, dtype=np.float64) - np.mean(sig)
    r = np.asarray(ref, dtype=np.float64) - np.mean(ref)
    nx = np.linalg.norm(x)
    nr = np.linalg.norm(r)
    if nx < 1e-12 or nr < 1e-12:
        return 0.0, 0.0
    max_lag = int(round(max_lag_sec * fs))
    best_lag = 0
    best_corr = -1e18
    for lag in range(-max_lag, max_lag + 1):
        if lag >= 0:
            c = float(np.dot(x[lag:], r[: len(x) - lag])) / (nx * nr)
        else:
            c = float(np.dot(x[: len(x) + lag], r[-lag:])) / (nx * nr)
        if c > best_corr:
            best_corr = c
            best_lag = lag
    return 1000.0 * float(best_lag) / float(fs), float(best_corr)


def run_dsp_forensic_audit() -> dict[str, Any]:
    """Run Investigations A, B, C, D on deterministic multi-frequency signals."""
    # 1. Investigation B: StatefulPolyphaseResampler vs resample_poly
    dur_sec = 10.0
    n_500 = int(round(dur_sec * EEG_FS_RAW))
    t_500 = np.arange(n_500, dtype=np.float64) / float(EEG_FS_RAW)
    sig_500 = (
        np.sin(2 * np.pi * 2.0 * t_500)
        + 0.7 * np.sin(2 * np.pi * 6.0 * t_500)
        + 0.4 * np.sin(2 * np.pi * 15.0 * t_500)
    )[:, None]
    y_ref_poly = resample_signal(sig_500.astype(np.float32), EEG_FS_RAW, TARGET_FS)[:, 0]
    resamp = StatefulPolyphaseResampler(EEG_FS_RAW, TARGET_FS, n_channels=1)
    y_causal_poly = resamp.process(sig_500)[:, 0]
    # Check chunk-size invariance (10ms vs 100ms vs full)
    resamp_c = StatefulPolyphaseResampler(EEG_FS_RAW, TARGET_FS, n_channels=1)
    chunks_c = [resamp_c.process(sig_500[i : i + 25]) for i in range(0, n_500, 25)]
    y_chunked = np.concatenate(chunks_c, axis=0)[:, 0]
    chunk_max_diff = float(np.max(np.abs(y_causal_poly - y_chunked)))
    lag_resamp_ms, corr_resamp_shifted = _xcorr_lag_ms(y_causal_poly[64:-64], y_ref_poly[64:-64])
    corr_resamp_zero = float(np.corrcoef(y_causal_poly[64:-64], y_ref_poly[64:-64])[0, 1])

    # 2. Investigation A: EEG Filtering (Mode A sosfiltfilt vs Mode B sosfilt) across frequencies
    eeg_freqs = [1.0, 2.0, 4.0, 6.0, 8.0, 10.0, 20.0]
    eeg_freq_rows = []
    b_n, a_n = iirnotch(60.0 / (EEG_FS_RAW / 2.0), Q=30)
    sos_bp = butter(4, [1.0 / (EEG_FS_RAW / 2.0), 40.0 / (EEG_FS_RAW / 2.0)], btype="band", output="sos")
    for f_hz in eeg_freqs:
        s_in = np.tile(np.sin(2 * np.pi * f_hz * t_500)[:, None], (1, 6))
        # Mode A
        y_a = filtfilt(b_n, a_n, s_in, axis=0)
        y_a = sosfiltfilt(sos_bp, y_a, axis=0)
        y_a64 = resample_signal(y_a.astype(np.float32), EEG_FS_RAW, TARGET_FS)[:, 0]
        # Mode B
        ep = StatefulCausalEEGPreprocessor()
        y_b64 = ep.process_chunk(s_in, emit_64hz=True)[:, 0]
        sl = slice(192, 576)  # steady state [3s..9s]
        lag_ms, r_shifted = _xcorr_lag_ms(y_b64[sl], y_a64[sl], max_lag_sec=0.45)
        r_zero = float(np.corrcoef(y_b64[sl], y_a64[sl])[0, 1])
        amp_ratio = float(np.std(y_b64[sl]) / max(1e-12, np.std(y_a64[sl])))
        eeg_freq_rows.append({
            "freq_hz": f_hz,
            "zero_lag_corr_mode_a_vs_b": round(r_zero, 4),
            "lag_b_minus_a_ms": round(lag_ms, 2),
            "shifted_corr": round(r_shifted, 4),
            "amp_ratio_b_over_a": round(amp_ratio, 4),
        })

    # 3. Investigation D: Complete-path differential delay (EEG vs 8-band Audio AFTER full pipeline)
    dur_d = 12.0
    n_d500 = int(round(dur_d * EEG_FS_RAW))
    n_d16k = int(round(dur_d * AUDIO_FS_RAW))
    t_d500 = np.arange(n_d500, dtype=np.float64) / float(EEG_FS_RAW)
    t_d16k = np.arange(n_d16k, dtype=np.float64) / float(AUDIO_FS_RAW)
    carriers = sum(np.sin(2 * np.pi * fc * t_d16k) for fc in (150.0, 400.0, 900.0, 1800.0, 3200.0))

    sos_all, groups, lp_sos = _cached_gammatone_filterbank(
        AUDIO_FS_RAW, DEFAULT_GAMMATONE_CHANNELS, DEFAULT_GAMMATONE_GROUPS, DEFAULT_F_LOW_HZ, DEFAULT_F_HIGH_HZ
    )
    diff_rows = []
    for f_mod in (2.0, 4.0):
        mod_500 = np.sin(2 * np.pi * f_mod * t_d500)
        mod_16k = 0.5 * (1.0 + np.sin(2 * np.pi * f_mod * t_d16k))
        # Give spatial gradient across channels so CAR doesn't cancel
        eeg_in = mod_500[:, None] * np.array([[1.0, 0.5, 0.2, -0.2, -0.5, -1.0]])
        aud_in = np.tile((carriers * mod_16k)[None, :], (4, 1))

        # Mode A full path
        ya_eeg = filtfilt(b_n, a_n, eeg_in, axis=0)
        ya_eeg = sosfiltfilt(sos_bp, ya_eeg, axis=0)
        ya_eeg = ya_eeg - ya_eeg.mean(axis=1, keepdims=True)
        ya_eeg64 = zscore_channels(resample_signal(ya_eeg.astype(np.float32), EEG_FS_RAW, TARGET_FS))

        # Mode B full path
        ep = StatefulCausalEEGPreprocessor()
        yb_eeg_raw = ep.process_chunk(eeg_in, emit_64hz=True)
        yb_eeg_w, _ = ep.finalize_window(yb_eeg_raw[-640:], end_sample_64=len(yb_eeg_raw))

        ap = StatefulCausalGammatonePreprocessor()
        yb_aud_raw = ap.process_synchronized_chunk(aud_in, emit_64hz=True)
        yb_aud_w = ap.finalize_candidate_windows([x[-640:] for x in yb_aud_raw])
        A_b = quantile_match_multiband_candidates(
            equalize_modulation_4_8_hz(yb_aud_w[None, ...], fs=float(TARGET_FS), low_hz=4.0, high_hz=8.0, taper_hz=1.0)
        )[0, 0]  # (640, 8)

        # Mode A audio
        band_a = []
        for idx in groups:
            acc = sum(np.maximum(sosfilt(sos_all[ci], aud_in[0]), 0.0) ** DEFAULT_POWER_COMPRESS for ci in idx) / len(idx)
            env_lp = sosfiltfilt(lp_sos, acc).astype(np.float32)
            band_a.append(zscore_channels(resample_signal(env_lp, AUDIO_FS_RAW, TARGET_FS)))
        A_a_raw = np.stack(band_a, axis=1)[-640:]  # (640, 8)
        A_a = quantile_match_multiband_candidates(
            equalize_modulation_4_8_hz(np.tile(A_a_raw[None, None, ...], (1, 4, 1, 1)), fs=float(TARGET_FS), low_hz=4.0, high_hz=8.0, taper_hz=1.0)
        )[0, 0]

        t_64 = np.arange(640, dtype=np.float64) / float(TARGET_FS)
        ref_sin = np.sin(2 * np.pi * f_mod * t_64)
        # Compare steady-state slice [128:576] of the 10s window
        sl = slice(128, 576)
        lag_a_eeg, _ = _xcorr_lag_ms(ya_eeg64[-640:][sl, 0], ref_sin[sl])
        lag_b_eeg, _ = _xcorr_lag_ms(yb_eeg_w[sl, 0], ref_sin[sl])
        diffs_a = [round(_xcorr_lag_ms(A_a[sl, b], ref_sin[sl])[0] - lag_a_eeg, 2) for b in range(8)]
        diffs_b = [round(_xcorr_lag_ms(A_b[sl, b], ref_sin[sl])[0] - lag_b_eeg, 2) for b in range(8)]
        diff_rows.append({
            "mod_hz": f_mod,
            "mode_a_audio_minus_eeg_ms_by_band": diffs_a,
            "mode_b_audio_minus_eeg_ms_by_band": diffs_b,
        })

    return {
        "resampler_audit": {
            "chunk_invariance_max_diff": chunk_max_diff,
            "causal_vs_resample_poly_zero_lag_corr": round(corr_resamp_zero, 6),
            "causal_vs_resample_poly_lag_ms": round(lag_resamp_ms, 2),
            "causal_vs_resample_poly_shifted_corr": round(corr_resamp_shifted, 6),
        },
        "eeg_filter_freq_audit": eeg_freq_rows,
        "full_pipeline_differential_delay": diff_rows,
    }


def _extract_mode_a_eeg(eeg_raw, ch_names, t_sec, timing, align_mode="legacy", norm_full=True):
    eeg_unix = map_eeg_to_unix(t_sec, timing)
    mask = (eeg_unix >= timing.anchor_unix) & (eeg_unix <= timing.anchor_unix + timing.overlap_sec)
    eeg_filtered, _, _, _ = filter_reference_subset_eeg(
        eeg_raw, ch_names, montage=FROZEN_H1B_CHANNELS, fs_in=EEG_FS_RAW, ref_mode="good_subset_car", bad_ch_policy="keep"
    )
    if not norm_full:
        # Un-normalized CAR + bandpass via re-running without final zscore isn't exposed; zscore_channels is idempotent on windows
        pass
    eeg_64 = resample_signal(eeg_filtered[mask], EEG_FS_RAW, TARGET_FS)
    return eeg_64[:1920]


def _extract_causal_eeg(eeg_raw, ch_names, t_sec, timing, warmup_sec=0.5, norm_mode="rolling_30s"):
    ep = StatefulCausalEEGPreprocessor(ch_names=ch_names, norm_mode=norm_mode)
    eeg_unix = map_eeg_to_unix(t_sec, timing)
    pre_mask = (eeg_unix >= timing.anchor_unix - warmup_sec) & (eeg_unix < timing.anchor_unix)
    act_mask = (eeg_unix >= timing.anchor_unix) & (eeg_unix <= timing.anchor_unix + timing.overlap_sec)
    if np.any(pre_mask):
        ep.process_chunk(eeg_raw[pre_mask], emit_64hz=False)
    eeg_64_raw = ep.process_chunk(eeg_raw[act_mask], emit_64hz=True)
    return ep, eeg_64_raw


def _extract_mode_a_audio(afiles, audio_layout, timing, align_mode="legacy"):
    from src.preprocessing.multiband_audio import extract_trial_multiband_envelopes
    envs = extract_trial_multiband_envelopes(afiles, audio_layout, timing, fs_out=TARGET_FS, align_mode=align_mode)
    return [e[:1920] for e in envs]


def _extract_causal_audio(afiles, audio_layout, timing, warmup_sec=0.5, align_mode="legacy", norm_mode="rolling_30s"):
    ap = StatefulCausalGammatonePreprocessor(norm_mode=norm_mode)
    attendable = sorted([s for s in audio_layout["speakers"] if s.get("attendable", True)], key=lambda x: int(x["speaker"]))
    streams_pre, streams_act = [], []
    for spk in attendable:
        audio_t0, _ = get_audio_device_start_unix(spk.get("device"), timing)
        wav = np.asarray(afiles[int(spk["speaker"])]["waveform"], dtype=np.float64).reshape(-1)
        sr = int(afiles[int(spk["speaker"])]["sample_rate"])
        raw_i0 = int(round((timing.anchor_unix - audio_t0) * sr))
        raw_i1 = raw_i0 + int(round(timing.overlap_sec * sr))
        if align_mode == "legacy":
            i0 = max(0, raw_i0)
            pre = np.zeros(0, dtype=np.float64)
            act = wav[i0 : max(i0, raw_i1)]
        else:
            warm_i0 = max(0, int(round((timing.anchor_unix - warmup_sec - audio_t0) * sr)))
            pre = wav[warm_i0 : max(warm_i0, raw_i0)]
            act = wav[max(0, raw_i0) : max(0, min(len(wav), raw_i1))]
        streams_pre.append(pre)
        streams_act.append(act)
    min_pre = min(len(p) for p in streams_pre)
    if min_pre > 0:
        ap.process_synchronized_chunk(np.stack([p[-min_pre:] for p in streams_pre], axis=0), emit_64hz=False)
    min_act = min(len(a) for a in streams_act)
    aud_64_raw = ap.process_synchronized_chunk(np.stack([a[:min_act] for a in streams_act], axis=0), emit_64hz=True)
    return ap, aud_64_raw


@torch.inference_mode()
def run_ablation_suite(args: argparse.Namespace) -> dict[str, Any]:
    """Run controlled A0..A7 + Decision-Causal (DC) ablations on selected MAESTRO trials."""
    import importlib.util
    p27 = ROOT / "scripts" / "27_realtime_replay.py"
    spec = importlib.util.spec_from_file_location("m27_ab", str(p27))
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

    # Conditions: (eeg_causal, aud_causal, norm_causal, align_mode, decision_causal)
    conds = {
        "A0_mode_a": (False, False, False, "legacy", False),
        "A1_causal_eeg": (True, False, False, "legacy", False),
        "A2_causal_audio": (False, True, False, "legacy", False),
        "A3_causal_norm": (False, False, True, "legacy", False),
        "A4_abs_time_pad": (False, False, False, "abs_time_pad", False),
        "A5_causal_eeg_aud": (True, True, False, "legacy", False),
        "A6_causal_all_legacy": (True, True, True, "legacy", False),
        "A7_mode_b": (True, True, True, "abs_time_pad", False),
        "DC_decision_causal": (False, False, False, "legacy", True),
    }
    stats = {k: {"correct": 0, "total": 0, "by_pos": [0]*5, "tot_pos": [0]*5} for k in conds}

    for item in selected:
        sid, tid, att_idx, f_num, g_t = item["sid"], item["tid"], item["att_idx"], item["fold"], item["global_trial_idx"]
        tinfo = parse_timing_json(load_timing_json(sid, tid, repo_id=args.repo_id, cache_dir=cdir))
        eeg_d = load_eeg_trial(sid, tid, repo_id=args.repo_id, cache_dir=cdir)
        afiles = load_trial_audio_files(tid, audio_manifest, repo_id=args.repo_id, cache_dir=cdir)
        model = models[f_num]
        model.eval()

        for cname, (e_c, a_c, n_c, al_m, dc_m) in conds.items():
            if dc_m:
                # Decision-causal: at each T in [10, 15, 20, 25, 30]s, use ONLY samples <= T with centered filtfilt + zscore
                eeg_unix = map_eeg_to_unix(eeg_d["t_sec"], tinfo)
                for w_pos in range(5):
                    t_end = tinfo.anchor_unix + 10.0 + 5.0 * w_pos
                    m_e = (eeg_unix >= tinfo.anchor_unix) & (eeg_unix <= t_end)
                    e_filt, _, _, _ = filter_reference_subset_eeg(
                        eeg_d["eeg_raw"][m_e], eeg_d["ch_names"], montage=FROZEN_H1B_CHANNELS,
                        fs_in=EEG_FS_RAW, ref_mode="good_subset_car", bad_ch_policy="keep",
                    )
                    e64 = resample_signal(e_filt, EEG_FS_RAW, TARGET_FS)[-640:]
                    # Audio prefix <= t_end
                    from src.synchronization.timing_parser import TrialTimingInfo
                    t_sub = TrialTimingInfo(
                        anchor_unix=tinfo.anchor_unix, end_unix=t_end, overlap_sec=10.0 + 5.0 * w_pos,
                        eeg_first_sample_unix=tinfo.eeg_first_sample_unix, eeg_t0_internal_sec=tinfo.eeg_t0_internal_sec,
                        audio_t0_unix=tinfo.audio_t0_unix, audio_devices=tinfo.audio_devices,
                    )
                    a_envs = _extract_mode_a_audio(afiles, meta["audio_layout"], t_sub, align_mode=al_m)
                    aud_w = np.stack([a[-640:] for a in a_envs], axis=0)
                    A_eq = equalize_modulation_4_8_hz(aud_w[None, ...], fs=float(TARGET_FS), low_hz=4.0, high_hz=8.0, taper_hz=1.0)
                    A_qm = quantile_match_multiband_candidates(A_eq)[0]
                    g_w = g_t * 5 + w_pos
                    perm = np.random.default_rng(g_w).permutation(4).astype(np.int64)
                    true_slot = int(np.where(perm == att_idx)[0][0])
                    eeg_t = torch.from_numpy(e64[None, ...].astype(np.float32)).to(device)
                    aud_t = [torch.from_numpy(A_qm[perm[k]][None, ...].astype(np.float32)).to(device) for k in range(4)]
                    perm_t = torch.from_numpy(perm[None, :]).to(device)
                    pred = int(torch.argmax(model(eeg=eeg_t, audio=aud_t, spk_of_slot=perm_t)["logits"], dim=-1).item())
                    stats[cname]["correct"] += int(pred == true_slot)
                    stats[cname]["total"] += 1
                    stats[cname]["by_pos"][w_pos] += int(pred == true_slot)
                    stats[cname]["tot_pos"][w_pos] += 1
                continue

            if e_c:
                ep, e64_raw = _extract_causal_eeg(eeg_d["eeg_raw"], eeg_d["ch_names"], eeg_d["t_sec"], tinfo)
            else:
                e64_off = _extract_mode_a_eeg(eeg_d["eeg_raw"], eeg_d["ch_names"], eeg_d["t_sec"], tinfo, align_mode=al_m)

            if a_c:
                ap, a64_raw = _extract_causal_audio(afiles, meta["audio_layout"], tinfo, align_mode=al_m)
            else:
                a64_off = _extract_mode_a_audio(afiles, meta["audio_layout"], tinfo, align_mode=al_m)

            norm_e = CausalOnlineNormalizer(6, mode="rolling_30s")
            norm_a = [CausalOnlineNormalizer(8, mode="rolling_30s") for _ in range(4)]
            for w_pos in range(5):
                s0, s1 = w_pos * 320, w_pos * 320 + 640
                h0 = 0 if w_pos == 0 else (s1 - 320)
                if e_c:
                    raw_ew = e64_raw[s0:s1]
                    if n_c:
                        eeg_w, _ = ep.finalize_window(raw_ew, new_hop_64hz_tc=e64_raw[h0:s1], end_sample_64=s1)
                    else:
                        car_all, _, _ = ep.apply_causal_car(e64_raw[:1920], at_sample_500=(1920 * 500) // 64)
                        eeg_w = zscore_channels(car_all)[s0:s1]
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
                pred = int(torch.argmax(model(eeg=eeg_t, audio=aud_t, spk_of_slot=perm_t)["logits"], dim=-1).item())
                stats[cname]["correct"] += int(pred == true_slot)
                stats[cname]["total"] += 1
                stats[cname]["by_pos"][w_pos] += int(pred == true_slot)
                stats[cname]["tot_pos"][w_pos] += 1

    summary = {}
    for cname, st in stats.items():
        summary[cname] = {
            "acc_10s": round(st["correct"] / max(1, st["total"]), 4),
            "n_windows": st["total"],
            "acc_by_pos": [round(st["by_pos"][i] / max(1, st["tot_pos"][i]), 4) for i in range(5)],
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
    res = {"dsp_audit": run_dsp_forensic_audit()}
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
