"""Render listenable Option 2 probability-weighted EEG-steered audio demos for MAESTRO trials.

Runs the causal Mode B streaming runtime (`sosfilt_zi` + `rolling_30s` + `legacy` alignment)
on selected trials (default: 3 high-confidence correct trials selected from `predictions_mode_b.csv`),
tracks strictly causal EWMA speaker probabilities `p_ewma[k]` (`alpha=0.5`), and applies smooth
sample-level gain steering:

    target_gain[k] = g_min + (g_max - g_min) * p_ewma[k]

Gains are ramped smoothly over `--ramp-ms` (default 150 ms) using a first-order causal smoother
so there are zero clicks or pumping artifacts. Writes for each trial:
- `raw_mixture.wav`     : all 4 candidate speakers mixed equally (0 dB)
- `eeg_steered.wav`     : causal Option 2 probability-weighted EEG-steered mix
- `oracle_attended.wav` : ground-truth attended speaker reference alone
"""
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
import sys
from typing import Any

import numpy as np
import pandas as pd
import soundfile as sf
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data.audio_loader import load_trial_audio_files  # noqa: E402
from src.data.dataset_access import fetch_json_file  # noqa: E402
from src.data.hf_streaming import DEFAULT_REPO_ID, get_default_cache_dir  # noqa: E402
from src.data.trial_loader import load_eeg_trial, load_metadata_bundle, load_timing_json  # noqa: E402
from src.deployment.confidence_gain import (  # noqa: E402
    VALID_CONFIDENCE_MODES,
    ConfidenceGainConfig,
    ConfidenceGainController,
)
from src.deployment.h1b_runtime import lock_and_load_h1b_checkpoints  # noqa: E402
from src.deployment.streaming_runtime import BoundedInferenceQueue, ModeBStreamingRuntime  # noqa: E402
from src.deployment.streaming_simulator import build_trial_packet_schedule, replay_trial_packets  # noqa: E402
from src.preprocessing.audio_preprocessing import AUDIO_FS_RAW, N_SPEAKERS  # noqa: E402
from src.synchronization.clock_alignment import get_audio_device_start_unix  # noqa: E402
from src.synchronization.timing_parser import parse_timing_json  # noqa: E402

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("render_eeg_steered_audio")


def apply_smooth_option2_gain_steering(
    streams_kn: np.ndarray,
    decision_times_sec: list[float],
    ewma_probs_list: list[np.ndarray],
    *,
    target_gains_list: list[np.ndarray] | None = None,
    fs_hz: int = AUDIO_FS_RAW,
    g_min: float = 0.15,
    g_max: float = 1.80,
    sharpen_power: float = 1.0,
    ramp_ms: float = 150.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Mix 4 candidate streams with strictly causal Option 2 smoothed probability-weighted gains.

    Args:
        streams_kn: `(4, N)` aligned 16 kHz speaker waveforms.
        decision_times_sec: ascending emission times (e.g. `[10, 15, 20, 25, 30]`).
        ewma_probs_list: matching list of `(4,)` causal EWMA speaker probabilities.
        fs_hz: audio sample rate (16000 Hz).
        g_min: background gain floor when `p=0`.
        g_max: attended speaker gain ceiling when `p=1`.
        ramp_ms: first-order smoothing time constant for click-free transitions.

    Returns:
        `(raw_mix, steered_mix, gain_envelope_kn)` all float32.
    """
    if streams_kn.ndim != 2 or streams_kn.shape[0] != N_SPEAKERS:
        raise ValueError(f"Expected ({N_SPEAKERS}, N) streams, got {streams_kn.shape}")
    if len(decision_times_sec) != len(ewma_probs_list):
        raise ValueError("decision_times_sec and ewma_probs_list must have equal length")

    n_samp = streams_kn.shape[1]
    raw_mix = streams_kn.mean(axis=0).astype(np.float64)

    # Piecewise-constant target gain schedule (uniform prior 0.25 before first window finishes)
    target_g = np.empty((N_SPEAKERS, n_samp), dtype=np.float64)
    p_init = np.full(N_SPEAKERS, 1.0 / N_SPEAKERS, dtype=np.float64)
    g_init = g_min + (g_max - g_min) * p_init
    target_g[:, :] = g_init[:, None]

    for idx_d, (t_sec, p_vec) in enumerate(sorted(zip(decision_times_sec, ewma_probs_list), key=lambda x: x[0])):
        i0 = int(round(float(t_sec) * fs_hz))
        if i0 >= n_samp:
            continue
        i0 = max(0, i0)
        if target_gains_list is not None:
            g_new = np.asarray(target_gains_list[idx_d], dtype=np.float64).reshape(N_SPEAKERS)
        else:
            p = np.asarray(p_vec, dtype=np.float64).reshape(N_SPEAKERS)
            p = np.clip(p, 0.0, 1.0)
            if sharpen_power != 1.0:
                p = np.power(np.maximum(p, 1e-12), float(sharpen_power))
            s = p.sum()
            p = p / s if s > 0 else p_init
            g_new = g_min + (g_max - g_min) * p
        target_g[:, i0:] = g_new[:, None]

    # Causal first-order exponential gain smoother (click-free, zero future lookahead)
    if ramp_ms > 0.0:
        tau_samp = max(1.0, (ramp_ms / 1000.0) * fs_hz)
        alpha = 1.0 - float(np.exp(-1.0 / tau_samp))
        smooth_g = np.empty_like(target_g)
        cur = target_g[:, 0].copy()
        # Vectorized chunked update isn't needed for 480k samples? Actually loop in blocks of 64 (4ms) is super fast & click-free.
        block = 64
        alpha_b = 1.0 - float(np.exp(-block / tau_samp))
        for b0 in range(0, n_samp, block):
            b1 = min(n_samp, b0 + block)
            tgt_b = target_g[:, b0]
            cur = cur + alpha_b * (tgt_b - cur)
            smooth_g[:, b0:b1] = cur[:, None]
    else:
        smooth_g = target_g

    # Normalize mixer scale by mean-equal factor so overall loudness stays comparable to raw_mix
    steered_mix = np.sum(smooth_g * streams_kn.astype(np.float64), axis=0) / float(N_SPEAKERS)
    return raw_mix.astype(np.float32), steered_mix.astype(np.float32), smooth_g.astype(np.float32)


def _select_demo_trials(
    pred_csv: Path,
    n_correct: int = 3,
    n_incorrect: int = 1,
) -> list[dict[str, Any]]:
    df = pd.read_csv(pred_csv)
    grp = []
    for (sid, tid, fold), g in df.groupby(["subject_id", "content_tid", "fold"], sort=False):
        n_win = len(g)
        n_hit = int(g["correct"].sum())
        last_ewma_ok = int(g.sort_values("win_pos_in_trial").iloc[-1]["ewma_pred_speaker"] == g.iloc[0]["true_speaker"])
        grp.append({
            "sid": str(sid),
            "tid": str(tid),
            "fold": int(fold),
            "true_speaker": int(g.iloc[0]["true_speaker"]),
            "n_windows": n_win,
            "n_correct_windows": n_hit,
            "ewma_30s_correct": last_ewma_ok,
        })
    gdf = pd.DataFrame(grp)
    # Pick diverse subjects among high-accuracy correct trials (preferring 5/5 then 4/5 windows)
    ok_df = gdf[(gdf["ewma_30s_correct"] == 1)].sort_values(
        ["n_correct_windows", "sid", "tid"], ascending=[False, True, True]
    )
    chosen: list[dict[str, Any]] = []
    seen_sids: set[str] = set()
    for _, row in ok_df.iterrows():
        if len(chosen) >= n_correct:
            break
        if row["sid"] in seen_sids:
            continue
        seen_sids.add(row["sid"])
        chosen.append(row.to_dict())

    if n_incorrect > 0:
        bad_df = gdf[(gdf["ewma_30s_correct"] == 0)].sort_values(
            ["n_correct_windows", "sid", "tid"], ascending=[True, True, True]
        )
        for _, row in bad_df.iterrows():
            if len(chosen) >= n_correct + n_incorrect:
                break
            if row["sid"] in seen_sids:
                continue
            seen_sids.add(row["sid"])
            chosen.append(row.to_dict())
    return chosen


def main() -> None:
    p = argparse.ArgumentParser(description="Render smooth Option 2 EEG-steered audio demos.")
    p.add_argument("--ckpt-dir", required=True)
    p.add_argument("--pred-csv", required=True, help="predictions_mode_b.csv from Mode B R2 run")
    p.add_argument("--cache-dir", default="/kaggle/working/maestro_cache")
    p.add_argument("--out-dir", default="/kaggle/working/eeg_steered_audio_demos")
    p.add_argument("--n-correct", type=int, default=3)
    p.add_argument("--n-incorrect", type=int, default=1)
    p.add_argument("--confidence-mode", default="hybrid", choices=list(VALID_CONFIDENCE_MODES))
    p.add_argument("--margin-low", type=float, default=0.12)
    p.add_argument("--margin-high", type=float, default=0.35)
    p.add_argument("--hyst-high", type=float, default=0.45)
    p.add_argument("--hyst-low", type=float, default=0.30)
    p.add_argument("--ent-low", type=float, default=0.05)
    p.add_argument("--ent-high", type=float, default=0.30)
    p.add_argument("--g-min", type=float, default=0.03)
    p.add_argument("--g-max", type=float, default=3.00)
    p.add_argument("--sharpen-power", type=float, default=4.0, help="Exponent >1 sharpens soft EEG probs for stronger boost/suppression.")
    p.add_argument("--ramp-ms", type=float, default=150.0)
    p.add_argument("--hop-sec", type=float, default=1.0, help="Sliding-window confidence update interval in seconds (e.g. 1.0 or 0.5).")
    p.add_argument("--ewma-alpha", type=float, default=0.25)
    p.add_argument("--align-mode", default="legacy", choices=["legacy", "abs_time_pad"])
    p.add_argument("--norm-mode", default="rolling_30s")
    p.add_argument("--equalize-input-rms", action="store_true", help="RMS-equalize all 4 speakers to 0 dB before mixing.")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--repo-id", default=DEFAULT_REPO_ID)
    args = p.parse_args()

    cdir = get_default_cache_dir(args.cache_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    dev = torch.device(args.device)

    selected = _select_demo_trials(Path(args.pred_csv), n_correct=args.n_correct, n_incorrect=args.n_incorrect)
    if not selected:
        raise RuntimeError("No demo trials selected from predictions_mode_b.csv")
    logger.info("Selected %d demo trials: %s", len(selected), [(t["sid"], t["tid"], t["ewma_30s_correct"]) for t in selected])

    meta = load_metadata_bundle(repo_id=args.repo_id, cache_dir=cdir)
    audio_layout = meta.get("audio_layout") or fetch_json_file("metadata/audio_layout.json", repo_id=args.repo_id, cache_dir=cdir)
    audio_manifest = fetch_json_file("metadata/audio_manifest.json", repo_id=args.repo_id, cache_dir=cdir)
    attendable = sorted(
        [spk for spk in audio_layout["speakers"] if spk.get("attendable", True)],
        key=lambda x: int(x["speaker"]),
    )

    needed_folds = sorted({int(t["fold"]) for t in selected})
    models, _ = lock_and_load_h1b_checkpoints(args.ckpt_dir, dev, folds=needed_folds)
    q = BoundedInferenceQueue(
        models, dev, maxsize=16, overflow_policy="block", ewma_alpha=args.ewma_alpha,
        checkpoint_policy="fold_lookup", start_worker=False,
    )

    summaries: list[dict[str, Any]] = []
    for t in selected:
        sid, tid, fold, y_spk = t["sid"], t["tid"], int(t["fold"]), int(t["true_speaker"])
        tinfo = parse_timing_json(load_timing_json(sid, tid, repo_id=args.repo_id, cache_dir=cdir))
        eeg_d = load_eeg_trial(sid, tid, repo_id=args.repo_id, cache_dir=cdir)
        afiles = load_trial_audio_files(tid, audio_manifest, repo_id=args.repo_id, cache_dir=cdir)

        rt = ModeBStreamingRuntime(
            q, ch_names=eeg_d["ch_names"], norm_mode=args.norm_mode, gammatone_backend="cpu", hop_sec=args.hop_sec
        )
        pkts = build_trial_packet_schedule(
            eeg_raw=eeg_d["eeg_raw"],
            t_sec=eeg_d["t_sec"],
            audio_files=afiles,
            audio_layout=audio_layout,
            timing=tinfo,
            eeg_chunk_ms=500.0,
            audio_chunk_ms=500.0,
            pre_anchor_warmup_sec=0.5,
            align_mode=args.align_mode,
        )
        evs = replay_trial_packets(
            rt,
            pkts,
            session_id=f"{sid}_{tid}",
            anchor_unix=tinfo.anchor_unix,
            fold=fold,
            base_global_window_index=0,
            pace_mode="fast",
            flush_on_complete=True,
        )

        # Run causal confidence-controlled gain controller directly on emitted canonical_probs
        ctrl = ConfidenceGainController(
            ConfidenceGainConfig(
                mode=args.confidence_mode,
                n_speakers=N_SPEAKERS,
                ewma_alpha=args.ewma_alpha,
                g_min=args.g_min,
                g_max=args.g_max,
                sharpen_power=args.sharpen_power,
                margin_low=args.margin_low,
                margin_high=args.margin_high,
                ent_low=args.ent_low,
                ent_high=args.ent_high,
                hyst_high=args.hyst_high,
                hyst_low=args.hyst_low,
            )
        )
        d_times: list[float] = []
        ewma_probs: list[np.ndarray] = []
        target_gains_list: list[np.ndarray] = []
        ctrl_trace: list[dict[str, Any]] = []
        for ev in evs:
            step_out = ctrl.step(np.asarray(ev.canonical_probs, dtype=np.float64))
            d_times.append(float(ev.window_end_sec))
            ewma_probs.append(step_out["p_ewma"])
            target_gains_list.append(step_out["target_gains"])
            ctrl_trace.append({
                "t_sec": round(float(ev.window_end_sec), 1),
                "probs": [round(float(x), 3) for x in step_out["p_ewma"]],
                "pred_spk": int(np.argmax(step_out["p_ewma"])),
                "margin": round(float(step_out["margin"]), 3),
                "confidence": round(float(step_out["confidence"]), 3),
                "locked_spk": None if step_out["locked_speaker"] is None else int(step_out["locked_speaker"]),
                "abstained": bool(step_out["abstained"]),
                "gains": [round(float(x), 3) for x in step_out["target_gains"]],
            })

        # Extract aligned 30s 16 kHz candidate audio streams (legacy alignment matching Mode B)
        dur_sec = float(min(tinfo.overlap_sec, 30.0))
        target_len = int(round(dur_sec * AUDIO_FS_RAW))
        streams = []
        for spk in attendable:
            spk_n = int(spk["speaker"])
            a_t0, _ = get_audio_device_start_unix(spk.get("device"), tinfo)
            wav = np.asarray(afiles[spk_n]["waveform"], dtype=np.float64).reshape(-1)
            raw_i0 = int(round((tinfo.anchor_unix - a_t0) * AUDIO_FS_RAW))
            i0 = max(0, raw_i0)
            seg = wav[i0 : min(len(wav), i0 + target_len)]
            if seg.shape[0] < target_len:
                seg = np.concatenate([seg, np.zeros(target_len - seg.shape[0], dtype=np.float64)])
            streams.append(seg[:target_len])
        streams_kn = np.stack(streams, axis=0)
        if args.equalize_input_rms:
            rms_k = np.sqrt(np.mean(streams_kn ** 2, axis=1, keepdims=True))
            mean_rms = float(np.mean(rms_k))
            streams_kn = streams_kn * (mean_rms / np.maximum(rms_k, 1e-9))

        raw_mix, steered_mix, gain_env = apply_smooth_option2_gain_steering(
            streams_kn, d_times, ewma_probs,
            target_gains_list=target_gains_list,
            fs_hz=AUDIO_FS_RAW, g_min=args.g_min, g_max=args.g_max,
            sharpen_power=args.sharpen_power, ramp_ms=args.ramp_ms,
        )
        oracle = streams_kn[y_spk].astype(np.float32)

        # Shared peak normalization so raw vs steered loudness comparison is fair (headroom 0.95)
        peak = float(max(np.max(np.abs(raw_mix)), np.max(np.abs(steered_mix)), np.max(np.abs(oracle)), 1e-9))
        scale = 0.95 / peak
        raw_out = (raw_mix * scale).astype(np.float32)
        steered_out = (steered_mix * scale).astype(np.float32)
        oracle_out = (oracle * scale).astype(np.float32)

        # Also compute simple SNR improvement metric: attended RMS vs interferers RMS in steered mix
        att_sig = gain_env[y_spk] * streams_kn[y_spk]
        int_sig = sum(gain_env[k] * streams_kn[k] for k in range(N_SPEAKERS) if k != y_spk)
        att_raw = streams_kn[y_spk]
        int_raw = sum(streams_kn[k] for k in range(N_SPEAKERS) if k != y_spk)
        # Measure over steered portion (t >= 10s)
        i10 = min(target_len - 1, 10 * AUDIO_FS_RAW)
        sir_raw_db = 20.0 * np.log10((np.sqrt(np.mean(att_raw[i10:] ** 2)) + 1e-9) / (np.sqrt(np.mean(int_raw[i10:] ** 2)) + 1e-9))
        sir_steered_db = 20.0 * np.log10((np.sqrt(np.mean(att_sig[i10:] ** 2)) + 1e-9) / (np.sqrt(np.mean(int_sig[i10:] ** 2)) + 1e-9))

        label = "correct" if t["ewma_30s_correct"] == 1 else "incorrect"
        tdir = out_dir / f"{sid}_{tid}_{label}"
        tdir.mkdir(parents=True, exist_ok=True)
        sf.write(str(tdir / "raw_mixture.wav"), raw_out, AUDIO_FS_RAW)
        sf.write(str(tdir / "eeg_steered.wav"), steered_out, AUDIO_FS_RAW)
        sf.write(str(tdir / "oracle_attended.wav"), oracle_out, AUDIO_FS_RAW)

        rec = {
            **t,
            "folder": str(tdir),
            "sir_raw_db_10_30s": round(float(sir_raw_db), 2),
            "sir_steered_db_10_30s": round(float(sir_steered_db), 2),
            "delta_sir_db": round(float(sir_steered_db - sir_raw_db), 2),
            "confidence_mode": args.confidence_mode,
            "n_switches": ctrl.n_switches,
            "window_ewma_probs": ctrl_trace,
        }
        summaries.append(rec)
        logger.info(
            "Rendered %s (%s) | true_spk=%d | SIR: raw=%.2f dB -> steered=%.2f dB (delta=%+.2f dB)",
            tdir.name, label, y_spk, sir_raw_db, sir_steered_db, sir_steered_db - sir_raw_db,
        )

    (out_dir / "demo_summary.json").write_text(json.dumps(summaries, indent=2), encoding="utf-8")
    logger.info("DONE rendering %d EEG-steered demos -> %s", len(summaries), out_dir)


if __name__ == "__main__":
    main()
