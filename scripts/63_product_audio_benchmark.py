"""Product Audio Enhancement & Oracle Benchmark (Stage 4/5).

Evaluates:
  1. Oracle-selection benchmark (isolates controller + audio-routing path).
  2. Model-driven audio enhancement (`full_spatial_fused`, `ea_fallback_no_doa`, etc.).
  3. SI-SDR, Target-to-Interference Ratio (TIR), separated fallback/safety telemetry,
     switching latency, audio processing latency, and clipping rate.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.deployment.audio_controller import (
    AudioControllerConfig,
    ConfidenceAwareAudioController,
    compute_si_sdr_db,
    compute_target_to_interference_ratio_db,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(name)-7s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("product_audio_bench")


def benchmark_controller_on_predictions(
    probs_seq: np.ndarray,
    y_true: np.ndarray,
    *,
    n_candidates: int = 4,
    fs: int = 16000,
    hop_sec: float = 1.0,
    has_doa: bool = True,
    seed: int = 42,
) -> dict[str, Any]:
    """Simulate decoupled frame-level audio enhancement steered by `probs_seq`."""
    rng = np.random.default_rng(seed)
    ctrl = ConfidenceAwareAudioController(
        AudioControllerConfig(n_candidates=n_candidates, sample_rate_hz=fs)
    )
    frame_len = int(round(0.02 * fs))  # 20 ms audio frames
    frames_per_hop = max(1, int(round(hop_sec / 0.02)))

    si_sdr_raw_list: list[float] = []
    si_sdr_enh_list: list[float] = []
    tir_raw_list: list[float] = []
    tir_enh_list: list[float] = []
    max_peak = 0.0

    # Aggregate telemetry across all sessions
    agg_target_dbs: list[float] = []
    agg_comp_dbs: list[float] = []
    agg_low_conf = 0
    agg_updates = 0
    agg_switches = 0
    agg_transitions = 0
    agg_latencies: list[float] = []
    agg_audio_ms: list[float] = []
    agg_clip = 0
    agg_samp = 0
    agg_limiter_frames = 0
    agg_audio_frames = 0

    n_hops = len(probs_seq)
    for start in range(0, n_hops, 5):
        end = min(start + 5, n_hops)
        ctrl.reset(n_candidates)
        yt = int(y_true[start])

        total_samp = (end - start) * frames_per_hop * frame_len
        t = np.arange(total_samp, dtype=np.float64) / fs
        srcs = np.zeros((n_candidates, total_samp), dtype=np.float64)
        for k in range(n_candidates):
            f0 = 140.0 + k * 55.0
            env = 0.5 + 0.5 * np.sin(2.0 * np.pi * (2.5 + 0.4 * k) * t + k)
            srcs[k] = env * (0.25 * np.sin(2.0 * np.pi * f0 * t) + 0.08 * rng.normal(size=total_samp))

        enh_chunks = []
        raw_chunks = []
        tgt_enh_chunks = []
        int_enh_chunks = []
        cursor = 0
        for h_idx in range(start, end):
            ctrl.update_attention(probs_seq[h_idx], delta_t=hop_sec, has_doa=has_doa)
            for _ in range(frames_per_hop):
                fr = srcs[:, cursor:cursor + frame_len]
                # Capture per-stream gains actually applied by controller
                enh = ctrl.process_audio_frame(fr)
                gains_cur = np.array([ctrl.current_gains_by_id[k] for k in range(n_candidates)], dtype=np.float64)
                tgt_comp = (fr[yt] * gains_cur[yt]) / n_candidates
                int_comp = np.sum(np.delete(fr, yt, axis=0) * np.delete(gains_cur, yt)[:, None], axis=0) / n_candidates
                tgt_enh_chunks.append(tgt_comp)
                int_enh_chunks.append(int_comp)

                raw = np.mean(fr, axis=0)
                enh_chunks.append(enh)
                raw_chunks.append(raw)
                max_peak = max(max_peak, float(np.max(np.abs(enh))))
                cursor += frame_len

        enh_sig = np.concatenate(enh_chunks)
        raw_sig = np.concatenate(raw_chunks)
        tgt_sig = srcs[yt, :len(enh_sig)]
        int_raw_sig = np.mean(np.delete(srcs[:, :len(enh_sig)], yt, axis=0), axis=0) * (n_candidates - 1) / n_candidates
        tgt_raw_sig = tgt_sig / n_candidates

        si_sdr_raw_list.append(compute_si_sdr_db(raw_sig, tgt_sig))
        si_sdr_enh_list.append(compute_si_sdr_db(enh_sig, tgt_sig))
        tir_raw_list.append(compute_target_to_interference_ratio_db(tgt_raw_sig, int_raw_sig))
        tir_enh_list.append(
            compute_target_to_interference_ratio_db(
                np.concatenate(tgt_enh_chunks),
                np.concatenate(int_enh_chunks),
            )
        )

        agg_target_dbs.extend(ctrl.applied_target_gains_db)
        agg_comp_dbs.extend(ctrl.applied_competitor_gains_db)
        agg_low_conf += ctrl.n_low_conf_neutral
        agg_updates += ctrl.n_updates
        agg_switches += ctrl.source_switch_count
        agg_transitions += ctrl.gain_transition_count
        agg_latencies.extend(ctrl.switching_latencies)
        agg_audio_ms.extend(ctrl.audio_processing_times_ms)
        agg_clip += ctrl.n_clipped_samples
        agg_samp += ctrl.n_total_samples
        agg_limiter_frames += ctrl.n_safety_limiter_frames
        agg_audio_frames += ctrl.n_audio_frames

    raw_m = float(np.mean(si_sdr_raw_list))
    enh_m = float(np.mean(si_sdr_enh_list))
    tir_raw_m = float(np.mean(tir_raw_list))
    tir_enh_m = float(np.mean(tir_enh_list))
    lats = np.asarray(agg_latencies, dtype=np.float64)

    return {
        "n_sessions": len(si_sdr_enh_list),
        "si_sdr_raw_db": raw_m,
        "si_sdr_enhanced_db": enh_m,
        "si_sdr_gain_db": enh_m - raw_m,
        "tir_raw_db": tir_raw_m,
        "tir_enhanced_db": tir_enh_m,
        "tir_gain_db": tir_enh_m - tir_raw_m,
        "max_output_peak": max_peak,
        "safety_peak_limit": float(ctrl.cfg.safety_peak),
        "low_confidence_neutral_frac": float(agg_low_conf / max(agg_updates, 1)),
        "no_doa_fallback_frac": 0.0 if has_doa else 1.0,
        "invalid_sensor_fallback_frac": 0.0,
        "safety_limiter_activation_frac": float(agg_limiter_frames / max(agg_audio_frames, 1)),
        "clipping_rate": float(agg_clip / max(agg_samp, 1)),
        "mean_target_gain_db": float(np.mean(agg_target_dbs)) if agg_target_dbs else 0.0,
        "mean_competitor_gain_db": float(np.mean(agg_comp_dbs)) if agg_comp_dbs else 0.0,
        "source_switch_count": int(agg_switches),
        "gain_transition_count": int(agg_transitions),
        "mean_switching_latency": float(np.mean(lats)) if len(lats) else 0.0,
        "p95_switching_latency": float(np.percentile(lats, 95.0)) if len(lats) else 0.0,
        "mean_audio_processing_ms": float(np.mean(agg_audio_ms)) if agg_audio_ms else 0.0,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Product Audio Enhancement & Oracle Benchmark")
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "outputs" / "product_benchmark")
    parser.add_argument("--oof-npz", type=Path, default=None)
    parser.add_argument("--synthetic-smoke", action="store_true")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    if args.synthetic_smoke or args.oof_npz is None:
        rng = np.random.default_rng(42)
        y = rng.integers(0, 4, size=50, dtype=np.int64)
        for i in range(0, 50, 5):
            y[i:i + 5] = y[i]
        oracle_p = np.full((50, 4), 0.01, dtype=np.float64)
        oracle_p[np.arange(50), y] = 0.97

        logits = rng.normal(0.0, 0.4, size=(50, 4))
        logits[np.arange(50), y] += 1.2
        e = np.exp(logits - np.max(logits, axis=1, keepdims=True))
        probs = e / np.sum(e, axis=1, keepdims=True)
        res = {
            "oracle_selection": benchmark_controller_on_predictions(oracle_p, y),
            "synthetic_model": benchmark_controller_on_predictions(probs, y),
        }
    else:
        with np.load(args.oof_npz, allow_pickle=False) as z:
            y = z["y_all"].astype(np.int64)
            oracle_p = np.full((len(y), 4), 0.01, dtype=np.float64)
            oracle_p[np.arange(len(y)), y] = 0.97
            res = {
                "oracle_selection": benchmark_controller_on_predictions(oracle_p, y),
            }
            for key, doa_flag in (
                ("probs_ea_only", False),
                ("probs_ea_gaze", True),
                ("probs_full", True),
                ("probs_ea_fallback", False),
            ):
                if key in z.files:
                    res[key] = benchmark_controller_on_predictions(
                        z[key].astype(np.float64), y, has_doa=doa_flag
                    )

    (args.out_dir / "product_audio_benchmark_summary.json").write_text(
        json.dumps(res, indent=2), encoding="utf-8"
    )
    logger.info("Product audio benchmark complete: %s", json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
