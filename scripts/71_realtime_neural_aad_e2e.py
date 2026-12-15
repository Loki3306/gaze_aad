"""Real-Time Causal Neural Separation + AAD Boosting End-to-End (Topology C).

Combines:
  1. `CausalOverlapNeuralSeparator` (trailing causal context + overlap permutation tracking)
     implementing `CausalSourceSeparatorProtocol` / `MonoExtractionBoundary`.
  2. `RawDynamicAADPipeline` (causal EEG + Gammatone + Gaze + IMU -> `RefCAADModel` ->
     `DynamicCandidateAADNet` -> `ConfidenceAwareAudioController` -> `StreamMixerRenderer`).
"""

from __future__ import annotations

import argparse
import importlib
import json
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

s67 = importlib.import_module("scripts.67_dynamic_aad_raw_realtime_e2e")
s70 = importlib.import_module("scripts.70_step1b_2mic_beamformer_e2e")
from src.deployment.audio_controller import compute_si_sdr_db
from src.deployment.audio_renderer import MonoExtractionBoundary, RendererConfig, StreamMixerRenderer
from src.deployment.audio_source_manager import SourceDetection
from src.deployment.neural_separator import (
    CausalNeuralSeparatorConfig,
    CausalOverlapNeuralSeparator,
    make_speechbrain_sepformer_fn,
)
from src.deployment.raw_realtime_pipeline import RawDynamicAADPipeline
from src.deployment.stage3_6_streaming_runtime import (
    DynamicAADRuntimeConfig,
    DynamicAADStreamingRuntime,
)
from src.evaluation.melt_telemetry import MELTCollector
from src.models.dynamic_candidate_aad import DynamicCandidateAADNet
from src.models.ref_c_aad import RefCAADModel


def run_realtime_neural_aad_e2e(
    *,
    ref_model: RefCAADModel,
    selector: DynamicCandidateAADNet,
    separator: CausalOverlapNeuralSeparator,
    trial_data: dict[str, Any],
    out_dir: Path,
    n_sources: int = 2,
    hop_sec: float = 0.5,
    frame_ms: float = 20.0,
    equal_rms: bool = True,
    device: str = "cpu",
    save_wav: bool = True,
    data_label: str = "REALTIME_NEURAL_AAD_TOPOLOGY_C",
) -> dict[str, Any]:
    aud_16k = np.asarray(trial_data["aud_16khz"], dtype=np.float64)[:n_sources]
    if equal_rms:
        rms = np.sqrt(np.mean(aud_16k ** 2, axis=1, keepdims=True) + 1e-12)
        aud_16k = aud_16k / rms * 0.08
    mix_mono = np.mean(aud_16k, axis=0).astype(np.float64)

    eeg_500 = np.asarray(trial_data["eeg_500hz"], dtype=np.float32)
    gaze_t = np.asarray(trial_data["gaze_t"], dtype=np.float64)
    gaze_xyz = np.asarray(trial_data["gaze_xyz"], dtype=np.float32)
    gaze_valid = np.asarray(trial_data["gaze_valid"], dtype=bool)
    imu_t = np.asarray(trial_data["imu_t"], dtype=np.float64)
    imu_acc = np.asarray(trial_data["imu_acc"], dtype=np.float32)
    imu_gyro = np.asarray(trial_data["imu_gyro"], dtype=np.float32)
    target_idx = int(trial_data.get("target_idx", 0))
    if target_idx >= n_sources:
        raise ValueError(
            f"target_idx={target_idx} is not among the first n_sources={n_sources} mixed tracks; "
            "the attended speaker would be absent from the mixture."
        )

    # Stronger neural-separation controller gains (+4 dB target / -14 dB competitors)
    ctrl_overrides = {
        "min_margin": 0.05,
        "min_norm_certainty": 0.02,
        "moderate_margin": 0.15,
        "high_margin": 0.30,
        "moderate_target_gain_db": 2.5,
        "moderate_competitor_gain_db": -8.0,
        "high_target_gain_db": 4.0,
        "high_competitor_gain_db": -14.0,
        "competitor_floor_db": -14.0,
    }
    melt = MELTCollector(run_id="step1b_neural_aad")
    cfg = DynamicAADRuntimeConfig(
        k_max=4,
        hop_sec=hop_sec,
        filter_mode="ema",
        controller_mode="A_conf",
        sample_rate_hz=16000,
        mix_reference_k=float(n_sources),
        confirm_hits=1,
        ema_tau_sec=2.0,
        controller_cfg_overrides=ctrl_overrides,
    )
    runtime = DynamicAADStreamingRuntime(selector, cfg=cfg, melt=melt, device="cpu")
    pipe = RawDynamicAADPipeline(ref_model=ref_model, runtime=runtime, device=device)
    pipe.reset(session_id="neural_aad_0")
    pipe.warmup()

    boundary = MonoExtractionBoundary(
        separator=separator,
        mixer=StreamMixerRenderer(RendererConfig(sample_rate_hz=16000, mix_reference_k=float(n_sources))),
    )

    frame_aud = int(round((frame_ms / 1000.0) * 16000))
    frame_eeg = int(round((frame_ms / 1000.0) * 500))
    n_ticks = min(len(mix_mono) // frame_aud, len(eeg_500) // frame_eeg)
    hops_every_ticks = max(1, int(round((hop_sec * 1000.0) / frame_ms)))

    # Pure permutation-equivariant EEG-audio + neural separation: DOA disabled (has_doa=False)
    # so AAD relies on EEG-to-separated-stream coupling; confidence=0.5 keeps tracks alive in AudioSourceManager.
    dummy_dets = [
        SourceDetection(direction=np.array([0.0, 0.0, 1.0]), confidence=0.5, stream_id=f"sep_{k}", source_id=f"sep_{k}")
        for k in range(n_sources)
    ]

    g_cur = 0
    i_cur = 0
    enh_chunks: list[np.ndarray] = []
    raw_chunks: list[np.ndarray] = []
    tgt_chunks: list[np.ndarray] = []
    sep_chunks: list[np.ndarray] = []
    sep_ms_list: list[float] = []
    hop_timeline: list[dict[str, Any]] = []
    gain_trace: list[dict[str, Any]] = []
    cur_gains = {f"sep_{k}": 1.0 for k in range(n_sources)}

    for tk in range(n_ticks):
        t_sec = (tk + 1) * (frame_ms / 1000.0)
        t_ms = t_sec * 1000.0
        s0, s1 = tk * frame_aud, (tk + 1) * frame_aud
        mix_f = mix_mono[s0:s1]

        t0 = time.perf_counter()
        streams = boundary.separate(mix_f)
        out_f = boundary.mixer.render(streams, cur_gains)
        sep_ms_list.append((time.perf_counter() - t0) * 1000.0)

        enh_chunks.append(out_f)
        raw_chunks.append(mix_f.astype(np.float32))
        tgt_chunks.append(aud_16k[target_idx, s0:s1].astype(np.float32))

        sep_arr = np.stack([streams[f"sep_{k}"] for k in range(n_sources)], axis=0)
        sep_chunks.append(sep_arr.astype(np.float32))
        if n_sources < 4:
            sep_4 = np.zeros((4, sep_arr.shape[1]), dtype=sep_arr.dtype)
            sep_4[:n_sources] = sep_arr
        else:
            sep_4 = sep_arr[:4]
        pipe.push_audio_chunk(sep_4)

        e0, e1 = tk * frame_eeg, (tk + 1) * frame_eeg
        pipe.push_eeg_chunk(eeg_500[e0:e1])

        g_next = int(np.searchsorted(gaze_t, t_sec, side="right"))
        if g_next > g_cur:
            pipe.push_gaze_samples(gaze_t[g_cur:g_next], gaze_xyz[g_cur:g_next], gaze_valid[g_cur:g_next])
            g_cur = g_next

        i_next = int(np.searchsorted(imu_t, t_sec, side="right"))
        if i_next > i_cur:
            pipe.push_imu_samples(imu_t[i_cur:i_next], imu_acc[i_cur:i_next], imu_gyro[i_cur:i_next], covered_until_rel_sec=t_sec)
            i_cur = i_next
        else:
            pipe.imu_prep.advance_clock_to(t_sec)

        if (tk + 1) % hops_every_ticks == 0:
            res = pipe.step_if_ready(
                t_ms=t_ms,
                detections=dummy_dets,
                has_doa=False,
                deadline_budget_ms=hop_sec * 1000.0,
            )
            if res.get("warmed_up"):
                hop_timeline.append(res)
                # Use ConfidenceAwareAudioController's continuous, confidence-aware gains (grows/lessens with margin & certainty)
                tg = res.get("target_gains_lin") or {}
                if tg:
                    cur_gains = {f"sep_{k}": float(tg.get(f"sep_{k}", 1.0)) for k in range(n_sources)}
                else:
                    raise RuntimeError("step_if_ready returned no target_gains_lin: controller gains would never reach the renderer")
                gain_trace.append({"t_ms": float(res["t_ms"]), "top": int(np.argmax(np.asarray(res["probs"][:n_sources]))), "gains_db": {k: round(20.0 * float(np.log10(max(v, 1e-6))), 2) for k, v in cur_gains.items()}, "margin": float(res["margin"]), "conf": float(res.get("confidence_level", 0.0))})

    runtime.end_session()
    out_dir.mkdir(parents=True, exist_ok=True)

    act_tk = 0
    if hop_timeline:
        act_tk = min(len(enh_chunks) - 1, max(0, int(round((hop_timeline[0]["t_ms"] / 1000.0) / (frame_ms / 1000.0)))))

    enh_act = np.concatenate(enh_chunks[act_tk:])
    raw_act = np.concatenate(raw_chunks[act_tk:])
    tgt_act = np.concatenate(tgt_chunks[act_tk:])
    sep_act = np.concatenate(sep_chunks[act_tk:], axis=1)  # (K, N_act)
    si_raw = s70._lag_aligned_si_sdr_db(raw_act, tgt_act)
    si_enh = s70._lag_aligned_si_sdr_db(enh_act, tgt_act)
    delay_smp = s70.estimate_output_delay_samples(enh_act, tgt_act)

    # Determine which separated stream sep_k actually holds the target speaker (permutation-invariant!)
    sep_sdrs = [s70._lag_aligned_si_sdr_db(sep_act[k], tgt_act) for k in range(n_sources)]
    true_sep_idx = int(np.argmax(sep_sdrs))
    oracle_gains = np.array([10.0 ** (4.0 / 20.0) if k == true_sep_idx else 10.0 ** (-14.0 / 20.0) for k in range(n_sources)])
    enh_oracle_act = np.sum(sep_act * oracle_gains[:, None], axis=0)
    si_oracle = s70._lag_aligned_si_sdr_db(enh_oracle_act, tgt_act)

    if save_wav:
        import soundfile as sf

        sf.write(str(out_dir / "raw_mix_30s.wav"), np.concatenate(raw_chunks), 16000)
        sf.write(str(out_dir / "neural_aad_enhanced_30s.wav"), np.concatenate(enh_chunks), 16000)
        sf.write(str(out_dir / "raw_mix_active.wav"), raw_act, 16000)
        sf.write(str(out_dir / "neural_aad_enhanced_active.wav"), enh_act, 16000)
        sf.write(str(out_dir / "target_active.wav"), tgt_act, 16000)

    summary = {
        "data_label": data_label,
        "n_sources": int(n_sources),
        "n_active_hops": len(hop_timeline),
        "si_sdr_raw_active_db": float(si_raw),
        "si_sdr_enhanced_active_db": float(si_enh),
        "si_sdr_gain_active_db": float(si_enh - si_raw),
        "enhanced_output_delay_ms": float(1000.0 * delay_smp / 16000.0),
        "separator_algorithmic_latency_ms": float(separator.algorithmic_latency_ms),
        "separator_step_ms_p50": float(np.percentile(separator.step_ms_log, 50)) if separator.step_ms_log else 0.0,
        "separator_step_ms_p99": float(np.percentile(separator.step_ms_log, 99)) if separator.step_ms_log else 0.0,
        "separator_step_budget_ms": float(1000.0 * separator.cfg.step_sec),
        "separator_realtime_ok": bool(
            separator.step_ms_log and float(np.percentile(separator.step_ms_log, 99)) < 1000.0 * separator.cfg.step_sec
        ),
        "true_sep_idx": true_sep_idx,
        "oracle_sep_gain_active_db": float(si_oracle - si_raw),
        "hop_acc_vs_target": float(np.mean([g["top"] == true_sep_idx for g in gain_trace])) if gain_trace else float("nan"),
        "first_boost_t_ms": next((g["t_ms"] for g in gain_trace if max(g["gains_db"].values()) > 0.1), None),
        "max_target_gain_db": float(max((max(g["gains_db"].values()) for g in gain_trace), default=0.0)),
        "gaze_imu_informative": False,
        "gaze_imu_note": "All candidates share one dummy direction (no DOA for separated streams): gaze/IMU relative features cannot discriminate candidates. This run is effectively EEG-audio only.",
        "gain_trace": gain_trace,
        "sep_frame_p50_ms": float(np.percentile(sep_ms_list, 50)) if sep_ms_list else 0.0,
        "sep_frame_p99_ms": float(np.percentile(sep_ms_list, 99)) if sep_ms_list else 0.0,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Real-time causal neural separation + AAD boosting E2E.")
    p.add_argument("--synthetic-smoke", action="store_true")
    p.add_argument("--n-sources", type=int, default=2)
    p.add_argument("--duration-sec", type=float, default=12.0)
    p.add_argument("--out-dir", type=Path, default=ROOT / "outputs" / "realtime_neural_aad")
    args = p.parse_args(argv)

    if args.synthetic_smoke:
        ref = RefCAADModel(n_eeg_ch=6, n_segments=1, audio_n_bands=8, direction="centred").eval()
        sel = DynamicCandidateAADNet(rel_dim=14, use_imu_encoder=True).eval()
        sep = CausalOverlapNeuralSeparator(
            lambda x: np.stack([x * 0.7, x * 0.3], axis=0)[: args.n_sources],
            CausalNeuralSeparatorConfig(n_sources=args.n_sources, input_sr_hz=16000, model_sr_hz=16000, context_sec=1.0, step_sec=0.25),
        )
        trial = s67._make_synthetic_raw_trial(duration_sec=args.duration_sec, target_idx=0, seed=42)
        summary = run_realtime_neural_aad_e2e(
            ref_model=ref, selector=sel, separator=sep, trial_data=trial,
            out_dir=args.out_dir, n_sources=args.n_sources, device="cpu", save_wav=False,
            data_label="SYNTHETIC_CI_SMOKE_NEURAL_AAD",
        )
        print(f"[NEURAL_AAD_SMOKE] hops={summary['n_active_hops']} p50_ms={summary['sep_frame_p50_ms']:.3f}")
        return 0
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
