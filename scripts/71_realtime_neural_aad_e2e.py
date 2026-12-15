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
import math
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.signal import fftconvolve
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

s67 = importlib.import_module("scripts.67_dynamic_aad_raw_realtime_e2e")
s70 = importlib.import_module("scripts.70_step1b_2mic_beamformer_e2e")
from src.deployment.audio_controller import compute_si_sdr_db
from src.deployment.audio_renderer import MonoExtractionBoundary, RendererConfig, StreamMixerRenderer
from src.deployment.audio_source_manager import SourceDetection
from src.deployment.gcc_phat_doa import CausalGCCPhatDOA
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
from src.deployment.virtual_mic_array import VirtualArrayConfig, VirtualHeadsetArray
from src.evaluation.melt_telemetry import MELTCollector
from src.models.dynamic_candidate_aad import DynamicCandidateAADNet
from src.models.ref_c_aad import RefCAADModel


def _match_sep_streams_to_doa(
    sep_hist: np.ndarray,
    mic_hist: np.ndarray,
    cand_azs_deg: list[float],
    *,
    mic_spacing_m: float = 0.16,
    sr_hz: int = 16000,
    delay_hint_smp: int = 4000,
) -> list[float]:
    """Assign each separated stream sep_k to a unique GCC-PHAT azimuth via delay-and-sum correlation."""
    k_src = sep_hist.shape[0]
    m_az = len(cand_azs_deg)
    if k_src == 0 or m_az < k_src or mic_hist.shape[1] < delay_hint_smp + 2048:
        return []
    win = min(8000, sep_hist.shape[1], mic_hist.shape[1] - delay_hint_smp - 64)
    if win < 1024:
        return []

    # Compare recent sep_hist[-win:] against delay-compensated mic_hist
    s0_mic = mic_hist.shape[1] - delay_hint_smp - win
    s1_mic = mic_hist.shape[1] - delay_hint_smp
    score = np.zeros((k_src, m_az), dtype=np.float64)

    for j, az in enumerate(cand_azs_deg):
        tau_smp = (mic_spacing_m / 343.0) * math.sin(math.radians(float(az))) * float(sr_hz)
        dl = int(round(0.5 * tau_smp))
        dr = -dl
        # Delay-and-sum beam for azimuth az
        l_seg = mic_hist[0, max(0, s0_mic + dl) : max(0, s1_mic + dl)]
        r_seg = mic_hist[1, max(0, s0_mic + dr) : max(0, s1_mic + dr)]
        ln = min(len(l_seg), len(r_seg), win)
        if ln < 512:
            continue
        beam = 0.5 * (l_seg[:ln] + r_seg[:ln])
        beam = beam - np.mean(beam)
        b_norm = float(np.linalg.norm(beam)) + 1e-12
        for k in range(k_src):
            sk = sep_hist[k, -ln:] - np.mean(sep_hist[k, -ln:])
            s_norm = float(np.linalg.norm(sk)) + 1e-12
            # Allow +/- 256 samples (~16 ms) around delay_hint_smp for resampling filter lag
            pad = min(256, ln // 4)
            xc = fftconvolve(sk, beam[pad:-pad][::-1], mode="valid")
            score[k, j] = float(np.max(np.abs(xc))) / (s_norm * b_norm)

    row_ind, col_ind = linear_sum_assignment(-score)
    out = [cand_azs_deg[0]] * k_src
    for r, c in zip(row_ind, col_ind):
        out[r] = float(cand_azs_deg[c])
    return out


def run_realtime_neural_aad_e2e(
    *,
    ref_model: RefCAADModel,
    selector: DynamicCandidateAADNet,
    separator: CausalOverlapNeuralSeparator,
    trial_data: dict[str, Any],
    out_dir: Path,
    n_sources: int = 2,
    azimuths_deg: list[float] | None = None,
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
    use_2mic = azimuths_deg is not None and len(azimuths_deg) >= n_sources
    arr = VirtualHeadsetArray(n_sources, VirtualArrayConfig(sample_rate_hz=16000)) if use_2mic else None
    doa = CausalGCCPhatDOA() if use_2mic else None
    mic_ring = np.zeros((2, 16000), dtype=np.float64)
    sep_ring = np.zeros((n_sources, 16000), dtype=np.float64)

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

    # When 2-mic DOA is enabled, directions come purely from CausalGCCPhatDOA + stream matching (no oracle).
    dummy_dets = [
        SourceDetection(direction=np.array([0.0, 0.0, 1.0]), confidence=0.5, stream_id=f"sep_{k}", source_id=f"sep_{k}")
        for k in range(n_sources)
    ]
    last_matched_azs: list[float] | None = None
    gaze_imu_active = False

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
        if arr is not None and doa is not None and azimuths_deg is not None:
            mic_f = arr.mix_chunk(aud_16k[:, s0:s1], azimuths_deg[:n_sources])
            doa.push_audio(mic_f)
            mic_ring = np.concatenate([mic_ring[:, frame_aud:], mic_f.astype(np.float64)], axis=1)
            mix_f = 0.5 * (mic_f[0] + mic_f[1]).astype(np.float64)
        else:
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
        sep_ring = np.concatenate([sep_ring[:, frame_aud:], sep_arr], axis=1)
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
            step_dets = dummy_dets
            step_has_doa = False
            if doa is not None:
                gcc_dets = doa.detect_sources()
                gcc_azs = sorted(math.degrees(math.atan2(float(d.direction[0]), float(d.direction[2]))) for d in gcc_dets)
                if len(gcc_azs) >= n_sources:
                    matched = _match_sep_streams_to_doa(
                        sep_ring, mic_ring, gcc_azs[: max(n_sources, len(gcc_azs))],
                        delay_hint_smp=int(separator._step_in),
                    )
                    if len(matched) == n_sources:
                        last_matched_azs = matched
                if last_matched_azs is not None:
                    step_dets = [
                        SourceDetection(
                            direction=np.array([math.sin(math.radians(az)), 0.0, math.cos(math.radians(az))]),
                            confidence=0.85,
                            stream_id=f"sep_{k}",
                            source_id=f"sep_{k}",
                        )
                        for k, az in enumerate(last_matched_azs)
                    ]
                    step_has_doa = True
                    gaze_imu_active = True

            res = pipe.step_if_ready(
                t_ms=t_ms,
                detections=step_dets,
                has_doa=step_has_doa,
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
        "gaze_imu_informative": bool(gaze_imu_active),
        "matched_sep_azimuths_deg": [round(a, 1) for a in last_matched_azs] if last_matched_azs is not None else None,
        "gaze_imu_note": (
            "Active 2-mic GCC-PHAT DOA matched to separated streams (EEG+Gaze+IMU all active)."
            if gaze_imu_active
            else "All candidates share one dummy direction (no DOA for separated streams): EEG-audio only."
        ),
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
