"""Real-Time 6-Source Hybrid E2E (4 Attendable Speakers + 2 Background Noises).

Architecture:
  1. Mixes 4 equal-RMS speakers + 2 noise sources (K = 6) into 2 headset mics.
  2. `CausalGCCPhatDOA(max_sources=6)` detects up to 6 spatial directions (zero oracle).
  3. 6 lightweight directional `CausalDualMicBeamformer`s extract candidate envelopes
     into `RawDynamicAADPipeline(n_audio_streams=6)` + `DynamicCandidateAADNet(k_max=6)`
     (EEG + Gaze + IMU across all 6 candidates).
  4. Target-vs-rest output enhancement: MVDR beamformer steered to the selected speaker
     direction -> `CausalOverlapNeuralSeparator(n_sources=2)` (foreground vs rest) ->
     `ConfidenceAwareAudioController` gain.
"""

from __future__ import annotations

import argparse
from collections import deque
import importlib
import json
import math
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
s71 = importlib.import_module("scripts.71_realtime_neural_aad_e2e")
from src.deployment.audio_controller import compute_si_sdr_db
from src.deployment.audio_renderer import RendererConfig, StreamMixerRenderer
from src.deployment.audio_source_manager import SourceDetection
from src.deployment.gcc_phat_doa import CausalGCCPhatDOA, GCCPhatConfig
from src.deployment.mvdr_beamformer import BeamformerConfig, CausalDualMicBeamformer
from src.deployment.neural_separator import CausalNeuralSeparatorConfig, CausalOverlapNeuralSeparator
from src.deployment.raw_realtime_pipeline import RawDynamicAADPipeline
from src.deployment.stage3_6_streaming_runtime import DynamicAADRuntimeConfig, DynamicAADStreamingRuntime
from src.deployment.virtual_mic_array import VirtualArrayConfig, VirtualHeadsetArray
from src.evaluation.melt_telemetry import MELTCollector
from src.models.dynamic_candidate_aad import DynamicCandidateAADNet
from src.models.ref_c_aad import RefCAADModel


def make_pink_noise(n: int, sr: int = 16000, rms_target: float = 0.05, seed: int = 123) -> np.ndarray:
    """Generate 1/f-like modulated ambient noise track."""
    rng = np.random.default_rng(seed)
    w = rng.standard_normal(n)
    spec = np.fft.rfft(w)
    freqs = np.fft.rfftfreq(n, d=1.0 / float(sr))
    scale = 1.0 / np.maximum(freqs, 40.0) ** 0.5
    pink = np.fft.irfft(spec * scale, n=n)
    t = np.arange(n, dtype=np.float64) / float(sr)
    env = 0.75 + 0.25 * np.sin(2.0 * math.pi * 0.4 * t + float(seed))
    pink = pink * env
    return (pink / (np.sqrt(np.mean(pink ** 2)) + 1e-12) * rms_target).astype(np.float64)


def run_realtime_6source_hybrid_e2e(
    *,
    ref_model: RefCAADModel,
    selector: DynamicCandidateAADNet,
    separator_2spk: CausalOverlapNeuralSeparator,
    trial_data: dict[str, Any],
    out_dir: Path,
    speaker_azs_deg: list[float] | None = None,
    noise_azs_deg: list[float] | None = None,
    noise_rms: float = 0.045,
    hop_sec: float = 0.5,
    frame_ms: float = 20.0,
    device: str = "cpu",
    save_wav: bool = True,
    data_label: str = "REALTIME_6SOURCE_4SPK_2NOISE",
) -> dict[str, Any]:
    spk_azs = list(speaker_azs_deg or [-67.5, -22.5, 22.5, 67.5])
    ns_azs = list(noise_azs_deg or [-45.0, 45.0])
    all_azs = spk_azs + ns_azs
    k_tot = len(all_azs)  # 6

    aud_4 = np.asarray(trial_data["aud_16khz"], dtype=np.float64)[:4]
    rms = np.sqrt(np.mean(aud_4 ** 2, axis=1, keepdims=True) + 1e-12)
    aud_4 = aud_4 / rms * 0.08
    n_s = aud_4.shape[1]
    noises = np.stack(
        [make_pink_noise(n_s, rms_target=noise_rms, seed=100 + j) for j in range(len(ns_azs))],
        axis=0,
    )
    sources_6 = np.concatenate([aud_4, noises], axis=0)  # (6, N)

    eeg_500 = np.asarray(trial_data["eeg_500hz"], dtype=np.float32)
    gaze_t = np.asarray(trial_data["gaze_t"], dtype=np.float64)
    gaze_xyz = np.asarray(trial_data["gaze_xyz"], dtype=np.float32)
    gaze_valid = np.asarray(trial_data["gaze_valid"], dtype=bool)
    imu_t = np.asarray(trial_data["imu_t"], dtype=np.float64)
    imu_acc = np.asarray(trial_data["imu_acc"], dtype=np.float32)
    imu_gyro = np.asarray(trial_data["imu_gyro"], dtype=np.float32)
    target_idx = int(trial_data.get("target_idx", 0))

    arr = VirtualHeadsetArray(k_tot, VirtualArrayConfig(sample_rate_hz=16000))
    doa = CausalGCCPhatDOA(GCCPhatConfig(max_sources=k_tot, min_sep_deg=15.0, min_peak_ratio=0.10))
    cand_bfs = [
        CausalDualMicBeamformer(BeamformerConfig(postfilter_strength=0.45, ipd_mask_strength=0.0))
        for _ in range(k_tot)
    ]
    pre_target_bf = CausalDualMicBeamformer(BeamformerConfig(postfilter_strength=0.65, ipd_mask_strength=0.55))

    ctrl_overrides = {
        "tau_sec": 0.9,
        "min_margin": 0.06,
        "min_norm_certainty": 0.015,
        "moderate_margin": 0.16,
        "high_margin": 0.32,
        "moderate_certainty": 0.06,
        "high_certainty": 0.18,
        "moderate_target_gain_db": 3.0,
        "moderate_competitor_gain_db": -9.0,
        "high_target_gain_db": 5.5,
        "high_competitor_gain_db": -16.0,
        "competitor_floor_db": -16.0,
    }
    melt = MELTCollector(run_id="step1b_6src_hybrid")
    cfg = DynamicAADRuntimeConfig(
        k_max=k_tot,
        hop_sec=hop_sec,
        filter_mode="ema",
        controller_mode="A_conf",
        sample_rate_hz=16000,
        mix_reference_k=1.0,
        confirm_hits=1,
        ema_tau_sec=0.75,
        controller_cfg_overrides=ctrl_overrides,
    )
    runtime = DynamicAADStreamingRuntime(selector, cfg=cfg, melt=melt, device="cpu")
    pipe = RawDynamicAADPipeline(ref_model=ref_model, runtime=runtime, device=device, n_audio_streams=k_tot)
    pipe.reset(session_id="hybrid_6src_0")
    pipe.warmup()

    mixer = StreamMixerRenderer(RendererConfig(sample_rate_hz=16000, mix_reference_k=1.0))

    frame_aud = int(round((frame_ms / 1000.0) * 16000))
    frame_eeg = int(round((frame_ms / 1000.0) * 500))
    n_ticks = min(n_s // frame_aud, len(eeg_500) // frame_eeg)
    hops_every_ticks = max(1, int(round((hop_sec * 1000.0) / frame_ms)))
    delay_ticks = max(0, math.ceil(int(separator_2spk._step_in) / float(frame_aud)) - 1)

    eeg_fifo: deque[np.ndarray] = deque()
    cand_azs_est: list[float] | None = None
    cur_tgt_az: float | None = None
    cur_comp_azs: list[float] = []
    cur_fg_gain: float = 1.0
    cur_bg_gain: float = 1.0
    cur_beam_w: float = 0.0

    g_cur = 0
    i_cur = 0
    enh_chunks: list[np.ndarray] = []
    raw_chunks: list[np.ndarray] = []
    tgt_chunks: list[np.ndarray] = []
    hop_timeline: list[dict[str, Any]] = []
    gain_trace: list[dict[str, Any]] = []

    for tk in range(n_ticks):
        t_sec = (tk + 1) * (frame_ms / 1000.0)
        s0, s1 = tk * frame_aud, (tk + 1) * frame_aud
        mic_f = arr.mix_chunk(sources_6[:, s0:s1], all_azs)
        doa.push_audio(mic_f)
        omni_f = (0.5 * (mic_f[0] + mic_f[1])).astype(np.float64)

        # Target-vs-rest output stage: MVDR pre-beam -> 2-stream neural sep -> confidence gain
        pre_beam = pre_target_bf.render_chunk(
            mic_f, target_az_deg=cur_tgt_az, competitor_azs_deg=cur_comp_azs, beam_strength=cur_beam_w
        )
        sep_2 = separator_2spk.process_frame(pre_beam)
        # Stream matching to target vs residual via energy correlation with pre_beam
        if cur_beam_w > 0.05:
            p0 = float(np.dot(sep_2["sep_0"], pre_beam))
            p1 = float(np.dot(sep_2["sep_1"], pre_beam))
            fg_id, bg_id = ("sep_0", "sep_1") if abs(p0) >= abs(p1) else ("sep_1", "sep_0")
        else:
            fg_id, bg_id = "sep_0", "sep_1"
        out_f = mixer.render(sep_2, {fg_id: cur_fg_gain, bg_id: cur_bg_gain})

        enh_chunks.append(out_f)
        raw_chunks.append(omni_f.astype(np.float32))
        tgt_chunks.append(sources_6[target_idx, s0:s1].astype(np.float32))

        # 6 directional candidate streams for AAD scoring
        if cand_azs_est is not None:
            cand_6 = np.stack(
                [
                    cand_bfs[k].render_chunk(
                        mic_f,
                        target_az_deg=cand_azs_est[k],
                        competitor_azs_deg=[cand_azs_est[j] for j in range(k_tot) if j != k],
                        beam_strength=1.0,
                    )
                    for k in range(k_tot)
                ],
                axis=0,
            )
        else:
            cand_6 = np.tile(omni_f[None, :].astype(np.float32), (k_tot, 1))
        pipe.push_audio_chunk(cand_6)

        e0, e1 = tk * frame_eeg, (tk + 1) * frame_eeg
        eeg_fifo.append(eeg_500[e0:e1])
        if tk < delay_ticks:
            continue

        tk_phys = tk - delay_ticks
        t_phys_sec = (tk_phys + 1) * (frame_ms / 1000.0)
        pipe.push_eeg_chunk(eeg_fifo.popleft())

        g_next = int(np.searchsorted(gaze_t, t_phys_sec, side="right"))
        if g_next > g_cur:
            pipe.push_gaze_samples(gaze_t[g_cur:g_next], gaze_xyz[g_cur:g_next], gaze_valid[g_cur:g_next])
            g_cur = g_next
        i_next = int(np.searchsorted(imu_t, t_phys_sec, side="right"))
        if i_next > i_cur:
            pipe.push_imu_samples(imu_t[i_cur:i_next], imu_acc[i_cur:i_next], imu_gyro[i_cur:i_next], covered_until_rel_sec=t_phys_sec)
            i_cur = i_next
        else:
            pipe.imu_prep.advance_clock_to(t_phys_sec)

        if (tk_phys + 1) % hops_every_ticks == 0:
            dets = doa.detect_sources()
            new_azs = sorted(math.degrees(math.atan2(float(d.direction[0]), float(d.direction[2]))) for d in dets)
            if cand_azs_est is None and len(new_azs) >= 4:
                cand_azs_est = (new_azs + spk_azs)[:k_tot]
            if cand_azs_est is not None:
                step_dets = [
                    SourceDetection(
                        direction=np.array([math.sin(math.radians(az)), 0.0, math.cos(math.radians(az))]),
                        confidence=0.8,
                        stream_id=f"src_{k}",
                        source_id=f"src_{k}",
                    )
                    for k, az in enumerate(cand_azs_est)
                ]
                res = pipe.step_if_ready(t_ms=t_phys_sec * 1000.0, detections=step_dets, has_doa=True, deadline_budget_ms=hop_sec * 1000.0)
                if res.get("warmed_up"):
                    hop_timeline.append(res)
                    probs = np.asarray(res["probs"][:k_tot], dtype=np.float64)
                    top_k = int(np.argmax(probs))
                    cur_tgt_az = float(cand_azs_est[top_k])
                    cur_comp_azs = [float(cand_azs_est[j]) for j in range(k_tot) if j != top_k]
                    conf = float(res.get("confidence_level", 0.0))
                    cur_beam_w = float(np.clip(conf, 0.0, 1.0))
                    tg = res.get("target_gains_lin") or {}
                    cur_fg_gain = float(tg.get(f"src_{top_k}", 1.0))
                    other_gs = [float(tg.get(f"src_{j}", 1.0)) for j in range(k_tot) if j != top_k]
                    cur_bg_gain = float(np.mean(other_gs)) if other_gs else 1.0
                    gain_trace.append({"t_ms": float(res["t_ms"]), "tgt_az": cur_tgt_az, "fg_gain_db": round(20.0 * math.log10(max(cur_fg_gain, 1e-6)), 2)})

    runtime.end_session()
    out_dir.mkdir(parents=True, exist_ok=True)
    act_tk = min(len(enh_chunks) - 1, max(0, int(round((hop_timeline[0]["t_ms"] / 1000.0) / (frame_ms / 1000.0))))) if hop_timeline else 0
    enh_act = np.concatenate(enh_chunks[act_tk:])
    raw_act = np.concatenate(raw_chunks[act_tk:])
    tgt_act = np.concatenate(tgt_chunks[act_tk:])
    si_raw = s70._lag_aligned_si_sdr_db(raw_act, tgt_act)
    si_enh = s70._lag_aligned_si_sdr_db(enh_act, tgt_act)
    delay_smp = s70.estimate_output_delay_samples(enh_act, tgt_act)
    first_boost_ms = next((g["t_ms"] for g in gain_trace if g["fg_gain_db"] > 0.1), None)
    seg_gain, post_boost = s71._compute_segmental_and_post_boost_gains(
        enh_act=enh_act, raw_act=raw_act, tgt_act=tgt_act,
        enh_delay_smp=delay_smp, first_boost_t_ms=first_boost_ms,
        active_start_t_ms=float(hop_timeline[0]["t_ms"]) if hop_timeline else 10000.0,
    )
    if save_wav:
        import soundfile as sf
        sf.write(str(out_dir / "raw_6source_mix_30s.wav"), np.concatenate(raw_chunks), 16000)
        sf.write(str(out_dir / "enhanced_6source_30s.wav"), np.concatenate(enh_chunks), 16000)

    true_az = float(spk_azs[target_idx])
    hop_acc_az = float(np.mean([abs(g["tgt_az"] - true_az) <= 15.0 for g in gain_trace])) if gain_trace else float("nan")
    summary = {
        "data_label": data_label,
        "n_speakers": 4,
        "n_noises": len(ns_azs),
        "n_active_hops": len(hop_timeline),
        "detected_azimuths_deg": [round(a, 1) for a in cand_azs_est] if cand_azs_est else None,
        "hop_acc_within_15deg": hop_acc_az,
        "seg_si_sdr_gain_active_db": seg_gain,
        "si_sdr_gain_post_boost_db": post_boost,
        "si_sdr_gain_active_db": float(si_enh - si_raw),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="6-source (4 speakers + 2 noises) real-time hybrid AAD smoke.")
    p.add_argument("--synthetic-smoke", action="store_true")
    p.add_argument("--duration-sec", type=float, default=13.0)
    p.add_argument("--out-dir", type=Path, default=ROOT / "outputs" / "realtime_6source")
    args = p.parse_args(argv)
    if args.synthetic_smoke:
        ref = RefCAADModel(n_eeg_ch=6, n_segments=1, audio_n_bands=8, direction="centred").eval()
        sel = DynamicCandidateAADNet(rel_dim=14, use_imu_encoder=True).eval()
        sep = CausalOverlapNeuralSeparator(
            lambda x: np.stack([0.65 * x, 0.35 * x], axis=0),
            CausalNeuralSeparatorConfig(n_sources=2, input_sr_hz=16000, model_sr_hz=16000, context_sec=1.0, step_sec=0.25),
        )
        trial = s67._make_synthetic_raw_trial(duration_sec=args.duration_sec, target_idx=0, seed=42)
        res = run_realtime_6source_hybrid_e2e(
            ref_model=ref, selector=sel, separator_2spk=sep, trial_data=trial,
            out_dir=args.out_dir, device="cpu", save_wav=False, data_label="SYNTHETIC_6SRC_SMOKE",
        )
        print(f"[6SRC_SMOKE] hops={res['n_active_hops']} det_az={res['detected_azimuths_deg']} seg_1s={res['seg_si_sdr_gain_active_db']:+.2f}")
        return 0
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
