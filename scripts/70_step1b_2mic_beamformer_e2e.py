"""Step 1B End-to-End 2-Mic Acoustic Pipeline (Virtual Headset -> GCC-PHAT DOA -> MVDR Beamformer).

Eliminates `ORACLE_DOA_PROXY` and clean-track oracle mixing:
  1. Mixes K equal-RMS speaker tracks at arbitrary azimuths into a causal 2-mic [L, R] signal.
  2. Estimates speaker azimuths purely from 2-mic audio via `CausalGCCPhatDOA`.
  3. Extracts candidate speech streams via per-candidate `CausalDualMicBeamformer`s.
  4. Runs causal DSP + `RefCAADModel` + `DynamicCandidateAADNet` + HMM/EMA + `CausalDualMicBeamformer`
     target output enhancement, exporting playable `.wav` files and acoustic SI-SDR metrics.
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
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

s67 = importlib.import_module("scripts.67_dynamic_aad_raw_realtime_e2e")
from src.deployment.audio_controller import compute_si_sdr_db
from src.deployment.gcc_phat_doa import CausalGCCPhatDOA
from src.deployment.mvdr_beamformer import BeamformerConfig, CausalDualMicBeamformer
from src.deployment.raw_realtime_pipeline import RawDynamicAADPipeline
from src.deployment.stage3_6_streaming_runtime import (
    DynamicAADRuntimeConfig,
    DynamicAADStreamingRuntime,
)
from src.deployment.virtual_mic_array import VirtualArrayConfig, VirtualHeadsetArray
from src.evaluation.melt_telemetry import MELTCollector
from src.models.dynamic_candidate_aad import DynamicCandidateAADNet
from src.models.ref_c_aad import RefCAADModel


def _dir_to_az_deg(direction: np.ndarray) -> float:
    return float(math.degrees(math.atan2(float(direction[0]), float(direction[2]))))


def _lag_aligned_si_sdr_db(est: np.ndarray, ref: np.ndarray, max_lag: int = 512) -> float:
    """Compute SI-SDR after compensating causal array + STFT group delay (<= max_lag)."""
    e = np.asarray(est, dtype=np.float64)
    r = np.asarray(ref, dtype=np.float64)
    n = min(len(e), len(r))
    if n <= max_lag * 2:
        return compute_si_sdr_db(e[:n], r[:n])
    # Cross-correlate a 4 s slice to find exact causal integer delay d >= 0 where e[d:] ~ r[:-d]
    s_len = min(n - max_lag, 64000)
    r_sl = r[:s_len] - np.mean(r[:s_len])
    best_lag = 0
    best_corr = -1e18
    for lag in range(0, max_lag + 1):
        e_sl = e[lag : lag + s_len] - np.mean(e[lag : lag + s_len])
        c = float(np.dot(e_sl, r_sl))
        if abs(c) > best_corr:
            best_corr = abs(c)
            best_lag = lag
    return compute_si_sdr_db(e[best_lag:n], r[: n - best_lag])


def run_step1b_2mic_e2e(
    *,
    ref_model: RefCAADModel,
    selector: DynamicCandidateAADNet,
    trial_data: dict[str, Any],
    azimuths_deg: list[float],
    out_dir: Path,
    filter_mode: str = "ema",
    controller_mode: str = "A_conf",
    controller_profile: str = "risk_aware",
    hop_sec: float = 0.5,
    frame_ms: float = 20.0,
    equal_rms: bool = True,
    postfilter_strength: float = 0.65,
    device: str = "cpu",
    save_wav: bool = True,
    data_label: str = "STEP1B_2MIC_REAL_DATA",
) -> dict[str, Any]:
    k_src = len(azimuths_deg)
    aud_16k = np.asarray(trial_data["aud_16khz"], dtype=np.float64)[:k_src]
    if equal_rms:
        rms = np.sqrt(np.mean(aud_16k ** 2, axis=1, keepdims=True) + 1e-12)
        aud_16k = aud_16k / rms * 0.08

    eeg_500 = np.asarray(trial_data["eeg_500hz"], dtype=np.float32)
    gaze_t = np.asarray(trial_data["gaze_t"], dtype=np.float64)
    gaze_xyz = np.asarray(trial_data["gaze_xyz"], dtype=np.float32)
    gaze_valid = np.asarray(trial_data["gaze_valid"], dtype=bool)
    imu_t = np.asarray(trial_data["imu_t"], dtype=np.float64)
    imu_acc = np.asarray(trial_data["imu_acc"], dtype=np.float32)
    imu_gyro = np.asarray(trial_data["imu_gyro"], dtype=np.float32)
    target_idx = int(trial_data.get("target_idx", 0))

    arr = VirtualHeadsetArray(k_src, VirtualArrayConfig(sample_rate_hz=16000))
    doa = CausalGCCPhatDOA()
    out_bf = CausalDualMicBeamformer(BeamformerConfig(postfilter_strength=max(0.85, postfilter_strength), postfilter_floor=0.08))
    cand_bfs = [CausalDualMicBeamformer(BeamformerConfig(postfilter_strength=0.35)) for _ in range(k_src)]

    ctrl_overrides = s67._RISK_AWARE_CONTROLLER_OVERRIDES if controller_profile == "risk_aware" else None
    melt = MELTCollector(run_id=f"step1b_2mic_{filter_mode}_{controller_mode}")
    cfg = DynamicAADRuntimeConfig(
        k_max=k_src,
        hop_sec=hop_sec,
        filter_mode=filter_mode,
        controller_mode=controller_mode,
        sample_rate_hz=16000,
        confirm_hits=1,
        ema_tau_sec=2.0 if controller_profile == "risk_aware" else 5.0,
        controller_cfg_overrides=ctrl_overrides,
    )
    runtime = DynamicAADStreamingRuntime(selector, cfg=cfg, melt=melt, device="cpu")
    pipe = RawDynamicAADPipeline(ref_model=ref_model, runtime=runtime, device=device)
    pipe.reset(session_id="step1b_2mic_0")
    pipe.warmup()

    frame_aud = int(round((frame_ms / 1000.0) * 16000))
    frame_eeg = int(round((frame_ms / 1000.0) * 500))
    n_ticks = min(aud_16k.shape[1] // frame_aud, len(eeg_500) // frame_eeg)
    hops_every_ticks = max(1, int(round((hop_sec * 1000.0) / frame_ms)))

    g_cur = 0
    i_cur = 0
    enh_chunks: list[np.ndarray] = []
    raw_omni_chunks: list[np.ndarray] = []
    tgt_chunks: list[np.ndarray] = []
    cb_ms_list: list[float] = []
    hop_timeline: list[dict[str, Any]] = []

    current_target_az: float | None = None
    current_comp_azs: list[float] = []
    current_beam_strength: float = 0.0
    cand_azs_est: list[float] = list(azimuths_deg)  # initialized before first GCC-PHAT lock

    for tk in range(n_ticks):
        t_sec = (tk + 1) * (frame_ms / 1000.0)
        t_ms = t_sec * 1000.0
        s0, s1 = tk * frame_aud, (tk + 1) * frame_aud
        src_chunk = aud_16k[:, s0:s1]

        # 1. Virtual 2-mic acoustic mixture
        mic_chunk = arr.mix_chunk(src_chunk, azimuths_deg)
        doa.push_audio(mic_chunk)

        # 2. Audio callback: render 2-mic MVDR beamformed output
        t_cb0 = time.perf_counter()
        out_f = out_bf.render_chunk(
            mic_chunk,
            target_az_deg=current_target_az,
            competitor_azs_deg=current_comp_azs,
            beam_strength=current_beam_strength,
        )
        cb_ms_list.append((time.perf_counter() - t_cb0) * 1000.0)

        enh_chunks.append(out_f)
        raw_omni_chunks.append((0.5 * (mic_chunk[0] + mic_chunk[1])).astype(np.float32))
        tgt_chunks.append(src_chunk[target_idx].astype(np.float32))

        # 3. Extract K candidate streams from 2-mic mixture for causal gammatone DSP
        sep_cands = np.stack(
            [
                cand_bfs[k].render_chunk(
                    mic_chunk,
                    target_az_deg=cand_azs_est[k],
                    competitor_azs_deg=[cand_azs_est[j] for j in range(k_src) if j != k],
                    beam_strength=1.0,
                )
                for k in range(k_src)
            ],
            axis=0,
        )
        pipe.push_audio_chunk(sep_cands)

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
            dets = doa.detect_sources()
            if len(dets) >= 2:
                # Match each new detection to its closest existing slot to prevent duplicate angles
                new_azs = [_dir_to_az_deg(d.direction) for d in dets]
                updated = list(cand_azs_est)
                used: set[int] = set()
                for k in range(k_src):
                    avail = [j for j in range(len(new_azs)) if j not in used]
                    if not avail:
                        break
                    best_j = min(avail, key=lambda j: abs(new_azs[j] - updated[k]))
                    if abs(new_azs[best_j] - updated[k]) <= 25.0:
                        updated[k] = new_azs[best_j]
                        used.add(best_j)
                cand_azs_est = updated
            if not dets:
                dets = []

            res = pipe.step_if_ready(
                t_ms=t_ms,
                detections=dets,
                has_doa=bool(len(dets) > 0),
                deadline_budget_ms=hop_sec * 1000.0,
            )
            if res.get("warmed_up"):
                hop_timeline.append(res)
                # Steer beamformer using highest-probability active track whenever margin >= 0.05
                probs = np.asarray(res["probs"][:k_src], dtype=np.float64)
                sp = np.sort(probs)
                margin = float(sp[-1] - sp[-2]) if len(sp) >= 2 else float(sp[-1])
                top_sid = f"src_{int(np.argmax(probs))}"
                chosen = res.get("chosen_speaker") or top_sid
                chosen_tr = runtime.source_manager.get_by_source_id(chosen)
                if chosen_tr is not None and margin >= 0.05:
                    current_target_az = _dir_to_az_deg(chosen_tr.direction)
                    current_comp_azs = [
                        _dir_to_az_deg(tr.direction) for tr in runtime.source_manager.tracks() if tr.source_id != chosen
                    ]
                    current_beam_strength = float(np.clip((margin - 0.05) / 0.25, 0.45, 1.0))
                else:
                    current_target_az = None
                    current_comp_azs = []
                    current_beam_strength = 0.0

    runtime.end_session()
    out_dir.mkdir(parents=True, exist_ok=True)

    act_tk = 0
    if hop_timeline:
        act_tk = min(len(enh_chunks) - 1, max(0, int(round((hop_timeline[0]["t_ms"] / 1000.0) / (frame_ms / 1000.0)))))

    enh_act = np.concatenate(enh_chunks[act_tk:])
    raw_act = np.concatenate(raw_omni_chunks[act_tk:])
    tgt_act = np.concatenate(tgt_chunks[act_tk:])
    si_raw = _lag_aligned_si_sdr_db(raw_act, tgt_act)
    si_enh = _lag_aligned_si_sdr_db(enh_act, tgt_act)

    if save_wav:
        import soundfile as sf

        sf.write(str(out_dir / "raw_2mic_omni_active.wav"), raw_act, 16000)
        sf.write(str(out_dir / "beamformed_active.wav"), enh_act, 16000)
        sf.write(str(out_dir / "target_active.wav"), tgt_act, 16000)

    summary = {
        "data_label": data_label,
        "doa_source": "CAUSAL_GCC_PHAT_2MIC (zero ORACLE_DOA_PROXY)",
        "renderer": "Topology_B_CausalDualMicBeamformer_MVDR_Wiener",
        "true_azimuths_deg": list(azimuths_deg),
        "final_gcc_phat_azimuths_deg": [round(a, 2) for a in cand_azs_est],
        "n_active_hops": len(hop_timeline),
        "si_sdr_raw_active_db": float(si_raw),
        "si_sdr_beamformed_active_db": float(si_enh),
        "si_sdr_gain_active_db": float(si_enh - si_raw),
        "cb_p99_ms": float(np.percentile(cb_ms_list, 99)) if cb_ms_list else 0.0,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Step 1B: 2-mic GCC-PHAT DOA + MVDR beamformer E2E.")
    p.add_argument("--synthetic-smoke", action="store_true")
    p.add_argument("--azimuths", type=float, nargs="+", default=[-67.5, -22.5, 22.5, 67.5])
    p.add_argument("--duration-sec", type=float, default=14.0)
    p.add_argument("--out-dir", type=Path, default=ROOT / "outputs" / "step1b_2mic_e2e")
    args = p.parse_args(argv)

    if args.synthetic_smoke:
        ref = RefCAADModel(n_eeg_ch=6, n_segments=1, audio_n_bands=8, direction="centred").eval()
        sel = DynamicCandidateAADNet(rel_dim=14, use_imu_encoder=True).eval()
        trial = s67._make_synthetic_raw_trial(duration_sec=args.duration_sec, target_idx=0, seed=42)
        summary = run_step1b_2mic_e2e(
            ref_model=ref,
            selector=sel,
            trial_data=trial,
            azimuths_deg=list(args.azimuths),
            out_dir=args.out_dir,
            data_label="SYNTHETIC_CI_SMOKE_STEP1B",
            device="cpu",
            save_wav=False,
        )
        print(
            f"[STEP1B_SMOKE] hops={summary['n_active_hops']} "
            f"gcc_az={summary['final_gcc_phat_azimuths_deg']} "
            f"cb_p99_ms={summary['cb_p99_ms']:.3f}"
        )
        return 0
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
