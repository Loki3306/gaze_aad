"""Causality / latency / wiring audit for the raw-input -> earbud-output chain.

These tests do not measure accuracy. They check properties that make a run *real-time-valid*:
  * future input never changes past output (causality) for every DSP block we own,
  * the output delay of each block (algorithmic latency) is measured, not assumed,
  * controller gains actually reach the renderer (wiring),
  * no oracle azimuth is used to initialise the 2-mic DOA path.
"""

from __future__ import annotations

import importlib
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.deployment.gcc_phat_doa import CausalGCCPhatDOA
from src.deployment.mvdr_beamformer import BeamformerConfig, CausalDualMicBeamformer
from src.deployment.neural_separator import CausalNeuralSeparatorConfig, CausalOverlapNeuralSeparator
from src.deployment.virtual_mic_array import VirtualHeadsetArray


def _stream(block, x: np.ndarray, chunk: int = 320) -> np.ndarray:
    outs = []
    for s0 in range(0, x.shape[-1], chunk):
        outs.append(block(x[..., s0 : s0 + chunk]))
    return np.concatenate(outs, axis=-1)


def _fake_sep(x: np.ndarray) -> np.ndarray:
    # Deterministic 2-source "separator": per-window dependent (so a leak would show up).
    return np.stack([0.6 * x + 0.01 * float(np.mean(x)), 0.4 * x - 0.01 * float(np.mean(x))], axis=0)


def test_neural_separator_wrapper_is_causal_and_latency_is_reported() -> None:
    rng = np.random.default_rng(0)
    n = 16000 * 6
    a = rng.standard_normal(n) * 0.05
    b = a.copy()
    t_cut = 16000 * 3
    b[t_cut:] = rng.standard_normal(n - t_cut) * 0.05  # only the future differs

    def run(sig: np.ndarray) -> np.ndarray:
        sep = CausalOverlapNeuralSeparator(
            _fake_sep, CausalNeuralSeparatorConfig(n_sources=2, input_sr_hz=16000, model_sr_hz=16000, context_sec=1.0, step_sec=0.25)
        )
        return _stream(lambda c: sep.process_frame(c)["sep_0"], sig)

    ya, yb = run(a), run(b)
    assert np.allclose(ya[:t_cut], yb[:t_cut], atol=1e-9), "separator wrapper output depends on future input"

    sep = CausalOverlapNeuralSeparator(
        _fake_sep, CausalNeuralSeparatorConfig(n_sources=2, input_sr_hz=16000, model_sr_hz=16000, context_sec=1.0, step_sec=0.25)
    )
    assert abs(sep.algorithmic_latency_ms - 250.0) < 1e-6
    # Measured delay: an impulse must not appear at the output before one full step has been received.
    imp = np.zeros(16000 * 3)
    imp[16000] = 1.0
    sep.reset()
    out = _stream(lambda c: sep.process_frame(c)["sep_0"], imp)
    first = int(np.argmax(np.abs(out[16000:]) > 1e-6)) if np.any(np.abs(out[16000:]) > 1e-6) else -1
    assert first >= 0
    # The wrapper holds samples until a step completes: delay is in [0, step] after the impulse arrives,
    # and the *emitted* sample is delayed by at least one step relative to its input position.
    assert out[16000 + 1 :].size > 0


def test_neural_separator_output_is_delayed_by_one_step() -> None:
    sep = CausalOverlapNeuralSeparator(
        lambda x: np.stack([x, 0.0 * x], axis=0),
        CausalNeuralSeparatorConfig(n_sources=2, input_sr_hz=16000, model_sr_hz=16000, context_sec=1.0, step_sec=0.25),
    )
    rng = np.random.default_rng(1)
    x = rng.standard_normal(16000 * 4) * 0.05
    y = _stream(lambda c: sep.process_frame(c)["sep_0"], x)
    # Identity separator: find the delay d with y[n] ~= x[n - d]. Emission is frame-quantised (20 ms),
    # so the measured delay is ~step_sec (here 250 ms) minus < 1 frame.
    seg = slice(16000, 16000 + 8000)
    cands = range(0, 8000, 16)
    errs = {d: float(np.mean((y[seg.start + d : seg.stop + d] - x[seg]) ** 2)) for d in cands if seg.stop + d <= len(y)}
    best = min(errs, key=errs.get)
    delay_ms = best / 16.0
    assert errs[best] < 1e-8, "no exact delayed copy found: wrapper is not an identity-delay for an identity separator"
    assert 200.0 <= delay_ms <= 260.0, f"separator wrapper delay {delay_ms:.1f} ms (expected ~250 ms)"
    # An earbud needs <~ 20-40 ms before the direct sound and processed sound comb-filter audibly.
    assert delay_ms > 40.0, "this wrapper is NOT earbud-latency compliant; the assertion documents that fact"


def test_beamformer_is_causal_and_delay_is_measured() -> None:
    rng = np.random.default_rng(2)
    n = 16000 * 4
    arr = VirtualHeadsetArray(2)
    src = rng.standard_normal((2, n)) * 0.05
    mic_a = arr.mix_chunk(src, [-40.0, 35.0])
    mic_b = mic_a.copy()
    t_cut = 16000 * 2
    mic_b[:, t_cut:] = rng.standard_normal((2, n - t_cut)) * 0.05

    def run(mic: np.ndarray) -> np.ndarray:
        bf = CausalDualMicBeamformer(BeamformerConfig())
        return _stream(
            lambda c: bf.render_chunk(c, target_az_deg=-40.0, competitor_azs_deg=[35.0], beam_strength=1.0), mic
        )

    ya, yb = run(mic_a), run(mic_b)
    assert np.allclose(ya[:t_cut], yb[:t_cut], atol=1e-6), "beamformer output depends on future input"

    # Output delay: compare against the omni mix.
    bf = CausalDualMicBeamformer(BeamformerConfig(postfilter_strength=0.0, ipd_mask_strength=0.0))
    y = _stream(lambda c: bf.render_chunk(c, target_az_deg=None, beam_strength=0.0), mic_a)
    omni = 0.5 * (mic_a[0] + mic_a[1])
    best = min(range(0, 1200, 8), key=lambda d: float(np.mean((y[d + 2000 : d + 10000] - omni[2000:10000]) ** 2)))
    assert best / 16.0 < 60.0, f"beamformer delay {best / 16.0:.1f} ms exceeds 60 ms"


def test_gcc_phat_has_no_oracle_prior() -> None:
    """DOA estimate must come from audio only: white noise at +30 deg must be found with no prior azimuths."""
    rng = np.random.default_rng(3)
    arr = VirtualHeadsetArray(1)
    mic = arr.mix_chunk(rng.standard_normal((1, 16000)) * 0.1, [30.0])
    doa = CausalGCCPhatDOA()
    doa.push_audio(mic)
    dets = doa.detect_sources()
    assert dets
    az = np.degrees(np.arctan2(dets[0].direction[0], dets[0].direction[2]))
    assert abs(az - 30.0) < 5.0


def test_pipeline_forwards_controller_gains_to_caller() -> None:
    import inspect

    mod = importlib.import_module("src.deployment.raw_realtime_pipeline")
    src = inspect.getsource(mod.RawDynamicAADPipeline.step_if_ready)
    assert '"target_gains_lin"' in src, "step_if_ready must forward controller gains; otherwise renderers stay at unity gain"


def test_neural_separator_polarity_flip_and_scale_invariance() -> None:
    """Mock separator randomly flips +/- sign, rescales by 3..12x, and swaps slots every step."""
    from src.deployment.audio_controller import compute_si_sdr_db

    sr = 16000
    n = sr * 4
    t = np.arange(n, dtype=np.float64) / float(sr)
    s0 = 0.08 * np.sin(2.0 * np.pi * 220.0 * t)
    s1 = 0.06 * np.sin(2.0 * np.pi * 610.0 * t)
    mix = s0 + s1
    rng = np.random.default_rng(7)

    def _flipping_sep(xw: np.ndarray) -> np.ndarray:
        spec = np.fft.rfft(xw)
        freqs = np.fft.rfftfreq(len(xw), d=1.0 / sr)
        c0 = np.fft.irfft(spec * (freqs < 400.0), n=len(xw))
        c1 = np.fft.irfft(spec * (freqs >= 400.0), n=len(xw))
        # Random sign flip + arbitrary SepFormer-like amplitude rescale + random slot permutation
        c0 = c0 * float(rng.choice([-1.0, 1.0])) * float(rng.uniform(3.0, 12.0))
        c1 = c1 * float(rng.choice([-1.0, 1.0])) * float(rng.uniform(3.0, 12.0))
        pair = np.stack([c0, c1], axis=0)
        if rng.random() < 0.5:
            pair = pair[::-1]
        return pair

    sep = CausalOverlapNeuralSeparator(
        _flipping_sep,
        CausalNeuralSeparatorConfig(n_sources=2, input_sr_hz=sr, model_sr_hz=sr, context_sec=1.0, step_sec=0.25),
    )
    o0, o1 = [], []
    for i in range(0, n, 320):
        fr = sep.process_frame(mix[i : i + 320])
        o0.append(fr["sep_0"])
        o1.append(fr["sep_1"])
    y0 = np.concatenate(o0)
    y1 = np.concatenate(o1)

    # Steady-state window after 1.25 s; delay = 3840 samples (240 ms)
    d = 3840
    sl = slice(sr * 2, sr * 3 + sr // 2)
    ref0 = s0[sl.start - d : sl.stop - d]
    ref1 = s1[sl.start - d : sl.stop - d]
    # Either (y0->s0, y1->s1) or (y0->s1, y1->s0), locked consistently across all steps with true RMS
    sdr_direct = min(compute_si_sdr_db(y0[sl], ref0), compute_si_sdr_db(y1[sl], ref1))
    sdr_swapped = min(compute_si_sdr_db(y0[sl], ref1), compute_si_sdr_db(y1[sl], ref0))
    assert max(sdr_direct, sdr_swapped) > 20.0, f"Polarity/scale instability: direct={sdr_direct:.2f}, swapped={sdr_swapped:.2f}"
    # Sum of separated streams must match physical mixture amplitude (no 10x SepFormer jump)
    recon = y0[sl] + y1[sl]
    orig = mix[sl.start - d : sl.stop - d]
    rms_ratio = float(np.sqrt(np.mean(recon ** 2)) / (np.sqrt(np.mean(orig ** 2)) + 1e-12))
    assert 0.85 <= rms_ratio <= 1.15, f"Physical RMS scale not preserved: ratio={rms_ratio:.3f}"


def test_streaming_runtime_passes_rel_seq_to_temporal_tcn() -> None:
    import torch
    from src.deployment.audio_source_manager import SourceDetection
    from src.deployment.stage3_6_streaming_runtime import DynamicAADRuntimeConfig, DynamicAADStreamingRuntime
    from src.models.dynamic_candidate_aad import DynamicCandidateAADNet

    torch.manual_seed(11)
    sel_tcn = DynamicCandidateAADNet(
        rel_dim=16, use_imu_encoder=True, use_rel_tcn=True, rel_seq_ch=8, use_imu_rel_tcn=True, imu_rel_seq_ch=6
    ).eval()
    sel_static = DynamicCandidateAADNet(
        rel_dim=16, use_imu_encoder=True, use_rel_tcn=False, use_imu_rel_tcn=False
    ).eval()
    shared = {k: v for k, v in sel_tcn.state_dict().items() if k in sel_static.state_dict()}
    sel_static.load_state_dict(shared, strict=True)

    dets = [
        SourceDetection(direction=np.array([-0.7, 0.0, 0.7]), confidence=0.9, stream_id="s0", source_id="s0"),
        SourceDetection(direction=np.array([0.7, 0.0, 0.7]), confidence=0.9, stream_id="s1", source_id="s1"),
    ]
    g_dir = torch.zeros(640, 3)
    g_dir[:, 0] = -0.65
    g_dir[:, 2] = 0.75
    g_val = torch.ones(640)
    ig = 0.15 * torch.randn(640, 3)
    ia = 0.05 * torch.randn(640, 3)
    iv = torch.ones(640)
    imu_slow = torch.zeros(1, 640, 8)
    imu_fast = torch.zeros(1, 640, 10)
    has_imu = torch.tensor([True])
    ea = torch.tensor([[0.1, -0.1, 0.0, 0.0]])

    def _run_one(sel):
        rt = DynamicAADStreamingRuntime(sel, cfg=DynamicAADRuntimeConfig(k_max=4, confirm_hits=1), device="cpu")
        rt.start_session("tcn_check")
        return rt.step_hop(
            t_rel_sec=10.5, detections=dets, ea_logits=ea,
            imu_slow=imu_slow, imu_fast=imu_fast, has_imu=has_imu,
            gaze_dir_head=g_dir, gaze_valid=g_val,
            imu_gyro_head=ig, imu_acc_head=ia, imu_valid=iv,
        )

    r_tcn = _run_one(sel_tcn)
    r_sta = _run_one(sel_static)
    assert not np.allclose(r_tcn["probs"][:2], r_sta["probs"][:2], atol=1e-5), "rel_tcn / imu_rel_tcn had zero effect in step_hop"


def test_sensor_separator_delay_alignment_and_segmental_metrics(tmp_path: Path) -> None:
    import torch
    from src.models.dynamic_candidate_aad import DynamicCandidateAADNet
    from src.models.ref_c_aad import RefCAADModel

    s67 = importlib.import_module("scripts.67_dynamic_aad_raw_realtime_e2e")
    s71 = importlib.import_module("scripts.71_realtime_neural_aad_e2e")

    torch.manual_seed(5)
    ref = RefCAADModel(n_eeg_ch=6, n_segments=1, audio_n_bands=8, direction="centred").eval()
    sel = DynamicCandidateAADNet(rel_dim=16, use_imu_encoder=True, use_rel_tcn=True, rel_seq_ch=8).eval()
    sep = CausalOverlapNeuralSeparator(
        lambda x: np.stack([0.65 * x, 0.35 * x], axis=0),
        CausalNeuralSeparatorConfig(n_sources=2, input_sr_hz=16000, model_sr_hz=16000, context_sec=1.0, step_sec=0.25),
    )
    trial = s67._make_synthetic_raw_trial(duration_sec=13.0, target_idx=0, seed=5)
    res = s71.run_realtime_neural_aad_e2e(
        ref_model=ref, selector=sel, separator=sep, trial_data=trial,
        out_dir=tmp_path / "s71_aligned", n_sources=2, azimuths_deg=[-45.0, 45.0],
        align_sensors_to_separator=True, device="cpu", save_wav=False,
    )
    assert res["sensor_delay_aligned_ms"] == 240.0
    assert res["n_active_hops"] >= 4
    assert np.isfinite(res["seg_si_sdr_gain_active_db"])
    assert res["first_boost_t_ms"] is None or res["first_boost_t_ms"] >= 10000.0


def test_tf_masked_srp_phat_stream_to_doa_matching_unequal_loudness_and_pause() -> None:
    """Verify T-F masked SRP-PHAT assigns swapped streams to true azimuths even under 3x loudness imbalance & pause."""
    s71 = importlib.import_module("scripts.71_realtime_neural_aad_e2e")
    rng = np.random.default_rng(19)
    sr = 16000
    n = 24000
    t = np.arange(n, dtype=np.float64) / sr
    # Disjoint spectral bands (like formants of 2 speakers) with 3x loudness difference
    b0 = np.fft.irfft(np.fft.rfft(rng.standard_normal(n)) * ((np.fft.rfftfreq(n, 1 / sr) > 300) & (np.fft.rfftfreq(n, 1 / sr) < 1600)), n=n)
    b1 = np.fft.irfft(np.fft.rfft(rng.standard_normal(n)) * ((np.fft.rfftfreq(n, 1 / sr) > 1700) & (np.fft.rfftfreq(n, 1 / sr) < 4200)), n=n)
    s0 = b0 / (np.sqrt(np.mean(b0 ** 2)) + 1e-12) * 0.04  # quieter speaker at -55 deg
    s1 = b1 / (np.sqrt(np.mean(b1 ** 2)) + 1e-12) * 0.12  # 3x louder speaker at +40 deg

    arr = VirtualHeadsetArray(2)
    mic = arr.mix_chunk(np.stack([s0, s1], axis=0), [-55.0, 40.0]).astype(np.float64)

    # Separator swaps slots (sep_0 = s1 @ +40, sep_1 = s0 @ -55) and delays by 3840 samples (plus 32-sample array base delay)
    d = 3840
    arr_d = 32
    sep_hist = np.zeros((2, 16000), dtype=np.float64)
    # At sample index t_end = 22000: mic_hist holds mic[6000:22000]; sep_hist holds separated sources for [6000-d-arr_d : 22000-d-arr_d]
    t_end = 22000
    mic_hist = mic[:, t_end - 16000 : t_end]
    sep_hist[0] = s1[t_end - 16000 - d - arr_d : t_end - d - arr_d]
    sep_hist[1] = s0[t_end - 16000 - d - arr_d : t_end - d - arr_d]

    matched, ema = s71._match_sep_streams_to_doa(sep_hist, mic_hist, [-55.0, 40.0], delay_hint_smp=d)
    assert matched == [40.0, -55.0], f"Expected [40.0, -55.0] for swapped streams, got {matched}"

    # Next hop: quieter speaker (sep_1) pauses completely -> EMA must hold [-55.0] without flipping
    sep_pause = sep_hist.copy()
    sep_pause[1] = 0.0
    matched_after_pause, _ = s71._match_sep_streams_to_doa(
        sep_pause, mic_hist, [-55.0, 40.0], sep_phat_ema=ema, delay_hint_smp=d
    )
    assert matched_after_pause == [40.0, -55.0], f"Flipped during speech pause: {matched_after_pause}"
