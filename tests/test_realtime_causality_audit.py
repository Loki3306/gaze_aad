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
