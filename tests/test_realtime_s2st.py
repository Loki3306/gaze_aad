"""Unit & causality tests for ultra-low-latency AAD + S2ST (`src/deployment/realtime_s2st.py`)."""

from __future__ import annotations

import importlib
from pathlib import Path

import numpy as np

from src.deployment.realtime_s2st import (
    CausalStreamingS2STEngine,
    EnergyCausalVAD,
    S2STConfig,
    longest_common_prefix_len,
)


class _AlwaysSpeechVAD:
    def reset(self) -> None:
        pass

    def is_speech(self, frame_16k: np.ndarray):
        return True, 1.0


class _ScriptedASR:
    """Returns progressively longer hypotheses on each call to test LocalAgreement-2."""

    def __init__(self, responses: list[str]) -> None:
        self.responses = list(responses)
        self.calls = 0

    def transcribe(self, audio_16k: np.ndarray, prompt: str = "") -> str:
        idx = min(self.calls, len(self.responses) - 1)
        self.calls += 1
        return self.responses[idx]


class _MockMT:
    def __init__(self) -> None:
        self.calls: list[str] = []

    def translate(self, text: str) -> str:
        self.calls.append(text)
        return f"[ES] {text}"


class _MockTTS:
    def __init__(self) -> None:
        self.calls: list[str] = []

    def synthesize(self, text: str, out_sr_hz: int = 16000) -> np.ndarray:
        self.calls.append(text)
        # 100 ms tone at 0.4 amplitude
        n = int(0.10 * out_sr_hz)
        return np.full((n,), 0.4, dtype=np.float32)


def test_local_agreement_helper():
    assert longest_common_prefix_len(["Hello", "world,", "how"], ["hello", "world", "are"]) == 2
    assert longest_common_prefix_len(["One"], ["Two"]) == 0


def test_confidence_gate_blocks_unconfident_audio():
    asr = _ScriptedASR(["hello world test"])
    mt = _MockMT()
    tts = _MockTTS()
    eng = CausalStreamingS2STEngine(
        vad=_AlwaysSpeechVAD(),
        asr=asr,
        mt=mt,
        tts=tts,
        cfg=S2STConfig(min_confidence=0.20, decode_interval_ms=100.0, min_asr_audio_ms=100.0),
    )
    frame = np.full((320,), 0.1, dtype=np.float32)  # 20 ms
    for k in range(15):  # 300 ms
        out, evs = eng.step_frame(frame, chosen_speaker="sep_0", confidence_level=0.05, t_ms=(k + 1) * 20.0)
        assert evs == []
        assert np.allclose(out, frame, atol=1e-5)
    assert asr.calls == 0
    assert mt.calls == []
    assert tts.calls == []


def test_mid_utterance_local_agreement_and_wait_k_commit():
    # Pass 1: "hello world how are"
    # Pass 2: "hello world how is" -> LocalAgreement-2 commits "hello world how" (3 words == wait_k=3)
    # without waiting for silence!
    asr = _ScriptedASR(["hello world how are", "hello world how is"])
    mt = _MockMT()
    tts = _MockTTS()
    eng = CausalStreamingS2STEngine(
        vad=_AlwaysSpeechVAD(),
        asr=asr,
        mt=mt,
        tts=tts,
        cfg=S2STConfig(
            min_confidence=0.10,
            decode_interval_ms=200.0,
            min_asr_audio_ms=150.0,
            wait_k_words=3,
            duck_orig_gain=0.25,
        ),
    )
    frame = np.full((320,), 0.2, dtype=np.float32)
    all_events = []
    mixed_outputs = []
    for k in range(22):  # 440 ms -> 2 decode intervals (200 ms, 400 ms)
        out, evs = eng.step_frame(frame, chosen_speaker="sep_0", confidence_level=0.80, t_ms=(k + 1) * 20.0)
        all_events.extend(evs)
        mixed_outputs.append(out)

    assert len(all_events) == 1
    assert all_events[0].src_clause == "hello world how"
    assert all_events[0].tgt_clause == "[ES] hello world how"
    assert all_events[0].first_audio_latency_ms is not None
    # Verify TTS audio was mixed in and original audio was ducked (amplitude > 0.25)
    last_out = mixed_outputs[-1]
    assert float(np.mean(last_out)) > 0.35
    assert float(np.max(np.abs(last_out))) <= 0.98


def test_speaker_switch_flushes_buffers_and_prevents_bleed():
    asr = _ScriptedASR(["speaker zero words", "speaker one"])
    mt = _MockMT()
    tts = _MockTTS()
    eng = CausalStreamingS2STEngine(
        vad=_AlwaysSpeechVAD(),
        asr=asr,
        mt=mt,
        tts=tts,
        cfg=S2STConfig(min_confidence=0.10, decode_interval_ms=200.0, min_asr_audio_ms=100.0, wait_k_words=2),
    )
    frame = np.full((320,), 0.1, dtype=np.float32)
    # Speak on sep_0 for 220 ms (1st ASR call returns "speaker zero words", not yet committed by LA-2)
    for k in range(11):
        eng.step_frame(frame, chosen_speaker="sep_0", confidence_level=0.9, t_ms=(k + 1) * 20.0)

    # Switch to sep_1 -> must flush sep_0 buffer so "speaker zero words" never leaks into sep_1
    eng.step_frame(frame, chosen_speaker="sep_1", confidence_level=0.9, t_ms=240.0)
    assert eng.switch_flushes == 1
    assert eng._asr_buf.size == 320  # only the new sep_1 frame

    # EnergyCausalVAD sanity check
    vad = EnergyCausalVAD()
    assert vad.is_speech(np.zeros((320,), dtype=np.float32))[0] is False
    assert vad.is_speech(np.full((320,), 0.2, dtype=np.float32))[0] is True


def test_switch_hysteresis_ignores_brief_wobble():
    asr = _ScriptedASR(["hello world"])
    mt = _MockMT()
    tts = _MockTTS()
    eng = CausalStreamingS2STEngine(
        vad=_AlwaysSpeechVAD(),
        asr=asr,
        mt=mt,
        tts=tts,
        cfg=S2STConfig(min_confidence=0.05, switch_hysteresis_ms=200.0),
    )
    frame = np.full((320,), 0.1, dtype=np.float32)  # 20 ms
    # Lock on sep_0 for 100 ms
    for k in range(5):
        eng.step_frame(frame, chosen_speaker="sep_0", confidence_level=0.8, t_ms=(k + 1) * 20.0)
    # Brief 60 ms wobble to sep_1 (< 200 ms hysteresis) -> should NOT flush
    for k in range(3):
        eng.step_frame(frame, chosen_speaker="sep_1", confidence_level=0.8, t_ms=100.0 + (k + 1) * 20.0)
    assert eng.switch_flushes == 0
    # Back to sep_0
    eng.step_frame(frame, chosen_speaker="sep_0", confidence_level=0.8, t_ms=180.0)
    assert eng.switch_flushes == 0


def test_s2st_integrates_into_script_71_e2e(tmp_path: Path):
    import torch
    from src.models.dynamic_candidate_aad import DynamicCandidateAADNet
    from src.models.ref_c_aad import RefCAADModel
    from src.deployment.neural_separator import CausalNeuralSeparatorConfig, CausalOverlapNeuralSeparator

    s67 = importlib.import_module("scripts.67_dynamic_aad_raw_realtime_e2e")
    s71 = importlib.import_module("scripts.71_realtime_neural_aad_e2e")

    torch.manual_seed(5)
    ref_m = RefCAADModel(n_eeg_ch=6, n_segments=1, audio_n_bands=8, direction="centred").eval()
    sel_m = DynamicCandidateAADNet(rel_dim=16, use_imu_encoder=True, use_rel_tcn=True, rel_seq_ch=8).eval()
    td = s67._make_synthetic_raw_trial(duration_sec=13.0, target_idx=0, seed=5)
    sep = CausalOverlapNeuralSeparator(
        lambda x: np.stack([0.65 * x, 0.35 * x], axis=0),
        CausalNeuralSeparatorConfig(n_sources=2, input_sr_hz=16000, model_sr_hz=16000, context_sec=0.8, step_sec=0.20),
    )
    s2st = CausalStreamingS2STEngine(
        vad=_AlwaysSpeechVAD(),
        asr=_ScriptedASR(["hello there friend", "hello there friend today"]),
        mt=_MockMT(),
        tts=_MockTTS(),
        cfg=S2STConfig(min_confidence=0.0, decode_interval_ms=240.0, min_asr_audio_ms=200.0, wait_k_words=2),
    )
    res = s71.run_realtime_neural_aad_e2e(
        ref_model=ref_m,
        selector=sel_m,
        separator=sep,
        trial_data=td,
        out_dir=tmp_path,
        n_sources=2,
        azimuths_deg=[-22.5, 22.5],
        save_wav=True,
        s2st_engine=s2st,
    )
    assert res["s2st"] is not None
    assert (tmp_path / "aad_translated_30s.wav").exists()
