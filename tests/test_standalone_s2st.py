"""Unit tests for standalone gender-aware continuous S2ST (`src/deployment/standalone_s2st.py`)."""

from __future__ import annotations

import numpy as np

from src.deployment.standalone_s2st import (
    StandaloneS2STConfig,
    StandaloneStreamingS2ST,
    estimate_speaker_gender,
)


class _AlwaysSpeechVAD:
    def reset(self) -> None:
        pass

    def is_speech(self, frame_16k: np.ndarray):
        return True, 1.0


class _ScriptedASR:
    def __init__(self, responses: list[str]) -> None:
        self.responses = responses
        self.calls = 0

    def transcribe(self, audio_16k: np.ndarray, prompt: str = "") -> str:
        idx = min(self.calls, len(self.responses) - 1)
        self.calls += 1
        return self.responses[idx]


class _MockMT:
    def translate(self, text: str) -> str:
        return f"[HI] {text}"


class _MockGenderedTTS:
    def __init__(self) -> None:
        self.genders_seen: list[str] = []

    def synthesize(self, text: str, out_sr_hz: int = 16000, gender: str = "unknown") -> np.ndarray:
        self.genders_seen.append(gender)
        n = int(0.15 * out_sr_hz)
        return np.full((n,), 0.15, dtype=np.float32)


def _voiced_tone(f0_hz: float, sec: float = 0.5, sr: int = 16000) -> np.ndarray:
    t = np.arange(int(sec * sr), dtype=np.float32) / float(sr)
    # Fundamental + harmonics to mimic glottal speech waveform
    return (0.20 * np.sin(2 * np.pi * f0_hz * t) + 0.10 * np.sin(4 * np.pi * f0_hz * t)).astype(np.float32)


def test_estimate_speaker_gender_male_vs_female():
    g_m, f0_m = estimate_speaker_gender(_voiced_tone(120.0))
    g_f, f0_f = estimate_speaker_gender(_voiced_tone(220.0))
    assert g_m == "male" and 110.0 <= f0_m <= 130.0
    assert g_f == "female" and 205.0 <= f0_f <= 235.0


def test_standalone_s2st_routes_gender_and_crossfades():
    tts = _MockGenderedTTS()
    eng = StandaloneStreamingS2ST(
        vad=_AlwaysSpeechVAD(),
        asr=_ScriptedASR(["hello my friend how are", "hello my friend how are you"]),
        mt=_MockMT(),
        tts=tts,
        cfg=StandaloneS2STConfig(decode_interval_ms=200.0, min_asr_audio_ms=150.0, wait_k_words=5),
    )
    frame_m = _voiced_tone(125.0, sec=0.02)
    evs_all = []
    for k in range(25):  # 500 ms
        _, evs = eng.step_frame(frame_m, t_ms=(k + 1) * 20.0, force_flush=(k == 24))
        evs_all.extend(evs)

    assert len(evs_all) >= 1
    assert tts.genders_seen[0] == "male"
    assert eng.summary()["detected_gender"] == "male"
