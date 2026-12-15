"""Unit tests for Speculative Incremental LLM + Gender-Locked TTS S2ST."""

from __future__ import annotations

import numpy as np

from src.deployment.speculative_llm_s2st import SpeculativeS2STConfig, SpeculativeStreamingS2ST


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


class _MockTranslator:
    def __init__(self) -> None:
        self.calls: list[tuple[str, str, bool]] = []

    def translate_continuation(
        self, *, english_so_far: str, target_spoken_so_far: str, force_complete: bool = False
    ) -> str:
        self.calls.append((english_so_far, target_spoken_so_far, force_complete))
        return "राजकुमार ने कहा" if not target_spoken_so_far else "हम यहाँ हैं"


class _MockGenderedTTS:
    def __init__(self) -> None:
        self.genders: list[str] = []

    def synthesize(self, text: str, out_sr_hz: int = 16000, gender: str = "unknown") -> np.ndarray:
        self.genders.append(gender)
        return np.full((int(0.10 * out_sr_hz),), 0.12, dtype=np.float32)


def _voiced(f0: float, sec: float = 0.02, sr: int = 16000) -> np.ndarray:
    t = np.arange(int(sec * sr), dtype=np.float32) / float(sr)
    return (0.20 * np.sin(2 * np.pi * f0 * t) + 0.10 * np.sin(4 * np.pi * f0 * t)).astype(np.float32)


def test_speculative_s2st_locks_gender_and_passes_context():
    tr = _MockTranslator()
    tts = _MockGenderedTTS()
    eng = SpeculativeStreamingS2ST(
        vad=_AlwaysSpeechVAD(),
        asr=_ScriptedASR(["replied prince baman", "replied prince baman we are"]),
        translator=tr,
        tts=tts,
        cfg=SpeculativeS2STConfig(decode_interval_ms=200.0, min_asr_audio_ms=150.0, min_commit_words=3),
    )
    frame_f = _voiced(220.0)
    evs_all = []
    for k in range(25):
        _, evs = eng.step_frame(frame_f, t_ms=(k + 1) * 20.0, force_flush=(k == 24))
        evs_all.extend(evs)

    assert len(evs_all) >= 1
    assert all(g == "female" for g in tts.genders)
    assert eng.summary()["locked_gender"] == "female"
