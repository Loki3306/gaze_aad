"""Unit tests for SeamlessM4T-v2 streaming S2ST wrapper (`src/deployment/seamless_s2st.py`)."""

from __future__ import annotations

import numpy as np

from src.deployment.seamless_s2st import SeamlessS2STConfig, SeamlessStreamingS2ST


class _MockVAD:
    def __init__(self, speech_frames: int) -> None:
        self.speech_frames = speech_frames
        self.i = 0

    def reset(self) -> None:
        self.i = 0

    def is_speech(self, frame_16k: np.ndarray):
        self.i += 1
        return (self.i <= self.speech_frames), (1.0 if self.i <= self.speech_frames else 0.0)


class _MockSeamless:
    def __init__(self) -> None:
        self.calls: list[int] = []

    def translate_audio(self, audio_16k: np.ndarray, out_sr_hz: int = 16000) -> np.ndarray:
        self.calls.append(audio_16k.size)
        return np.full((int(0.5 * out_sr_hz),), 0.10, dtype=np.float32)


def test_seamless_vad_pause_and_ducking():
    backend = _MockSeamless()
    # 80 frames of speech (1.6 s) followed by 20 frames of silence (400 ms)
    eng = SeamlessStreamingS2ST(
        vad=_MockVAD(speech_frames=80),
        backend=backend,
        cfg=SeamlessS2STConfig(min_chunk_sec=1.5, max_chunk_sec=4.5, vad_silence_hang_ms=260.0, orig_duck_gain=0.10),
    )
    frame = np.full((320,), 0.2, dtype=np.float32)
    evs_all = []
    outs = []
    for k in range(100):
        out, evs = eng.step_frame(frame, t_ms=(k + 1) * 20.0)
        evs_all.extend(evs)
        outs.append(out)

    assert len(evs_all) == 1
    assert len(backend.calls) == 1
    assert float(np.max(np.abs(np.concatenate(outs)))) <= 0.98
