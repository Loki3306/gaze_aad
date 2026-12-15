"""Unit tests for Gemini Live native audio-to-audio S2ST (`src/deployment/gemini_live_s2st.py`)."""

from __future__ import annotations

from contextlib import asynccontextmanager
import sys
from types import SimpleNamespace

import numpy as np

from src.deployment.gemini_live_s2st import (
    GEMINI_VOICES,
    GeminiLiveS2STClient,
    GeminiLiveS2STConfig,
    float32_to_pcm16_bytes,
    pcm16_bytes_to_float32,
    select_voice,
)


def _voiced(f0: float, sec: float = 1.0, sr: int = 16000) -> np.ndarray:
    t = np.arange(int(sec * sr), dtype=np.float32) / float(sr)
    return (0.2 * np.sin(2 * np.pi * f0 * t) + 0.1 * np.sin(4 * np.pi * f0 * t)).astype(np.float32)


def test_pcm16_roundtrip_and_voice_lock():
    sig = _voiced(120.0, sec=0.5)
    b = float32_to_pcm16_bytes(sig)
    rec = pcm16_bytes_to_float32(b)
    assert np.allclose(sig, rec, atol=1e-4)

    v_m, g_m, _ = select_voice(_voiced(120.0, sec=1.0), "auto")
    v_f, g_f, _ = select_voice(_voiced(220.0, sec=1.0), "auto")
    assert v_m == GEMINI_VOICES["male"] and g_m == "male"
    assert v_f == GEMINI_VOICES["female"] and g_f == "female"


def test_gemini_live_client_mock_session(monkeypatch):
    # Provide lightweight stub for google.genai.types if google-genai isn't installed locally
    class _Blob:
        def __init__(self, data: bytes, mime_type: str) -> None:
            self.data = data
            self.mime_type = mime_type

    fake_google = SimpleNamespace(genai=SimpleNamespace(types=SimpleNamespace(Blob=_Blob)))
    monkeypatch.setitem(sys.modules, "google", fake_google)
    monkeypatch.setitem(sys.modules, "google.genai", fake_google.genai)
    monkeypatch.setitem(sys.modules, "google.genai.types", fake_google.genai.types)

    sent_blobs = []
    stream_ended = []

    class _FakeSession:
        async def send_realtime_input(self, *, audio=None, audio_stream_end=False):
            if audio is not None:
                sent_blobs.append(audio)
            if audio_stream_end:
                stream_ended.append(True)

        async def receive(self):
            # Emit 24 kHz translated audio chunk (200 ms)
            wav_24k = _voiced(200.0, sec=0.20, sr=24000)
            pcm_24k = float32_to_pcm16_bytes(wav_24k)
            part = SimpleNamespace(text="नमस्ते", inline_data=SimpleNamespace(data=pcm_24k))
            yield SimpleNamespace(
                server_content=SimpleNamespace(
                    model_turn=SimpleNamespace(parts=[part]),
                    turn_complete=True,
                )
            )

    @asynccontextmanager
    async def _factory(voice_name: str):
        assert voice_name == GEMINI_VOICES["male"]
        yield _FakeSession()

    client = GeminiLiveS2STClient(
        cfg=GeminiLiveS2STConfig(target_language="Hindi", chunk_ms=100.0, drain_timeout_sec=1.0),
        api_key="dummy",
        session_factory=_factory,
    )
    res = client.translate_stream(_voiced(125.0, sec=0.5), realtime_pace=False)
    assert len(sent_blobs) == 5
    assert sent_blobs[0].mime_type == "audio/pcm;rate=16000"
    assert stream_ended == [True]
    assert res["voice_used"] == GEMINI_VOICES["male"]
    assert res["n_output_chunks"] == 1
    assert res["output_audio_sec"] > 0.15
    assert float(np.max(np.abs(res["mixed_16k"]))) <= 0.98
