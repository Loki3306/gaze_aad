"""Native real-time audio-to-audio Speech-to-Speech Translation via Gemini Live API.

Streams `16 kHz` 16-bit PCM mono audio over a persistent bidirectional WebSocket
(`google-genai` `client.aio.live.connect`) and receives natural `24 kHz` PCM
translated speech back in real time, preserving prosody and continuous flow.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
import logging
import os
import time
from typing import Any, Dict, List, Optional

import numpy as np

from src.deployment.realtime_s2st import _match_rms, _resample_linear
from src.deployment.standalone_s2st import estimate_speaker_gender

logger = logging.getLogger(__name__)

# Prebuilt Gemini Live voices grouped by gender
GEMINI_VOICES = {
    "male": "Charon",
    "female": "Aoede",
    "unknown": "Puck",
}


@dataclass
class GeminiLiveS2STConfig:
    model: str = "gemini-2.5-flash-native-audio-preview-12-2025"
    target_language: str = "Hindi"
    voice_preference: str = "auto"  # "auto" | "male" | "female" | exact voice name
    input_sr_hz: int = 16000
    output_sr_hz: int = 24000
    chunk_ms: float = 40.0
    orig_duck_gain: float = 0.08
    target_tts_rms: float = 0.10
    drain_timeout_sec: float = 8.0
    min_turn_sec: float = 1.2  # allow early VAD pause flush after 1.2s
    max_turn_sec: float = 2.2  # hard cap so latency never exceeds ~2.2s + RTT
    vad_pause_ms: float = 180.0
    thinking_budget: int = 0  # disable internal thinking monologue for lowest latency


def float32_to_pcm16_bytes(x: np.ndarray) -> bytes:
    arr = np.clip(np.asarray(x, dtype=np.float32).reshape(-1), -1.0, 1.0)
    return (arr * 32767.0).astype("<i2").tobytes()


def pcm16_bytes_to_float32(data: bytes) -> np.ndarray:
    if not data:
        return np.zeros((0,), dtype=np.float32)
    return np.frombuffer(data, dtype="<i2").astype(np.float32) / 32768.0


def build_interpreter_instruction(target_language: str) -> str:
    return (
        f"You are a simultaneous speech-to-speech interpreter. "
        f"Listen continuously to the incoming English audio stream and immediately speak ONLY "
        f"the natural, fluent {target_language} translation. "
        f"Never answer questions, never add commentary or greetings, and match the speaker's pace and tone."
    )


def select_voice(audio_16k: np.ndarray, preference: str = "auto") -> tuple[str, str, float]:
    """Lock a single voice from initial audio (never flips mid-stream)."""
    pref = preference.strip()
    if pref.lower() in ("male", "female"):
        return GEMINI_VOICES[pref.lower()], pref.lower(), 0.0
    if pref.lower() != "auto":
        return pref, "custom", 0.0

    # Inspect up to the first 3 seconds of audio to lock gender once
    probe = np.asarray(audio_16k[: 16000 * 3], dtype=np.float32)
    gender, f0 = estimate_speaker_gender(probe, sr_hz=16000)
    return GEMINI_VOICES.get(gender, GEMINI_VOICES["unknown"]), gender, float(f0)


class GeminiLiveS2STClient:
    """Async/sync client streaming 16 kHz audio through Gemini Live API."""

    def __init__(
        self,
        cfg: Optional[GeminiLiveS2STConfig] = None,
        api_key: Optional[str] = None,
        session_factory: Any = None,
    ) -> None:
        self.cfg = cfg or GeminiLiveS2STConfig()
        self.api_key = api_key or os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
        self._session_factory = session_factory

    def _default_session_cm(self, voice_name: str):
        from google import genai
        from google.genai import types

        if not self.api_key:
            raise ValueError("GEMINI_API_KEY is required for GeminiLiveS2STClient")
        client = genai.Client(api_key=self.api_key)
        config = types.LiveConnectConfig(
            response_modalities=["AUDIO"],
            system_instruction=types.Content(
                parts=[types.Part.from_text(text=build_interpreter_instruction(self.cfg.target_language))]
            ),
            speech_config=types.SpeechConfig(
                voice_config=types.VoiceConfig(
                    prebuilt_voice_config=types.PrebuiltVoiceConfig(voice_name=voice_name)
                )
            ),
            realtime_input_config=types.RealtimeInputConfig(
                automatic_activity_detection=types.AutomaticActivityDetection(disabled=False),
                activity_handling=types.ActivityHandling.NO_INTERRUPTION,
            ),
            output_audio_transcription=types.AudioTranscriptionConfig(),
            thinking_config=types.ThinkingConfig(thinking_budget=int(self.cfg.thinking_budget)),
        )
        return client.aio.live.connect(model=self.cfg.model, config=config)

    async def translate_stream_async(
        self,
        audio_16k: np.ndarray,
        *,
        realtime_pace: bool = True,
    ) -> Dict[str, Any]:
        from google.genai import types

        x = np.asarray(audio_16k, dtype=np.float32).reshape(-1)
        sr = int(self.cfg.input_sr_hz)
        voice_name, locked_gender, locked_f0 = select_voice(x, self.cfg.voice_preference)

        chunk_samples = max(160, int(round(self.cfg.chunk_ms * sr / 1000.0)))
        chunk_sec = float(chunk_samples) / float(sr)

        # Output timeline has room for input + drain tail
        drain_samples = int(round(self.cfg.drain_timeout_sec * sr))
        out_tts = np.zeros((x.size + drain_samples,), dtype=np.float32)
        write_cursor = 0
        first_audio_ms: Optional[float] = None
        recv_chunks = 0
        recv_samples = 0
        transcript_parts: List[str] = []
        done_sending = asyncio.Event()

        cm = (
            self._session_factory(voice_name)
            if self._session_factory is not None
            else self._default_session_cm(voice_name)
        )

        async with cm as session:
            t0 = time.perf_counter()

            async def _sender() -> None:
                min_turn_samples = int(round(float(self.cfg.min_turn_sec) * sr))
                max_turn_samples = int(round(float(self.cfg.max_turn_sec) * sr))
                turn_samples = 0
                silence_ms = 0.0
                for s0 in range(0, x.size, chunk_samples):
                    seg = x[s0 : s0 + chunk_samples]
                    pcm = float32_to_pcm16_bytes(seg)
                    await session.send_realtime_input(
                        audio=types.Blob(data=pcm, mime_type=f"audio/pcm;rate={sr}")
                    )
                    turn_samples += seg.size
                    rms = float(np.sqrt(np.mean(seg * seg) + 1e-12))
                    if rms < 0.015:
                        silence_ms += float(self.cfg.chunk_ms)
                    else:
                        silence_ms = 0.0

                    if realtime_pace:
                        await asyncio.sleep(chunk_sec)

                    pause_flush = (turn_samples >= min_turn_samples) and (silence_ms >= float(self.cfg.vad_pause_ms))
                    cap_flush = turn_samples >= max_turn_samples
                    if (pause_flush or cap_flush) and (s0 + chunk_samples) < x.size:
                        await session.send_realtime_input(audio_stream_end=True)
                        turn_samples = 0
                        silence_ms = 0.0
                await session.send_realtime_input(audio_stream_end=True)
                done_sending.set()

            async def _receiver() -> None:
                nonlocal write_cursor, first_audio_ms, recv_chunks, recv_samples
                try:
                    while True:
                        got_any = False
                        async for resp in session.receive():
                            got_any = True
                            sc = getattr(resp, "server_content", None)
                            if sc is None:
                                continue
                            if getattr(sc, "interrupted", False):
                                print("[gemini_live] interrupted")
                            out_tr = getattr(sc, "output_transcription", None)
                            if out_tr and getattr(out_tr, "text", None):
                                transcript_parts.append(str(out_tr.text))
                            mt = getattr(sc, "model_turn", None)
                            if mt and getattr(mt, "parts", None):
                                for part in mt.parts:
                                    txt = getattr(part, "text", None)
                                    if txt:
                                        transcript_parts.append(str(txt))
                                    inline = getattr(part, "inline_data", None)
                                    data = getattr(inline, "data", None) if inline is not None else None
                                    if data:
                                        elapsed_ms = (time.perf_counter() - t0) * 1000.0
                                        if first_audio_ms is None:
                                            first_audio_ms = elapsed_ms
                                        wav_24k = pcm16_bytes_to_float32(data)
                                        wav_16k = _resample_linear(wav_24k, int(self.cfg.output_sr_hz), sr)
                                        recv_chunks += 1
                                        recv_samples += wav_16k.size
                                        wall_smp = int(round((elapsed_ms / 1000.0) * sr)) if realtime_pace else write_cursor
                                        pos = max(write_cursor, wall_smp)
                                        end = min(out_tts.size, pos + wav_16k.size)
                                        if end > pos:
                                            out_tts[pos:end] += wav_16k[: end - pos]
                                            write_cursor = end
                            if done_sending.is_set() and getattr(sc, "turn_complete", False):
                                return
                        if done_sending.is_set() and not got_any:
                            return
                        if not got_any:
                            await asyncio.sleep(0.05)
                except asyncio.CancelledError:
                    pass
                except Exception as exc:
                    print(f"[gemini_live] receiver error: {exc!r}")
                    logger.warning("Gemini Live receiver error: %s", exc)

            send_task = asyncio.create_task(_sender())
            recv_task = asyncio.create_task(_receiver())
            await send_task
            try:
                await asyncio.wait_for(recv_task, timeout=float(self.cfg.drain_timeout_sec))
            except asyncio.TimeoutError:
                recv_task.cancel()
                await asyncio.gather(recv_task, return_exceptions=True)

        # Normalize translated track to target RMS and mix with ducked original
        if recv_samples > 0:
            active_mask = np.abs(out_tts) > 1e-5
            if np.any(active_mask):
                rms = float(np.sqrt(np.mean(out_tts[active_mask] ** 2) + 1e-12))
                if rms > 1e-6:
                    out_tts = out_tts * (float(self.cfg.target_tts_rms) / rms)
                    out_tts = np.clip(out_tts, -0.85, 0.85)

        used_len = max(x.size, write_cursor)
        mixed = np.zeros((used_len,), dtype=np.float32)
        orig_padded = np.zeros((used_len,), dtype=np.float32)
        orig_padded[: x.size] = x
        tts_active = np.abs(out_tts[:used_len]) > 1e-4
        duck = np.where(tts_active, float(self.cfg.orig_duck_gain), 1.0).astype(np.float32)
        mixed = duck * orig_padded + out_tts[:used_len]
        peak = float(np.max(np.abs(mixed))) if mixed.size > 0 else 0.0
        if peak > 0.98:
            mixed = mixed * (0.98 / peak)

        return {
            "model": self.cfg.model,
            "target_language": self.cfg.target_language,
            "voice_used": voice_name,
            "locked_gender": locked_gender,
            "locked_f0_hz": round(locked_f0, 1),
            "first_audio_latency_ms": round(first_audio_ms, 1) if first_audio_ms is not None else None,
            "n_output_chunks": recv_chunks,
            "output_audio_sec": round(float(recv_samples) / float(sr), 2),
            "text": "".join(transcript_parts).strip(),
            "input_16k": x,
            "translated_only_16k": out_tts[:used_len],
            "mixed_16k": mixed,
        }

    def translate_stream(self, audio_16k: np.ndarray, *, realtime_pace: bool = True) -> Dict[str, Any]:
        return asyncio.run(self.translate_stream_async(audio_16k, realtime_pace=realtime_pace))
