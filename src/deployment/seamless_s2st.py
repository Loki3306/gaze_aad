"""100% Offline End-to-End Speech-to-Speech Translation via SeamlessM4T-v2.

Eliminates ASR -> MT -> TTS text-chopping seams by translating complete
VAD-segmented speech clauses directly from 16 kHz English audio into
16 kHz target speech (`facebook/seamless-m4t-v2-large`, fp16 on T4 GPU).
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import time
from typing import Any, Dict, List, Optional, Protocol

import numpy as np

from src.deployment.realtime_s2st import CausalVADProtocol, _match_rms, _resample_linear

_ISO1_TO_SEAMLESS = {
    "en": "eng",
    "hi": "hin",
    "es": "spa",
    "fr": "fra",
    "de": "deu",
    "pt": "por",
    "ru": "rus",
    "ar": "arb",
    "bn": "ben",
    "ta": "tam",
    "te": "tel",
}


class DirectS2STBackendProtocol(Protocol):
    def translate_audio(self, audio_16k: np.ndarray, out_sr_hz: int = 16000) -> np.ndarray:
        ...


class SeamlessM4Tv2Backend:
    """Offline `facebook/seamless-m4t-v2-large` speech-to-speech backend."""

    def __init__(
        self,
        tgt_lang: str = "hin",
        device: str = "cuda",
        model_id: str = "facebook/seamless-m4t-v2-large",
        target_rms: float = 0.10,
    ) -> None:
        import torch
        from transformers import AutoProcessor, SeamlessM4Tv2Model

        self.tgt_lang = _ISO1_TO_SEAMLESS.get(tgt_lang, tgt_lang)
        self.device = torch.device(device if (device == "cpu" or torch.cuda.is_available()) else "cpu")
        self.dtype = torch.float16 if self.device.type == "cuda" else torch.float32
        self.target_rms = float(target_rms)

        self.processor = AutoProcessor.from_pretrained(model_id)
        self.model = SeamlessM4Tv2Model.from_pretrained(model_id, torch_dtype=self.dtype).to(self.device)
        self.model.eval()
        self.native_sr = int(getattr(self.model.config, "sampling_rate", 16000))

    def translate_audio(self, audio_16k: np.ndarray, out_sr_hz: int = 16000) -> np.ndarray:
        import torch

        x = np.asarray(audio_16k, dtype=np.float32).reshape(-1)
        if x.size < 3200:
            return np.zeros((0,), dtype=np.float32)

        inputs = self.processor(audio=x, sampling_rate=16000, return_tensors="pt")
        moved = {}
        for k, v in inputs.items():
            if torch.is_floating_point(v):
                moved[k] = v.to(self.device, dtype=self.dtype)
            else:
                moved[k] = v.to(self.device)

        with torch.no_grad():
            out = self.model.generate(**moved, tgt_lang=self.tgt_lang)[0]
        wav = out.detach().cpu().float().numpy().squeeze().astype(np.float32)
        if self.native_sr != int(out_sr_hz):
            wav = _resample_linear(wav, self.native_sr, int(out_sr_hz))
        return _match_rms(wav, target_rms=self.target_rms)


@dataclass
class SeamlessS2STConfig:
    sample_rate_hz: int = 16000
    min_chunk_sec: float = 1.5
    max_chunk_sec: float = 4.5
    vad_silence_hang_ms: float = 260.0
    orig_duck_gain: float = 0.08
    tts_gain: float = 1.0
    duck_ramp_alpha: float = 0.20
    crossfade_samples: int = 320


@dataclass
class SeamlessEvent:
    t_ms: float
    input_sec: float
    output_sec: float
    compute_ms: float
    first_audio_latency_ms: float


class SeamlessStreamingS2ST:
    """VAD-segmented causal streaming wrapper around `SeamlessM4Tv2Backend`."""

    def __init__(
        self,
        vad: CausalVADProtocol,
        backend: DirectS2STBackendProtocol,
        cfg: Optional[SeamlessS2STConfig] = None,
    ) -> None:
        self.vad = vad
        self.backend = backend
        self.cfg = cfg or SeamlessS2STConfig()
        self.sr = int(self.cfg.sample_rate_hz)
        self.min_samples = int(round(self.cfg.min_chunk_sec * self.sr))
        self.max_samples = int(round(self.cfg.max_chunk_sec * self.sr))

        self._buf = np.zeros((0,), dtype=np.float32)
        self._speech_active = False
        self._onset_ms: Optional[float] = None
        self._silence_ms = 0.0

        self._tts_fifo: deque[float] = deque()
        self._current_duck_gain = 1.0
        self.events: List[SeamlessEvent] = []

    def _enqueue_crossfaded(self, wav: np.ndarray) -> None:
        if wav.size == 0:
            return
        cf = min(int(self.cfg.crossfade_samples), len(self._tts_fifo), wav.size)
        if cf > 0:
            tail = np.array([self._tts_fifo.pop() for _ in range(cf)][::-1], dtype=np.float32)
            fo = np.linspace(1.0, 0.0, cf, dtype=np.float32)
            fi = np.linspace(0.0, 1.0, cf, dtype=np.float32)
            self._tts_fifo.extend((tail * fo + wav[:cf] * fi).tolist())
            self._tts_fifo.extend(wav[cf:].tolist())
        else:
            self._tts_fifo.extend(wav.tolist())

    def _flush_chunk(self, t_ms: float) -> Optional[SeamlessEvent]:
        if self._buf.size < 4800:  # < 300 ms
            self._buf = np.zeros((0,), dtype=np.float32)
            self._onset_ms = None
            return None

        inp = self._buf
        onset = self._onset_ms if self._onset_ms is not None else t_ms
        self._buf = np.zeros((0,), dtype=np.float32)
        self._onset_ms = None

        t0 = time.perf_counter()
        wav = self.backend.translate_audio(inp, out_sr_hz=self.sr)
        compute_ms = (time.perf_counter() - t0) * 1000.0
        self._enqueue_crossfaded(wav)

        ev = SeamlessEvent(
            t_ms=float(t_ms),
            input_sec=round(float(inp.size) / float(self.sr), 2),
            output_sec=round(float(wav.size) / float(self.sr), 2),
            compute_ms=float(compute_ms),
            first_audio_latency_ms=float(t_ms - onset) + float(compute_ms),
        )
        self.events.append(ev)
        return ev

    def step_frame(
        self,
        frame_16k: np.ndarray,
        *,
        t_ms: float,
        force_flush: bool = False,
    ) -> tuple[np.ndarray, List[SeamlessEvent]]:
        x = np.asarray(frame_16k, dtype=np.float32).reshape(-1)
        frame_ms = 1000.0 * float(x.size) / float(self.sr)
        events: List[SeamlessEvent] = []

        is_sp, _ = self.vad.is_speech(x)
        if is_sp:
            if not self._speech_active:
                self._speech_active = True
                self._onset_ms = float(t_ms)
            self._silence_ms = 0.0
            self._buf = np.concatenate([self._buf, x])
        elif self._speech_active:
            self._silence_ms += frame_ms
            self._buf = np.concatenate([self._buf, x])

        pause_flush = (
            self._speech_active
            and (self._buf.size >= self.min_samples)
            and (self._silence_ms >= float(self.cfg.vad_silence_hang_ms))
        )
        cap_flush = self._buf.size >= self.max_samples

        if pause_flush or cap_flush or (force_flush and self._buf.size > 0):
            ev = self._flush_chunk(t_ms)
            if ev is not None:
                events.append(ev)
            self._speech_active = False
            self._silence_ms = 0.0

        n = x.size
        has_tts = len(self._tts_fifo) > 0
        target_duck = float(self.cfg.orig_duck_gain) if has_tts else 1.0
        a = float(self.cfg.duck_ramp_alpha)
        self._current_duck_gain = (1.0 - a) * self._current_duck_gain + a * target_duck

        tts_chunk = np.zeros((n,), dtype=np.float32)
        take = min(n, len(self._tts_fifo))
        for i in range(take):
            tts_chunk[i] = self._tts_fifo.popleft()

        mixed = self._current_duck_gain * x + float(self.cfg.tts_gain) * tts_chunk
        peak = float(np.max(np.abs(mixed))) if mixed.size > 0 else 0.0
        if peak > 0.98:
            mixed = mixed * (0.98 / peak)
        return mixed.astype(np.float32), events

    def summary(self) -> Dict[str, Any]:
        comp = [e.compute_ms for e in self.events]
        lat = [e.first_audio_latency_ms for e in self.events]
        return {
            "n_events": len(self.events),
            "compute_p50_ms": float(np.median(comp)) if comp else 0.0,
            "first_audio_latency_p50_ms": float(np.median(lat)) if lat else None,
            "events": [
                {
                    "t_ms": round(e.t_ms, 1),
                    "in_sec": e.input_sec,
                    "out_sec": e.output_sec,
                    "compute_ms": round(e.compute_ms, 1),
                }
                for e in self.events
            ],
        }
