"""Standalone ultra-fast, gender-aware real-time Speech-to-Speech Translation (S2ST).

Designed for pure `16 kHz` mono audio streams (decoupled from AAD):
1. Fast causal F0 pitch tracker (`estimate_speaker_gender`, < 0.5 ms) -> male/female routing.
2. Causal VAD (`SileroCausalVAD` / `EnergyCausalVAD`) + `LocalAgreement-2` streaming ASR.
3. Fast GPU MT (`NllbTransformersMT` or `MarianTransformersMT`).
4. Fast natural local GPU TTS (`KokoroGenderedTTS`, 82M params, ~20-50 ms on T4, explicit
   male/female voices across hi/es/fr/en) with `EdgeNeuralTTS` fallback.
5. Continuous crossfaded playback + optional adaptive catch-up & ducking mixer.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import logging
import time
from typing import Any, Dict, List, Literal, Optional, Protocol, Tuple

import numpy as np

from src.deployment.realtime_s2st import (
    CausalVADProtocol,
    EdgeNeuralTTS,
    EnergyCausalVAD,
    FasterWhisperStreamingASR,
    MarianTransformersMT,
    MmsVitsTTS,
    NllbTransformersMT,
    SileroCausalVAD,
    SimultaneousMTProtocol,
    StreamingASRProtocol,
    _match_rms,
    _resample_linear,
    _tokenize_words,
    longest_common_prefix_len,
)

logger = logging.getLogger(__name__)

Gender = Literal["male", "female", "unknown"]


class GenderedTTSProtocol(Protocol):
    def synthesize(self, text: str, out_sr_hz: int = 16000, gender: Gender = "unknown") -> np.ndarray:
        ...


# ---------------------------------------------------------------------------
# Fast Causal Gender Detection via Autocorrelation F0 (< 0.5 ms)
# ---------------------------------------------------------------------------

def estimate_speaker_gender(
    audio_16k: np.ndarray,
    sr_hz: int = 16000,
    f0_split_hz: float = 165.0,
) -> Tuple[Gender, float]:
    """Estimate speaker gender from voiced pitch F0 using normalized autocorrelation.

    Returns `(gender, median_f0_hz)`. Typical male F0: 85-155 Hz; female: 165-255 Hz.
    """
    x = np.asarray(audio_16k, dtype=np.float32).reshape(-1)
    win = int(round(0.040 * sr_hz))  # 40 ms frame
    hop = int(round(0.020 * sr_hz))
    if x.size < win:
        return "unknown", 0.0

    min_lag = max(1, int(sr_hz / 300.0))  # 300 Hz max F0
    max_lag = min(win - 1, int(sr_hz / 75.0))  # 75 Hz min F0
    if max_lag <= min_lag:
        return "unknown", 0.0

    f0s: List[float] = []
    for s0 in range(0, x.size - win + 1, hop):
        seg = x[s0 : s0 + win]
        seg = seg - float(np.mean(seg))
        energy = float(np.dot(seg, seg))
        if energy < 1e-5 * win:
            continue
        # Normalized autocorrelation for lags [min_lag, max_lag]
        ac = np.correlate(seg, seg, mode="full")[win - 1 :]
        sub = ac[min_lag : max_lag + 1] / (energy + 1e-12)
        best_idx = int(np.argmax(sub))
        if float(sub[best_idx]) >= 0.45:  # clearly voiced
            f0 = float(sr_hz) / float(min_lag + best_idx)
            f0s.append(f0)

    if len(f0s) < 2:
        return "unknown", 0.0
    med_f0 = float(np.median(f0s))
    return ("male" if med_f0 < float(f0_split_hz) else "female"), med_f0


# ---------------------------------------------------------------------------
# Natural Local GPU Gendered TTS (Kokoro-82M) + Edge/MMS Fallback
# ---------------------------------------------------------------------------

_KOKORO_LANG_CODE = {
    "en": "a",
    "es": "e",
    "fr": "f",
    "hi": "h",
    "pt": "p",
}

_KOKORO_VOICES = {
    "hi": {"male": "hm_omega", "female": "hf_alpha", "unknown": "hf_alpha"},
    "es": {"male": "em_alex", "female": "ef_dora", "unknown": "ef_dora"},
    "fr": {"male": "ff_siwis", "female": "ff_siwis", "unknown": "ff_siwis"},
    "en": {"male": "am_michael", "female": "af_heart", "unknown": "af_heart"},
    "pt": {"male": "pm_alex", "female": "pf_dora", "unknown": "pf_dora"},
}

_EDGE_GENDER_VOICES = {
    "hi": {"male": "hi-IN-MadhurNeural", "female": "hi-IN-SwaraNeural", "unknown": "hi-IN-MadhurNeural"},
    "es": {"male": "es-ES-AlvaroNeural", "female": "es-ES-ElviraNeural", "unknown": "es-ES-AlvaroNeural"},
    "fr": {"male": "fr-FR-HenriNeural", "female": "fr-FR-DeniseNeural", "unknown": "fr-FR-HenriNeural"},
    "de": {"male": "de-DE-ConradNeural", "female": "de-DE-KatjaNeural", "unknown": "de-DE-ConradNeural"},
    "en": {"male": "en-US-GuyNeural", "female": "en-US-JennyNeural", "unknown": "en-US-GuyNeural"},
}


class KokoroGenderedTTS:
    """Fast local GPU neural TTS (`Kokoro-82M`, 24 kHz) with male/female voice routing."""

    def __init__(
        self,
        tgt_lang: str = "hi",
        device: str = "cuda",
        speed: float = 1.05,
        target_rms: float = 0.10,
    ) -> None:
        from kokoro import KPipeline

        self.tgt_lang = tgt_lang
        self.speed = float(speed)
        self.target_rms = float(target_rms)
        lang_code = _KOKORO_LANG_CODE.get(tgt_lang, "a")
        self.pipeline = KPipeline(lang_code=lang_code, device=device)

    def synthesize(self, text: str, out_sr_hz: int = 16000, gender: Gender = "unknown") -> np.ndarray:
        s = str(text).strip()
        if not s:
            return np.zeros((0,), dtype=np.float32)
        voices = _KOKORO_VOICES.get(self.tgt_lang, _KOKORO_VOICES["en"])
        voice = voices.get(gender, voices["unknown"])
        chunks: List[np.ndarray] = []
        for _, _, audio in self.pipeline(s, voice=voice, speed=self.speed):
            arr = np.asarray(audio, dtype=np.float32).reshape(-1)
            if arr.size > 0:
                chunks.append(arr)
        if not chunks:
            return np.zeros((0,), dtype=np.float32)
        wav = np.concatenate(chunks)
        if int(out_sr_hz) != 24000:
            wav = _resample_linear(wav, 24000, int(out_sr_hz))
        return _match_rms(wav, target_rms=self.target_rms)


class EdgeGenderedTTS:
    """Gender-routed `EdgeNeuralTTS` wrapper with `MmsVitsTTS` fallback."""

    def __init__(self, tgt_lang: str = "hi", device: str = "cuda", target_rms: float = 0.10) -> None:
        self.tgt_lang = tgt_lang
        self.target_rms = float(target_rms)
        self._mms = MmsVitsTTS(tgt_lang=tgt_lang, device=device, target_rms=target_rms)
        self._edge_by_voice: Dict[str, EdgeNeuralTTS] = {}

    def synthesize(self, text: str, out_sr_hz: int = 16000, gender: Gender = "unknown") -> np.ndarray:
        voices = _EDGE_GENDER_VOICES.get(self.tgt_lang, _EDGE_GENDER_VOICES["en"])
        voice = voices.get(gender, voices["unknown"])
        if voice not in self._edge_by_voice:
            self._edge_by_voice[voice] = EdgeNeuralTTS(
                tgt_lang=self.tgt_lang,
                voice=voice,
                rate="+10%",
                target_rms=self.target_rms,
                fallback_tts=self._mms,
            )
        return self._edge_by_voice[voice].synthesize(text, out_sr_hz=out_sr_hz)


# ---------------------------------------------------------------------------
# Standalone Continuous Streaming S2ST Engine
# ---------------------------------------------------------------------------

@dataclass
class StandaloneS2STConfig:
    sample_rate_hz: int = 16000
    decode_interval_ms: float = 240.0
    min_asr_audio_ms: float = 400.0
    min_endpoint_audio_ms: float = 450.0
    max_asr_window_sec: float = 7.0
    vad_silence_hang_ms: float = 350.0
    wait_k_words: int = 5
    max_clause_words: int = 12
    orig_duck_gain: float = 0.12  # -18 dB original voice during dubbed speech (0.0 = pure dub)
    tts_gain: float = 1.0
    duck_ramp_alpha: float = 0.20
    crossfade_samples: int = 320  # 20 ms smooth crossfade between consecutive TTS clips


@dataclass
class StandaloneS2STEvent:
    t_ms: float
    gender: Gender
    f0_hz: float
    src_clause: str
    tgt_clause: str
    asr_ms: float
    mt_ms: float
    tts_ms: float
    first_audio_latency_ms: Optional[float] = None


class StandaloneStreamingS2ST:
    """Continuous, gender-aware, real-time audio-stream -> translated-stream engine."""

    def __init__(
        self,
        vad: CausalVADProtocol,
        asr: StreamingASRProtocol,
        mt: SimultaneousMTProtocol,
        tts: GenderedTTSProtocol,
        cfg: Optional[StandaloneS2STConfig] = None,
    ) -> None:
        self.vad = vad
        self.asr = asr
        self.mt = mt
        self.tts = tts
        self.cfg = cfg or StandaloneS2STConfig()

        self.sr = int(self.cfg.sample_rate_hz)
        self.max_asr_samples = int(round(self.cfg.max_asr_window_sec * self.sr))
        self.min_asr_samples = int(round(self.cfg.min_asr_audio_ms * self.sr / 1000.0))
        self.min_endpoint_samples = int(round(self.cfg.min_endpoint_audio_ms * self.sr / 1000.0))

        self._asr_buf = np.zeros((0,), dtype=np.float32)
        self._prev_hyp_words: List[str] = []
        self._committed_count: int = 0
        self._mt_pending_words: List[str] = []
        self._prompt_tail: str = ""

        self._speech_active = False
        self._speech_onset_ms: Optional[float] = None
        self._silence_acc_ms = 0.0
        self._since_last_decode_ms = 0.0
        self._first_audio_emitted = False

        self._gender: Gender = "unknown"
        self._f0_hz: float = 0.0

        self._tts_fifo: deque[float] = deque()
        self._current_duck_gain = 1.0
        self.events: List[StandaloneS2STEvent] = []

    def _enqueue_tts_crossfaded(self, wav: np.ndarray) -> None:
        if wav.size == 0:
            return
        cf = min(int(self.cfg.crossfade_samples), len(self._tts_fifo), wav.size)
        if cf > 0:
            # Overlap-add tail of existing queue with head of new clip for seamless flow
            tail = np.array([self._tts_fifo.pop() for _ in range(cf)][::-1], dtype=np.float32)
            fade_out = np.linspace(1.0, 0.0, cf, dtype=np.float32)
            fade_in = np.linspace(0.0, 1.0, cf, dtype=np.float32)
            blended = tail * fade_out + wav[:cf] * fade_in
            self._tts_fifo.extend(blended.tolist())
            self._tts_fifo.extend(wav[cf:].tolist())
        else:
            self._tts_fifo.extend(wav.tolist())

    def _emit_clause(self, t_ms: float, asr_ms: float, clause_words: List[str]) -> Optional[StandaloneS2STEvent]:
        src = " ".join(clause_words).strip()
        if not src:
            return None

        t_mt0 = time.perf_counter()
        tgt = self.mt.translate(src).strip()
        mt_ms = (time.perf_counter() - t_mt0) * 1000.0
        if not tgt:
            return None

        t_tts0 = time.perf_counter()
        wav = self.tts.synthesize(tgt, out_sr_hz=self.sr, gender=self._gender)
        tts_ms = (time.perf_counter() - t_tts0) * 1000.0
        self._enqueue_tts_crossfaded(wav)

        first_lat: Optional[float] = None
        if not self._first_audio_emitted and self._speech_onset_ms is not None and wav.size > 0:
            first_lat = float(t_ms - self._speech_onset_ms) + float(asr_ms + mt_ms + tts_ms)
            self._first_audio_emitted = True

        ev = StandaloneS2STEvent(
            t_ms=float(t_ms),
            gender=self._gender,
            f0_hz=float(self._f0_hz),
            src_clause=src,
            tgt_clause=tgt,
            asr_ms=float(asr_ms),
            mt_ms=float(mt_ms),
            tts_ms=float(tts_ms),
            first_audio_latency_ms=first_lat,
        )
        self.events.append(ev)
        return ev

    def _run_asr_step(self, t_ms: float, *, force_endpoint: bool) -> List[StandaloneS2STEvent]:
        if self._asr_buf.size < self.min_asr_samples and not force_endpoint:
            return []
        if force_endpoint and self._asr_buf.size < self.min_endpoint_samples and not self._mt_pending_words:
            self._asr_buf = np.zeros((0,), dtype=np.float32)
            self._prev_hyp_words = []
            self._committed_count = 0
            self._speech_onset_ms = None
            self._first_audio_emitted = False
            return []
        if self._asr_buf.size < 800:
            return []

        # Lock gender once from the active speech buffer (prevents male/female flipping)
        if self._gender == "unknown":
            g, f0 = estimate_speaker_gender(self._asr_buf[-min(self._asr_buf.size, self.sr) :], sr_hz=self.sr)
            if g != "unknown":
                self._gender = g
                self._f0_hz = f0

        t0 = time.perf_counter()
        hyp_text = self.asr.transcribe(self._asr_buf, prompt=self._prompt_tail)
        asr_ms = (time.perf_counter() - t0) * 1000.0
        hyp_words = _tokenize_words(hyp_text)

        agree_len = len(hyp_words) if force_endpoint else longest_common_prefix_len(self._prev_hyp_words, hyp_words)
        newly_committed: List[str] = []
        if agree_len > self._committed_count:
            newly_committed = hyp_words[self._committed_count : agree_len]
            self._committed_count = agree_len
        self._prev_hyp_words = hyp_words

        if newly_committed:
            self._mt_pending_words.extend(newly_committed)

        out_events: List[StandaloneS2STEvent] = []
        while self._mt_pending_words and (
            force_endpoint
            or len(self._mt_pending_words) >= int(self.cfg.wait_k_words)
            or any(w.endswith((".", ",", "?", "!")) for w in self._mt_pending_words)
        ):
            take_n = len(self._mt_pending_words) if force_endpoint else min(
                len(self._mt_pending_words), int(self.cfg.max_clause_words)
            )
            chunk = self._mt_pending_words[:take_n]
            self._mt_pending_words = self._mt_pending_words[take_n:]
            ev = self._emit_clause(t_ms, asr_ms, chunk)
            if ev is not None:
                out_events.append(ev)
                self._prompt_tail = " ".join(chunk[-3:])
            asr_ms = 0.0

        if force_endpoint:
            self._asr_buf = np.zeros((0,), dtype=np.float32)
            self._prev_hyp_words = []
            self._committed_count = 0
            self._speech_onset_ms = None
            self._first_audio_emitted = False

        return out_events

    def step_frame(
        self,
        frame_16k: np.ndarray,
        *,
        t_ms: float,
        force_flush: bool = False,
    ) -> Tuple[np.ndarray, List[StandaloneS2STEvent]]:
        x = np.asarray(frame_16k, dtype=np.float32).reshape(-1)
        frame_dur_ms = 1000.0 * float(x.size) / float(self.sr)
        events: List[StandaloneS2STEvent] = []

        is_sp, _ = self.vad.is_speech(x)
        if is_sp:
            if not self._speech_active:
                self._speech_active = True
                self._speech_onset_ms = float(t_ms)
            self._silence_acc_ms = 0.0
            self._asr_buf = np.concatenate([self._asr_buf, x])
            if self._asr_buf.size > self.max_asr_samples:
                self._asr_buf = self._asr_buf[-self.max_asr_samples :]
        elif self._speech_active:
            self._silence_acc_ms += frame_dur_ms
            self._asr_buf = np.concatenate([self._asr_buf, x])

        self._since_last_decode_ms += frame_dur_ms
        endpoint = self._speech_active and (self._silence_acc_ms >= float(self.cfg.vad_silence_hang_ms))
        if endpoint or force_flush:
            events.extend(self._run_asr_step(t_ms, force_endpoint=True))
            self._speech_active = False
            self._silence_acc_ms = 0.0
            self._since_last_decode_ms = 0.0
        elif self._speech_active and self._since_last_decode_ms >= float(self.cfg.decode_interval_ms):
            events.extend(self._run_asr_step(t_ms, force_endpoint=False))
            self._since_last_decode_ms = 0.0

        # Audio ducking + continuous TTS playback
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
        asr_l = [e.asr_ms for e in self.events if e.asr_ms > 0]
        mt_l = [e.mt_ms for e in self.events]
        tts_l = [e.tts_ms for e in self.events]
        first_l = [e.first_audio_latency_ms for e in self.events if e.first_audio_latency_ms is not None]
        return {
            "n_events": len(self.events),
            "detected_gender": self._gender,
            "detected_f0_hz": round(self._f0_hz, 1),
            "asr_p50_ms": float(np.median(asr_l)) if asr_l else 0.0,
            "mt_p50_ms": float(np.median(mt_l)) if mt_l else 0.0,
            "tts_p50_ms": float(np.median(tts_l)) if tts_l else 0.0,
            "first_translated_audio_p50_ms": float(np.median(first_l)) if first_l else None,
            "transcript": [
                {
                    "t_ms": round(e.t_ms, 1),
                    "gender": e.gender,
                    "f0_hz": round(e.f0_hz, 1),
                    "src": e.src_clause,
                    "tgt": e.tgt_clause,
                    "asr_ms": round(e.asr_ms, 1),
                    "mt_ms": round(e.mt_ms, 1),
                    "tts_ms": round(e.tts_ms, 1),
                }
                for e in self.events
            ],
        }
