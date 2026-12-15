"""Ultra-low-latency causal Speech-to-Speech Translation (S2ST) for attended AAD audio.

Attaches directly to the `16 kHz` attended speaker stream produced by
`CausalOverlapNeuralSeparator` + `DynamicCandidateAADNet` +
`ConfidenceAwareAudioController`.

Architecture (cascaded streaming for minimal T4/laptop latency):
1. Confidence- & switch-gated 16 kHz input buffer (`id_switch` flushes stale state).
2. Causal VAD (`SileroCausalVAD` or `EnergyCausalVAD`) with short hang-time.
3. Sliding-window ASR (`FasterWhisperStreamingASR`) with LocalAgreement-2 word commits.
4. Wait-k / clause-chunked simultaneous MT (`MarianTransformersMT` / `CTranslate2`).
5. Low-latency TTS (`MmsVitsTTS` / `KokoroTTS`) + smooth audio ducking mixer.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import logging
import re
import time
from typing import Any, Callable, Dict, List, Optional, Protocol, Tuple

import numpy as np

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Protocols for pluggable ASR / MT / TTS / VAD backends
# ---------------------------------------------------------------------------

class CausalVADProtocol(Protocol):
    def is_speech(self, frame_16k: np.ndarray) -> Tuple[bool, float]:
        ...

    def reset(self) -> None:
        ...


class StreamingASRProtocol(Protocol):
    def transcribe(self, audio_16k: np.ndarray, prompt: str = "") -> str:
        ...


class SimultaneousMTProtocol(Protocol):
    def translate(self, text: str) -> str:
        ...


class StreamingTTSProtocol(Protocol):
    def synthesize(self, text: str, out_sr_hz: int = 16000) -> np.ndarray:
        ...


# ---------------------------------------------------------------------------
# Built-in causal VAD implementations
# ---------------------------------------------------------------------------

class EnergyCausalVAD:
    """Zero-dependency causal RMS energy VAD with adaptive noise floor."""

    def __init__(
        self,
        threshold_db_above_floor: float = 10.0,
        min_rms: float = 0.008,
        floor_alpha: float = 0.995,
    ) -> None:
        self.threshold_ratio = float(10.0 ** (threshold_db_above_floor / 20.0))
        self.min_rms = float(min_rms)
        self.floor_alpha = float(floor_alpha)
        self._noise_floor = float(min_rms)

    def reset(self) -> None:
        self._noise_floor = float(self.min_rms)

    def is_speech(self, frame_16k: np.ndarray) -> Tuple[bool, float]:
        x = np.asarray(frame_16k, dtype=np.float32)
        if x.size == 0:
            return False, 0.0
        rms = float(np.sqrt(np.mean(x * x) + 1e-12))
        thresh = max(self.min_rms, self._noise_floor * self.threshold_ratio)
        speech = rms >= thresh
        if not speech:
            self._noise_floor = self.floor_alpha * self._noise_floor + (1.0 - self.floor_alpha) * rms
        prob = float(np.clip(rms / (thresh + 1e-9), 0.0, 1.0))
        return speech, prob


class SileroCausalVAD:
    """Causal Silero VAD wrapper operating on 512-sample (32 ms @ 16 kHz) chunks."""

    def __init__(self, threshold: float = 0.45, device: str = "cpu") -> None:
        import torch

        self.threshold = float(threshold)
        self.device = torch.device(device)
        try:
            from silero_vad import load_silero_vad

            self.model = load_silero_vad().to(self.device)
        except ImportError:
            self.model, _ = torch.hub.load(
                repo_or_dir="snakers4/silero-vad",
                model="silero_vad",
                force_reload=False,
                trust_repo=True,
            )
            self.model = self.model.to(self.device)
        self.model.eval()
        self._buf = np.zeros((0,), dtype=np.float32)
        self._last_prob = 0.0

    def reset(self) -> None:
        self._buf = np.zeros((0,), dtype=np.float32)
        self._last_prob = 0.0
        if hasattr(self.model, "reset_states"):
            self.model.reset_states()

    def is_speech(self, frame_16k: np.ndarray) -> Tuple[bool, float]:
        import torch

        x = np.asarray(frame_16k, dtype=np.float32).reshape(-1)
        self._buf = np.concatenate([self._buf, x])
        while self._buf.size >= 512:
            chunk = self._buf[:512]
            self._buf = self._buf[512:]
            with torch.no_grad():
                t = torch.from_numpy(chunk).to(self.device)
                self._last_prob = float(self.model(t, 16000).item())
        return (self._last_prob >= self.threshold), self._last_prob


# ---------------------------------------------------------------------------
# Production ASR / MT / TTS Backends (lazy imports)
# ---------------------------------------------------------------------------

class TransformersWhisperASR:
    """Fast greedy PyTorch Whisper ASR (`fp16` on CUDA, zero CTranslate2/libcublas12 deps)."""

    def __init__(
        self,
        model_size: str = "base.en",
        device: str = "cuda",
        language: str = "en",
    ) -> None:
        import torch
        from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

        model_id = model_size if "/" in model_size else f"openai/whisper-{model_size}"
        self.device = torch.device(device if (device == "cpu" or torch.cuda.is_available()) else "cpu")
        self.dtype = torch.float16 if self.device.type == "cuda" else torch.float32
        self.processor = AutoProcessor.from_pretrained(model_id)
        self.model = AutoModelForSpeechSeq2Seq.from_pretrained(model_id, torch_dtype=self.dtype).to(self.device)
        self.model.eval()
        self.language = language

    def transcribe(self, audio_16k: np.ndarray, prompt: str = "") -> str:
        import torch

        x = np.asarray(audio_16k, dtype=np.float32).reshape(-1)
        if x.size < 1600:
            return ""
        inputs = self.processor(x, sampling_rate=16000, return_tensors="pt")
        feats = inputs.input_features.to(self.device, dtype=self.dtype)
        with torch.no_grad():
            ids = self.model.generate(
                feats,
                num_beams=1,
                do_sample=False,
                max_new_tokens=64,
            )
        return self.processor.batch_decode(ids, skip_special_tokens=True)[0].strip()


class FasterWhisperStreamingASR:
    """Low-latency CTranslate2 Whisper ASR (`beam_size=1`, `int8_float16`) with PyTorch GPU fallback."""

    def __init__(
        self,
        model_size: str = "base.en",
        device: str = "cuda",
        compute_type: Optional[str] = None,
        language: str = "en",
    ) -> None:
        self.model_size = model_size
        self.device = device
        self.language = language
        self._fallback_asr: Optional[TransformersWhisperASR] = None
        try:
            from faster_whisper import WhisperModel

            if compute_type is None:
                compute_type = "int8_float16" if device.startswith("cuda") else "int8"
            self.model = WhisperModel(model_size, device=device, compute_type=compute_type)
        except Exception as exc:
            logger.warning("faster-whisper init failed (%s); using TransformersWhisperASR on %s", exc, device)
            self.model = None
            self._fallback_asr = TransformersWhisperASR(model_size=model_size, device=device, language=language)

    def transcribe(self, audio_16k: np.ndarray, prompt: str = "") -> str:
        if self._fallback_asr is not None:
            return self._fallback_asr.transcribe(audio_16k, prompt=prompt)
        x = np.asarray(audio_16k, dtype=np.float32).reshape(-1)
        if x.size < 1600:  # < 100 ms
            return ""
        try:
            segments, _ = self.model.transcribe(
                x,
                language=self.language,
                beam_size=1,
                best_of=1,
                temperature=0.0,
                vad_filter=False,
                condition_on_previous_text=False,
                initial_prompt=(prompt or None),
                without_timestamps=True,
            )
            return " ".join(seg.text.strip() for seg in segments).strip()
        except RuntimeError as exc:
            if "libcublas" in str(exc).lower() or "cudnn" in str(exc).lower():
                logger.warning("CTranslate2 CUDA runtime error (%s); switching to TransformersWhisperASR", exc)
                self._fallback_asr = TransformersWhisperASR(
                    model_size=self.model_size, device=self.device, language=self.language
                )
                return self._fallback_asr.transcribe(audio_16k, prompt=prompt)
            raise


class MarianTransformersMT:
    """Fast greedy OPUS-MT (`Helsinki-NLP/opus-mt-en-{tgt}`) translator."""

    def __init__(
        self,
        src_lang: str = "en",
        tgt_lang: str = "es",
        device: str = "cuda",
        model_name: Optional[str] = None,
    ) -> None:
        import torch
        from transformers import MarianMTModel, MarianTokenizer

        self.device = torch.device(device if (device == "cpu" or torch.cuda.is_available()) else "cpu")
        name = model_name or f"Helsinki-NLP/opus-mt-{src_lang}-{tgt_lang}"
        self.tokenizer = MarianTokenizer.from_pretrained(name)
        dtype = torch.float16 if self.device.type == "cuda" else torch.float32
        self.model = MarianMTModel.from_pretrained(name, torch_dtype=dtype).to(self.device)
        self.model.eval()

    def translate(self, text: str) -> str:
        import torch

        s = str(text).strip()
        if not s:
            return ""
        inputs = self.tokenizer([s], return_tensors="pt", padding=False, truncation=True, max_length=128)
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        with torch.no_grad():
            gen = self.model.generate(
                **inputs,
                num_beams=1,
                do_sample=False,
                max_new_tokens=96,
            )
        return self.tokenizer.batch_decode(gen, skip_special_tokens=True)[0].strip()


_ISO1_TO_NLLB = {
    "en": "eng_Latn",
    "es": "spa_Latn",
    "fr": "fra_Latn",
    "de": "deu_Latn",
    "hi": "hin_Deva",
    "pt": "por_Latn",
    "ru": "rus_Cyrl",
    "ar": "arb_Arab",
    "bn": "ben_Beng",
    "ta": "tam_Taml",
    "te": "tel_Telu",
}

_ISO1_TO_EDGE_VOICE = {
    "hi": "hi-IN-MadhurNeural",
    "es": "es-ES-AlvaroNeural",
    "fr": "fr-FR-HenriNeural",
    "de": "de-DE-ConradNeural",
    "pt": "pt-BR-AntonioNeural",
    "en": "en-US-GuyNeural",
}


class NllbTransformersMT:
    """High-quality NLLB-200-distilled-600M simultaneous translator (`fp16` greedy on CUDA)."""

    def __init__(
        self,
        src_lang: str = "en",
        tgt_lang: str = "hi",
        device: str = "cuda",
        model_name: str = "facebook/nllb-200-distilled-600M",
    ) -> None:
        import torch
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

        self.device = torch.device(device if (device == "cpu" or torch.cuda.is_available()) else "cpu")
        self.src_code = _ISO1_TO_NLLB.get(src_lang, src_lang)
        self.tgt_code = _ISO1_TO_NLLB.get(tgt_lang, tgt_lang)
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, src_lang=self.src_code)
        dtype = torch.float16 if self.device.type == "cuda" else torch.float32
        self.model = AutoModelForSeq2SeqLM.from_pretrained(model_name, torch_dtype=dtype).to(self.device)
        self.model.eval()
        self.forced_bos_id = self.tokenizer.convert_tokens_to_ids(self.tgt_code)

    def translate(self, text: str) -> str:
        import torch

        s = str(text).strip()
        if not s:
            return ""
        inputs = self.tokenizer(s, return_tensors="pt", truncation=True, max_length=128)
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        with torch.no_grad():
            gen = self.model.generate(
                **inputs,
                forced_bos_token_id=self.forced_bos_id,
                num_beams=1,
                do_sample=False,
                max_new_tokens=96,
            )
        return self.tokenizer.batch_decode(gen, skip_special_tokens=True)[0].strip()


# ISO-639-1 -> ISO-639-3 mapping for facebook/mms-tts-* (pure PyTorch VITS, zero espeak-ng)
_ISO1_TO_MMS = {
    "en": "eng",
    "es": "spa",
    "fr": "fra",
    "de": "deu",
    "hi": "hin",
    "pt": "por",
    "ru": "rus",
    "ar": "ara",
    "bn": "ben",
    "ta": "tam",
    "te": "tel",
}


def _resample_linear(x: np.ndarray, src_sr: int, dst_sr: int) -> np.ndarray:
    if src_sr == dst_sr or x.size == 0:
        return np.asarray(x, dtype=np.float32)
    n_out = max(1, int(round(x.size * float(dst_sr) / float(src_sr))))
    t_old = np.linspace(0.0, 1.0, x.size, endpoint=False)
    t_new = np.linspace(0.0, 1.0, n_out, endpoint=False)
    return np.interp(t_new, t_old, x).astype(np.float32)


def _match_rms(wav: np.ndarray, target_rms: float = 0.10, max_peak: float = 0.45) -> np.ndarray:
    x = np.asarray(wav, dtype=np.float32)
    if x.size == 0:
        return x
    rms = float(np.sqrt(np.mean(x * x) + 1e-12))
    if rms > 1e-6:
        x = x * (float(target_rms) / rms)
    peak = float(np.max(np.abs(x)))
    if peak > float(max_peak):
        x = x * (float(max_peak) / peak)
    return x.astype(np.float32)


class EdgeNeuralTTS:
    """Natural neural TTS via `edge-tts` with RMS loudness matching (fallback: MmsVitsTTS)."""

    def __init__(
        self,
        tgt_lang: str = "hi",
        voice: Optional[str] = None,
        rate: str = "+10%",
        target_rms: float = 0.10,
        fallback_tts: Optional[StreamingTTSProtocol] = None,
    ) -> None:
        self.voice = voice or _ISO1_TO_EDGE_VOICE.get(tgt_lang, "en-US-GuyNeural")
        self.rate = rate
        self.target_rms = float(target_rms)
        self.fallback_tts = fallback_tts

    def synthesize(self, text: str, out_sr_hz: int = 16000) -> np.ndarray:
        import asyncio
        import io
        import edge_tts
        import soundfile as sf

        s = str(text).strip()
        if not s:
            return np.zeros((0,), dtype=np.float32)

        async def _run() -> bytes:
            comm = edge_tts.Communicate(s, self.voice, rate=self.rate)
            buf = bytearray()
            async for chunk in comm.stream():
                if chunk["type"] == "audio":
                    buf.extend(chunk["data"])
            return bytes(buf)

        try:
            mp3_bytes = asyncio.run(_run())
            wav, sr = sf.read(io.BytesIO(mp3_bytes), dtype="float32")
            if wav.ndim > 1:
                wav = np.mean(wav, axis=1)
            if int(sr) != int(out_sr_hz):
                wav = _resample_linear(wav, int(sr), int(out_sr_hz))
            return _match_rms(wav, target_rms=self.target_rms)
        except Exception as exc:
            logger.warning("EdgeNeuralTTS failed (%s); falling back", exc)
            if self.fallback_tts is not None:
                return self.fallback_tts.synthesize(s, out_sr_hz=out_sr_hz)
            return np.zeros((0,), dtype=np.float32)


class MmsVitsTTS:
    """Pure-PyTorch VITS TTS (`facebook/mms-tts-{lang}`): fast on GPU, no espeak-ng."""

    def __init__(
        self,
        tgt_lang: str = "es",
        device: str = "cuda",
        model_name: Optional[str] = None,
        target_rms: float = 0.10,
    ) -> None:
        import torch
        from transformers import AutoTokenizer, VitsModel

        iso3 = _ISO1_TO_MMS.get(tgt_lang, tgt_lang)
        name = model_name or f"facebook/mms-tts-{iso3}"
        self.device = torch.device(device if (device == "cpu" or torch.cuda.is_available()) else "cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(name)
        self.model = VitsModel.from_pretrained(name).to(self.device)
        self.model.eval()
        self.native_sr = int(getattr(self.model.config, "sampling_rate", 16000))
        self.target_rms = float(target_rms)

    def synthesize(self, text: str, out_sr_hz: int = 16000) -> np.ndarray:
        import torch

        s = str(text).strip()
        if not s:
            return np.zeros((0,), dtype=np.float32)
        inputs = self.tokenizer(s, return_tensors="pt")
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        with torch.no_grad():
            wav = self.model(**inputs).waveform[0].detach().cpu().numpy().astype(np.float32)
        if self.native_sr != int(out_sr_hz):
            wav = _resample_linear(wav, self.native_sr, int(out_sr_hz))
        return _match_rms(wav, target_rms=self.target_rms)


# ---------------------------------------------------------------------------
# LocalAgreement-2 + Wait-k Streaming S2ST Engine
# ---------------------------------------------------------------------------

@dataclass
class S2STConfig:
    sample_rate_hz: int = 16000
    frame_ms: float = 20.0
    min_confidence: float = 0.05
    decode_interval_ms: float = 240.0
    min_asr_audio_ms: float = 400.0
    min_endpoint_audio_ms: float = 450.0
    max_asr_window_sec: float = 6.0
    vad_silence_hang_ms: float = 350.0
    switch_hysteresis_ms: float = 0.0
    wait_k_words: int = 5
    max_clause_words: int = 10
    duck_orig_gain: float = 0.20  # -14 dB original attended speaker during TTS
    tts_gain: float = 1.0
    duck_ramp_alpha: float = 0.20
    flush_fade_samples: int = 160  # 10 ms click-free flush on speaker switch


@dataclass
class S2STEvent:
    t_ms: float
    speaker_id: Optional[str]
    src_clause: str
    tgt_clause: str
    asr_ms: float
    mt_ms: float
    tts_ms: float
    total_compute_ms: float
    first_audio_latency_ms: Optional[float] = None


def _tokenize_words(text: str) -> List[str]:
    return [w for w in re.split(r"\s+", text.strip()) if w]


def _normalize_word(w: str) -> str:
    return re.sub(r"[^\w']", "", w.lower())


def longest_common_prefix_len(a: List[str], b: List[str]) -> int:
    """Case/punctuation-insensitive longest common prefix length for LocalAgreement-2."""
    n = min(len(a), len(b))
    k = 0
    while k < n and _normalize_word(a[k]) == _normalize_word(b[k]):
        k += 1
    return k


class CausalStreamingS2STEngine:
    """Strictly causal streaming S2ST engine coupled to AAD speaker & confidence."""

    def __init__(
        self,
        vad: CausalVADProtocol,
        asr: StreamingASRProtocol,
        mt: SimultaneousMTProtocol,
        tts: StreamingTTSProtocol,
        cfg: Optional[S2STConfig] = None,
    ) -> None:
        self.vad = vad
        self.asr = asr
        self.mt = mt
        self.tts = tts
        self.cfg = cfg or S2STConfig()

        self.sr = int(self.cfg.sample_rate_hz)
        self.max_asr_samples = int(round(self.cfg.max_asr_window_sec * self.sr))
        self.min_asr_samples = int(round(self.cfg.min_asr_audio_ms * self.sr / 1000.0))
        self.min_endpoint_samples = int(round(self.cfg.min_endpoint_audio_ms * self.sr / 1000.0))

        self._active_speaker: Optional[str] = None
        self._pending_switch_speaker: Optional[str] = None
        self._pending_switch_ms: float = 0.0
        self._asr_buf = np.zeros((0,), dtype=np.float32)
        self._prev_hyp_words: List[str] = []
        self._committed_count: int = 0
        self._mt_pending_words: List[str] = []

        self._speech_active = False
        self._speech_onset_ms: Optional[float] = None
        self._silence_acc_ms = 0.0
        self._since_last_decode_ms = 0.0
        self._first_audio_emitted_for_utt = False

        self._tts_fifo: deque[float] = deque()
        self._current_duck_gain = 1.0

        self.events: List[S2STEvent] = []
        self.switch_flushes: int = 0
        self.committed_src_clauses: List[str] = []
        self.emitted_tgt_clauses: List[str] = []

    def reset_pipeline(self, *, count_switch: bool = False) -> None:
        """Flush all buffers (called on speaker switch so speakers never bleed)."""
        if count_switch:
            self.switch_flushes += 1
        self.vad.reset()
        self._asr_buf = np.zeros((0,), dtype=np.float32)
        self._prev_hyp_words = []
        self._committed_count = 0
        self._mt_pending_words = []
        self._speech_active = False
        self._speech_onset_ms = None
        self._silence_acc_ms = 0.0
        self._since_last_decode_ms = 0.0
        self._first_audio_emitted_for_utt = False

        # Keep at most 10 ms fade-out tail to avoid audio clicks on switch
        fade_n = min(len(self._tts_fifo), int(self.cfg.flush_fade_samples))
        if fade_n > 0:
            tail = np.array([self._tts_fifo.popleft() for _ in range(fade_n)], dtype=np.float32)
            tail *= np.linspace(1.0, 0.0, fade_n, dtype=np.float32)
            self._tts_fifo.clear()
            self._tts_fifo.extend(tail.tolist())
        else:
            self._tts_fifo.clear()

    def _emit_clause(self, t_ms: float, asr_ms: float, clause_words: List[str]) -> Optional[S2STEvent]:
        src_clause = " ".join(clause_words).strip()
        if not src_clause:
            return None
        self.committed_src_clauses.append(src_clause)

        t_mt0 = time.perf_counter()
        tgt_clause = self.mt.translate(src_clause).strip()
        mt_ms = (time.perf_counter() - t_mt0) * 1000.0
        if not tgt_clause:
            return None
        self.emitted_tgt_clauses.append(tgt_clause)

        t_tts0 = time.perf_counter()
        wav = self.tts.synthesize(tgt_clause, out_sr_hz=self.sr)
        tts_ms = (time.perf_counter() - t_tts0) * 1000.0

        if wav.size > 0:
            self._tts_fifo.extend(np.asarray(wav, dtype=np.float32).tolist())

        first_lat: Optional[float] = None
        if not self._first_audio_emitted_for_utt and self._speech_onset_ms is not None and wav.size > 0:
            first_lat = float(t_ms - self._speech_onset_ms) + float(asr_ms + mt_ms + tts_ms)
            self._first_audio_emitted_for_utt = True

        ev = S2STEvent(
            t_ms=float(t_ms),
            speaker_id=self._active_speaker,
            src_clause=src_clause,
            tgt_clause=tgt_clause,
            asr_ms=float(asr_ms),
            mt_ms=float(mt_ms),
            tts_ms=float(tts_ms),
            total_compute_ms=float(asr_ms + mt_ms + tts_ms),
            first_audio_latency_ms=first_lat,
        )
        self.events.append(ev)
        return ev

    def _run_asr_step(self, t_ms: float, *, force_endpoint: bool) -> List[S2STEvent]:
        if self._asr_buf.size < self.min_asr_samples and not force_endpoint:
            return []
        if force_endpoint and self._asr_buf.size < self.min_endpoint_samples and not self._mt_pending_words:
            self._asr_buf = np.zeros((0,), dtype=np.float32)
            self._prev_hyp_words = []
            self._committed_count = 0
            self._speech_onset_ms = None
            self._first_audio_emitted_for_utt = False
            return []
        if self._asr_buf.size < 800:
            return []

        t0 = time.perf_counter()
        hyp_text = self.asr.transcribe(self._asr_buf)
        asr_ms = (time.perf_counter() - t0) * 1000.0
        hyp_words = _tokenize_words(hyp_text)

        if force_endpoint:
            agree_len = len(hyp_words)
        else:
            agree_len = longest_common_prefix_len(self._prev_hyp_words, hyp_words)

        newly_committed: List[str] = []
        if agree_len > self._committed_count:
            newly_committed = hyp_words[self._committed_count : agree_len]
            self._committed_count = agree_len
        self._prev_hyp_words = hyp_words

        if newly_committed:
            self._mt_pending_words.extend(newly_committed)

        out_events: List[S2STEvent] = []
        # Wait-k / clause punctuation / endpoint flushing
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
            asr_ms = 0.0  # attribute ASR cost once per decode step

        if force_endpoint:
            self._asr_buf = np.zeros((0,), dtype=np.float32)
            self._prev_hyp_words = []
            self._committed_count = 0
            self._speech_onset_ms = None
            self._first_audio_emitted_for_utt = False

        return out_events

    def step_frame(
        self,
        frame_16k: np.ndarray,
        *,
        chosen_speaker: Optional[str],
        confidence_level: float,
        t_ms: float,
        force_flush: bool = False,
    ) -> Tuple[np.ndarray, List[S2STEvent]]:
        """Process one causal 16 kHz frame and return (mixed_audio, new_events)."""
        x = np.asarray(frame_16k, dtype=np.float32).reshape(-1)
        frame_dur_ms = 1000.0 * float(x.size) / float(self.sr)
        events: List[S2STEvent] = []

        # 1. Switch-aware flush (with optional hysteresis so brief AAD wobbles don't chop speech)
        if chosen_speaker != self._active_speaker:
            if self._active_speaker is None:
                self._active_speaker = chosen_speaker
                self._pending_switch_speaker = None
                self._pending_switch_ms = 0.0
            else:
                if chosen_speaker == self._pending_switch_speaker:
                    self._pending_switch_ms += frame_dur_ms
                else:
                    self._pending_switch_speaker = chosen_speaker
                    self._pending_switch_ms = frame_dur_ms
                if self._pending_switch_ms >= float(self.cfg.switch_hysteresis_ms):
                    self.reset_pipeline(count_switch=True)
                    self._active_speaker = chosen_speaker
                    self._pending_switch_speaker = None
                    self._pending_switch_ms = 0.0
        else:
            self._pending_switch_speaker = None
            self._pending_switch_ms = 0.0

        # 2. Confidence gate: only feed ASR when AAD is confident on a speaker
        confident = (chosen_speaker is not None) and (float(confidence_level) >= float(self.cfg.min_confidence))
        if confident:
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
        elif force_flush and self._asr_buf.size > 0:
            events.extend(self._run_asr_step(t_ms, force_endpoint=True))
            self._speech_active = False

        # 3. Audio ducking mixer for earbud output
        n = x.size
        has_tts = len(self._tts_fifo) > 0
        target_duck = float(self.cfg.duck_orig_gain) if has_tts else 1.0
        a = float(self.cfg.duck_ramp_alpha)
        self._current_duck_gain = (1.0 - a) * self._current_duck_gain + a * target_duck

        tts_chunk = np.zeros((n,), dtype=np.float32)
        take = min(n, len(self._tts_fifo))
        for i in range(take):
            tts_chunk[i] = self._tts_fifo.popleft()

        mixed = self._current_duck_gain * x + float(self.cfg.tts_gain) * tts_chunk
        # Soft peak guard at 0.98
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
            "switch_flushes": int(self.switch_flushes),
            "asr_p50_ms": float(np.median(asr_l)) if asr_l else 0.0,
            "mt_p50_ms": float(np.median(mt_l)) if mt_l else 0.0,
            "tts_p50_ms": float(np.median(tts_l)) if tts_l else 0.0,
            "first_translated_audio_p50_ms": float(np.median(first_l)) if first_l else None,
            "transcript": [
                {
                    "t_ms": round(e.t_ms, 1),
                    "speaker": e.speaker_id,
                    "src": e.src_clause,
                    "tgt": e.tgt_clause,
                    "asr_ms": round(e.asr_ms, 1),
                    "mt_ms": round(e.mt_ms, 1),
                    "tts_ms": round(e.tts_ms, 1),
                }
                for e in self.events
            ],
        }
