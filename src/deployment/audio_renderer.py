"""Topology-dependent audio renderers for dynamic-candidate AAD (Module I).

* Topology A - :class:`StreamMixerRenderer`: independent, already-separated streams
  (e.g. MAESTRO clean per-speaker ``.flac``). Implemented and benchmarked.
* Topology B - :class:`BeamformerRendererAdapter`: multi-microphone MVDR/LCMV
  rendering. ARCHITECTURAL ADAPTER ONLY: defines the interface contract and a
  bypass fallback; no acoustic gain is claimed until a real array backend is
  plugged in and evaluated on array recordings (Aroudi & Doclo 2020 style).
* Topology C - :class:`MonoExtractionBoundary`: AAD cannot separate overlapping
  speech from a single mono waveform. This is an explicit boundary requiring an
  external causal separation / target-speaker-extraction front-end that satisfies
  :class:`CausalSourceSeparatorProtocol`. No separator is bundled.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import threading
import time
from typing import Any, Mapping, Protocol, Sequence, runtime_checkable

import numpy as np


@dataclass
class RendererConfig:
    sample_rate_hz: int = 16000
    gain_ramp_sec: float = 0.25
    # Fixed headroom divisor: output level does not jump when K_t changes.
    mix_reference_k: float = 4.0
    safety_peak: float = 0.95


class StreamMixerRenderer:
    """Topology A: per-source exponential gain ramp, fixed-headroom mix, soft limiter.

    ``y = P * tanh( sum_k g_k[n] s_k[n] / K_ref / P )`` with ``P = safety_peak``
    (clamped to <= 0.95) and fixed ``K_ref`` - never the instantaneous ``K_t``.
    Sources absent from a call are purged (no stale ids); new sources fade in from
    0 linear gain over the ramp time (after the first frame) to avoid clicks.
    """

    def __init__(self, cfg: RendererConfig | None = None) -> None:
        self.cfg = cfg or RendererConfig()
        self._lock = threading.Lock()
        self.reset()

    def reset(self) -> None:
        with self._lock:
            self.current_gains_by_id: dict[Any, float] = {}
            self._started = False
            self.n_frames = 0
            self.n_total_samples = 0
            self.n_clipped_samples = 0
            self.n_limiter_frames = 0
            self.max_peak = 0.0
            self.processing_ms: list[float] = []

    @property
    def peak_limit(self) -> float:
        return float(min(self.cfg.safety_peak, 0.95))

    def render(
        self,
        streams: Mapping[Any, np.ndarray],
        target_gains_lin: Mapping[Any, float],
    ) -> np.ndarray:
        """Render ``{source_id: (N,)}`` streams with controller target gains -> ``(N,)``."""
        t0 = time.perf_counter()
        sids = list(streams.keys())
        if not sids:
            raise ValueError("streams must contain at least one source")
        arrs = [np.asarray(streams[s], dtype=np.float64).reshape(-1) for s in sids]
        n = len(arrs[0])
        if any(len(a) != n for a in arrs):
            raise ValueError("all streams must have equal length")
        if n == 0:
            return np.zeros(0, dtype=np.float32)
        frames = np.stack(arrs, axis=0)
        if not np.all(np.isfinite(frames)):
            frames = np.nan_to_num(frames, nan=0.0, posinf=0.0, neginf=0.0)

        tau = max(float(self.cfg.gain_ramp_sec) * float(self.cfg.sample_rate_hz), 1.0)
        alpha = 1.0 - math.exp(-1.0 / tau)
        t_idx = np.arange(1, n + 1, dtype=np.float64)[None, :]
        decay = (1.0 - alpha) ** t_idx

        with self._lock:
            live = set(sids)
            for stale in [s for s in self.current_gains_by_id if s not in live]:
                del self.current_gains_by_id[stale]
            tgt = np.array([float(target_gains_lin.get(s, 1.0)) for s in sids], dtype=np.float64)
            tgt = np.where(np.isfinite(tgt), np.maximum(tgt, 0.0), 1.0)
            init = tgt if not self._started else np.zeros_like(tgt)
            cur = np.array(
                [self.current_gains_by_id.get(s, init[i]) for i, s in enumerate(sids)], dtype=np.float64
            )
            traj = tgt[:, None] + (cur[:, None] - tgt[:, None]) * decay
            for i, s in enumerate(sids):
                self.current_gains_by_id[s] = float(traj[i, -1])
            self._started = True

        mixed = np.sum(frames * traj, axis=0) / max(float(self.cfg.mix_reference_k), 1.0)
        peak = self.peak_limit
        out = peak * np.tanh(mixed / peak)
        clipped = int(np.sum(np.abs(mixed) > peak))
        ms = (time.perf_counter() - t0) * 1000.0
        with self._lock:
            self.n_frames += 1
            self.n_total_samples += n
            self.n_clipped_samples += clipped
            if np.any(np.abs(mixed) > 0.5 * peak):
                self.n_limiter_frames += 1
            self.max_peak = max(self.max_peak, float(np.max(np.abs(out))))
            self.processing_ms.append(ms)
        return out.astype(np.float32)

    def get_telemetry(self) -> dict[str, float]:
        with self._lock:
            return {
                "clipping_rate": float(self.n_clipped_samples / max(self.n_total_samples, 1)),
                "safety_limiter_activation_frac": float(self.n_limiter_frames / max(self.n_frames, 1)),
                "max_output_peak": float(self.max_peak),
                "mean_audio_processing_ms": float(np.mean(self.processing_ms)) if self.processing_ms else 0.0,
            }


@runtime_checkable
class BeamformerBackend(Protocol):
    """Backend computing MVDR/LCMV output from a mic array (user-supplied)."""

    def beamform(
        self,
        x_mic: np.ndarray,
        cand_dir_head: Mapping[Any, np.ndarray],
        target_gains_lin: Mapping[Any, float],
    ) -> np.ndarray:
        """Return mono ``(N,)``: unity toward the preferred direction, ``g_j <= 1`` toward others."""


class BeamformerRendererAdapter:
    """Topology B: MVDR/LCMV interface contract (architectural adapter).

    Inputs: ``x_mic (C_mic, N)``, ``cand_dir_head {source_id: unit 3-vector}``,
    ``pi {source_id: prob}`` and ``target_gains_lin``. Falls back to channel-mean
    bypass (0 dB) when no backend is set, ``doa_conf <= min_doa_conf`` or the
    posterior is near chance. It does NOT itself implement a beamformer, and no
    spatial-enhancement benefit is claimed by this class.
    """

    def __init__(
        self,
        backend: BeamformerBackend | None = None,
        *,
        min_doa_conf: float = 0.0,
        min_margin: float = 0.05,
        safety_peak: float = 0.95,
    ) -> None:
        self.backend = backend
        self.min_doa_conf = float(min_doa_conf)
        self.min_margin = float(min_margin)
        self.safety_peak = float(min(safety_peak, 0.95))
        self.last_mode = "bypass"

    def render(
        self,
        x_mic: np.ndarray,
        cand_dir_head: Mapping[Any, np.ndarray],
        pi: Mapping[Any, float],
        target_gains_lin: Mapping[Any, float],
        *,
        doa_conf: float = 1.0,
    ) -> np.ndarray:
        x = np.asarray(x_mic, dtype=np.float64)
        if x.ndim != 2:
            raise ValueError(f"x_mic must be (C_mic, N), got {x.shape}")
        x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
        vals = np.sort(np.asarray(list(pi.values()), dtype=np.float64))[::-1]
        margin = float(vals[0] - vals[1]) if len(vals) >= 2 else 1.0
        use_bf = (
            self.backend is not None
            and len(cand_dir_head) > 0
            and doa_conf > self.min_doa_conf
            and margin >= self.min_margin
        )
        if use_bf:
            y = np.asarray(self.backend.beamform(x, cand_dir_head, target_gains_lin), dtype=np.float64).reshape(-1)
            if y.shape[0] != x.shape[1]:
                raise ValueError("beamformer backend must return (N,) samples")
            self.last_mode = "beamform"
        else:
            y = np.mean(x, axis=0)
            self.last_mode = "bypass"
        p = self.safety_peak
        return (p * np.tanh(y / p)).astype(np.float32)


@runtime_checkable
class CausalSourceSeparatorProtocol(Protocol):
    """Causal mono speech-separation / TSE front-end contract."""

    def process_frame(self, x_mono: np.ndarray) -> dict[Any, np.ndarray]:
        """Return ``{stream_id: (N,)}``, causal, same length as ``x_mono``."""


class MonoExtractionBoundary:
    """Topology C: explicit boundary for single-channel input.

    AAD alone cannot separate overlapping speech from one mono waveform. This class
    only validates the external separator's output and hands the streams to
    Topology A. With no separator it raises ``NotImplementedError`` rather than
    pretending to enhance.
    """

    def __init__(
        self,
        separator: CausalSourceSeparatorProtocol | None = None,
        mixer: StreamMixerRenderer | None = None,
    ) -> None:
        self.separator = separator
        self.mixer = mixer or StreamMixerRenderer()

    @property
    def available(self) -> bool:
        return self.separator is not None

    def separate(self, x_mono: np.ndarray) -> dict[Any, np.ndarray]:
        if self.separator is None:
            raise NotImplementedError(
                "Topology C requires an external causal mono separation/TSE front-end "
                "(CausalSourceSeparatorProtocol); none configured."
            )
        x = np.asarray(x_mono, dtype=np.float64).reshape(-1)
        streams = self.separator.process_frame(x)
        if not isinstance(streams, Mapping) or not streams:
            raise ValueError("separator must return a non-empty dict[stream_id, ndarray]")
        for sid, s in streams.items():
            if np.asarray(s).reshape(-1).shape[0] != x.shape[0]:
                raise ValueError(f"stream {sid!r} length != input length (causal frame-synchronous contract)")
        return {sid: np.asarray(s, dtype=np.float64).reshape(-1) for sid, s in streams.items()}

    def render(self, x_mono: np.ndarray, target_gains_lin: Mapping[Any, float]) -> np.ndarray:
        return self.mixer.render(self.separate(x_mono), target_gains_lin)
