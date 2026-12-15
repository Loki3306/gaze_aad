"""Causal 2-microphone virtual headset array mixer for Step 1B.

Simulates ear-mounted left/right microphones (`d_mics = 0.16 m`, `c = 343 m/s`)
over arbitrary K dry mono speaker streams at arbitrary azimuths in [-90, +90] deg.
Uses causal fractional-delay Lagrange/sinc interpolation so streaming 20 ms
chunks are bit-exact with full-trial rendering and support moving speakers.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Sequence

import numpy as np


SPEED_OF_SOUND_MPS: float = 343.0


@dataclass
class VirtualArrayConfig:
    sample_rate_hz: int = 16000
    mic_spacing_m: float = 0.16
    speed_of_sound_mps: float = SPEED_OF_SOUND_MPS
    max_delay_samples: int = 32
    head_shadow_db: float = 2.5  # gentle broadband ILD shadow on far ear


class VirtualHeadsetArray:
    """Streaming causal 2-mic (L/R) acoustic mixture generator."""

    def __init__(self, n_sources: int, cfg: VirtualArrayConfig | None = None) -> None:
        self.n_sources = int(n_sources)
        self.cfg = cfg or VirtualArrayConfig()
        self._buf_len = int(self.cfg.max_delay_samples) * 2 + 8
        self.reset()

    def reset(self) -> None:
        self._hist = np.zeros((self.n_sources, self._buf_len), dtype=np.float64)

    def _itd_samples(self, az_deg: float) -> float:
        # Positive azimuth (+right): sound arrives EARLIER at right ear, LATER at left ear.
        # Relative delay tau = (d / c) * sin(az): L gets +tau/2, R gets -tau/2, shifted by base_delay.
        rad = math.radians(float(az_deg))
        tau_sec = (float(self.cfg.mic_spacing_m) / float(self.cfg.speed_of_sound_mps)) * math.sin(rad)
        return tau_sec * float(self.cfg.sample_rate_hz)

    @staticmethod
    def _fractional_tap(buf: np.ndarray, idx_float: np.ndarray) -> np.ndarray:
        """Causal 4-point cubic Lagrange interpolation over `buf` at floating indices `idx_float`."""
        i1 = np.floor(idx_float).astype(np.int64)
        mu = idx_float - i1
        i0 = np.clip(i1 - 1, 0, len(buf) - 1)
        i1c = np.clip(i1, 0, len(buf) - 1)
        i2 = np.clip(i1 + 1, 0, len(buf) - 1)
        i3 = np.clip(i1 + 2, 0, len(buf) - 1)

        ym1, y0, y1, y2 = buf[i0], buf[i1c], buf[i2], buf[i3]
        c0 = y0
        c1 = (-1.0 / 3.0) * ym1 - 0.5 * y0 + y1 - (1.0 / 6.0) * y2
        c2 = 0.5 * ym1 - y0 + 0.5 * y1
        c3 = (-1.0 / 6.0) * ym1 + 0.5 * y0 - 0.5 * y1 + (1.0 / 6.0) * y2
        return ((c3 * mu + c2) * mu + c1) * mu + c0

    def mix_chunk(
        self,
        sources_kn: np.ndarray,
        azimuths_deg: Sequence[float],
        *,
        gains_k: Sequence[float] | None = None,
    ) -> np.ndarray:
        """Mix `(K, N)` mono chunks at `azimuths_deg` into `(2, N)` [L, R] mic audio."""
        src = np.asarray(sources_kn, dtype=np.float64)
        if src.ndim != 2 or src.shape[0] != self.n_sources:
            raise ValueError(f"Expected ({self.n_sources}, N), got {src.shape}")
        if len(azimuths_deg) != self.n_sources:
            raise ValueError(f"Expected {self.n_sources} azimuths, got {len(azimuths_deg)}")
        n = src.shape[1]
        if n == 0:
            return np.zeros((2, 0), dtype=np.float32)

        base_delay = float(self.cfg.max_delay_samples)
        out = np.zeros((2, n), dtype=np.float64)
        g_arr = np.ones(self.n_sources, dtype=np.float64) if gains_k is None else np.asarray(gains_k, dtype=np.float64)

        for k in range(self.n_sources):
            x_k = src[k] * g_arr[k]
            cat = np.concatenate([self._hist[k], x_k])
            h_len = len(self._hist[k])
            pos = h_len + np.arange(n, dtype=np.float64)

            tau_s = self._itd_samples(azimuths_deg[k])
            delay_l = np.clip(base_delay + 0.5 * tau_s, 1.0, float(self._buf_len - 3))
            delay_r = np.clip(base_delay - 0.5 * tau_s, 1.0, float(self._buf_len - 3))

            sin_az = math.sin(math.radians(float(azimuths_deg[k])))
            ild_db = 0.5 * float(self.cfg.head_shadow_db) * sin_az
            amp_l = 10.0 ** (-ild_db / 20.0)
            amp_r = 10.0 ** (+ild_db / 20.0)

            out[0] += amp_l * self._fractional_tap(cat, pos - delay_l)
            out[1] += amp_r * self._fractional_tap(cat, pos - delay_r)
            self._hist[k] = cat[-self._buf_len :]

        return out.astype(np.float32)
