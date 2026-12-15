"""Causal multi-source GCC-PHAT / SRP-PHAT DOA estimator for 2-mic headset audio.

Consumes streaming `(2, N)` left/right microphone chunks, maintains an EMA-smoothed
PHAT-normalized cross-power spectrum over causal STFT frames, and evaluates a
vectorized azimuth spectrum in [-90, +90] deg to emit `SourceDetection` objects
for `AudioSourceManager` (zero `ORACLE_DOA_PROXY`).
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

from src.deployment.audio_source_manager import SourceDetection


@dataclass
class GCCPhatConfig:
    sample_rate_hz: int = 16000
    mic_spacing_m: float = 0.16
    speed_of_sound_mps: float = 343.0
    n_fft: int = 512
    hop_samples: int = 160
    ema_alpha: float = 0.92
    f_min_hz: float = 200.0
    f_max_hz: float = 5500.0
    az_min_deg: float = -85.0
    az_max_deg: float = 85.0
    az_step_deg: float = 1.5
    max_sources: int = 6
    min_sep_deg: float = 22.0
    min_peak_ratio: float = 0.25
    energy_gate_rms: float = 1e-4


class CausalGCCPhatDOA:
    """Real-time causal 2-mic SRP-PHAT multi-speaker DOA estimator."""

    def __init__(self, cfg: GCCPhatConfig | None = None) -> None:
        self.cfg = cfg or GCCPhatConfig()
        c = self.cfg
        self._win = np.hanning(c.n_fft).astype(np.float64)
        freqs = np.fft.rfftfreq(c.n_fft, d=1.0 / float(c.sample_rate_hz))
        self._f_mask = (freqs >= float(c.f_min_hz)) & (freqs <= float(c.f_max_hz))
        self._freqs_sel = freqs[self._f_mask]

        self._az_grid = np.arange(c.az_min_deg, c.az_max_deg + 1e-6, c.az_step_deg, dtype=np.float64)
        taus = (float(c.mic_spacing_m) / float(c.speed_of_sound_mps)) * np.sin(np.deg2rad(self._az_grid))
        # Phase factor: xl * conj(xr) has phase exp(-j * 2 * pi * f * tau), so steer with +1j to peak at +tau
        phase = 2.0 * math.pi * taus[:, None] * self._freqs_sel[None, :]
        self._steer = np.exp(+1j * phase)  # (A, F_sel)
        self.reset()

    def reset(self) -> None:
        n_f = int(np.sum(self._f_mask))
        self._cross_ema = np.zeros(n_f, dtype=np.complex128)
        self._buf = np.zeros((2, 0), dtype=np.float64)
        self._last_spec = np.zeros_like(self._az_grid)

    def push_audio(self, mic_2n: np.ndarray) -> None:
        """Ingest `(2, N)` [L, R] audio chunk and update causal EMA cross-spectrum."""
        x = np.asarray(mic_2n, dtype=np.float64)
        if x.ndim != 2 or x.shape[0] != 2:
            raise ValueError(f"Expected (2, N) mic audio, got {x.shape}")
        if x.shape[1] == 0:
            return
        self._buf = np.concatenate([self._buf, x], axis=1)
        n_fft = int(self.cfg.n_fft)
        hop = int(self.cfg.hop_samples)
        alpha = float(self.cfg.ema_alpha)

        while self._buf.shape[1] >= n_fft:
            frame = self._buf[:, :n_fft]
            self._buf = self._buf[:, hop:]
            if float(np.sqrt(np.mean(frame ** 2))) < float(self.cfg.energy_gate_rms):
                continue
            xl = np.fft.rfft(frame[0] * self._win)[self._f_mask]
            xr = np.fft.rfft(frame[1] * self._win)[self._f_mask]
            cross = xl * np.conj(xr)
            mag = np.abs(cross) + 1e-12
            phat = cross / mag
            self._cross_ema = alpha * self._cross_ema + (1.0 - alpha) * phat

    def spectrum(self) -> tuple[np.ndarray, np.ndarray]:
        """Return `(az_grid_deg, srp_phat_scores)` normalized to peak <= 1."""
        norm = np.abs(self._cross_ema)
        if float(np.max(norm)) < 1e-12:
            return self._az_grid.copy(), np.zeros_like(self._az_grid)
        # Conjugate symmetry: Re(sum_f phat * exp(-j 2 pi f tau))
        raw = np.real(self._steer @ self._cross_ema) / max(1, len(self._freqs_sel))
        self._last_spec = raw
        return self._az_grid.copy(), raw

    def detect_sources(self) -> list[SourceDetection]:
        """Pick up to `max_sources` azimuth peaks and return `SourceDetection` list."""
        az_grid, spec = self.spectrum()
        peak_max = float(np.max(spec))
        if peak_max <= 1e-6:
            return []

        # Local maxima (including endpoints if strictly above neighbor)
        cand_idx: list[int] = []
        for i in range(len(spec)):
            left = spec[i - 1] if i > 0 else -1e9
            right = spec[i + 1] if i + 1 < len(spec) else -1e9
            if spec[i] >= left and spec[i] >= right and spec[i] >= float(self.cfg.min_peak_ratio) * peak_max:
                cand_idx.append(i)

        cand_idx.sort(key=lambda idx: float(spec[idx]), reverse=True)
        chosen: list[int] = []
        for idx in cand_idx:
            az = float(az_grid[idx])
            if all(abs(az - float(az_grid[c])) >= float(self.cfg.min_sep_deg) for c in chosen):
                chosen.append(idx)
                if len(chosen) >= int(self.cfg.max_sources):
                    break

        chosen.sort(key=lambda idx: float(az_grid[idx]))
        dets: list[SourceDetection] = []
        for idx in chosen:
            az = float(az_grid[idx])
            rad = math.radians(az)
            direction = np.array([math.sin(rad), 0.0, math.cos(rad)], dtype=np.float64)
            conf = float(np.clip(spec[idx] / max(peak_max, 1e-6), 0.05, 0.99))
            dets.append(
                SourceDetection(
                    direction=direction,
                    confidence=conf,
                    stream_id=None,
                    source_id=None,
                )
            )
        return dets
