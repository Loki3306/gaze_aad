"""Causal per-stream speech Voice Activity Detection (VAD) for live AAD silence-freeze.

Designed for 16 kHz / 48 kHz streaming chunks (e.g. 20 ms or 5.3 ms hops) from
separated candidate audio streams. Uses strictly causal adaptive noise-floor
tracking, SNR energy thresholding, band-limited spectral flatness, and
attack/hangover state machines so brief pauses between sentences do not cause
attention drift or gain pumping.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

import numpy as np


@dataclass
class CausalStreamVADConfig:
    sample_rate_hz: int = 16000
    attack_sec: float = 0.06
    hangover_sec: float = 0.40
    snr_thresh_db: float = 6.0
    min_rms: float = 0.004
    flatness_thresh: float = 0.68
    speech_low_hz: float = 250.0
    speech_high_hz: float = 3500.0
    noise_alpha_up: float = 0.003
    noise_alpha_dn: float = 0.06


class _SingleStreamVADState:
    def __init__(self, cfg: CausalStreamVADConfig) -> None:
        self.cfg = cfg
        self.reset()

    def reset(self) -> None:
        self.noise_rms: float | None = None
        self.attack_accum_sec: float = 0.0
        self.hangover_rem_sec: float = 0.0
        self.active: bool = False
        self.last_rms: float = 0.0
        self.last_snr_db: float = 0.0
        self.last_flatness: float = 1.0

    def update(self, chunk: np.ndarray, *, sr_hz: int) -> bool:
        x = np.asarray(chunk, dtype=np.float64).reshape(-1)
        n = int(x.shape[0])
        if n == 0:
            return self.active
        dt = float(n) / float(max(sr_hz, 1))
        if not np.all(np.isfinite(x)):
            x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)

        rms = float(np.sqrt(np.mean(x * x) + 1e-12))
        self.last_rms = rms

        # Spectral flatness in speech band (tonal speech << 0.5, broadband noise -> ~1.0)
        flatness = 0.0
        if n >= 32:
            win = np.hanning(n)
            mag = np.abs(np.fft.rfft(x * win)) + 1e-12
            freqs = np.fft.rfftfreq(n, d=1.0 / float(max(sr_hz, 1)))
            band = (freqs >= self.cfg.speech_low_hz) & (freqs <= self.cfg.speech_high_hz)
            pow_b = (mag[band] ** 2) if np.any(band) else (mag ** 2)
            geom = float(np.exp(np.mean(np.log(np.maximum(pow_b, 1e-18)))))
            arith = float(np.mean(pow_b)) + 1e-18
            flatness = float(np.clip(geom / arith, 0.0, 1.0))
        self.last_flatness = flatness

        # Update adaptive causal noise floor (fast down, slow up only when quiet/flat)
        if self.noise_rms is None:
            self.noise_rms = max(rms, 1e-5)
        else:
            if rms < self.noise_rms:
                self.noise_rms = (1.0 - self.cfg.noise_alpha_dn) * self.noise_rms + self.cfg.noise_alpha_dn * rms
            elif not self.active or flatness > self.cfg.flatness_thresh:
                self.noise_rms = (1.0 - self.cfg.noise_alpha_up) * self.noise_rms + self.cfg.noise_alpha_up * rms
        floor = max(float(self.noise_rms), float(self.cfg.min_rms) * 0.5, 1e-6)
        snr_db = float(20.0 * np.log10(max(rms, 1e-8) / floor))
        self.last_snr_db = snr_db

        inst_speech = (
            rms >= float(self.cfg.min_rms)
            and snr_db >= float(self.cfg.snr_thresh_db)
            and flatness <= float(self.cfg.flatness_thresh)
        )

        if inst_speech:
            self.attack_accum_sec += dt
            self.hangover_rem_sec = float(self.cfg.hangover_sec)
            if self.attack_accum_sec >= float(self.cfg.attack_sec) - 1e-9:
                self.active = True
        else:
            self.attack_accum_sec = max(0.0, self.attack_accum_sec - 0.5 * dt)
            if self.hangover_rem_sec > 0.0:
                self.hangover_rem_sec = max(0.0, self.hangover_rem_sec - dt)
                self.active = self.hangover_rem_sec > 0.0
            else:
                self.active = False
        return self.active


class CausalStreamVAD:
    """Multi-stream causal speech VAD keyed by stream/source ID."""

    def __init__(self, cfg: CausalStreamVADConfig | None = None) -> None:
        self.cfg = cfg or CausalStreamVADConfig()
        self._states: dict[Any, _SingleStreamVADState] = {}

    def reset(self) -> None:
        for st in self._states.values():
            st.reset()

    def update_streams(
        self,
        streams: Mapping[Any, np.ndarray],
        *,
        sample_rate_hz: int | None = None,
    ) -> dict[Any, bool]:
        sr = int(sample_rate_hz or self.cfg.sample_rate_hz)
        out: dict[Any, bool] = {}
        for sid, chunk in streams.items():
            st = self._states.get(sid)
            if st is None:
                st = _SingleStreamVADState(self.cfg)
                self._states[sid] = st
            out[sid] = st.update(chunk, sr_hz=sr)
        return out

    def is_active(self, sid: Any) -> bool:
        st = self._states.get(sid)
        return bool(st.active) if st is not None else False

    def diagnostics(self) -> dict[Any, dict[str, float | bool]]:
        return {
            sid: {
                "active": bool(st.active),
                "rms": float(st.last_rms),
                "snr_db": float(st.last_snr_db),
                "flatness": float(st.last_flatness),
                "noise_rms": float(st.noise_rms or 0.0),
            }
            for sid, st in self._states.items()
        }
