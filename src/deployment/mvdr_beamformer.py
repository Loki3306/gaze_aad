"""Causal 2-microphone MVDR beamformer + blocking-matrix Wiener post-filter (Topology B).

Provides real-time (< 1 ms per 20 ms frame) spatial enhancement from a 2-mic
[L, R] mixture steered toward `target_az_deg`, with optional competitor nulls
and a phase-error blocking-matrix Wiener post-filter for 4-speaker suppression.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Sequence

import numpy as np


@dataclass
class BeamformerConfig:
    sample_rate_hz: int = 16000
    mic_spacing_m: float = 0.16
    speed_of_sound_mps: float = 343.0
    n_fft: int = 512
    hop_samples: int = 128  # 4x overlap -> exact COLA for sqrt-Hann
    diag_load: float = 0.08
    postfilter_strength: float = 0.65  # 0.0 = linear MVDR only; >0 = Wiener off-axis suppression
    postfilter_floor: float = 0.18     # minimum spectral gain to avoid musical noise
    ipd_mask_strength: float = 0.90    # 2-mic Spatial IPD T-F mask (breaks N_mics-1 null limit)
    ipd_mask_floor: float = 0.08       # -22 dB max off-target bin attenuation
    ipd_mask_kappa: float = 6.0
    safety_peak: float = 0.95


class CausalDualMicBeamformer:
    """Streaming causal 2-mic STFT MVDR + blocking-matrix Wiener post-filter."""

    def __init__(self, cfg: BeamformerConfig | None = None) -> None:
        self.cfg = cfg or BeamformerConfig()
        c = self.cfg
        self._win = np.sqrt(np.hanning(c.n_fft)).astype(np.float64)
        self._freqs = np.fft.rfftfreq(c.n_fft, d=1.0 / float(c.sample_rate_hz))
        # Exact COLA normalization factor for sqrt-Hann at hop_samples
        n_ov = c.n_fft // c.hop_samples
        ola_sum = np.zeros(c.hop_samples, dtype=np.float64)
        for m in range(n_ov):
            s0 = m * c.hop_samples
            ola_sum += self._win[s0 : s0 + c.hop_samples] ** 2
        self._ola_norm = float(np.mean(ola_sum))
        self.reset()

    def reset(self) -> None:
        c = self.cfg
        self._in_buf = np.zeros((2, c.n_fft - c.hop_samples), dtype=np.float64)
        self._ola_buf = np.zeros(c.n_fft, dtype=np.float64)
        self._out_q = np.zeros(0, dtype=np.float64)
        self._smooth_beam_w = 0.0
        self._ema_ipd_mask = np.ones(len(self._freqs), dtype=np.float64)
        self._cached_key: tuple[float, tuple[float, ...]] | None = None
        self._cached_w: np.ndarray | None = None
        self._cached_b: np.ndarray | None = None

    def _steering(self, az_deg: float) -> np.ndarray:
        """Return `(F, 2)` steering vector matching VirtualHeadsetArray ITD."""
        c = self.cfg
        tau = (float(c.mic_spacing_m) / float(c.speed_of_sound_mps)) * math.sin(math.radians(float(az_deg)))
        phase = math.pi * self._freqs * tau
        a_l = np.exp(-1j * phase)
        a_r = np.exp(+1j * phase)
        return (np.stack([a_l, a_r], axis=-1) / math.sqrt(2.0)).astype(np.complex128)

    def _compute_mvdr_and_blocker(
        self, target_az_deg: float, competitor_azs_deg: Sequence[float]
    ) -> tuple[np.ndarray, np.ndarray]:
        """Vectorized closed-form 2x2 MVDR weights `(F, 2)` and orthogonal blocker `(F, 2)`."""
        key = (round(float(target_az_deg), 2), tuple(round(float(z), 2) for z in competitor_azs_deg))
        if self._cached_key == key and self._cached_w is not None and self._cached_b is not None:
            return self._cached_w, self._cached_b

        a_t = self._steering(target_az_deg)  # (F, 2)
        n_f = len(self._freqs)
        # Phi_nn = diag_load * I + sum_j a_j a_j^H
        p00 = np.full(n_f, float(self.cfg.diag_load), dtype=np.float64)
        p11 = np.full(n_f, float(self.cfg.diag_load), dtype=np.float64)
        p01 = np.zeros(n_f, dtype=np.complex128)
        for az_j in competitor_azs_deg:
            a_j = self._steering(az_j)
            p00 += np.real(a_j[:, 0] * np.conj(a_j[:, 0]))
            p11 += np.real(a_j[:, 1] * np.conj(a_j[:, 1]))
            p01 += a_j[:, 0] * np.conj(a_j[:, 1])

        p10 = np.conj(p01)
        det = np.maximum(p00 * p11 - np.real(p01 * p10), 1e-12)
        # Phi_nn^{-1} * a_t
        inv_a0 = (p11 * a_t[:, 0] - p01 * a_t[:, 1]) / det
        inv_a1 = (-p10 * a_t[:, 0] + p00 * a_t[:, 1]) / det
        denom = np.real(np.conj(a_t[:, 0]) * inv_a0 + np.conj(a_t[:, 1]) * inv_a1)
        denom = np.maximum(denom, 1e-12)
        w = np.stack([inv_a0 / denom, inv_a1 / denom], axis=-1)  # (F, 2), distortionless: w^H a_t = 1

        # Orthogonal blocking vector: b^H a_t = 0 -> [-conj(a_t1), conj(a_t0)]
        b = np.stack([-a_t[:, 1], a_t[:, 0]], axis=-1)

        self._cached_key = key
        self._cached_w = w
        self._cached_b = b
        return w, b

    def render_chunk(
        self,
        mic_2n: np.ndarray,
        *,
        target_az_deg: float | None,
        competitor_azs_deg: Sequence[float] = (),
        beam_strength: float = 1.0,
    ) -> np.ndarray:
        """Process `(2, N)` mic audio -> `(N,)` enhanced mono output (causal, exact length)."""
        x = np.asarray(mic_2n, dtype=np.float64)
        if x.ndim != 2 or x.shape[0] != 2:
            raise ValueError(f"Expected (2, N) mic audio, got {x.shape}")
        n_in = x.shape[1]
        if n_in == 0:
            return np.zeros(0, dtype=np.float32)

        c = self.cfg
        hop = int(c.hop_samples)
        n_fft = int(c.n_fft)

        target_bw = float(np.clip(beam_strength, 0.0, 1.0)) if target_az_deg is not None else 0.0
        if target_az_deg is not None:
            w, b = self._compute_mvdr_and_blocker(target_az_deg, competitor_azs_deg)
        else:
            w = b = None

        self._in_buf = np.concatenate([self._in_buf, x], axis=1)
        produced: list[np.ndarray] = []

        while self._in_buf.shape[1] >= n_fft:
            frame = self._in_buf[:, :n_fft]
            self._in_buf = self._in_buf[:, hop:]

            # Smooth beam weight transition per 8 ms STFT hop
            self._smooth_beam_w = 0.85 * self._smooth_beam_w + 0.15 * target_bw
            bw = self._smooth_beam_w

            spec_l = np.fft.rfft(frame[0] * self._win)
            spec_r = np.fft.rfft(frame[1] * self._win)
            spec_omni = 0.5 * (spec_l + spec_r)

            if w is not None and b is not None and bw > 1e-4:
                y_mvdr = np.conj(w[:, 0]) * spec_l + np.conj(w[:, 1]) * spec_r
                y_beam = y_mvdr
                if float(c.postfilter_strength) > 0.0:
                    y_null = np.conj(b[:, 0]) * spec_l + np.conj(b[:, 1]) * spec_r
                    p_sig = np.abs(y_mvdr) ** 2
                    p_noi = np.abs(y_null) ** 2
                    wiener = p_sig / (p_sig + float(c.postfilter_strength) * p_noi + 1e-12)
                    wiener = np.maximum(wiener, float(c.postfilter_floor))
                    y_beam = y_beam * wiener

                if float(c.ipd_mask_strength) > 0.0 and competitor_azs_deg:
                    cross = spec_l * np.conj(spec_r)
                    u_ipd = cross / (np.abs(cross) + 1e-12)
                    tau_t = (float(c.mic_spacing_m) / float(c.speed_of_sound_mps)) * math.sin(math.radians(float(target_az_deg)))
                    c_tgt = np.real(u_ipd * np.exp(+1j * 2.0 * math.pi * self._freqs * tau_t))
                    c_comp = np.full_like(c_tgt, -1.0)
                    for az_j in competitor_azs_deg:
                        tau_j = (float(c.mic_spacing_m) / float(c.speed_of_sound_mps)) * math.sin(math.radians(float(az_j)))
                        cj = np.real(u_ipd * np.exp(+1j * 2.0 * math.pi * self._freqs * tau_j))
                        c_comp = np.maximum(c_comp, cj)
                    delta = c_tgt - c_comp
                    # Gentle 3-tap frequency smoothing + temporal EMA to avoid musical noise
                    if len(delta) >= 3:
                        d_pad = np.pad(delta, 1, mode="edge")
                        delta = 0.25 * d_pad[:-2] + 0.5 * d_pad[1:-1] + 0.25 * d_pad[2:]
                    raw_m = float(c.ipd_mask_floor) + (1.0 - float(c.ipd_mask_floor)) / (
                        1.0 + np.exp(-np.clip(float(c.ipd_mask_kappa) * delta, -20.0, 20.0))
                    )
                    # Below 250 Hz IPD phase resolution is weak; keep mask >= 0.5 there
                    low_f = self._freqs < 250.0
                    raw_m[low_f] = np.maximum(raw_m[low_f], 0.5)
                    self._ema_ipd_mask = 0.45 * self._ema_ipd_mask + 0.55 * raw_m
                    s_m = float(c.ipd_mask_strength)
                    y_beam = y_beam * ((1.0 - s_m) + s_m * self._ema_ipd_mask)

                y_spec = (1.0 - bw) * spec_omni + bw * y_beam
            else:
                y_spec = spec_omni

            time_frame = np.fft.irfft(y_spec, n=n_fft) * self._win / self._ola_norm
            self._ola_buf += time_frame
            produced.append(self._ola_buf[:hop].copy())
            self._ola_buf[:-hop] = self._ola_buf[hop:]
            self._ola_buf[-hop:] = 0.0

        if produced:
            self._out_q = np.concatenate([self._out_q, *produced])

        if len(self._out_q) >= n_in:
            out = self._out_q[:n_in]
            self._out_q = self._out_q[n_in:]
        else:
            pad = np.zeros(n_in - len(self._out_q), dtype=np.float64)
            out = np.concatenate([self._out_q, pad])
            self._out_q = np.zeros(0, dtype=np.float64)

        p_lim = float(min(c.safety_peak, 0.95))
        return (p_lim * np.tanh(out / p_lim)).astype(np.float32)
