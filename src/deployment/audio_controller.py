"""Decoupled confidence-aware audio amplification controller.

Runs independently of the slower neural attention-estimation thread:
  1. Smooths candidate probabilities via EMA across rolling updates.
  2. Checks confidence (top1-top2 margin & entropy) + switching hysteresis.
  3. Gradually ramps per-candidate dB gains (+boost_db / -attenuation_db, never
     hard-muting competing streams) and falls back to 0 dB normal mix when unsure.
  4. Applies smooth soft-limiting to enforce calibrated acoustic safety ceilings.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import threading

import numpy as np


@dataclass
class AudioControllerConfig:
    n_candidates: int = 4
    ema_alpha: float = 0.35
    min_margin: float = 0.12
    min_norm_certainty: float = 0.10
    hysteresis_updates: int = 2
    boost_db: float = 4.0
    attenuation_db: float = 6.0
    gain_ramp_sec: float = 0.50
    sample_rate_hz: int = 16000
    safety_peak: float = 0.95


def compute_si_sdr_db(estimate: np.ndarray, target: np.ndarray, eps: float = 1e-8) -> float:
    """Compute Scale-Invariant SDR (dB) between 1D enhanced signal and target reference."""
    est = np.asarray(estimate, dtype=np.float64) - np.mean(estimate)
    tgt = np.asarray(target, dtype=np.float64) - np.mean(target)
    tgt_energy = float(np.sum(tgt ** 2)) + eps
    alpha = float(np.dot(est, tgt)) / tgt_energy
    proj = alpha * tgt
    noise = est - proj
    ratio = (float(np.sum(proj ** 2)) + eps) / (float(np.sum(noise ** 2)) + eps)
    return float(10.0 * math.log10(ratio))


class ConfidenceAwareAudioController:
    """Thread-safe, decoupled gain controller for K candidate speech streams."""

    def __init__(self, cfg: AudioControllerConfig | None = None) -> None:
        self.cfg = cfg or AudioControllerConfig()
        k = int(self.cfg.n_candidates)
        self._lock = threading.Lock()
        self.ema_probs = np.full(k, 1.0 / k, dtype=np.float64)
        self.current_gains_lin = np.ones(k, dtype=np.float64)
        self.target_gains_lin = np.ones(k, dtype=np.float64)
        self.active_target: int | None = None
        self._pending_target: int | None = None
        self._pending_count: int = 0
        self.n_updates: int = 0
        self.n_fallback_updates: int = 0
        self.n_switches: int = 0

    def reset(self, n_candidates: int | None = None) -> None:
        with self._lock:
            k = int(n_candidates or self.cfg.n_candidates)
            self.cfg.n_candidates = k
            self.ema_probs = np.full(k, 1.0 / k, dtype=np.float64)
            self.current_gains_lin = np.ones(k, dtype=np.float64)
            self.target_gains_lin = np.ones(k, dtype=np.float64)
            self.active_target = None
            self._pending_target = None
            self._pending_count = 0
            self.n_updates = 0
            self.n_fallback_updates = 0
            self.n_switches = 0

    def update_attention(self, probs: np.ndarray) -> dict[str, object]:
        """Update smoothed probability state & target gains from latest model prediction."""
        p = np.asarray(probs, dtype=np.float64).reshape(-1)
        k = len(p)
        p = np.clip(p, 1e-8, 1.0)
        p = p / np.sum(p)

        with self._lock:
            if k != len(self.ema_probs):
                self.ema_probs = np.full(k, 1.0 / k, dtype=np.float64)
                self.current_gains_lin = np.ones(k, dtype=np.float64)
                self.target_gains_lin = np.ones(k, dtype=np.float64)
                self.active_target = None

            a = float(self.cfg.ema_alpha)
            self.ema_probs = (1.0 - a) * self.ema_probs + a * p
            self.ema_probs /= np.sum(self.ema_probs)
            self.n_updates += 1

            sorted_p = np.sort(self.ema_probs)[::-1]
            margin = float(sorted_p[0] - sorted_p[1]) if k >= 2 else 1.0
            ent = float(-np.sum(self.ema_probs * np.log(np.clip(self.ema_probs, 1e-12, 1.0))))
            norm_cert = 1.0 - (ent / max(math.log(max(k, 2)), 1e-6))
            confident = (margin >= self.cfg.min_margin) and (norm_cert >= self.cfg.min_norm_certainty)

            if not confident:
                self.n_fallback_updates += 1
                self._pending_target = None
                self._pending_count = 0
                self.active_target = None
                self.target_gains_lin = np.ones(k, dtype=np.float64)
            else:
                cand = int(np.argmax(self.ema_probs))
                if self.active_target == cand:
                    self._pending_target = None
                    self._pending_count = 0
                else:
                    if self._pending_target == cand:
                        self._pending_count += 1
                    else:
                        self._pending_target = cand
                        self._pending_count = 1
                    if self._pending_count >= int(self.cfg.hysteresis_updates):
                        if self.active_target is not None:
                            self.n_switches += 1
                        self.active_target = cand
                        self._pending_target = None
                        self._pending_count = 0

                if self.active_target is not None:
                    boost = 10.0 ** (float(self.cfg.boost_db) / 20.0)
                    atten = 10.0 ** (-float(self.cfg.attenuation_db) / 20.0)
                    tg = np.full(k, atten, dtype=np.float64)
                    tg[self.active_target] = boost
                    self.target_gains_lin = tg
                else:
                    self.target_gains_lin = np.ones(k, dtype=np.float64)

            return {
                "ema_probs": self.ema_probs.copy(),
                "active_target": self.active_target,
                "confident": confident,
                "margin": margin,
                "norm_certainty": norm_cert,
                "target_gains_lin": self.target_gains_lin.copy(),
            }

    def process_audio_frame(self, candidate_frames: np.ndarray) -> np.ndarray:
        """Mix `(K, N_samples)` candidate audio frames smoothly with safety limiting."""
        frames = np.asarray(candidate_frames, dtype=np.float64)
        if frames.ndim != 2:
            raise ValueError(f"Expected (K, N_samples), got {frames.shape}")
        k, n_samp = frames.shape

        with self._lock:
            tgt = self.target_gains_lin.copy()
            cur = self.current_gains_lin.copy()

        # Smooth per-sample exponential ramp toward target gain
        tau_samp = max(float(self.cfg.gain_ramp_sec) * float(self.cfg.sample_rate_hz), 1.0)
        alpha_s = 1.0 - math.exp(-1.0 / tau_samp)
        # Closed-form ramp across the frame for fast vectorized mixing
        t_idx = np.arange(1, n_samp + 1, dtype=np.float64)[None, :]  # (1, N)
        decay = (1.0 - alpha_s) ** t_idx
        gain_traj = tgt[:, None] + (cur[:, None] - tgt[:, None]) * decay  # (K, N)

        with self._lock:
            self.current_gains_lin = gain_traj[:, -1].copy()

        mixed = np.sum(frames * gain_traj, axis=0) / max(float(k), 1.0)
        # Soft-clip / acoustic safety limiter
        peak = float(self.cfg.safety_peak)
        out = peak * np.tanh(mixed / max(peak, 1e-6))
        return out.astype(np.float32)
