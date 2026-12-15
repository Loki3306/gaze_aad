"""Decoupled confidence-aware audio amplification controller.

Runs independently of the slower neural attention-estimation thread:
  1. Smooths candidate probabilities via time-aware EMA:
       alpha = 1 - exp(-delta_t / tau_sec)
     keeping smoothing behavior consistent across 0.5s, 1.0s, or 5.0s hops.
  2. Evaluates normalized certainty `1 - H(p) / log(K)` in `[0, 1]` and
     top-two candidate margin `p_(1) - p_(2)`.
  3. Maps confidence continuously to target/competitor dB gains:
       - Near-uniform (< min_margin or < min_norm_certainty): 0 dB / 0 dB
       - Moderate confidence: +2.0 dB / -3.0 dB
       - High confidence:     +4.0 dB / -6.0 dB (competitor floor)
  4. Maps `active_source_id` -> current audio stream index via `source_ids` so
     stream permutations or moving sources never boost the wrong speaker.
  5. Ramps linear gains smoothly (`linear_gain = 10 ** (gain_db / 20)`) and
     applies soft peak limiting with separate diagnostic telemetry.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import threading
import time
from typing import Any, Sequence

import numpy as np


@dataclass
class AudioControllerConfig:
    n_candidates: int = 4
    tau_sec: float = 1.45  # At delta_t=1.0s -> alpha ≈ 0.50
    min_margin: float = 0.05
    min_norm_certainty: float = 0.02
    moderate_margin: float = 0.15
    high_margin: float = 0.35
    moderate_certainty: float = 0.08
    high_certainty: float = 0.25
    hysteresis_updates: int = 1
    moderate_target_gain_db: float = 2.0
    moderate_competitor_gain_db: float = -3.0
    high_target_gain_db: float = 4.0
    high_competitor_gain_db: float = -6.0
    competitor_floor_db: float = -6.0
    gain_ramp_sec: float = 0.25
    sample_rate_hz: int = 16000
    safety_peak: float = 0.95
    temperature: float = 1.0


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


def compute_target_to_interference_ratio_db(
    target_component: np.ndarray,
    interference_component: np.ndarray,
    eps: float = 1e-8,
) -> float:
    """Compute Target-to-Interference Ratio (dB) from separated gain-scaled components."""
    p_t = float(np.mean(np.asarray(target_component, dtype=np.float64) ** 2)) + eps
    p_i = float(np.mean(np.asarray(interference_component, dtype=np.float64) ** 2)) + eps
    return float(10.0 * math.log10(p_t / p_i))


def db_to_linear(gain_db: float | np.ndarray) -> float | np.ndarray:
    """Convert decibel gain to linear amplitude: `10 ** (gain_db / 20)`."""
    if isinstance(gain_db, np.ndarray):
        return np.power(10.0, gain_db / 20.0)
    return float(10.0 ** (float(gain_db) / 20.0))


class ConfidenceAwareAudioController:
    """Thread-safe, decoupled gain controller for K candidate speech streams."""

    def __init__(self, cfg: AudioControllerConfig | None = None) -> None:
        self.cfg = cfg or AudioControllerConfig()
        self._lock = threading.Lock()
        self.reset(self.cfg.n_candidates)

    def reset(self, n_candidates: int | None = None) -> None:
        with self._lock:
            k = int(n_candidates or self.cfg.n_candidates)
            self.cfg.n_candidates = k
            self.source_ids: list[Any] = list(range(k))
            self.ema_by_id: dict[Any, float] = {sid: 1.0 / k for sid in self.source_ids}
            self.current_gains_by_id: dict[Any, float] = {sid: 1.0 for sid in self.source_ids}
            self.target_gains_by_id: dict[Any, float] = {sid: 1.0 for sid in self.source_ids}
            self.active_source_id: Any = None
            self._pending_source_id: Any = None
            self._pending_count: int = 0
            self._elapsed_since_switch_req: float = 0.0
            self._switch_req_active: bool = False

            # Telemetry counters
            self.n_updates: int = 0
            self.n_low_conf_neutral: int = 0
            self.n_no_doa: int = 0
            self.n_invalid_sensor: int = 0
            self.source_switch_count: int = 0
            self.gain_transition_count: int = 0
            self.switching_latencies: list[float] = []
            self.applied_target_gains_db: list[float] = []
            self.applied_competitor_gains_db: list[float] = []
            self.n_audio_frames: int = 0
            self.n_safety_limiter_frames: int = 0
            self.n_clipped_samples: int = 0
            self.n_total_samples: int = 0
            self.audio_processing_times_ms: list[float] = []

    def _compute_confidence_level(self, probs: np.ndarray) -> tuple[float, float, float]:
        """Return `(conf_level in [0, 1], margin, norm_certainty)`."""
        k = len(probs)
        sorted_p = np.sort(probs)[::-1]
        margin = float(sorted_p[0] - sorted_p[1]) if k >= 2 else 1.0
        ent = float(-np.sum(probs * np.log(np.clip(probs, 1e-12, 1.0))))
        norm_cert = float(np.clip(1.0 - (ent / max(math.log(max(k, 2)), 1e-6)), 0.0, 1.0))

        if margin < self.cfg.min_margin or norm_cert < self.cfg.min_norm_certainty:
            return 0.0, margin, norm_cert

        def _ramp(val: float, lo: float, mid: float, hi: float) -> float:
            if val <= lo:
                return 0.0
            if val <= mid:
                return 0.5 * (val - lo) / max(mid - lo, 1e-6)
            if val <= hi:
                return 0.5 + 0.5 * (val - mid) / max(hi - mid, 1e-6)
            return 1.0

        c_m = _ramp(margin, self.cfg.min_margin, self.cfg.moderate_margin, self.cfg.high_margin)
        c_c = _ramp(norm_cert, self.cfg.min_norm_certainty, self.cfg.moderate_certainty, self.cfg.high_certainty)
        return float(min(c_m, c_c)), margin, norm_cert

    def _interpolate_gains_db(self, conf_level: float) -> tuple[float, float]:
        """Continuously interpolate `(target_db, competitor_db)` from `conf_level in [0, 1]`."""
        c = float(np.clip(conf_level, 0.0, 1.0))
        if c <= 0.0:
            return 0.0, 0.0
        if c <= 0.5:
            t = c / 0.5
            tgt_db = t * float(self.cfg.moderate_target_gain_db)
            comp_db = t * float(self.cfg.moderate_competitor_gain_db)
        else:
            t = (c - 0.5) / 0.5
            tgt_db = float(self.cfg.moderate_target_gain_db) + t * (
                float(self.cfg.high_target_gain_db) - float(self.cfg.moderate_target_gain_db)
            )
            comp_db = float(self.cfg.moderate_competitor_gain_db) + t * (
                float(self.cfg.high_competitor_gain_db) - float(self.cfg.moderate_competitor_gain_db)
            )
        comp_db = max(comp_db, float(self.cfg.competitor_floor_db))
        return float(tgt_db), float(comp_db)

    def update_attention(
        self,
        probs: np.ndarray | None = None,
        *,
        logits: np.ndarray | None = None,
        delta_t: float = 1.0,
        source_ids: Sequence[Any] | None = None,
        has_doa: bool = True,
        sensor_valid: bool = True,
    ) -> dict[str, Any]:
        """Update time-aware EMA state & target gains from latest calibrated model output."""
        if probs is None:
            if logits is None:
                raise ValueError("Provide either `probs` or `logits`.")
            z = np.asarray(logits, dtype=np.float64).reshape(-1) / max(float(self.cfg.temperature), 1e-4)
            z = z - np.max(z)
            e = np.exp(z)
            p = e / np.sum(e)
        else:
            p = np.asarray(probs, dtype=np.float64).reshape(-1)
            p = np.clip(p, 1e-8, 1.0)
            p = p / np.sum(p)

        k = len(p)
        sids = list(source_ids) if source_ids is not None else list(range(k))
        if len(sids) != k:
            raise ValueError(f"source_ids length ({len(sids)}) != probs length ({k})")

        dt = max(float(delta_t), 1e-4)
        alpha = 1.0 - math.exp(-dt / max(float(self.cfg.tau_sec), 1e-4))

        with self._lock:
            self.n_updates += 1
            if not has_doa:
                self.n_no_doa += 1
            if not sensor_valid:
                self.n_invalid_sensor += 1

            self.source_ids = list(sids)
            # Reconcile EMA & gain maps for current candidate IDs
            new_ema: dict[Any, float] = {}
            for idx, sid in enumerate(sids):
                prev = self.ema_by_id.get(sid, 1.0 / k)
                new_ema[sid] = (1.0 - alpha) * prev + alpha * float(p[idx])
                if sid not in self.current_gains_by_id:
                    self.current_gains_by_id[sid] = 1.0
                if sid not in self.target_gains_by_id:
                    self.target_gains_by_id[sid] = 1.0

            ema_vec = np.array([new_ema[sid] for sid in sids], dtype=np.float64)
            ema_vec = ema_vec / np.sum(ema_vec)
            for idx, sid in enumerate(sids):
                self.ema_by_id[sid] = float(ema_vec[idx])

            conf_level, margin, norm_cert = self._compute_confidence_level(ema_vec)
            prev_targets = np.array([self.target_gains_by_id[sid] for sid in sids], dtype=np.float64)

            if conf_level <= 0.0:
                self.n_low_conf_neutral += 1
                self._pending_source_id = None
                self._pending_count = 0
                self._switch_req_active = False
                self.active_source_id = None
                tgt_db, comp_db = 0.0, 0.0
                for sid in sids:
                    self.target_gains_by_id[sid] = 1.0
            else:
                top_sid = sids[int(np.argmax(ema_vec))]
                if self.active_source_id == top_sid:
                    self._pending_source_id = None
                    self._pending_count = 0
                    self._switch_req_active = False
                else:
                    if self._pending_source_id == top_sid:
                        self._pending_count += 1
                        self._elapsed_since_switch_req += dt
                    else:
                        self._pending_source_id = top_sid
                        self._pending_count = 1
                        self._elapsed_since_switch_req = dt
                        self._switch_req_active = True

                    if self._pending_count >= int(self.cfg.hysteresis_updates):
                        if self.active_source_id is not None:
                            self.source_switch_count += 1
                        if self._switch_req_active:
                            self.switching_latencies.append(self._elapsed_since_switch_req)
                        self.active_source_id = top_sid
                        self._pending_source_id = None
                        self._pending_count = 0
                        self._switch_req_active = False

                if self.active_source_id in sids:
                    tgt_db, comp_db = self._interpolate_gains_db(conf_level)
                    tgt_lin = float(db_to_linear(tgt_db))
                    comp_lin = float(db_to_linear(comp_db))
                    for sid in sids:
                        self.target_gains_by_id[sid] = tgt_lin if sid == self.active_source_id else comp_lin
                else:
                    tgt_db, comp_db = 0.0, 0.0
                    for sid in sids:
                        self.target_gains_by_id[sid] = 1.0

            new_targets = np.array([self.target_gains_by_id[sid] for sid in sids], dtype=np.float64)
            if np.max(np.abs(new_targets - prev_targets)) > 1e-4:
                self.gain_transition_count += 1

            self.applied_target_gains_db.append(tgt_db)
            self.applied_competitor_gains_db.append(comp_db)

            return {
                "ema_probs": ema_vec.copy(),
                "ema_alpha_used": alpha,
                "source_ids": list(sids),
                "active_target": sids.index(self.active_source_id) if self.active_source_id in sids else None,
                "active_source_id": self.active_source_id,
                "confident": conf_level > 0.0,
                "confidence_level": conf_level,
                "margin": margin,
                "norm_certainty": norm_cert,
                "target_gain_db": tgt_db,
                "competitor_gain_db": comp_db,
                "target_gains_lin": new_targets.copy(),
            }

    def process_audio_frame(
        self,
        candidate_frames: np.ndarray,
        *,
        source_ids: Sequence[Any] | None = None,
    ) -> np.ndarray:
        """Mix `(K, N_samples)` candidate audio frames smoothly mapped by `source_ids`."""
        t0 = time.perf_counter()
        frames = np.asarray(candidate_frames, dtype=np.float64)
        if frames.ndim != 2:
            raise ValueError(f"Expected (K, N_samples), got {frames.shape}")
        k, n_samp = frames.shape
        sids = list(source_ids) if source_ids is not None else list(range(k))
        if len(sids) != k:
            raise ValueError(f"source_ids length ({len(sids)}) != frames rows ({k})")

        with self._lock:
            tgt = np.array([self.target_gains_by_id.get(sid, 1.0) for sid in sids], dtype=np.float64)
            cur = np.array([self.current_gains_by_id.get(sid, 1.0) for sid in sids], dtype=np.float64)

        tau_samp = max(float(self.cfg.gain_ramp_sec) * float(self.cfg.sample_rate_hz), 1.0)
        alpha_s = 1.0 - math.exp(-1.0 / tau_samp)
        t_idx = np.arange(1, n_samp + 1, dtype=np.float64)[None, :]
        decay = (1.0 - alpha_s) ** t_idx
        gain_traj = tgt[:, None] + (cur[:, None] - tgt[:, None]) * decay  # (K, N)

        with self._lock:
            for idx, sid in enumerate(sids):
                self.current_gains_by_id[sid] = float(gain_traj[idx, -1])

        mixed = np.sum(frames * gain_traj, axis=0) / max(float(k), 1.0)
        peak = float(self.cfg.safety_peak)
        limiter_active = bool(np.any(np.abs(mixed) > 0.5 * peak))
        clipped_n = int(np.sum(np.abs(mixed) > peak))
        out = peak * np.tanh(mixed / max(peak, 1e-6))

        dt_ms = (time.perf_counter() - t0) * 1000.0
        with self._lock:
            self.n_audio_frames += 1
            if limiter_active:
                self.n_safety_limiter_frames += 1
            self.n_clipped_samples += clipped_n
            self.n_total_samples += n_samp
            self.audio_processing_times_ms.append(dt_ms)

        return out.astype(np.float32)

    def get_telemetry(self) -> dict[str, Any]:
        """Return separated controller & audio-path telemetry."""
        with self._lock:
            n_u = max(self.n_updates, 1)
            n_f = max(self.n_audio_frames, 1)
            n_s = max(self.n_total_samples, 1)
            lats = np.asarray(self.switching_latencies, dtype=np.float64)
            return {
                "low_confidence_neutral_frac": float(self.n_low_conf_neutral / n_u),
                "no_doa_fallback_frac": float(self.n_no_doa / n_u),
                "invalid_sensor_fallback_frac": float(self.n_invalid_sensor / n_u),
                "safety_limiter_activation_frac": float(self.n_safety_limiter_frames / n_f),
                "clipping_rate": float(self.n_clipped_samples / n_s),
                "mean_target_gain_db": float(np.mean(self.applied_target_gains_db)) if self.applied_target_gains_db else 0.0,
                "mean_competitor_gain_db": float(np.mean(self.applied_competitor_gains_db)) if self.applied_competitor_gains_db else 0.0,
                "source_switch_count": int(self.source_switch_count),
                "gain_transition_count": int(self.gain_transition_count),
                "mean_switching_latency": float(np.mean(lats)) if len(lats) else 0.0,
                "p95_switching_latency": float(np.percentile(lats, 95.0)) if len(lats) else 0.0,
                "mean_audio_processing_ms": float(np.mean(self.audio_processing_times_ms)) if self.audio_processing_times_ms else 0.0,
            }
