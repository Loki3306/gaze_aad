"""Strictly causal confidence-controlled gain steering for real-time 4-speaker AAD.

Sits cleanly between the causal AAD decoder's canonical speaker probabilities and the
headset/hearing-aid audio gain mixer — zero retraining required.

Supported modes:
- `none`      : continuous probability-weighted gain (optional `sharpen_power`), no abstention.
- `margin`    : top-1 minus top-2 probability margin scales boost/suppression smoothly from 0 to 1.
- `entropy`   : normalized Shannon entropy `1 - H(p)/log(K)` scales boost/suppression smoothly.
- `hysteresis`: dual-threshold sticky state machine (`hyst_high` to lock, `hyst_low` to release).
- `hybrid`    : sticky hysteresis decides *which* speaker holds lock (anti-flicker) while margin
                scales *how strongly* to boost/suppress (protects against blasting coin flips).
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import numpy as np

VALID_CONFIDENCE_MODES: tuple[str, ...] = ("none", "margin", "entropy", "hysteresis", "hybrid")


@dataclass
class ConfidenceGainConfig:
    mode: str = "hybrid"
    n_speakers: int = 4
    ewma_alpha: float = 0.5
    g_min: float = 0.03
    g_max: float = 3.00
    g_neutral: float = 1.00
    sharpen_power: float = 4.0
    margin_low: float = 0.12
    margin_high: float = 0.35
    ent_low: float = 0.05
    ent_high: float = 0.30
    hyst_high: float = 0.45
    hyst_low: float = 0.30

    def validate(self) -> None:
        if self.mode not in VALID_CONFIDENCE_MODES:
            raise ValueError(f"Unknown mode '{self.mode}'. Valid: {VALID_CONFIDENCE_MODES}")
        if self.n_speakers < 2:
            raise ValueError(f"n_speakers must be >= 2, got {self.n_speakers}")
        if not (0.0 < self.ewma_alpha <= 1.0):
            raise ValueError(f"ewma_alpha must be in (0, 1], got {self.ewma_alpha}")
        if self.g_min < 0.0 or self.g_max < self.g_min:
            raise ValueError(f"Invalid gain bounds g_min={self.g_min}, g_max={self.g_max}")
        if self.margin_high <= self.margin_low:
            raise ValueError("margin_high must be > margin_low")
        if self.ent_high <= self.ent_low:
            raise ValueError("ent_high must be > ent_low")
        if self.hyst_high < self.hyst_low:
            raise ValueError("hyst_high must be >= hyst_low")


def compute_margin(probs: np.ndarray) -> float:
    """Top-two probability margin: p_(1) - p_(2)."""
    sp = np.sort(np.asarray(probs, dtype=np.float64))[::-1]
    return float(sp[0] - sp[1])


def compute_norm_neg_entropy(probs: np.ndarray, eps: float = 1e-12) -> float:
    """Normalized certainty `1 - H(p) / log(K)` in `[0, 1]`."""
    p = np.clip(np.asarray(probs, dtype=np.float64), 0.0, 1.0)
    k = len(p)
    h = -float(np.sum(p * np.log(p + eps)))
    return float(np.clip(1.0 - h / math.log(k), 0.0, 1.0))


class ConfidenceGainController:
    """Stateful causal confidence-to-gain controller for real-time AAD audio steering."""

    def __init__(self, config: ConfidenceGainConfig | None = None) -> None:
        self.cfg = config or ConfidenceGainConfig()
        self.cfg.validate()
        self._p_ewma: np.ndarray | None = None
        self._locked_spk: int | None = None
        self._last_pred_spk: int | None = None
        self.n_switches: int = 0
        self.n_steps: int = 0

    def reset(self) -> None:
        self._p_ewma = None
        self._locked_spk = None
        self._last_pred_spk = None
        self.n_switches = 0
        self.n_steps = 0

    def _sharpen(self, p: np.ndarray) -> np.ndarray:
        sp = float(self.cfg.sharpen_power)
        if sp == 1.0:
            return p.copy()
        q = np.power(np.maximum(p, 1e-12), sp)
        s = float(np.sum(q))
        return q / s if s > 0.0 else np.full_like(p, 1.0 / len(p))

    def _ramp01(self, val: float, lo: float, hi: float) -> float:
        return float(np.clip((val - lo) / (hi - lo), 0.0, 1.0))

    def step(self, canonical_probs: np.ndarray) -> dict[str, Any]:
        """Consume one causal canonical probability vector `(K,)` and return target gains."""
        p = np.asarray(canonical_probs, dtype=np.float64).reshape(self.cfg.n_speakers)
        p = np.clip(p, 0.0, 1.0)
        s = float(np.sum(p))
        if s <= 0.0:
            p = np.full(self.cfg.n_speakers, 1.0 / self.cfg.n_speakers, dtype=np.float64)
        else:
            p = p / s

        a = self.cfg.ewma_alpha
        self._p_ewma = p.copy() if self._p_ewma is None else (a * p + (1.0 - a) * self._p_ewma)
        pe = self._p_ewma

        margin = compute_margin(pe)
        ent_conf = compute_norm_neg_entropy(pe)
        top_spk = int(np.argmax(pe))
        top_p = float(pe[top_spk])
        mode = self.cfg.mode

        # Update sticky hysteresis state when applicable
        if mode in ("hysteresis", "hybrid"):
            if self._locked_spk is None:
                if top_p >= self.cfg.hyst_high:
                    self._locked_spk = top_spk
            else:
                cur_p = float(pe[self._locked_spk])
                if cur_p < self.cfg.hyst_low:
                    # Release lock; immediately re-lock only if another speaker clears hyst_high
                    self._locked_spk = top_spk if top_p >= self.cfg.hyst_high else None
                elif top_spk != self._locked_spk and top_p >= self.cfg.hyst_high and (top_p - cur_p) >= self.cfg.margin_low:
                    self._locked_spk = top_spk

        neutral = np.full(self.cfg.n_speakers, self.cfg.g_neutral, dtype=np.float64)
        if mode == "none":
            p_sharp = self._sharpen(pe)
            gains = self.cfg.g_min + (self.cfg.g_max - self.cfg.g_min) * p_sharp
            conf = 1.0
            active_spk = top_spk
            abstained = False
        elif mode == "margin":
            conf = self._ramp01(margin, self.cfg.margin_low, self.cfg.margin_high)
            p_sharp = self._sharpen(pe)
            full_g = self.cfg.g_min + (self.cfg.g_max - self.cfg.g_min) * p_sharp
            gains = (1.0 - conf) * neutral + conf * full_g
            active_spk = top_spk if conf > 0.0 else None
            abstained = conf <= 0.0
        elif mode == "entropy":
            conf = self._ramp01(ent_conf, self.cfg.ent_low, self.cfg.ent_high)
            p_sharp = self._sharpen(pe)
            full_g = self.cfg.g_min + (self.cfg.g_max - self.cfg.g_min) * p_sharp
            gains = (1.0 - conf) * neutral + conf * full_g
            active_spk = top_spk if conf > 0.0 else None
            abstained = conf <= 0.0
        elif mode == "hysteresis":
            if self._locked_spk is None:
                gains = neutral
                conf = 0.0
                active_spk = None
                abstained = True
            else:
                one_hot = np.zeros(self.cfg.n_speakers, dtype=np.float64)
                one_hot[self._locked_spk] = 1.0
                gains = self.cfg.g_min + (self.cfg.g_max - self.cfg.g_min) * one_hot
                conf = 1.0
                active_spk = self._locked_spk
                abstained = False
        else:  # hybrid: sticky hysteresis lock + margin-scaled boost/suppression
            if self._locked_spk is None:
                gains = neutral
                conf = 0.0
                active_spk = None
                abstained = True
            else:
                conf = self._ramp01(margin, self.cfg.margin_low, self.cfg.margin_high)
                one_hot = np.zeros(self.cfg.n_speakers, dtype=np.float64)
                one_hot[self._locked_spk] = 1.0
                full_g = self.cfg.g_min + (self.cfg.g_max - self.cfg.g_min) * one_hot
                gains = (1.0 - conf) * neutral + conf * full_g
                active_spk = self._locked_spk if conf > 0.0 else None
                abstained = conf <= 0.0

        if self._last_pred_spk is not None and active_spk is not None and active_spk != self._last_pred_spk:
            self.n_switches += 1
        if active_spk is not None:
            self._last_pred_spk = active_spk
        self.n_steps += 1

        return {
            "target_gains": gains.astype(np.float64),
            "p_ewma": pe.astype(np.float64).copy(),
            "margin": margin,
            "ent_conf": ent_conf,
            "confidence": conf,
            "locked_speaker": self._locked_spk,
            "active_speaker": active_spk,
            "abstained": abstained,
        }
