"""Causal temporal attention filters for dynamic-K_t attended-speaker posteriors (Stage 3).

`CausalTemporalAttentionFilter` turns a stream of per-candidate evidence scores (e.g. decoder
logits per 5 s hop) into a causal posterior over *slots* ``0..K_max-1``. Slots can become
active (speaker arrival / birth) or inactive (departure / death) at any step.

Modes
-----
``"ema"``
    Exponential moving average of the per-step softmax over active slots. Baseline.
``"hmm"``
    Switch-aware Bayesian (forward-algorithm) filter. Hidden state = attended slot.
    Transition: stay with prob ``1 - hazard``; otherwise move uniformly to another active slot
    (or to ``onset_prior`` when a turn/saccade onset is flagged). Observation likelihood is
    ``exp(beta * score_k)``. Birth: a newly active slot receives prior mass ``birth_mass``
    and the rest is rescaled. Death: mass of departed slots is dropped and the active set is
    renormalised (uniform if all mass was lost).

Onset latency compensation (hmm only, optional): decoder windows lag the physical attention
shift by up to a window length. A caller-supplied onset flag (head-turn / saccade onset, in
[0, 1]) boosts the switch hazard for ``onset_hold_sec`` so the posterior can move as soon as
evidence starts arriving, instead of fighting a sticky prior.

Causality: ``step`` uses only the current and past inputs; state is a single posterior vector.
"""

from __future__ import annotations

import numpy as np

_VALID_MODES = ("ema", "hmm")


def _softmax_masked(scores: np.ndarray, active: np.ndarray, beta: float) -> np.ndarray:
    out = np.zeros_like(scores, dtype=np.float64)
    s = beta * scores[active]
    s = s - np.max(s)
    e = np.exp(s)
    out[active] = e / np.sum(e)
    return out


class CausalTemporalAttentionFilter:
    """Streaming posterior over attended slots. See module docstring."""

    def __init__(
        self,
        k_max: int,
        *,
        mode: str = "hmm",
        dt_sec: float = 1.0,
        ema_tau_sec: float = 5.0,
        beta: float = 1.0,
        switch_hazard: float = 0.02,
        birth_mass: float | None = None,
        onset_hazard_boost: float = 0.3,
        onset_hold_sec: float = 3.0,
        prob_floor: float = 1e-9,
    ) -> None:
        if mode not in _VALID_MODES:
            raise ValueError(f"mode must be one of {_VALID_MODES}, got {mode!r}")
        if k_max < 1:
            raise ValueError("k_max must be >= 1")
        if not 0.0 < switch_hazard < 1.0:
            raise ValueError("switch_hazard must be in (0, 1)")
        self.k_max = int(k_max)
        self.mode = mode
        self.dt_sec = float(dt_sec)
        self.ema_alpha = float(1.0 - np.exp(-self.dt_sec / float(ema_tau_sec)))
        self.beta = float(beta)
        self.switch_hazard = float(switch_hazard)
        self.birth_mass = birth_mass
        self.onset_hazard_boost = float(onset_hazard_boost)
        self.onset_hold_sec = float(onset_hold_sec)
        self.prob_floor = float(prob_floor)
        self.reset()

    def reset(self) -> None:
        self._p = np.zeros(self.k_max, dtype=np.float64)
        self._active = np.zeros(self.k_max, dtype=bool)
        self._initialized = False
        self._onset_remaining = 0.0
        self._onset_strength = 0.0
        self._onset_prior: np.ndarray | None = None

    @property
    def posterior(self) -> np.ndarray:
        return self._p.copy()

    def _apply_membership(self, active: np.ndarray) -> None:
        """Birth/death renormalisation so that the posterior is supported on `active` and sums to 1."""
        n_act = int(active.sum())
        if n_act == 0:
            self._p[:] = 0.0
            self._active = active.copy()
            return
        born = active & ~self._active
        p = self._p.copy()
        p[~active] = 0.0  # death
        if not self._initialized:
            p[active] = 1.0 / n_act
        else:
            surv_mass = float(p[active & self._active].sum())
            n_born = int(born.sum())
            if n_born > 0:
                bm = self.birth_mass if self.birth_mass is not None else 1.0 / n_act
                bm = float(np.clip(bm, 0.0, 1.0 / max(n_born, 1)))
                if surv_mass <= 0.0:  # every previous speaker left
                    p[born] = 1.0 / n_born
                else:
                    p[born] = bm
                    p[active & self._active] *= (1.0 - bm * n_born) / surv_mass
            elif surv_mass > 0.0:
                p[active] /= surv_mass
            else:
                p[active] = 1.0 / n_act
        self._p = p / p.sum()
        self._active = active.copy()
        self._initialized = True

    def step(
        self,
        scores: np.ndarray,
        active: np.ndarray | None = None,
        *,
        onset: float = 0.0,
        onset_prior: np.ndarray | None = None,
    ) -> np.ndarray:
        """Ingest one step of evidence; return the posterior over ``k_max`` slots (inactive = 0).

        scores: (k_max,) per-slot evidence (higher = more likely attended); inactive entries ignored.
        active: (k_max,) bool mask of present speakers at this step (default: all finite scores).
        onset: turn/saccade onset strength in [0, 1] (hmm only).
        onset_prior: optional (k_max,) distribution of where attention is moving after the onset.
        """
        scores = np.asarray(scores, dtype=np.float64)
        if scores.shape != (self.k_max,):
            raise ValueError(f"scores must have shape ({self.k_max},)")
        if active is None:
            active = np.isfinite(scores)
        else:
            active = np.asarray(active, dtype=bool) & np.isfinite(scores)
        scores = np.where(active, scores, 0.0)

        self._apply_membership(active)
        if not active.any():
            return self._p.copy()

        if self.mode == "ema":
            obs = _softmax_masked(scores, active, self.beta)
            if int(active.sum()) == 1:
                p = obs
            else:
                p = (1.0 - self.ema_alpha) * self._p + self.ema_alpha * obs
        else:
            n_act = int(active.sum())
            if onset > 0.0:
                self._onset_remaining = self.onset_hold_sec
                self._onset_strength = float(np.clip(onset, 0.0, 1.0))
                self._onset_prior = None if onset_prior is None else np.asarray(onset_prior, dtype=np.float64)
            boost = self.onset_hazard_boost * self._onset_strength if self._onset_remaining > 0.0 else 0.0
            eps = min(0.95, self.switch_hazard + boost)
            self._onset_remaining -= self.dt_sec  # hold counts steps in which the boost was applied
            if n_act == 1:
                p = active.astype(np.float64)
            else:
                dest = active.astype(np.float64)
                dest_p = dest.copy()
                if self._onset_prior is not None and boost > 0.0:
                    pri = np.where(active, np.maximum(self._onset_prior, 0.0), 0.0)
                    if pri.sum() > 0:
                        dest_p = 0.5 * dest / n_act + 0.5 * pri / pri.sum()
                    else:
                        dest_p = dest / n_act
                else:
                    dest_p = dest / n_act
                # predict: leave current slot w.p. eps, land on a *different* slot per dest_p
                pred = (1.0 - eps) * self._p
                for k in np.flatnonzero(active):
                    other = dest_p.copy()
                    other[k] = 0.0
                    z = other.sum()
                    if z > 0:
                        pred += eps * self._p[k] * other / z
                    else:
                        pred[k] += eps * self._p[k]
                pred = np.where(active, np.maximum(pred, self.prob_floor), 0.0)
                pred /= pred.sum()
                logp = np.where(active, np.log(np.where(active, pred, 1.0)) + self.beta * scores, -np.inf)
                logp -= np.max(logp)
                p = np.exp(logp)
                p /= p.sum()
        p = np.where(active, p, 0.0)
        self._p = p / p.sum()
        return self._p.copy()

    def decision(self) -> int:
        """Current MAP slot (-1 if no active slot)."""
        return int(np.argmax(self._p)) if self._active.any() else -1


__all__ = ["CausalTemporalAttentionFilter"]
