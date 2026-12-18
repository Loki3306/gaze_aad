"""Causal Gaze/IMU-informed Bayesian Online Changepoint Detection (BOCPD) attention filter.

Maintains a joint posterior ``P(r_t, z_t | x_{1:t})`` over run-length
``r_t in {0, ..., R_max}`` (hops since last attention switch) and attended
candidate slot ``z_t in {0, ..., K_max - 1}``.

Key properties:
  - Base changepoint hazard ``h_0 = 0.015`` keeps steady-state tracking
    immune to brief 1-2 hop EEG/gaze jitter.
  - Gaze/IMU turn/saccade onset strength in ``[0, 1]`` dynamically boosts
    the hazard up to ``onset_hazard_max = 0.35``.
  - Multi-horizon likelihood scoring ``scores_mh`` of shape ``(k_max, 3)``
    for ``[2s, 5s, 10s]`` matches run-length to integration horizon:
      * ``r <= 4``      -> ``scores_mh[:, 0]`` (2s)
      * ``5 <= r <= 9`` -> ``scores_mh[:, 1]`` (5s)
      * ``r >= 10``     -> ``scores_mh[:, 2]`` (10s)
  - Exposes ``changepoint_prob = float(sum(P(r_t <= 2)))`` for downstream
    stale-history window collapse.
"""

from __future__ import annotations

import numpy as np


def _log_softmax_masked(scores: np.ndarray, active: np.ndarray, beta: float) -> np.ndarray:
    """Numerically stable log-softmax over ``active`` slots; inactive entries are ``-inf``."""
    out = np.full(scores.shape, -np.inf, dtype=np.float64)
    if not active.any():
        return out
    s = float(beta) * np.asarray(scores[active], dtype=np.float64)
    s = s - np.max(s)
    lse = float(np.log(np.sum(np.exp(s))))
    out[active] = s - lse
    return out


class CausalBOCPDAttentionFilter:
    """Streaming BOCPD posterior over run-length ``r_t`` and attended slot ``z_t``."""

    def __init__(
        self,
        k_max: int,
        *,
        r_max: int = 20,
        dt_sec: float = 0.5,
        beta: float = 1.0,
        base_hazard: float = 0.015,
        onset_hazard_max: float = 0.35,
        onset_hold_sec: float = 2.0,
        birth_mass: float | None = None,
        prob_floor: float = 1e-9,
    ) -> None:
        if k_max < 1:
            raise ValueError("k_max must be >= 1")
        if r_max < 2:
            raise ValueError("r_max must be >= 2")
        if not 0.0 < base_hazard < 1.0:
            raise ValueError("base_hazard must be in (0, 1)")
        if not base_hazard <= onset_hazard_max < 1.0:
            raise ValueError("onset_hazard_max must be in [base_hazard, 1)")
        self.k_max = int(k_max)
        self.r_max = int(r_max)
        self.dt_sec = float(dt_sec)
        self.beta = float(beta)
        self.base_hazard = float(base_hazard)
        self.onset_hazard_max = float(onset_hazard_max)
        self.onset_hold_sec = float(onset_hold_sec)
        self.birth_mass = birth_mass
        self.prob_floor = float(prob_floor)
        self.reset()

    def reset(self) -> None:
        self._joint = np.zeros((self.r_max + 1, self.k_max), dtype=np.float64)
        self._p = np.zeros(self.k_max, dtype=np.float64)
        self._active = np.zeros(self.k_max, dtype=bool)
        self._initialized = False
        self._onset_remaining = 0.0
        self._onset_strength = 0.0
        self._onset_prior: np.ndarray | None = None

    @property
    def posterior(self) -> np.ndarray:
        """Marginal posterior ``P(z_t)`` over ``k_max`` candidate slots."""
        return self._p.copy()

    @property
    def run_length_posterior(self) -> np.ndarray:
        """Marginal run-length posterior ``P(r_t)`` over ``{0, ..., r_max}``."""
        return self._joint.sum(axis=1).copy()

    @property
    def changepoint_prob(self) -> float:
        """Posterior probability of a recent changepoint: ``sum(P(r_t <= 2))``."""
        if not self._initialized:
            return 0.0
        return float(np.sum(self._joint[:3, :]))

    def _apply_membership(self, active: np.ndarray) -> None:
        """Birth/death renormalisation on the joint ``(r_t, z_t)`` table."""
        n_act = int(active.sum())
        if n_act == 0:
            self._joint[:] = 0.0
            self._p[:] = 0.0
            self._active = active.copy()
            return
        born = active & ~self._active
        joint = self._joint.copy()
        joint[:, ~active] = 0.0
        if not self._initialized:
            joint[:] = 0.0
            joint[0, active] = 1.0 / n_act
        else:
            surv_mass = float(joint[:, active & self._active].sum())
            n_born = int(born.sum())
            if n_born > 0:
                bm = self.birth_mass if self.birth_mass is not None else 1.0 / n_act
                bm = float(np.clip(bm, 0.0, 1.0 / max(n_born, 1)))
                if surv_mass <= 0.0:
                    joint[:] = 0.0
                    joint[0, born] = 1.0 / n_born
                else:
                    joint[:, active & self._active] *= (1.0 - bm * n_born) / surv_mass
                    joint[0, born] = bm
            elif surv_mass > 0.0:
                joint /= surv_mass
            else:
                joint[:] = 0.0
                joint[0, active] = 1.0 / n_act
        total = float(joint.sum())
        if total > 0.0:
            joint /= total
        self._joint = joint
        self._p = joint.sum(axis=0)
        self._active = active.copy()
        self._initialized = True

    def step(
        self,
        scores: np.ndarray,
        active: np.ndarray | None = None,
        *,
        onset: float = 0.0,
        onset_prior: np.ndarray | None = None,
        scores_mh: np.ndarray | None = None,
    ) -> np.ndarray:
        """Ingest one hop of evidence and return the marginal slot posterior ``P(z_t)``.

        Parameters
        ----------
        scores:
            ``(k_max,)`` per-slot evidence (higher = more likely attended).
        active:
            ``(k_max,)`` boolean mask of active slots (default: finite entries of ``scores``).
        onset:
            Gaze/IMU turn or saccade onset strength in ``[0, 1]``.
        onset_prior:
            Optional ``(k_max,)`` prior over destination slot when a changepoint occurs.
        scores_mh:
            Optional ``(k_max, 3)`` multi-horizon scores for ``[2s, 5s, 10s]``.
        """
        scores = np.asarray(scores, dtype=np.float64)
        if scores.shape != (self.k_max,):
            raise ValueError(f"scores must have shape ({self.k_max},), got {scores.shape}")
        if active is None:
            active = np.isfinite(scores)
        else:
            active = np.asarray(active, dtype=bool) & np.isfinite(scores)
        scores = np.where(active, scores, 0.0)

        if scores_mh is not None:
            scores_mh = np.asarray(scores_mh, dtype=np.float64)
            if scores_mh.shape != (self.k_max, 3):
                raise ValueError(f"scores_mh must have shape ({self.k_max}, 3), got {scores_mh.shape}")
            scores_mh = np.where(active[:, None] & np.isfinite(scores_mh), scores_mh, scores[:, None])

        self._apply_membership(active)
        if not active.any():
            return self._p.copy()

        n_act = int(active.sum())
        if onset > 0.0:
            self._onset_remaining = self.onset_hold_sec
            self._onset_strength = float(np.clip(onset, 0.0, 1.0))
            self._onset_prior = None if onset_prior is None else np.asarray(onset_prior, dtype=np.float64)
        eff_onset = self._onset_strength if self._onset_remaining > 0.0 else 0.0
        self._onset_remaining = max(0.0, self._onset_remaining - self.dt_sec)
        h_t = float(np.clip(self.base_hazard + (self.onset_hazard_max - self.base_hazard) * eff_onset, 1e-6, 0.95))

        if n_act == 1:
            pred = np.zeros_like(self._joint)
            pred[1:, :] = self._joint[:-1, :]
            pred[-1, :] += self._joint[-1, :]
            total = float(pred.sum())
            if total > 0.0:
                pred /= total
            self._joint = pred
            self._p = active.astype(np.float64)
            return self._p.copy()

        # Prediction step: growth (r -> r+1, same speaker) + changepoint (r -> 0, new speaker)
        pred = np.zeros_like(self._joint)
        pred[1:, :] = (1.0 - h_t) * self._joint[:-1, :]
        pred[-1, :] += (1.0 - h_t) * self._joint[-1, :]

        dest = active.astype(np.float64)
        if self._onset_prior is not None and eff_onset > 0.0:
            pri = np.where(active, np.maximum(self._onset_prior, 0.0), 0.0)
            if pri.sum() > 0.0:
                dest_p = 0.5 * dest / n_act + 0.5 * pri / pri.sum()
            else:
                dest_p = dest / n_act
        else:
            dest_p = dest / n_act

        spk_mass = self._joint.sum(axis=0)
        for j in np.flatnonzero(active):
            other = dest_p.copy()
            other[j] = 0.0
            z = float(other.sum())
            if z > 0.0:
                pred[0, :] += h_t * spk_mass[j] * (other / z)
            else:
                pred[0, j] += h_t * spk_mass[j]

        pred[:, active] = np.maximum(pred[:, active], self.prob_floor / float(self.r_max + 1))
        pred[:, ~active] = 0.0
        pred /= float(pred.sum())

        # Observation likelihood step
        log_obs_r = np.full((self.r_max + 1, self.k_max), -np.inf, dtype=np.float64)
        if scores_mh is None:
            log_obs = _log_softmax_masked(scores, active, self.beta)
            log_obs_r[:, :] = log_obs[None, :]
        else:
            log_2s = _log_softmax_masked(scores_mh[:, 0], active, self.beta)
            log_5s = _log_softmax_masked(scores_mh[:, 1], active, self.beta)
            log_10s = _log_softmax_masked(scores_mh[:, 2], active, self.beta)
            log_obs_r[:5, :] = log_2s[None, :]
            if self.r_max >= 5:
                log_obs_r[5:10, :] = log_5s[None, :]
            if self.r_max >= 10:
                log_obs_r[10:, :] = log_10s[None, :]

        log_pred = np.full_like(pred, -np.inf)
        pos = pred > 0.0
        log_pred[pos] = np.log(pred[pos])
        log_joint = log_pred + log_obs_r

        finite = np.isfinite(log_joint)
        if not finite.any():
            self._joint[:] = 0.0
            self._joint[0, active] = 1.0 / n_act
        else:
            max_lp = float(np.max(log_joint[finite]))
            joint = np.where(finite, np.exp(log_joint - max_lp), 0.0)
            joint[:, ~active] = 0.0
            joint /= float(joint.sum())
            self._joint = joint

        p = self._joint.sum(axis=0)
        p = np.where(active, p, 0.0)
        self._p = p / float(p.sum())
        return self._p.copy()

    def decision(self) -> int:
        """Current MAP slot (-1 if no active slot)."""
        return int(np.argmax(self._p)) if self._active.any() else -1


__all__ = ["CausalBOCPDAttentionFilter"]
