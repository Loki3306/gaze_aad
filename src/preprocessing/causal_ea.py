"""Strictly causal online Euclidean Alignment (EA) for 6-channel EEG windows.

Aligns each window `X_i` (`(C, T)`) using the symmetric inverse square root
`C_tilde^{-1/2}` of a strictly causal running covariance matrix built only from
past and current windows of the same subject (zero future leakage, zero
cross-subject leakage).
"""

from __future__ import annotations

import numpy as np


def _sym_inv_sqrt(cov: np.ndarray, *, eps: float = 1e-6) -> np.ndarray:
    """Compute symmetric `cov^{-1/2}` for a `(C, C)` PSD matrix via `eigh`."""
    eigvals, eigvecs = np.linalg.eigh(cov)
    eigvals = np.maximum(eigvals, float(eps))
    inv_sqrt = 1.0 / np.sqrt(eigvals)
    return (eigvecs * inv_sqrt[None, :]) @ eigvecs.T


def causal_euclidean_align_windows(
    eeg: np.ndarray,
    subjects: np.ndarray,
    trial_ids: np.ndarray,
    *,
    ema_alpha: float = 0.08,
    shrinkage: float = 0.05,
    renorm_rms: bool = True,
) -> np.ndarray:
    """Apply strictly causal per-subject Euclidean Alignment to `(N, C, T)` EEG.

    Windows for each subject are ordered chronologically by `(trial_id, original_index)`
    (assuming original index preserves within-trial window order `0..4`).
    At step `k`, only windows `0..k` of that subject contribute to `C_bar_k`.
    """
    x = np.asarray(eeg, dtype=np.float64)
    if x.ndim != 3:
        raise ValueError(f"Expected (N, C, T) EEG, got {x.shape}")
    n, c, t = x.shape
    subj = np.asarray(subjects).reshape(-1)
    tids = np.asarray(trial_ids).reshape(-1)
    if len(subj) != n or len(tids) != n:
        raise ValueError("subjects and trial_ids must match eeg length N")

    out = np.empty_like(x, dtype=np.float32)
    eye = np.eye(c, dtype=np.float64)
    alpha = float(ema_alpha)
    lam = float(shrinkage)

    for s in np.unique(subj):
        s_idx = np.flatnonzero(subj == s)
        # Stable chronological sort: (trial_id, original_index)
        order = np.lexsort((s_idx, tids[s_idx]))
        chron = s_idx[order]

        c_bar: np.ndarray | None = None
        for idx in chron:
            xi = x[idx]  # (C, T)
            # Zero-mean per channel before spatial covariance
            xi_c = xi - np.mean(xi, axis=1, keepdims=True)
            cov_i = (xi_c @ xi_c.T) / max(float(t), 1.0)
            if c_bar is None:
                c_bar = cov_i
            else:
                c_bar = (1.0 - alpha) * c_bar + alpha * cov_i

            tr_mean = max(float(np.trace(c_bar)) / float(c), 1e-8)
            c_tilde = (1.0 - lam) * c_bar + lam * tr_mean * eye
            w = _sym_inv_sqrt(c_tilde, eps=1e-6 * tr_mean)
            aligned = w @ xi_c

            if renorm_rms:
                rms_in = float(np.sqrt(np.mean(xi_c * xi_c) + 1e-12))
                rms_al = float(np.sqrt(np.mean(aligned * aligned) + 1e-12))
                if rms_al > 1e-9:
                    aligned = aligned * (rms_in / rms_al)
            out[idx] = aligned.astype(np.float32)

    return out
