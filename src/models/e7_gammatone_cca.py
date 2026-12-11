"""4x8 E7 multiband EEG x Gammatone8 CCA compatibility screening model (Stage 1 C1)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold

from src.models.classical_baselines import (
    DEFAULT_BASIL_LAGS,
    RegularizedCCADecoder,
    _pearson_1d_batch,
    build_lagged_matrix_batch,
)
from src.models.multiband_eeg_residual import E7_BAND_NAMES


@dataclass
class PairwiseCCAProj:
    eeg_band: int
    gt_band: int
    wx: np.ndarray  # (C*L_eeg, n_comp)
    wy: np.ndarray  # (L_aud, n_comp)


class E7GammatoneCCACompatibility:
    """Fits 32 (4 EEG bands x 8 Gammatone bands) rCCA projections and a shared linear scorer."""

    def __init__(
        self,
        lags: tuple[int, ...] = DEFAULT_BASIL_LAGS,
        n_components: int = 3,
        cca_reg: float = 1.0,
        c_grid: tuple[float, ...] = (0.01, 0.1, 1.0, 10.0),
    ) -> None:
        self.lags = tuple(int(l) for l in lags)
        self.n_components = int(n_components)
        self.cca_reg = float(cca_reg)
        self.c_grid = tuple(float(c) for c in c_grid)
        self.projs: list[PairwiseCCAProj] = []
        self.feat_scale: np.ndarray | None = None
        self.theta: np.ndarray | None = None
        self.best_c: float = self.c_grid[0]

    def fit_cca_projections(
        self,
        eeg_bands_tr: np.ndarray,
        att_gt_tr: np.ndarray,
    ) -> "E7GammatoneCCACompatibility":
        """Fit 32 rCCA projections strictly on training windows.

        Args:
            eeg_bands_tr: `(N_tr, T, C, 4)`
            att_gt_tr: `(N_tr, T, 8)` attended speaker's 8-band Gammatone envelopes
        """
        n_tr, _, _, n_eeg_bands = eeg_bands_tr.shape
        n_gt_bands = att_gt_tr.shape[2]
        assert n_tr > 0

        # Precompute lagged & centered EEG matrices once per EEG band
        x_centered: list[np.ndarray] = []
        cxx_inv_sqrts: list[np.ndarray] = []
        n_rows = 1
        for b in range(n_eeg_bands):
            xb, _ = build_lagged_matrix_batch(eeg_bands_tr[:, :, :, b], self.lags, forward=False)
            xb_c = xb - xb.mean(axis=0, keepdims=True)
            n_rows = max(1, xb_c.shape[0] - 1)
            cxx = (xb_c.T @ xb_c) / n_rows + self.cca_reg * np.eye(xb_c.shape[1], dtype=np.float64)
            ex, vx = np.linalg.eigh(cxx)
            cxx_inv_sqrts.append((vx / np.sqrt(np.maximum(ex, 1e-8))) @ vx.T)
            x_centered.append(xb_c)

        # Precompute lagged & centered audio matrices once per Gammatone band
        y_centered: list[np.ndarray] = []
        cyy_inv_sqrts: list[np.ndarray] = []
        for m in range(n_gt_bands):
            ym, _ = build_lagged_matrix_batch(att_gt_tr[:, :, m : m + 1], self.lags, forward=True)
            ym_c = ym - ym.mean(axis=0, keepdims=True)
            cyy = (ym_c.T @ ym_c) / n_rows + self.cca_reg * np.eye(ym_c.shape[1], dtype=np.float64)
            ey, vy = np.linalg.eigh(cyy)
            cyy_inv_sqrts.append((vy / np.sqrt(np.maximum(ey, 1e-8))) @ vy.T)
            y_centered.append(ym_c)

        self.projs = []
        for b in range(n_eeg_bands):
            for m in range(n_gt_bands):
                cxy = (x_centered[b].T @ y_centered[m]) / n_rows
                mat = cxx_inv_sqrts[b] @ cxy @ cyy_inv_sqrts[m]
                u, _, vt = np.linalg.svd(mat, full_matrices=False)
                k = min(self.n_components, u.shape[1], vt.shape[0])
                wx = cxx_inv_sqrts[b] @ u[:, :k]
                wy = cyy_inv_sqrts[m] @ vt[:k, :].T
                self.projs.append(PairwiseCCAProj(eeg_band=b, gt_band=m, wx=wx, wy=wy))
        return self

    def extract_compatibility_features(
        self,
        eeg_bands: np.ndarray,
        cands_mb: np.ndarray,
    ) -> np.ndarray:
        """Compute `(N, K, 32)` compatibility tensor from `(N, T, C, 4)` EEG and `(N, K, T, 8)` audio."""
        assert self.projs, "Must call fit_cca_projections() first"
        n_w, _, _, n_eeg_bands = eeg_bands.shape
        k_c = cands_mb.shape[1]
        n_gt_bands = cands_mb.shape[3]
        n_pairs = len(self.projs)
        phi = np.zeros((n_w, k_c, n_pairs), dtype=np.float32)

        # Cache lagged EEG & audio projections
        u_cache: dict[tuple[int, int], np.ndarray] = {}
        x_lag_cache = [build_lagged_matrix_batch(eeg_bands[:, :, :, b], self.lags, forward=False) for b in range(n_eeg_bands)]
        y_lag_cache = [
            [build_lagged_matrix_batch(cands_mb[:, k, :, m : m + 1], self.lags, forward=True)[0] for m in range(n_gt_bands)]
            for k in range(k_c)
        ]

        for p_idx, proj in enumerate(self.projs):
            b, m = proj.eeg_band, proj.gt_band
            x_b, (t0, t1) = x_lag_cache[b]
            t_eff = t1 - t0
            n_comp = proj.wx.shape[1]
            u = (x_b @ proj.wx).reshape(n_w, t_eff, n_comp)
            for k in range(k_c):
                v = (y_lag_cache[k][m] @ proj.wy).reshape(n_w, t_eff, n_comp)
                comp_corrs = [_pearson_1d_batch(u[:, :, c], v[:, :, c]) for c in range(n_comp)]
                phi[:, k, p_idx] = np.sum(np.stack(comp_corrs, axis=1), axis=1).astype(np.float32)
        return phi

    @staticmethod
    def fit_shared_head(
        phi_tr: np.ndarray,
        att_tr: np.ndarray,
        groups_tr: np.ndarray,
        *,
        feature_idx: list[int] | None = None,
        c_grid: tuple[float, ...] = (0.01, 0.1, 1.0, 10.0),
        seed: int = 42,
    ) -> tuple[np.ndarray, np.ndarray, float]:
        """Fit one shared candidate-equivariant linear scorer `L_k = theta^T (phi_k / scale)` via inner-CV."""
        idx = list(range(phi_tr.shape[2])) if feature_idx is None else list(feature_idx)
        X_sub = phi_tr[:, :, idx].astype(np.float64)
        n_w, k_c, d = X_sub.shape
        scale = np.maximum(X_sub.reshape(-1, d).std(axis=0, keepdims=True), 1e-6)
        X_s = (X_sub.reshape(n_w * k_c, d) / scale).astype(np.float64)
        y = np.zeros(n_w * k_c, dtype=np.int64)
        y[np.arange(n_w) * k_c + att_tr] = 1
        g_rep = np.repeat(groups_tr, k_c)

        n_splits = min(4, len(np.unique(groups_tr)))
        best_c = float(c_grid[0])
        if n_splits >= 2:
            best_acc = -1.0
            for c in c_grid:
                oof = np.zeros(n_w * k_c, dtype=np.float64)
                for tr, te in GroupKFold(n_splits=n_splits).split(X_s, y, groups=g_rep):
                    clf = LogisticRegression(C=float(c), fit_intercept=False, max_iter=1000, random_state=seed)
                    clf.fit(X_s[tr], y[tr])
                    oof[te] = X_s[te] @ clf.coef_.ravel()
                acc = float((oof.reshape(n_w, k_c).argmax(1) == att_tr).mean())
                if acc > best_acc:
                    best_acc = acc
                    best_c = float(c)

        clf_final = LogisticRegression(C=best_c, fit_intercept=False, max_iter=1000, random_state=seed)
        clf_final.fit(X_s, y)
        theta = clf_final.coef_.ravel().astype(np.float64)
        return scale.ravel(), theta, best_c

    @staticmethod
    def score_shared_head(
        phi: np.ndarray,
        scale: np.ndarray,
        theta: np.ndarray,
        feature_idx: list[int] | None = None,
    ) -> np.ndarray:
        idx = list(range(phi.shape[2])) if feature_idx is None else list(feature_idx)
        X_sub = phi[:, :, idx].astype(np.float64)
        return ((X_sub / scale[None, None, :]) @ theta).astype(np.float32)


def pair_feature_names(n_gt_bands: int = 8) -> list[str]:
    return [f"{eb}_x_gt{m}" for eb in E7_BAND_NAMES for m in range(n_gt_bands)]
