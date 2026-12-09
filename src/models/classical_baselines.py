"""Classical linear AAD baselines: Backward Ridge, Forward TRF, and Regularized CCA.

All baselines operate on the exact same 6-channel EEG windows, 4-candidate `qmatch`
audio banks, and official 5 within-subject folds as Ref-C, with hyperparameters
selected strictly on inner validation and full negative controls (`zero_eeg`,
`shuffled_eeg`, `mismatched_audio`).
"""
from __future__ import annotations

from typing import Any

import numpy as np

DEFAULT_BASIL_LAGS: tuple[int, ...] = (0, 2, 4, 6, 8, 10, 12, 14, 16)


def build_lagged_matrix_batch(
    x_ntc: np.ndarray,
    lags: tuple[int, ...] = DEFAULT_BASIL_LAGS,
    forward: bool = False,
) -> tuple[np.ndarray, tuple[int, int]]:
    """Build interior-valid lagged feature matrix without zero-padding.

    If `forward=False` (Backward Ridge / CCA): for target envelope at time `t`,
    collect EEG at `t + lag` (`lag >= 0`, neural response follows stimulus).
    If `forward=True` (Forward TRF): for target EEG at time `t`,
    collect stimulus at `t - lag` (`lag >= 0`).
    Returns `(X_flat (N * T_eff, C * L), (t_start, t_end))`.
    """
    x = np.asarray(x_ntc, dtype=np.float64)
    n_w, n_t, n_c = x.shape
    max_lag = max(abs(int(l)) for l in lags) if lags else 0
    if 2 * max_lag >= n_t:
        max_lag = 0
        lags = (0,)
    t_start = max_lag
    t_end = n_t - max_lag
    t_eff = t_end - t_start

    cols = []
    for lag in lags:
        shift = int(lag) if not forward else -int(lag)
        cols.append(x[:, t_start + shift : t_end + shift, :])  # (N, T_eff, C)
    # (N, T_eff, L, C) -> (N * T_eff, L * C)
    stacked = np.stack(cols, axis=2).reshape(n_w * t_eff, len(lags) * n_c)
    return stacked, (t_start, t_end)


def _pearson_1d_batch(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Row-wise Pearson correlation between `(N, T)` arrays `a` and `b`."""
    ac = a - np.mean(a, axis=-1, keepdims=True)
    bc = b - np.mean(b, axis=-1, keepdims=True)
    na = np.linalg.norm(ac, axis=-1)
    nb = np.linalg.norm(bc, axis=-1)
    denom = na * nb
    valid = (na > 1e-8) & (nb > 1e-8)
    out = np.zeros(a.shape[:-1], dtype=np.float64)
    out[valid] = np.sum(ac[valid] * bc[valid], axis=-1) / denom[valid]
    return out


class BackwardRidgeDecoder:
    """Multi-lag EEG -> speech envelope backward Ridge regression decoder."""

    def __init__(
        self,
        lags: tuple[int, ...] = DEFAULT_BASIL_LAGS,
        alphas: tuple[float, ...] = (100.0, 1000.0, 10000.0, 100000.0, 1000000.0, 10000000.0),
    ) -> None:
        self.lags = tuple(int(l) for l in lags)
        self.alphas = tuple(float(a) for a in alphas)
        self.w: np.ndarray | None = None
        self.best_alpha: float = self.alphas[0]
        self.val_curve: dict[float, float] = {}

    def fit(
        self,
        eeg_tr: np.ndarray,
        att_env_tr: np.ndarray,
        eeg_vl: np.ndarray | None = None,
        cands_vl: np.ndarray | None = None,
        labels_vl: np.ndarray | None = None,
    ) -> "BackwardRidgeDecoder":
        x_tr, (t0, t1) = build_lagged_matrix_batch(eeg_tr, self.lags, forward=False)
        y_tr = np.asarray(att_env_tr[:, t0:t1], dtype=np.float64).reshape(-1, 1)

        xtx = x_tr.T @ x_tr
        xty = x_tr.T @ y_tr
        eye = np.eye(xtx.shape[0], dtype=np.float64)

        best_acc = -1.0
        best_w = None
        best_a = self.alphas[0]
        self.val_curve = {}
        for alpha in self.alphas:
            w = np.linalg.solve(xtx + alpha * eye, xty).ravel()
            if eeg_vl is not None and cands_vl is not None and labels_vl is not None:
                self.w = w
                scores = self.score_candidates(eeg_vl, cands_vl)
                acc = float(np.mean(np.argmax(scores, axis=1) == labels_vl))
                self.val_curve[float(alpha)] = acc
                if acc > best_acc:
                    best_acc = acc
                    best_w = w
                    best_a = alpha
            elif best_w is None:
                best_w = w
                best_a = alpha

        self.w = best_w
        self.best_alpha = best_a
        return self

    def score_candidates(self, eeg: np.ndarray, cands: np.ndarray) -> np.ndarray:
        """Return `(N, K)` Pearson correlation scores between reconstructed and candidate envelopes."""
        assert self.w is not None
        x, (t0, t1) = build_lagged_matrix_batch(eeg, self.lags, forward=False)
        n_w = eeg.shape[0]
        t_eff = t1 - t0
        y_hat = (x @ self.w).reshape(n_w, t_eff)
        k_c = cands.shape[1]
        scores = np.zeros((n_w, k_c), dtype=np.float64)
        for k in range(k_c):
            scores[:, k] = _pearson_1d_batch(y_hat, np.asarray(cands[:, k, t0:t1], dtype=np.float64))
        return scores


class ForwardTRFDecoder:
    """Multi-lag speech envelope -> 6-channel EEG forward TRF encoding model."""

    def __init__(
        self,
        lags: tuple[int, ...] = DEFAULT_BASIL_LAGS,
        alphas: tuple[float, ...] = (10.0, 100.0, 1000.0, 10000.0, 100000.0, 1000000.0, 10000000.0),
    ) -> None:
        self.lags = tuple(int(l) for l in lags)
        self.alphas = tuple(float(a) for a in alphas)
        self.w: np.ndarray | None = None
        self.best_alpha: float = self.alphas[0]
        self.val_curve: dict[float, float] = {}

    def fit(
        self,
        eeg_tr: np.ndarray,
        att_env_tr: np.ndarray,
        eeg_vl: np.ndarray | None = None,
        cands_vl: np.ndarray | None = None,
        labels_vl: np.ndarray | None = None,
    ) -> "ForwardTRFDecoder":
        a_tr, (t0, t1) = build_lagged_matrix_batch(att_env_tr[..., np.newaxis], self.lags, forward=True)
        y_tr = np.asarray(eeg_tr[:, t0:t1, :], dtype=np.float64).reshape(-1, eeg_tr.shape[2])

        ata = a_tr.T @ a_tr
        aty = a_tr.T @ y_tr
        eye = np.eye(ata.shape[0], dtype=np.float64)

        best_acc = -1.0
        best_w = None
        best_a = self.alphas[0]
        self.val_curve = {}
        for alpha in self.alphas:
            w = np.linalg.solve(ata + alpha * eye, aty)  # (L, C)
            if eeg_vl is not None and cands_vl is not None and labels_vl is not None:
                self.w = w
                scores = self.score_candidates(eeg_vl, cands_vl)
                acc = float(np.mean(np.argmax(scores, axis=1) == labels_vl))
                self.val_curve[float(alpha)] = acc
                if acc > best_acc:
                    best_acc = acc
                    best_w = w
                    best_a = alpha
            elif best_w is None:
                best_w = w
                best_a = alpha

        self.w = best_w
        self.best_alpha = best_a
        return self

    def score_candidates(self, eeg: np.ndarray, cands: np.ndarray) -> np.ndarray:
        """Return `(N, K)` mean channel-wise correlation between TRF-predicted EEG and real EEG."""
        assert self.w is not None
        n_w, _, n_c = eeg.shape
        k_c = cands.shape[1]
        scores = np.zeros((n_w, k_c), dtype=np.float64)
        for k in range(k_c):
            a_k, (t0, t1) = build_lagged_matrix_batch(cands[:, k, :, np.newaxis], self.lags, forward=True)
            t_eff = t1 - t0
            eeg_hat = (a_k @ self.w).reshape(n_w, t_eff, n_c)
            eeg_true = np.asarray(eeg[:, t0:t1, :], dtype=np.float64)
            ch_corrs = [
                _pearson_1d_batch(eeg_hat[:, :, ch], eeg_true[:, :, ch])
                for ch in range(n_c)
            ]
            scores[:, k] = np.mean(np.stack(ch_corrs, axis=1), axis=1)
        return scores


class RegularizedCCADecoder:
    """Regularized multi-lag Canonical Correlation Analysis (CCA) AAD decoder."""

    def __init__(
        self,
        lags: tuple[int, ...] = DEFAULT_BASIL_LAGS,
        n_components: int = 3,
        reg_grid: tuple[float, ...] = (0.01, 0.1, 1.0, 10.0),
    ) -> None:
        self.lags = tuple(int(l) for l in lags)
        self.n_components = int(n_components)
        self.reg_grid = tuple(float(r) for r in reg_grid)
        self.wx: np.ndarray | None = None
        self.wy: np.ndarray | None = None
        self.best_reg: float = self.reg_grid[0]
        self.val_curve: dict[float, float] = {}

    @staticmethod
    def _solve_rcca(x: np.ndarray, y: np.ndarray, reg: float, n_comp: int) -> tuple[np.ndarray, np.ndarray]:
        xc = x - x.mean(axis=0, keepdims=True)
        yc = y - y.mean(axis=0, keepdims=True)
        n = max(1, x.shape[0] - 1)
        cxx = (xc.T @ xc) / n + reg * np.eye(xc.shape[1], dtype=np.float64)
        cyy = (yc.T @ yc) / n + reg * np.eye(yc.shape[1], dtype=np.float64)
        cxy = (xc.T @ yc) / n

        ex, vx = np.linalg.eigh(cxx)
        ey, vy = np.linalg.eigh(cyy)
        cxx_inv_sqrt = (vx / np.sqrt(np.maximum(ex, 1e-8))) @ vx.T
        cyy_inv_sqrt = (vy / np.sqrt(np.maximum(ey, 1e-8))) @ vy.T

        m = cxx_inv_sqrt @ cxy @ cyy_inv_sqrt
        u, _, vt = np.linalg.svd(m, full_matrices=False)
        k = min(n_comp, u.shape[1], vt.shape[0])
        wx = cxx_inv_sqrt @ u[:, :k]
        wy = cyy_inv_sqrt @ vt[:k, :].T
        return wx, wy

    def fit(
        self,
        eeg_tr: np.ndarray,
        att_env_tr: np.ndarray,
        eeg_vl: np.ndarray | None = None,
        cands_vl: np.ndarray | None = None,
        labels_vl: np.ndarray | None = None,
    ) -> "RegularizedCCADecoder":
        x_tr, _ = build_lagged_matrix_batch(eeg_tr, self.lags, forward=False)
        y_tr, _ = build_lagged_matrix_batch(att_env_tr[..., np.newaxis], self.lags, forward=True)

        best_acc = -1.0
        best_pair = None
        best_r = self.reg_grid[0]
        self.val_curve = {}
        for reg in self.reg_grid:
            wx, wy = self._solve_rcca(x_tr, y_tr, reg=reg, n_comp=self.n_components)
            if eeg_vl is not None and cands_vl is not None and labels_vl is not None:
                self.wx, self.wy = wx, wy
                scores = self.score_candidates(eeg_vl, cands_vl)
                acc = float(np.mean(np.argmax(scores, axis=1) == labels_vl))
                self.val_curve[float(reg)] = acc
                if acc > best_acc:
                    best_acc = acc
                    best_pair = (wx, wy)
                    best_r = reg
            elif best_pair is None:
                best_pair = (wx, wy)
                best_r = reg

        assert best_pair is not None
        self.wx, self.wy = best_pair
        self.best_reg = best_r
        return self

    def score_candidates(self, eeg: np.ndarray, cands: np.ndarray) -> np.ndarray:
        """Return `(N, K)` sum of canonical correlations across `n_components`."""
        assert self.wx is not None and self.wy is not None
        x, (t0, t1) = build_lagged_matrix_batch(eeg, self.lags, forward=False)
        n_w = eeg.shape[0]
        t_eff = t1 - t0
        n_comp = self.wx.shape[1]
        u_proj = (x @ self.wx).reshape(n_w, t_eff, n_comp)

        k_c = cands.shape[1]
        scores = np.zeros((n_w, k_c), dtype=np.float64)
        for k in range(k_c):
            yk, _ = build_lagged_matrix_batch(cands[:, k, :, np.newaxis], self.lags, forward=True)
            v_proj = (yk @ self.wy).reshape(n_w, t_eff, n_comp)
            comp_corrs = [
                _pearson_1d_batch(u_proj[:, :, c], v_proj[:, :, c])
                for c in range(n_comp)
            ]
            scores[:, k] = np.sum(np.stack(comp_corrs, axis=1), axis=1)
        return scores


def build_classical_decoder(method: str) -> BackwardRidgeDecoder | ForwardTRFDecoder | RegularizedCCADecoder:
    if method == "ridge":
        return BackwardRidgeDecoder()
    if method == "forward_trf":
        return ForwardTRFDecoder()
    if method == "cca":
        return RegularizedCCADecoder()
    raise ValueError(f"Unknown classical method '{method}'. Expected 'ridge', 'forward_trf', or 'cca'.")
