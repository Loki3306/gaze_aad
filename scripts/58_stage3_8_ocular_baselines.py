"""Phase C & E: Ocular-Only AAD Baselines (O0-O9) & Spatial Shortcut Controls.

Evaluates strictly causal and offline-compatibility ocular models on the exact
locked Stage 3.6 5-fold content-disjoint split (52 Train / 12 Inner-Val /
16 Calibration / 20 Outer-Test contents per fold) with zero data leakage.

Also runs Phase E spatial shortcut & physiological attribution controls:
  - Static spatial gaze (G1) vs dynamic/pupillometric (G2-G5)
  - Trial-demeaned gaze control (removes static spatial offset)
  - Signal-quality-only confound baseline (G6)
  - Alignment / window-shuffle negative control
  - Spatial task decomposition (4-class, Left vs Right hemisphere, Inner vs Outer)
  - Window-length sweep (5s, 10s, 15s, 30s)
  - Optional secondary 16-fold LOSO evaluation (--run-loso)
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
import hashlib
import inspect
import json
import logging
import os
from pathlib import Path
import sys
from typing import Any

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, RidgeClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC, SVC
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data.gaze_loader import load_gaze_trial
from src.data.hf_streaming import DEFAULT_REPO_ID, PINNED_REVISION, download_hf_file
from src.data.trial_loader import load_metadata_bundle
from src.preprocessing.gaze_features import (
    GAZE_FEATURE_GROUPS,
    GAZE_FEATURE_NAMES,
    extract_trial_gaze_features,
    select_feature_groups,
)
from src.preprocessing.gaze_preprocessing import (
    CAUSAL_GAZE_CHANNELS,
    OFFLINE_COMPAT_CHANNELS,
    TARGET_FS,
    _causal_zoh_channel,
    _window_slices,
    preprocess_gaze_causal,
    preprocess_gaze_offline_compat,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("stage3_8_ocular_baselines")

# Verified from metadata/audio_layout.json:
# spk 0 (1): -67.5 deg (Left=0, Outer=1)
# spk 1 (2): -22.5 deg (Left=0, Inner=0)
# spk 2 (3): +22.5 deg (Right=1, Inner=0)
# spk 3 (4): +67.5 deg (Right=1, Outer=1)
HEMI_OF_SPK = np.array([0, 0, 1, 1], dtype=np.int64)
ECC_OF_SPK = np.array([1, 0, 0, 1], dtype=np.int64)
SUBJECTS_16: tuple[str, ...] = tuple(f"S{i:02d}" for i in range(1, 17))
GAZE_CACHE_VERSION = "stage3_8_gaze_v3"
_CH_CAUSAL = {name: i for i, name in enumerate(CAUSAL_GAZE_CHANNELS)}
_FEAT_IDX = {name: i for i, name in enumerate(GAZE_FEATURE_NAMES)}
_L_PUPIL_FEAT_IDX = tuple(i for i, n in enumerate(GAZE_FEATURE_NAMES) if n.startswith("L_pupil_") and n != "L_pupil_valid_frac")
_R_PUPIL_FEAT_IDX = tuple(i for i, n in enumerate(GAZE_FEATURE_NAMES) if n.startswith("R_pupil_") and n != "R_pupil_valid_frac")
_LR_PUPIL_FEAT_IDX = tuple(i for i, n in enumerate(GAZE_FEATURE_NAMES) if n.startswith("LR_pupil_"))
_GAZE3D_FEAT_IDX = tuple(
    _FEAT_IDX[n]
    for n in (
        "g3x_mean", "g3y_mean", "g3z_mean",
        "az_deg_mean", "az_deg_std", "az_deg_abs_mean",
        "frac_left_az", "frac_outer_az",
    )
)


def _mask_missing_modality_features(X: np.ndarray) -> np.ndarray:
    """Mask missing-eye / missing-3D-gaze summary features to NaN before feature-group selection."""
    out = np.asarray(X, dtype=np.float32).copy()
    if len(out) == 0:
        return out
    no_lp = out[:, _FEAT_IDX["L_pupil_valid_frac"]] <= 0.0
    no_rp = out[:, _FEAT_IDX["R_pupil_valid_frac"]] <= 0.0
    no_lr = no_lp | no_rp
    no_g3 = out[:, _FEAT_IDX["gaze3d_valid_frac"]] <= 0.0

    if np.any(no_lp):
        out[np.ix_(no_lp, _L_PUPIL_FEAT_IDX)] = np.nan
    if np.any(no_rp):
        out[np.ix_(no_rp, _R_PUPIL_FEAT_IDX)] = np.nan
    if np.any(no_lr):
        out[np.ix_(no_lr, _LR_PUPIL_FEAT_IDX)] = np.nan
    if np.any(no_g3):
        out[np.ix_(no_g3, _GAZE3D_FEAT_IDX)] = np.nan
    return out


def _apply_per_window_causal_demeaning(seq_causal_w: np.ndarray) -> np.ndarray:
    """Per-window causal spatial demeaning with zero future lookahead.

    Subtracts each window's own valid mean and recenters valid gaze2d at 0.5
    and valid gaze3d (x, y) at 0.0 (with z=1.0), preserving 0.0 on invalid samples.
    """
    out = np.asarray(seq_causal_w, dtype=np.float32).copy()
    ix_x = _CH_CAUSAL["gaze2d_x"]
    ix_y = _CH_CAUSAL["gaze2d_y"]
    ix_v2 = _CH_CAUSAL["gaze2d_valid"]
    ix_3x = _CH_CAUSAL["gaze3d_x"]
    ix_3y = _CH_CAUSAL["gaze3d_y"]
    ix_3z = _CH_CAUSAL["gaze3d_z"]
    ix_v3 = _CH_CAUSAL["gaze3d_valid"]

    for w in range(len(out)):
        v2 = out[w, :, ix_v2] > 0.5
        if np.any(v2):
            mx = float(np.mean(out[w, v2, ix_x]))
            my = float(np.mean(out[w, v2, ix_y]))
            out[w, v2, ix_x] = out[w, v2, ix_x] - mx + 0.5
            out[w, v2, ix_y] = out[w, v2, ix_y] - my + 0.5
        out[w, ~v2, ix_x] = 0.0
        out[w, ~v2, ix_y] = 0.0

        v3 = out[w, :, ix_v3] > 0.5
        if np.any(v3):
            mx3 = float(np.mean(out[w, v3, ix_3x]))
            my3 = float(np.mean(out[w, v3, ix_3y]))
            out[w, v3, ix_3x] = out[w, v3, ix_3x] - mx3
            out[w, v3, ix_3y] = out[w, v3, ix_3y] - my3
            out[w, v3, ix_3z] = 1.0
        out[w, ~v3, ix_3x] = 0.0
        out[w, ~v3, ix_3y] = 0.0
        out[w, ~v3, ix_3z] = 0.0
    return out


def _cluster_bootstrap_ci(
    vals: np.ndarray,
    groups: np.ndarray,
    n_boot: int = 1000,
    seed: int = 42,
) -> tuple[float, float, float]:
    if len(vals) == 0:
        return 0.0, 0.0, 0.0
    ug = np.unique(groups)
    if len(ug) < 2:
        m = float(np.mean(vals))
        return m, m, m
    rng = np.random.default_rng(int(seed))
    gm = {g: np.where(groups == g)[0] for g in ug}
    gs = np.array([float(np.sum(vals[gm[g]])) for g in ug], dtype=np.float64)
    gc = np.array([float(len(gm[g])) for g in ug], dtype=np.float64)
    obs = float(np.sum(gs) / max(float(np.sum(gc)), 1.0))
    n_g = len(ug)
    idx = rng.integers(0, n_g, size=(int(n_boot), n_g))
    boots = np.sum(gs[idx], axis=1) / np.maximum(np.sum(gc[idx], axis=1), 1.0)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return obs, float(lo), float(hi)


def _softmax_np(logits: np.ndarray) -> np.ndarray:
    z = logits - np.max(logits, axis=1, keepdims=True)
    e = np.exp(z)
    return e / np.sum(e, axis=1, keepdims=True)


def _acc(y_true: np.ndarray, probs: np.ndarray, mask: np.ndarray | None = None) -> float:
    if mask is not None:
        y_true = y_true[mask]
        probs = probs[mask]
    if len(y_true) == 0:
        return 0.0
    return float(np.mean(np.argmax(probs, axis=1) == y_true))


def _hemi_acc(y_true: np.ndarray, probs: np.ndarray, mask: np.ndarray | None = None) -> float:
    if mask is not None:
        y_true = y_true[mask]
        probs = probs[mask]
    if len(y_true) == 0:
        return 0.0
    p_left = probs[:, 0] + probs[:, 1]
    p_right = probs[:, 2] + probs[:, 3]
    pred_h = (p_right > p_left).astype(np.int64)
    return float(np.mean(pred_h == HEMI_OF_SPK[y_true]))


def _ecc_acc(y_true: np.ndarray, probs: np.ndarray, mask: np.ndarray | None = None) -> float:
    if mask is not None:
        y_true = y_true[mask]
        probs = probs[mask]
    if len(y_true) == 0:
        return 0.0
    p_inner = probs[:, 1] + probs[:, 2]
    p_outer = probs[:, 0] + probs[:, 3]
    pred_e = (p_outer > p_inner).astype(np.int64)
    return float(np.mean(pred_e == ECC_OF_SPK[y_true]))


def _eval_30s_trial_agg(
    y_true: np.ndarray,
    probs: np.ndarray,
    trial_ids: np.ndarray,
    has_gaze: np.ndarray,
) -> dict[str, float]:
    log_p = np.log(np.clip(probs, 1e-12, 1.0))
    uniq_t = np.unique(trial_ids)
    preds_all, ys_all = [], []
    preds_val, ys_val = [], []
    for t in uniq_t:
        m = trial_ids == t
        agg = np.sum(log_p[m], axis=0)
        pred = int(np.argmax(agg))
        yt = int(y_true[m][0])
        preds_all.append(pred)
        ys_all.append(yt)
        if np.any(has_gaze[m]):
            preds_val.append(pred)
            ys_val.append(yt)
    return {
        "acc_30s_all": float(np.mean(np.array(preds_all) == np.array(ys_all))) if ys_all else 0.0,
        "acc_30s_valid": float(np.mean(np.array(preds_val) == np.array(ys_val))) if ys_val else 0.0,
        "n_trials_all": len(ys_all),
        "n_trials_valid": len(ys_val),
    }


def _make_median_imputer() -> SimpleImputer:
    sig = inspect.signature(SimpleImputer.__init__)
    if "keep_empty_features" in sig.parameters:
        return SimpleImputer(strategy="median", keep_empty_features=True)
    return SimpleImputer(strategy="median")


def _clf_logits(clf: Any, X_in: np.ndarray) -> np.ndarray:
    if hasattr(clf, "decision_function"):
        df = clf.decision_function(X_in)
        if df.ndim == 1:
            df = np.column_stack([-df, df])
        return np.asarray(df, dtype=np.float64)
    probs = np.clip(clf.predict_proba(X_in), 1e-7, 1.0)
    return np.log(probs).astype(np.float64)


def _fit_classical_oof(
    X: np.ndarray,
    y: np.ndarray,
    has_gaze: np.ndarray,
    folds: list[dict[str, Any]],
    model_kind: str = "logreg",
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, list[float], dict[str, np.ndarray]]:
    """Strictly zero-leakage 5-fold OOF fit for classical tabular models."""
    n = len(y)
    n_cls = int(np.max(y)) + 1
    oof_logits = np.zeros((n, n_cls), dtype=np.float64)
    oof_probs = np.full((n, n_cls), 1.0 / n_cls, dtype=np.float64)
    fold_accs: list[float] = []
    cal_logits_by_fold: dict[str, np.ndarray] = {}

    for fi, f in enumerate(folds):
        fnum = int(f.get("fold", fi))
        tr_idx = np.asarray(f["train_gidx"], dtype=np.int64)
        va_idx = np.asarray(f["inner_val_gidx"], dtype=np.int64)
        cal_idx = np.asarray(f.get("calibration_gidx", []), dtype=np.int64)
        te_idx = np.asarray(f["outer_test_gidx"], dtype=np.int64)

        tr_m = tr_idx[has_gaze[tr_idx]]
        va_m = va_idx[has_gaze[va_idx]]
        te_m = te_idx[has_gaze[te_idx]]
        cal_valid_pos = np.where(has_gaze[cal_idx])[0] if len(cal_idx) > 0 else np.zeros(0, dtype=np.int64)
        cal_logits_f = np.zeros((len(cal_idx), n_cls), dtype=np.float64)

        if len(tr_m) == 0 or len(np.unique(y[tr_m])) < 2:
            fold_accs.append(1.0 / n_cls)
            cal_logits_by_fold[f"f{fnum}"] = cal_logits_f
            continue

        imputer = _make_median_imputer()
        X_tr_imp = np.nan_to_num(imputer.fit_transform(X[tr_m]), nan=0.0, posinf=0.0, neginf=0.0)
        X_va_imp = np.nan_to_num(imputer.transform(X[va_m]), nan=0.0, posinf=0.0, neginf=0.0) if len(va_m) > 0 else np.zeros((0, X.shape[1]))
        X_te_imp = np.nan_to_num(imputer.transform(X[te_m]), nan=0.0, posinf=0.0, neginf=0.0) if len(te_m) > 0 else np.zeros((0, X.shape[1]))

        scaler = StandardScaler()
        X_tr = scaler.fit_transform(X_tr_imp)
        X_va = scaler.transform(X_va_imp) if len(va_m) > 0 else np.zeros((0, X.shape[1]))
        X_te = scaler.transform(X_te_imp) if len(te_m) > 0 else np.zeros((0, X.shape[1]))

        best_clf = None
        best_va_acc = -1.0

        if model_kind == "logreg":
            for c_val in (0.01, 0.1, 1.0, 10.0):
                clf = LogisticRegression(C=c_val, max_iter=1000, random_state=seed)
                clf.fit(X_tr, y[tr_m])
                va_acc = float(np.mean(clf.predict(X_va) == y[va_m])) if len(va_m) > 0 else 0.0
                if va_acc > best_va_acc:
                    best_va_acc = va_acc
                    best_clf = clf
        elif model_kind == "ridge":
            for alpha in (0.1, 1.0, 10.0, 100.0):
                clf = RidgeClassifier(alpha=alpha, random_state=seed)
                clf.fit(X_tr, y[tr_m])
                va_acc = float(np.mean(clf.predict(X_va) == y[va_m])) if len(va_m) > 0 else 0.0
                if va_acc > best_va_acc:
                    best_va_acc = va_acc
                    best_clf = clf
        elif model_kind == "linear_svm":
            for c_val in (0.01, 0.1, 1.0, 10.0):
                clf = LinearSVC(C=c_val, max_iter=2000, random_state=seed)
                clf.fit(X_tr, y[tr_m])
                va_acc = float(np.mean(clf.predict(X_va) == y[va_m])) if len(va_m) > 0 else 0.0
                if va_acc > best_va_acc:
                    best_va_acc = va_acc
                    best_clf = clf
        elif model_kind == "rbf_svm":
            for c_val in (0.1, 1.0, 10.0):
                clf = SVC(C=c_val, kernel="rbf", probability=False, random_state=seed)
                clf.fit(X_tr, y[tr_m])
                va_acc = float(np.mean(clf.predict(X_va) == y[va_m])) if len(va_m) > 0 else 0.0
                if va_acc > best_va_acc:
                    best_va_acc = va_acc
                    best_clf = clf
        elif model_kind == "hgb":
            for md in (3, 5):
                clf = HistGradientBoostingClassifier(max_depth=md, max_iter=100, random_state=seed)
                clf.fit(X_tr, y[tr_m])
                va_acc = float(np.mean(clf.predict(X_va) == y[va_m])) if len(va_m) > 0 else 0.0
                if va_acc > best_va_acc:
                    best_va_acc = va_acc
                    best_clf = clf
        else:
            raise ValueError(f"Unknown model_kind: {model_kind}")

        if len(cal_valid_pos) > 0 and best_clf is not None:
            cal_m = cal_idx[cal_valid_pos]
            X_cal_imp = np.nan_to_num(imputer.transform(X[cal_m]), nan=0.0, posinf=0.0, neginf=0.0)
            X_cal = scaler.transform(X_cal_imp)
            cal_logits_f[cal_valid_pos] = _clf_logits(best_clf, X_cal)
        cal_logits_by_fold[f"f{fnum}"] = cal_logits_f

        if len(te_m) > 0:
            logits_te = _clf_logits(best_clf, X_te)
            oof_logits[te_m] = logits_te
            oof_probs[te_m] = _softmax_np(logits_te)
            fold_accs.append(float(np.mean(np.argmax(oof_probs[te_m], axis=1) == y[te_m])))
        else:
            fold_accs.append(0.0)

    return oof_logits, oof_probs, fold_accs, cal_logits_by_fold


class CausalGazeTCN(nn.Module):
    """Lightweight 1D temporal conv net for 64 Hz ocular sequences."""

    def __init__(self, in_ch: int, n_classes: int = 4, hidden: int = 32, causal: bool = True) -> None:
        super().__init__()
        self.causal = causal
        self.proj = nn.Conv1d(in_ch, hidden, kernel_size=1)
        self.convs = nn.ModuleList()
        self.norms = nn.ModuleList()
        for d in (1, 2, 4, 8):
            pad = 2 * d if causal else d
            self.convs.append(nn.Conv1d(hidden, hidden, kernel_size=3, dilation=d, padding=pad))
            self.norms.append(nn.GroupNorm(4, hidden))
        self.head = nn.Linear(hidden * 2, n_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, C) -> (B, C, T)
        h = self.proj(x.transpose(1, 2))
        t_len = h.shape[-1]
        for conv, norm in zip(self.convs, self.norms):
            y = conv(h)
            if self.causal:
                y = y[:, :, :t_len]
            h = h + F.gelu(norm(y))
        pooled = torch.cat([h.mean(dim=-1), h.std(dim=-1, unbiased=False)], dim=-1)
        return self.head(pooled)


def _compute_tcn_norm_stats(tr_seq: np.ndarray) -> tuple[np.ndarray, np.ndarray, bool]:
    """Compute channel-wise normalization stats on train split, branched on 16-ch vs 6-ch."""
    n_ch = tr_seq.shape[2]
    is_causal_16 = (n_ch == len(CAUSAL_GAZE_CHANNELS))
    if not is_causal_16:
        mu = np.mean(tr_seq, axis=(0, 1), keepdims=True)
        sd = np.std(tr_seq, axis=(0, 1), keepdims=True)
        sd = np.where(sd > 1e-6, sd, 1.0)
        return mu.astype(np.float32), sd.astype(np.float32), False

    mu = np.zeros((1, 1, n_ch), dtype=np.float32)
    sd = np.ones((1, 1, n_ch), dtype=np.float32)
    mask_specs: dict[int, str] = {
        0: "gaze2d_valid",
        1: "gaze2d_valid",
        2: "gaze3d_valid",
        3: "gaze3d_valid",
        4: "gaze3d_valid",
        5: "L_pupil_valid",
        6: "R_pupil_valid",
    }
    for c in range(n_ch):
        if c in mask_specs:
            v = tr_seq[:, :, _CH_CAUSAL[mask_specs[c]]] > 0.5
            if np.any(v):
                vals = tr_seq[:, :, c][v]
                m = float(np.mean(vals))
                s = float(np.std(vals))
                mu[0, 0, c] = m
                sd[0, 0, c] = s if s > 1e-6 else 1.0
        else:
            vals = tr_seq[:, :, c]
            m = float(np.mean(vals))
            s = float(np.std(vals))
            mu[0, 0, c] = m
            sd[0, 0, c] = s if s > 1e-6 else 1.0
    return mu, sd, True


def _apply_tcn_norm(arr: np.ndarray, mu: np.ndarray, sd: np.ndarray, is_causal_16: bool) -> np.ndarray:
    out = ((arr - mu) / sd).astype(np.float32)
    if is_causal_16:
        v2 = arr[:, :, _CH_CAUSAL["gaze2d_valid"]] > 0.5
        v3 = arr[:, :, _CH_CAUSAL["gaze3d_valid"]] > 0.5
        vl = arr[:, :, _CH_CAUSAL["L_pupil_valid"]] > 0.5
        vr = arr[:, :, _CH_CAUSAL["R_pupil_valid"]] > 0.5
        out[~v2, 0] = 0.0
        out[~v2, 1] = 0.0
        out[~v3, 2] = 0.0
        out[~v3, 3] = 0.0
        out[~v3, 4] = 0.0
        out[~vl, 5] = 0.0
        out[~vr, 6] = 0.0
    return out


def _fit_tcn_oof(
    seq: np.ndarray,
    y: np.ndarray,
    has_gaze: np.ndarray,
    folds: list[dict[str, Any]],
    *,
    causal: bool = True,
    epochs: int = 12,
    batch_size: int = 128,
    lr: float = 1e-3,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, list[float], dict[str, np.ndarray]]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    n = len(y)
    n_cls = int(np.max(y)) + 1
    oof_logits = np.zeros((n, n_cls), dtype=np.float64)
    oof_probs = np.full((n, n_cls), 1.0 / n_cls, dtype=np.float64)
    fold_accs: list[float] = []
    cal_logits_by_fold: dict[str, np.ndarray] = {}

    def _predict_batched(model: nn.Module, x_tensor: torch.Tensor) -> np.ndarray:
        model.eval()
        out_chunks: list[np.ndarray] = []
        with torch.no_grad():
            for i0 in range(0, len(x_tensor), batch_size):
                xb = x_tensor[i0:i0 + batch_size].to(device)
                out_chunks.append(model(xb).cpu().numpy().astype(np.float64))
        return np.concatenate(out_chunks, axis=0) if out_chunks else np.zeros((0, n_cls), dtype=np.float64)

    for fi, f in enumerate(folds):
        fnum = int(f.get("fold", fi))
        tr_idx = np.asarray(f["train_gidx"], dtype=np.int64)
        va_idx = np.asarray(f["inner_val_gidx"], dtype=np.int64)
        cal_idx = np.asarray(f.get("calibration_gidx", []), dtype=np.int64)
        te_idx = np.asarray(f["outer_test_gidx"], dtype=np.int64)

        tr_m = tr_idx[has_gaze[tr_idx]]
        va_m = va_idx[has_gaze[va_idx]]
        te_m = te_idx[has_gaze[te_idx]]
        cal_valid_pos = np.where(has_gaze[cal_idx])[0] if len(cal_idx) > 0 else np.zeros(0, dtype=np.int64)
        cal_logits_f = np.zeros((len(cal_idx), n_cls), dtype=np.float64)

        if len(tr_m) == 0:
            fold_accs.append(1.0 / n_cls)
            cal_logits_by_fold[f"f{fnum}"] = cal_logits_f
            continue

        # Fit channel-wise normalization strictly on train_gidx (no outer-test leakage)
        tr_seq = seq[tr_m]
        mu, sd, is_causal_12 = _compute_tcn_norm_stats(tr_seq)

        x_tr = torch.from_numpy(_apply_tcn_norm(tr_seq, mu, sd, is_causal_12))
        y_tr = torch.from_numpy(y[tr_m].astype(np.int64))
        x_va = torch.from_numpy(_apply_tcn_norm(seq[va_m], mu, sd, is_causal_12)) if len(va_m) > 0 else None
        x_te = torch.from_numpy(_apply_tcn_norm(seq[te_m], mu, sd, is_causal_12)) if len(te_m) > 0 else None

        model = CausalGazeTCN(seq.shape[2], n_classes=n_cls, causal=causal).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
        dl = DataLoader(TensorDataset(x_tr, y_tr), batch_size=batch_size, shuffle=True)

        best_state = None
        best_va = -1.0
        for _ in range(epochs):
            model.train()
            for xb, yb in dl:
                xb, yb = xb.to(device), yb.to(device)
                opt.zero_grad(set_to_none=True)
                loss = F.cross_entropy(model(xb), yb)
                loss.backward()
                opt.step()

            if x_va is not None and len(va_m) > 0:
                va_logits = _predict_batched(model, x_va)
                va_acc = float(np.mean(np.argmax(va_logits, axis=1) == y[va_m]))
                if va_acc >= best_va:
                    best_va = va_acc
                    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        if best_state is not None:
            model.load_state_dict(best_state)

        if len(cal_valid_pos) > 0:
            cal_m = cal_idx[cal_valid_pos]
            x_cal = torch.from_numpy(_apply_tcn_norm(seq[cal_m], mu, sd, is_causal_12))
            cal_logits_f[cal_valid_pos] = _predict_batched(model, x_cal)
        cal_logits_by_fold[f"f{fnum}"] = cal_logits_f

        if x_te is not None and len(te_m) > 0:
            te_logits = _predict_batched(model, x_te)
            oof_logits[te_m] = te_logits
            oof_probs[te_m] = _softmax_np(te_logits)
            fold_accs.append(float(np.mean(np.argmax(oof_probs[te_m], axis=1) == y[te_m])))
        else:
            fold_accs.append(0.0)

    return oof_logits, oof_probs, fold_accs, cal_logits_by_fold


def _build_synthetic_gaze_dataset(n_subjects: int = 4, n_contents: int = 20, seed: int = 3802) -> dict[str, Any]:
    """Build synthetic 5-window dataset with realistic 52/12/16/20-style 5-fold split."""
    rng = np.random.default_rng(seed)
    n_win_per_trial = 5
    n_total = n_subjects * n_contents * n_win_per_trial
    win_n = int(round(10.0 * TARGET_FS))

    y_all = np.zeros(n_total, dtype=np.int64)
    subjects = np.zeros(n_total, dtype=np.int64)
    trial_ids = np.zeros(n_total, dtype=np.int64)
    win_pos = np.zeros(n_total, dtype=np.int64)
    content_tid = np.empty(n_total, dtype=object)
    has_gaze = np.ones(n_total, dtype=bool)

    seq_causal = np.zeros((n_total, win_n, len(CAUSAL_GAZE_CHANNELS)), dtype=np.float32)
    seq_offline = np.zeros((n_total, win_n, len(OFFLINE_COMPAT_CHANNELS)), dtype=np.float32)
    feats = np.zeros((n_total, len(GAZE_FEATURE_NAMES)), dtype=np.float32)
    feats_demeaned = np.zeros((n_total, len(GAZE_FEATURE_NAMES)), dtype=np.float32)

    spk_az = np.array([-0.3, -0.1, 0.1, 0.3])
    t_ax = np.arange(win_n) / TARGET_FS

    idx = 0
    for s in range(1, n_subjects + 1):
        for c in range(n_contents):
            tid = f"eval_{c + 1:03d}"
            y_spk = (c + s) % 4
            bias = spk_az[y_spk]
            trial_idx = (s - 1) * n_contents + c
            # Synthesize a full 30s gaze trial
            t_raw = np.arange(-0.5, 30.1, 0.02)
            gx = 0.5 + bias + 0.03 * np.sin(0.8 * t_raw + c) + rng.normal(0, 0.01, len(t_raw))
            gy = 0.5 + 0.02 * np.cos(0.5 * t_raw) + rng.normal(0, 0.01, len(t_raw))
            g_trial = {
                "has_gaze": True,
                "t": t_raw,
                "t_rel": t_raw,
                "gaze2d": np.column_stack([gx, gy]),
                "gaze3d": np.column_stack([gx - 0.5, gy - 0.5, np.ones(len(t_raw))]),
                "L_pupil": 3.5 + 0.1 * np.sin(0.3 * t_raw) + rng.normal(0, 0.01, len(t_raw)),
                "R_pupil": 3.52 + 0.1 * np.sin(0.3 * t_raw) + rng.normal(0, 0.01, len(t_raw)),
            }
            c_out = preprocess_gaze_causal(g_trial)
            o_out = preprocess_gaze_offline_compat(g_trial)
            f_trial = extract_trial_gaze_features(c_out["seq_w"])

            # Per-window causal demeaned control (no future lookahead)
            c_dem_seq = _apply_per_window_causal_demeaning(c_out["seq_w"])
            f_dem = extract_trial_gaze_features(c_dem_seq)

            for w in range(n_win_per_trial):
                y_all[idx] = y_spk
                subjects[idx] = s
                trial_ids[idx] = trial_idx
                win_pos[idx] = w
                content_tid[idx] = tid
                seq_causal[idx] = c_out["seq_w"][w]
                seq_offline[idx] = o_out["seq_w"][w]
                feats[idx] = f_trial[w]
                feats_demeaned[idx] = f_dem[w]
                idx += 1

    # Build 5-fold content-disjoint split
    all_c = np.array([f"eval_{c + 1:03d}" for c in range(n_contents)])
    folds = []
    fold_size = max(1, n_contents // 5)
    for k in range(5):
        te_c = set(all_c[k * fold_size:(k + 1) * fold_size])
        rem = [x for x in all_c if x not in te_c]
        va_c = set(rem[:max(1, len(rem) // 5)])
        cal_c = set(rem[max(1, len(rem) // 5):max(2, 2 * len(rem) // 5)])
        tr_c = set(rem) - va_c - cal_c
        folds.append({
            "fold": k,
            "train_gidx": np.where(np.isin(content_tid, list(tr_c)))[0].tolist(),
            "inner_val_gidx": np.where(np.isin(content_tid, list(va_c)))[0].tolist(),
            "calibration_gidx": np.where(np.isin(content_tid, list(cal_c)))[0].tolist(),
            "outer_test_gidx": np.where(np.isin(content_tid, list(te_c)))[0].tolist(),
        })

    return {
        "y_all": y_all,
        "subjects": subjects,
        "trial_ids": trial_ids,
        "win_pos": win_pos,
        "content_tid": content_tid,
        "has_gaze": has_gaze,
        "seq_causal": seq_causal,
        "seq_offline": seq_offline,
        "features": feats,
        "features_demeaned": feats_demeaned,
        "folds": folds,
    }


def _prefetch_hf_gaze_trials(
    subjects: np.ndarray,
    content_tid: np.ndarray,
    *,
    repo_id: str,
    cache_dir: Path | None,
    num_workers: int,
) -> None:
    """Concurrently prefetch HF timing JSONs and gaze Parquets before trial preprocessing."""
    rel_paths: list[str] = []
    for t_idx in range(0, len(subjects), 5):
        sid = f"S{int(subjects[t_idx]):02d}"
        tid = str(content_tid[t_idx])
        rel_paths.append(f"media/timing/subject={sid}/trial={tid}.json")
        rel_paths.append(f"data/gaze/subject={sid}/trial={tid}.parquet")

    workers = max(1, int(num_workers))
    logger.info("Prefetching %d HF gaze/timing files with num_workers=%d...", len(rel_paths), workers)

    def _fetch(rp: str) -> bool:
        try:
            download_hf_file(rp, repo_id=repo_id, cache_dir=cache_dir, revision=PINNED_REVISION)
            return True
        except Exception:
            return False

    ok = 0
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(_fetch, rp) for rp in rel_paths]
        for fut in as_completed(futures):
            if fut.result():
                ok += 1
    logger.info("HF prefetch complete: %d/%d files cached.", ok, len(rel_paths))


def _extract_channel_gaps_w(
    gaze_trial: dict[str, Any],
    *,
    target_fs: float = TARGET_FS,
    trial_sec: float = 30.0,
    window_sec: float = 10.0,
    hop_sec: float = 5.0,
    warmup_sec: float = 0.5,
    max_hold_sec: float = 0.5,
) -> dict[str, np.ndarray]:
    """Compute per-channel causal ZOH staleness (`gap_sec`) arrays shaped `(n_win, win_n)` float32."""
    n_out = int(round(trial_sec * target_fs))
    slices = _window_slices(n_out, fs=target_fs, window_sec=window_sec, hop_sec=hop_sec)
    n_win = len(slices)
    win_n = int(round(window_sec * target_fs))
    zeros = {
        k: np.full((n_win, win_n), 5.0, dtype=np.float32)
        for k in ("gaze2d_gap_sec", "gaze3d_gap_sec", "L_pupil_gap_sec", "R_pupil_gap_sec")
    }
    if not gaze_trial.get("has_gaze", False):
        return zeros

    t_rel = np.asarray(gaze_trial["t_rel"], dtype=np.float64)
    m_pos = np.isfinite(t_rel) & (t_rel >= -float(warmup_sec)) & (t_rel <= float(trial_sec))
    if int(np.sum(m_pos)) < 4:
        return zeros

    ts = t_rel[m_pos]
    g2 = np.asarray(gaze_trial["gaze2d"][m_pos], dtype=np.float64)
    g3 = np.asarray(gaze_trial["gaze3d"][m_pos], dtype=np.float64)
    lp = np.asarray(gaze_trial["L_pupil"][m_pos], dtype=np.float64)
    rp = np.asarray(gaze_trial["R_pupil"][m_pos], dtype=np.float64)

    n_warm = int(round(float(warmup_sec) * target_fs))
    t_grid_full = (np.arange(n_warm + n_out, dtype=np.float64) - n_warm) / float(target_fs)

    _, _, gx_gap = _causal_zoh_channel(ts, g2[:, 0], t_grid_full, max_hold_sec=max_hold_sec)
    _, _, gy_gap = _causal_zoh_channel(ts, g2[:, 1], t_grid_full, max_hold_sec=max_hold_sec)
    _, _, x3_gap = _causal_zoh_channel(ts, g3[:, 0], t_grid_full, max_hold_sec=max_hold_sec)
    _, _, y3_gap = _causal_zoh_channel(ts, g3[:, 1], t_grid_full, max_hold_sec=max_hold_sec)
    _, _, z3_gap = _causal_zoh_channel(ts, g3[:, 2], t_grid_full, max_hold_sec=max_hold_sec)
    _, _, lp_gap = _causal_zoh_channel(ts, lp, t_grid_full, max_hold_sec=max_hold_sec)
    _, _, rp_gap = _causal_zoh_channel(ts, rp, t_grid_full, max_hold_sec=max_hold_sec)

    raw_gaps = {
        "gaze2d_gap_sec": np.clip(np.maximum(gx_gap, gy_gap), 0.0, 5.0)[n_warm:].astype(np.float32),
        "gaze3d_gap_sec": np.clip(np.maximum(np.maximum(x3_gap, y3_gap), z3_gap), 0.0, 5.0)[n_warm:].astype(np.float32),
        "L_pupil_gap_sec": np.clip(lp_gap, 0.0, 5.0)[n_warm:].astype(np.float32),
        "R_pupil_gap_sec": np.clip(rp_gap, 0.0, 5.0)[n_warm:].astype(np.float32),
    }
    return {
        k: (np.stack([arr[s:e] for s, e in slices], axis=0) if n_win > 0 else np.zeros((0, win_n), dtype=np.float32))
        for k, arr in raw_gaps.items()
    }


def _scalar_str(val: Any) -> str:
    return str(val.item() if hasattr(val, "item") else val)


def _scalar_int(val: Any) -> int:
    return int(val.item() if hasattr(val, "item") else val)


def _load_or_build_real_gaze_dataset(
    split_manifest_path: Path,
    oof_npz_path: Path | None,
    cache_npz_path: Path | None,
    *,
    local_root: Path | None = None,
    repo_id: str = DEFAULT_REPO_ID,
    cache_dir: Path | None = None,
    num_workers: int = 8,
    rebuild_cache: bool = False,
) -> dict[str, Any]:
    manifest = json.loads(split_manifest_path.read_text(encoding="utf-8"))
    folds = manifest["folds"]

    if oof_npz_path is not None and oof_npz_path.exists():
        with np.load(oof_npz_path, allow_pickle=False) as oof:
            y_all = oof["y_all"].astype(np.int64)
            subjects = oof["subjects"].astype(np.int64)
            trial_ids = oof["trial_ids"].astype(np.int64)
            content_tid = oof["content_tid"]
            win_pos = oof["win_pos"].astype(np.int64)
    else:
        meta = load_metadata_bundle(repo_id=repo_id, cache_dir=cache_dir)
        tdf = meta["trials"]
        main_df = tdf[tdf["kind"] == "main"].sort_values("trial_id")
        spk_map = {str(r["trial_id"]): int(r["attended_speaker"]) - 1 for _, r in main_df.iterrows()}
        tids_sorted = sorted(spk_map.keys())
        n_total = 16 * len(tids_sorted) * 5
        y_all = np.zeros(n_total, dtype=np.int64)
        subjects = np.zeros(n_total, dtype=np.int64)
        trial_ids = np.zeros(n_total, dtype=np.int64)
        win_pos = np.zeros(n_total, dtype=np.int64)
        content_tid = np.empty(n_total, dtype=object)
        idx = 0
        for s in range(1, 17):
            for c_idx, tid in enumerate(tids_sorted):
                for w in range(5):
                    y_all[idx] = spk_map[tid]
                    subjects[idx] = s
                    trial_ids[idx] = (s - 1) * len(tids_sorted) + c_idx
                    win_pos[idx] = w
                    content_tid[idx] = tid
                    idx += 1

    n_total = len(y_all)
    expected_params_json = json.dumps(
        {
            "target_fs": float(TARGET_FS),
            "trial_sec": 30.0,
            "window_sec": 10.0,
            "hop_sec": 5.0,
            "warmup_sec": 0.5,
            "lp_hz": 10.0,
            "max_hold_sec": 0.5,
            "causal_demeaning": "per_window_recentered_0.5_0.0",
        },
        sort_keys=True,
    )
    expected_causal_channels_json = json.dumps(list(CAUSAL_GAZE_CHANNELS))
    expected_feature_names_json = json.dumps(list(GAZE_FEATURE_NAMES))
    expected_content_tid_sha256 = hashlib.sha256("\n".join(str(x) for x in content_tid).encode("utf-8")).hexdigest()
    expected_y_all_sha256 = hashlib.sha256(np.asarray(y_all, dtype=np.int64).tobytes()).hexdigest()

    if cache_npz_path is not None and cache_npz_path.exists() and not rebuild_cache:
        try:
            with np.load(cache_npz_path, allow_pickle=True) as z:
                req_meta = (
                    "cache_version",
                    "pinned_revision",
                    "params_json",
                    "causal_channels_json",
                    "feature_names_json",
                    "n_windows",
                    "content_tid_sha256",
                    "y_all_sha256",
                )
                req_data = (
                    "seq_causal",
                    "seq_offline",
                    "features",
                    "features_demeaned",
                    "has_gaze",
                    "gaze2d_gap_sec",
                    "gaze3d_gap_sec",
                    "L_pupil_gap_sec",
                    "R_pupil_gap_sec",
                )
                if all(k in z.files for k in req_meta + req_data):
                    prov_ok = (
                        _scalar_str(z["cache_version"]) == GAZE_CACHE_VERSION
                        and _scalar_str(z["pinned_revision"]) == PINNED_REVISION
                        and _scalar_str(z["params_json"]) == expected_params_json
                        and _scalar_str(z["causal_channels_json"]) == expected_causal_channels_json
                        and _scalar_str(z["feature_names_json"]) == expected_feature_names_json
                        and _scalar_int(z["n_windows"]) == n_total
                        and _scalar_str(z["content_tid_sha256"]) == expected_content_tid_sha256
                        and _scalar_str(z["y_all_sha256"]) == expected_y_all_sha256
                        and len(z["seq_causal"]) == n_total
                        and len(z["has_gaze"]) == n_total
                    )
                    if prov_ok:
                        logger.info("Loading validated Stage 3.8 gaze cache (%s) from %s", GAZE_CACHE_VERSION, cache_npz_path)
                        return {**{k: z[k] for k in z.files}, "folds": folds}
            logger.warning("Gaze cache %s failed provenance validation; rebuilding...", cache_npz_path)
        except Exception as exc:
            logger.warning("Failed to load gaze cache %s (%s); rebuilding...", cache_npz_path, exc)

    if local_root is None and int(num_workers) > 1:
        _prefetch_hf_gaze_trials(
            subjects,
            content_tid,
            repo_id=repo_id,
            cache_dir=cache_dir,
            num_workers=num_workers,
        )

    win_n = int(round(10.0 * TARGET_FS))
    seq_causal = np.zeros((n_total, win_n, len(CAUSAL_GAZE_CHANNELS)), dtype=np.float32)
    seq_offline = np.zeros((n_total, win_n, len(OFFLINE_COMPAT_CHANNELS)), dtype=np.float32)
    feats = np.zeros((n_total, len(GAZE_FEATURE_NAMES)), dtype=np.float32)
    feats_demeaned = np.zeros((n_total, len(GAZE_FEATURE_NAMES)), dtype=np.float32)
    has_gaze = np.zeros(n_total, dtype=bool)
    gaze2d_gap_sec = np.full((n_total, win_n), 5.0, dtype=np.float32)
    gaze3d_gap_sec = np.full((n_total, win_n), 5.0, dtype=np.float32)
    l_pupil_gap_sec = np.full((n_total, win_n), 5.0, dtype=np.float32)
    r_pupil_gap_sec = np.full((n_total, win_n), 5.0, dtype=np.float32)

    for t_idx in range(0, n_total, 5):
        sid = f"S{int(subjects[t_idx]):02d}"
        tid = str(content_tid[t_idx])
        g = load_gaze_trial(
            sid,
            tid,
            local_root=local_root,
            repo_id=repo_id,
            cache_dir=cache_dir,
            revision=PINNED_REVISION,
        )
        if not g["has_gaze"]:
            continue

        c_out = preprocess_gaze_causal(g)
        o_out = preprocess_gaze_offline_compat(g)
        gaps_w = _extract_channel_gaps_w(g)
        f_trial = extract_trial_gaze_features(c_out["seq_w"])

        # Per-window causal demeaned control (no future lookahead)
        c_dem_seq = _apply_per_window_causal_demeaning(c_out["seq_w"])
        f_dem = extract_trial_gaze_features(c_dem_seq)

        sl = slice(t_idx, t_idx + 5)
        seq_causal[sl] = c_out["seq_w"]
        seq_offline[sl] = o_out["seq_w"]
        feats[sl] = f_trial
        feats_demeaned[sl] = f_dem
        has_gaze[sl] = c_out["has_gaze_w"]
        gaze2d_gap_sec[sl] = gaps_w["gaze2d_gap_sec"]
        gaze3d_gap_sec[sl] = gaps_w["gaze3d_gap_sec"]
        l_pupil_gap_sec[sl] = gaps_w["L_pupil_gap_sec"]
        r_pupil_gap_sec[sl] = gaps_w["R_pupil_gap_sec"]

    if cache_npz_path is not None:
        cache_npz_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = cache_npz_path.with_name(cache_npz_path.stem + ".tmp.npz")
        np.savez_compressed(
            tmp_path,
            cache_version=np.array(GAZE_CACHE_VERSION),
            pinned_revision=np.array(PINNED_REVISION),
            params_json=np.array(expected_params_json),
            causal_channels_json=np.array(expected_causal_channels_json),
            feature_names_json=np.array(expected_feature_names_json),
            n_windows=np.array(n_total, dtype=np.int64),
            content_tid_sha256=np.array(expected_content_tid_sha256),
            y_all_sha256=np.array(expected_y_all_sha256),
            y_all=y_all,
            subjects=subjects,
            trial_ids=trial_ids,
            win_pos=win_pos,
            content_tid=content_tid.astype(str),
            has_gaze=has_gaze,
            seq_causal=seq_causal,
            seq_offline=seq_offline,
            features=feats,
            features_demeaned=feats_demeaned,
            gaze2d_gap_sec=gaze2d_gap_sec,
            gaze3d_gap_sec=gaze3d_gap_sec,
            L_pupil_gap_sec=l_pupil_gap_sec,
            R_pupil_gap_sec=r_pupil_gap_sec,
        )
        os.replace(tmp_path, cache_npz_path)
        logger.info("Saved validated gaze cache (%s) atomically to %s", GAZE_CACHE_VERSION, cache_npz_path)

    return {
        "y_all": y_all,
        "subjects": subjects,
        "trial_ids": trial_ids,
        "win_pos": win_pos,
        "content_tid": content_tid,
        "has_gaze": has_gaze,
        "seq_causal": seq_causal,
        "seq_offline": seq_offline,
        "features": feats,
        "features_demeaned": feats_demeaned,
        "gaze2d_gap_sec": gaze2d_gap_sec,
        "gaze3d_gap_sec": gaze3d_gap_sec,
        "L_pupil_gap_sec": l_pupil_gap_sec,
        "R_pupil_gap_sec": r_pupil_gap_sec,
        "folds": folds,
    }


def _summarize_model(
    name: str,
    y_all: np.ndarray,
    probs: np.ndarray,
    trial_ids: np.ndarray,
    has_gaze: np.ndarray,
    fold_accs: list[float],
    content_tid: np.ndarray | None = None,
    subjects: np.ndarray | None = None,
) -> dict[str, Any]:
    t30 = _eval_30s_trial_agg(y_all, probs, trial_ids, has_gaze)
    ok_v = (np.argmax(probs[has_gaze], axis=1) == y_all[has_gaze]).astype(np.float64) if np.any(has_gaze) else np.zeros(0, dtype=np.float64)
    if content_tid is not None and np.any(has_gaze):
        _, lo_c, hi_c = _cluster_bootstrap_ci(ok_v, content_tid[has_gaze], n_boot=1000, seed=42)
    else:
        acc_v = float(np.mean(ok_v)) if len(ok_v) > 0 else 0.0
        lo_c, hi_c = acc_v, acc_v
    if subjects is not None and np.any(has_gaze):
        _, lo_s, hi_s = _cluster_bootstrap_ci(ok_v, subjects[has_gaze], n_boot=1000, seed=43)
    else:
        acc_v = float(np.mean(ok_v)) if len(ok_v) > 0 else 0.0
        lo_s, hi_s = acc_v, acc_v

    return {
        "model": name,
        "acc_10s_valid": _acc(y_all, probs, has_gaze),
        "ci95_content": [round(lo_c, 4), round(hi_c, 4)],
        "ci95_subject": [round(lo_s, 4), round(hi_s, 4)],
        "acc_10s_all": _acc(y_all, probs, None),
        "hemi_acc_valid": _hemi_acc(y_all, probs, has_gaze),
        "ecc_acc_valid": _ecc_acc(y_all, probs, has_gaze),
        "fold_accs": [round(float(x), 4) for x in fold_accs],
        "fold_std": float(np.std(fold_accs)) if fold_accs else 0.0,
        **t30,
    }


def _split_cov_stats(
    idx: np.ndarray,
    has_gaze: np.ndarray,
    X_raw: np.ndarray,
) -> dict[str, Any]:
    if len(idx) == 0:
        return {
            "n_total": 0,
            "n_has_gaze": 0,
            "mean_valid_frac": 0.0,
            "mean_L_pupil_valid": 0.0,
            "mean_R_pupil_valid": 0.0,
        }
    return {
        "n_total": int(len(idx)),
        "n_has_gaze": int(np.sum(has_gaze[idx])),
        "mean_valid_frac": float(np.mean(X_raw[idx, _FEAT_IDX["gaze2d_valid_frac"]])),
        "mean_L_pupil_valid": float(np.mean(X_raw[idx, _FEAT_IDX["L_pupil_valid_frac"]])),
        "mean_R_pupil_valid": float(np.mean(X_raw[idx, _FEAT_IDX["R_pupil_valid_frac"]])),
    }


def run_ocular_baselines(
    data: dict[str, Any],
    out_dir: Path,
    *,
    tcn_epochs: int = 12,
    seed: int = 42,
    run_loso: bool = False,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    y_all = np.asarray(data["y_all"], dtype=np.int64)
    subjects = np.asarray(data["subjects"], dtype=np.int64)
    trial_ids = np.asarray(data["trial_ids"], dtype=np.int64)
    content_tid = np.asarray(data.get("content_tid", trial_ids))
    has_gaze = np.asarray(data["has_gaze"], dtype=bool)
    folds = data["folds"]
    X_all_raw = np.asarray(data["features"], dtype=np.float32)
    X_dem_raw = np.asarray(data["features_demeaned"], dtype=np.float32)
    X_all = _mask_missing_modality_features(X_all_raw)
    X_dem = _mask_missing_modality_features(X_dem_raw)

    results: list[dict[str, Any]] = []
    saved_oof: dict[str, np.ndarray] = {
        "y_all": y_all,
        "subjects": subjects,
        "trial_ids": trial_ids,
        "has_gaze": has_gaze,
    }
    for fi, f in enumerate(folds):
        fnum = int(f.get("fold", fi))
        saved_oof[f"cal_gidx_f{fnum}"] = np.asarray(f.get("calibration_gidx", []), dtype=np.int64)

    split_coverage_by_fold = []
    for fi, f in enumerate(folds):
        fnum = int(f.get("fold", fi))
        split_coverage_by_fold.append({
            "fold": fnum,
            "train": _split_cov_stats(np.asarray(f["train_gidx"], dtype=np.int64), has_gaze, X_all_raw),
            "inner_val": _split_cov_stats(np.asarray(f["inner_val_gidx"], dtype=np.int64), has_gaze, X_all_raw),
            "calibration": _split_cov_stats(np.asarray(f.get("calibration_gidx", []), dtype=np.int64), has_gaze, X_all_raw),
            "outer_test": _split_cov_stats(np.asarray(f["outer_test_gidx"], dtype=np.int64), has_gaze, X_all_raw),
        })

    # O0: Chance / Train-prior baseline (consistent has_gaze train & outer_test filtering)
    probs_o0 = np.full((len(y_all), 4), 0.25, dtype=np.float64)
    f0 = []
    for f in folds:
        tr = np.asarray(f["train_gidx"], dtype=np.int64)
        te = np.asarray(f["outer_test_gidx"], dtype=np.int64)
        tr_m = tr[has_gaze[tr]]
        if len(tr_m) == 0:
            tr_m = tr
        te_m = te[has_gaze[te]]
        counts = np.bincount(y_all[tr_m], minlength=4).astype(np.float64)
        prior = counts / max(np.sum(counts), 1.0)
        probs_o0[te] = prior[None, :]
        f0.append(float(np.mean(np.argmax(probs_o0[te_m], axis=1) == y_all[te_m])) if len(te_m) else 0.25)
    results.append(_summarize_model("O0_chance_prior", y_all, probs_o0, trial_ids, has_gaze, f0, content_tid, subjects))

    # O1-O6c: Feature-group & classical model ablations
    group_configs = [
        ("O1_G1_spatial", ["G1_spatial"], ("logreg", "ridge", "linear_svm", "rbf_svm", "hgb")),
        ("O2_G2_dynamics", ["G2_dynamics"], ("logreg",)),
        ("O3_G3_G4_fix_sacc", ["G3_fixation", "G4_saccade"], ("logreg",)),
        ("O4_G5_pupillometry", ["G5_pupillometry"], ("logreg",)),
        ("O5_G6_quality_only", ["G6_quality"], ("logreg",)),
        ("O6_causal_G1_G5", ["G1_spatial", "G2_dynamics", "G3_fixation", "G4_saccade", "G5_pupillometry"], ("logreg", "ridge", "linear_svm", "rbf_svm", "hgb")),
        ("O6b_causal_G1_G6", ["G1_spatial", "G2_dynamics", "G3_fixation", "G4_saccade", "G5_pupillometry", "G6_quality"], ("logreg",)),
        ("O6c_causal_no_spatial_G2_G5", ["G2_dynamics", "G3_fixation", "G4_saccade", "G5_pupillometry"], ("logreg", "hgb")),
    ]

    for exp_name, grp_list, models in group_configs:
        Xg, _ = select_feature_groups(X_all, grp_list)
        for mk in models:
            full_name = f"{exp_name}__{mk}"
            lg, pr, fa, cal_by_f = _fit_classical_oof(Xg, y_all, has_gaze, folds, model_kind=mk, seed=seed)
            results.append(_summarize_model(full_name, y_all, pr, trial_ids, has_gaze, fa, content_tid, subjects))
            saved_oof[f"logits_{full_name}"] = lg
            saved_oof[f"probs_{full_name}"] = pr
            for fk, cal_lg in cal_by_f.items():
                saved_oof[f"cal_logits_{full_name}_{fk}"] = cal_lg

    # Phase E: Per-window causal demeaned spatial shortcut control
    Xg_dem, _ = select_feature_groups(X_dem, ["G1_spatial", "G2_dynamics", "G3_fixation", "G4_saccade", "G5_pupillometry"])
    lg_dem, pr_dem, fa_dem, cal_dem_f = _fit_classical_oof(Xg_dem, y_all, has_gaze, folds, model_kind="logreg", seed=seed)
    results.append(_summarize_model("E_ctrl_per_window_demeaned_G1_G5__logreg", y_all, pr_dem, trial_ids, has_gaze, fa_dem, content_tid, subjects))
    saved_oof["logits_E_ctrl_per_window_demeaned"] = lg_dem
    saved_oof["probs_E_ctrl_per_window_demeaned"] = pr_dem
    for fk, cal_lg in cal_dem_f.items():
        saved_oof[f"cal_logits_E_ctrl_per_window_demeaned_{fk}"] = cal_lg

    # Phase E: Window-shuffled negative control
    rng = np.random.default_rng(seed + 100)
    X_shuf = X_all.copy()
    perm_idx = rng.permutation(len(X_shuf))
    X_shuf = X_shuf[perm_idx]
    Xg_shuf, _ = select_feature_groups(X_shuf, ["G1_spatial", "G2_dynamics", "G3_fixation", "G4_saccade", "G5_pupillometry"])
    _, pr_shuf, fa_shuf, _ = _fit_classical_oof(Xg_shuf, y_all, has_gaze, folds, model_kind="logreg", seed=seed)
    results.append(_summarize_model("E_ctrl_shuffled_windows__logreg", y_all, pr_shuf, trial_ids, has_gaze, fa_shuf, content_tid, subjects))

    # O7: Causal 1D-TCN
    lg_o7, pr_o7, fa_o7, cal_o7_f = _fit_tcn_oof(
        np.asarray(data["seq_causal"], dtype=np.float32),
        y_all,
        has_gaze,
        folds,
        causal=True,
        epochs=tcn_epochs,
        seed=seed,
    )
    results.append(_summarize_model("O7_causal_tcn", y_all, pr_o7, trial_ids, has_gaze, fa_o7, content_tid, subjects))
    saved_oof["logits_O7_causal_tcn"] = lg_o7
    saved_oof["probs_O7_causal_tcn"] = pr_o7
    for fk, cal_lg in cal_o7_f.items():
        saved_oof[f"cal_logits_O7_causal_tcn_{fk}"] = cal_lg

    # O8: Offline compatibility 1D-TCN
    lg_o8, pr_o8, fa_o8, cal_o8_f = _fit_tcn_oof(
        np.asarray(data["seq_offline"], dtype=np.float32),
        y_all,
        has_gaze,
        folds,
        causal=False,
        epochs=tcn_epochs,
        seed=seed,
    )
    results.append(_summarize_model("O8_offline_compat_tcn", y_all, pr_o8, trial_ids, has_gaze, fa_o8, content_tid, subjects))
    saved_oof["logits_O8_offline_compat_tcn"] = lg_o8
    saved_oof["probs_O8_offline_compat_tcn"] = pr_o8
    for fk, cal_lg in cal_o8_f.items():
        saved_oof[f"cal_logits_O8_offline_compat_tcn_{fk}"] = cal_lg

    # O9: Secondary window-length sweep (5s, 10s, 15s, 30s) using causal sequence slices
    seq_c = np.asarray(data["seq_causal"], dtype=np.float32)
    win_sweep = {}
    for w_sec in (5, 10, 15, 30):
        if w_sec == 10:
            win_sweep["10s"] = {"acc_valid": _acc(y_all, saved_oof["probs_O6_causal_G1_G5__logreg"], has_gaze)}
        elif w_sec < 10:
            n_sub = int(round(w_sec * TARGET_FS))
            sub_seq = seq_c[:, :n_sub, :]
            X_sub = _mask_missing_modality_features(extract_trial_gaze_features(sub_seq))
            Xg_sub, _ = select_feature_groups(X_sub, ["G1_spatial", "G2_dynamics", "G3_fixation", "G4_saccade", "G5_pupillometry"])
            _, pr_sub, _, _ = _fit_classical_oof(Xg_sub, y_all, has_gaze, folds, model_kind="logreg", seed=seed)
            win_sweep[f"{w_sec}s"] = {"acc_valid": _acc(y_all, pr_sub, has_gaze)}
        else:
            # Aggregate log-probs across contiguous windows within each trial
            n_agg = 2 if w_sec == 15 else 5
            pr_best = saved_oof["probs_O6_causal_G1_G5__logreg"]
            log_p = np.log(np.clip(pr_best, 1e-12, 1.0))
            accs = []
            for t in np.unique(trial_ids):
                m = np.where((trial_ids == t) & has_gaze)[0]
                if len(m) >= n_agg:
                    pred = int(np.argmax(np.sum(log_p[m[:n_agg]], axis=0)))
                    accs.append(float(pred == int(y_all[m[0]])))
            win_sweep[f"{w_sec}s"] = {"acc_valid": float(np.mean(accs)) if accs else 0.0}

    # Per-subject breakdown for best O6 logreg and O7 causal TCN
    per_subj_rows = []
    pr_o6 = saved_oof["probs_O6_causal_G1_G5__logreg"]
    valid_col = GAZE_FEATURE_NAMES.index("gaze2d_valid_frac")
    for s in sorted(np.unique(subjects)):
        m = (subjects == s) & has_gaze
        per_subj_rows.append({
            "subject_id": f"S{int(s):02d}",
            "n_valid_windows": int(np.sum(m)),
            "mean_valid_frac": float(np.mean(X_all_raw[m, valid_col])) if np.any(m) else 0.0,
            "acc_O6_logreg": _acc(y_all, pr_o6, m),
            "acc_O6c_no_spatial": _acc(y_all, saved_oof["probs_O6c_causal_no_spatial_G2_G5__logreg"], m),
            "acc_O7_causal_tcn": _acc(y_all, pr_o7, m),
            "acc_O8_offline_tcn": _acc(y_all, pr_o8, m),
        })

    with (out_dir / "stage3_8_ocular_per_subject.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(per_subj_rows[0].keys()))
        w.writeheader()
        w.writerows(per_subj_rows)

    # Optional secondary 16-fold LOSO evaluation (strictly separate from primary confirmatory)
    loso_secondary = None
    if run_loso:
        uniq_s = sorted(np.unique(subjects))
        loso_folds = []
        for k, test_s in enumerate(uniq_s):
            te_m = np.where(subjects == test_s)[0]
            # Use first 2 remaining subjects as inner_val
            va_s = [s for s in uniq_s if s != test_s][:2]
            va_m = np.where(np.isin(subjects, va_s))[0]
            tr_m = np.where((subjects != test_s) & (~np.isin(subjects, va_s)))[0]
            loso_folds.append({
                "fold": k,
                "train_gidx": tr_m.tolist(),
                "inner_val_gidx": va_m.tolist(),
                "outer_test_gidx": te_m.tolist(),
            })
        Xg_all, _ = select_feature_groups(X_all, ["G1_spatial", "G2_dynamics", "G3_fixation", "G4_saccade", "G5_pupillometry"])
        _, pr_loso_o6, fa_loso_o6, _ = _fit_classical_oof(Xg_all, y_all, has_gaze, loso_folds, model_kind="logreg", seed=seed)
        _, pr_loso_o7, fa_loso_o7, _ = _fit_tcn_oof(seq_c, y_all, has_gaze, loso_folds, causal=True, epochs=tcn_epochs, seed=seed)
        loso_secondary = {
            "O6_causal_G1_G5__logreg_loso": _summarize_model("O6_loso", y_all, pr_loso_o6, trial_ids, has_gaze, fa_loso_o6, content_tid, subjects),
            "O7_causal_tcn_loso": _summarize_model("O7_loso", y_all, pr_loso_o7, trial_ids, has_gaze, fa_loso_o7, content_tid, subjects),
        }

    np.savez_compressed(out_dir / "stage3_8_ocular_oof_predictions.npz", **saved_oof)
    cls_all = {f"speaker_{k + 1}": int(np.sum(y_all == k)) for k in range(4)}
    cls_val = {f"speaker_{k + 1}": int(np.sum(y_all[has_gaze] == k)) for k in range(4)}
    n_miss_win = int(np.sum(~has_gaze))
    summary = {
        "protocol": "Stage3_8_Ocular_Baselines_52_12_16_20",
        "n_windows_total": int(len(y_all)),
        "n_windows_valid": int(np.sum(has_gaze)),
        "missing_modality_coverage": {
            "n_missing_windows": n_miss_win,
            "missing_window_frac": float(n_miss_win / max(len(y_all), 1)),
        },
        "split_coverage_by_fold": split_coverage_by_fold,
        "speaker_class_distribution": {
            "all_windows": cls_all,
            "valid_gaze_windows": cls_val,
        },
        "results": results,
        "window_sweep": win_sweep,
        "loso_secondary": loso_secondary,
    }
    (out_dir / "stage3_8_ocular_baselines_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    logger.info("Ocular baselines complete. Saved %d models to %s", len(results), out_dir)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 3.8 Ocular-Only AAD Baselines (O0-O9)")
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "outputs" / "stage3_8_baselines")
    parser.add_argument("--split-manifest", type=Path, default=None)
    parser.add_argument("--oof-npz", type=Path, default=None)
    parser.add_argument("--cache-npz", type=Path, default=None)
    parser.add_argument("--local-root", type=Path, default=None)
    parser.add_argument("--cache-dir", type=Path, default=None)
    parser.add_argument("--tcn-epochs", type=int, default=12)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--rebuild-cache", action="store_true")
    parser.add_argument("--run-loso", action="store_true")
    parser.add_argument("--synthetic-smoke", action="store_true")
    args = parser.parse_args()

    if args.synthetic_smoke:
        data = _build_synthetic_gaze_dataset()
        run_ocular_baselines(data, args.out_dir, tcn_epochs=3, run_loso=args.run_loso)
        return

    if args.split_manifest is None:
        raise ValueError("--split-manifest is required for non-synthetic runs")
    data = _load_or_build_real_gaze_dataset(
        args.split_manifest,
        args.oof_npz,
        args.cache_npz,
        local_root=args.local_root,
        cache_dir=args.cache_dir,
        num_workers=args.num_workers,
        rebuild_cache=args.rebuild_cache,
    )
    run_ocular_baselines(data, args.out_dir, tcn_epochs=args.tcn_epochs, run_loso=args.run_loso)


if __name__ == "__main__":
    main()
