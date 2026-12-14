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
import csv
import json
import logging
from pathlib import Path
import sys
from typing import Any

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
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
from src.data.hf_streaming import DEFAULT_REPO_ID, PINNED_REVISION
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


def _fit_classical_oof(
    X: np.ndarray,
    y: np.ndarray,
    has_gaze: np.ndarray,
    folds: list[dict[str, Any]],
    model_kind: str = "logreg",
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, list[float]]:
    """Strictly zero-leakage 5-fold OOF fit for classical tabular models."""
    n = len(y)
    n_cls = int(np.max(y)) + 1
    oof_logits = np.zeros((n, n_cls), dtype=np.float64)
    oof_probs = np.full((n, n_cls), 1.0 / n_cls, dtype=np.float64)
    fold_accs: list[float] = []

    for f in folds:
        tr_idx = np.asarray(f["train_gidx"], dtype=np.int64)
        va_idx = np.asarray(f["inner_val_gidx"], dtype=np.int64)
        te_idx = np.asarray(f["outer_test_gidx"], dtype=np.int64)

        tr_m = tr_idx[has_gaze[tr_idx]]
        va_m = va_idx[has_gaze[va_idx]]
        te_m = te_idx[has_gaze[te_idx]]

        if len(tr_m) == 0 or len(np.unique(y[tr_m])) < 2:
            fold_accs.append(1.0 / n_cls)
            continue

        scaler = StandardScaler()
        X_tr = scaler.fit_transform(X[tr_m])
        X_va = scaler.transform(X[va_m]) if len(va_m) > 0 else np.zeros((0, X.shape[1]))
        X_te = scaler.transform(X[te_m]) if len(te_m) > 0 else np.zeros((0, X.shape[1]))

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

        if len(te_m) > 0:
            if hasattr(best_clf, "decision_function"):
                df = best_clf.decision_function(X_te)
                if df.ndim == 1:
                    df = np.column_stack([-df, df])
                logits_te = df
            else:
                probs_te = np.clip(best_clf.predict_proba(X_te), 1e-7, 1.0)
                logits_te = np.log(probs_te)
            oof_logits[te_m] = logits_te
            oof_probs[te_m] = _softmax_np(logits_te)
            fold_accs.append(float(np.mean(np.argmax(oof_probs[te_m], axis=1) == y[te_m])))
        else:
            fold_accs.append(0.0)

    return oof_logits, oof_probs, fold_accs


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
) -> tuple[np.ndarray, np.ndarray, list[float]]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    n = len(y)
    n_cls = int(np.max(y)) + 1
    oof_logits = np.zeros((n, n_cls), dtype=np.float64)
    oof_probs = np.full((n, n_cls), 1.0 / n_cls, dtype=np.float64)
    fold_accs: list[float] = []

    for f in folds:
        tr_idx = np.asarray(f["train_gidx"], dtype=np.int64)
        va_idx = np.asarray(f["inner_val_gidx"], dtype=np.int64)
        te_idx = np.asarray(f["outer_test_gidx"], dtype=np.int64)

        tr_m = tr_idx[has_gaze[tr_idx]]
        va_m = va_idx[has_gaze[va_idx]]
        te_m = te_idx[has_gaze[te_idx]]

        if len(tr_m) == 0:
            fold_accs.append(1.0 / n_cls)
            continue

        # Fit channel-wise normalization strictly on train_gidx (no outer-test leakage)
        tr_seq = seq[tr_m]
        mu = np.mean(tr_seq, axis=(0, 1), keepdims=True)
        sd = np.std(tr_seq, axis=(0, 1), keepdims=True)
        sd = np.where(sd > 1e-6, sd, 1.0)

        x_tr = torch.from_numpy(((tr_seq - mu) / sd).astype(np.float32))
        y_tr = torch.from_numpy(y[tr_m].astype(np.int64))
        x_va = torch.from_numpy(((seq[va_m] - mu) / sd).astype(np.float32)) if len(va_m) > 0 else None
        x_te = torch.from_numpy(((seq[te_m] - mu) / sd).astype(np.float32)) if len(te_m) > 0 else None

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
                model.eval()
                with torch.no_grad():
                    va_logits = model(x_va.to(device)).cpu().numpy()
                va_acc = float(np.mean(np.argmax(va_logits, axis=1) == y[va_m]))
                if va_acc >= best_va:
                    best_va = va_acc
                    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        if best_state is not None:
            model.load_state_dict(best_state)

        if x_te is not None and len(te_m) > 0:
            model.eval()
            with torch.no_grad():
                te_logits = model(x_te.to(device)).cpu().numpy().astype(np.float64)
            oof_logits[te_m] = te_logits
            oof_probs[te_m] = _softmax_np(te_logits)
            fold_accs.append(float(np.mean(np.argmax(oof_probs[te_m], axis=1) == y[te_m])))
        else:
            fold_accs.append(0.0)

    return oof_logits, oof_probs, fold_accs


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

            # Trial-demeaned version for Phase E control
            g_dem = dict(g_trial)
            g_dem["gaze2d"] = g_trial["gaze2d"] - np.mean(g_trial["gaze2d"], axis=0, keepdims=True) + 0.5
            g_dem["gaze3d"] = g_trial["gaze3d"] - np.mean(g_trial["gaze3d"], axis=0, keepdims=True)
            g_dem["gaze3d"][:, 2] = 1.0
            c_dem = preprocess_gaze_causal(g_dem)
            f_dem = extract_trial_gaze_features(c_dem["seq_w"])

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


def _load_or_build_real_gaze_dataset(
    split_manifest_path: Path,
    oof_npz_path: Path | None,
    cache_npz_path: Path | None,
    *,
    local_root: Path | None = None,
    repo_id: str = DEFAULT_REPO_ID,
    cache_dir: Path | None = None,
) -> dict[str, Any]:
    manifest = json.loads(split_manifest_path.read_text(encoding="utf-8"))
    folds = manifest["folds"]

    if cache_npz_path is not None and cache_npz_path.exists():
        logger.info("Loading cached Stage 3.8 gaze dataset from %s", cache_npz_path)
        z = np.load(cache_npz_path, allow_pickle=True)
        return {**{k: z[k] for k in z.files}, "folds": folds}

    if oof_npz_path is not None and oof_npz_path.exists():
        oof = np.load(oof_npz_path, allow_pickle=False)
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
    win_n = int(round(10.0 * TARGET_FS))
    seq_causal = np.zeros((n_total, win_n, len(CAUSAL_GAZE_CHANNELS)), dtype=np.float32)
    seq_offline = np.zeros((n_total, win_n, len(OFFLINE_COMPAT_CHANNELS)), dtype=np.float32)
    feats = np.zeros((n_total, len(GAZE_FEATURE_NAMES)), dtype=np.float32)
    feats_demeaned = np.zeros((n_total, len(GAZE_FEATURE_NAMES)), dtype=np.float32)
    has_gaze = np.zeros(n_total, dtype=bool)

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
        f_trial = extract_trial_gaze_features(c_out["seq_w"])

        # Trial-demeaned control
        g_dem = dict(g)
        g2 = g["gaze2d"].copy()
        g3 = g["gaze3d"].copy()
        if np.any(np.isfinite(g2)):
            g2 = g2 - np.nanmean(g2, axis=0, keepdims=True) + 0.5
        if np.any(np.isfinite(g3)):
            g3 = g3 - np.nanmean(g3, axis=0, keepdims=True)
            g3[:, 2] = 1.0
        g_dem["gaze2d"] = g2
        g_dem["gaze3d"] = g3
        c_dem = preprocess_gaze_causal(g_dem)
        f_dem = extract_trial_gaze_features(c_dem["seq_w"])

        sl = slice(t_idx, t_idx + 5)
        seq_causal[sl] = c_out["seq_w"]
        seq_offline[sl] = o_out["seq_w"]
        feats[sl] = f_trial
        feats_demeaned[sl] = f_dem
        has_gaze[sl] = c_out["has_gaze_w"]

    if cache_npz_path is not None:
        cache_npz_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            cache_npz_path,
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
        )
        logger.info("Saved gaze cache to %s", cache_npz_path)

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


def _summarize_model(
    name: str,
    y_all: np.ndarray,
    probs: np.ndarray,
    trial_ids: np.ndarray,
    has_gaze: np.ndarray,
    fold_accs: list[float],
) -> dict[str, Any]:
    t30 = _eval_30s_trial_agg(y_all, probs, trial_ids, has_gaze)
    return {
        "model": name,
        "acc_10s_valid": _acc(y_all, probs, has_gaze),
        "acc_10s_all": _acc(y_all, probs, None),
        "hemi_acc_valid": _hemi_acc(y_all, probs, has_gaze),
        "ecc_acc_valid": _ecc_acc(y_all, probs, has_gaze),
        "fold_accs": [round(float(x), 4) for x in fold_accs],
        "fold_std": float(np.std(fold_accs)) if fold_accs else 0.0,
        **t30,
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
    has_gaze = np.asarray(data["has_gaze"], dtype=bool)
    folds = data["folds"]
    X_all = np.asarray(data["features"], dtype=np.float32)
    X_dem = np.asarray(data["features_demeaned"], dtype=np.float32)

    results: list[dict[str, Any]] = []
    saved_oof: dict[str, np.ndarray] = {
        "y_all": y_all,
        "subjects": subjects,
        "trial_ids": trial_ids,
        "has_gaze": has_gaze,
    }

    # O0: Chance / Train-prior baseline
    probs_o0 = np.full((len(y_all), 4), 0.25, dtype=np.float64)
    f0 = []
    for f in folds:
        tr = np.asarray(f["train_gidx"], dtype=np.int64)
        te = np.asarray(f["outer_test_gidx"], dtype=np.int64)
        counts = np.bincount(y_all[tr], minlength=4).astype(np.float64)
        prior = counts / max(np.sum(counts), 1.0)
        probs_o0[te] = prior[None, :]
        f0.append(float(np.mean(np.argmax(probs_o0[te], axis=1) == y_all[te])) if len(te) else 0.25)
    results.append(_summarize_model("O0_chance_prior", y_all, probs_o0, trial_ids, has_gaze, f0))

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
            lg, pr, fa = _fit_classical_oof(Xg, y_all, has_gaze, folds, model_kind=mk, seed=seed)
            results.append(_summarize_model(full_name, y_all, pr, trial_ids, has_gaze, fa))
            saved_oof[f"logits_{full_name}"] = lg
            saved_oof[f"probs_{full_name}"] = pr

    # Phase E: Trial-demeaned spatial shortcut control
    Xg_dem, _ = select_feature_groups(X_dem, ["G1_spatial", "G2_dynamics", "G3_fixation", "G4_saccade", "G5_pupillometry"])
    lg_dem, pr_dem, fa_dem = _fit_classical_oof(Xg_dem, y_all, has_gaze, folds, model_kind="logreg", seed=seed)
    results.append(_summarize_model("E_ctrl_trial_demeaned_G1_G5__logreg", y_all, pr_dem, trial_ids, has_gaze, fa_dem))
    saved_oof["probs_E_ctrl_trial_demeaned"] = pr_dem

    # Phase E: Window-shuffled negative control
    rng = np.random.default_rng(seed + 100)
    X_shuf = X_all.copy()
    perm_idx = rng.permutation(len(X_shuf))
    X_shuf = X_shuf[perm_idx]
    Xg_shuf, _ = select_feature_groups(X_shuf, ["G1_spatial", "G2_dynamics", "G3_fixation", "G4_saccade", "G5_pupillometry"])
    _, pr_shuf, fa_shuf = _fit_classical_oof(Xg_shuf, y_all, has_gaze, folds, model_kind="logreg", seed=seed)
    results.append(_summarize_model("E_ctrl_shuffled_windows__logreg", y_all, pr_shuf, trial_ids, has_gaze, fa_shuf))

    # O7: Causal 1D-TCN
    lg_o7, pr_o7, fa_o7 = _fit_tcn_oof(
        np.asarray(data["seq_causal"], dtype=np.float32),
        y_all,
        has_gaze,
        folds,
        causal=True,
        epochs=tcn_epochs,
        seed=seed,
    )
    results.append(_summarize_model("O7_causal_tcn", y_all, pr_o7, trial_ids, has_gaze, fa_o7))
    saved_oof["logits_O7_causal_tcn"] = lg_o7
    saved_oof["probs_O7_causal_tcn"] = pr_o7

    # O8: Offline compatibility 1D-TCN
    lg_o8, pr_o8, fa_o8 = _fit_tcn_oof(
        np.asarray(data["seq_offline"], dtype=np.float32),
        y_all,
        has_gaze,
        folds,
        causal=False,
        epochs=tcn_epochs,
        seed=seed,
    )
    results.append(_summarize_model("O8_offline_compat_tcn", y_all, pr_o8, trial_ids, has_gaze, fa_o8))
    saved_oof["logits_O8_offline_compat_tcn"] = lg_o8
    saved_oof["probs_O8_offline_compat_tcn"] = pr_o8

    # O9: Secondary window-length sweep (5s, 10s, 15s, 30s) using causal sequence slices
    seq_c = np.asarray(data["seq_causal"], dtype=np.float32)
    win_sweep = {}
    for w_sec in (5, 10, 15, 30):
        if w_sec == 10:
            win_sweep["10s"] = {"acc_valid": _acc(y_all, saved_oof["probs_O6_causal_G1_G5__logreg"], has_gaze)}
        elif w_sec < 10:
            n_sub = int(round(w_sec * TARGET_FS))
            sub_seq = seq_c[:, :n_sub, :]
            X_sub = extract_trial_gaze_features(sub_seq)
            Xg_sub, _ = select_feature_groups(X_sub, ["G1_spatial", "G2_dynamics", "G3_fixation", "G4_saccade", "G5_pupillometry"])
            _, pr_sub, _ = _fit_classical_oof(Xg_sub, y_all, has_gaze, folds, model_kind="logreg", seed=seed)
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
            "mean_valid_frac": float(np.mean(X_all[m, valid_col])) if np.any(m) else 0.0,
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
            rem = np.where(subjects != test_s)[0]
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
        _, pr_loso_o6, fa_loso_o6 = _fit_classical_oof(Xg_all, y_all, has_gaze, loso_folds, model_kind="logreg", seed=seed)
        _, pr_loso_o7, fa_loso_o7 = _fit_tcn_oof(seq_c, y_all, has_gaze, loso_folds, causal=True, epochs=tcn_epochs, seed=seed)
        loso_secondary = {
            "O6_causal_G1_G5__logreg_loso": _summarize_model("O6_loso", y_all, pr_loso_o6, trial_ids, has_gaze, fa_loso_o6),
            "O7_causal_tcn_loso": _summarize_model("O7_loso", y_all, pr_loso_o7, trial_ids, has_gaze, fa_loso_o7),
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
    )
    run_ocular_baselines(data, args.out_dir, tcn_epochs=args.tcn_epochs, run_loso=args.run_loso)


if __name__ == "__main__":
    main()
