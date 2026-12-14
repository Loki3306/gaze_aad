"""Stage 3.6: Split-Locked Confirmatory Rerun & Full-Stack Recording-Permutation Audit.

Resolves ALL P0 and P1 items from the Independent Scientific Audit in one clean,
reproducible, dual-GPU-capable confirmatory pipeline:

  1. [P0-A/B/C] Predetermined Uniform `52 / 12 / 16 / 20` Content Split Manifest:
     Every component across every seed (`H1b` seeds `42, 100, 2026`; `BiEEG`, `M1v2`,
     and `WarmJoint` seeds `42, 100, 2026, 7, 123`; `RichEEG96` logistic heads) trains
     EXCLUSIVELY on the exact same `52` training contents per fold, selects neural
     checkpoints EXCLUSIVELY on the exact same `12` `inner_val` contents, calibrates
     and fits fusion weights EXCLUSIVELY on the exact same `16` mutually-untouched
     `calibration` contents, and evaluates once on the `20` official `outer_test` contents.
  2. [P0-3] Exact MAESTRO Full-Stack Recording-Permutation Null (`n_perm = 20`):
     Keeps candidate audio and true speaker labels fixed on `outer_test`, permutes paired
     `(EEG, IMU)` recordings together across test windows, runs the COMPLETE calibrated
     stack (`H1b 3-seed + WarmJoint + BiEEG + M1v2 + RichEEG96`), and reports raw accuracy,
     permuted-recording audio-only floor, and physiological recording contribution with
     95% paired content-cluster bootstrap confidence intervals.
  3. [P0-4] Full-Stack Per-Modality Negative Controls:
     Evaluates the frozen calibrated `STAGE3_6_FULL_FACTORIZED`, `H1b + WarmJoint`, and
     `AUDIO_FREE_WarmJoint` models under `zero_both`, `zero_eeg`, `zero_imu`,
     `shuffled_eeg`, `shuffled_imu`, `time_rev_imu`, and `time_rev_eeg`.
  4. [P1-1/2/3] Spatial-Task & Motion/Gaze Strata 95% Cluster CIs, Pinned
     `metadata/audio_layout.json` + SHA-256 archival, and full checkpoint/OOF/manifest hashes.
  5. Automatic Dual-GPU (`T4 x2`) Parallel Worker Scheduling when 2 GPUs are detected.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import copy
import hashlib
import importlib.util
import json
import logging
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.signal import butter, sosfilt, sosfilt_zi
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data.causal_dataset_builder import build_causal_mode_b_dataset  # noqa: E402
from src.data.hf_streaming import DEFAULT_REPO_ID, PINNED_REVISION, download_hf_file, get_default_cache_dir, resolve_hf_token  # noqa: E402
from src.data.imu_sequence_builder import (  # noqa: E402
    FAST_CHANNELS,
    GYRO_SCALE_DPS,
    HOP_SAMPLES_64HZ,
    SLOW_CHANNELS,
    TARGET_FS,
)
from src.data.trial_loader import load_timing_json  # noqa: E402
from src.synchronization.timing_parser import parse_timing_json  # noqa: E402
from src.models.eeg_spatial_net import BilateralSpatialEEGNet, LEFT_CH_IDX, RIGHT_CH_IDX  # noqa: E402
from src.models.imu_dual_path_tcn import DualPathCausalIMUTCN  # noqa: E402
from src.models.joint_cross_modal_aad import JointTemporalCrossModalNet  # noqa: E402
from src.models.ref_c_aad import RefCAADModel  # noqa: E402
from src.preprocessing.imu_preprocessing import IMU_FEATURE_NAMES  # noqa: E402
from src.preprocessing.montage import resolve_montage_channels  # noqa: E402
from src.preprocessing.multiband_audio import audio_only_probe_multiband, make_multiband_candidate_bank  # noqa: E402
from src.preprocessing.windowing import SubjectBatchSampler, content_per_window, subject_per_window  # noqa: E402
from src.splits.official_split_loader import load_within_splits  # noqa: E402
from src.training.wave1_losses import wave1_total_loss  # noqa: E402
from src.utils.reproducibility import set_seed  # noqa: E402

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("stage3_6_confirm")

HEMI_OF_SPK = np.array([0, 0, 1, 1], dtype=np.int64)  # 0=Left {S1,S2}, 1=Right {S3,S4}
ECC_OF_SPK = np.array([1, 0, 0, 1], dtype=np.int64)   # 1=Outer {S1,S4}, 0=Inner {S2,S3}
EEG_BANDS: tuple[tuple[str, float, float], ...] = (
    ("theta", 4.0, 8.0),
    ("alpha", 8.0, 12.0),
    ("lbeta", 12.0, 20.0),
    ("hbeta", 20.0, 30.0),
)
_TRI_I, _TRI_J = np.triu_indices(6, k=1)


def _sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _load_script_module(rel_script: str, mod_name: str) -> Any:
    p = REPO_ROOT / "scripts" / rel_script
    spec = importlib.util.spec_from_file_location(mod_name, p)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _seed_all(s: int) -> None:
    set_seed(int(s))


def _softmax(x: np.ndarray) -> np.ndarray:
    z = x - np.max(x, axis=-1, keepdims=True)
    ez = np.exp(z)
    return ez / np.sum(ez, axis=-1, keepdims=True)


def _slots_to_canon(slot_lg: np.ndarray, spk_of_slot: np.ndarray) -> np.ndarray:
    out = np.empty_like(slot_lg, dtype=np.float64)
    out[np.arange(slot_lg.shape[0])[:, None], spk_of_slot] = slot_lg
    return out


def _fac4(dh: np.ndarray, de: np.ndarray) -> np.ndarray:
    return dh[:, None] * np.array([[-0.5, -0.5, 0.5, 0.5]]) + de[:, None] * np.array([[0.5, -0.5, -0.5, 0.5]])


def _marg(lg4: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    p = _softmax(lg4)
    lh = np.log(np.clip(p[:, 2] + p[:, 3], 1e-12, 1.0) / np.clip(p[:, 0] + p[:, 1], 1e-12, 1.0))
    le = np.log(np.clip(p[:, 0] + p[:, 3], 1e-12, 1.0) / np.clip(p[:, 1] + p[:, 2], 1e-12, 1.0))
    return lh, le


def _fit_bin_w(xs: list[np.ndarray], yb: np.ndarray, l2: float = 2e-3) -> np.ndarray:
    X = np.column_stack(xs)

    def _obj(w: np.ndarray) -> float:
        z = np.clip(X @ w, -12.0, 12.0)
        return float(np.mean(np.logaddexp(0.0, z) - yb * z) + l2 * np.sum(w * w))

    res = minimize(_obj, np.full(X.shape[1], 0.3), bounds=[(0.0, 6.0)] * X.shape[1], method="L-BFGS-B")
    return res.x.astype(np.float64)


def _fit_4_w(xs: list[np.ndarray], y: np.ndarray, l2: float = 2e-3) -> np.ndarray:
    k = len(xs)

    def _loss(w: np.ndarray) -> float:
        z = sum(float(w[i]) * xs[i] for i in range(k))
        z = z - np.max(z, axis=1, keepdims=True)
        lp = z - np.log(np.sum(np.exp(z), axis=1, keepdims=True))
        return float(-np.mean(lp[np.arange(len(y)), y]) + l2 * np.sum(w * w))

    init = np.full(k, 0.3)
    init[0] = 0.8
    return minimize(_loss, init, bounds=[(0.0, 8.0)] * k, method="L-BFGS-B").x.astype(np.float64)


def _fit_temp(lg: np.ndarray, y: np.ndarray) -> float:
    def _nll(u: np.ndarray) -> float:
        z = float(np.exp(np.clip(u[0], -5.0, 5.0))) * lg
        z = z - np.max(z, axis=1, keepdims=True)
        lp = z - np.log(np.sum(np.exp(z), axis=1, keepdims=True))
        return float(-np.mean(lp[np.arange(len(y)), y]))

    return float(np.exp(np.clip(minimize(_nll, np.array([0.0]), method="L-BFGS-B").x[0], -5.0, 5.0)))


def cluster_bootstrap_ci(
    vals: np.ndarray,
    groups: np.ndarray,
    n_boot: int = 2000,
    seed: int = 42,
) -> tuple[float, float, float]:
    """Cluster bootstrap mean and 95% percentile CI accounting for repeated windows."""
    if len(vals) == 0:
        return float("nan"), float("nan"), float("nan")
    ug = np.unique(groups)
    if len(ug) < 2:
        m = float(np.mean(vals))
        return m, m, m
    rng = np.random.default_rng(int(seed))
    gm = {g: np.where(groups == g)[0] for g in ug}
    gs = np.array([float(np.sum(vals[gm[g]])) for g in ug], dtype=np.float64)
    gc = np.array([float(len(gm[g])) for g in ug], dtype=np.float64)
    obs = float(np.sum(gs) / np.sum(gc))
    n_g = len(ug)
    boots = np.empty(int(n_boot), dtype=np.float64)
    for b in range(int(n_boot)):
        idx = rng.integers(0, n_g, size=n_g)
        boots[b] = float(np.sum(gs[idx]) / max(float(np.sum(gc[idx])), 1.0))
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return obs, float(lo), float(hi)


def eval_30s_overlap_agg(probs: np.ndarray, y: np.ndarray, tids: np.ndarray, wpos: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
    """30-second overlapping-window log-probability aggregation across 5 windows per trial."""
    order = np.lexsort((wpos, tids))
    w_per_trial = int(len(np.unique(wpos)))
    nt = len(order) // w_per_trial
    lp = np.log(np.clip(probs[order], 1e-12, 1.0)).reshape(nt, w_per_trial, 4)
    y_tr = y[order].reshape(nt, w_per_trial)[:, 0]
    ok_tr = (np.argmax(np.sum(lp, axis=1), axis=1) == y_tr).astype(np.float64)
    return float(np.mean(ok_tr)), ok_tr, order.reshape(nt, w_per_trial)[:, 0]


def _brier_multiclass(probs: np.ndarray, y: np.ndarray) -> float:
    oh = np.zeros_like(probs, dtype=np.float64)
    oh[np.arange(len(y)), y] = 1.0
    return float(np.mean(np.sum((probs - oh) ** 2, axis=1)))


def compute_world_yaw(
    slow_all: np.ndarray,
    fast_all: np.ndarray,
    has_imu: np.ndarray,
    trial_ids: np.ndarray,
    win_pos: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Append causal gravity-projected world-vertical relative yaw & rate features."""
    n_win, n_t, c_s = slow_all.shape
    c_f = fast_all.shape[-1]
    sv2 = np.zeros((n_win, n_t, c_s + 1), dtype=np.float32)
    fv2 = np.zeros((n_win, n_t, c_f + 2), dtype=np.float32)
    sv2[..., :c_s], fv2[..., :c_f] = slow_all, fast_all
    dt = 1.0 / float(TARGET_FS)
    w_per_tr = int(len(np.unique(win_pos)))
    order = np.lexsort((win_pos, trial_ids))
    for ti in range(n_win // w_per_tr):
        idxs = order[ti * w_per_tr : (ti + 1) * w_per_tr]
        if not np.any(has_imu[idxs]):
            continue
        sf = np.concatenate([slow_all[idxs[0]]] + [slow_all[idxs[p], HOP_SAMPLES_64HZ:] for p in range(1, w_per_tr)], axis=0).astype(np.float64)
        ff = np.concatenate([fast_all[idxs[0]]] + [fast_all[idxs[p], HOP_SAMPLES_64HZ:] for p in range(1, w_per_tr)], axis=0).astype(np.float64)
        sv = sf[:, -1] > 0.5
        om = np.sum(ff[:, 0:3] * sf[:, 0:3], axis=1) * sv
        ry = np.cumsum(np.radians(om * GYRO_SCALE_DPS) * dt)
        ca = np.cumsum(np.abs(om) * dt) * 0.2
        for wp in range(w_per_tr):
            gi = idxs[wp]
            if not has_imu[gi]:
                continue
            i0 = wp * HOP_SAMPLES_64HZ
            sv2[gi, :, c_s] = ry[i0 : i0 + n_t].astype(np.float32)
            fv2[gi, :, c_f] = om[i0 : i0 + n_t].astype(np.float32)
            fv2[gi, :, c_f + 1] = ca[i0 : i0 + n_t].astype(np.float32)
    return sv2, fv2


def compute_rich_eeg96(eeg_w: np.ndarray, fs_hz: float = TARGET_FS) -> np.ndarray:
    """Compute 96-dim per-window spectral power, bilateral asymmetry, and connectivity features."""
    x = np.asarray(eeg_w, dtype=np.float64)
    n_w, n_t, _ = x.shape
    freqs = np.fft.rfftfreq(n_t, d=1.0 / float(fs_hz))
    m_tot = (freqs >= 1.0) & (freqs <= 30.0)
    win = np.hanning(n_t)[None, :, None]
    psd = np.abs(np.fft.rfft((x - np.mean(x, axis=1, keepdims=True)) * win, axis=1)) ** 2
    p_tot = np.maximum(np.sum(psd[:, m_tot, :], axis=1), 1e-12)
    eps = 1e-12
    blocks = []
    for _, f0, f1 in EEG_BANDS:
        pb = np.sum(psd[:, (freqs >= f0) & (freqs < f1), :], axis=1)
        pr = np.log(np.maximum(pb / p_tot, eps))
        pa = np.column_stack([(pb[:, li] - pb[:, ri]) / (pb[:, li] + pb[:, ri] + eps) for li, ri in zip(LEFT_CH_IDX, RIGHT_CH_IDX)])
        lm, rm = np.mean(pb[:, list(LEFT_CH_IDX)], axis=1), np.mean(pb[:, list(RIGHT_CH_IDX)], axis=1)
        blocks.append(np.column_stack([pr, pa, ((lm - rm) / (lm + rm + eps))[:, None]]))
    p_ab = np.log(np.maximum(np.sum(psd[:, (freqs >= 8.0) & (freqs < 20.0), :], axis=1) / p_tot, eps))
    ap_l, ap_r = p_ab[:, 0] - p_ab[:, 2], p_ab[:, 3] - p_ab[:, 5]
    ap = np.column_stack([ap_l, ap_r, 0.5 * (ap_l + ap_r), p_ab[:, 1] - 0.5 * (p_ab[:, 0] + p_ab[:, 2]), p_ab[:, 4] - 0.5 * (p_ab[:, 3] + p_ab[:, 5])])
    conn = np.zeros((n_w, 19), dtype=np.float64)
    for wi in range(n_w):
        xi = x[wi] - np.mean(x[wi], axis=0, keepdims=True)
        cmat = np.nan_to_num(np.corrcoef(xi, rowvar=False), nan=0.0) if np.all(np.std(xi, axis=0) > 1e-8) else np.eye(6)
        conn[wi, :15] = cmat[_TRI_I, _TRI_J]
        lc = (cmat[0, 1] + cmat[0, 2] + cmat[1, 2]) / 3.0
        rc = (cmat[3, 4] + cmat[3, 5] + cmat[4, 5]) / 3.0
        conn[wi, 15:19] = [lc, rc, lc - rc, float(np.mean(cmat[np.ix_(LEFT_CH_IDX, RIGHT_CH_IDX)]))]
    seg_len = n_t // 4
    f_s = np.fft.rfftfreq(seg_len, d=1.0 / float(fs_hz))
    m_ts = (f_s >= 1.0) & (f_s <= 30.0)
    w_s = np.hanning(seg_len)[None, :, None]
    sfeats = []
    for si in range(4):
        xs = x[:, si * seg_len : (si + 1) * seg_len, :]
        ps = np.abs(np.fft.rfft((xs - np.mean(xs, axis=1, keepdims=True)) * w_s, axis=1)) ** 2
        pt = np.maximum(np.sum(ps[:, m_ts, :], axis=1), eps)
        for _, f0, f1 in EEG_BANDS:
            pb = np.sum(ps[:, (f_s >= f0) & (f_s < f1), :], axis=1)
            lm, rm = np.mean(pb[:, list(LEFT_CH_IDX)], axis=1), np.mean(pb[:, list(RIGHT_CH_IDX)], axis=1)
            sfeats.append((lm - rm) / (lm + rm + eps))
            sfeats.append(
                np.log(np.maximum(np.mean(pb[:, list(LEFT_CH_IDX)] / pt[:, list(LEFT_CH_IDX)], axis=1), eps))
                - np.log(np.maximum(np.mean(pb[:, list(RIGHT_CH_IDX)] / pt[:, list(RIGHT_CH_IDX)], axis=1), eps))
            )
    return np.column_stack(blocks + [np.column_stack(sfeats), ap, conn]).astype(np.float32)


def causal_lowpass_eeg(eeg_w: np.ndarray, cutoff_hz: float = 14.0, fs_hz: float = TARGET_FS, order: int = 4) -> np.ndarray:
    """Apply strictly causal Butterworth low-pass per window along time axis 1."""
    sos = butter(int(order), float(cutoff_hz) / (0.5 * float(fs_hz)), btype="low", output="sos")
    zi_base = sosfilt_zi(sos)
    out = np.empty_like(eeg_w, dtype=np.float32)
    for i in range(eeg_w.shape[0]):
        xi = eeg_w[i].astype(np.float64)
        yi, _ = sosfilt(sos, xi, axis=0, zi=zi_base[:, :, None] * xi[0:1, :])
        out[i] = yi.astype(np.float32)
    return out


def _stratified_or_random_carve(contents: list[str], y_map: dict[str, int], n_carve: int, seed: int) -> tuple[list[str], list[str]]:
    arr = np.array(sorted(contents))
    ys = np.array([y_map[str(c)] for c in arr], dtype=np.int64)
    _, cnts = np.unique(ys, return_counts=True)
    if len(cnts) >= 2 and int(np.min(cnts)) >= 2 and n_carve >= len(cnts) and (len(arr) - n_carve) >= len(cnts):
        keep, carved = train_test_split(arr, test_size=int(n_carve), stratify=ys, random_state=int(seed))
        return sorted(keep.tolist()), sorted(carved.tolist())
    rng = np.random.default_rng(int(seed))
    carved_s = set(rng.choice(arr, size=int(n_carve), replace=False).tolist())
    return sorted([str(c) for c in arr if str(c) not in carved_s]), sorted(list(carved_s))


def build_confirmatory_split_manifest(
    folds: list[dict[str, Any]],
    content_tid: np.ndarray,
    y_all: np.ndarray,
    *,
    n_perm: int = 20,
    base_seed: int = 42,
    cal_frac_of_nontest: float = 0.20,
    iv_frac_of_rem: float = 0.1875,
) -> dict[str, Any]:
    """Construct the single predetermined, seed-independent 52/12/16/20 split manifest."""
    n_total = len(content_tid)
    uniq_all = sorted(set(content_tid.astype(str).tolist()))
    y_map = {c: int(y_all[np.where(content_tid == c)[0][0]]) for c in uniq_all}

    seen_outer = np.zeros(n_total, dtype=int)
    manifest_folds: list[dict[str, Any]] = []
    for finfo in sorted(folds, key=lambda d: int(d["fold"])):
        fnum = int(finfo["fold"])
        te_c = sorted([str(c) for c in finfo["test_trials"]])
        non_te_c = sorted([str(c) for c in finfo["train_trials"]])
        assert not (set(te_c) & set(non_te_c)), f"Fold {fnum}: official train/test content overlap!"
        assert sorted(te_c + non_te_c) == uniq_all, f"Fold {fnum}: incomplete content coverage!"

        n_cal = max(1, int(round(len(non_te_c) * float(cal_frac_of_nontest))))
        rem_64, cal_c = _stratified_or_random_carve(non_te_c, y_map, n_cal, seed=int(base_seed) + fnum)
        n_iv = max(1, int(round(len(rem_64) * float(iv_frac_of_rem))))
        tr_c, iv_c = _stratified_or_random_carve(rem_64, y_map, n_iv, seed=1000 + int(base_seed) + fnum)

        c_sets = (set(tr_c), set(iv_c), set(cal_c), set(te_c))
        for i in range(4):
            for j in range(i + 1, 4):
                assert not (c_sets[i] & c_sets[j]), f"Fold {fnum}: content overlap between split {i} and {j}"
        assert set().union(*c_sets) == set(uniq_all), f"Fold {fnum}: split union mismatch!"

        tr_gidx = np.where(np.isin(content_tid, tr_c))[0].astype(np.int64)
        iv_gidx = np.where(np.isin(content_tid, iv_c))[0].astype(np.int64)
        cal_gidx = np.where(np.isin(content_tid, cal_c))[0].astype(np.int64)
        te_gidx = np.where(np.isin(content_tid, te_c))[0].astype(np.int64)
        g_sets = (set(tr_gidx.tolist()), set(iv_gidx.tolist()), set(cal_gidx.tolist()), set(te_gidx.tolist()))
        for i in range(4):
            for j in range(i + 1, 4):
                assert not (g_sets[i] & g_sets[j]), f"Fold {fnum}: window overlap between split {i} and {j}"
        assert len(tr_gidx) + len(iv_gidx) + len(cal_gidx) + len(te_gidx) == n_total
        seen_outer[te_gidx] += 1

        te_perms = [
            np.random.default_rng(9000 + fnum * 100 + p).permutation(len(te_gidx)).astype(np.int64).tolist()
            for p in range(int(n_perm))
        ]
        manifest_folds.append({
            "fold": fnum,
            "n_contents": {"train": len(tr_c), "inner_val": len(iv_c), "calibration": len(cal_c), "outer_test": len(te_c)},
            "n_windows": {"train": len(tr_gidx), "inner_val": len(iv_gidx), "calibration": len(cal_gidx), "outer_test": len(te_gidx)},
            "train_contents": tr_c,
            "inner_val_contents": iv_c,
            "calibration_contents": cal_c,
            "outer_test_contents": te_c,
            "train_gidx": tr_gidx.tolist(),
            "inner_val_gidx": iv_gidx.tolist(),
            "calibration_gidx": cal_gidx.tolist(),
            "outer_test_gidx": te_gidx.tolist(),
            "outer_test_perms": te_perms,
        })

    assert np.all(seen_outer == 1), "Every window must appear in outer_test in exactly 1 fold!"
    return {
        "protocol": "Stage3_6_Uniform_52_12_16_20_Content_Disjoint",
        "pinned_revision": PINNED_REVISION,
        "base_seed": int(base_seed),
        "n_total_windows": int(n_total),
        "n_total_contents": len(uniq_all),
        "n_perm": int(n_perm),
        "folds": manifest_folds,
    }


def fit_eval_richeeg96_split_locked(
    eeg_all: np.ndarray,
    y_all: np.ndarray,
    manifest: dict[str, Any],
) -> dict[str, Any]:
    """Fit RichEEG96 scaler & logistic heads STRICTLY on `train` (52 contents) ONLY."""
    n_total = len(y_all)
    X_rich = compute_rich_eeg96(eeg_all)
    X_zero = compute_rich_eeg96(np.zeros((1, eeg_all.shape[1], eeg_all.shape[2]), dtype=np.float32))
    X_rev = compute_rich_eeg96(eeg_all[:, ::-1, :])

    te_out = {
        m: {"spk": np.zeros((n_total, 4)), "hemi": np.zeros((n_total, 2)), "ecc": np.zeros((n_total, 2))}
        for m in ("real", "zero_eeg", "rev_eeg")
    }
    cal_out: dict[int, dict[str, np.ndarray]] = {}
    for mf in manifest["folds"]:
        fnum = int(mf["fold"])
        tr_idx = np.asarray(mf["train_gidx"], dtype=np.int64)
        iv_idx = np.asarray(mf["inner_val_gidx"], dtype=np.int64)
        cal_idx = np.asarray(mf["calibration_gidx"], dtype=np.int64)
        te_idx = np.asarray(mf["outer_test_gidx"], dtype=np.int64)
        assert not (set(tr_idx.tolist()) & set(iv_idx.tolist())), "RichEEG96 inner_val leak!"
        assert not (set(tr_idx.tolist()) & set(cal_idx.tolist())), "RichEEG96 calibration leak!"
        assert not (set(tr_idx.tolist()) & set(te_idx.tolist())), "RichEEG96 outer_test leak!"

        sc = StandardScaler().fit(X_rich[tr_idx].astype(np.float64))
        Xtr = sc.transform(X_rich[tr_idx].astype(np.float64))
        y_tr = y_all[tr_idx]
        c4 = LogisticRegression(C=0.02, max_iter=1500, random_state=42).fit(Xtr, y_tr)
        ch = LogisticRegression(C=0.02, max_iter=1500, random_state=42).fit(Xtr, HEMI_OF_SPK[y_tr])
        ce = LogisticRegression(C=0.02, max_iter=1500, random_state=42).fit(Xtr, ECC_OF_SPK[y_tr])

        def _pred_mat(X_raw: np.ndarray) -> dict[str, np.ndarray]:
            Xs = sc.transform(X_raw.astype(np.float64))
            hd, ed = ch.decision_function(Xs), ce.decision_function(Xs)
            return {
                "spk": c4.decision_function(Xs).astype(np.float64),
                "hemi": np.column_stack([-0.5 * hd, 0.5 * hd]).astype(np.float64),
                "ecc": np.column_stack([-0.5 * ed, 0.5 * ed]).astype(np.float64),
            }

        cal_out[fnum] = _pred_mat(X_rich[cal_idx])
        pr_real = _pred_mat(X_rich[te_idx])
        pr_zero_1 = _pred_mat(X_zero)
        pr_rev = _pred_mat(X_rev[te_idx])
        for k in ("spk", "hemi", "ecc"):
            te_out["real"][k][te_idx] = pr_real[k]
            te_out["zero_eeg"][k][te_idx] = np.repeat(pr_zero_1[k], len(te_idx), axis=0)
            te_out["rev_eeg"][k][te_idx] = pr_rev[k]

    return {"cal": cal_out, "te": te_out}


@torch.no_grad()
def _eval_h1b_split_and_controls(
    model: RefCAADModel,
    split_gpu: Any,
    *,
    te_perms: list[list[int]] | None = None,
) -> dict[str, np.ndarray | float]:
    """Compute canonical 4-speaker logits for real, 20 paired recording perms, zero_eeg, and rev_eeg."""
    model.eval()
    n_tot, k_cands = split_gpu.N, split_gpu.K
    chunk = 512
    perm_slot = split_gpu.eval_perm.detach().cpu().numpy().astype(np.int64)

    embs_l, auds_l, full_real_l = [], [], []
    for s0 in range(0, n_tot, chunk):
        s1 = min(s0 + chunk, n_tot)
        eeg_c = split_gpu.eeg[s0:s1]
        cands_c = [split_gpu.eval_cands[s0:s1, k] for k in range(k_cands)]
        embs_l.append(model.encode({"eeg": eeg_c})["eeg"])
        auds_l.append(torch.stack(model._encode_audio_bands(cands_c), dim=1))
        out_f = model(eeg=eeg_c, audio=cands_c, spk_of_slot=split_gpu.eval_perm[s0:s1])
        full_real_l.append(out_f["logits"].detach().cpu().numpy().astype(np.float64))
    embs = torch.cat(embs_l, dim=0)
    auds = torch.cat(auds_l, dim=0)
    full_real_slot = np.concatenate(full_real_l, axis=0)

    def _canon_from_brain(brain_emb: torch.Tensor) -> tuple[np.ndarray, float]:
        slot_l = []
        max_c = 0.0
        for s0 in range(0, n_tot, chunk):
            s1 = min(s0 + chunk, n_tot)
            eb = brain_emb[s0:s1]
            ab = [auds[s0:s1, k] for k in range(k_cands)]
            lg_c, _ = model.couple_from_encoded_audio_bands(eb, ab)
            max_c = max(max_c, float(torch.max(torch.abs(lg_c)).item()))
            slot_sp = torch.gather(model.spatial_heads["eeg"](eb), 1, split_gpu.eval_perm[s0:s1])
            slot_l.append((lg_c + slot_sp).detach().cpu().numpy().astype(np.float64))
        slot_all = np.concatenate(slot_l, axis=0)
        return _slots_to_canon(slot_all, perm_slot), max_c

    real_canon, _ = _canon_from_brain(embs)
    real_full_canon = _slots_to_canon(full_real_slot, perm_slot)
    max_diff = float(np.max(np.abs(real_canon - real_full_canon)))
    assert max_diff < 1e-4, f"Pre-encoded vs full H1b forward mismatch: {max_diff:.3e}"

    res: dict[str, np.ndarray | float] = {"real": real_canon}
    if te_perms is not None:
        p_arr = np.zeros((len(te_perms), n_tot, 4), dtype=np.float64)
        for pi, p_list in enumerate(te_perms):
            p_t = torch.tensor(p_list, dtype=torch.long, device=split_gpu.device)
            p_arr[pi], _ = _canon_from_brain(embs[p_t])
        res["perms"] = p_arr

        # Exact zero_eeg & time_rev_eeg controls
        z_embs_l, r_embs_l = [], []
        for s0 in range(0, n_tot, chunk):
            s1 = min(s0 + chunk, n_tot)
            eeg_c = split_gpu.eeg[s0:s1]
            z_embs_l.append(model.encode({"eeg": torch.zeros_like(eeg_c)})["eeg"])
            r_embs_l.append(model.encode({"eeg": torch.flip(eeg_c, dims=[1])})["eeg"])
        zero_canon, zero_cmax = _canon_from_brain(torch.cat(z_embs_l, dim=0))
        assert zero_cmax <= 1e-6, f"RefCAADModel zero_eeg couple_logits too large: {zero_cmax:.3e}"
        rev_canon, _ = _canon_from_brain(torch.cat(r_embs_l, dim=0))
        res["zero_eeg"] = zero_canon
        res["rev_eeg"] = rev_canon
        res["zero_couple_max"] = zero_cmax
    return res


def train_eval_h1b_seed(
    *,
    data: dict[str, Any],
    bank: dict[str, Any],
    manifest: dict[str, Any],
    seed: int,
    device: torch.device,
    out_dir: Path,
    epochs: int = 50,
    patience: int = 12,
    batch_size: int = 32,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    save_checkpoints: bool = True,
) -> dict[str, Any]:
    """Train H1b-Causal v2 (`RefCAADModel`) strictly on `train_52` -> `inner_val_12`."""
    h12 = _load_script_module("12_run_official_benchmark.py", "h12_s36")
    h16 = _load_script_module("16_run_wave1_experiments.py", "h16_s36")
    rc24 = _load_script_module("24_train_ref_c.py", "rc24_s36")
    win_subjects = subject_per_window(data)
    n_ch = len(resolve_montage_channels("temporal_6ch_fc_cp"))

    n_total = int(manifest["n_total_windows"])
    n_perm = int(manifest["n_perm"])
    te_real = np.zeros((n_total, 4), dtype=np.float64)
    te_zero = np.zeros((n_total, 4), dtype=np.float64)
    te_rev = np.zeros((n_total, 4), dtype=np.float64)
    te_perms = np.zeros((n_perm, n_total, 4), dtype=np.float64)
    cal_real_list, cal_gidx_list = [], []
    ckpt_hashes: dict[str, str] = {}
    zero_cmax = 0.0

    ckpt_dir = out_dir / "checkpoints" / f"h1b_s{seed}"
    if save_checkpoints:
        ckpt_dir.mkdir(parents=True, exist_ok=True)

    for mf in manifest["folds"]:
        fnum = int(mf["fold"])
        tr_idx = np.asarray(mf["train_gidx"], dtype=np.int64)
        iv_idx = np.asarray(mf["inner_val_gidx"], dtype=np.int64)
        cal_idx = np.asarray(mf["calibration_gidx"], dtype=np.int64)
        te_idx = np.asarray(mf["outer_test_gidx"], dtype=np.int64)

        tr_gpu = h16.MultiViewGPUSplitTensors(data, bank, tr_idx, device, train=True)
        iv_gpu = h16.MultiViewGPUSplitTensors(data, bank, iv_idx, device, train=False)
        cal_gpu = h16.MultiViewGPUSplitTensors(data, bank, cal_idx, device, train=False)
        te_gpu = h16.MultiViewGPUSplitTensors(data, bank, te_idx, device, train=False)

        sampler = SubjectBatchSampler(win_subjects[tr_idx], int(batch_size), seed=int(seed) + fnum)
        _seed_all(h12._mode_seed(int(seed) + fnum, "eeg"))
        model = RefCAADModel(
            n_eeg_ch=n_ch,
            norm_mode="group",
            eeg_backbone="ref_c",
            n_segments=5,
            audio_n_bands=8,
        ).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=float(lr), weight_decay=float(weight_decay))
        sch = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", factor=0.5, patience=5, min_lr=1e-6)

        best_score, best_ep, bad = -9e9, 0, 0
        best_state = copy.deepcopy(model.state_dict())
        for ep in range(1, int(epochs) + 1):
            rc24._run_ref_c_epoch(
                model,
                tr_gpu,
                sampler,
                opt,
                lambda_nce=0.3,
                lambda_rank=0.0,
                nce_tau=1.0,
                rank_margin=0.5,
                w_aux=0.3,
                w_adv=0.3,
                loss_mode="L3",
            )
            vc = rc24._fast_val_contributions(model, iv_gpu, n_shuffle=3, seed=7)
            vscore = float(vc["coupling"])
            sch.step(vscore)
            if vscore > best_score:
                best_score, best_ep, bad = vscore, ep, 0
                best_state = copy.deepcopy(model.state_dict())
            else:
                bad += 1
                if bad >= int(patience):
                    break

        model.load_state_dict(best_state)
        model.eval()
        if save_checkpoints:
            cp = ckpt_dir / f"fold_{fnum:02d}.pt"
            torch.save(best_state, cp)
            ckpt_hashes[f"fold_{fnum:02d}"] = _sha256_file(cp)

        c_ev = _eval_h1b_split_and_controls(model, cal_gpu, te_perms=None)
        t_ev = _eval_h1b_split_and_controls(model, te_gpu, te_perms=mf["outer_test_perms"])
        cal_real_list.append(np.asarray(c_ev["real"], dtype=np.float64))
        cal_gidx_list.append(cal_idx)
        te_real[te_idx] = np.asarray(t_ev["real"], dtype=np.float64)
        te_zero[te_idx] = np.asarray(t_ev["zero_eeg"], dtype=np.float64)
        te_rev[te_idx] = np.asarray(t_ev["rev_eeg"], dtype=np.float64)
        te_perms[:, te_idx, :] = np.asarray(t_ev["perms"], dtype=np.float64)
        zero_cmax = max(zero_cmax, float(t_ev["zero_couple_max"]))

        y_te = data["att_idxs"][te_idx]
        f_acc = float(np.mean(np.argmax(te_real[te_idx], axis=1) == y_te))
        p_acc = float(np.mean([np.mean(np.argmax(te_perms[p, te_idx], axis=1) == y_te) for p in range(n_perm)]))
        logger.info("H1b seed=%d fold=%02d (best_ep=%02d) | te_acc=%.4f | perm_floor=%.4f", seed, fnum, best_ep, f_acc, p_acc)

    y_all = data["att_idxs"]
    tot_acc = float(np.mean(np.argmax(te_real, axis=1) == y_all))
    logger.info("H1b seed=%d DONE | 10s_acc=%.4f | zero_couple_max=%.2e", seed, tot_acc, zero_cmax)

    npz_p = out_dir / f"worker_h1b_s{seed}.npz"
    save_kw: dict[str, Any] = {
        "seed": np.array(int(seed)),
        "te_real": te_real,
        "te_zero": te_zero,
        "te_rev": te_rev,
        "te_perms": te_perms,
        "zero_couple_max": np.array(float(zero_cmax)),
        "ckpt_hashes_json": np.array(json.dumps(ckpt_hashes)),
    }
    for fnum in range(len(cal_real_list)):
        save_kw[f"cal_real_f{fnum}"] = cal_real_list[fnum]
        save_kw[f"cal_gidx_f{fnum}"] = cal_gidx_list[fnum]
    np.savez_compressed(npz_p, **save_kw)
    return {"npz_path": str(npz_p), "acc_10s": tot_acc}


def _scales(arr: np.ndarray, unscaled: tuple[int, ...]) -> np.ndarray:
    sc = np.maximum(np.std(arr.reshape(-1, arr.shape[-1]).astype(np.float64), axis=0), 1e-4)
    for u in unscaled:
        sc[u] = 1.0
    return sc.astype(np.float32)


@torch.no_grad()
def _pred3(net: nn.Module, inputs: tuple[np.ndarray, ...], mode: str, device: torch.device, bs: int = 256) -> dict[str, np.ndarray]:
    net.eval()
    n = len(inputs[0])
    k0 = "joint" if mode == "joint" else "spk"
    out = {k0: np.zeros((n, 4), dtype=np.float64), "hemi": np.zeros((n, 2), dtype=np.float64), "ecc": np.zeros((n, 2), dtype=np.float64)}
    for i0 in range(0, n, bs):
        i1 = min(i0 + bs, n)
        if mode == "eeg":
            o = net(torch.from_numpy(inputs[0][i0:i1]).to(device, non_blocking=True))
        elif mode == "imu":
            o = net(
                torch.from_numpy(inputs[0][i0:i1]).to(device, non_blocking=True),
                torch.from_numpy(inputs[1][i0:i1]).to(device, non_blocking=True),
                has_imu=torch.from_numpy(inputs[2][i0:i1]).to(device, non_blocking=True),
            )
        else:
            o = net(
                torch.from_numpy(inputs[0][i0:i1]).to(device, non_blocking=True),
                torch.from_numpy(inputs[1][i0:i1]).to(device, non_blocking=True),
                torch.from_numpy(inputs[2][i0:i1]).to(device, non_blocking=True),
                has_imu=torch.from_numpy(inputs[3][i0:i1]).to(device, non_blocking=True),
            )
        out[k0][i0:i1] = o["logits_joint" if mode == "joint" else "logits_spk"].detach().cpu().numpy().astype(np.float64)
        out["hemi"][i0:i1] = o["logits_hemi"].detach().cpu().numpy().astype(np.float64)
        out["ecc"][i0:i1] = o["logits_ecc"].detach().cpu().numpy().astype(np.float64)
    return out


def _train_bieeg_single(
    eeg_all: np.ndarray,
    y_all: np.ndarray,
    tr_idx: np.ndarray,
    iv_idx: np.ndarray,
    device: torch.device,
    *,
    epochs: int,
    patience: int,
    batch_size: int,
) -> BilateralSpatialEEGNet:
    yt_r, y_iv = y_all[tr_idx], y_all[iv_idx]
    eeg_net = BilateralSpatialEEGNet(hemi_dim=12, dropout=0.30).to(device)
    dl_e = DataLoader(
        TensorDataset(
            torch.from_numpy(eeg_all[tr_idx]),
            torch.from_numpy(yt_r),
            torch.from_numpy(HEMI_OF_SPK[yt_r]),
            torch.from_numpy(ECC_OF_SPK[yt_r]),
        ),
        batch_size=batch_size,
        shuffle=True,
    )
    opt_e = torch.optim.AdamW(eeg_net.parameters(), lr=1.2e-3, weight_decay=3e-2)
    sch_e = torch.optim.lr_scheduler.CosineAnnealingLR(opt_e, T_max=max(1, epochs), eta_min=6e-5)
    bce, bst, bad = float("inf"), copy.deepcopy(eeg_net.state_dict()), 0
    for _ in range(epochs):
        eeg_net.train()
        for eb, yb, hb, cb in dl_e:
            eb, yb, hb, cb = eb.to(device), yb.to(device), hb.to(device), cb.to(device)
            opt_e.zero_grad(set_to_none=True)
            o = eeg_net(eb)
            loss = F.cross_entropy(o["logits_spk"], yb, label_smoothing=0.05) + 0.4 * (
                0.5 * F.cross_entropy(o["logits_hemi"], hb) + 0.5 * F.cross_entropy(o["logits_ecc"], cb)
            )
            loss.backward()
            nn.utils.clip_grad_norm_(eeg_net.parameters(), 1.0)
            opt_e.step()
        sch_e.step()
        vp = np.clip(_softmax(_pred3(eeg_net, (eeg_all[iv_idx],), "eeg", device)["spk"]), 1e-12, 1.0)
        ce = float(-np.mean(np.log2(vp[np.arange(len(y_iv)), y_iv])))
        if ce < bce - 1e-5:
            bce, bst, bad = ce, copy.deepcopy(eeg_net.state_dict()), 0
        else:
            bad += 1
            if bad >= patience:
                break
    eeg_net.load_state_dict(bst)
    eeg_net.eval()
    return eeg_net


def train_eval_joint_seed(
    *,
    eeg_all: np.ndarray,
    sv2: np.ndarray,
    fv2: np.ndarray,
    has_imu: np.ndarray,
    y_all: np.ndarray,
    manifest: dict[str, Any],
    seed: int,
    device: torch.device,
    out_dir: Path,
    pre_ep_eeg: int = 22,
    pre_ep_imu: int = 38,
    ft_ep: int = 28,
    patience: int = 8,
    batch_size: int = 128,
    save_checkpoints: bool = True,
    also_train_lf_bieeg: bool = False,
) -> dict[str, Any]:
    """Train BiEEG + M1v2 + WarmJoint strictly on `train_52` -> `inner_val_12` + full negative controls."""
    n_total = len(y_all)
    e_te = {c: {"spk": np.zeros((n_total, 4)), "hemi": np.zeros((n_total, 2)), "ecc": np.zeros((n_total, 2))} for c in ("real", "rev_eeg")}
    i_te = {c: {"spk": np.zeros((n_total, 4)), "hemi": np.zeros((n_total, 2)), "ecc": np.zeros((n_total, 2))} for c in ("real", "rev_imu")}
    j_conds = ("real", "zero_both", "zero_eeg", "zero_imu", "shuf_eeg", "shuf_imu", "rev_imu", "rev_eeg")
    j_te = {c: {"joint": np.zeros((n_total, 4)), "hemi": np.zeros((n_total, 2)), "ecc": np.zeros((n_total, 2))} for c in j_conds}
    lf_hemi_te = np.zeros((n_total, 2), dtype=np.float64)
    lf_spk_te = np.zeros((n_total, 4), dtype=np.float64)
    eeg_lf = causal_lowpass_eeg(eeg_all, cutoff_hz=14.0, fs_hz=TARGET_FS, order=4) if also_train_lf_bieeg else None

    e_cal_l, i_cal_l, j_cal_l = [], [], []
    zero_max = 0.0
    ckpt_hashes: dict[str, str] = {}
    ckpt_dir = out_dir / "checkpoints" / f"joint_s{seed}"
    if save_checkpoints:
        ckpt_dir.mkdir(parents=True, exist_ok=True)

    for mf in manifest["folds"]:
        fnum = int(mf["fold"])
        _seed_all(int(seed) + fnum * 1000)
        tr_idx = np.asarray(mf["train_gidx"], dtype=np.int64)
        iv_idx = np.asarray(mf["inner_val_gidx"], dtype=np.int64)
        cal_idx = np.asarray(mf["calibration_gidx"], dtype=np.int64)
        te_idx = np.asarray(mf["outer_test_gidx"], dtype=np.int64)
        perm0 = np.asarray(mf["outer_test_perms"][0], dtype=np.int64)

        tr_iv = tr_idx[has_imu[tr_idx]]
        iv_i = iv_idx[has_imu[iv_idx]]
        if len(tr_iv) == 0:
            tr_iv = tr_idx
        if len(iv_i) == 0:
            iv_i = iv_idx
        ss = _scales(sv2[tr_iv], (SLOW_CHANNELS.index("bias_valid"), SLOW_CHANNELS.index("sample_valid")))
        fs = _scales(fv2[tr_iv], (FAST_CHANNELS.index("sample_valid"),))

        def _sc(idx: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            return (sv2[idx] / ss[None, None, :]).astype(np.float32), (fv2[idx] / fs[None, None, :]).astype(np.float32)

        s_tr, f_tr = _sc(tr_idx)
        s_iv, f_iv = _sc(iv_idx)
        s_ca, f_ca = _sc(cal_idx)
        s_te, f_te = _sc(te_idx)
        s_tr_i, f_tr_i = _sc(tr_iv)
        s_iv_i, f_iv_i = _sc(iv_i)
        yt_r, y_iv, y_ivi = y_all[tr_idx], y_all[iv_idx], y_all[iv_i]
        h_tr, h_iv, h_ca, h_te = [has_imu[x].astype(np.float32) for x in (tr_idx, iv_idx, cal_idx, te_idx)]

        # 1. Pretrain BiEEG on train_52 ONLY
        eeg_net = _train_bieeg_single(eeg_all, y_all, tr_idx, iv_idx, device, epochs=pre_ep_eeg, patience=patience, batch_size=batch_size)
        if also_train_lf_bieeg and eeg_lf is not None:
            lf_net = _train_bieeg_single(eeg_lf, y_all, tr_idx, iv_idx, device, epochs=pre_ep_eeg, patience=patience, batch_size=batch_size)
            lf_p = _pred3(lf_net, (eeg_lf[te_idx],), "eeg", device)
            lf_hemi_te[te_idx], lf_spk_te[te_idx] = lf_p["hemi"], lf_p["spk"]

        # 2. Pretrain M1v2 on train_52 ONLY
        imu_net = DualPathCausalIMUTCN(slow_in_ch=sv2.shape[-1], fast_in_ch=fv2.shape[-1], path_dim=16, embed_dim=16, dropout=0.30).to(device)
        y_ti = y_all[tr_iv]
        dl_i = DataLoader(
            TensorDataset(
                torch.from_numpy(s_tr_i),
                torch.from_numpy(f_tr_i),
                torch.from_numpy(np.ones(len(tr_iv), dtype=np.float32)),
                torch.from_numpy(y_ti),
                torch.from_numpy(HEMI_OF_SPK[y_ti]),
                torch.from_numpy(ECC_OF_SPK[y_ti]),
            ),
            batch_size=batch_size,
            shuffle=True,
        )
        opt_i = torch.optim.AdamW(imu_net.parameters(), lr=1.5e-3, weight_decay=2e-2)
        sch_i = torch.optim.lr_scheduler.CosineAnnealingLR(opt_i, T_max=max(1, pre_ep_imu), eta_min=7.5e-5)
        bce, bst, bad = float("inf"), copy.deepcopy(imu_net.state_dict()), 0
        for _ in range(pre_ep_imu):
            imu_net.train()
            for sb, fb, mb, yb, hb, cb in dl_i:
                sb, fb, mb, yb, hb, cb = sb.to(device), fb.to(device), mb.to(device), yb.to(device), hb.to(device), cb.to(device)
                opt_i.zero_grad(set_to_none=True)
                o = imu_net(sb, fb, has_imu=mb)
                loss = F.cross_entropy(o["logits_spk"], yb, label_smoothing=0.05) + 0.3 * (
                    0.5 * F.cross_entropy(o["logits_hemi"], hb) + 0.5 * F.cross_entropy(o["logits_ecc"], cb)
                )
                loss.backward()
                nn.utils.clip_grad_norm_(imu_net.parameters(), 1.0)
                opt_i.step()
            sch_i.step()
            vp = np.clip(_softmax(_pred3(imu_net, (s_iv_i, f_iv_i, np.ones(len(iv_i), dtype=np.float32)), "imu", device)["spk"]), 1e-12, 1.0)
            ce = float(-np.mean(np.log2(vp[np.arange(len(y_ivi)), y_ivi])))
            if ce < bce - 1e-5:
                bce, bst, bad = ce, copy.deepcopy(imu_net.state_dict()), 0
            else:
                bad += 1
                if bad >= patience:
                    break
        imu_net.load_state_dict(bst)
        imu_net.eval()

        # 3. Warm-start JointTemporalCrossModalNet from fold-local train_52 encoders ONLY
        jnet = JointTemporalCrossModalNet(
            slow_in_ch=sv2.shape[-1], fast_in_ch=fv2.shape[-1], eeg_hemi_dim=12, imu_path_dim=16, token_dim=24, dropout=0.30
        ).to(device)
        jnet.eeg_hemi_enc.load_state_dict(eeg_net.hemi_encoder.state_dict(), strict=True)
        jnet.imu_slow_enc.load_state_dict(imu_net.slow_path.state_dict(), strict=True)
        jnet.imu_fast_enc.load_state_dict(imu_net.fast_path.state_dict(), strict=True)
        enc_params = list(jnet.eeg_hemi_enc.parameters()) + list(jnet.imu_slow_enc.parameters()) + list(jnet.imu_fast_enc.parameters())
        enc_ids = {id(pt) for pt in enc_params}
        head_params = [pt for pt in jnet.parameters() if id(pt) not in enc_ids]
        opt_j = torch.optim.AdamW([{"params": enc_params, "lr": 3e-4}, {"params": head_params, "lr": 1.5e-3}], weight_decay=2e-2)
        sch_j = torch.optim.lr_scheduler.CosineAnnealingLR(opt_j, T_max=max(1, ft_ep), eta_min=5e-5)
        dl_j = DataLoader(
            TensorDataset(
                torch.from_numpy(eeg_all[tr_idx]),
                torch.from_numpy(s_tr),
                torch.from_numpy(f_tr),
                torch.from_numpy(h_tr),
                torch.from_numpy(yt_r),
                torch.from_numpy(HEMI_OF_SPK[yt_r]),
                torch.from_numpy(ECC_OF_SPK[yt_r]),
            ),
            batch_size=batch_size,
            shuffle=True,
        )
        bce, bst, bad = float("inf"), copy.deepcopy(jnet.state_dict()), 0
        for _ in range(ft_ep):
            jnet.train()
            for eb, sb, fb, mb, yb, hb, cb in dl_j:
                eb, sb, fb, mb = eb.to(device), sb.to(device), fb.to(device), mb.to(device)
                yb, hb, cb = yb.to(device), hb.to(device), cb.to(device)
                di = torch.rand(eb.shape[0], device=device) < 0.20
                de = (torch.rand(eb.shape[0], device=device) < 0.15) & (~di)
                opt_j.zero_grad(set_to_none=True)
                o = jnet(eb * (~de).float().view(-1, 1, 1), sb, fb, has_imu=mb * (~di).float())
                loss = F.cross_entropy(o["logits_joint"], yb, label_smoothing=0.05) + 0.25 * F.cross_entropy(o["logits_hemi"], hb) + 0.35 * F.cross_entropy(o["logits_ecc"], cb)
                if torch.any(~de):
                    loss = loss + 0.15 * F.cross_entropy(o["logits_eeg_aux"][~de], yb[~de])
                vi = mb * (~di).float() > 0.5
                if torch.any(vi):
                    loss = loss + 0.15 * F.cross_entropy(o["logits_imu_aux"][vi], yb[vi])
                loss.backward()
                nn.utils.clip_grad_norm_(jnet.parameters(), 1.0)
                opt_j.step()
            sch_j.step()
            vp = np.clip(_softmax(_pred3(jnet, (eeg_all[iv_idx], s_iv, f_iv, h_iv), "joint", device)["joint"]), 1e-12, 1.0)
            ce = float(-np.mean(np.log2(vp[np.arange(len(y_iv)), y_iv])))
            if ce < bce - 1e-5:
                bce, bst, bad = ce, copy.deepcopy(jnet.state_dict()), 0
            else:
                bad += 1
                if bad >= patience:
                    break
        jnet.load_state_dict(bst)
        jnet.eval()

        if save_checkpoints:
            for tag, mod in (("bieeg", eeg_net), ("m1v2", imu_net), ("warmjoint", jnet)):
                cp = ckpt_dir / f"{tag}_fold_{fnum:02d}.pt"
                torch.save(mod.state_dict(), cp)
                ckpt_hashes[f"{tag}_fold_{fnum:02d}"] = _sha256_file(cp)

        # Calibration predictions (untouched 16 contents)
        e_cal_l.append(_pred3(eeg_net, (eeg_all[cal_idx],), "eeg", device))
        i_cal_l.append(_pred3(imu_net, (s_ca, f_ca, h_ca), "imu", device))
        j_cal_l.append(_pred3(jnet, (eeg_all[cal_idx], s_ca, f_ca, h_ca), "joint", device))

        # Outer-test real & all per-modality negative controls
        eeg_te = eeg_all[te_idx]
        eeg_z = np.zeros_like(eeg_te)
        s_z, f_z = np.zeros_like(s_te), np.zeros_like(f_te)
        h_z = np.zeros_like(h_te)
        h_ones = np.ones_like(h_te)
        eeg_rev = np.ascontiguousarray(eeg_te[:, ::-1, :])
        s_rev, f_rev = np.ascontiguousarray(s_te[:, ::-1, :]), np.ascontiguousarray(f_te[:, ::-1, :])

        pe_real = _pred3(eeg_net, (eeg_te,), "eeg", device)
        pe_zero = _pred3(eeg_net, (eeg_z[:4],), "eeg", device)
        pe_rev = _pred3(eeg_net, (eeg_rev,), "eeg", device)
        pi_real = _pred3(imu_net, (s_te, f_te, h_te), "imu", device)
        pi_zero = _pred3(imu_net, (s_z[:4], f_z[:4], h_ones[:4]), "imu", device)
        pi_rev = _pred3(imu_net, (s_rev, f_rev, h_te), "imu", device)

        pj_map = {
            "real": _pred3(jnet, (eeg_te, s_te, f_te, h_te), "joint", device),
            "zero_both": _pred3(jnet, (eeg_z, s_z, f_z, h_ones), "joint", device),
            "zero_eeg": _pred3(jnet, (eeg_z, s_te, f_te, h_te), "joint", device),
            "zero_imu": _pred3(jnet, (eeg_te, s_z, f_z, h_z), "joint", device),
            "shuf_eeg": _pred3(jnet, (eeg_te[perm0], s_te, f_te, h_te), "joint", device),
            "shuf_imu": _pred3(jnet, (eeg_te, s_te[perm0], f_te[perm0], h_te[perm0]), "joint", device),
            "rev_imu": _pred3(jnet, (eeg_te, s_rev, f_rev, h_te), "joint", device),
            "rev_eeg": _pred3(jnet, (eeg_rev, s_te, f_te, h_te), "joint", device),
        }
        # Verify exact zero-input invariance & paired-permutation index equivalence
        z_cur = max(
            float(np.max(np.abs(pj_map["zero_both"]["joint"]))),
            float(np.max(np.abs(pe_zero["spk"]))),
            float(np.max(np.abs(pi_zero["spk"]))),
        )
        assert z_cur <= 1e-6, f"Zero-input bias leak detected: {z_cur:.3e}"
        zero_max = max(zero_max, z_cur)
        if fnum == 0:
            pj_p0 = _pred3(jnet, (eeg_te[perm0], s_te[perm0], f_te[perm0], h_te[perm0]), "joint", device)["joint"]
            assert float(np.max(np.abs(pj_p0 - pj_map["real"]["joint"][perm0]))) < 1e-4

        for k in ("spk", "hemi", "ecc"):
            e_te["real"][k][te_idx] = pe_real[k]
            e_te["rev_eeg"][k][te_idx] = pe_rev[k]
            i_te["real"][k][te_idx] = pi_real[k]
            i_te["rev_imu"][k][te_idx] = pi_rev[k]
        for cname, pd_c in pj_map.items():
            for k in ("joint", "hemi", "ecc"):
                j_te[cname][k][te_idx] = pd_c[k]

    m_v = has_imu
    logger.info(
        "Joint seed=%d DONE | warm_joint_af=%.4f | bieeg=%.4f | m1v2=%.4f | zero_max=%.2e",
        seed,
        float(np.mean(np.argmax(j_te["real"]["joint"][m_v], axis=1) == y_all[m_v])),
        float(np.mean(np.argmax(e_te["real"]["spk"][m_v], axis=1) == y_all[m_v])),
        float(np.mean(np.argmax(i_te["real"]["spk"][m_v], axis=1) == y_all[m_v])),
        zero_max,
    )

    npz_p = out_dir / f"worker_joint_s{seed}.npz"
    save_kw: dict[str, Any] = {
        "seed": np.array(int(seed)),
        "zero_max": np.array(float(zero_max)),
        "ckpt_hashes_json": np.array(json.dumps(ckpt_hashes)),
        "also_train_lf_bieeg": np.array(bool(also_train_lf_bieeg)),
        "lf_hemi_te": lf_hemi_te,
        "lf_spk_te": lf_spk_te,
    }
    for c in ("real", "rev_eeg"):
        for k in ("spk", "hemi", "ecc"):
            save_kw[f"e_te_{c}_{k}"] = e_te[c][k]
    for c in ("real", "rev_imu"):
        for k in ("spk", "hemi", "ecc"):
            save_kw[f"i_te_{c}_{k}"] = i_te[c][k]
    for c in j_conds:
        for k in ("joint", "hemi", "ecc"):
            save_kw[f"j_te_{c}_{k}"] = j_te[c][k]
    for fnum in range(len(e_cal_l)):
        for k in ("spk", "hemi", "ecc"):
            save_kw[f"e_cal_f{fnum}_{k}"] = e_cal_l[fnum][k]
            save_kw[f"i_cal_f{fnum}_{k}"] = i_cal_l[fnum][k]
        for k in ("joint", "hemi", "ecc"):
            save_kw[f"j_cal_f{fnum}_{k}"] = j_cal_l[fnum][k]
    np.savez_compressed(npz_p, **save_kw)
    return {"npz_path": str(npz_p)}


def _try_load_or_extract_gaze_diagnostics(
    subjects: np.ndarray,
    trial_names: np.ndarray,
    win_pos: np.ndarray,
    cache_dir: Path,
    out_dir: Path,
    fetch_gaze: bool = False,
) -> tuple[bool, np.ndarray, np.ndarray]:
    """Load cached diagnostic Tobii gaze summaries or extract from local/HF gaze parquets."""
    n = len(subjects)
    cached_candidates = [
        out_dir / "stage3_6_gaze_diagnostics.npz",
        Path("/kaggle/working/stage3_0_complementarity_audit/stage3_0_gaze_diagnostics.npz"),
    ]
    for cp in cached_candidates:
        if cp.exists():
            zg = np.load(cp, allow_pickle=True)
            if len(zg["gaze_az_head_mean_deg"]) == n:
                return True, zg["gaze_az_head_mean_deg"].astype(np.float64), zg["gaze_valid_frac"].astype(np.float64)

    # Check whether gaze parquets exist in local HF snapshot cache (or prefetch gently via snapshot_download)
    snaps = sorted(cache_dir.glob("**/snapshots/*/data/gaze"))
    if not snaps and fetch_gaze and os.environ.get("HF_HUB_OFFLINE", "0") != "1":
        try:
            from huggingface_hub import snapshot_download

            tok = resolve_hf_token()
            logger.info("Prefetching data/gaze/** via single snapshot_download for forensic gaze strata...")
            snapshot_download(
                repo_id=DEFAULT_REPO_ID,
                repo_type="dataset",
                revision=PINNED_REVISION,
                cache_dir=str(cache_dir),
                allow_patterns=["data/gaze/**"],
                max_workers=3,
                token=tok,
            )
            snaps = sorted(cache_dir.glob("**/snapshots/*/data/gaze"))
        except Exception as exc:
            logger.warning("Skipping optional Tobii gaze download (%s); reporting IMU motion strata only.", exc)
            return False, np.full(n, np.nan), np.zeros(n)

    if not snaps:
        return False, np.full(n, np.nan), np.zeros(n)

    gaze_root = snaps[-1]
    order = np.lexsort((win_pos, np.arange(n) // 5))
    w_per_tr = int(len(np.unique(win_pos)))
    n_tr = n // w_per_tr
    g_az = np.full(n, np.nan, dtype=np.float64)
    g_vf = np.zeros(n, dtype=np.float64)

    def _one_trial(ti: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        idxs = order[ti * w_per_tr : (ti + 1) * w_per_tr]
        sid = f"S{int(subjects[idxs[0]]):02d}"
        tid = str(trial_names[idxs[0]])
        az_w = np.full(w_per_tr, np.nan, dtype=np.float64)
        vf_w = np.zeros(w_per_tr, dtype=np.float64)
        gp = gaze_root / f"subject={sid}" / f"trial={tid}.parquet"
        if not gp.exists():
            return idxs, az_w, vf_w
        try:
            tinfo = parse_timing_json(load_timing_json(sid, tid, cache_dir=cache_dir))
            df = pd.read_parquet(gp)
            if "t" not in df.columns or len(df) < 10:
                return idxs, az_w, vf_w
            df = df[np.isfinite(df["t"].to_numpy(dtype=np.float64))].sort_values("t", kind="mergesort")
            t_rel = df["t"].to_numpy(dtype=np.float64) - float(tinfo.gaze_trim_sec or 0.0)
            if "gaze3d_x" in df.columns and "gaze3d_z" in df.columns:
                gx, gz = df["gaze3d_x"].to_numpy(dtype=np.float64), df["gaze3d_z"].to_numpy(dtype=np.float64)
                ok = np.isfinite(gx) & np.isfinite(gz) & (np.abs(gz) > 1e-6)
                az = np.where(ok, np.degrees(np.arctan2(gx, gz)), np.nan)
            elif "gaze2d_x" in df.columns:
                g2 = df["gaze2d_x"].to_numpy(dtype=np.float64)
                az = np.where(np.isfinite(g2), (g2 - 0.5) * 82.0, np.nan)
            else:
                return idxs, az_w, vf_w
            for wp in range(w_per_tr):
                t0 = wp * 5.0
                mw = (t_rel >= t0) & (t_rel < t0 + 10.0)
                if np.any(mw):
                    az_sub = az[mw]
                    fin = np.isfinite(az_sub)
                    vf_w[wp] = float(np.mean(fin))
                    if np.any(fin):
                        az_w[wp] = float(np.mean(az_sub[fin]))
        except Exception:
            pass
        return idxs, az_w, vf_w

    with ThreadPoolExecutor(max_workers=8) as pool:
        for idxs, az_w, vf_w in pool.map(_one_trial, range(n_tr)):
            g_az[idxs] = az_w
            g_vf[idxs] = vf_w

    if int(np.sum(g_vf >= 0.5)) == 0:
        return False, g_az, g_vf
    np.savez_compressed(out_dir / "stage3_6_gaze_diagnostics.npz", gaze_az_head_mean_deg=g_az, gaze_valid_frac=g_vf)
    return True, g_az, g_vf


def archive_pinned_audio_layout(cache_dir: Path, out_dir: Path) -> dict[str, Any]:
    """Archive exact raw `metadata/audio_layout.json` + SHA-256 hash and reconcile speaker angles."""
    snaps = sorted(cache_dir.glob("**/snapshots/*/metadata/audio_layout.json"))
    if snaps:
        src_p = snaps[-1]
    else:
        src_p = download_hf_file("metadata/audio_layout.json", cache_dir=cache_dir, revision=PINNED_REVISION)
    raw_bytes = src_p.read_bytes()
    sha = _sha256_bytes(raw_bytes)
    dst_p = out_dir / "pinned_audio_layout.json"
    dst_p.write_bytes(raw_bytes)
    parsed = json.loads(raw_bytes.decode("utf-8"))
    return {
        "source_relpath": "metadata/audio_layout.json",
        "pinned_revision": PINNED_REVISION,
        "sha256": sha,
        "archived_path": str(dst_p),
        "raw_parsed": parsed,
        "model_canonical_mapping": {
            "0 (Speaker 1)": {"hemi": "Left (0)", "position": "Outer (1)"},
            "1 (Speaker 2)": {"hemi": "Left (0)", "position": "Inner (0)"},
            "2 (Speaker 3)": {"hemi": "Right (1)", "position": "Inner (0)"},
            "3 (Speaker 4)": {"hemi": "Right (1)", "position": "Outer (1)"},
        },
    }


def fit_and_evaluate_confirmatory_system(
    *,
    manifest: dict[str, Any],
    y_all: np.ndarray,
    has_imu: np.ndarray,
    trial_ids: np.ndarray,
    win_pos: np.ndarray,
    content_tid: np.ndarray,
    subjects: np.ndarray,
    h1b_cal: dict[int, np.ndarray],
    h1b_te: dict[str, np.ndarray],
    e_cal: dict[int, dict[str, np.ndarray]],
    e_te: dict[str, dict[str, np.ndarray]],
    i_cal: dict[int, dict[str, np.ndarray]],
    i_te: dict[str, dict[str, np.ndarray]],
    j_cal: dict[int, dict[str, np.ndarray]],
    j_te: dict[str, dict[str, np.ndarray]],
    r_cal: dict[int, dict[str, np.ndarray]],
    r_te: dict[str, dict[str, np.ndarray]],
    n_boot: int = 2000,
) -> dict[str, Any]:
    """Fit calibration/fusion strictly on mutually-untouched `calibration_16` and run full audit."""
    n_total = len(y_all)
    n_perm = int(manifest["n_perm"])
    n_folds = len(manifest["folds"])

    # Fit per-fold temperatures and factorized fusion parameters ONLY on calibration_16
    fold_params: dict[int, dict[str, Any]] = {}
    for mf in manifest["folds"]:
        fnum = int(mf["fold"])
        cal_idx = np.asarray(mf["calibration_gidx"], dtype=np.int64)
        yc = y_all[cal_idx]
        yh_c = HEMI_OF_SPK[yc].astype(np.float64)
        ye_c = ECC_OF_SPK[yc].astype(np.float64)

        tau_h1b = _fit_temp(h1b_cal[fnum], yc)
        tau_wj = _fit_temp(j_cal[fnum]["joint"], yc)
        w_h1b_wj = _fit_4_w([h1b_cal[fnum], j_cal[fnum]["joint"]], yc)

        # Audio-free factorized ensemble weights (WarmJoint, BiEEG, M1v2, RichEEG96)
        ch_af = [x[fnum]["hemi"][:, 1] - x[fnum]["hemi"][:, 0] for x in (j_cal, e_cal, i_cal, r_cal)]
        ce_af = [x[fnum]["ecc"][:, 1] - x[fnum]["ecc"][:, 0] for x in (j_cal, e_cal, i_cal, r_cal)]
        wh_af, we_af = _fit_bin_w(ch_af, yh_c), _fit_bin_w(ce_af, ye_c)
        f4c_af = _fac4(sum(wh_af[i] * ch_af[i] for i in range(4)), sum(we_af[i] * ce_af[i] for i in range(4)))
        c4_af = [j_cal[fnum]["joint"], e_cal[fnum]["spk"], i_cal[fnum]["spk"], r_cal[fnum]["spk"], f4c_af]
        w4_af = _fit_4_w(c4_af, yc)

        # Full audio-backed factorized stack weights (H1b 3-seed + WarmJoint + BiEEG + M1v2 + RichEEG96)
        hdc, edc = _marg(h1b_cal[fnum])
        ch_ab = [hdc] + ch_af
        ce_ab = [edc] + ce_af
        wh_ab, we_ab = _fit_bin_w(ch_ab, yh_c), _fit_bin_w(ce_ab, ye_c)
        f4c_ab = _fac4(sum(wh_ab[i] * ch_ab[i] for i in range(5)), sum(we_ab[i] * ce_ab[i] for i in range(5)))
        c4_ab = [h1b_cal[fnum], j_cal[fnum]["joint"], e_cal[fnum]["spk"], i_cal[fnum]["spk"], r_cal[fnum]["spk"], f4c_ab]
        w4_ab = _fit_4_w(c4_ab, yc)

        fold_params[fnum] = {
            "tau_h1b": tau_h1b,
            "tau_wj": tau_wj,
            "w_h1b_wj": w_h1b_wj,
            "wh_af": wh_af, "we_af": we_af, "w4_af": w4_af,
            "wh_ab": wh_ab, "we_ab": we_ab, "w4_ab": w4_ab,
        }

    def _apply_frozen_models(
        h_lg: np.ndarray,
        j_d: dict[str, np.ndarray],
        e_d: dict[str, np.ndarray],
        i_d: dict[str, np.ndarray],
        r_d: dict[str, np.ndarray],
    ) -> dict[str, np.ndarray]:
        p_h1b = np.zeros((n_total, 4), dtype=np.float64)
        p_wj_af = np.zeros((n_total, 4), dtype=np.float64)
        p_af_ens = np.zeros((n_total, 4), dtype=np.float64)
        p_h1b_wj = np.zeros((n_total, 4), dtype=np.float64)
        p_full = np.zeros((n_total, 4), dtype=np.float64)
        for mf in manifest["folds"]:
            fnum = int(mf["fold"])
            te_idx = np.asarray(mf["outer_test_gidx"], dtype=np.int64)
            fp = fold_params[fnum]
            ht = h_lg[te_idx]
            jt = j_d["joint"][te_idx]
            p_h1b[te_idx] = _softmax(fp["tau_h1b"] * ht)
            p_wj_af[te_idx] = _softmax(fp["tau_wj"] * jt)
            p_h1b_wj[te_idx] = _softmax(fp["w_h1b_wj"][0] * ht + fp["w_h1b_wj"][1] * jt)

            th_af = [x["hemi"][te_idx, 1] - x["hemi"][te_idx, 0] for x in (j_d, e_d, i_d, r_d)]
            te_af = [x["ecc"][te_idx, 1] - x["ecc"][te_idx, 0] for x in (j_d, e_d, i_d, r_d)]
            f4t_af = _fac4(sum(fp["wh_af"][k] * th_af[k] for k in range(4)), sum(fp["we_af"][k] * te_af[k] for k in range(4)))
            t4_af = [jt, e_d["spk"][te_idx], i_d["spk"][te_idx], r_d["spk"][te_idx], f4t_af]
            p_af_ens[te_idx] = _softmax(sum(fp["w4_af"][k] * t4_af[k] for k in range(5)))

            hdt, edt = _marg(ht)
            th_ab, te_ab = [hdt] + th_af, [edt] + te_af
            f4t_ab = _fac4(sum(fp["wh_ab"][k] * th_ab[k] for k in range(5)), sum(fp["we_ab"][k] * te_ab[k] for k in range(5)))
            t4_ab = [ht, jt, e_d["spk"][te_idx], i_d["spk"][te_idx], r_d["spk"][te_idx], f4t_ab]
            p_full[te_idx] = _softmax(sum(fp["w4_ab"][k] * t4_ab[k] for k in range(6)))

        return {
            "H1b_3Seed": p_h1b,
            "AUDIO_FREE_WarmJoint": p_wj_af,
            "AUDIO_FREE_Ens_Factorized": p_af_ens,
            "H1b_plus_WarmJoint": p_h1b_wj,
            "STAGE3_6_FULL_FACTORIZED": p_full,
        }

    # 1. Real evaluation
    real_probs = _apply_frozen_models(h1b_te["real"], j_te["real"], e_te["real"], i_te["real"], r_te["real"])

    def _perm_dict(d: dict[str, np.ndarray], perm_map: np.ndarray) -> dict[str, np.ndarray]:
        return {k: v[perm_map] for k, v in d.items()}

    def _zero_dict(d: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        return {k: np.zeros_like(v) for k, v in d.items()}

    # Build global test-permutation index map per p=0..n_perm-1
    global_perms = np.zeros((n_perm, n_total), dtype=np.int64)
    for mf in manifest["folds"]:
        te_idx = np.asarray(mf["outer_test_gidx"], dtype=np.int64)
        for p in range(n_perm):
            global_perms[p, te_idx] = te_idx[np.asarray(mf["outer_test_perms"][p], dtype=np.int64)]

    # 2. Exact MAESTRO 20-Permutation Paired Recording Null across FULL STACK
    perm_accs_8000: dict[str, list[float]] = {k: [] for k in ("H1b_3Seed", "H1b_plus_WarmJoint", "STAGE3_6_FULL_FACTORIZED")}
    perm_accs_7990: dict[str, list[float]] = {k: [] for k in ("H1b_3Seed", "H1b_plus_WarmJoint", "STAGE3_6_FULL_FACTORIZED")}
    perm_win_corr_mean_8000: dict[str, np.ndarray] = {k: np.zeros(n_total, dtype=np.float64) for k in perm_accs_8000}
    for p in range(n_perm):
        gp = global_perms[p]
        pp = _apply_frozen_models(
            h1b_te["perms"][p],
            _perm_dict(j_te["real"], gp),
            _perm_dict(e_te["real"], gp),
            _perm_dict(i_te["real"], gp),
            _perm_dict(r_te["real"], gp),
        )
        for mk in perm_accs_8000:
            ok_p = (np.argmax(pp[mk], axis=1) == y_all).astype(np.float64)
            perm_accs_8000[mk].append(float(np.mean(ok_p)))
            perm_accs_7990[mk].append(float(np.mean(ok_p[has_imu])))
            perm_win_corr_mean_8000[mk] += ok_p / float(n_perm)

    # 3. Full-Stack Per-Modality Negative Controls
    gp0 = global_perms[0]
    ctrl_configs = {
        "zero_both": (h1b_te["zero_eeg"], j_te["zero_both"], _zero_dict(e_te["real"]), _zero_dict(i_te["real"]), r_te["zero_eeg"]),
        "zero_eeg": (h1b_te["zero_eeg"], j_te["zero_eeg"], _zero_dict(e_te["real"]), i_te["real"], r_te["zero_eeg"]),
        "zero_imu": (h1b_te["real"], j_te["zero_imu"], e_te["real"], _zero_dict(i_te["real"]), r_te["real"]),
        "shuffled_eeg": (h1b_te["perms"][0], j_te["shuf_eeg"], _perm_dict(e_te["real"], gp0), i_te["real"], _perm_dict(r_te["real"], gp0)),
        "shuffled_imu": (h1b_te["real"], j_te["shuf_imu"], e_te["real"], _perm_dict(i_te["real"], gp0), r_te["real"]),
        "time_rev_imu": (h1b_te["real"], j_te["rev_imu"], e_te["real"], i_te["rev_imu"], r_te["real"]),
        "time_rev_eeg": (h1b_te["rev_eeg"], j_te["rev_eeg"], e_te["rev_eeg"], i_te["real"], r_te["rev_eeg"]),
    }
    ctrl_results: dict[str, dict[str, float]] = {}
    for cname, (hc, jc, ec, ic, rc) in ctrl_configs.items():
        cp = _apply_frozen_models(hc, jc, ec, ic, rc)
        ctrl_results[cname] = {
            mk: round(float(np.mean(np.argmax(cp[mk][has_imu], axis=1) == y_all[has_imu])), 4)
            for mk in ("H1b_3Seed", "AUDIO_FREE_WarmJoint", "AUDIO_FREE_Ens_Factorized", "H1b_plus_WarmJoint", "STAGE3_6_FULL_FACTORIZED")
        }
        ctrl_results[cname]["STAGE3_6_FULL_8000"] = round(float(np.mean(np.argmax(cp["STAGE3_6_FULL_FACTORIZED"], axis=1) == y_all)), 4)

    # 4. Headline & Spatial Task Metrics + 95% Content-Cluster & Subject-Cluster CIs
    m = has_imu
    ym, gm, sm = y_all[m], content_tid[m], subjects[m]
    headline: dict[str, Any] = {}
    for mk, pr in real_probs.items():
        ok_7990 = (np.argmax(pr[m], axis=1) == ym).astype(np.float64)
        ok_8000 = (np.argmax(pr, axis=1) == y_all).astype(np.float64)
        acc7, lo7, hi7 = cluster_bootstrap_ci(ok_7990, gm, n_boot=n_boot, seed=42)
        acc8, lo8, hi8 = cluster_bootstrap_ci(ok_8000, content_tid, n_boot=n_boot, seed=42)
        acc30, ok30, idx30 = eval_30s_overlap_agg(pr, y_all, trial_ids, win_pos)
        _, lo30, hi30 = cluster_bootstrap_ci(ok30, content_tid[idx30], n_boot=n_boot, seed=43)
        ce_b = float(np.mean(-np.log2(np.clip(pr[m], 1e-12, 1.0)[np.arange(int(np.sum(m))), ym])))
        br = _brier_multiclass(pr[m], ym)

        # Marginal spatial tasks (Hemisphere & Position/Eccentricity) with content- & subject-cluster CIs
        ok_h = ((pr[m, 2] + pr[m, 3] >= 0.5).astype(np.int64) == HEMI_OF_SPK[ym]).astype(np.float64)
        ok_e = ((pr[m, 0] + pr[m, 3] >= 0.5).astype(np.int64) == ECC_OF_SPK[ym]).astype(np.float64)
        ah, loh_c, hih_c = cluster_bootstrap_ci(ok_h, gm, n_boot=n_boot, seed=51)
        _, loh_s, hih_s = cluster_bootstrap_ci(ok_h, sm, n_boot=n_boot, seed=52)
        ae, loe_c, hie_c = cluster_bootstrap_ci(ok_e, gm, n_boot=n_boot, seed=53)
        _, loe_s, hie_s = cluster_bootstrap_ci(ok_e, sm, n_boot=n_boot, seed=54)

        headline[mk] = {
            "acc_10s_7990": round(acc7, 4),
            "acc_10s_7990_ci95_content": [round(lo7, 4), round(hi7, 4)],
            "acc_10s_8000": round(acc8, 4),
            "acc_10s_8000_ci95_content": [round(lo8, 4), round(hi8, 4)],
            "acc_30s_overlap_agg_1600": round(acc30, 4),
            "acc_30s_ci95_content": [round(lo30, 4), round(hi30, 4)],
            "ce_bits_7990": round(ce_b, 5),
            "brier_7990": round(br, 5),
            "hemi_acc": round(ah, 4),
            "hemi_ci95_content": [round(loh_c, 4), round(hih_c, 4)],
            "hemi_ci95_subject": [round(loh_s, 4), round(hih_s, 4)],
            "ecc_pos_acc": round(ae, 4),
            "ecc_ci95_content": [round(loe_c, 4), round(hie_c, 4)],
            "ecc_ci95_subject": [round(loe_s, 4), round(hie_s, 4)],
        }

    # Branch spatial CIs (BiEEG, M1v2, RichEEG96, WarmJoint direct heads)
    branch_spatial: dict[str, Any] = {}
    for bname, bd, k4 in (
        ("BiEEG_5Seed", e_te["real"], "spk"),
        ("M1v2_5Seed", i_te["real"], "spk"),
        ("RichEEG96_52tr", r_te["real"], "spk"),
        ("WarmJoint_5Seed_Heads", j_te["real"], "joint"),
    ):
        o4 = (np.argmax(bd[k4][m], axis=1) == ym).astype(np.float64)
        oh = (np.argmax(bd["hemi"][m], axis=1) == HEMI_OF_SPK[ym]).astype(np.float64)
        oe = (np.argmax(bd["ecc"][m], axis=1) == ECC_OF_SPK[ym]).astype(np.float64)
        a4, l4, h4 = cluster_bootstrap_ci(o4, gm, n_boot=n_boot, seed=61)
        ah, lh, hh = cluster_bootstrap_ci(oh, gm, n_boot=n_boot, seed=62)
        ae, le, he = cluster_bootstrap_ci(oe, gm, n_boot=n_boot, seed=63)
        branch_spatial[bname] = {
            "acc_4spk": round(a4, 4), "ci95_4spk": [round(l4, 4), round(h4, 4)],
            "acc_hemi": round(ah, 4), "ci95_hemi": [round(lh, 4), round(hh, 4)],
            "acc_pos": round(ae, 4), "ci95_pos": [round(le, 4), round(he, 4)],
        }

    # Paired deltas & MAESTRO recording contribution CIs
    ok_h1b_8 = (np.argmax(real_probs["H1b_3Seed"], axis=1) == y_all).astype(np.float64)
    ok_hwj_8 = (np.argmax(real_probs["H1b_plus_WarmJoint"], axis=1) == y_all).astype(np.float64)
    ok_full_8 = (np.argmax(real_probs["STAGE3_6_FULL_FACTORIZED"], axis=1) == y_all).astype(np.float64)
    d_full_h1b, l_fh, h_fh = cluster_bootstrap_ci((ok_full_8 - ok_h1b_8)[m], gm, n_boot=n_boot, seed=71)
    d_hwj_h1b, l_wh, h_wh = cluster_bootstrap_ci((ok_hwj_8 - ok_h1b_8)[m], gm, n_boot=n_boot, seed=72)

    maestro_benchmark: dict[str, Any] = {}
    for mk, ok_real_8 in (
        ("H1b_3Seed", ok_h1b_8),
        ("H1b_plus_WarmJoint", ok_hwj_8),
        ("STAGE3_6_FULL_FACTORIZED", ok_full_8),
    ):
        contrib_vec_8 = ok_real_8 - perm_win_corr_mean_8000[mk]
        c8, lc8, hc8 = cluster_bootstrap_ci(contrib_vec_8, content_tid, n_boot=n_boot, seed=81)
        c7, lc7, hc7 = cluster_bootstrap_ci(contrib_vec_8[m], gm, n_boot=n_boot, seed=82)
        maestro_benchmark[mk] = {
            "raw_10s_acc_8000": round(float(np.mean(ok_real_8)), 4),
            "permuted_recording_floor_8000_mean": round(float(np.mean(perm_accs_8000[mk])), 4),
            "permuted_recording_floor_8000_std": round(float(np.std(perm_accs_8000[mk])), 4),
            "recording_contribution_8000": round(c8, 4),
            "recording_contribution_8000_ci95_content": [round(lc8, 4), round(hc8, 4)],
            "raw_10s_acc_7990": round(float(np.mean(ok_real_8[m])), 4),
            "permuted_recording_floor_7990_mean": round(float(np.mean(perm_accs_7990[mk])), 4),
            "recording_contribution_7990": round(c7, 4),
            "recording_contribution_7990_ci95_content": [round(lc7, 4), round(hc7, 4)],
        }

    return {
        "real_probs": real_probs,
        "headline": headline,
        "branch_spatial": branch_spatial,
        "maestro_recording_null_benchmark": maestro_benchmark,
        "negative_controls": ctrl_results,
        "paired_deltas_7990": {
            "STAGE3_6_FULL_minus_H1b_3Seed": {"delta": round(d_full_h1b, 4), "ci95_content": [round(l_fh, 4), round(h_fh, 4)]},
            "H1b_plus_WarmJoint_minus_H1b_3Seed": {"delta": round(d_hwj_h1b, 4), "ci95_content": [round(l_wh, 4), round(h_wh, 4)]},
        },
        "fold_fusion_weights": {
            str(f): {k: (v.tolist() if isinstance(v, np.ndarray) else float(v)) for k, v in fp.items()}
            for f, fp in fold_params.items()
        },
    }


def compute_motion_and_gaze_strata_cis(
    *,
    real_probs: dict[str, np.ndarray],
    e_hemi: np.ndarray,
    lf_hemi: np.ndarray | None,
    y_all: np.ndarray,
    has_imu: np.ndarray,
    stat_frac: np.ndarray,
    has_gaze: bool,
    g_az: np.ndarray,
    g_vf: np.ndarray,
    content_tid: np.ndarray,
    trial_ids: np.ndarray,
    n_boot: int = 2000,
) -> list[dict[str, Any]]:
    """Compute motion & Tobii gaze strata accuracies with content- & trial-cluster 95% CIs."""
    yh = HEMI_OF_SPK[y_all]
    strata: list[tuple[str, np.ndarray]] = [
        ("ALL_VALID_IMU", has_imu.copy()),
        ("Active_Head_Moving (stat<0.70)", has_imu & (stat_frac < 0.70)),
        ("Moderate_Motion (0.70<=stat<0.95)", has_imu & (stat_frac >= 0.70) & (stat_frac < 0.95)),
        ("Head_STILL (stat>=0.95)", has_imu & (stat_frac >= 0.95)),
    ]
    if has_gaze:
        g_ok = g_vf >= 0.5
        strata.extend([
            ("Head_STILL & Eye_CENTERED (|gaze|<8°)", has_imu & (stat_frac >= 0.95) & g_ok & (np.abs(g_az) < 8.0)),
            ("Eye_ECCENTRIC (|gaze|>=12°)", has_imu & g_ok & (np.abs(g_az) >= 12.0)),
        ])

    rows: list[dict[str, Any]] = []
    p_h1b = real_probs["H1b_3Seed"]
    p_wj = real_probs["AUDIO_FREE_WarmJoint"]
    p_full = real_probs["STAGE3_6_FULL_FACTORIZED"]
    for sname, sm in strata:
        cnt = int(np.sum(sm))
        if cnt < 5:
            continue
        gc, gt = content_tid[sm], trial_ids[sm]

        def _ci_pair(ok_v: np.ndarray) -> dict[str, Any]:
            m_obs, lc, hc = cluster_bootstrap_ci(ok_v, gc, n_boot=n_boot, seed=91)
            _, lt, ht = cluster_bootstrap_ci(ok_v, gt, n_boot=n_boot, seed=92)
            return {"acc": round(m_obs, 4), "ci95_content": [round(lc, 4), round(hc, 4)], "ci95_trial": [round(lt, 4), round(ht, 4)]}

        row: dict[str, Any] = {
            "stratum": sname,
            "n_windows": cnt,
            "H1b_hemi": _ci_pair(((p_h1b[sm, 2] + p_h1b[sm, 3] >= 0.5).astype(np.int64) == yh[sm]).astype(np.float64)),
            "BiEEG_hemi": _ci_pair((np.argmax(e_hemi[sm], axis=1) == yh[sm]).astype(np.float64)),
            "WarmJoint_AF_4spk": _ci_pair((np.argmax(p_wj[sm], axis=1) == y_all[sm]).astype(np.float64)),
            "FULL_4spk": _ci_pair((np.argmax(p_full[sm], axis=1) == y_all[sm]).astype(np.float64)),
        }
        if lf_hemi is not None:
            row["BiEEG_LF14Hz_hemi"] = _ci_pair((np.argmax(lf_hemi[sm], axis=1) == yh[sm]).astype(np.float64))
        rows.append(row)
    return rows


def format_confirmatory_report(
    *,
    manifest: dict[str, Any],
    manifest_sha: str,
    audio_probe_acc: float,
    layout_info: dict[str, Any],
    eval_res: dict[str, Any],
    strata_rows: list[dict[str, Any]],
    h1b_seeds: list[int],
    joint_seeds: list[int],
    zero_couple_max: float,
    zero_af_max: float,
) -> str:
    """Format the scientifically scoped Stage 3.6 Confirmatory Freeze Markdown report."""
    hl = eval_res["headline"]
    mb = eval_res["maestro_recording_null_benchmark"]
    nc = eval_res["negative_controls"]
    pd_fh = eval_res["paired_deltas_7990"]["STAGE3_6_FULL_minus_H1b_3Seed"]
    pd_wh = eval_res["paired_deltas_7990"]["H1b_plus_WarmJoint_minus_H1b_3Seed"]
    f0 = manifest["folds"][0]["n_contents"]

    lines = [
        "# Stage 3.6: Split-Locked Confirmatory Freeze & Full-Stack Recording-Permutation Audit",
        "",
        "## 1. Protocol & Scope Statement (Zero-Leakage Uniform 4-Way Split)",
        f"- **Evaluation Scope**: 5-fold **within-subject content-disjoint** generalization on MAESTRO (`{manifest['pinned_revision'][:12]}`). Does **not** claim unseen-subject (LOSO) or new-room generalization.",
        f"- **Predetermined Uniform Split (`{f0['train']} / {f0['inner_val']} / {f0['calibration']} / {f0['outer_test']}` contents per fold, SHA-256 `{manifest_sha[:16]}...`)**:",
        f"  - **`train` (`{f0['train']}` contents)**: Exclusively trains **all** components (`H1b` seeds `{h1b_seeds}`, `BiEEG` + `M1v2` + `WarmJoint` seeds `{joint_seeds}`, and `RichEEG96` scaler/logistic heads).",
        f"  - **`inner_val` (`{f0['inner_val']}` contents)**: Neural checkpoint selection only (`RichEEG96` strictly excluded).",
        f"  - **`calibration` (`{f0['calibration']}` contents)**: Mutually untouched by **every** model's weights and early stopping; used **only** to fit temperature scaling and factorized fusion weights on the true multi-seed averages.",
        f"  - **`outer_test` (`{f0['outer_test']}` contents)**: Evaluated strictly once.",
        "- **Sensor Streams**: Causal 6-ch temporal scalp EEG (`FC5, T7, CP5, FC6, T8, CP6`) + 6-axis Tobii IMU (`accelerometer + gyroscope`; magnetometer not used in `data/imu`) + 8-band ERB Gammatone candidate speech envelopes. Tobii gaze is used **strictly for post-hoc forensic stratification**, never as model input.",
        f"- **Exact Zero-Input Invariants**: `H1b zero_eeg` coupling max `|logit| = {zero_couple_max:.2e}` | Audio-free `zero_both` max `|logit| = {zero_af_max:.2e}` | Multiband audio-only probe = `{audio_probe_acc:.4f}`.",
        "",
        "## 2. Headline Confirmatory Results (Defensible Scientific Terminology)",
        "| System | Scientific Interpretation | Audio? | 10s Acc (`n=7,990`) [95% CI] | 10s Acc (`n=8,000`) | 30s Overlap-Agg (`n=1,600`) [95% CI] | CE (bits) | Hemi (`L/R`) [95% CI] | Pos (`In/Out`) [95% CI] |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    labels = [
        ("H1b_3Seed", "EEG-conditioned candidate speech-envelope matching (3-seed)", "Yes"),
        ("AUDIO_FREE_WarmJoint", "Causal EEG-sensor + IMU joint decoding (no audio, no gaze)", "**NO**"),
        ("AUDIO_FREE_Ens_Factorized", "Causal EEG-sensor + IMU factorized ensemble (no audio)", "**NO**"),
        ("H1b_plus_WarmJoint", "Audio-backed H1b + WarmJoint fusion", "Yes"),
        ("STAGE3_6_FULL_FACTORIZED", "**Audio-backed factorized multimodal ensemble**", "Yes"),
    ]
    for mk, desc, aud_flag in labels:
        r = hl[mk]
        lines.append(
            f"| `{mk}` | {desc} | {aud_flag} | **`{r['acc_10s_7990']:.4f}`** `[{r['acc_10s_7990_ci95_content'][0]:.4f}, {r['acc_10s_7990_ci95_content'][1]:.4f}]` | "
            f"`{r['acc_10s_8000']:.4f}` | **`{r['acc_30s_overlap_agg_1600']:.4f}`** `[{r['acc_30s_ci95_content'][0]:.4f}, {r['acc_30s_ci95_content'][1]:.4f}]` | "
            f"`{r['ce_bits_7990']:.5f}` | `{r['hemi_acc']:.4f}` `[{r['hemi_ci95_content'][0]:.4f}, {r['hemi_ci95_content'][1]:.4f}]` | "
            f"`{r['ecc_pos_acc']:.4f}` `[{r['ecc_ci95_content'][0]:.4f}, {r['ecc_ci95_content'][1]:.4f}]` |"
        )
    lines.extend([
        "",
        f"- **Paired `STAGE3_6_FULL_FACTORIZED − H1b_3Seed` (`n=7,990`)**: **`{pd_fh['delta']:+.4f}`** (95% content-cluster CI `[{pd_fh['ci95_content'][0]:+.4f}, {pd_fh['ci95_content'][1]:+.4f}]`)",
        f"- **Paired `H1b_plus_WarmJoint − H1b_3Seed` (`n=7,990`)**: **`{pd_wh['delta']:+.4f}`** (95% content-cluster CI `[{pd_wh['ci95_content'][0]:+.4f}, {pd_wh['ci95_content'][1]:+.4f}]`)",
        "",
        "## 3. Exact MAESTRO Full-Stack Recording-Permutation Benchmark (`n_perm = 20`)",
        "> Candidate audio and true labels remain fixed on `outer_test`; paired `(EEG, IMU)` recordings are permuted together across test windows and passed through the **complete** frozen calibrated stack.",
        "",
        "| System | Setup | 10s Raw Acc (`n=8,000`) | Permuted-Recording Floor (Mean ± SD) | Physiological Recording Contribution [95% Content-Cluster CI] |",
        "|---|---|---:|---:|---:|",
        "| *Official MAESTRO EEG+IMU (ref)* | *32-ch EEG, non-causal offline* | *`0.5150`* | *`0.2777`* | *`+0.2373`* |",
    ])
    for mk, setup in (
        ("H1b_3Seed", "6-ch causal EEG + audio"),
        ("H1b_plus_WarmJoint", "6-ch causal EEG + 6-axis IMU + audio"),
        ("STAGE3_6_FULL_FACTORIZED", "6-ch causal EEG + 6-axis IMU + audio (factorized)"),
    ):
        b = mb[mk]
        lines.append(
            f"| `{mk}` | {setup} | **`{b['raw_10s_acc_8000']:.4f}`** | `{b['permuted_recording_floor_8000_mean']:.4f} ± {b['permuted_recording_floor_8000_std']:.4f}` | "
            f"**`{b['recording_contribution_8000']:+.4f}`** `[{b['recording_contribution_8000_ci95_content'][0]:+.4f}, {b['recording_contribution_8000_ci95_content'][1]:+.4f}]` |"
        )

    lines.extend([
        "",
        "## 4. Full-Stack Per-Modality Negative Controls (`n=7,990` Valid Windows)",
        "| Intervention | `H1b_3Seed` | `AUDIO_FREE_WarmJoint` | `AUDIO_FREE_Ens` | `H1b + WarmJoint` | `STAGE3_6_FULL` |",
        "|---|---:|---:|---:|---:|---:|",
        f"| **`real` (intact)** | **`{hl['H1b_3Seed']['acc_10s_7990']:.4f}`** | **`{hl['AUDIO_FREE_WarmJoint']['acc_10s_7990']:.4f}`** | **`{hl['AUDIO_FREE_Ens_Factorized']['acc_10s_7990']:.4f}`** | **`{hl['H1b_plus_WarmJoint']['acc_10s_7990']:.4f}`** | **`{hl['STAGE3_6_FULL_FACTORIZED']['acc_10s_7990']:.4f}`** |",
    ])
    for cname in ("zero_both", "zero_eeg", "zero_imu", "shuffled_eeg", "shuffled_imu", "time_rev_imu", "time_rev_eeg"):
        cr = nc[cname]
        lines.append(
            f"| `{cname}` | `{cr['H1b_3Seed']:.4f}` | `{cr['AUDIO_FREE_WarmJoint']:.4f}` | `{cr['AUDIO_FREE_Ens_Factorized']:.4f}` | `{cr['H1b_plus_WarmJoint']:.4f}` | `{cr['STAGE3_6_FULL_FACTORIZED']:.4f}` |"
        )

    lines.extend([
        "",
        "## 5. Individual Audio-Free Branch Spatial Performance (`n=7,990`, 95% Content-Cluster CIs)",
        "| Branch | 4-Speaker Acc [95% CI] | Hemisphere (`L/R`) [95% CI] | Position (`In/Out`) [95% CI] |",
        "|---|---:|---:|---:|",
    ])
    for bname, br in eval_res["branch_spatial"].items():
        lines.append(
            f"| `{bname}` | `{br['acc_4spk']:.4f}` `[{br['ci95_4spk'][0]:.4f}, {br['ci95_4spk'][1]:.4f}]` | "
            f"`{br['acc_hemi']:.4f}` `[{br['ci95_hemi'][0]:.4f}, {br['ci95_hemi'][1]:.4f}]` | "
            f"`{br['acc_pos']:.4f}` `[{br['ci95_pos'][0]:.4f}, {br['ci95_pos'][1]:.4f}]` |"
        )

    lines.extend([
        "",
        "## 6. Motion & Tobii Gaze Forensic Stratification (95% Content-Cluster CIs)",
        "| Stratum | `n` | `H1b` Hemi [95% CI] | `BiEEG` Hemi [95% CI] | `BiEEG (<14Hz)` Hemi [95% CI] | `WarmJoint (AF)` 4-spk [95% CI] | `STAGE3_6_FULL` 4-spk [95% CI] |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ])
    for sr in strata_rows:
        lf_str = "—"
        if "BiEEG_LF14Hz_hemi" in sr:
            lf = sr["BiEEG_LF14Hz_hemi"]
            lf_str = f"`{lf['acc']:.4f}` `[{lf['ci95_content'][0]:.4f}, {lf['ci95_content'][1]:.4f}]`"
        lines.append(
            f"| `{sr['stratum']}` | `{sr['n_windows']}` | "
            f"`{sr['H1b_hemi']['acc']:.4f}` `[{sr['H1b_hemi']['ci95_content'][0]:.4f}, {sr['H1b_hemi']['ci95_content'][1]:.4f}]` | "
            f"**`{sr['BiEEG_hemi']['acc']:.4f}`** `[{sr['BiEEG_hemi']['ci95_content'][0]:.4f}, {sr['BiEEG_hemi']['ci95_content'][1]:.4f}]` | "
            f"{lf_str} | "
            f"`{sr['WarmJoint_AF_4spk']['acc']:.4f}` `[{sr['WarmJoint_AF_4spk']['ci95_content'][0]:.4f}, {sr['WarmJoint_AF_4spk']['ci95_content'][1]:.4f}]` | "
            f"**`{sr['FULL_4spk']['acc']:.4f}`** `[{sr['FULL_4spk']['ci95_content'][0]:.4f}, {sr['FULL_4spk']['ci95_content'][1]:.4f}]` |"
        )

    lines.extend([
        "",
        "## 7. Pinned Speaker-Layout Verification (`metadata/audio_layout.json`)",
        f"- **Pinned HF Revision**: `{layout_info['pinned_revision']}`",
        f"- **`metadata/audio_layout.json` SHA-256**: `{layout_info['sha256']}`",
        f"- **Archived Verbatim Copy**: `pinned_audio_layout.json`",
        f"- **Raw Pinned JSON**: `{json.dumps(layout_info['raw_parsed'])}`",
    ])
    return "\n".join(lines)


def _load_causal_b2_and_imu(cache_dir: Path, imu_seq_npz: Path, imu_stage1_npz: Path | None) -> dict[str, Any]:
    data = build_causal_mode_b_dataset(
        montage="temporal_6ch_fc_cp",
        ref_mode="good_subset_car",
        align_mode="legacy",
        causal_norm_mode="rolling_30s",
        warmup_sec=0.5,
        chunk_ms=500.0,
        bad_ch_policy="keep",
        cache_dir=cache_dir,
        rebuild_cache=False,
        num_workers=max(1, min(8, os.cpu_count() or 4)),
    )
    win_content = content_per_window(data).astype(str)
    win_subjects = subject_per_window(data).astype(np.int64)
    bank = make_multiband_candidate_bank(data, construction="qmatch", equalize_mod_4_8=True)
    probe = audio_only_probe_multiband(bank, win_content, seed=42)
    if not probe.get("passed_shortcut_gate", probe["accuracy"] <= 0.28):
        raise RuntimeError(f"Audio-only probe failed shortcut gate: {probe}")

    z = np.load(imu_seq_npz, allow_pickle=True)
    slow_all = z["slow"].astype(np.float32)
    fast_all = z["fast"].astype(np.float32)
    has_imu = z["has_imu"].astype(bool)
    imu_subj = z["subject"].astype(np.int64)
    trial_ids = z["trial_id_num"].astype(np.int64)
    trial_names = z["trial_name"].astype(str)
    win_pos = z["win_pos"].astype(np.int64)
    imu_ctid = z["content_tid"].astype(str)
    imu_att = (z["attended_speaker"] if "attended_speaker" in z else z["att_spk"]).astype(np.int64)

    # Hard 1-to-1 window alignment assertions across all 8,000 windows
    assert np.array_equal(win_subjects, imu_subj), "EEG vs IMU window subject alignment mismatch!"
    assert np.array_equal(win_content, imu_ctid), "EEG vs IMU window content_tid alignment mismatch!"
    assert np.array_equal(data["att_idxs"].astype(np.int64), imu_att), "EEG vs IMU attended speaker mismatch!"

    sv2, fv2 = compute_world_yaw(slow_all, fast_all, has_imu, trial_ids, win_pos)
    stat_frac = np.ones(len(win_subjects), dtype=np.float64)
    if imu_stage1_npz is not None and imu_stage1_npz.exists():
        zs1 = np.load(imu_stage1_npz, allow_pickle=True)
        stat_frac = zs1["X"][:, IMU_FEATURE_NAMES.index("stationary_frac")].astype(np.float64)
    return {
        "data": data,
        "bank": bank,
        "probe": probe,
        "eeg_all": data["eeg"].astype(np.float32),
        "y_all": data["att_idxs"].astype(np.int64),
        "subjects": win_subjects,
        "content_tid": win_content,
        "trial_ids": trial_ids,
        "trial_names": trial_names,
        "win_pos": win_pos,
        "has_imu": has_imu,
        "sv2": sv2,
        "fv2": fv2,
        "stat_frac": stat_frac,
    }


def _run_dual_gpu_queues(q0: list[list[str]], q1: list[list[str]]) -> None:
    import threading

    errs: list[str] = []

    def _runner(tag: str, gpu_id: str, cmds: list[list[str]]) -> None:
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = gpu_id
        env["PYTHONUNBUFFERED"] = "1"
        for cmd in cmds:
            t0 = time.time()
            logger.info("[%s] Starting: %s", tag, " ".join(cmd[-6:]))
            p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1, env=env)
            assert p.stdout is not None
            for line in p.stdout:
                print(f"[{tag}] {line}", end="", flush=True)
            rc = p.wait()
            if rc != 0:
                errs.append(f"{tag} failed (rc={rc}) after {time.time()-t0:.1f}s: {' '.join(cmd)}")
                return

    th0 = threading.Thread(target=_runner, args=("GPU0", "0", q0), daemon=True)
    th1 = threading.Thread(target=_runner, args=("GPU1", "1", q1), daemon=True)
    th0.start()
    th1.start()
    th0.join()
    th1.join()
    if errs:
        raise RuntimeError("Dual-GPU worker failure:\n" + "\n".join(errs))


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Stage 3.6 Split-Locked Confirmatory Rerun & Full-Stack Audit")
    p.add_argument("--imu-seq-npz", required=True)
    p.add_argument("--imu-stage1-npz", default="/kaggle/working/imu_stage1_audit/imu_stage1_features.npz")
    p.add_argument("--cache-dir", default=str(get_default_cache_dir()))
    p.add_argument("--out-dir", required=True)
    p.add_argument("--h1b-seeds", type=int, nargs="+", default=[42, 100, 2026])
    p.add_argument("--joint-seeds", type=int, nargs="+", default=[42, 100, 2026, 7, 123])
    p.add_argument("--h1b-epochs", type=int, default=50)
    p.add_argument("--h1b-patience", type=int, default=12)
    p.add_argument("--n-perm", type=int, default=20)
    p.add_argument("--n-boot", type=int, default=2000)
    p.add_argument("--num-gpus", type=int, default=0, help="0=auto-detect torch.cuda.device_count()")
    p.add_argument("--fetch-gaze", action="store_true", help="Gently snapshot_download data/gaze if not cached")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    # Internal worker flags for dual-GPU subprocess execution
    p.add_argument("--worker-mode", choices=["none", "h1b", "joint"], default="none")
    p.add_argument("--worker-seed", type=int, default=42)
    p.add_argument("--worker-lf-bieeg", action="store_true")
    p.add_argument("--manifest-json", default=None)
    args = p.parse_args(argv)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = Path(args.cache_dir)
    s1_p = Path(args.imu_stage1_npz) if args.imu_stage1_npz else None

    if args.worker_mode != "none":
        assert args.manifest_json is not None
        manifest = json.loads(Path(args.manifest_json).read_text(encoding="utf-8"))
        bundle = _load_causal_b2_and_imu(cache_dir, Path(args.imu_seq_npz), s1_p)
        dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        if args.worker_mode == "h1b":
            train_eval_h1b_seed(
                data=bundle["data"],
                bank=bundle["bank"],
                manifest=manifest,
                seed=int(args.worker_seed),
                device=dev,
                out_dir=out_dir,
                epochs=int(args.h1b_epochs),
                patience=int(args.h1b_patience),
            )
        else:
            train_eval_joint_seed(
                eeg_all=bundle["eeg_all"],
                sv2=bundle["sv2"],
                fv2=bundle["fv2"],
                has_imu=bundle["has_imu"],
                y_all=bundle["y_all"],
                manifest=manifest,
                seed=int(args.worker_seed),
                device=dev,
                out_dir=out_dir,
                also_train_lf_bieeg=bool(args.worker_lf_bieeg),
            )
        return

    t_t0 = time.time()
    bundle = _load_causal_b2_and_imu(cache_dir, Path(args.imu_seq_npz), s1_p)
    folds = load_within_splits(cache_dir=cache_dir)
    manifest = build_confirmatory_split_manifest(
        folds, bundle["content_tid"], bundle["y_all"], n_perm=int(args.n_perm), base_seed=42
    )
    manifest_path = out_dir / "split_manifest_52_12_16_20.json"
    manifest_bytes = json.dumps(manifest, indent=2).encode("utf-8")
    manifest_path.write_bytes(manifest_bytes)
    manifest_sha = _sha256_bytes(manifest_bytes)
    logger.info("Saved uniform 52/12/16/20 split manifest -> %s (sha256=%s)", manifest_path, manifest_sha[:16])

    # Fit RichEEG96 strictly on train_52 ONLY
    logger.info("Fitting RichEEG96 strictly on train_52 contents (inner_val_12 & calibration_16 excluded)...")
    r_res = fit_eval_richeeg96_split_locked(bundle["eeg_all"], bundle["y_all"], manifest)

    n_gpus = int(args.num_gpus) if int(args.num_gpus) > 0 else (torch.cuda.device_count() if torch.cuda.is_available() else 0)
    h_seeds = [int(s) for s in args.h1b_seeds]
    j_seeds = [int(s) for s in args.joint_seeds]

    def _worker_cmd(wmode: str, wseed: int, lf: bool = False) -> list[str]:
        c = [
            sys.executable, "-u", str(Path(__file__).resolve()),
            "--imu-seq-npz", str(args.imu_seq_npz),
            "--imu-stage1-npz", str(args.imu_stage1_npz),
            "--cache-dir", str(cache_dir),
            "--out-dir", str(out_dir),
            "--h1b-epochs", str(args.h1b_epochs),
            "--h1b-patience", str(args.h1b_patience),
            "--manifest-json", str(manifest_path),
            "--worker-mode", wmode,
            "--worker-seed", str(wseed),
        ]
        if lf:
            c.append("--worker-lf-bieeg")
        return c

    if n_gpus >= 2 and (len(h_seeds) + len(j_seeds)) >= 2:
        logger.info("Detected %d CUDA GPUs! Scheduling balanced parallel queues across GPU0 and GPU1...", n_gpus)
        # Estimate relative weights: H1b seed ~ 4.0 units, Joint seed ~ 1.0 unit -> greedy load-balance
        jobs: list[tuple[float, list[str]]] = []
        for hs in h_seeds:
            if not (out_dir / f"worker_h1b_s{hs}.npz").exists():
                jobs.append((4.0, _worker_cmd("h1b", hs)))
        for idx_j, js in enumerate(j_seeds):
            if not (out_dir / f"worker_joint_s{js}.npz").exists():
                jobs.append((1.1 if idx_j == 0 else 1.0, _worker_cmd("joint", js, lf=(idx_j == 0))))
        q0, q1 = [], []
        w0, w1 = 0.0, 0.0
        for w, cmd in jobs:
            if w0 <= w1:
                q0.append(cmd)
                w0 += w
            else:
                q1.append(cmd)
                w1 += w
        if q0 or q1:
            _run_dual_gpu_queues(q0, q1)
    else:
        dev = torch.device(args.device)
        logger.info("Running confirmatory training sequentially on %s...", dev)
        for hs in h_seeds:
            if not (out_dir / f"worker_h1b_s{hs}.npz").exists():
                train_eval_h1b_seed(
                    data=bundle["data"], bank=bundle["bank"], manifest=manifest,
                    seed=hs, device=dev, out_dir=out_dir,
                    epochs=int(args.h1b_epochs), patience=int(args.h1b_patience),
                )
        for idx_j, js in enumerate(j_seeds):
            if not (out_dir / f"worker_joint_s{js}.npz").exists():
                train_eval_joint_seed(
                    eeg_all=bundle["eeg_all"], sv2=bundle["sv2"], fv2=bundle["fv2"],
                    has_imu=bundle["has_imu"], y_all=bundle["y_all"], manifest=manifest,
                    seed=js, device=dev, out_dir=out_dir, also_train_lf_bieeg=(idx_j == 0),
                )

    # Aggregate multi-seed predictions across BOTH calibration_16 AND outer_test_20
    n_total = len(bundle["y_all"])
    n_perm = int(args.n_perm)
    n_folds = len(manifest["folds"])
    nh, nj = len(h_seeds), len(j_seeds)

    h1b_cal = {f: np.zeros((len(manifest["folds"][f]["calibration_gidx"]), 4), dtype=np.float64) for f in range(n_folds)}
    h1b_te = {
        "real": np.zeros((n_total, 4), dtype=np.float64),
        "zero_eeg": np.zeros((n_total, 4), dtype=np.float64),
        "rev_eeg": np.zeros((n_total, 4), dtype=np.float64),
        "perms": np.zeros((n_perm, n_total, 4), dtype=np.float64),
    }
    all_ckpt_hashes: dict[str, Any] = {"h1b": {}, "joint": {}}
    zero_couple_max = 0.0
    for hs in h_seeds:
        zh = np.load(out_dir / f"worker_h1b_s{hs}.npz", allow_pickle=True)
        h1b_te["real"] += zh["te_real"] / nh
        h1b_te["zero_eeg"] += zh["te_zero"] / nh
        h1b_te["rev_eeg"] += zh["te_rev"] / nh
        h1b_te["perms"] += zh["te_perms"] / nh
        zero_couple_max = max(zero_couple_max, float(zh["zero_couple_max"]))
        all_ckpt_hashes["h1b"][str(hs)] = json.loads(str(zh["ckpt_hashes_json"].item()))
        for f in range(n_folds):
            assert np.array_equal(zh[f"cal_gidx_f{f}"], np.asarray(manifest["folds"][f]["calibration_gidx"], dtype=np.int64))
            h1b_cal[f] += zh[f"cal_real_f{f}"] / nh

    e_cal = {f: {k: np.zeros((len(manifest["folds"][f]["calibration_gidx"]), 4 if k == "spk" else 2)) for k in ("spk", "hemi", "ecc")} for f in range(n_folds)}
    i_cal = {f: {k: np.zeros((len(manifest["folds"][f]["calibration_gidx"]), 4 if k == "spk" else 2)) for k in ("spk", "hemi", "ecc")} for f in range(n_folds)}
    j_cal = {f: {k: np.zeros((len(manifest["folds"][f]["calibration_gidx"]), 4 if k == "joint" else 2)) for k in ("joint", "hemi", "ecc")} for f in range(n_folds)}
    e_te = {c: {"spk": np.zeros((n_total, 4)), "hemi": np.zeros((n_total, 2)), "ecc": np.zeros((n_total, 2))} for c in ("real", "rev_eeg")}
    i_te = {c: {"spk": np.zeros((n_total, 4)), "hemi": np.zeros((n_total, 2)), "ecc": np.zeros((n_total, 2))} for c in ("real", "rev_imu")}
    j_conds = ("real", "zero_both", "zero_eeg", "zero_imu", "shuf_eeg", "shuf_imu", "rev_imu", "rev_eeg")
    j_te = {c: {"joint": np.zeros((n_total, 4)), "hemi": np.zeros((n_total, 2)), "ecc": np.zeros((n_total, 2))} for c in j_conds}
    lf_hemi: np.ndarray | None = None
    zero_af_max = 0.0
    for js in j_seeds:
        zj = np.load(out_dir / f"worker_joint_s{js}.npz", allow_pickle=True)
        zero_af_max = max(zero_af_max, float(zj["zero_max"]))
        all_ckpt_hashes["joint"][str(js)] = json.loads(str(zj["ckpt_hashes_json"].item()))
        if bool(zj["also_train_lf_bieeg"]):
            lf_hemi = zj["lf_hemi_te"].astype(np.float64)
        for c in ("real", "rev_eeg"):
            for k in ("spk", "hemi", "ecc"):
                e_te[c][k] += zj[f"e_te_{c}_{k}"] / nj
        for c in ("real", "rev_imu"):
            for k in ("spk", "hemi", "ecc"):
                i_te[c][k] += zj[f"i_te_{c}_{k}"] / nj
        for c in j_conds:
            for k in ("joint", "hemi", "ecc"):
                j_te[c][k] += zj[f"j_te_{c}_{k}"] / nj
        for f in range(n_folds):
            for k in ("spk", "hemi", "ecc"):
                e_cal[f][k] += zj[f"e_cal_f{f}_{k}"] / nj
                i_cal[f][k] += zj[f"i_cal_f{f}_{k}"] / nj
            for k in ("joint", "hemi", "ecc"):
                j_cal[f][k] += zj[f"j_cal_f{f}_{k}"] / nj

    logger.info("Calibrating on mutually-untouched calibration_16 & running 20-perm full-stack recording null...")
    eval_res = fit_and_evaluate_confirmatory_system(
        manifest=manifest,
        y_all=bundle["y_all"],
        has_imu=bundle["has_imu"],
        trial_ids=bundle["trial_ids"],
        win_pos=bundle["win_pos"],
        content_tid=bundle["content_tid"],
        subjects=bundle["subjects"],
        h1b_cal=h1b_cal,
        h1b_te=h1b_te,
        e_cal=e_cal,
        e_te=e_te,
        i_cal=i_cal,
        i_te=i_te,
        j_cal=j_cal,
        j_te=j_te,
        r_cal=r_res["cal"],
        r_te=r_res["te"],
        n_boot=int(args.n_boot),
    )

    has_gaze, g_az, g_vf = _try_load_or_extract_gaze_diagnostics(
        bundle["subjects"], bundle["trial_names"], bundle["win_pos"], cache_dir, out_dir, fetch_gaze=bool(args.fetch_gaze)
    )
    strata_rows = compute_motion_and_gaze_strata_cis(
        real_probs=eval_res["real_probs"],
        e_hemi=e_te["real"]["hemi"],
        lf_hemi=lf_hemi,
        y_all=bundle["y_all"],
        has_imu=bundle["has_imu"],
        stat_frac=bundle["stat_frac"],
        has_gaze=has_gaze,
        g_az=g_az,
        g_vf=g_vf,
        content_tid=bundle["content_tid"],
        trial_ids=bundle["trial_ids"],
        n_boot=int(args.n_boot),
    )
    layout_info = archive_pinned_audio_layout(cache_dir, out_dir)

    # Save complete OOF probability & logit archive + SHA-256 manifest
    oof_p = out_dir / "stage3_6_oof_predictions.npz"
    np.savez_compressed(
        oof_p,
        y_all=bundle["y_all"],
        has_imu=bundle["has_imu"],
        subjects=bundle["subjects"],
        content_tid=bundle["content_tid"],
        trial_ids=bundle["trial_ids"],
        win_pos=bundle["win_pos"],
        h1b_3seed_logits=h1b_te["real"],
        warmjoint_af_logits=j_te["real"]["joint"],
        bieeg_5seed_logits=e_te["real"]["spk"],
        m1v2_5seed_logits=i_te["real"]["spk"],
        richeeg96_logits=r_res["te"]["real"]["spk"],
        probs_h1b_3seed=eval_res["real_probs"]["H1b_3Seed"],
        probs_warmjoint_af=eval_res["real_probs"]["AUDIO_FREE_WarmJoint"],
        probs_af_ens=eval_res["real_probs"]["AUDIO_FREE_Ens_Factorized"],
        probs_h1b_plus_warmjoint=eval_res["real_probs"]["H1b_plus_WarmJoint"],
        probs_stage3_6_full=eval_res["real_probs"]["STAGE3_6_FULL_FACTORIZED"],
    )
    oof_sha = _sha256_file(oof_p)

    report_md = format_confirmatory_report(
        manifest=manifest,
        manifest_sha=manifest_sha,
        audio_probe_acc=float(bundle["probe"]["accuracy"]),
        layout_info=layout_info,
        eval_res=eval_res,
        strata_rows=strata_rows,
        h1b_seeds=h_seeds,
        joint_seeds=j_seeds,
        zero_couple_max=zero_couple_max,
        zero_af_max=zero_af_max,
    )
    rep_p = out_dir / "STAGE_3_6_CONFIRMATORY_REPORT.md"
    rep_p.write_text(report_md, encoding="utf-8")

    summary_out = {
        "protocol": manifest["protocol"],
        "elapsed_sec": round(time.time() - t_t0, 2),
        "split_manifest_sha256": manifest_sha,
        "oof_predictions_sha256": oof_sha,
        "pinned_audio_layout": layout_info,
        "audio_only_probe": bundle["probe"],
        "h1b_seeds": h_seeds,
        "joint_seeds": j_seeds,
        "zero_invariants": {"h1b_zero_couple_max": zero_couple_max, "audio_free_zero_both_max": zero_af_max},
        "headline": eval_res["headline"],
        "maestro_recording_null_benchmark": eval_res["maestro_recording_null_benchmark"],
        "negative_controls": eval_res["negative_controls"],
        "paired_deltas_7990": eval_res["paired_deltas_7990"],
        "branch_spatial": eval_res["branch_spatial"],
        "motion_and_gaze_strata": strata_rows,
        "fold_fusion_weights": eval_res["fold_fusion_weights"],
        "checkpoint_sha256": all_ckpt_hashes,
    }
    (out_dir / "stage3_6_confirmatory_summary.json").write_text(json.dumps(summary_out, indent=2), encoding="utf-8")
    logger.info("Stage 3.6 Confirmatory Freeze complete in %.1fs -> %s", time.time() - t_t0, rep_p)
    print(report_md)


if __name__ == "__main__":
    main()
