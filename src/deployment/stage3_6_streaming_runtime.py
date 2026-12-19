"""Complete Stage 3.6 (`STAGE3_6_FULL_FACTORIZED`) raw-stream causal runtime, queue, and simulator.

Executes the complete frozen Stage 3.6 multimodal pipeline from raw recorded sensor streams:
  - Raw 32-ch 500 Hz EEG -> causal 6-ch (`FC5, T7, CP5, FC6, T8, CP6`) notch, 1-40 Hz bandpass,
    500->64 Hz causal polyphase resampling, causal `good_subset_car`, causal `rolling_30s` norm.
  - 4x raw 16 kHz candidate audio streams -> stateful 28-ch Gammatone + HWR + power compression
    + 20 Hz 4th-order LP, 16000->64 Hz causal polyphase resampling, causal `rolling_30s` norm,
    window-contained `4-8 Hz` modulation equalization, per-band candidate `qmatch`, and
    deterministic label-free slot permutation.
  - Raw ~120.6 Hz 6-axis Tobii IMU (`t, ax, ay, az, gx, gy, gz`) -> live NaN filtering, timestamp
    mergesort/dedup, quiet-only gyro bias init + dual-gate EWMA, relative yaw, stateful 1 Hz
    gravity & 20 Hz anti-alias LP filters, causal ZOH 64 Hz resampling, world-vertical yaw
    (`slow_v2: 9 ch`, `fast_v2: 12 ch`), and fold-local `train_52` scaling `(ss, fs)`.
  - All 5 Stage 3.6 model branches:
      1. `H1b` (`RefCAADModel`, 3 seeds `[42, 100, 2026]`)
      2. `BiEEG` (`BilateralSpatialEEGNet`, 5 seeds `[42, 100, 2026, 7, 123]`)
      3. `M1v2` (`DualPathCausalIMUTCN`, 5 seeds `[42, 100, 2026, 7, 123]`)
      4. `WarmJoint` (`JointTemporalCrossModalNet`, 5 seeds `[42, 100, 2026, 7, 123]`)
      5. `RichEEG96` (96-dim spectral/asymmetry/connectivity + `train_52` `StandardScaler` +
         3 `LogisticRegression` heads: `spk, hemi, ecc`)
  - Fold-specific `calibration_16` temperature scaling & factorized 2D spatial + 6-component
    4-speaker fusion + online temporal aggregation across `10s..30s`.

Strict guarantees:
  - Runtime identity is `STAGE3_6_FULL_FACTORIZED`. Fails loudly (`Stage36ArtifactError`) if any
    branch, seed checkpoint, scale vector, or fusion parameter is missing or fails SHA-256 checks.
  - Zero ground-truth label access anywhere in scheduling, ingestion, DSP, inference, or aggregation.
  - Enforces Policy A (`oof_fold_lookup`) and Policy B (`fixed_fold`); forbids 5-fold ensembling.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import hashlib
import json
import logging
import os
from pathlib import Path
import threading
import time
from typing import Any, Callable, Sequence

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
import torch

from src.data.imu_sequence_builder import (
    FAST_CHANNELS,
    GYRO_SCALE_DPS,
    HOP_SAMPLES_64HZ,
    SLOW_CHANNELS,
    WINDOW_SAMPLES_64HZ,
)
from src.deployment.causal_dsp import (
    StatefulCausalEEGPreprocessor,
    StatefulCausalGammatonePreprocessor,
)
from src.deployment.h1b_runtime import (
    FROZEN_H1B_CHANNELS,
    FROZEN_H1B_CONFIG,
    sync_accelerator,
    validate_hardware_stream_spec,
)
from src.deployment.imu_streaming_preprocessor import (
    FAST_V2_CHANNELS,
    SLOW_V2_CHANNELS,
    StatefulCausalIMUPreprocessor,
)
from src.deployment.streaming_runtime import RingBuffer2D, StreamTimestampError
from src.evaluation.melt_telemetry import MELTCollector, STAGE3_6_LATENCY_SPAN_KEYS
from src.models.eeg_spatial_net import BilateralSpatialEEGNet, LEFT_CH_IDX, RIGHT_CH_IDX
from src.models.imu_dual_path_tcn import DualPathCausalIMUTCN
from src.models.joint_cross_modal_aad import JointTemporalCrossModalNet
from src.models.ref_c_aad import RefCAADModel
from src.preprocessing.audio_preprocessing import AUDIO_FS_RAW, N_SPEAKERS
from src.preprocessing.eeg_preprocessing import EEG_FS_RAW, TARGET_FS
from src.preprocessing.imu_preprocessing import IMU_COLS
from src.preprocessing.multiband_audio import (
    equalize_modulation_4_8_hz,
    quantile_match_multiband_candidates,
)
from src.synchronization.clock_alignment import get_audio_device_start_unix, map_eeg_to_unix
from src.synchronization.timing_parser import TrialTimingInfo

logger = logging.getLogger("stage3_6_runtime")

RUNTIME_IDENTITY = "STAGE3_6_FULL_FACTORIZED"
EXPECTED_H1B_SEEDS: tuple[int, ...] = (42, 100, 2026)
EXPECTED_JOINT_SEEDS: tuple[int, ...] = (42, 100, 2026, 7, 123)

HEMI_OF_SPK = np.array([0, 0, 1, 1], dtype=np.int64)  # 0=Left {S1,S2}, 1=Right {S3,S4}
ECC_OF_SPK = np.array([1, 0, 0, 1], dtype=np.int64)   # 1=Outer {S1,S4}, 0=Inner {S2,S3}
EEG_BANDS: tuple[tuple[str, float, float], ...] = (
    ("theta", 4.0, 8.0),
    ("alpha", 8.0, 12.0),
    ("lbeta", 12.0, 20.0),
    ("hbeta", 20.0, 30.0),
)
_TRI_I, _TRI_J = np.triu_indices(6, k=1)


class Stage36ArtifactError(RuntimeError):
    """Raised when any required Stage 3.6 branch, checkpoint, or manifest fails verification."""


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chk = f.read(1 << 20)
            if not chk:
                break
            h.update(chk)
    return h.hexdigest()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _softmax_np(x: np.ndarray) -> np.ndarray:
    z = x - np.max(x, axis=-1, keepdims=True)
    ez = np.exp(z)
    return ez / np.sum(ez, axis=-1, keepdims=True)


def _fac4_np(dh: np.ndarray, de: np.ndarray) -> np.ndarray:
    return dh[:, None] * np.array([[-0.5, -0.5, 0.5, 0.5]]) + de[:, None] * np.array([[0.5, -0.5, -0.5, 0.5]])


def _marg_np(lg4: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    p = _softmax_np(lg4)
    lh = np.log(np.clip(p[:, 2] + p[:, 3], 1e-12, 1.0) / np.clip(p[:, 0] + p[:, 1], 1e-12, 1.0))
    le = np.log(np.clip(p[:, 0] + p[:, 3], 1e-12, 1.0) / np.clip(p[:, 1] + p[:, 2], 1e-12, 1.0))
    return lh, le


def compute_imu_train52_scales(arr: np.ndarray, unscaled: tuple[int, ...]) -> np.ndarray:
    """Exact Stage 3.6 `_scales` on `train_52` valid-IMU windows."""
    sc = np.maximum(np.std(arr.reshape(-1, arr.shape[-1]).astype(np.float64), axis=0), 1e-4)
    for u in unscaled:
        sc[u] = 1.0
    return sc.astype(np.float32)


def compute_world_yaw_batch(
    slow_all: np.ndarray,
    fast_all: np.ndarray,
    has_imu: np.ndarray,
    trial_ids: np.ndarray,
    win_pos: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact Stage 3.6 `compute_world_yaw` used for `train_52` scale reconstruction & parity tests."""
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
        sf = np.concatenate(
            [slow_all[idxs[0]]] + [slow_all[idxs[p], HOP_SAMPLES_64HZ:] for p in range(1, w_per_tr)],
            axis=0,
        ).astype(np.float64)
        ff = np.concatenate(
            [fast_all[idxs[0]]] + [fast_all[idxs[p], HOP_SAMPLES_64HZ:] for p in range(1, w_per_tr)],
            axis=0,
        ).astype(np.float64)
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


def compute_rich_eeg96_features(eeg_w: np.ndarray, fs_hz: float = float(TARGET_FS)) -> np.ndarray:
    """Exact Stage 3.6 96-dim spectral power, bilateral asymmetry, and connectivity features.

    Accepts `(640, 6)` or `(N, 640, 6)` float32/64 EEG windows; returns `(N, 96)` float32.
    """
    x = np.asarray(eeg_w, dtype=np.float64)
    if x.ndim == 2:
        x = x[np.newaxis, ...]
    if x.ndim != 3 or x.shape[2] != 6:
        raise ValueError(f"Expected EEG window shape (N, T, 6) or (T, 6), got {eeg_w.shape}")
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
        pa = np.column_stack([
            (pb[:, li] - pb[:, ri]) / (pb[:, li] + pb[:, ri] + eps)
            for li, ri in zip(LEFT_CH_IDX, RIGHT_CH_IDX)
        ])
        lm, rm = np.mean(pb[:, list(LEFT_CH_IDX)], axis=1), np.mean(pb[:, list(RIGHT_CH_IDX)], axis=1)
        blocks.append(np.column_stack([pr, pa, ((lm - rm) / (lm + rm + eps))[:, None]]))

    p_ab = np.log(np.maximum(np.sum(psd[:, (freqs >= 8.0) & (freqs < 20.0), :], axis=1) / p_tot, eps))
    ap_l, ap_r = p_ab[:, 0] - p_ab[:, 2], p_ab[:, 3] - p_ab[:, 5]
    ap = np.column_stack([
        ap_l,
        ap_r,
        0.5 * (ap_l + ap_r),
        p_ab[:, 1] - 0.5 * (p_ab[:, 0] + p_ab[:, 2]),
        p_ab[:, 4] - 0.5 * (p_ab[:, 3] + p_ab[:, 5]),
    ])
    conn = np.zeros((n_w, 19), dtype=np.float64)
    for wi in range(n_w):
        xi = x[wi] - np.mean(x[wi], axis=0, keepdims=True)
        cmat = (
            np.nan_to_num(np.corrcoef(xi, rowvar=False), nan=0.0)
            if np.all(np.std(xi, axis=0) > 1e-8)
            else np.eye(6)
        )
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


@dataclass
class FoldNonNeuralArtifact:
    """Fold-local `train_52` IMU scales + `RichEEG96` parameters + `calibration_16` fusion weights."""

    fold: int
    imu_slow_scales: np.ndarray     # (9,) float32
    imu_fast_scales: np.ndarray     # (12,) float32
    rich_scaler_mean: np.ndarray    # (96,) float64
    rich_scaler_scale: np.ndarray   # (96,) float64
    rich_c4_coef: np.ndarray        # (4, 96) float64
    rich_c4_intercept: np.ndarray   # (4,) float64
    rich_ch_coef: np.ndarray        # (1, 96) float64
    rich_ch_intercept: np.ndarray   # (1,) float64
    rich_ce_coef: np.ndarray        # (1, 96) float64
    rich_ce_intercept: np.ndarray   # (1,) float64
    fusion_weights: dict[str, Any]
    artifact_sha256: str = ""

    def predict_richeeg96_from_features(self, X_raw: np.ndarray) -> dict[str, np.ndarray]:
        Xs = (np.asarray(X_raw, dtype=np.float64) - self.rich_scaler_mean[None, :]) / self.rich_scaler_scale[None, :]
        spk = Xs @ self.rich_c4_coef.T + self.rich_c4_intercept[None, :]
        hd = (Xs @ self.rich_ch_coef.T + self.rich_ch_intercept[None, :]).reshape(-1)
        ed = (Xs @ self.rich_ce_coef.T + self.rich_ce_intercept[None, :]).reshape(-1)
        return {
            "spk": spk.astype(np.float64),
            "hemi": np.column_stack([-0.5 * hd, 0.5 * hd]).astype(np.float64),
            "ecc": np.column_stack([-0.5 * ed, 0.5 * ed]).astype(np.float64),
        }

    def predict_richeeg96(self, eeg_w: np.ndarray) -> dict[str, np.ndarray]:
        X_raw = compute_rich_eeg96_features(eeg_w)
        return self.predict_richeeg96_from_features(X_raw)


def apply_stage3_6_factorized_fusion(
    *,
    h1b_logits: np.ndarray,
    warmjoint_out: dict[str, np.ndarray],
    bieeg_out: dict[str, np.ndarray],
    m1v2_out: dict[str, np.ndarray],
    richeeg96_out: dict[str, np.ndarray],
    fusion_weights: dict[str, Any],
) -> dict[str, np.ndarray]:
    """Apply frozen Stage 3.6 `calibration_16` temperatures & factorized fusion weights on `(N, ...)` arrays."""
    ht = np.asarray(h1b_logits, dtype=np.float64)
    single = ht.ndim == 1
    if single:
        ht = ht[None, :]

    def _ens2d(a: np.ndarray) -> np.ndarray:
        arr = np.asarray(a, dtype=np.float64)
        return arr[None, :] if arr.ndim == 1 else arr

    j_d = {"joint": _ens2d(warmjoint_out["joint"]), "hemi": _ens2d(warmjoint_out["hemi"]), "ecc": _ens2d(warmjoint_out["ecc"])}
    e_d = {"spk": _ens2d(bieeg_out["spk"]), "hemi": _ens2d(bieeg_out["hemi"]), "ecc": _ens2d(bieeg_out["ecc"])}
    i_d = {"spk": _ens2d(m1v2_out["spk"]), "hemi": _ens2d(m1v2_out["hemi"]), "ecc": _ens2d(m1v2_out["ecc"])}
    r_d = {"spk": _ens2d(richeeg96_out["spk"]), "hemi": _ens2d(richeeg96_out["hemi"]), "ecc": _ens2d(richeeg96_out["ecc"])}

    tau_h1b = float(fusion_weights["tau_h1b"])
    tau_wj = float(fusion_weights["tau_wj"])
    w_h1b_wj = [float(v) for v in fusion_weights["w_h1b_wj"]]
    wh_af = [float(v) for v in fusion_weights["wh_af"]]
    we_af = [float(v) for v in fusion_weights["we_af"]]
    w4_af = [float(v) for v in fusion_weights["w4_af"]]
    wh_ab = [float(v) for v in fusion_weights["wh_ab"]]
    we_ab = [float(v) for v in fusion_weights["we_ab"]]
    w4_ab = [float(v) for v in fusion_weights["w4_ab"]]

    lg_h1b_cal = tau_h1b * ht
    lg_wj_cal = tau_wj * j_d["joint"]
    lg_h1b_wj = w_h1b_wj[0] * ht + w_h1b_wj[1] * j_d["joint"]

    th_af = [x["hemi"][:, 1] - x["hemi"][:, 0] for x in (j_d, e_d, i_d, r_d)]
    te_af = [x["ecc"][:, 1] - x["ecc"][:, 0] for x in (j_d, e_d, i_d, r_d)]
    dh_af = sum(wh_af[k] * th_af[k] for k in range(4))
    de_af = sum(we_af[k] * te_af[k] for k in range(4))
    f4_af = _fac4_np(dh_af, de_af)
    t4_af = [j_d["joint"], e_d["spk"], i_d["spk"], r_d["spk"], f4_af]
    lg_af_ens = sum(w4_af[k] * t4_af[k] for k in range(5))

    hdt, edt = _marg_np(ht)
    th_ab = [hdt] + th_af
    te_ab = [edt] + te_af
    dh_ab = sum(wh_ab[k] * th_ab[k] for k in range(5))
    de_ab = sum(we_ab[k] * te_ab[k] for k in range(5))
    f4_ab = _fac4_np(dh_ab, de_ab)
    t4_ab = [ht, j_d["joint"], e_d["spk"], i_d["spk"], r_d["spk"], f4_ab]
    lg_full = sum(w4_ab[k] * t4_ab[k] for k in range(6))

    p_h1b = _softmax_np(lg_h1b_cal)
    p_wj_af = _softmax_np(lg_wj_cal)
    p_af_ens = _softmax_np(lg_af_ens)
    p_h1b_wj = _softmax_np(lg_h1b_wj)
    p_full = _softmax_np(lg_full)

    # Marginalized 2D spatial probabilities of the full stack
    hemi_probs = np.column_stack([p_full[:, 0] + p_full[:, 1], p_full[:, 2] + p_full[:, 3]])
    ecc_probs = np.column_stack([p_full[:, 1] + p_full[:, 2], p_full[:, 0] + p_full[:, 3]])

    res = {
        "logits_stage3_6_full": lg_full,
        "probs_stage3_6_full": p_full,
        "probs_h1b_3seed": p_h1b,
        "probs_warmjoint_af": p_wj_af,
        "probs_af_ens": p_af_ens,
        "probs_h1b_plus_warmjoint": p_h1b_wj,
        "hemi_probs_full": hemi_probs,
        "ecc_probs_full": ecc_probs,
    }
    if single:
        return {k: v[0].astype(np.float32) for k, v in res.items()}
    return res


@dataclass
class FoldModelBundle:
    """Loaded, `.eval()`-locked neural models and non-neural `train_52` / `cal_16` artifacts for one fold."""

    fold: int
    h1b_models: dict[int, RefCAADModel]                    # 3 seeds: 42, 100, 2026
    bieeg_models: dict[int, BilateralSpatialEEGNet]        # 5 seeds: 42, 100, 2026, 7, 123
    m1v2_models: dict[int, DualPathCausalIMUTCN]           # 5 seeds: 42, 100, 2026, 7, 123
    warmjoint_models: dict[int, JointTemporalCrossModalNet]  # 5 seeds: 42, 100, 2026, 7, 123
    non_neural: FoldNonNeuralArtifact


@dataclass
class Stage36DeploymentBundle:
    """Verified frozen Stage 3.6 artifact bundle supporting Policy A (`oof_fold_lookup`) & Policy B (`fixed_fold`)."""

    runtime_identity: str
    fold_policy: str                  # 'oof_fold_lookup' or 'fixed_fold'
    fixed_fold: int | None
    device: torch.device
    split_manifest: dict[str, Any]
    split_manifest_sha256: str
    audio_layout: dict[str, Any]
    audio_layout_sha256: str
    h1b_seeds: tuple[int, ...]
    joint_seeds: tuple[int, ...]
    folds: dict[int, FoldModelBundle]
    content_to_outer_fold: dict[str, int]
    allowed_scientific_eval_contents: set[str]
    checkpoint_sha256_verified: dict[str, str]
    non_neural_reconstruction_audit: dict[str, Any]

    def resolve_fold_for_content(self, content_id: str | None) -> int:
        if self.fold_policy == "fixed_fold":
            assert self.fixed_fold is not None
            return int(self.fixed_fold)
        if not content_id or str(content_id) not in self.content_to_outer_fold:
            raise Stage36ArtifactError(
                f"Policy 'oof_fold_lookup' requires known content_id in split manifest; got '{content_id}'"
            )
        return int(self.content_to_outer_fold[str(content_id)])


def reconstruct_or_load_non_neural_artifacts(
    *,
    freeze_dir: Path,
    manifest: dict[str, Any],
    summary: dict[str, Any],
    artifact_out_dir: Path | None = None,
    eeg_all_for_train52: np.ndarray | None = None,
    y_all_for_train52: np.ndarray | None = None,
    sv2_for_train52: np.ndarray | None = None,
    fv2_for_train52: np.ndarray | None = None,
    has_imu_for_train52: np.ndarray | None = None,
    target_folds: Sequence[int] | None = None,
) -> tuple[dict[int, FoldNonNeuralArtifact], dict[str, Any]]:
    """Load persisted `fold_XX_deployment_artifact.npz` or deterministically reconstruct strictly on `train_52`."""
    fold_ids = sorted([int(mf["fold"]) for mf in manifest["folds"]])
    req_folds = fold_ids if target_folds is None else sorted([int(f) for f in target_folds])

    search_dirs: list[Path] = []
    if artifact_out_dir is not None:
        search_dirs.append(Path(artifact_out_dir))
    search_dirs.append(freeze_dir / "deployment_artifacts")

    existing_dir: Path | None = None
    for sd in search_dirs:
        if all((sd / f"fold_{f:02d}_deployment_artifact.npz").exists() for f in req_folds):
            existing_dir = sd
            break

    fusion_by_fold_raw = summary.get("fold_fusion_weights", {})
    if not fusion_by_fold_raw:
        raise Stage36ArtifactError("Missing `fold_fusion_weights` in `stage3_6_confirmatory_summary.json`!")

    out_arts: dict[int, FoldNonNeuralArtifact] = {}
    audit_info: dict[str, Any] = {
        "source": "loaded_persisted" if existing_dir is not None else "reconstructed_strictly_on_train_52",
        "folds": {},
    }

    if existing_dir is not None:
        for fnum in req_folds:
            npz_p = existing_dir / f"fold_{fnum:02d}_deployment_artifact.npz"
            sha = sha256_file(npz_p)
            with np.load(npz_p, allow_pickle=False) as z:
                fw = json.loads(str(z["fusion_weights_json"].item()))
                out_arts[fnum] = FoldNonNeuralArtifact(
                    fold=fnum,
                    imu_slow_scales=z["imu_slow_scales"].astype(np.float32),
                    imu_fast_scales=z["imu_fast_scales"].astype(np.float32),
                    rich_scaler_mean=z["rich_scaler_mean"].astype(np.float64),
                    rich_scaler_scale=z["rich_scaler_scale"].astype(np.float64),
                    rich_c4_coef=z["rich_c4_coef"].astype(np.float64),
                    rich_c4_intercept=z["rich_c4_intercept"].astype(np.float64),
                    rich_ch_coef=z["rich_ch_coef"].astype(np.float64),
                    rich_ch_intercept=z["rich_ch_intercept"].astype(np.float64),
                    rich_ce_coef=z["rich_ce_coef"].astype(np.float64),
                    rich_ce_intercept=z["rich_ce_intercept"].astype(np.float64),
                    fusion_weights=fw,
                    artifact_sha256=sha,
                )
            audit_info["folds"][str(fnum)] = {"path": str(npz_p), "sha256": sha}
        return out_arts, audit_info

    # Reconstruct strictly from `train_gidx` (`52` contents per fold) — zero leakage from inner_val/cal/outer_test
    if (
        eeg_all_for_train52 is None
        or y_all_for_train52 is None
        or sv2_for_train52 is None
        or fv2_for_train52 is None
        or has_imu_for_train52 is None
    ):
        raise Stage36ArtifactError(
            "Non-neural deployment artifacts (`fold_XX_deployment_artifact.npz`) are not yet persisted and "
            "`train_52` reconstruction arrays were not supplied."
        )

    save_dir = Path(artifact_out_dir) if artifact_out_dir is not None else (freeze_dir / "deployment_artifacts")
    try:
        save_dir.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise Stage36ArtifactError(
            f"Cannot write reconstructed deployment artifacts to `{save_dir}` (pass writable `artifact_out_dir`): {exc}"
        ) from exc

    oof_p = freeze_dir / "stage3_6_oof_predictions.npz"
    oof_rich = None
    if oof_p.exists():
        with np.load(oof_p, allow_pickle=True) as zo:
            if "richeeg96_logits" in zo:
                oof_rich = zo["richeeg96_logits"].astype(np.float64)

    mf_by_fold = {int(mf["fold"]): mf for mf in manifest["folds"]}
    max_rich_oof_diff = 0.0
    for fnum in req_folds:
        mf = mf_by_fold[fnum]
        tr_idx = np.asarray(mf["train_gidx"], dtype=np.int64)
        iv_idx = np.asarray(mf["inner_val_gidx"], dtype=np.int64)
        cal_idx = np.asarray(mf["calibration_gidx"], dtype=np.int64)
        te_idx = np.asarray(mf["outer_test_gidx"], dtype=np.int64)

        tr_set = set(tr_idx.tolist())
        if (tr_set & set(iv_idx.tolist())) or (tr_set & set(cal_idx.tolist())) or (tr_set & set(te_idx.tolist())):
            raise Stage36ArtifactError(f"Fold {fnum}: `train_gidx` overlaps non-train splits in split manifest!")

        tr_iv = tr_idx[has_imu_for_train52[tr_idx]]
        if len(tr_iv) == 0:
            tr_iv = tr_idx
        ss = compute_imu_train52_scales(
            sv2_for_train52[tr_iv],
            (SLOW_CHANNELS.index("bias_valid"), SLOW_CHANNELS.index("sample_valid")),
        )
        fs = compute_imu_train52_scales(
            fv2_for_train52[tr_iv],
            (FAST_CHANNELS.index("sample_valid"),),
        )

        X_tr = compute_rich_eeg96_features(eeg_all_for_train52[tr_idx]).astype(np.float64)
        sc = StandardScaler().fit(X_tr)
        Xtr_s = sc.transform(X_tr)
        y_tr = y_all_for_train52[tr_idx].astype(np.int64)

        c4 = LogisticRegression(C=0.02, max_iter=1500, random_state=42).fit(Xtr_s, y_tr)
        if list(c4.classes_.tolist()) != [0, 1, 2, 3]:
            raise Stage36ArtifactError(
                f"Fold {fnum}: RichEEG96 train split missing speaker classes; observed={c4.classes_.tolist()}"
            )
        ch = LogisticRegression(C=0.02, max_iter=1500, random_state=42).fit(Xtr_s, HEMI_OF_SPK[y_tr])
        ce = LogisticRegression(C=0.02, max_iter=1500, random_state=42).fit(Xtr_s, ECC_OF_SPK[y_tr])

        fw = fusion_by_fold_raw.get(str(fnum), fusion_by_fold_raw.get(fnum))
        if fw is None:
            raise Stage36ArtifactError(f"Missing `fold_fusion_weights` for fold {fnum}!")

        art = FoldNonNeuralArtifact(
            fold=fnum,
            imu_slow_scales=ss,
            imu_fast_scales=fs,
            rich_scaler_mean=sc.mean_.astype(np.float64),
            rich_scaler_scale=sc.scale_.astype(np.float64),
            rich_c4_coef=c4.coef_.astype(np.float64),
            rich_c4_intercept=c4.intercept_.astype(np.float64),
            rich_ch_coef=ch.coef_.astype(np.float64),
            rich_ch_intercept=ch.intercept_.astype(np.float64),
            rich_ce_coef=ce.coef_.astype(np.float64),
            rich_ce_intercept=ce.intercept_.astype(np.float64),
            fusion_weights=fw,
        )

        if oof_rich is not None and len(te_idx) > 0:
            pred_te = art.predict_richeeg96(eeg_all_for_train52[te_idx])["spk"]
            diff = float(np.max(np.abs(pred_te - oof_rich[te_idx])))
            max_rich_oof_diff = max(max_rich_oof_diff, diff)
            if diff > 1e-4:
                raise Stage36ArtifactError(
                    f"Reconstructed RichEEG96 fold {fnum} failed OOF parity check: max_diff={diff:.3e}"
                )

        dst = save_dir / f"fold_{fnum:02d}_deployment_artifact.npz"
        tmp = save_dir / f".tmp_{os.getpid()}_fold_{fnum:02d}.npz"
        np.savez_compressed(
            tmp,
            fold=np.array(fnum, dtype=np.int64),
            imu_slow_scales=art.imu_slow_scales,
            imu_fast_scales=art.imu_fast_scales,
            rich_scaler_mean=art.rich_scaler_mean,
            rich_scaler_scale=art.rich_scaler_scale,
            rich_c4_coef=art.rich_c4_coef,
            rich_c4_intercept=art.rich_c4_intercept,
            rich_ch_coef=art.rich_ch_coef,
            rich_ch_intercept=art.rich_ch_intercept,
            rich_ce_coef=art.rich_ce_coef,
            rich_ce_intercept=art.rich_ce_intercept,
            fusion_weights_json=np.array(json.dumps(fw)),
        )
        os.replace(tmp, dst)
        art.artifact_sha256 = sha256_file(dst)
        out_arts[fnum] = art
        audit_info["folds"][str(fnum)] = {
            "path": str(dst),
            "sha256": art.artifact_sha256,
            "n_train52_windows": int(len(tr_idx)),
            "n_train52_valid_imu_windows": int(len(tr_iv)),
        }

    audit_info["max_richeeg96_oof_abs_diff"] = max_rich_oof_diff
    manifest_dst = save_dir / "deployment_artifacts_manifest.json"
    tmp_m = save_dir / f".tmp_{os.getpid()}_manifest.json"
    tmp_m.write_text(json.dumps(audit_info, indent=2), encoding="utf-8")
    os.replace(tmp_m, manifest_dst)
    return out_arts, audit_info


def load_stage3_6_deployment_bundle(
    freeze_dir: str | Path,
    *,
    device: str | torch.device = "cpu",
    fold_policy: str = "oof_fold_lookup",
    fixed_fold: int = 0,
    artifact_out_dir: str | Path | None = None,
    verify_sha256: bool = True,
    train52_reconstruction_arrays: dict[str, np.ndarray] | None = None,
) -> Stage36DeploymentBundle:
    """Load & SHA-256-verify all Stage 3.6 neural branches, manifests, and non-neural fold artifacts.

    Fails loudly (`Stage36ArtifactError`) if any branch (`H1b`, `BiEEG`, `M1v2`, `WarmJoint`,
    `RichEEG96`, `(ss, fs)`, or `fold_fusion_weights`) or checkpoint is missing or mismatched.
    Explicitly forbids 5-fold ensembling on OOF data.
    """
    if fold_policy not in ("oof_fold_lookup", "fixed_fold"):
        raise ValueError(
            f"Invalid fold_policy '{fold_policy}'. Allowed: 'oof_fold_lookup' (Policy A) or "
            f"'fixed_fold' (Policy B). 5-fold ensembling is strictly forbidden to prevent training-fold leakage."
        )

    fdir = Path(freeze_dir)
    if not fdir.exists():
        raise Stage36ArtifactError(f"Stage 3.6 freeze directory does not exist: {fdir}")

    summary_p = fdir / "stage3_6_confirmatory_summary.json"
    manifest_p = fdir / "split_manifest_52_12_16_20.json"
    layout_p = fdir / "pinned_audio_layout.json"
    for req_p in (summary_p, manifest_p, layout_p):
        if not req_p.exists():
            raise Stage36ArtifactError(f"Required Stage 3.6 freeze file missing: {req_p}")

    summary = json.loads(summary_p.read_text(encoding="utf-8"))
    manifest_bytes = manifest_p.read_bytes()
    manifest_sha = sha256_bytes(manifest_bytes)
    if verify_sha256 and summary.get("split_manifest_sha256"):
        if manifest_sha != summary["split_manifest_sha256"]:
            raise Stage36ArtifactError(
                f"split_manifest SHA-256 mismatch: expected {summary['split_manifest_sha256']}, got {manifest_sha}"
            )
    manifest = json.loads(manifest_bytes.decode("utf-8"))

    layout_bytes = layout_p.read_bytes()
    layout_sha = sha256_bytes(layout_bytes)
    expected_layout_sha = summary.get("pinned_audio_layout", {}).get("sha256")
    if verify_sha256 and expected_layout_sha and layout_sha != expected_layout_sha:
        raise Stage36ArtifactError(
            f"pinned_audio_layout SHA-256 mismatch: expected {expected_layout_sha}, got {layout_sha}"
        )
    audio_layout = json.loads(layout_bytes.decode("utf-8"))

    h1b_seeds = tuple(int(s) for s in summary.get("h1b_seeds", list(EXPECTED_H1B_SEEDS)))
    joint_seeds = tuple(int(s) for s in summary.get("joint_seeds", list(EXPECTED_JOINT_SEEDS)))
    if not h1b_seeds or not joint_seeds:
        raise Stage36ArtifactError("Empty seed lists in Stage 3.6 summary!")

    content_to_fold: dict[str, int] = {}
    fold_outer_contents: dict[int, set[str]] = {}
    all_folds: list[int] = []
    for mf in manifest["folds"]:
        fnum = int(mf["fold"])
        all_folds.append(fnum)
        te_c = {str(c) for c in mf["outer_test_contents"]}
        fold_outer_contents[fnum] = te_c
        for c in te_c:
            if c in content_to_fold:
                raise Stage36ArtifactError(f"Content '{c}' appears in outer_test of multiple folds!")
            content_to_fold[c] = fnum

    if fold_policy == "fixed_fold":
        if int(fixed_fold) not in fold_outer_contents:
            raise Stage36ArtifactError(f"fixed_fold={fixed_fold} not in manifest folds {sorted(all_folds)}")
        target_folds = [int(fixed_fold)]
        allowed_contents = set(fold_outer_contents[int(fixed_fold)])
    else:
        target_folds = sorted(all_folds)
        allowed_contents = set(content_to_fold.keys())

    rec = train52_reconstruction_arrays or {}
    non_neural_by_fold, rec_audit = reconstruct_or_load_non_neural_artifacts(
        freeze_dir=fdir,
        manifest=manifest,
        summary=summary,
        artifact_out_dir=Path(artifact_out_dir) if artifact_out_dir is not None else None,
        eeg_all_for_train52=rec.get("eeg_all"),
        y_all_for_train52=rec.get("y_all"),
        sv2_for_train52=rec.get("sv2"),
        fv2_for_train52=rec.get("fv2"),
        has_imu_for_train52=rec.get("has_imu"),
        target_folds=target_folds,
    )

    dev = torch.device(device)
    ckpt_hashes_ref = summary.get("checkpoint_sha256", {})
    verified_hashes: dict[str, str] = {}
    loaded_folds: dict[int, FoldModelBundle] = {}

    for fnum in target_folds:
        h1b_mods: dict[int, RefCAADModel] = {}
        for hs in h1b_seeds:
            cp = fdir / "checkpoints" / f"h1b_s{hs}" / f"fold_{fnum:02d}.pt"
            if not cp.exists():
                raise Stage36ArtifactError(f"Missing required H1b checkpoint: {cp}")
            actual_sha = sha256_file(cp)
            exp_sha = ckpt_hashes_ref.get("h1b", {}).get(str(hs), {}).get(f"fold_{fnum:02d}")
            if verify_sha256 and exp_sha and actual_sha != exp_sha:
                raise Stage36ArtifactError(f"SHA-256 mismatch for {cp}: expected {exp_sha}, got {actual_sha}")
            verified_hashes[f"h1b_s{hs}/fold_{fnum:02d}.pt"] = actual_sha

            m_h = RefCAADModel(
                n_eeg_ch=FROZEN_H1B_CONFIG["n_eeg_ch"],
                norm_mode=FROZEN_H1B_CONFIG["norm_mode"],
                eeg_backbone=FROZEN_H1B_CONFIG["eeg_backbone"],
                n_segments=FROZEN_H1B_CONFIG["n_segments"],
                audio_n_bands=FROZEN_H1B_CONFIG["n_audio_bands"],
            )
            sd = torch.load(cp, map_location="cpu", weights_only=True)
            m_h.load_state_dict(sd, strict=True)
            m_h.to(dev).eval()
            for p in m_h.parameters():
                p.requires_grad_(False)
            h1b_mods[hs] = m_h

        bieeg_mods: dict[int, BilateralSpatialEEGNet] = {}
        m1v2_mods: dict[int, DualPathCausalIMUTCN] = {}
        wj_mods: dict[int, JointTemporalCrossModalNet] = {}
        for js in joint_seeds:
            jdir = fdir / "checkpoints" / f"joint_s{js}"
            for tag in ("bieeg", "m1v2", "warmjoint"):
                cp = jdir / f"{tag}_fold_{fnum:02d}.pt"
                if not cp.exists():
                    raise Stage36ArtifactError(f"Missing required {tag} checkpoint: {cp}")
                actual_sha = sha256_file(cp)
                exp_sha = ckpt_hashes_ref.get("joint", {}).get(str(js), {}).get(f"{tag}_fold_{fnum:02d}")
                if verify_sha256 and exp_sha and actual_sha != exp_sha:
                    raise Stage36ArtifactError(f"SHA-256 mismatch for {cp}: expected {exp_sha}, got {actual_sha}")
                verified_hashes[f"joint_s{js}/{tag}_fold_{fnum:02d}.pt"] = actual_sha

            m_e = BilateralSpatialEEGNet(hemi_dim=12, dropout=0.30)
            m_e.load_state_dict(torch.load(jdir / f"bieeg_fold_{fnum:02d}.pt", map_location="cpu", weights_only=True), strict=True)
            m_e.to(dev).eval()
            for p in m_e.parameters():
                p.requires_grad_(False)
            bieeg_mods[js] = m_e

            m_i = DualPathCausalIMUTCN(
                slow_in_ch=len(SLOW_V2_CHANNELS),
                fast_in_ch=len(FAST_V2_CHANNELS),
                path_dim=16,
                embed_dim=16,
                dropout=0.30,
            )
            m_i.load_state_dict(torch.load(jdir / f"m1v2_fold_{fnum:02d}.pt", map_location="cpu", weights_only=True), strict=True)
            m_i.to(dev).eval()
            for p in m_i.parameters():
                p.requires_grad_(False)
            m1v2_mods[js] = m_i

            m_j = JointTemporalCrossModalNet(
                slow_in_ch=len(SLOW_V2_CHANNELS),
                fast_in_ch=len(FAST_V2_CHANNELS),
                eeg_hemi_dim=12,
                imu_path_dim=16,
                token_dim=24,
                dropout=0.30,
            )
            m_j.load_state_dict(
                torch.load(jdir / f"warmjoint_fold_{fnum:02d}.pt", map_location="cpu", weights_only=True),
                strict=True,
            )
            m_j.to(dev).eval()
            for p in m_j.parameters():
                p.requires_grad_(False)
            wj_mods[js] = m_j

        loaded_folds[fnum] = FoldModelBundle(
            fold=fnum,
            h1b_models=h1b_mods,
            bieeg_models=bieeg_mods,
            m1v2_models=m1v2_mods,
            warmjoint_models=wj_mods,
            non_neural=non_neural_by_fold[fnum],
        )

    return Stage36DeploymentBundle(
        runtime_identity=RUNTIME_IDENTITY,
        fold_policy=fold_policy,
        fixed_fold=int(fixed_fold) if fold_policy == "fixed_fold" else None,
        device=dev,
        split_manifest=manifest,
        split_manifest_sha256=manifest_sha,
        audio_layout=audio_layout,
        audio_layout_sha256=layout_sha,
        h1b_seeds=h1b_seeds,
        joint_seeds=joint_seeds,
        folds=loaded_folds,
        content_to_outer_fold=content_to_fold,
        allowed_scientific_eval_contents=allowed_contents,
        checkpoint_sha256_verified=verified_hashes,
        non_neural_reconstruction_audit=rec_audit,
    )


class Stage36OnlineAggregator:
    """Label-free online temporal prediction aggregator across `10s..30s` windows.

    Tracks four causal rules simultaneously:
      1. `stage3_6_overlap_logprob`: exact Stage 3.6 sum of log-probabilities across overlapping windows.
      2. `cumulative_sum`: cumulative sum of fused pre-softmax canonical logits.
      3. `non_overlapping_logprob`: sum of log-probabilities on disjoint 10s windows (`pos % 2 == 0`).
      4. `ewma_logprob`: exponentially weighted moving average (`alpha = 0.5`) of log-probabilities.
    """

    def __init__(self, n_speakers: int = N_SPEAKERS, ewma_alpha: float = 0.5) -> None:
        if not (0.0 < ewma_alpha <= 1.0):
            raise ValueError(f"ewma_alpha must be in (0, 1], got {ewma_alpha}")
        self.n_speakers = int(n_speakers)
        self.ewma_alpha = float(ewma_alpha)
        self.n_windows = 0
        self.overlap_sum_logprobs = np.zeros(self.n_speakers, dtype=np.float64)
        self.cumulative_sum_logits = np.zeros(self.n_speakers, dtype=np.float64)
        self.non_overlapping_logprobs = np.zeros(self.n_speakers, dtype=np.float64)
        self.ewma_logprobs = np.zeros(self.n_speakers, dtype=np.float64)

    def reset(self) -> None:
        self.n_windows = 0
        self.overlap_sum_logprobs.fill(0.0)
        self.cumulative_sum_logits.fill(0.0)
        self.non_overlapping_logprobs.fill(0.0)
        self.ewma_logprobs.fill(0.0)

    def update(
        self,
        canonical_logits: np.ndarray,
        canonical_probs: np.ndarray,
        *,
        window_pos_in_session: int | None = None,
    ) -> dict[str, Any]:
        pos = self.n_windows if window_pos_in_session is None else int(window_pos_in_session)
        lg = np.asarray(canonical_logits, dtype=np.float64).reshape(-1)
        pr = np.clip(np.asarray(canonical_probs, dtype=np.float64).reshape(-1), 1e-12, 1.0)
        pr = pr / np.sum(pr)
        lp = np.log(pr)

        self.overlap_sum_logprobs += lp
        self.cumulative_sum_logits += lg
        if pos % 2 == 0:
            self.non_overlapping_logprobs += lp
        if self.n_windows == 0:
            self.ewma_logprobs = lp.copy()
        else:
            self.ewma_logprobs = self.ewma_alpha * lp + (1.0 - self.ewma_alpha) * self.ewma_logprobs
        self.n_windows += 1

        return {
            "window_pred_speaker": int(np.argmax(pr)),
            "overlap_logprob_pred_speaker": int(np.argmax(self.overlap_sum_logprobs)),
            "overlap_logprob_probs": _softmax_np(self.overlap_sum_logprobs[None, :])[0].astype(np.float32),
            "cumulative_pred_speaker": int(np.argmax(self.cumulative_sum_logits)),
            "non_overlapping_pred_speaker": int(np.argmax(self.non_overlapping_logprobs)),
            "ewma_pred_speaker": int(np.argmax(self.ewma_logprobs)),
        }


@dataclass
class Stage36WindowWorkItem:
    """Self-contained causal 10-second multimodal window placed onto `Stage36BoundedInferenceQueue`."""

    window_seq_id: int
    session_id: str
    content_id: str
    session_window_pos: int
    fold: int
    global_window_index: int
    window_start_sec: float
    window_end_sec: float
    window_start_unix: float
    window_end_unix: float
    eeg_window_tc: np.ndarray        # (640, 6) float32
    audio_windows_ktm: np.ndarray    # (4, 640, 8) float32
    imu_slow_v2: np.ndarray          # (640, 9) float32 unscaled (scaled by fold `ss` in worker/prep)
    imu_fast_v2: np.ndarray          # (640, 12) float32 unscaled (scaled by fold `fs` in worker/prep)
    has_imu: bool
    imu_sample_valid_frac: float
    imu_bias_valid_frac: float
    imu_nan_rows_dropped: int
    imu_ooo_rows_dropped: int
    perm_slot_to_spk: np.ndarray     # (4,) int64 deterministic label-free permutation
    eeg_info: dict[str, Any]
    window_arrival_wall_ts: float
    window_ready_wall_ts: float
    ingest_dsp_timings_ms: dict[str, float]
    queue_depth_at_enqueue: int = 0
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class Stage36DecisionEvent:
    """Full-stack `STAGE3_6_FULL_FACTORIZED` prediction, branch scores, and 25-stage timing event."""

    runtime_identity: str
    trace_id: str
    window_seq_id: int
    session_id: str
    content_id: str
    session_window_pos: int
    fold: int
    global_window_index: int
    window_start_sec: float
    window_end_sec: float
    window_start_unix: float
    window_end_unix: float
    has_imu: bool
    imu_sample_valid_frac: float
    imu_bias_valid_frac: float
    perm_slot_to_spk: np.ndarray

    # Branch canonical 4-speaker logits & probabilities
    h1b_3seed_logits: np.ndarray
    warmjoint_5seed_logits: np.ndarray
    bieeg_5seed_logits: np.ndarray
    m1v2_5seed_logits: np.ndarray
    richeeg96_logits: np.ndarray

    warmjoint_hemi_logits: np.ndarray
    warmjoint_ecc_logits: np.ndarray
    bieeg_hemi_logits: np.ndarray
    bieeg_ecc_logits: np.ndarray
    m1v2_hemi_logits: np.ndarray
    m1v2_ecc_logits: np.ndarray
    richeeg96_hemi_logits: np.ndarray
    richeeg96_ecc_logits: np.ndarray

    fused_logits: np.ndarray
    probs_stage3_6_full: np.ndarray
    probs_h1b_3seed: np.ndarray
    probs_warmjoint_af: np.ndarray
    probs_af_ens: np.ndarray
    probs_h1b_plus_warmjoint: np.ndarray
    hemi_probs_full: np.ndarray
    ecc_probs_full: np.ndarray

    pred_speaker: int
    pred_confidence: float
    pred_entropy_bits: float
    overlap_logprob_pred_speaker: int
    overlap_logprob_probs: np.ndarray
    cumulative_pred_speaker: int
    non_overlapping_pred_speaker: int
    ewma_pred_speaker: int

    # Intermediate tensors retained optionally for parity auditing
    eeg_window_tc: np.ndarray | None
    audio_windows_ktm: np.ndarray | None
    mod_eq_cands: np.ndarray | None
    qmatch_cands: np.ndarray | None
    imu_slow_v2: np.ndarray | None
    imu_fast_v2: np.ndarray | None

    # Timing & queue telemetry
    window_arrival_wall_ts: float
    window_ready_wall_ts: float
    processing_start_wall_ts: float
    processing_end_wall_ts: float
    decision_emission_wall_ts: float
    queue_wait_ms: float
    total_window_compute_ms: float
    end_to_end_window_latency_ms: float
    queue_depth_at_enqueue: int
    queue_depth_at_dequeue: int
    deadline_budget_ms: float
    deadline_missed: bool
    cumulative_deadline_misses: int
    cumulative_dropped_windows: int
    host_to_device_bytes: int
    stage_timings_ms: dict[str, float]
    detected_bads: list[str]
    metadata: dict[str, Any] = field(default_factory=dict)


class _CudaSyncTimer:
    """CUDA-Event-synchronized timer on GPU; high-resolution `perf_counter()` timer on CPU."""

    def __init__(self, device: torch.device) -> None:
        self.is_cuda = device.type == "cuda" and torch.cuda.is_available()
        self.device = device
        self._ev_start = torch.cuda.Event(enable_timing=True) if self.is_cuda else None
        self._ev_end = torch.cuda.Event(enable_timing=True) if self.is_cuda else None
        self._t0 = 0.0

    def start(self) -> None:
        if self.is_cuda and self._ev_start is not None:
            torch.cuda.synchronize(self.device)
            self._ev_start.record()
        else:
            self._t0 = time.perf_counter()

    def stop_ms(self) -> float:
        if self.is_cuda and self._ev_start is not None and self._ev_end is not None:
            self._ev_end.record()
            torch.cuda.synchronize(self.device)
            return float(self._ev_start.elapsed_time(self._ev_end))
        return (time.perf_counter() - self._t0) * 1000.0


class Stage36BoundedInferenceQueue:
    """Thread-safe bounded inference queue executing all 5 Stage 3.6 branches + factorized fusion."""

    def __init__(
        self,
        bundle: Stage36DeploymentBundle,
        *,
        maxsize: int = 8,
        overflow_policy: str = "drop_oldest",
        deadline_budget_ms: float = 5000.0,
        ewma_alpha: float = 0.5,
        retain_intermediate_tensors: bool = False,
        worker_artificial_delay_ms: float = 0.0,
        melt: MELTCollector | None = None,
        latest_resource_fn: Callable[[], dict[str, Any] | None] | None = None,
        on_decision: Callable[[Stage36DecisionEvent], None] | None = None,
        start_worker: bool = True,
    ) -> None:
        if bundle.runtime_identity != RUNTIME_IDENTITY:
            raise Stage36ArtifactError(f"Invalid bundle identity '{bundle.runtime_identity}'")
        if maxsize <= 0:
            raise ValueError(f"maxsize must be >= 1, got {maxsize}")
        if overflow_policy not in ("drop_oldest", "reject_newest", "block"):
            raise ValueError(f"Unknown overflow_policy '{overflow_policy}'")

        self.bundle = bundle
        self.device = bundle.device
        self.maxsize = int(maxsize)
        self.overflow_policy = overflow_policy
        self.deadline_budget_ms = float(deadline_budget_ms)
        self.ewma_alpha = float(ewma_alpha)
        self.retain_intermediate_tensors = bool(retain_intermediate_tensors)
        self.worker_artificial_delay_ms = max(0.0, float(worker_artificial_delay_ms))
        self.melt = melt
        self.latest_resource_fn = latest_resource_fn
        self.on_decision = on_decision

        self._queue: deque[Stage36WindowWorkItem] = deque()
        self._cond = threading.Condition()
        self._in_flight = 0
        self._stopped = False

        self._aggregators: dict[str, Stage36OnlineAggregator] = {}
        self._emitted: list[Stage36DecisionEvent] = []
        self.dropped_windows: list[dict[str, Any]] = []
        self.deadline_miss_count = 0
        self.max_observed_queue_depth = 0
        self.total_enqueued = 0
        self.total_processed = 0
        self._worker_error: BaseException | None = None

        self._worker_thread: threading.Thread | None = None
        if start_worker:
            self.start()

    def start(self) -> None:
        with self._cond:
            if self._worker_thread is not None and self._worker_thread.is_alive():
                return
            self._stopped = False
            self._worker_thread = threading.Thread(
                target=self._worker_loop, name="Stage36InferenceWorker", daemon=True
            )
            self._worker_thread.start()

    def stop(self, timeout_sec: float = 15.0) -> None:
        with self._cond:
            self._stopped = True
            self._cond.notify_all()
        if self._worker_thread is not None:
            self._worker_thread.join(timeout=timeout_sec)

    def reset_session_aggregator(self, session_id: str) -> None:
        with self._cond:
            if session_id in self._aggregators:
                self._aggregators[session_id].reset()

    def reset_all(self) -> None:
        with self._cond:
            self._queue.clear()
            self._aggregators.clear()
            self._emitted.clear()
            self.dropped_windows.clear()
            self.deadline_miss_count = 0
            self.max_observed_queue_depth = 0
            self.total_enqueued = 0
            self.total_processed = 0
            self._worker_error = None

    def enqueue(self, item: Stage36WindowWorkItem) -> bool:
        with self._cond:
            if self._worker_error is not None:
                raise RuntimeError("Stage 3.6 inference worker failed previously") from self._worker_error

            if len(self._queue) >= self.maxsize:
                if self.overflow_policy == "drop_oldest":
                    evicted = self._queue.popleft()
                    drop_rec = {
                        "window_seq_id": evicted.window_seq_id,
                        "global_window_index": evicted.global_window_index,
                        "session_id": evicted.session_id,
                        "window_start_sec": evicted.window_start_sec,
                        "window_end_sec": evicted.window_end_sec,
                        "reason": "queue_full_drop_oldest",
                        "dropped_at_wall_ts": time.perf_counter(),
                    }
                    self.dropped_windows.append(drop_rec)
                    if self.melt is not None:
                        self.melt.record_event(
                            "queue_drop",
                            session_id=evicted.session_id,
                            window_id=evicted.global_window_index,
                            fold=evicted.fold,
                            device=str(self.device),
                            component="bounded_inference_queue",
                            details=drop_rec,
                        )
                elif self.overflow_policy == "reject_newest":
                    rej_rec = {
                        "window_seq_id": item.window_seq_id,
                        "global_window_index": item.global_window_index,
                        "session_id": item.session_id,
                        "window_start_sec": item.window_start_sec,
                        "window_end_sec": item.window_end_sec,
                        "reason": "queue_full_reject_newest",
                        "dropped_at_wall_ts": time.perf_counter(),
                    }
                    self.dropped_windows.append(rej_rec)
                    if self.melt is not None:
                        self.melt.record_event(
                            "queue_rejection",
                            session_id=item.session_id,
                            window_id=item.global_window_index,
                            fold=item.fold,
                            device=str(self.device),
                            component="bounded_inference_queue",
                            details=rej_rec,
                        )
                    return False
                else:  # block
                    while len(self._queue) >= self.maxsize and not self._stopped:
                        self._cond.wait(timeout=0.05)
                    if self._stopped:
                        return False

            depth = len(self._queue) + self._in_flight
            item.queue_depth_at_enqueue = depth
            self._queue.append(item)
            self.total_enqueued += 1
            self.max_observed_queue_depth = max(self.max_observed_queue_depth, len(self._queue) + self._in_flight)
            if self.melt is not None:
                self.melt.record_event(
                    "queue_insertion",
                    session_id=item.session_id,
                    window_id=item.global_window_index,
                    fold=item.fold,
                    device=str(self.device),
                    component="bounded_inference_queue",
                    details={"queue_depth": depth, "maxsize": self.maxsize},
                )
            self._cond.notify()
            return True

    def drain_one_sync(self) -> Stage36DecisionEvent | None:
        with self._cond:
            if not self._queue:
                return None
            item = self._queue.popleft()
            q_depth_deq = len(self._queue)
            self._in_flight += 1
        try:
            ev = self._execute_item(item, q_depth_deq)
            with self._cond:
                self._emitted.append(ev)
                self.total_processed += 1
                self._in_flight -= 1
                self._cond.notify_all()
            if self.on_decision is not None:
                self.on_decision(ev)
            return ev
        except BaseException:
            with self._cond:
                self._in_flight -= 1
                self._cond.notify_all()
            raise

    def flush(self, timeout_sec: float = 120.0) -> None:
        deadline = time.perf_counter() + float(timeout_sec)
        with self._cond:
            while (len(self._queue) > 0 or self._in_flight > 0) and self._worker_error is None:
                rem = deadline - time.perf_counter()
                if rem <= 0:
                    raise TimeoutError(
                        f"Timed out flushing Stage 3.6 queue (queued={len(self._queue)}, in_flight={self._in_flight})"
                    )
                self._cond.wait(timeout=min(0.1, rem))
            if self._worker_error is not None:
                raise RuntimeError("Stage 3.6 inference worker raised an exception") from self._worker_error

    def get_emitted_decisions(self) -> list[Stage36DecisionEvent]:
        with self._cond:
            return list(self._emitted)

    def queue_summary(self) -> dict[str, Any]:
        with self._cond:
            return {
                "runtime_identity": RUNTIME_IDENTITY,
                "fold_policy": self.bundle.fold_policy,
                "fixed_fold": self.bundle.fixed_fold,
                "maxsize": self.maxsize,
                "overflow_policy": self.overflow_policy,
                "deadline_budget_ms": self.deadline_budget_ms,
                "total_enqueued": self.total_enqueued,
                "total_processed": self.total_processed,
                "dropped_window_count": len(self.dropped_windows),
                "dropped_windows": list(self.dropped_windows),
                "deadline_miss_count": self.deadline_miss_count,
                "max_observed_queue_depth": self.max_observed_queue_depth,
                "current_queue_depth": len(self._queue),
            }

    def _worker_loop(self) -> None:
        while True:
            with self._cond:
                while not self._queue and not self._stopped:
                    self._cond.wait(timeout=0.05)
                if not self._queue and self._stopped:
                    return
                item = self._queue.popleft()
                q_depth_deq = len(self._queue)
                self._in_flight += 1
                self._cond.notify_all()

            try:
                ev = self._execute_item(item, q_depth_deq)
                with self._cond:
                    self._emitted.append(ev)
                    self.total_processed += 1
                    self._in_flight -= 1
                    self._cond.notify_all()
                if self.on_decision is not None:
                    self.on_decision(ev)
            except BaseException as exc:
                if self.melt is not None:
                    self.melt.record_event(
                        "runtime_error",
                        session_id=item.session_id,
                        window_id=item.global_window_index,
                        fold=item.fold,
                        device=str(self.device),
                        component="inference_worker",
                        details={"error": str(exc)},
                    )
                    self.melt.record_log(
                        "ERROR",
                        "inference_worker",
                        "Worker failed executing window",
                        session_id=item.session_id,
                        window_id=item.global_window_index,
                        fold=item.fold,
                        device=str(self.device),
                        error_info=repr(exc),
                    )
                with self._cond:
                    self._worker_error = exc
                    self._in_flight -= 1
                    self._cond.notify_all()
                return

    @torch.inference_mode()
    def _execute_item(self, item: Stage36WindowWorkItem, q_depth_deq: int) -> Stage36DecisionEvent:
        proc_start = time.perf_counter()
        if self.melt is not None:
            self.melt.record_event(
                "inference_start",
                session_id=item.session_id,
                window_id=item.global_window_index,
                fold=item.fold,
                device=str(self.device),
                component="inference_worker",
                perf_ts=proc_start,
            )

        if self.worker_artificial_delay_ms > 0.0:
            time.sleep(self.worker_artificial_delay_ms / 1000.0)

        if item.fold not in self.bundle.folds:
            raise Stage36ArtifactError(f"Requested fold {item.fold} is not loaded in bundle {list(self.bundle.folds)}")
        fb = self.bundle.folds[item.fold]
        nn_art = fb.non_neural
        perm = np.asarray(item.perm_slot_to_spk, dtype=np.int64)
        gpu_timer = _CudaSyncTimer(self.device)

        # Stage 11: Audio 4-8 Hz modulation equalization
        t0 = time.perf_counter()
        A_1 = item.audio_windows_ktm[np.newaxis, ...]  # (1, 4, 640, 8)
        A_eq = equalize_modulation_4_8_hz(A_1, fs=float(TARGET_FS), low_hz=4.0, high_hz=8.0, taper_hz=1.0)
        audio_mod_eq_ms = (time.perf_counter() - t0) * 1000.0

        # Stage 12: Per-band candidate quantile matching & deterministic slot permutation
        t0 = time.perf_counter()
        A_qm = quantile_match_multiband_candidates(A_eq)  # (1, 4, 640, 8)
        A_perm = np.ascontiguousarray(A_qm[0, perm, :, :], dtype=np.float32)  # (4, 640, 8)
        audio_qmatch_ms = (time.perf_counter() - t0) * 1000.0

        # Stage 17: Contiguous tensor preparation & fold-local `train_52` IMU scaling
        t0 = time.perf_counter()
        eeg_1 = np.ascontiguousarray(item.eeg_window_tc[np.newaxis, ...], dtype=np.float32)  # (1, 640, 6)
        aud_list_np = [np.ascontiguousarray(A_perm[k : k + 1, :, :], dtype=np.float32) for k in range(N_SPEAKERS)]
        slow_sc = np.ascontiguousarray(
            (item.imu_slow_v2 / nn_art.imu_slow_scales[None, :])[np.newaxis, ...], dtype=np.float32
        )  # (1, 640, 9)
        fast_sc = np.ascontiguousarray(
            (item.imu_fast_v2 / nn_art.imu_fast_scales[None, :])[np.newaxis, ...], dtype=np.float32
        )  # (1, 640, 12)
        has_imu_np = np.array([1.0 if item.has_imu else 0.0], dtype=np.float32)
        perm_np = np.ascontiguousarray(perm[np.newaxis, :], dtype=np.int64)

        h2d_bytes = int(
            eeg_1.nbytes
            + sum(a.nbytes for a in aud_list_np)
            + slow_sc.nbytes
            + fast_sc.nbytes
            + has_imu_np.nbytes
            + perm_np.nbytes
        )
        tensor_prep_ms = (time.perf_counter() - t0) * 1000.0

        # Stage 18: Synchronized Host -> Device transfer
        gpu_timer.start()
        eeg_t = torch.from_numpy(eeg_1).to(self.device)
        aud_t = [torch.from_numpy(a).to(self.device) for a in aud_list_np]
        slow_t = torch.from_numpy(slow_sc).to(self.device)
        fast_t = torch.from_numpy(fast_sc).to(self.device)
        has_imu_t = torch.from_numpy(has_imu_np).to(self.device)
        perm_t = torch.from_numpy(perm_np).to(device=self.device, dtype=torch.long)
        host_to_device_transfer_ms = gpu_timer.stop_ms()
        if self.device.type == "cpu":
            h2d_bytes = 0  # Zero PCIe transfer on pure CPU execution

        # Stage 19: H1b 3-seed forward pass (`RefCAADModel`) -> canonical 4-speaker logits
        gpu_timer.start()
        h1b_slot_acc = torch.zeros((1, N_SPEAKERS), device=self.device, dtype=torch.float64)
        for hs in self.bundle.h1b_seeds:
            m_h = fb.h1b_models[hs]
            out_h = m_h(eeg=eeg_t, audio=aud_t, spk_of_slot=perm_t)
            h1b_slot_acc += out_h["logits"].to(torch.float64)
        h1b_slot_mean = (h1b_slot_acc / float(len(self.bundle.h1b_seeds))).squeeze(0).cpu().numpy()
        h1b_canon = np.empty(N_SPEAKERS, dtype=np.float64)
        h1b_canon[perm] = h1b_slot_mean
        h1b_3seed_infer_ms = gpu_timer.stop_ms()

        # Stage 20: BiEEG 5-seed forward pass (`BilateralSpatialEEGNet`)
        gpu_timer.start()
        be_spk = torch.zeros((1, 4), device=self.device, dtype=torch.float64)
        be_hem = torch.zeros((1, 2), device=self.device, dtype=torch.float64)
        be_ecc = torch.zeros((1, 2), device=self.device, dtype=torch.float64)
        nj = float(len(self.bundle.joint_seeds))
        for js in self.bundle.joint_seeds:
            o_e = fb.bieeg_models[js](eeg_t)
            be_spk += o_e["logits_spk"].to(torch.float64)
            be_hem += o_e["logits_hemi"].to(torch.float64)
            be_ecc += o_e["logits_ecc"].to(torch.float64)
        bieeg_out = {
            "spk": (be_spk / nj).squeeze(0).cpu().numpy(),
            "hemi": (be_hem / nj).squeeze(0).cpu().numpy(),
            "ecc": (be_ecc / nj).squeeze(0).cpu().numpy(),
        }
        bieeg_5seed_infer_ms = gpu_timer.stop_ms()

        # Stage 21: M1v2 5-seed forward pass (`DualPathCausalIMUTCN`)
        gpu_timer.start()
        mi_spk = torch.zeros((1, 4), device=self.device, dtype=torch.float64)
        mi_hem = torch.zeros((1, 2), device=self.device, dtype=torch.float64)
        mi_ecc = torch.zeros((1, 2), device=self.device, dtype=torch.float64)
        for js in self.bundle.joint_seeds:
            o_i = fb.m1v2_models[js](slow_t, fast_t, has_imu=has_imu_t)
            mi_spk += o_i["logits_spk"].to(torch.float64)
            mi_hem += o_i["logits_hemi"].to(torch.float64)
            mi_ecc += o_i["logits_ecc"].to(torch.float64)
        m1v2_out = {
            "spk": (mi_spk / nj).squeeze(0).cpu().numpy(),
            "hemi": (mi_hem / nj).squeeze(0).cpu().numpy(),
            "ecc": (mi_ecc / nj).squeeze(0).cpu().numpy(),
        }
        m1v2_5seed_infer_ms = gpu_timer.stop_ms()

        # Stage 22: WarmJoint 5-seed forward pass (`JointTemporalCrossModalNet`)
        gpu_timer.start()
        wj_jnt = torch.zeros((1, 4), device=self.device, dtype=torch.float64)
        wj_hem = torch.zeros((1, 2), device=self.device, dtype=torch.float64)
        wj_ecc = torch.zeros((1, 2), device=self.device, dtype=torch.float64)
        for js in self.bundle.joint_seeds:
            o_j = fb.warmjoint_models[js](eeg_t, slow_t, fast_t, has_imu=has_imu_t)
            wj_jnt += o_j["logits_joint"].to(torch.float64)
            wj_hem += o_j["logits_hemi"].to(torch.float64)
            wj_ecc += o_j["logits_ecc"].to(torch.float64)
        warmjoint_out = {
            "joint": (wj_jnt / nj).squeeze(0).cpu().numpy(),
            "hemi": (wj_hem / nj).squeeze(0).cpu().numpy(),
            "ecc": (wj_ecc / nj).squeeze(0).cpu().numpy(),
        }
        warmjoint_5seed_infer_ms = gpu_timer.stop_ms()

        # Stage 23: RichEEG96 feature extraction + `train_52` StandardScaler + 3 LogisticRegression heads
        t0 = time.perf_counter()
        rich_raw = nn_art.predict_richeeg96(eeg_1)
        richeeg96_out = {k: v[0] for k, v in rich_raw.items()}
        richeeg96_infer_ms = (time.perf_counter() - t0) * 1000.0

        # Stage 24: Fold-specific calibration & factorized fusion
        t0 = time.perf_counter()
        fused = apply_stage3_6_factorized_fusion(
            h1b_logits=h1b_canon,
            warmjoint_out=warmjoint_out,
            bieeg_out=bieeg_out,
            m1v2_out=m1v2_out,
            richeeg96_out=richeeg96_out,
            fusion_weights=nn_art.fusion_weights,
        )
        calibration_fusion_ms = (time.perf_counter() - t0) * 1000.0
        proc_end = time.perf_counter()

        # Stage 25: Online multi-rule temporal aggregation & decision emission
        t0_emit = time.perf_counter()
        p_full = fused["probs_stage3_6_full"]
        p_safe = np.clip(p_full.astype(np.float64), 1e-12, 1.0)
        p_safe = p_safe / np.sum(p_safe)
        pred_conf = float(np.max(p_safe))
        pred_ent_bits = float(-np.sum(p_safe * np.log2(p_safe)))

        with self._cond:
            agg = self._aggregators.get(item.session_id)
            if agg is None:
                agg = Stage36OnlineAggregator(n_speakers=N_SPEAKERS, ewma_alpha=self.ewma_alpha)
                self._aggregators[item.session_id] = agg
            agg_out = agg.update(
                fused["logits_stage3_6_full"],
                p_full,
                window_pos_in_session=item.session_window_pos,
            )
            emit_ts = time.perf_counter()
            aggregation_decision_emit_ms = (emit_ts - t0_emit) * 1000.0

            queue_wait_ms = max(0.0, (proc_start - item.window_ready_wall_ts) * 1000.0)
            e2e_ms = max(0.0, (emit_ts - item.window_arrival_wall_ts) * 1000.0)
            missed = bool(e2e_ms > self.deadline_budget_ms)
            if missed:
                self.deadline_miss_count += 1
            cum_misses = self.deadline_miss_count
            cum_drops = len(self.dropped_windows)

        stage_ms: dict[str, float] = {
            **item.ingest_dsp_timings_ms,
            "audio_mod_eq_ms": audio_mod_eq_ms,
            "audio_qmatch_ms": audio_qmatch_ms,
            "queue_wait_ms": queue_wait_ms,
            "tensor_prep_ms": tensor_prep_ms,
            "host_to_device_transfer_ms": host_to_device_transfer_ms,
            "h1b_3seed_infer_ms": h1b_3seed_infer_ms,
            "bieeg_5seed_infer_ms": bieeg_5seed_infer_ms,
            "m1v2_5seed_infer_ms": m1v2_5seed_infer_ms,
            "warmjoint_5seed_infer_ms": warmjoint_5seed_infer_ms,
            "richeeg96_infer_ms": richeeg96_infer_ms,
            "calibration_fusion_ms": calibration_fusion_ms,
            "aggregation_decision_emit_ms": aggregation_decision_emit_ms,
        }
        for k in STAGE3_6_LATENCY_SPAN_KEYS:
            stage_ms.setdefault(k, 0.0)

        total_compute_ms = sum(v for k, v in stage_ms.items() if k in STAGE3_6_LATENCY_SPAN_KEYS and k != "queue_wait_ms")
        stage_ms["total_window_compute_ms"] = total_compute_ms
        stage_ms["end_to_end_window_latency_ms"] = e2e_ms

        trace_id = f"local-g{item.global_window_index:05d}-s{item.window_seq_id:05d}"
        if self.melt is not None:
            res_snap = self.latest_resource_fn() if self.latest_resource_fn is not None else None
            trace_id = self.melt.record_window_metrics_and_trace(
                window_seq_id=item.window_seq_id,
                global_window_index=item.global_window_index,
                session_id=item.session_id,
                session_window_pos=item.session_window_pos,
                fold=item.fold,
                device=str(self.device),
                window_start_sec=item.window_start_sec,
                window_end_sec=item.window_end_sec,
                arrival_perf_ts=item.window_arrival_wall_ts,
                ready_perf_ts=item.window_ready_wall_ts,
                proc_start_perf_ts=proc_start,
                emit_perf_ts=emit_ts,
                stage_timings_ms=stage_ms,
                queue_depth_at_enqueue=item.queue_depth_at_enqueue,
                queue_depth_at_dequeue=q_depth_deq,
                deadline_budget_ms=self.deadline_budget_ms,
                deadline_missed=missed,
                cumulative_deadline_misses=cum_misses,
                cumulative_dropped_windows=cum_drops,
                has_imu=item.has_imu,
                imu_sample_valid_frac=item.imu_sample_valid_frac,
                imu_bias_valid_frac=item.imu_bias_valid_frac,
                imu_nan_rows_dropped=item.imu_nan_rows_dropped,
                imu_ooo_rows_dropped=item.imu_ooo_rows_dropped,
                eeg_detected_bads_count=len(item.eeg_info.get("detected_bads", [])),
                host_to_device_bytes=h2d_bytes,
                pred_speaker=int(agg_out["window_pred_speaker"]),
                pred_confidence=pred_conf,
                pred_entropy_bits=pred_ent_bits,
                latest_resource_sample=res_snap,
            )
            self.melt.record_event(
                "inference_complete",
                session_id=item.session_id,
                window_id=item.global_window_index,
                fold=item.fold,
                device=str(self.device),
                component="inference_worker",
                details={"trace_id": trace_id, "compute_ms": round(total_compute_ms, 3)},
                perf_ts=proc_end,
            )
            self.melt.record_event(
                "prediction_emitted",
                session_id=item.session_id,
                window_id=item.global_window_index,
                fold=item.fold,
                device=str(self.device),
                component="inference_worker",
                details={
                    "trace_id": trace_id,
                    "pred_speaker": int(agg_out["window_pred_speaker"]),
                    "overlap_pred_speaker": int(agg_out["overlap_logprob_pred_speaker"]),
                    "confidence": round(pred_conf, 4),
                    "e2e_latency_ms": round(e2e_ms, 3),
                },
                perf_ts=emit_ts,
            )
            if missed:
                self.melt.record_event(
                    "deadline_miss",
                    session_id=item.session_id,
                    window_id=item.global_window_index,
                    fold=item.fold,
                    device=str(self.device),
                    component="inference_worker",
                    details={"e2e_latency_ms": round(e2e_ms, 3), "budget_ms": self.deadline_budget_ms},
                    perf_ts=emit_ts,
                )

        keep = self.retain_intermediate_tensors
        return Stage36DecisionEvent(
            runtime_identity=RUNTIME_IDENTITY,
            trace_id=trace_id,
            window_seq_id=item.window_seq_id,
            session_id=item.session_id,
            content_id=item.content_id,
            session_window_pos=item.session_window_pos,
            fold=item.fold,
            global_window_index=item.global_window_index,
            window_start_sec=item.window_start_sec,
            window_end_sec=item.window_end_sec,
            window_start_unix=item.window_start_unix,
            window_end_unix=item.window_end_unix,
            has_imu=item.has_imu,
            imu_sample_valid_frac=item.imu_sample_valid_frac,
            imu_bias_valid_frac=item.imu_bias_valid_frac,
            perm_slot_to_spk=perm,
            h1b_3seed_logits=h1b_canon.astype(np.float32),
            warmjoint_5seed_logits=warmjoint_out["joint"].astype(np.float32),
            bieeg_5seed_logits=bieeg_out["spk"].astype(np.float32),
            m1v2_5seed_logits=m1v2_out["spk"].astype(np.float32),
            richeeg96_logits=richeeg96_out["spk"].astype(np.float32),
            warmjoint_hemi_logits=warmjoint_out["hemi"].astype(np.float32),
            warmjoint_ecc_logits=warmjoint_out["ecc"].astype(np.float32),
            bieeg_hemi_logits=bieeg_out["hemi"].astype(np.float32),
            bieeg_ecc_logits=bieeg_out["ecc"].astype(np.float32),
            m1v2_hemi_logits=m1v2_out["hemi"].astype(np.float32),
            m1v2_ecc_logits=m1v2_out["ecc"].astype(np.float32),
            richeeg96_hemi_logits=richeeg96_out["hemi"].astype(np.float32),
            richeeg96_ecc_logits=richeeg96_out["ecc"].astype(np.float32),
            fused_logits=fused["logits_stage3_6_full"],
            probs_stage3_6_full=p_full,
            probs_h1b_3seed=fused["probs_h1b_3seed"],
            probs_warmjoint_af=fused["probs_warmjoint_af"],
            probs_af_ens=fused["probs_af_ens"],
            probs_h1b_plus_warmjoint=fused["probs_h1b_plus_warmjoint"],
            hemi_probs_full=fused["hemi_probs_full"],
            ecc_probs_full=fused["ecc_probs_full"],
            pred_speaker=int(agg_out["window_pred_speaker"]),
            pred_confidence=pred_conf,
            pred_entropy_bits=pred_ent_bits,
            overlap_logprob_pred_speaker=int(agg_out["overlap_logprob_pred_speaker"]),
            overlap_logprob_probs=agg_out["overlap_logprob_probs"],
            cumulative_pred_speaker=int(agg_out["cumulative_pred_speaker"]),
            non_overlapping_pred_speaker=int(agg_out["non_overlapping_pred_speaker"]),
            ewma_pred_speaker=int(agg_out["ewma_pred_speaker"]),
            eeg_window_tc=item.eeg_window_tc.copy() if keep else None,
            audio_windows_ktm=item.audio_windows_ktm.copy() if keep else None,
            mod_eq_cands=A_eq[0].copy() if keep else None,
            qmatch_cands=A_qm[0].copy() if keep else None,
            imu_slow_v2=item.imu_slow_v2.copy() if keep else None,
            imu_fast_v2=item.imu_fast_v2.copy() if keep else None,
            window_arrival_wall_ts=item.window_arrival_wall_ts,
            window_ready_wall_ts=item.window_ready_wall_ts,
            processing_start_wall_ts=proc_start,
            processing_end_wall_ts=proc_end,
            decision_emission_wall_ts=emit_ts,
            queue_wait_ms=queue_wait_ms,
            total_window_compute_ms=total_compute_ms,
            end_to_end_window_latency_ms=e2e_ms,
            queue_depth_at_enqueue=item.queue_depth_at_enqueue,
            queue_depth_at_dequeue=q_depth_deq,
            deadline_budget_ms=self.deadline_budget_ms,
            deadline_missed=missed,
            cumulative_deadline_misses=cum_misses,
            cumulative_dropped_windows=cum_drops,
            host_to_device_bytes=h2d_bytes,
            stage_timings_ms=stage_ms,
            detected_bads=list(item.eeg_info.get("detected_bads", [])),
            metadata=dict(item.metadata),
        )


class Stage36StreamingRuntime:
    """Continuous 3-stream (`500 Hz EEG` + `4x 16 kHz Audio` + `~120.6 Hz IMU`) causal runtime."""

    def __init__(
        self,
        inference_queue: Stage36BoundedInferenceQueue,
        *,
        ch_names: Sequence[str] = FROZEN_H1B_CHANNELS,
        eeg_fs_hz: float = float(EEG_FS_RAW),
        audio_fs_hz: float = float(AUDIO_FS_RAW),
        n_audio_streams: int = N_SPEAKERS,
        norm_mode: str = "rolling_30s",
        ref_mode: str = "good_subset_car",
        gammatone_backend: str = "cpu",
        ring_capacity_sec: float = 35.0,
        max_gap_sec: float = 0.025,
        out_of_order_tol_sec: float = 0.002,
        max_initial_skew_sec: float = 0.600,
        gap_policy: str = "raise",
        out_of_order_policy: str = "raise",
        imu_out_of_order_policy: str = "drop_late",
        imu_gap_policy: str = "record",
        max_zoh_hold_sec: float | None = None,
        initial_skew_policy: str = "pad_initial_skew",
    ) -> None:
        if gap_policy not in ("raise", "reset_session", "record_and_halt"):
            raise ValueError(f"Unknown gap_policy '{gap_policy}'")
        if out_of_order_policy not in ("raise", "drop_late"):
            raise ValueError(f"Unknown out_of_order_policy '{out_of_order_policy}'")
        if initial_skew_policy not in ("pad_initial_skew", "strict_zero_skew"):
            raise ValueError(f"Unknown initial_skew_policy '{initial_skew_policy}'")

        self.runtime_identity = RUNTIME_IDENTITY
        self.hw_validation = validate_hardware_stream_spec(
            ch_names=ch_names,
            eeg_fs_hz=eeg_fs_hz,
            audio_fs_hz=audio_fs_hz,
            n_audio_streams=n_audio_streams,
            strict=True,
        )
        self.queue = inference_queue
        self.melt = inference_queue.melt
        self.ch_names = list(ch_names)
        self.norm_mode = norm_mode
        self.gammatone_backend = gammatone_backend
        self.max_gap_sec = float(max_gap_sec)
        self.out_of_order_tol_sec = float(out_of_order_tol_sec)
        self.max_initial_skew_sec = float(max_initial_skew_sec)
        self.gap_policy = gap_policy
        self.out_of_order_policy = out_of_order_policy
        self.initial_skew_policy = initial_skew_policy

        self.eeg_preproc = StatefulCausalEEGPreprocessor(
            ch_names=self.ch_names,
            fs_in=EEG_FS_RAW,
            fs_out=TARGET_FS,
            norm_mode=norm_mode,
            ref_mode=ref_mode,
        )
        self.aud_preproc = StatefulCausalGammatonePreprocessor(
            n_streams=N_SPEAKERS,
            fs_in=AUDIO_FS_RAW,
            fs_out=TARGET_FS,
            norm_mode=norm_mode,
            backend=gammatone_backend,
            device=self.queue.device,
        )
        self.imu_preproc = StatefulCausalIMUPreprocessor(
            fs_out=float(TARGET_FS),
            ring_capacity_sec=ring_capacity_sec,
            out_of_order_policy=imu_out_of_order_policy,
            gap_policy=imu_gap_policy,
            max_zoh_hold_sec=max_zoh_hold_sec,
        )

        cap_64 = max(WINDOW_SAMPLES_64HZ * 2, int(round(float(ring_capacity_sec) * TARGET_FS)))
        self.eeg_ring = RingBuffer2D(capacity=cap_64, n_channels=len(FROZEN_H1B_CHANNELS), dtype=np.float32)
        self.aud_rings = [
            RingBuffer2D(capacity=cap_64, n_channels=FROZEN_H1B_CONFIG["n_audio_bands"], dtype=np.float32)
            for _ in range(N_SPEAKERS)
        ]

        self.session_id: str = "session_0"
        self.content_id: str = ""
        self.fold: int = 0
        self.base_global_window_index: int | None = None
        self.session_metadata: dict[str, Any] = {}
        self.anchor_unix: float | None = None
        self.tobii_recording_start_unix: float | None = None
        self._halted_on_gap = False

        self._eeg_expected_ts: float | None = None
        self._aud_expected_ts: list[float | None] = [None] * N_SPEAKERS

        self._next_window_end_64 = WINDOW_SAMPLES_64HZ
        self._last_norm_end_64 = 0
        self._session_window_pos = 0
        self._global_window_seq = 0
        self._last_imu_nan_count = 0
        self._last_imu_ooo_count = 0

        self._hop_timers_ms: dict[str, float] = self._zero_hop_timers()
        self.gap_events: list[dict[str, Any]] = []
        self.out_of_order_events: list[dict[str, Any]] = []

    @staticmethod
    def _zero_hop_timers() -> dict[str, float]:
        return {
            "packet_sched_ingest_ms": 0.0,
            "timestamp_validation_ms": 0.0,
            "stream_sync_buffer_ms": 0.0,
            "eeg_filter_ms": 0.0,
            "eeg_resample_ms": 0.0,
            "eeg_car_norm_ms": 0.0,
            "audio_stream_ingest_ms": 0.0,
            "audio_gammatone_ms": 0.0,
            "audio_resample_ms": 0.0,
            "audio_norm_ms": 0.0,
            "imu_clean_align_ms": 0.0,
            "imu_feature_gen_ms": 0.0,
            "window_readiness_check_ms": 0.0,
        }

    def start_session(
        self,
        session_id: str = "session_0",
        *,
        anchor_unix: float,
        content_id: str | None = None,
        fold: int | None = None,
        tobii_recording_start_unix: float | None = None,
        base_global_window_index: int | None = None,
        metadata: dict[str, Any] | None = None,
        reset_dsp_state: bool = True,
    ) -> None:
        self.session_id = str(session_id)
        self.content_id = str(content_id or "")
        if fold is not None:
            self.fold = int(fold)
        else:
            self.fold = self.queue.bundle.resolve_fold_for_content(content_id)
        self.base_global_window_index = (
            int(base_global_window_index) if base_global_window_index is not None else None
        )
        self.session_metadata = dict(metadata or {})
        self._session_window_pos = 0
        self.queue.reset_session_aggregator(self.session_id)

        if self.melt is not None:
            self.melt.record_event(
                "session_start" if reset_dsp_state else "session_reset",
                session_id=self.session_id,
                fold=self.fold,
                device=str(self.queue.device),
                component="stage3_6_runtime",
                details={"content_id": self.content_id, "reset_dsp_state": reset_dsp_state},
            )

        if not reset_dsp_state and self.anchor_unix is not None:
            return

        self.anchor_unix = float(anchor_unix)
        self.tobii_recording_start_unix = (
            float(tobii_recording_start_unix) if tobii_recording_start_unix is not None else None
        )
        self.eeg_preproc.reset()
        self.aud_preproc.reset()
        self.imu_preproc.reset(
            anchor_unix=self.anchor_unix,
            tobii_recording_start_unix=self.tobii_recording_start_unix,
        )
        self.eeg_ring.reset()
        for r in self.aud_rings:
            r.reset()

        self._halted_on_gap = False
        self._eeg_expected_ts = None
        self._aud_expected_ts = [None] * N_SPEAKERS
        self._next_window_end_64 = WINDOW_SAMPLES_64HZ
        self._last_norm_end_64 = 0
        self._last_imu_nan_count = 0
        self._last_imu_ooo_count = 0
        self._hop_timers_ms = self._zero_hop_timers()
        self.gap_events.clear()
        self.out_of_order_events.clear()

    def end_session(self) -> None:
        # Flush any ready EEG+Audio window at end-of-session if IMU disconnected near trial end
        if not self._halted_on_gap and self.anchor_unix is not None:
            self._check_and_emit_ready_windows(time.perf_counter(), force_imu_advance=True)
        if self.melt is not None:
            self.melt.record_event(
                "session_end",
                session_id=self.session_id,
                fold=self.fold,
                device=str(self.queue.device),
                component="stage3_6_runtime",
                details={"windows_emitted": self._session_window_pos},
            )

    def _validate_continuity(
        self, stream_name: str, ts: float, expected_ts: float | None, fs_hz: int
    ) -> tuple[int, bool]:
        assert self.anchor_unix is not None
        if expected_ts is None:
            skew = ts - self.anchor_unix
            if skew > 0.5 / fs_hz:
                if self.initial_skew_policy == "strict_zero_skew" or skew > self.max_initial_skew_sec:
                    self._handle_gap(stream_name, self.anchor_unix, ts)
                    return 0, not self._halted_on_gap
            return 0, True

        delta = ts - expected_ts
        if delta < -self.out_of_order_tol_sec:
            ev = {
                "stream": stream_name,
                "expected_unix": expected_ts,
                "actual_unix": ts,
                "delta_sec": delta,
            }
            self.out_of_order_events.append(ev)
            if self.melt is not None:
                self.melt.record_event(
                    "timestamp_mismatch",
                    session_id=self.session_id,
                    fold=self.fold,
                    device=str(self.queue.device),
                    component="timestamp_validator",
                    details=ev,
                )
            if self.out_of_order_policy == "raise":
                raise StreamTimestampError(
                    f"Out-of-order/duplicate packet on {stream_name}: got {ts:.6f}, expected {expected_ts:.6f}"
                )
            trim = int(round((expected_ts - ts) * fs_hz))
            return max(0, trim), True

        if delta > self.max_gap_sec:
            self._handle_gap(stream_name, expected_ts, ts)
            return 0, not self._halted_on_gap
        return 0, True

    def _handle_gap(self, stream_name: str, expected_ts: float, actual_ts: float) -> None:
        gap_sec = actual_ts - expected_ts
        gev = {
            "stream": stream_name,
            "expected_unix": expected_ts,
            "actual_unix": actual_ts,
            "gap_sec": gap_sec,
        }
        self.gap_events.append(gev)
        if self.melt is not None:
            self.melt.record_event(
                "packet_gap",
                session_id=self.session_id,
                fold=self.fold,
                device=str(self.queue.device),
                component="timestamp_validator",
                details=gev,
            )
        if self.gap_policy == "raise":
            raise StreamTimestampError(
                f"Missing packet gap on {stream_name}: expected {expected_ts:.6f}, got {actual_ts:.6f} "
                f"(gap={gap_sec * 1000.0:.2f} ms > max_gap={self.max_gap_sec * 1000.0:.2f} ms)"
            )
        if self.gap_policy == "record_and_halt":
            self._halted_on_gap = True
        elif self.gap_policy == "reset_session":
            saved_gaps = list(self.gap_events)
            if self.melt is not None:
                self.melt.record_event(
                    "resynchronization",
                    session_id=self.session_id,
                    fold=self.fold,
                    device=str(self.queue.device),
                    component="stage3_6_runtime",
                    details={"new_anchor_unix": actual_ts, "stream": stream_name},
                )
            self.start_session(
                session_id=self.session_id,
                anchor_unix=actual_ts,
                content_id=self.content_id or None,
                fold=self.fold,
                tobii_recording_start_unix=self.tobii_recording_start_unix,
                base_global_window_index=self.base_global_window_index,
                metadata=self.session_metadata,
            )
            self.gap_events.extend(saved_gaps)

    def push_eeg_chunk(
        self,
        samples_tc: np.ndarray,
        start_timestamp_unix: float,
        *,
        packet_sched_ms: float = 0.0,
    ) -> int:
        arrival_wall = time.perf_counter()
        t_ing0 = arrival_wall
        self._hop_timers_ms["packet_sched_ingest_ms"] += float(packet_sched_ms)

        if self.anchor_unix is None:
            raise RuntimeError("Call `start_session(..., anchor_unix=...)` before pushing packets.")
        x = np.asarray(samples_tc, dtype=np.float64)
        if x.ndim != 2 or x.shape[1] != len(self.ch_names):
            raise ValueError(f"Invalid EEG chunk shape {x.shape}; expected (N, {len(self.ch_names)})")
        if not np.all(np.isfinite(x)):
            raise ValueError("Non-finite values (NaN/Inf) detected in incoming EEG chunk.")
        if x.shape[0] == 0:
            return 0
        ts = float(start_timestamp_unix)
        if not np.isfinite(ts):
            raise ValueError(f"Invalid EEG timestamp: {start_timestamp_unix}")
        if self.melt is not None:
            self.melt.record_event(
                "packet_received",
                session_id=self.session_id,
                fold=self.fold,
                device="cpu",
                component="eeg_ingest",
                details={"kind": "eeg", "n_samples": int(x.shape[0])},
                perf_ts=arrival_wall,
            )
        self._hop_timers_ms["packet_sched_ingest_ms"] += (time.perf_counter() - t_ing0) * 1000.0

        if self._halted_on_gap:
            return 0

        t_val0 = time.perf_counter()
        trim, ok = self._validate_continuity("eeg", ts, self._eeg_expected_ts, EEG_FS_RAW)
        self._hop_timers_ms["timestamp_validation_ms"] += (time.perf_counter() - t_val0) * 1000.0
        if not ok:
            return 0

        t_sync0 = time.perf_counter()
        if trim > 0:
            if trim >= x.shape[0]:
                return 0
            x = x[trim:]
            ts = ts + trim / float(EEG_FS_RAW)

        first_packet = self._eeg_expected_ts is None
        base_ts = ts if first_packet else self._eeg_expected_ts
        assert base_ts is not None
        self._eeg_expected_ts = base_ts + x.shape[0] / float(EEG_FS_RAW)

        if first_packet and base_ts > self.anchor_unix + 0.5 / EEG_FS_RAW and self.initial_skew_policy == "pad_initial_skew":
            n_pad = int(round((base_ts - self.anchor_unix) * EEG_FS_RAW))
            if n_pad > 0:
                x = np.concatenate([np.zeros((n_pad, x.shape[1]), dtype=np.float64), x], axis=0)
                base_ts = self.anchor_unix

        n_pre = 0
        if base_ts < self.anchor_unix - 0.5 / EEG_FS_RAW:
            n_pre = min(x.shape[0], max(0, int(round((self.anchor_unix - base_ts) * EEG_FS_RAW))))
        self._hop_timers_ms["stream_sync_buffer_ms"] += (time.perf_counter() - t_sync0) * 1000.0

        if n_pre > 0:
            self.eeg_preproc.process_chunk(x[:n_pre], emit_64hz=False, timings_ms=self._hop_timers_ms)
        if n_pre < x.shape[0]:
            y_64 = self.eeg_preproc.process_chunk(x[n_pre:], emit_64hz=True, timings_ms=self._hop_timers_ms)
            if y_64.shape[0] > 0:
                t_b0 = time.perf_counter()
                self.eeg_ring.append(y_64)
                self._hop_timers_ms["stream_sync_buffer_ms"] += (time.perf_counter() - t_b0) * 1000.0

        return self._check_and_emit_ready_windows(arrival_wall)

    def push_audio_chunk(
        self,
        stream_idx: int,
        samples_1d: np.ndarray,
        start_timestamp_unix: float,
        *,
        packet_sched_ms: float = 0.0,
    ) -> int:
        arrival_wall = time.perf_counter()
        t_ing0 = arrival_wall
        self._hop_timers_ms["packet_sched_ingest_ms"] += float(packet_sched_ms)
        if self.anchor_unix is None:
            raise RuntimeError("Call `start_session(..., anchor_unix=...)` before pushing packets.")

        k = int(stream_idx)
        if not (0 <= k < N_SPEAKERS):
            raise ValueError(f"Invalid audio stream_idx={k}")
        x = np.asarray(samples_1d, dtype=np.float64)
        if x.ndim != 1:
            raise ValueError(f"Audio stream {k} chunk must be 1D, got {x.shape}")
        if not np.all(np.isfinite(x)):
            raise ValueError(f"Non-finite values detected in audio stream {k}.")
        if x.shape[0] == 0:
            return 0
        ts = float(start_timestamp_unix)
        if not np.isfinite(ts):
            raise ValueError(f"Invalid audio timestamp on stream {k}: {start_timestamp_unix}")
        if self.melt is not None:
            self.melt.record_event(
                "packet_received",
                session_id=self.session_id,
                fold=self.fold,
                device="cpu",
                component="audio_ingest",
                details={"kind": "audio_single", "stream_idx": k, "n_samples": int(x.shape[0])},
                perf_ts=arrival_wall,
            )
        self._hop_timers_ms["audio_stream_ingest_ms"] += (time.perf_counter() - t_ing0) * 1000.0

        if self._halted_on_gap:
            return 0
        self._ingest_latched_single_audio(k, x, ts)
        return self._check_and_emit_ready_windows(arrival_wall)

    def push_synchronized_audio_chunks(
        self,
        samples_kn: np.ndarray,
        start_timestamp_unix: float,
        *,
        packet_sched_ms: float = 0.0,
    ) -> int:
        arrival_wall = time.perf_counter()
        t_ing0 = arrival_wall
        self._hop_timers_ms["packet_sched_ingest_ms"] += float(packet_sched_ms)
        if self.anchor_unix is None:
            raise RuntimeError("Call `start_session(..., anchor_unix=...)` before pushing packets.")

        x4 = np.asarray(samples_kn, dtype=np.float64)
        if x4.ndim != 2 or x4.shape[0] != N_SPEAKERS:
            raise ValueError(f"Expected synchronized audio (4, N), got {x4.shape}")
        if not np.all(np.isfinite(x4)):
            raise ValueError("Non-finite values detected in synchronized audio chunk.")
        if x4.shape[1] == 0:
            return 0
        ts = float(start_timestamp_unix)
        if self.melt is not None:
            self.melt.record_event(
                "packet_received",
                session_id=self.session_id,
                fold=self.fold,
                device="cpu",
                component="audio_ingest",
                details={"kind": "audio_sync", "n_samples": int(x4.shape[1])},
                perf_ts=arrival_wall,
            )
        self._hop_timers_ms["audio_stream_ingest_ms"] += (time.perf_counter() - t_ing0) * 1000.0

        t_val0 = time.perf_counter()
        can_vectorize = True
        for k in range(N_SPEAKERS):
            exp = self._aud_expected_ts[k]
            if exp is None:
                if abs(ts - self.anchor_unix) > 0.5 / AUDIO_FS_RAW:
                    can_vectorize = False
            else:
                if abs(ts - exp) > self.out_of_order_tol_sec:
                    can_vectorize = False
        self._hop_timers_ms["timestamp_validation_ms"] += (time.perf_counter() - t_val0) * 1000.0

        if not can_vectorize or ts < self.anchor_unix:
            for k in range(N_SPEAKERS):
                self._ingest_latched_single_audio(k, x4[k], ts)
            return self._check_and_emit_ready_windows(arrival_wall)

        if self._halted_on_gap:
            return 0

        dur = x4.shape[1] / float(AUDIO_FS_RAW)
        for k in range(N_SPEAKERS):
            base_ts = ts if self._aud_expected_ts[k] is None else self._aud_expected_ts[k]
            assert base_ts is not None
            self._aud_expected_ts[k] = base_ts + dur

        outs_64 = self.aud_preproc.process_synchronized_chunk(x4, emit_64hz=True, timings_ms=self._hop_timers_ms)
        t_b0 = time.perf_counter()
        for k in range(N_SPEAKERS):
            if outs_64[k].shape[0] > 0:
                self.aud_rings[k].append(outs_64[k])
        self._hop_timers_ms["stream_sync_buffer_ms"] += (time.perf_counter() - t_b0) * 1000.0
        return self._check_and_emit_ready_windows(arrival_wall)

    def _ingest_latched_single_audio(self, k: int, x: np.ndarray, ts: float) -> None:
        if self._halted_on_gap:
            return
        assert self.anchor_unix is not None
        t_val0 = time.perf_counter()
        trim, ok = self._validate_continuity(f"audio_{k}", ts, self._aud_expected_ts[k], AUDIO_FS_RAW)
        self._hop_timers_ms["timestamp_validation_ms"] += (time.perf_counter() - t_val0) * 1000.0
        if not ok:
            return

        t_sync0 = time.perf_counter()
        if trim > 0:
            if trim >= x.shape[0]:
                return
            x = x[trim:]
            ts = ts + trim / float(AUDIO_FS_RAW)

        first_packet = self._aud_expected_ts[k] is None
        base_ts = ts if first_packet else self._aud_expected_ts[k]
        assert base_ts is not None
        self._aud_expected_ts[k] = base_ts + x.shape[0] / float(AUDIO_FS_RAW)

        if first_packet and base_ts > self.anchor_unix + 0.5 / AUDIO_FS_RAW and self.initial_skew_policy == "pad_initial_skew":
            n_pad = int(round((base_ts - self.anchor_unix) * AUDIO_FS_RAW))
            if n_pad > 0:
                x = np.concatenate([np.zeros(n_pad, dtype=np.float64), x], axis=0)
                base_ts = self.anchor_unix

        n_pre = 0
        if base_ts < self.anchor_unix - 0.5 / AUDIO_FS_RAW:
            n_pre = min(x.shape[0], max(0, int(round((self.anchor_unix - base_ts) * AUDIO_FS_RAW))))
        self._hop_timers_ms["stream_sync_buffer_ms"] += (time.perf_counter() - t_sync0) * 1000.0

        if n_pre > 0:
            self.aud_preproc.process_single_stream_chunk(k, x[:n_pre], emit_64hz=False, timings_ms=self._hop_timers_ms)
        if n_pre < x.shape[0]:
            y_64 = self.aud_preproc.process_single_stream_chunk(
                k, x[n_pre:], emit_64hz=True, timings_ms=self._hop_timers_ms
            )
            if y_64.shape[0] > 0:
                t_b0 = time.perf_counter()
                self.aud_rings[k].append(y_64)
                self._hop_timers_ms["stream_sync_buffer_ms"] += (time.perf_counter() - t_b0) * 1000.0

    def push_imu_chunk(
        self,
        raw_imu_rows: np.ndarray | pd.DataFrame,
        *,
        covered_until_rel_sec: float | None = None,
        packet_sched_ms: float = 0.0,
    ) -> int:
        """Ingest a raw `[t, ax, ay, az, gx, gy, gz]` Tobii IMU packet."""
        arrival_wall = time.perf_counter()
        self._hop_timers_ms["packet_sched_ingest_ms"] += float(packet_sched_ms)
        if self.anchor_unix is None:
            raise RuntimeError("Call `start_session(..., anchor_unix=...)` before pushing packets.")
        if self._halted_on_gap:
            return 0

        if self.melt is not None:
            n_r = len(raw_imu_rows) if hasattr(raw_imu_rows, "__len__") else 0
            self.melt.record_event(
                "packet_received",
                session_id=self.session_id,
                fold=self.fold,
                device="cpu",
                component="imu_ingest",
                details={"kind": "imu", "n_rows": int(n_r)},
                perf_ts=arrival_wall,
            )

        t_cln0 = time.perf_counter()
        prev_gaps = len(self.imu_preproc.gap_events)
        prev_ooos = len(self.imu_preproc.out_of_order_events)
        t_rel, acc, gyro, _ = self.imu_preproc.clean_and_align_packet(raw_imu_rows)
        self._hop_timers_ms["imu_clean_align_ms"] += (time.perf_counter() - t_cln0) * 1000.0

        if self.melt is not None:
            for gev in self.imu_preproc.gap_events[prev_gaps:]:
                self.melt.record_event(
                    "packet_gap",
                    session_id=self.session_id,
                    fold=self.fold,
                    device="cpu",
                    component="imu_ingest",
                    details=gev,
                )
            for oev in self.imu_preproc.out_of_order_events[prev_ooos:]:
                self.melt.record_event(
                    "timestamp_mismatch",
                    session_id=self.session_id,
                    fold=self.fold,
                    device="cpu",
                    component="imu_ingest",
                    details=oev,
                )

        t_f0 = time.perf_counter()
        self.imu_preproc.push_cleaned_samples(t_rel, acc, gyro, covered_until_rel_sec=covered_until_rel_sec)
        self._hop_timers_ms["imu_feature_gen_ms"] += (time.perf_counter() - t_f0) * 1000.0
        return self._check_and_emit_ready_windows(arrival_wall)

    def _check_and_emit_ready_windows(self, arrival_wall_ts: float, *, force_imu_advance: bool = False) -> int:
        if self._halted_on_gap or self.anchor_unix is None:
            return 0
        t_rd0 = time.perf_counter()
        min_eeg_aud_64 = min(self.eeg_ring.total_written, *(r.total_written for r in self.aud_rings))
        imu_stream_present = self.imu_preproc.raw_rows_received > 0
        imu_written_64 = self.imu_preproc.slow_ring.total_written
        imu_grace_64 = 16  # 250 ms grace before treating lagging IMU as dropped/disconnected
        self._hop_timers_ms["window_readiness_check_ms"] += (time.perf_counter() - t_rd0) * 1000.0
        emitted_now = 0

        while min_eeg_aud_64 >= self._next_window_end_64:
            if (
                imu_stream_present
                and not force_imu_advance
                and imu_written_64 < self._next_window_end_64
                and (min_eeg_aud_64 - imu_written_64) < imu_grace_64
            ):
                # Wait for the imminent in-flight IMU packet covering the final <=25ms of this window
                break
            end_64 = self._next_window_end_64
            start_64 = end_64 - WINDOW_SAMPLES_64HZ
            hop_len_64 = end_64 - self._last_norm_end_64

            t_b0 = time.perf_counter()
            raw_eeg_w = self.eeg_ring.read_window_ending_at(end_64, WINDOW_SAMPLES_64HZ)
            raw_aud_ws = [r.read_window_ending_at(end_64, WINDOW_SAMPLES_64HZ) for r in self.aud_rings]
            hop_eeg = self.eeg_ring.read_window_ending_at(end_64, hop_len_64)
            hop_auds = [r.read_window_ending_at(end_64, hop_len_64) for r in self.aud_rings]
            self._last_norm_end_64 = end_64
            self._hop_timers_ms["stream_sync_buffer_ms"] += (time.perf_counter() - t_b0) * 1000.0

            t_ecar0 = time.perf_counter()
            eeg_norm_w, eeg_info = self.eeg_preproc.finalize_window(
                raw_eeg_w, new_hop_64hz_tc=hop_eeg, end_sample_64=end_64
            )
            self._hop_timers_ms["eeg_car_norm_ms"] += (time.perf_counter() - t_ecar0) * 1000.0

            t_an0 = time.perf_counter()
            aud_norm_w = self.aud_preproc.finalize_candidate_windows(raw_aud_ws, new_hops_ktm=hop_auds)
            self._hop_timers_ms["audio_norm_ms"] += (time.perf_counter() - t_an0) * 1000.0

            t_imu0 = time.perf_counter()
            imu_win = self.imu_preproc.read_window(end_64, WINDOW_SAMPLES_64HZ)
            self._hop_timers_ms["imu_feature_gen_ms"] += (time.perf_counter() - t_imu0) * 1000.0

            t_pkg0 = time.perf_counter()
            w_pos = self._session_window_pos
            g_win_idx = (
                int(self.base_global_window_index) + w_pos
                if self.base_global_window_index is not None
                else self._global_window_seq
            )
            perm = np.random.default_rng(int(g_win_idx)).permutation(N_SPEAKERS).astype(np.int64)
            w_start_sec = start_64 / float(TARGET_FS)
            w_end_sec = end_64 / float(TARGET_FS)

            nan_delta = self.imu_preproc.nan_rows_dropped - self._last_imu_nan_count
            ooo_delta = self.imu_preproc.out_of_order_rows_dropped - self._last_imu_ooo_count
            self._last_imu_nan_count = self.imu_preproc.nan_rows_dropped
            self._last_imu_ooo_count = self.imu_preproc.out_of_order_rows_dropped

            self._hop_timers_ms["window_readiness_check_ms"] += (time.perf_counter() - t_pkg0) * 1000.0
            ready_wall = time.perf_counter()

            if self.melt is not None:
                self.melt.record_event(
                    "window_ready",
                    session_id=self.session_id,
                    window_id=int(g_win_idx),
                    fold=self.fold,
                    device="cpu",
                    component="stage3_6_runtime",
                    details={"window_pos": w_pos, "has_imu": bool(imu_win["has_imu"])},
                    perf_ts=ready_wall,
                )
                if not imu_win["has_imu"]:
                    self.melt.record_event(
                        "runtime_warning",
                        session_id=self.session_id,
                        window_id=int(g_win_idx),
                        fold=self.fold,
                        device="cpu",
                        component="imu_ingest",
                        details={
                            "reason": "imu_unavailable_or_below_validity_threshold_exact_zero_fallback",
                            "sample_valid_frac": round(float(imu_win["sample_valid_frac"]), 4),
                        },
                        perf_ts=ready_wall,
                    )

            work_item = Stage36WindowWorkItem(
                window_seq_id=self._global_window_seq,
                session_id=self.session_id,
                content_id=self.content_id,
                session_window_pos=w_pos,
                fold=self.fold,
                global_window_index=int(g_win_idx),
                window_start_sec=w_start_sec,
                window_end_sec=w_end_sec,
                window_start_unix=self.anchor_unix + w_start_sec,
                window_end_unix=self.anchor_unix + w_end_sec,
                eeg_window_tc=eeg_norm_w,
                audio_windows_ktm=aud_norm_w,
                imu_slow_v2=imu_win["slow_v2"],
                imu_fast_v2=imu_win["fast_v2"],
                has_imu=bool(imu_win["has_imu"]),
                imu_sample_valid_frac=float(imu_win["sample_valid_frac"]),
                imu_bias_valid_frac=float(imu_win["bias_valid_frac"]),
                imu_nan_rows_dropped=int(nan_delta),
                imu_ooo_rows_dropped=int(ooo_delta),
                perm_slot_to_spk=perm,
                eeg_info=eeg_info,
                window_arrival_wall_ts=arrival_wall_ts,
                window_ready_wall_ts=ready_wall,
                ingest_dsp_timings_ms=dict(self._hop_timers_ms),
                metadata=dict(self.session_metadata),
            )
            self.queue.enqueue(work_item)

            self._hop_timers_ms = self._zero_hop_timers()
            self._next_window_end_64 += HOP_SAMPLES_64HZ
            self._session_window_pos += 1
            self._global_window_seq += 1
            emitted_now += 1

        return emitted_now


@dataclass
class MultimodalPacket:
    """Single hardware packet (`eeg`, `audio_sync`, `audio_single`, or `imu`) scheduled by physical completion time."""

    release_rel_sec: float
    seq_tiebreak: int
    kind: str                   # 'eeg', 'audio_sync', 'audio_single', 'imu'
    stream_idx: int             # -1 for eeg/audio_sync/imu, 0..3 for audio_single
    start_unix: float
    covered_until_rel_sec: float
    samples: np.ndarray


@dataclass
class FaultInjectionSpec:
    """Controlled transport & sensor fault injection spec for Run 6 robustness benchmarking."""

    arrival_jitter_ms: float = 0.0
    disable_all_imu: bool = False
    drop_eeg_pkt_indices: tuple[int, ...] = ()
    drop_audio_pkt_indices: tuple[int, ...] = ()
    drop_imu_pkt_indices: tuple[int, ...] = ()
    duplicate_eeg_pkt_indices: tuple[int, ...] = ()
    duplicate_imu_pkt_indices: tuple[int, ...] = ()
    swap_adjacent_eeg_pkt_idx: int | None = None
    swap_adjacent_imu_pkt_idx: int | None = None
    imu_timestamp_jump_after_pkt: int | None = None
    imu_timestamp_jump_sec: float = 0.0


def build_multimodal_trial_packet_schedule(
    *,
    eeg_raw: np.ndarray,
    t_sec: np.ndarray,
    audio_files: dict[int, dict[str, Any]],
    audio_layout: dict[str, Any],
    timing: TrialTimingInfo,
    imu_raw_df: pd.DataFrame | None = None,
    eeg_chunk_ms: float = 100.0,
    audio_chunk_ms: float = 100.0,
    imu_chunk_ms: float = 25.0,
    pre_anchor_warmup_sec: float = 0.5,
    asynchronous_audio_streams: bool = False,
    align_mode: str = "legacy",
    nominal_duration_sec: float = 30.0,
    faults: FaultInjectionSpec | None = None,
    seed: int = 42,
) -> list[MultimodalPacket]:
    """Slice raw 500 Hz EEG, 4x 16 kHz audio, and raw ~120.6 Hz IMU into chronological packets.

    Never accepts ground-truth `attended_speaker` labels. Preserves raw Tobii NaN placeholder rows
    inside IMU packets so `Stage36StreamingRuntime` cleans them live during ingestion.
    """
    if eeg_chunk_ms <= 0 or audio_chunk_ms <= 0 or imu_chunk_ms <= 0:
        raise ValueError("Packet chunk durations must be positive.")
    if align_mode not in ("legacy", "abs_time_pad"):
        raise ValueError(f"Unsupported align_mode '{align_mode}'")

    flt = faults or FaultInjectionSpec()
    anchor = float(timing.anchor_unix)
    dur_sec = float(min(timing.overlap_sec, nominal_duration_sec))
    rng = np.random.default_rng(int(seed))

    # 1. Raw 500 Hz EEG packets
    eeg_unix = map_eeg_to_unix(np.asarray(t_sec, dtype=np.float64), timing)
    warmup_start_unix = anchor - max(0.0, float(pre_anchor_warmup_sec))
    pre_mask = (eeg_unix >= warmup_start_unix) & (eeg_unix < anchor)
    act_mask = (eeg_unix >= anchor) & (eeg_unix <= anchor + dur_sec)

    eeg_pre = np.asarray(eeg_raw[pre_mask], dtype=np.float64)
    eeg_act = np.asarray(eeg_raw[act_mask], dtype=np.float64)
    target_eeg_act = int(round(dur_sec * EEG_FS_RAW))
    if eeg_act.shape[0] > target_eeg_act:
        eeg_act = eeg_act[:target_eeg_act]
    elif 0 < target_eeg_act - eeg_act.shape[0] <= EEG_FS_RAW:
        pad_n = target_eeg_act - eeg_act.shape[0]
        eeg_act = np.concatenate([eeg_act, np.zeros((pad_n, eeg_act.shape[1]), dtype=np.float64)], axis=0)

    n_pre_eeg = eeg_pre.shape[0]
    eeg_full = np.concatenate([eeg_pre, eeg_act], axis=0) if n_pre_eeg > 0 else eeg_act
    eeg_t0_unix = anchor - (n_pre_eeg / float(EEG_FS_RAW))

    eeg_pkts: list[MultimodalPacket] = []
    tie = 0
    eeg_step = max(1, int(round((eeg_chunk_ms / 1000.0) * EEG_FS_RAW)))
    for e_idx, pos in enumerate(range(0, eeg_full.shape[0], eeg_step)):
        if e_idx in flt.drop_eeg_pkt_indices:
            continue
        chk = eeg_full[pos : pos + eeg_step]
        st_u = eeg_t0_unix + (pos / float(EEG_FS_RAW))
        end_rel = (st_u + chk.shape[0] / float(EEG_FS_RAW)) - anchor
        jit = float(rng.uniform(0.0, flt.arrival_jitter_ms / 1000.0)) if flt.arrival_jitter_ms > 0 else 0.0
        pkt = MultimodalPacket(
            release_rel_sec=end_rel + jit,
            seq_tiebreak=tie,
            kind="eeg",
            stream_idx=-1,
            start_unix=st_u,
            covered_until_rel_sec=end_rel,
            samples=chk,
        )
        tie += 1
        eeg_pkts.append(pkt)
        if e_idx in flt.duplicate_eeg_pkt_indices:
            eeg_pkts.append(
                MultimodalPacket(
                    release_rel_sec=pkt.release_rel_sec + 0.001,
                    seq_tiebreak=tie,
                    kind="eeg",
                    stream_idx=-1,
                    start_unix=st_u,
                    covered_until_rel_sec=end_rel,
                    samples=chk.copy(),
                )
            )
            tie += 1

    if flt.swap_adjacent_eeg_pkt_idx is not None:
        si = int(flt.swap_adjacent_eeg_pkt_idx)
        if 0 <= si < len(eeg_pkts) - 1:
            r0, r1 = eeg_pkts[si].release_rel_sec, eeg_pkts[si + 1].release_rel_sec
            eeg_pkts[si], eeg_pkts[si + 1] = eeg_pkts[si + 1], eeg_pkts[si]
            eeg_pkts[si].release_rel_sec = r0
            eeg_pkts[si + 1].release_rel_sec = r1 + 1e-4

    # 2. Raw 4x 16 kHz Audio packets
    attendable = sorted(
        [spk for spk in audio_layout["speakers"] if spk.get("attendable", True)],
        key=lambda x: int(x["speaker"]),
    )
    if len(attendable) != N_SPEAKERS:
        raise ValueError(f"Expected {N_SPEAKERS} attendable speakers, got {len(attendable)}")

    target_aud_act = int(round(dur_sec * AUDIO_FS_RAW))
    aud_streams: list[tuple[np.ndarray, float]] = []
    for spk in attendable:
        spk_n = int(spk["speaker"])
        dev_id = spk.get("device")
        audio_t0, _ = get_audio_device_start_unix(dev_id, timing)
        ainfo = audio_files[spk_n]
        wav = np.asarray(ainfo["waveform"], dtype=np.float64).reshape(-1)
        sr = int(ainfo["sample_rate"])
        if sr != AUDIO_FS_RAW:
            raise ValueError(f"Expected {AUDIO_FS_RAW} Hz audio, got {sr} Hz")
        raw_i0 = int(round((anchor - audio_t0) * sr))
        raw_i1 = raw_i0 + target_aud_act
        if align_mode == "legacy":
            i0 = max(0, raw_i0)
            seg = wav[i0 : min(len(wav), max(i0, raw_i1))]
            if seg.shape[0] < target_aud_act:
                seg = np.concatenate([seg, np.zeros(target_aud_act - seg.shape[0], dtype=np.float64)])
            aud_streams.append((seg[:target_aud_act], anchor))
        else:
            warm_i0 = max(0, int(round((warmup_start_unix - audio_t0) * sr)))
            end_i1 = min(len(wav), max(warm_i0, raw_i1))
            seg = wav[warm_i0:end_i1]
            st_unix = audio_t0 + (warm_i0 / float(sr))
            shortfall = (anchor + dur_sec) - (st_unix + seg.shape[0] / float(sr))
            if shortfall > 0.5 / sr:
                seg = np.concatenate([seg, np.zeros(int(round(shortfall * sr)), dtype=np.float64)])
            aud_streams.append((seg, st_unix))

    aud_pkts: list[MultimodalPacket] = []
    aud_step = max(1, int(round((audio_chunk_ms / 1000.0) * AUDIO_FS_RAW)))
    can_sync = (
        not asynchronous_audio_streams
        and flt.arrival_jitter_ms <= 0.0
        and len({round(st, 7) for _, st in aud_streams}) == 1
        and len({w.shape[0] for w, _ in aud_streams}) == 1
    )
    if can_sync:
        t0_a = aud_streams[0][1]
        tot_a = aud_streams[0][0].shape[0]
        stacked = np.stack([w for w, _ in aud_streams], axis=0)
        for a_idx, pos in enumerate(range(0, tot_a, aud_step)):
            if a_idx in flt.drop_audio_pkt_indices:
                continue
            chk4 = stacked[:, pos : pos + aud_step]
            st_u = t0_a + (pos / float(AUDIO_FS_RAW))
            end_rel = (st_u + chk4.shape[1] / float(AUDIO_FS_RAW)) - anchor
            aud_pkts.append(
                MultimodalPacket(
                    release_rel_sec=end_rel,
                    seq_tiebreak=tie,
                    kind="audio_sync",
                    stream_idx=-1,
                    start_unix=st_u,
                    covered_until_rel_sec=end_rel,
                    samples=chk4,
                )
            )
            tie += 1
    else:
        for k in range(N_SPEAKERS):
            wav_k, t0_k = aud_streams[k]
            for a_idx, pos in enumerate(range(0, wav_k.shape[0], aud_step)):
                if a_idx in flt.drop_audio_pkt_indices:
                    continue
                chk_k = wav_k[pos : pos + aud_step]
                st_u = t0_k + (pos / float(AUDIO_FS_RAW))
                end_rel = (st_u + chk_k.shape[0] / float(AUDIO_FS_RAW)) - anchor
                jit = float(rng.uniform(0.0, flt.arrival_jitter_ms / 1000.0)) if flt.arrival_jitter_ms > 0 else 0.0
                aud_pkts.append(
                    MultimodalPacket(
                        release_rel_sec=end_rel + jit,
                        seq_tiebreak=tie,
                        kind="audio_single",
                        stream_idx=k,
                        start_unix=st_u,
                        covered_until_rel_sec=end_rel,
                        samples=chk_k,
                    )
                )
                tie += 1

    # 3. Raw ~120.6 Hz Tobii IMU packets (`[t, ax, ay, az, gx, gy, gz]`)
    imu_pkts: list[MultimodalPacket] = []
    if imu_raw_df is not None and not flt.disable_all_imu and len(imu_raw_df) > 0:
        missing_c = [c for c in IMU_COLS if c not in imu_raw_df.columns]
        if missing_c:
            raise ValueError(f"Raw IMU DataFrame missing columns {missing_c}")
        raw_mat = imu_raw_df[list(IMU_COLS)].to_numpy(dtype=np.float64)
        t_col = raw_mat[:, 0]
        t_fin_m = np.isfinite(t_col)
        raw_mat = raw_mat[t_fin_m]
        if raw_mat.shape[0] > 0:
            # Separate valid sensor rows vs Tobii NaN placeholder rows:
            # In Tobii Parquet exports, ~7.35% interleaved NaN placeholder rows have shifted timestamps,
            # whereas valid physical IMU rows arrive chronologically on the IMU clock. Sort by `t` to
            # restore physical sensor emission order while keeping the NaN rows inside their `25 ms` packets!
            raw_mat = raw_mat[np.argsort(raw_mat[:, 0], kind="mergesort")]
            if timing.tobii_recording_start_unix is not None:
                t_rel_all = (float(timing.tobii_recording_start_unix) + raw_mat[:, 0]) - anchor
            else:
                fin_sensors = np.all(np.isfinite(raw_mat), axis=1)
                t0_fb = float(raw_mat[fin_sensors, 0][0]) if np.any(fin_sensors) else float(raw_mat[0, 0])
                t_rel_all = raw_mat[:, 0] - t0_fb

            w_lo = -max(0.0, float(pre_anchor_warmup_sec))
            w_hi = dur_sec + 0.05
            in_win = (t_rel_all >= w_lo) & (t_rel_all <= w_hi)
            raw_mat = raw_mat[in_win]
            t_rel_all = t_rel_all[in_win]

            imu_dt = float(imu_chunk_ms) / 1000.0
            n_bins = max(1, int(np.ceil((w_hi - w_lo) / imu_dt)))
            edges = w_lo + np.arange(n_bins + 1, dtype=np.float64) * imu_dt
            edges[-1] = max(edges[-1], w_hi + 1e-9)
            bin_idxs = np.clip(np.searchsorted(edges, t_rel_all, side="right") - 1, 0, n_bins - 1)

            for b_idx in range(n_bins):
                if b_idx in flt.drop_imu_pkt_indices:
                    continue
                b_mask = bin_idxs == b_idx
                if float(edges[b_idx]) >= dur_sec and not np.any(b_mask):
                    continue
                rows_b = raw_mat[b_mask].copy()
                if (
                    flt.imu_timestamp_jump_after_pkt is not None
                    and b_idx > int(flt.imu_timestamp_jump_after_pkt)
                    and rows_b.shape[0] > 0
                ):
                    rows_b[:, 0] += float(flt.imu_timestamp_jump_sec)

                cov_end = min(dur_sec, float(edges[b_idx + 1]))
                rel_end = float(edges[b_idx + 1])
                jit = float(rng.uniform(0.0, flt.arrival_jitter_ms / 1000.0)) if flt.arrival_jitter_ms > 0 else 0.0
                pkt_i = MultimodalPacket(
                    release_rel_sec=rel_end + jit,
                    seq_tiebreak=tie,
                    kind="imu",
                    stream_idx=-1,
                    start_unix=anchor + float(edges[b_idx]),
                    covered_until_rel_sec=cov_end,
                    samples=rows_b,
                )
                tie += 1
                imu_pkts.append(pkt_i)
                if b_idx in flt.duplicate_imu_pkt_indices:
                    imu_pkts.append(
                        MultimodalPacket(
                            release_rel_sec=pkt_i.release_rel_sec + 0.001,
                            seq_tiebreak=tie,
                            kind="imu",
                            stream_idx=-1,
                            start_unix=pkt_i.start_unix,
                            covered_until_rel_sec=cov_end,
                            samples=rows_b.copy(),
                        )
                    )
                    tie += 1

            if flt.swap_adjacent_imu_pkt_idx is not None:
                si = int(flt.swap_adjacent_imu_pkt_idx)
                if 0 <= si < len(imu_pkts) - 1:
                    r0, r1 = imu_pkts[si].release_rel_sec, imu_pkts[si + 1].release_rel_sec
                    imu_pkts[si], imu_pkts[si + 1] = imu_pkts[si + 1], imu_pkts[si]
                    imu_pkts[si].release_rel_sec = r0
                    imu_pkts[si + 1].release_rel_sec = r1 + 1e-4

    # Preserve per-stream order when jitter is applied (unless explicit out-of-order swap fault was injected)
    def _clamp_monotonic(plist: list[MultimodalPacket], swapped: bool) -> None:
        if swapped:
            return
        last_by_stream: dict[tuple[str, int], float] = {}
        for p in plist:
            k = (p.kind, p.stream_idx)
            prev = last_by_stream.get(k)
            if prev is not None and p.release_rel_sec < prev:
                p.release_rel_sec = prev + 1e-7
            last_by_stream[k] = p.release_rel_sec

    _clamp_monotonic(eeg_pkts, flt.swap_adjacent_eeg_pkt_idx is not None)
    _clamp_monotonic(aud_pkts, False)
    _clamp_monotonic(imu_pkts, flt.swap_adjacent_imu_pkt_idx is not None)

    all_pkts = eeg_pkts + aud_pkts + imu_pkts
    all_pkts.sort(key=lambda p: (p.release_rel_sec, p.seq_tiebreak))
    return all_pkts


def replay_multimodal_trial_packets(
    runtime: Stage36StreamingRuntime,
    packets: Sequence[MultimodalPacket],
    *,
    session_id: str,
    content_id: str,
    anchor_unix: float,
    tobii_recording_start_unix: float | None = None,
    fold: int | None = None,
    base_global_window_index: int | None = None,
    metadata: dict[str, Any] | None = None,
    pace_mode: str = "fast",
    pace_speedup: float = 1.0,
    reset_session: bool = True,
    reset_dsp_state: bool = True,
    flush_on_complete: bool = True,
) -> list[Stage36DecisionEvent]:
    """Feed chronological multimodal packets into `Stage36StreamingRuntime` (strictly label-free)."""
    if pace_mode not in ("fast", "realtime"):
        raise ValueError(f"pace_mode must be 'fast' or 'realtime', got '{pace_mode}'")
    if pace_speedup <= 0:
        raise ValueError(f"pace_speedup must be > 0, got {pace_speedup}")

    before_count = len(runtime.queue.get_emitted_decisions())
    if reset_session:
        runtime.start_session(
            session_id=session_id,
            anchor_unix=anchor_unix,
            content_id=content_id,
            fold=fold,
            tobii_recording_start_unix=tobii_recording_start_unix,
            base_global_window_index=base_global_window_index,
            metadata=metadata,
            reset_dsp_state=reset_dsp_state,
        )

    wall_origin = time.perf_counter()
    first_rel = min((p.release_rel_sec for p in packets), default=0.0)
    sched_offset = -min(0.0, first_rel)

    for pkt in packets:
        t_sched0 = time.perf_counter()
        if pace_mode == "realtime":
            target_elapsed = (pkt.release_rel_sec + sched_offset) / float(pace_speedup)
            now_elapsed = time.perf_counter() - wall_origin
            if target_elapsed > now_elapsed:
                time.sleep(target_elapsed - now_elapsed)
            t_sched0 = time.perf_counter()

        sched_ms = (time.perf_counter() - t_sched0) * 1000.0
        if pkt.kind == "eeg":
            runtime.push_eeg_chunk(pkt.samples, pkt.start_unix, packet_sched_ms=sched_ms)
        elif pkt.kind == "audio_sync":
            runtime.push_synchronized_audio_chunks(pkt.samples, pkt.start_unix, packet_sched_ms=sched_ms)
        elif pkt.kind == "audio_single":
            runtime.push_audio_chunk(pkt.stream_idx, pkt.samples, pkt.start_unix, packet_sched_ms=sched_ms)
        elif pkt.kind == "imu":
            runtime.push_imu_chunk(
                pkt.samples, covered_until_rel_sec=pkt.covered_until_rel_sec, packet_sched_ms=sched_ms
            )
        else:
            raise ValueError(f"Unknown multimodal packet kind '{pkt.kind}'")

        if runtime.queue._worker_thread is None or not runtime.queue._worker_thread.is_alive():
            while runtime.queue.drain_one_sync() is not None:
                pass

    if flush_on_complete:
        if runtime.queue._worker_thread is not None and runtime.queue._worker_thread.is_alive():
            runtime.queue.flush()
        else:
            while runtime.queue.drain_one_sync() is not None:
                pass
    runtime.end_session()

    all_decisions = runtime.queue.get_emitted_decisions()
    return all_decisions[before_count:]


class DynamicCandidateRollingAdapter:
    """Decoupled rolling-hop product adapter pairing `DynamicCandidateAADNet` with `ConfidenceAwareAudioController`.

    Maintains a multi-second rolling context (`context_sec`, e.g. 4-10s) updated at
    frequent hops (`hop_sec`, e.g. 0.5-1.0s) while steering audio playback via
    `ConfidenceAwareAudioController` without blocking frame-level mixing.
    """

    def __init__(
        self,
        selector: Any,
        controller: Any,
        *,
        context_sec: float = 10.0,
        hop_sec: float = 1.0,
        device: torch.device | None = None,
    ) -> None:
        self.selector = selector
        self.controller = controller
        self.context_sec = float(context_sec)
        self.hop_sec = float(hop_sec)
        self.device = device or torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    def step_selector(
        self,
        *,
        rel_feats: torch.Tensor,
        ea_logits: torch.Tensor | None = None,
        eeg: torch.Tensor | None = None,
        audio: list[torch.Tensor] | None = None,
        imu_slow: torch.Tensor | None = None,
        imu_fast: torch.Tensor | None = None,
        has_imu: torch.Tensor | None = None,
        cand_mask: torch.Tensor | None = None,
        source_ids: Sequence[Any] | None = None,
        has_doa: bool = True,
    ) -> dict[str, Any]:
        self.selector.eval()
        fwd_kwargs: dict[str, Any] = dict(
            rel_feats=rel_feats.to(self.device),
            ea_logits=ea_logits.to(self.device) if ea_logits is not None else None,
            eeg=eeg.to(self.device) if eeg is not None else None,
            audio=[a.to(self.device) for a in audio] if audio is not None else None,
            imu_slow=imu_slow.to(self.device) if imu_slow is not None else None,
            imu_fast=imu_fast.to(self.device) if imu_fast is not None else None,
            has_imu=has_imu.to(self.device) if has_imu is not None else None,
        )
        if cand_mask is not None:
            fwd_kwargs["cand_mask"] = cand_mask.to(self.device)
        with torch.no_grad():
            out = self.selector(**fwd_kwargs)
            probs = out["probs"][0].detach().cpu().numpy()
            alpha = out["alpha"][0].detach().cpu().numpy()
        ctrl_state = self.controller.update_attention(
            probs,
            delta_t=self.hop_sec,
            source_ids=source_ids,
            has_doa=has_doa,
        )
        return {
            "probs": probs,
            "alpha": alpha,
            "alpha_gaze": out["alpha_gaze"][0].detach().cpu().numpy(),
            "alpha_imu": out["alpha_imu"][0].detach().cpu().numpy(),
            "controller": ctrl_state,
        }


@dataclass
class DynamicAADRuntimeConfig:
    """Configuration for `DynamicAADStreamingRuntime` (Modules C–J integration)."""

    k_max: int = 6
    hop_sec: float = 1.0
    context_sec: float = 10.0
    filter_mode: str = "hmm"             # 'ema' | 'hmm' | 'bocpd'
    controller_mode: str = "A_conf"      # 'A_conf' | 'B_heintz' | 'C_hybrid'
    sample_rate_hz: int = 16000
    mix_reference_k: float = 4.0
    safety_peak: float = 0.95
    gain_ramp_sec: float = 0.25
    confirm_hits: int = 1
    max_coast_sec: float = 2.0
    audio_callback_budget_ms: float = 5.0
    ema_tau_sec: float = 5.0
    switch_hazard: float = 0.02
    onset_hazard_boost: float = 0.3
    onset_hold_sec: float = 3.0
    bocpd_r_max: int = 20
    bocpd_base_hazard: float = 0.015
    bocpd_onset_hazard_max: float = 0.50
    bocpd_onset_hold_sec: float = 2.0
    enable_vqf: bool = True
    run_id: str = "dynamic_aad_streaming"
    controller_cfg_overrides: dict[str, Any] | None = None


class DynamicAADStreamingRuntime:
    """End-to-end streaming runtime integrating Modules C–J with a decoupled audio callback path.

    Integrates:
      - `AudioSourceManager` (Stage 2: identity separation, Hungarian tracking, lifecycle)
      - `DynamicCandidateAADNet` (Stage 2: `cand_mask`, continuous gates, calibrated temp `T`)
      - `StatefulCausalIMUPreprocessor` with `CausalVQF6D` (Stage 3: 6D short-horizon orientation)
      - `CausalTemporalAttentionFilter` (Stage 3: `ema` | `hmm` switch-aware filter)
      - `make_audio_controller` (Stage 4: `A_conf` | `B_heintz` | `C_hybrid`)
      - `StreamMixerRenderer` (Stage 4: Topology A fixed-headroom mixer + soft limiter)
      - `MELTCollector` (Module J: `metrics.csv`, `events.jsonl`, `logs.jsonl`, `traces.jsonl`)

    Concurrency invariant:
      `render_audio_frame(streams)` NEVER acquires `_inference_lock` and NEVER calls the
      neural selector, tracker, or temporal filter. It only reads the latest atomically
      swapped `target_gains_lin` dict snapshot and runs the lightweight Topology-A mixer.
    """

    def __init__(
        self,
        selector: Any,
        cfg: DynamicAADRuntimeConfig | None = None,
        *,
        melt: MELTCollector | None = None,
        device: torch.device | str | None = None,
    ) -> None:
        from src.deployment.audio_controller import AudioControllerConfig, make_audio_controller
        from src.deployment.audio_renderer import RendererConfig, StreamMixerRenderer
        from src.deployment.audio_source_manager import AudioSourceManager, AudioSourceManagerConfig
        from src.deployment.bocpd_switch_filter import CausalBOCPDAttentionFilter
        from src.deployment.temporal_attention_filter import CausalTemporalAttentionFilter

        self.cfg = cfg or DynamicAADRuntimeConfig()
        if device is None:
            self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        self.selector = selector
        self.selector.to(self.device).eval()

        self.source_manager = AudioSourceManager(
            AudioSourceManagerConfig(
                k_max=self.cfg.k_max,
                confirm_hits=self.cfg.confirm_hits,
                max_coast_sec=self.cfg.max_coast_sec,
            )
        )
        self.imu_preprocessor = StatefulCausalIMUPreprocessor(
            enable_vqf=self.cfg.enable_vqf,
        )
        if self.cfg.filter_mode == "bocpd":
            self.temporal_filter: Any = CausalBOCPDAttentionFilter(
                k_max=self.cfg.k_max,
                r_max=self.cfg.bocpd_r_max,
                dt_sec=self.cfg.hop_sec,
                base_hazard=self.cfg.bocpd_base_hazard,
                onset_hazard_max=self.cfg.bocpd_onset_hazard_max,
                onset_hold_sec=self.cfg.bocpd_onset_hold_sec,
            )
        else:
            self.temporal_filter = CausalTemporalAttentionFilter(
                k_max=self.cfg.k_max,
                mode=self.cfg.filter_mode,
                dt_sec=self.cfg.hop_sec,
                ema_tau_sec=self.cfg.ema_tau_sec,
                switch_hazard=self.cfg.switch_hazard,
                onset_hazard_boost=self.cfg.onset_hazard_boost,
                onset_hold_sec=self.cfg.onset_hold_sec,
            )
        temp_val = 1.0
        if hasattr(self.selector, "get_temperature"):
            temp_val = float(self.selector.get_temperature())
        self.controller = make_audio_controller(
            self.cfg.controller_mode,
            AudioControllerConfig(
                n_candidates=self.cfg.k_max,
                sample_rate_hz=self.cfg.sample_rate_hz,
                gain_ramp_sec=self.cfg.gain_ramp_sec,
                mix_reference_k=self.cfg.mix_reference_k,
                safety_peak=self.cfg.safety_peak,
                temperature=temp_val,
                **(self.cfg.controller_cfg_overrides or {}),
            ),
        )
        self.renderer = StreamMixerRenderer(
            RendererConfig(
                sample_rate_hz=self.cfg.sample_rate_hz,
                gain_ramp_sec=self.cfg.gain_ramp_sec,
                mix_reference_k=self.cfg.mix_reference_k,
                safety_peak=self.cfg.safety_peak,
            )
        )
        self.melt = melt or MELTCollector(run_id=self.cfg.run_id)

        # Strict lock separation: audio callback path touches ONLY `_gains_lock` & `_cb_lock`
        self._inference_lock = threading.Lock()
        self._gains_lock = threading.Lock()
        self._cb_lock = threading.Lock()
        self._target_gains_snapshot: dict[str, float] = {}
        self._callback_latencies_ms: list[float] = []
        self._callback_overruns: int = 0

        self._session_id: str = "default"
        self._hop_seq: int = 0
        self._deadline_misses: int = 0
        self._total_births: int = 0
        self._total_deaths: int = 0
        self._prev_active_source: str | None = None

    def start_session(self, session_id: str) -> None:
        from src.deployment.audio_source_manager import AudioSourceManager, AudioSourceManagerConfig
        with self._inference_lock:
            self._session_id = str(session_id)
            self._hop_seq = 0
            self._deadline_misses = 0
            self._total_births = 0
            self._total_deaths = 0
            self._prev_active_source = None
            self.source_manager = AudioSourceManager(
                AudioSourceManagerConfig(
                    k_max=self.cfg.k_max,
                    confirm_hits=self.cfg.confirm_hits,
                    max_coast_sec=self.cfg.max_coast_sec,
                )
            )
            self.temporal_filter.reset()
            self.controller.reset(self.cfg.k_max)
            self.renderer.reset()
            if getattr(self.imu_preprocessor, "vqf", None) is not None:
                self.imu_preprocessor.vqf.reset()
        with self._gains_lock:
            self._target_gains_snapshot = {}
        with self._cb_lock:
            self._callback_latencies_ms = []
            self._callback_overruns = 0
        self.melt.record_event(
            "session_start",
            session_id=self._session_id,
            device=str(self.device),
            component="dynamic_aad_runtime",
            details={
                "filter_mode": self.cfg.filter_mode,
                "controller_mode": self.cfg.controller_mode,
                "k_max": self.cfg.k_max,
                "hop_sec": self.cfg.hop_sec,
            },
        )
        self.melt.record_log(
            "INFO",
            "dynamic_aad_runtime",
            f"Session started (filter={self.cfg.filter_mode}, controller={self.cfg.controller_mode})",
            session_id=self._session_id,
            device=str(self.device),
        )

    def end_session(self) -> None:
        self.melt.record_event(
            "session_end",
            session_id=self._session_id,
            device=str(self.device),
            component="dynamic_aad_runtime",
            details={
                "hops": self._hop_seq,
                "deadline_misses": self._deadline_misses,
                "callback_overruns": self._callback_overruns,
                "track_births": self._total_births,
                "track_deaths": self._total_deaths,
            },
        )
        self.melt.record_log(
            "INFO",
            "dynamic_aad_runtime",
            f"Session ended: hops={self._hop_seq}, deadline_misses={self._deadline_misses}, overruns={self._callback_overruns}",
            session_id=self._session_id,
            device=str(self.device),
        )

    def render_audio_frame(self, streams: dict[str, np.ndarray]) -> np.ndarray:
        """Decoupled real-time audio callback path. NEVER blocks on neural inference."""
        t0 = time.perf_counter()
        with self._gains_lock:
            gains = self._target_gains_snapshot
        out = self.renderer.render(streams, gains)
        cb_ms = (time.perf_counter() - t0) * 1000.0
        with self._cb_lock:
            self._callback_latencies_ms.append(cb_ms)
            if cb_ms > self.cfg.audio_callback_budget_ms:
                self._callback_overruns += 1
        if cb_ms > self.cfg.audio_callback_budget_ms:
            self.melt.record_event(
                "audio_callback_overrun",
                session_id=self._session_id,
                device="cpu",
                component="audio_renderer",
                details={"audio_callback_ms": round(cb_ms, 4), "budget_ms": self.cfg.audio_callback_budget_ms},
            )
        return out

    def get_audio_callback_stats(self) -> dict[str, Any]:
        with self._cb_lock:
            lats = np.asarray(self._callback_latencies_ms, dtype=np.float64)
            overruns = self._callback_overruns
        if lats.size == 0:
            return {"count": 0, "p50_ms": 0.0, "p99_ms": 0.0, "max_ms": 0.0, "overruns": 0}
        return {
            "count": int(lats.size),
            "p50_ms": float(np.percentile(lats, 50)),
            "p99_ms": float(np.percentile(lats, 99)),
            "max_ms": float(np.max(lats)),
            "overruns": int(overruns),
        }

    def step_hop(
        self,
        *,
        t_rel_sec: float,
        detections: Sequence[Any],
        rel_feats: torch.Tensor | None = None,
        ea_logits: torch.Tensor | None = None,
        ea_logits_mh: torch.Tensor | None = None,
        eeg: torch.Tensor | None = None,
        audio: list[torch.Tensor] | None = None,
        imu_slow: torch.Tensor | None = None,
        imu_fast: torch.Tensor | None = None,
        has_imu: torch.Tensor | None = None,
        imu_raw_samples: Sequence[tuple[float, np.ndarray, np.ndarray]] | None = None,
        gaze_dir_head: torch.Tensor | None = None,
        gaze_valid: torch.Tensor | None = None,
        imu_gyro_head: torch.Tensor | None = None,
        imu_acc_head: torch.Tensor | None = None,
        imu_valid: torch.Tensor | None = None,
        include_gaze_free_yaw: bool = False,
        omega_head: np.ndarray | None = None,
        onset: float = 0.0,
        onset_prior: np.ndarray | None = None,
        has_doa: bool = True,
        gaze_fresh_frac: float = 0.0,
        imu_valid_frac: float = 0.0,
        deadline_budget_ms: float | None = None,
        stream_vad: Sequence[bool] | dict[Any, bool] | None = None,
    ) -> dict[str, Any]:
        """Run one slow inference/tracking/filtering/controller hop (decoupled from audio callback)."""
        with self._inference_lock:
            t_hop0 = time.perf_counter()
            self._hop_seq += 1
            hop_id = self._hop_seq
            budget_ms = float(deadline_budget_ms) if deadline_budget_ms is not None else float(self.cfg.hop_sec * 1000.0)
            stage_ms: dict[str, float] = {}

            # 1. Optional 6D VQF orientation update
            t0 = time.perf_counter()
            vqf = getattr(self.imu_preprocessor, "vqf", None)
            if vqf is not None and imu_raw_samples:
                for ts, acc_s, gyro_s in imu_raw_samples:
                    vqf.update(float(ts), acc_s, gyro_s)
            stage_ms["vqf_update_ms"] = (time.perf_counter() - t0) * 1000.0

            # 2. AudioSourceManager tracking & candidate batch
            t0 = time.perf_counter()
            report = self.source_manager.update(detections, t=float(t_rel_sec), omega_head=omega_head)
            cand_batch = self.source_manager.candidate_arrays(float(t_rel_sec))
            cand_mask_np = np.asarray(cand_batch["cand_mask"], dtype=bool)
            active_slots = np.flatnonzero(cand_mask_np)
            active_k = int(active_slots.size)
            doa_conf_np = np.asarray(cand_batch["doa_conf"], dtype=np.float64)
            mean_doa_conf = float(np.mean(doa_conf_np[active_slots])) if active_k > 0 else 0.0
            stage_ms["source_manager_ms"] = (time.perf_counter() - t0) * 1000.0

            n_births = len(report.new_source_ids)
            n_deaths = len(report.deleted_source_ids)
            self._total_births += n_births
            self._total_deaths += n_deaths
            for sid in report.new_source_ids:
                self.melt.record_event(
                    "track_birth",
                    session_id=self._session_id,
                    window_id=hop_id,
                    device="cpu",
                    component="audio_source_manager",
                    details={"source_id": sid, "t_rel_sec": round(float(t_rel_sec), 3)},
                )
            for sid in report.deleted_source_ids:
                self.melt.record_event(
                    "track_death",
                    session_id=self._session_id,
                    window_id=hop_id,
                    device="cpu",
                    component="audio_source_manager",
                    details={"source_id": sid, "t_rel_sec": round(float(t_rel_sec), 3)},
                )
            if report.active_source_disappeared is not None:
                self.melt.record_event(
                    "source_disappeared",
                    session_id=self._session_id,
                    window_id=hop_id,
                    device="cpu",
                    component="audio_source_manager",
                    details={"source_id": report.active_source_disappeared},
                )

            # 3. DynamicCandidateAADNet selector with cand_mask (compute rel_feats & temporal rel_seq live if omitted)
            t0 = time.perf_counter()
            cand_mask_t = torch.from_numpy(cand_mask_np).unsqueeze(0).to(self.device)
            rs_t: torch.Tensor | None = None
            irs_t: torch.Tensor | None = None
            rf_fast_t: torch.Tensor | None = None
            need_rel_tcn = getattr(self.selector, "rel_tcn", None) is not None
            need_imu_tcn = getattr(self.selector, "imu_rel_tcn", None) is not None
            need_switch_head = bool(getattr(self.selector, "use_switch_head", False))

            if rel_feats is None or ((need_rel_tcn or need_imu_tcn) and gaze_dir_head is not None and gaze_valid is not None):
                if gaze_dir_head is None or gaze_valid is None:
                    raise ValueError("Provide either `rel_feats` or (`gaze_dir_head`, `gaze_valid`).")
                from src.preprocessing.candidate_relative_geometry import (
                    compute_candidate_relative_features,
                    compute_candidate_relative_sequence,
                    compute_imu_candidate_relative_sequence,
                )

                c_dirs = torch.from_numpy(np.asarray(cand_batch["cand_dir"], dtype=np.float32)).unsqueeze(0).to(self.device)
                eff_doa_np = doa_conf_np.astype(np.float32) if has_doa else np.zeros_like(doa_conf_np, dtype=np.float32)
                d_conf = torch.from_numpy(eff_doa_np).unsqueeze(0).to(self.device)
                g_d = gaze_dir_head.to(self.device)
                g_v = gaze_valid.to(self.device)
                if g_d.ndim == 2:
                    g_d = g_d.unsqueeze(0)
                if g_v.ndim == 1:
                    g_v = g_v.unsqueeze(0)
                ig_h = imu_gyro_head.to(self.device).unsqueeze(0) if (imu_gyro_head is not None and imu_gyro_head.ndim == 2) else (imu_gyro_head.to(self.device) if imu_gyro_head is not None else None)
                ia_h = imu_acc_head.to(self.device).unsqueeze(0) if (imu_acc_head is not None and imu_acc_head.ndim == 2) else (imu_acc_head.to(self.device) if imu_acc_head is not None else None)
                iv_h = imu_valid.to(self.device).unsqueeze(0) if (imu_valid is not None and imu_valid.ndim == 1) else (imu_valid.to(self.device) if imu_valid is not None else None)
                if rel_feats is None:
                    use_gf_yaw = bool(include_gaze_free_yaw) or (int(getattr(self.selector, "rel_dim", 14)) >= 16)
                    rf_t = compute_candidate_relative_features(
                        g_d,
                        g_v,
                        c_dirs,
                        d_conf,
                        imu_gyro_head=ig_h,
                        imu_acc_head=ia_h,
                        imu_valid=iv_h,
                        cand_mask=cand_mask_t,
                        include_gaze_free_yaw=use_gf_yaw,
                    )
                    if need_switch_head:
                        if g_d.shape[1] > 128:
                            rf_fast_t = compute_candidate_relative_features(
                                g_d[:, -128:],
                                g_v[:, -128:],
                                c_dirs,
                                d_conf,
                                imu_gyro_head=(ig_h[:, -128:] if ig_h is not None else None),
                                imu_acc_head=(ia_h[:, -128:] if ia_h is not None else None),
                                imu_valid=(iv_h[:, -128:] if iv_h is not None else None),
                                cand_mask=cand_mask_t,
                                include_gaze_free_yaw=use_gf_yaw,
                            )
                        else:
                            rf_fast_t = rf_t
                else:
                    rf_t = rel_feats.to(self.device)
                    if rf_t.ndim == 2:
                        rf_t = rf_t.unsqueeze(0)

                if need_rel_tcn:
                    req_ch = int(self.selector.rel_tcn.stem.weight.shape[1])
                    rs_t = compute_candidate_relative_sequence(
                        g_d,
                        g_v,
                        c_dirs,
                        d_conf,
                        imu_gyro_head=ig_h,
                        imu_acc_head=ia_h,
                        imu_valid=iv_h,
                        include_gaze_speed=(req_ch >= 9),
                        stride=4,
                        cand_mask=cand_mask_t,
                    )
                    if rs_t.shape[2] < req_ch:
                        rs_t = torch.nn.functional.pad(rs_t, (0, 0, 0, req_ch - rs_t.shape[2]))
                if need_imu_tcn and ig_h is not None and ia_h is not None and iv_h is not None:
                    req_ich = int(self.selector.imu_rel_tcn.stem.weight.shape[1])
                    rel_yaw_t = None
                    if req_ich >= 8 and imu_slow is not None and imu_slow.shape[-1] > 5:
                        s_t = imu_slow.to(self.device)
                        if s_t.ndim == 2:
                            s_t = s_t.unsqueeze(0)
                        rel_yaw_t = s_t[:, :, 5]
                    irs_t = compute_imu_candidate_relative_sequence(
                        ig_h,
                        ia_h,
                        iv_h,
                        c_dirs,
                        d_conf,
                        imu_rel_yaw=rel_yaw_t,
                        stride=4,
                        cand_mask=cand_mask_t,
                    )
                    if irs_t.shape[2] < req_ich:
                        irs_t = torch.nn.functional.pad(irs_t, (0, 0, 0, req_ich - irs_t.shape[2]))
            else:
                rf_t = rel_feats.to(self.device)
                if rf_t.ndim == 2:
                    rf_t = rf_t.unsqueeze(0)
            ea_t = ea_logits.to(self.device) if ea_logits is not None else None
            if ea_t is not None and ea_t.ndim == 1:
                ea_t = ea_t.unsqueeze(0)
            ea_mh_t = ea_logits_mh.to(self.device) if ea_logits_mh is not None else None
            if ea_mh_t is not None and ea_mh_t.ndim == 2:
                ea_mh_t = ea_mh_t.unsqueeze(0)
            sel_kwargs: dict[str, Any] = {
                "rel_feats": rf_t,
                "ea_logits": ea_t,
                "eeg": eeg.to(self.device) if eeg is not None else None,
                "audio": [a.to(self.device) for a in audio] if audio is not None else None,
                "imu_slow": imu_slow.to(self.device) if imu_slow is not None else None,
                "imu_fast": imu_fast.to(self.device) if imu_fast is not None else None,
                "has_imu": has_imu.to(self.device) if has_imu is not None else None,
                "cand_mask": cand_mask_t,
                "rel_seq": rs_t,
                "imu_rel_seq": irs_t,
            }
            if need_switch_head:
                sel_kwargs["ea_logits_mh"] = ea_mh_t
                sel_kwargs["rel_feats_fast"] = rf_fast_t if rf_fast_t is not None else rf_t
            with torch.no_grad():
                sel_out = self.selector(**sel_kwargs)
            probs_full = sel_out["probs"][0].detach().cpu().numpy().astype(np.float64)
            logits_full = sel_out["logits"][0].detach().cpu().numpy().astype(np.float64)
            alpha_g_full = sel_out["alpha_gaze"][0].detach().cpu().numpy().astype(np.float64)
            alpha_i_full = sel_out["alpha_imu"][0].detach().cpu().numpy().astype(np.float64)
            sw_prob_val = (
                float(sel_out["switch_prob"][0].detach().cpu().item())
                if "switch_prob" in sel_out
                else 0.0
            )
            stage_ms["selector_infer_ms"] = (time.perf_counter() - t0) * 1000.0

            # 4. Temporal attention filter (ema | hmm | bocpd) + optional VAD silence hold
            t0 = time.perf_counter()
            from src.deployment.bocpd_switch_filter import CausalBOCPDAttentionFilter

            temp_T = float(self.selector.get_temperature()) if hasattr(self.selector, "get_temperature") else 1.0
            scores_full = np.where(cand_mask_np, logits_full / max(temp_T, 1e-6), -np.inf)
            eff_onset = float(onset)
            eff_onset_prior = onset_prior
            if sw_prob_val >= 0.55:
                eff_onset = max(eff_onset, min(1.0, 1.5 * sw_prob_val))
                if eff_onset_prior is None:
                    eff_onset_prior = probs_full

            active_ids = [
                cand_batch["source_ids"][i] if cand_batch["source_ids"][i] is not None else f"slot_{i}"
                for i in active_slots
            ]
            stream_ids = [cand_batch["stream_ids"][i] for i in active_slots]

            def _slot_vad(slot_idx: int, sid: Any, stid: Any) -> bool:
                if stream_vad is None:
                    return True
                if isinstance(stream_vad, dict):
                    if stid is not None and stid in stream_vad:
                        return bool(stream_vad[stid])
                    if sid in stream_vad:
                        return bool(stream_vad[sid])
                    return True
                seq_v = list(stream_vad)
                return bool(seq_v[slot_idx]) if slot_idx < len(seq_v) else True

            active_vad = (
                [_slot_vad(int(slot_i), sid, stid) for slot_i, sid, stid in zip(active_slots, active_ids, stream_ids)]
                if stream_vad is not None and active_k > 0
                else None
            )
            cur_cp_prob = float(getattr(self.temporal_filter, "changepoint_prob", 0.0))
            switch_override = bool(sw_prob_val >= 0.55 or cur_cp_prob >= 0.40 or eff_onset >= 0.45)

            hold_filter_silence = (
                bool(self.controller.cfg.vad_freeze_enable)
                and active_vad is not None
                and not any(active_vad)
                and getattr(self.temporal_filter, "_initialized", False)
                and self.controller.active_source_id in active_ids
                and self.controller._vad_frozen_sec < float(self.controller.cfg.vad_max_freeze_sec)
                and not switch_override
            )

            if hold_filter_silence:
                post_full = self.temporal_filter.posterior
            elif isinstance(self.temporal_filter, CausalBOCPDAttentionFilter):
                scores_mh = np.repeat(scores_full[:, None], 3, axis=1)
                can_slice_mh = (rel_feats is None and gaze_dir_head is not None and gaze_valid is not None)
                for h_idx, h_len in ((0, 128),):
                    ea_h = ea_t
                    if ea_mh_t is not None and ea_mh_t.shape[-1] > h_idx:
                        ea_h = ea_mh_t[:, :, h_idx]
                        if ea_h.shape[1] < self.cfg.k_max:
                            ea_h = torch.nn.functional.pad(ea_h, (0, self.cfg.k_max - ea_h.shape[1]))
                    if can_slice_mh and g_d.shape[1] > h_len:
                        rf_h = compute_candidate_relative_features(
                            g_d[:, -h_len:],
                            g_v[:, -h_len:],
                            c_dirs,
                            d_conf,
                            imu_gyro_head=(ig_h[:, -h_len:] if ig_h is not None else None),
                            imu_acc_head=(ia_h[:, -h_len:] if ia_h is not None else None),
                            imu_valid=(iv_h[:, -h_len:] if iv_h is not None else None),
                            cand_mask=cand_mask_t,
                            include_gaze_free_yaw=use_gf_yaw,
                        )
                        rs_h = None
                        if need_rel_tcn:
                            req_ch = int(self.selector.rel_tcn.stem.weight.shape[1])
                            rs_h = compute_candidate_relative_sequence(
                                g_d[:, -h_len:],
                                g_v[:, -h_len:],
                                c_dirs,
                                d_conf,
                                imu_gyro_head=(ig_h[:, -h_len:] if ig_h is not None else None),
                                imu_acc_head=(ia_h[:, -h_len:] if ia_h is not None else None),
                                imu_valid=(iv_h[:, -h_len:] if iv_h is not None else None),
                                include_gaze_speed=(req_ch >= 9),
                                stride=4,
                                cand_mask=cand_mask_t,
                            )
                            if rs_h.shape[2] < req_ch:
                                rs_h = torch.nn.functional.pad(rs_h, (0, 0, 0, req_ch - rs_h.shape[2]))
                        irs_h = None
                        if need_imu_tcn and ig_h is not None and ia_h is not None and iv_h is not None:
                            req_ich = int(self.selector.imu_rel_tcn.stem.weight.shape[1])
                            rel_yaw_h = None
                            if req_ich >= 8 and imu_slow is not None and imu_slow.shape[-1] > 5:
                                s_h = imu_slow.to(self.device)
                                if s_h.ndim == 2:
                                    s_h = s_h.unsqueeze(0)
                                rel_yaw_h = s_h[:, -h_len:, 5]
                            irs_h = compute_imu_candidate_relative_sequence(
                                ig_h[:, -h_len:],
                                ia_h[:, -h_len:],
                                iv_h[:, -h_len:],
                                c_dirs,
                                d_conf,
                                imu_rel_yaw=rel_yaw_h,
                                stride=4,
                                cand_mask=cand_mask_t,
                            )
                            if irs_h.shape[2] < req_ich:
                                irs_h = torch.nn.functional.pad(irs_h, (0, 0, 0, req_ich - irs_h.shape[2]))
                        h_kwargs: dict[str, Any] = {
                            "rel_feats": rf_h,
                            "ea_logits": ea_h,
                            "eeg": eeg[:, -h_len:].to(self.device) if eeg is not None else None,
                            "audio": [a[:, -h_len:].to(self.device) for a in audio] if audio is not None else None,
                            "imu_slow": imu_slow[:, -h_len:].to(self.device) if imu_slow is not None else None,
                            "imu_fast": imu_fast[:, -h_len:].to(self.device) if imu_fast is not None else None,
                            "has_imu": has_imu.to(self.device) if has_imu is not None else None,
                            "cand_mask": cand_mask_t,
                            "rel_seq": rs_h,
                            "imu_rel_seq": irs_h,
                        }
                        if need_switch_head:
                            h_kwargs["ea_logits_mh"] = ea_mh_t
                            h_kwargs["rel_feats_fast"] = rf_fast_t if rf_fast_t is not None else rf_h
                        with torch.no_grad():
                            h_out = self.selector(**h_kwargs)
                        lg_h = h_out["logits"][0].detach().cpu().numpy().astype(np.float64)
                        scores_mh[:, h_idx] = np.where(cand_mask_np, lg_h / max(temp_T, 1e-6), -np.inf)
                scores_mh[:, 1] = 0.5 * (scores_mh[:, 0] + scores_mh[:, 2])
                if eff_onset_prior is None and eff_onset > 0.0 and cand_mask_np.any():
                    s2 = scores_mh[cand_mask_np, 0]
                    e2 = np.exp(s2 - np.max(s2))
                    p2 = np.zeros(self.cfg.k_max, dtype=np.float64)
                    p2[cand_mask_np] = e2 / float(np.sum(e2))
                    eff_onset_prior = p2
                post_full = self.temporal_filter.step(
                    scores_full,
                    active=cand_mask_np,
                    onset=eff_onset,
                    onset_prior=eff_onset_prior,
                    scores_mh=scores_mh,
                )
            else:
                post_full = self.temporal_filter.step(
                    scores_full,
                    active=cand_mask_np,
                    onset=eff_onset,
                    onset_prior=eff_onset_prior,
                )
            stage_ms["temporal_filter_ms"] = (time.perf_counter() - t0) * 1000.0

            # 5. AudioController (A_conf | B_heintz | C_hybrid) + atomic snapshot swap
            t0 = time.perf_counter()
            post_cp_prob = float(getattr(self.temporal_filter, "changepoint_prob", 0.0))
            switch_override_ctrl = bool(switch_override or post_cp_prob >= 0.40)
            vad_frozen_flag = False
            if active_k > 0:
                active_probs = post_full[active_slots]
                ctrl_state = self.controller.update_attention(
                    active_probs,
                    delta_t=self.cfg.hop_sec,
                    source_ids=active_ids,
                    has_doa=has_doa,
                    stream_vad=active_vad,
                    switch_override=switch_override_ctrl,
                )
                vad_frozen_flag = bool(ctrl_state.get("vad_frozen", False))
                gains_lin = dict(zip(active_ids, [float(g) for g in ctrl_state.get("target_gains_lin", [1.0] * active_k)]))
                # Map stream_ids too if renderer keys streams by stream_id or source_id
                for sid, stid in zip(active_ids, stream_ids):
                    if stid is not None and stid != sid:
                        gains_lin[str(stid)] = gains_lin[sid]
                active_src = ctrl_state.get("active_source_id")
                conf_lvl = str(ctrl_state.get("confidence_level", "neutral"))
                margin = float(ctrl_state.get("margin", 0.0))
                norm_cert = float(ctrl_state.get("norm_certainty", 0.0))
                tgt_db = float(ctrl_state.get("target_gain_db", 0.0))
                comp_db = float(ctrl_state.get("competitor_gain_db", 0.0))
            else:
                ctrl_state = {}
                gains_lin = {}
                active_src = None
                conf_lvl = "no_active_sources"
                margin = 0.0
                norm_cert = 0.0
                tgt_db = 0.0
                comp_db = 0.0

            with self._gains_lock:
                self._target_gains_snapshot = gains_lin
            stage_ms["controller_update_ms"] = (time.perf_counter() - t0) * 1000.0

            t_hop1 = time.perf_counter()
            hop_compute_ms = (t_hop1 - t_hop0) * 1000.0
            deadline_missed = hop_compute_ms > budget_ms
            if deadline_missed:
                self._deadline_misses += 1
                self.melt.record_event(
                    "deadline_miss",
                    session_id=self._session_id,
                    window_id=hop_id,
                    device=str(self.device),
                    component="dynamic_aad_runtime",
                    details={"hop_compute_ms": round(hop_compute_ms, 4), "budget_ms": round(budget_ms, 3)},
                )

            id_switch = 1 if (active_src is not None and self._prev_active_source is not None and active_src != self._prev_active_source) else 0
            if id_switch:
                self.melt.record_event(
                    "id_switch",
                    session_id=self._session_id,
                    window_id=hop_id,
                    device=str(self.device),
                    component="audio_controller",
                    details={"from_source_id": self._prev_active_source, "to_source_id": active_src},
                )
            self._prev_active_source = active_src

            ren_tel = self.renderer.get_telemetry()
            cb_stats = self.get_audio_callback_stats()
            alpha_g_mean = float(np.mean(alpha_g_full[active_slots])) if active_k > 0 else 0.0
            alpha_i_mean = float(np.mean(alpha_i_full[active_slots])) if active_k > 0 else 0.0

            trace_id = self.melt.record_dynamic_aad_hop_metrics(
                hop_seq_id=hop_id,
                session_id=self._session_id,
                t_rel_sec=float(t_rel_sec),
                device=str(self.device),
                active_k=active_k,
                track_births=n_births,
                track_deaths=n_deaths,
                id_switches=id_switch,
                has_doa=has_doa,
                mean_doa_conf=mean_doa_conf,
                gaze_fresh_frac=float(gaze_fresh_frac),
                imu_valid_frac=float(imu_valid_frac),
                alpha_gaze_mean=alpha_g_mean,
                alpha_imu_mean=alpha_i_mean,
                calibrated_temp_T=temp_T,
                filter_type=self.cfg.filter_mode,
                controller_mode=self.cfg.controller_mode,
                active_source_id=active_src,
                confidence_level=conf_lvl,
                margin=margin,
                norm_certainty=norm_cert,
                target_gain_db=tgt_db,
                competitor_gain_db=comp_db,
                safety_limiter_frac=float(ren_tel.get("limiter_frame_frac", 0.0)),
                clipping_rate=float(ren_tel.get("clipping_rate", 0.0)),
                audio_callback_ms=float(cb_stats.get("p99_ms", 0.0)),
                hop_compute_ms=hop_compute_ms,
                deadline_budget_ms=budget_ms,
                deadline_missed=deadline_missed,
                stage_durations_ms=stage_ms,
                start_perf_ts=t_hop0,
                end_perf_ts=t_hop1,
            )
            self.melt.record_event(
                "prediction_emitted",
                session_id=self._session_id,
                window_id=hop_id,
                device=str(self.device),
                component="dynamic_aad_runtime",
                details={
                    "trace_id": trace_id,
                    "active_k": active_k,
                    "active_source_id": active_src,
                    "hop_compute_ms": round(hop_compute_ms, 4),
                    "deadline_missed": deadline_missed,
                },
            )
            return {
                "hop_id": hop_id,
                "trace_id": trace_id,
                "active_k": active_k,
                "cand_mask": cand_mask_np,
                "probs": probs_full,
                "posterior": post_full,
                "changepoint_prob": post_cp_prob,
                "switch_prob": sw_prob_val,
                "vad_frozen": vad_frozen_flag,
                "alpha_gaze": alpha_g_full,
                "alpha_imu": alpha_i_full,
                "controller": ctrl_state,
                "target_gains_lin": gains_lin,
                "hop_compute_ms": hop_compute_ms,
                "deadline_missed": deadline_missed,
                "stage_durations_ms": stage_ms,
            }


__all__ = [
    "DynamicAADRuntimeConfig",
    "DynamicAADStreamingRuntime",
    "DynamicCandidateRollingAdapter",
    "ECC_OF_SPK",
    "EXPECTED_H1B_SEEDS",
    "EXPECTED_JOINT_SEEDS",
    "FaultInjectionSpec",
    "FoldModelBundle",
    "FoldNonNeuralArtifact",
    "HEMI_OF_SPK",
    "MultimodalPacket",
    "RUNTIME_IDENTITY",
    "Stage36ArtifactError",
    "Stage36BoundedInferenceQueue",
    "Stage36DecisionEvent",
    "Stage36DeploymentBundle",
    "Stage36OnlineAggregator",
    "Stage36StreamingRuntime",
    "Stage36WindowWorkItem",
    "apply_stage3_6_factorized_fusion",
    "build_multimodal_trial_packet_schedule",
    "compute_imu_train52_scales",
    "compute_rich_eeg96_features",
    "compute_world_yaw_batch",
    "load_stage3_6_deployment_bundle",
    "reconstruct_or_load_non_neural_artifacts",
    "replay_multimodal_trial_packets",
    "sha256_bytes",
    "sha256_file",
]
