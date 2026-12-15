"""O10 Strict Non-Spatial Pupil TCN & O11 Non-Spatial Event Model Contracts.

Implements a shortcut-resistant, strictly causal ocular physiological model
(`O10_strict_nonspatial_pupil_tcn`) with an explicit allowlist contract that
forbids 2D/3D gaze coordinates, azimuth, velocity, path length, dispersion,
fixation centroids, saccade direction/amplitude, validity/gap indicators, and
trial/subject metadata from entering the model.

Also defines `O11_nonspatial_event` (secondary exploratory tabular baseline)
and `audit_pupil_missingness` for `has_pupil` eligibility reporting.
"""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np
from scipy.stats import chi2_contingency
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.preprocessing.gaze_features import (
    FRESH_GAP_SEC,
    G1_NAMES,
    G2_NAMES,
    G5_NAMES,
    G6_NAMES,
    GAZE_FEATURE_NAMES,
)
from src.preprocessing.gaze_preprocessing import CAUSAL_GAZE_CHANNELS, TARGET_FS

_CH_CAUSAL: dict[str, int] = {name: i for i, name in enumerate(CAUSAL_GAZE_CHANNELS)}
_FEAT_IDX: dict[str, int] = {name: i for i, name in enumerate(GAZE_FEATURE_NAMES)}

# --- Strict O10 Input Contract ---
O10_ALLOWED_RAW_CHANNELS: tuple[str, ...] = ("L_pupil", "R_pupil")
O10_DERIVED_CHANNELS: tuple[str, ...] = (
    "L_pupil",
    "R_pupil",
    "dL_pupil_dt",
    "dR_pupil_dt",
)
O10_FORBIDDEN_CHANNELS: frozenset[str] = frozenset(
    {
        "gaze2d_x",
        "gaze2d_y",
        "gaze3d_x",
        "gaze3d_y",
        "gaze3d_z",
        "gaze2d_valid",
        "gaze3d_valid",
        "L_pupil_valid",
        "R_pupil_valid",
        "gap_sec",
        "gaze2d_gap_sec",
        "gaze3d_gap_sec",
        "L_pupil_gap_sec",
        "R_pupil_gap_sec",
    }
)

# --- Strict O11 Exploratory Event Allowlist ---
O11_EVENT_FEATURE_ALLOWLIST: tuple[str, ...] = (
    "fix_count",
    "fix_rate_hz",
    "fix_dur_mean_s",
    "fix_dur_max_s",
    "fix_frac",
    "sacc_count",
    "sacc_rate_hz",
    "microsacc_rate_hz",
) + G5_NAMES

O11_FORBIDDEN_FEATURES: frozenset[str] = frozenset(
    set(G1_NAMES)
    | set(G2_NAMES)
    | set(G6_NAMES)
    | {
        "fix_x_mean",
        "fix_y_mean",
        "sacc_peak_speed",
        "sacc_amp_mean",
        "sacc_dir_asym",
        "sacc_net_dx",
    }
)

# Predeclared pupil eligibility rule (not tuned on outer_test)
PREDECLARED_MIN_PUPIL_FRESH_FRAC: float = 0.50
PREDECLARED_FRESH_GAP_SEC: float = float(FRESH_GAP_SEC)


def verify_o10_contract() -> dict[str, Any]:
    """Assert internal consistency of O10 and O11 allowlists vs CAUSAL_GAZE_CHANNELS."""
    allowed_set = set(O10_ALLOWED_RAW_CHANNELS)
    causal_set = set(CAUSAL_GAZE_CHANNELS)
    if allowed_set & O10_FORBIDDEN_CHANNELS:
        raise AssertionError(f"O10 allowlist overlaps forbidden channels: {allowed_set & O10_FORBIDDEN_CHANNELS}")
    if (allowed_set | O10_FORBIDDEN_CHANNELS) != causal_set:
        raise AssertionError("O10 allowlist + forbidden set does not partition CAUSAL_GAZE_CHANNELS")

    o11_set = set(O11_EVENT_FEATURE_ALLOWLIST)
    if o11_set & O11_FORBIDDEN_FEATURES:
        raise AssertionError(f"O11 allowlist overlaps forbidden features: {o11_set & O11_FORBIDDEN_FEATURES}")
    unknown_o11 = o11_set - set(GAZE_FEATURE_NAMES)
    if unknown_o11:
        raise AssertionError(f"O11 allowlist contains unknown features: {unknown_o11}")

    return {
        "o10_allowed_raw_channels": list(O10_ALLOWED_RAW_CHANNELS),
        "o10_derived_channels": list(O10_DERIVED_CHANNELS),
        "o10_forbidden_channels": sorted(O10_FORBIDDEN_CHANNELS),
        "o10_input_dim": len(O10_DERIVED_CHANNELS),
        "o11_event_allowlist": list(O11_EVENT_FEATURE_ALLOWLIST),
        "o11_forbidden_features": sorted(O11_FORBIDDEN_FEATURES),
        "eligibility_rule": {
            "fresh_gap_sec": PREDECLARED_FRESH_GAP_SEC,
            "min_L_pupil_fresh_frac": PREDECLARED_MIN_PUPIL_FRESH_FRAC,
            "min_R_pupil_fresh_frac": PREDECLARED_MIN_PUPIL_FRESH_FRAC,
            "rule": "both_eyes_fresh_frac >= 0.50",
        },
        "normalization": "train_only_fresh_valid_zscore_zero_mean_imputed_after_scaling",
        "architecture_causality": (
            "Strict prefix-causal left-padded dilated 1D-TCN with per-timestep channel LayerNorm "
            "(no cross-time GroupNorm/BatchNorm) and t_end causal endpoint readout h[:, :, -1]."
        ),
    }


verify_o10_contract()


def compute_pupil_eligibility(
    seq_causal_w: np.ndarray,
    *,
    fresh_gap_sec: float = PREDECLARED_FRESH_GAP_SEC,
    min_fresh_frac: float = PREDECLARED_MIN_PUPIL_FRESH_FRAC,
) -> dict[str, np.ndarray]:
    """Compute separate `has_pupil` eligibility mask strictly from L/R pupil validity & freshness."""
    arr = np.asarray(seq_causal_w, dtype=np.float32)
    vl = arr[:, :, _CH_CAUSAL["L_pupil_valid"]] > 0.5
    vr = arr[:, :, _CH_CAUSAL["R_pupil_valid"]] > 0.5
    lp_gap = arr[:, :, _CH_CAUSAL["L_pupil_gap_sec"]]
    rp_gap = arr[:, :, _CH_CAUSAL["R_pupil_gap_sec"]]

    vl_fresh = vl & (lp_gap <= float(fresh_gap_sec))
    vr_fresh = vr & (rp_gap <= float(fresh_gap_sec))

    l_fresh_frac = np.mean(vl_fresh, axis=1).astype(np.float32)
    r_fresh_frac = np.mean(vr_fresh, axis=1).astype(np.float32)
    l_valid_frac = np.mean(vl, axis=1).astype(np.float32)
    r_valid_frac = np.mean(vr, axis=1).astype(np.float32)
    has_pupil = (l_fresh_frac >= float(min_fresh_frac)) & (r_fresh_frac >= float(min_fresh_frac))

    return {
        "has_pupil": has_pupil.astype(bool),
        "L_fresh_frac": l_fresh_frac,
        "R_fresh_frac": r_fresh_frac,
        "L_valid_frac": l_valid_frac,
        "R_valid_frac": r_valid_frac,
    }


def extract_o10_pupil_tensor(
    seq_causal_w: np.ndarray,
    *,
    fs: float = TARGET_FS,
    fresh_gap_sec: float = PREDECLARED_FRESH_GAP_SEC,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract strictly non-spatial 4-channel `(N, T, 4)` pupil tensor and freshness mask.

    Channels: `("L_pupil", "R_pupil", "dL_pupil_dt", "dR_pupil_dt")`.
    Derivatives are strictly causal backward differences `(p[t] - p[t-1]) * fs`
    masked to invalid wherever either `t` or `t-1` is not fresh.
    """
    arr = np.asarray(seq_causal_w, dtype=np.float32)
    n_win, t_len, n_ch = arr.shape
    if n_ch != len(CAUSAL_GAZE_CHANNELS):
        raise ValueError(f"Expected {len(CAUSAL_GAZE_CHANNELS)} causal channels, got {n_ch}")

    lp = arr[:, :, _CH_CAUSAL["L_pupil"]].astype(np.float32)
    rp = arr[:, :, _CH_CAUSAL["R_pupil"]].astype(np.float32)

    vl_fresh = (arr[:, :, _CH_CAUSAL["L_pupil_valid"]] > 0.5) & (
        arr[:, :, _CH_CAUSAL["L_pupil_gap_sec"]] <= float(fresh_gap_sec)
    )
    vr_fresh = (arr[:, :, _CH_CAUSAL["R_pupil_valid"]] > 0.5) & (
        arr[:, :, _CH_CAUSAL["R_pupil_gap_sec"]] <= float(fresh_gap_sec)
    )

    dlp = np.zeros((n_win, t_len), dtype=np.float32)
    drp = np.zeros((n_win, t_len), dtype=np.float32)
    dv_l = np.zeros((n_win, t_len), dtype=bool)
    dv_r = np.zeros((n_win, t_len), dtype=bool)
    if t_len >= 2:
        dlp[:, 1:] = (lp[:, 1:] - lp[:, :-1]) * float(fs)
        drp[:, 1:] = (rp[:, 1:] - rp[:, :-1]) * float(fs)
        dv_l[:, 1:] = vl_fresh[:, 1:] & vl_fresh[:, :-1]
        dv_r[:, 1:] = vr_fresh[:, 1:] & vr_fresh[:, :-1]

    x_raw = np.stack([lp, rp, dlp, drp], axis=-1).astype(np.float32)
    valid_mask = np.stack([vl_fresh, vr_fresh, dv_l, dv_r], axis=-1).astype(bool)
    x_raw[~valid_mask] = 0.0
    return x_raw, valid_mask


def compute_o10_norm_stats(
    x_train: np.ndarray,
    valid_train: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute train-split channel-wise `(mu, sd)` strictly on fresh valid samples."""
    n_ch = x_train.shape[2]
    mu = np.zeros((1, 1, n_ch), dtype=np.float32)
    sd = np.ones((1, 1, n_ch), dtype=np.float32)
    for c in range(n_ch):
        v = valid_train[:, :, c]
        if np.any(v):
            vals = x_train[:, :, c][v]
            m = float(np.mean(vals))
            s = float(np.std(vals))
            mu[0, 0, c] = m
            sd[0, 0, c] = s if s > 1e-6 else 1.0
    return mu, sd


def apply_o10_norm(
    x_raw: np.ndarray,
    valid_mask: np.ndarray,
    mu: np.ndarray,
    sd: np.ndarray,
) -> np.ndarray:
    """Apply train-only z-score and set invalid samples to `0.0` (train mean in z-space)."""
    out = ((x_raw - mu) / sd).astype(np.float32)
    out[~valid_mask] = 0.0
    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)


def select_o11_event_features(X_all: np.ndarray) -> tuple[np.ndarray, list[str]]:
    """Slice feature matrix `X_all` strictly to `O11_EVENT_FEATURE_ALLOWLIST`."""
    idx = [_FEAT_IDX[name] for name in O11_EVENT_FEATURE_ALLOWLIST]
    return np.asarray(X_all[:, idx], dtype=np.float32), list(O11_EVENT_FEATURE_ALLOWLIST)


def audit_pupil_missingness(
    *,
    elig: dict[str, np.ndarray],
    y_all: np.ndarray,
    subjects: np.ndarray,
    win_pos: np.ndarray,
    folds: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Audit `has_pupil` eligibility across subject, speaker, fold, trial position, and eye."""
    has_p = elig["has_pupil"]
    l_ff = elig["L_fresh_frac"]
    r_ff = elig["R_fresh_frac"]
    l_vf = elig["L_valid_frac"]
    r_vf = elig["R_valid_frac"]

    rows: list[dict[str, Any]] = []

    def _add_row(dim: str, key: str, m: np.ndarray) -> None:
        n_tot = int(np.sum(m))
        n_el = int(np.sum(has_p[m]))
        rows.append(
            {
                "dimension": dim,
                "key": key,
                "n_total": n_tot,
                "n_eligible": n_el,
                "n_ineligible": n_tot - n_el,
                "eligible_frac": float(n_el / max(n_tot, 1)),
                "L_fresh_mean": float(np.mean(l_ff[m])) if n_tot else 0.0,
                "R_fresh_mean": float(np.mean(r_ff[m])) if n_tot else 0.0,
                "L_valid_mean": float(np.mean(l_vf[m])) if n_tot else 0.0,
                "R_valid_mean": float(np.mean(r_vf[m])) if n_tot else 0.0,
            }
        )

    _add_row("overall", "all", np.ones(len(has_p), dtype=bool))
    for s in sorted(np.unique(subjects)):
        _add_row("subject", f"S{int(s):02d}", subjects == s)
    for k in sorted(np.unique(y_all)):
        _add_row("speaker_class", f"speaker_{int(k) + 1}", y_all == k)
    for wp in sorted(np.unique(win_pos)):
        _add_row("trial_position", f"win_{int(wp)}", win_pos == wp)

    for fi, f in enumerate(folds):
        fnum = int(f.get("fold", fi))
        for split_name in ("train_gidx", "inner_val_gidx", "calibration_gidx", "outer_test_gidx"):
            gidx = np.asarray(f.get(split_name, []), dtype=np.int64)
            m = np.zeros(len(has_p), dtype=bool)
            if len(gidx) > 0:
                m[gidx] = True
            _add_row(f"fold_{fnum}", split_name.replace("_gidx", ""), m)

    # Test whether missingness is associated with target speaker label
    uniq_y = sorted(np.unique(y_all))
    cont = np.array(
        [[int(np.sum((y_all == k) & has_p)), int(np.sum((y_all == k) & (~has_p)))] for k in uniq_y],
        dtype=np.int64,
    )
    if np.all(np.sum(cont, axis=1) > 0) and np.all(np.sum(cont, axis=0) > 0):
        chi2, p_assoc, _, _ = chi2_contingency(cont)
    else:
        chi2, p_assoc = 0.0, 1.0

    summary = {
        "n_windows_total": int(len(has_p)),
        "n_eligible": int(np.sum(has_p)),
        "n_ineligible": int(np.sum(~has_p)),
        "eligible_frac": float(np.mean(has_p)),
        "L_eye_any_fresh_frac": float(np.mean(l_ff > 0.0)),
        "R_eye_any_fresh_frac": float(np.mean(r_ff > 0.0)),
        "L_eye_mean_fresh_frac": float(np.mean(l_ff)),
        "R_eye_mean_fresh_frac": float(np.mean(r_ff)),
        "missingness_vs_speaker_chi2": float(chi2),
        "missingness_vs_speaker_p_value": float(p_assoc),
    }
    return rows, summary


class _PerTimestepLayerNorm(nn.Module):
    """Channel-wise LayerNorm applied independently at each timestep (no cross-time stats)."""

    def __init__(self, n_channels: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(n_channels, eps=eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, C, T) -> normalize over C at each t independently
        return self.norm(x.transpose(1, 2)).transpose(1, 2)


class _CausalDilatedBlock(nn.Module):
    """Left-padded causal residual block with per-timestep channel normalization."""

    def __init__(self, channels: int, dilation: int, dropout: float = 0.2) -> None:
        super().__init__()
        pad_left = 2 * int(dilation)
        self.pad = nn.ConstantPad1d((pad_left, 0), 0.0)
        self.conv = nn.Conv1d(channels, channels, kernel_size=3, dilation=int(dilation), padding=0)
        self.norm = _PerTimestepLayerNorm(channels)
        self.drop = nn.Dropout(dropout)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        y = self.conv(self.pad(h))
        y = F.gelu(self.norm(y))
        return h + self.drop(y)


class StrictNonSpatialPupilTCN(nn.Module):
    """Lightweight strictly causal 4-channel pupil TCN with endpoint readout.

    - Input `(B, T, 4)` (`L_pupil, R_pupil, dL_pupil_dt, dR_pupil_dt`).
    - Pointwise projection + left-padded causal dilated residual blocks.
    - Per-timestep channel normalization (zero cross-time statistics).
    - Endpoint classification from `h[:, :, -1]`, guaranteeing strict causal
      prefix invariance at every intermediate timestep and at `t_end = 10s`.
    """

    def __init__(
        self,
        in_channels: int = 4,
        hidden: int = 48,
        dilations: Sequence[int] = (1, 2, 4, 8),
        n_classes: int = 4,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.in_channels = int(in_channels)
        self.hidden = int(hidden)
        self.dilations = tuple(int(d) for d in dilations)
        self.proj = nn.Conv1d(self.in_channels, self.hidden, kernel_size=1)
        self.proj_norm = _PerTimestepLayerNorm(self.hidden)
        self.blocks = nn.ModuleList(
            [_CausalDilatedBlock(self.hidden, d, dropout=dropout) for d in self.dilations]
        )
        self.head = nn.Linear(self.hidden, int(n_classes))

    def forward_sequence(self, x: torch.Tensor) -> torch.Tensor:
        """Return per-timestep causal logits `(B, T, n_classes)`."""
        h = F.gelu(self.proj_norm(self.proj(x.transpose(1, 2))))
        for blk in self.blocks:
            h = blk(h)
        return self.head(h.transpose(1, 2))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return causal endpoint logits `(B, n_classes)` at `t = T - 1`."""
        h = F.gelu(self.proj_norm(self.proj(x.transpose(1, 2))))
        for blk in self.blocks:
            h = blk(h)
        return self.head(h[:, :, -1])
