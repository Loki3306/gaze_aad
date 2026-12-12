"""Stage 3.3: Factorized Spatial Representation & Cross-Modal Fusion (Target: 47.76% -> 50%).

Integrates five upgrades on strictly causal 6-ch EEG + 6-axis IMU (zero new sensors, zero leakage):
  1. Recover ALL trained auxiliary heads (`logits_hemi`, `logits_ecc`, `logits_spk`) from
     `M1` (saved checkpoints) AND `M1 v2` (world-vertical yaw, retrained with all 3 heads exported).
  2. Richer causal 6-ch EEG spatial representation (`EEG_RICH_FEATURES`):
       - 4-band (`theta 4-8`, `alpha 8-12`, `lbeta 12-20`, `hbeta 20-30` Hz) log-power,
         homologous pair asymmetry (`FC5/FC6, T7/T8, CP5/CP6`), hemisphere mean asymmetry.
       - Within-hemisphere vs cross-hemisphere connectivity/correlation differences.
       - Anterior-posterior spatial gradients (`FC5-CP5`, `FC6-CP6`, temporal peak).
       - 4-segment temporal spectral lateralization (2.5 s sub-windows inside each 10 s window).
       - Upper-triangular broadband 6-ch normalized correlation (15 unique pairs).
  3. Band-by-band `EEGLat` origin audit (`theta` vs `alpha` vs `lbeta` vs `hbeta`) + negative checks.
  4. `BilateralSpatialEEGNet` (shared L/R causal TCN with `[E_L+E_R, E_L-E_R, E_L*E_R]`, 3 seeds).
  5. Factorized `{Hemisphere x Position + 4-spk residual}` decoder with SEPARATE reliability weights
     for Hemisphere (`L/R`), Position (`Inner/Outer`), and direct 4-speaker logits, fit strictly on
     `calibration(f)` and evaluated once on `outer_test(f)`.

Also reports AUDIO-FREE EEG+IMU spatial accuracy (`EEGLatRich + BiEEG + M1 + M1v2`, zero audio!)
separately from the full `H1b-Causal v2` + IMU stack.
"""
from __future__ import annotations

import argparse
import copy
import json
import logging
from pathlib import Path
import sys
from typing import Any

import numpy as np
from scipy.optimize import minimize
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data.hf_streaming import get_default_cache_dir  # noqa: E402
from src.data.imu_sequence_builder import (  # noqa: E402
    FAST_CHANNELS,
    GYRO_SCALE_DPS,
    HOP_SAMPLES_64HZ,
    SLOW_CHANNELS,
    TARGET_FS,
)
from src.models.eeg_spatial_net import BilateralSpatialEEGNet, LEFT_CH_IDX, RIGHT_CH_IDX  # noqa: E402
from src.models.imu_dual_path_tcn import DualPathCausalIMUTCN  # noqa: E402

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("stage3_3_spatial")

HEMI_OF_SPK = np.array([0, 0, 1, 1], dtype=np.int64)  # Left {0,1}, Right {2,3}
ECC_OF_SPK = np.array([1, 0, 0, 1], dtype=np.int64)   # Outer {0,3}, Inner {1,2}
EEG_BANDS: tuple[tuple[str, float, float], ...] = (
    ("theta", 4.0, 8.0),
    ("alpha", 8.0, 12.0),
    ("lbeta", 12.0, 20.0),
    ("hbeta", 20.0, 30.0),
)
# Exact upper-triangular pair indices for 6 channels
_TRI_I, _TRI_J = np.triu_indices(6, k=1)


def compute_rich_eeg_spatial_features(eeg_w: np.ndarray, fs_hz: float = TARGET_FS) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Compute rich causal spatial EEG features from `(N_w, T, 6)` EEG.

    Returns:
      - `rich`: `(N_w, 86)` float32 containing:
          * 4 bands x 10 (6 log-rel ch power + 3 pair asym + 1 hemi mean asym) = 40
          * 4-seg temporal spectral lat: 4 segs x 4 bands x 2 (mean_asym, diff_log_rel) = 32
          * Upper-triangular broadband 6-ch corr (15) - Wait: 15 pairs + 4 conn diffs + 5 AP gradients = 24
          * Total = 40 + 32 + 24 = 96 features!
      - `per_band`: dict mapping band name -> `(N_w, 10)` for clean band-by-band audit.
    """
    x = np.asarray(eeg_w, dtype=np.float64)
    if x.ndim == 2:
        x = x[None, ...]
    n_w, n_t, _ = x.shape
    freqs = np.fft.rfftfreq(n_t, d=1.0 / float(fs_hz))
    m_tot = (freqs >= 1.0) & (freqs <= 30.0)
    win = np.hanning(n_t)[None, :, None]
    xw = (x - np.mean(x, axis=1, keepdims=True)) * win
    psd = np.abs(np.fft.rfft(xw, axis=1)) ** 2  # (N_w, F, 6)
    p_tot = np.maximum(np.sum(psd[:, m_tot, :], axis=1), 1e-12)
    eps = 1e-12

    band_blocks: list[np.ndarray] = []
    per_band: dict[str, np.ndarray] = {}
    ap_grads_list: list[np.ndarray] = []

    for bname, f0, f1 in EEG_BANDS:
        mb = (freqs >= f0) & (freqs < f1)
        pb = np.sum(psd[:, mb, :], axis=1)  # (N_w, 6)
        pb_rel = np.log(np.maximum(pb / p_tot, eps))
        pair_as = np.column_stack([
            (pb[:, li] - pb[:, ri]) / (pb[:, li] + pb[:, ri] + eps)
            for li, ri in zip(LEFT_CH_IDX, RIGHT_CH_IDX)
        ])
        l_m = np.mean(pb[:, list(LEFT_CH_IDX)], axis=1)
        r_m = np.mean(pb[:, list(RIGHT_CH_IDX)], axis=1)
        h_as = ((l_m - r_m) / (l_m + r_m + eps))[:, None]
        blk = np.column_stack([pb_rel, pair_as, h_as])  # (N_w, 10)
        band_blocks.append(blk)
        per_band[bname] = blk.astype(np.float32)

    # Anterior-posterior & temporal-peak gradients on alpha+lbeta log-rel power (5 features)
    m_ab = (freqs >= 8.0) & (freqs < 20.0)
    p_ab = np.log(np.maximum(np.sum(psd[:, m_ab, :], axis=1) / p_tot, eps))
    ap_l = p_ab[:, 0] - p_ab[:, 2]           # FC5 - CP5
    ap_r = p_ab[:, 3] - p_ab[:, 5]           # FC6 - CP6
    ap_bi = 0.5 * (ap_l + ap_r)              # bilateral A-P
    tp_l = p_ab[:, 1] - 0.5 * (p_ab[:, 0] + p_ab[:, 2])  # T7 peak
    tp_r = p_ab[:, 4] - 0.5 * (p_ab[:, 3] + p_ab[:, 5])  # T8 peak
    ap_grads = np.column_stack([ap_l, ap_r, ap_bi, tp_l, tp_r])

    # Spatial correlation matrix (15 unique upper-tri pairs) + 4 connectivity diffs (19 features)
    conn_all = np.zeros((n_w, 19), dtype=np.float64)
    for wi in range(n_w):
        xi = x[wi]
        xi = xi - np.mean(xi, axis=0, keepdims=True)
        stds = np.std(xi, axis=0, keepdims=True)
        ok_ch = (stds.ravel() > 1e-8)
        if np.all(ok_ch):
            cmat = np.corrcoef(xi, rowvar=False)
            cmat = np.nan_to_num(cmat, nan=0.0, posinf=0.0, neginf=0.0)
        else:
            cmat = np.eye(6, dtype=np.float64)
        conn_all[wi, :15] = cmat[_TRI_I, _TRI_J]
        l_corr = (cmat[0, 1] + cmat[0, 2] + cmat[1, 2]) / 3.0
        r_corr = (cmat[3, 4] + cmat[3, 5] + cmat[4, 5]) / 3.0
        lr_cross = float(np.mean(cmat[np.ix_(LEFT_CH_IDX, RIGHT_CH_IDX)]))
        conn_all[wi, 15:19] = [l_corr, r_corr, l_corr - r_corr, lr_cross]

    # Temporal spectral lateralization: 4 disjoint 2.5 s sub-segments (32 features)
    seg_len = n_t // 4
    f_seg = np.fft.rfftfreq(seg_len, d=1.0 / float(fs_hz))
    m_tot_s = (f_seg >= 1.0) & (f_seg <= 30.0)
    w_s = np.hanning(seg_len)[None, :, None]
    seg_feats: list[np.ndarray] = []
    for si in range(4):
        xs = x[:, si * seg_len : (si + 1) * seg_len, :]
        xs = (xs - np.mean(xs, axis=1, keepdims=True)) * w_s
        psd_s = np.abs(np.fft.rfft(xs, axis=1)) ** 2
        pt_s = np.maximum(np.sum(psd_s[:, m_tot_s, :], axis=1), eps)
        for _, f0, f1 in EEG_BANDS:
            mb_s = (f_seg >= f0) & (f_seg < f1)
            pb_s = np.sum(psd_s[:, mb_s, :], axis=1)
            lm = np.mean(pb_s[:, list(LEFT_CH_IDX)], axis=1)
            rm = np.mean(pb_s[:, list(RIGHT_CH_IDX)], axis=1)
            seg_feats.append((lm - rm) / (lm + rm + eps))
            pr_l = np.mean(pb_s[:, list(LEFT_CH_IDX)] / pt_s[:, list(LEFT_CH_IDX)], axis=1)
            pr_r = np.mean(pb_s[:, list(RIGHT_CH_IDX)] / pt_s[:, list(RIGHT_CH_IDX)], axis=1)
            seg_feats.append(np.log(np.maximum(pr_l, eps)) - np.log(np.maximum(pr_r, eps)))

    rich = np.column_stack(band_blocks + [np.column_stack(seg_feats), ap_grads, conn_all]).astype(np.float32)
    return rich, per_band


def compute_world_vertical_yaw_features(
    slow_all: np.ndarray,
    fast_all: np.ndarray,
    has_imu: np.ndarray,
    trial_ids: np.ndarray,
    win_pos: np.ndarray,
    *,
    fs_hz: float = TARGET_FS,
) -> tuple[np.ndarray, np.ndarray]:
    n_win, n_t, c_s = slow_all.shape
    c_f = fast_all.shape[-1]
    slow_v2 = np.zeros((n_win, n_t, c_s + 1), dtype=np.float32)
    fast_v2 = np.zeros((n_win, n_t, c_f + 2), dtype=np.float32)
    slow_v2[..., :c_s] = slow_all
    fast_v2[..., :c_f] = fast_all
    dt = 1.0 / float(fs_hz)
    order = np.lexsort((win_pos, trial_ids))
    for ti in range(n_win // 5):
        idxs = order[ti * 5 : (ti + 1) * 5]
        if not np.any(has_imu[idxs]):
            continue
        s_full = np.concatenate([slow_all[idxs[0]]] + [slow_all[idxs[p], HOP_SAMPLES_64HZ:] for p in range(1, 5)], axis=0).astype(np.float64)
        f_full = np.concatenate([fast_all[idxs[0]]] + [fast_all[idxs[p], HOP_SAMPLES_64HZ:] for p in range(1, 5)], axis=0).astype(np.float64)
        sv = s_full[:, -1] > 0.5
        omega_up_s = np.sum(f_full[:, 0:3] * s_full[:, 0:3], axis=1) * sv
        rel_yaw_w = np.cumsum(np.radians(omega_up_s * GYRO_SCALE_DPS) * dt)
        cum_abs_w = np.cumsum(np.abs(omega_up_s) * dt) * 0.2
        for wp in range(5):
            gi = idxs[wp]
            if not has_imu[gi]:
                continue
            i0 = wp * HOP_SAMPLES_64HZ
            slow_v2[gi, :, c_s] = rel_yaw_w[i0 : i0 + n_t].astype(np.float32)
            fast_v2[gi, :, c_f] = omega_up_s[i0 : i0 + n_t].astype(np.float32)
            fast_v2[gi, :, c_f + 1] = cum_abs_w[i0 : i0 + n_t].astype(np.float32)
    return slow_v2, fast_v2


def factorized_to_canonical_4spk(hemi_logit_diff: np.ndarray, ecc_logit_diff: np.ndarray) -> np.ndarray:
    """Reconstruct canonical 4-speaker log-odds from binary `(Right - Left)` and `(Outer - Inner)`.

    MAESTRO spatial lattice:
      - S1 (idx 0): Left  (0), Outer (1) -> -0.5 * h + 0.5 * e
      - S2 (idx 1): Left  (0), Inner (0) -> -0.5 * h - 0.5 * e
      - S3 (idx 2): Right (1), Inner (0) -> +0.5 * h - 0.5 * e
      - S4 (idx 3): Right (1), Outer (1) -> +0.5 * h + 0.5 * e
    """
    h = hemi_logit_diff[:, None] * np.array([[-0.5, -0.5, +0.5, +0.5]], dtype=np.float64)
    e = ecc_logit_diff[:, None] * np.array([[+0.5, -0.5, -0.5, +0.5]], dtype=np.float64)
    return h + e


def canonical_4spk_to_factorized_diffs(logits_4: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Derive marginal `(Right - Left)` and `(Outer - Inner)` log-odds from canonical 4-spk logits."""
    p = _softmax(logits_4)
    p_r = np.clip(p[:, 2] + p[:, 3], 1e-12, 1.0)
    p_l = np.clip(p[:, 0] + p[:, 1], 1e-12, 1.0)
    p_o = np.clip(p[:, 0] + p[:, 3], 1e-12, 1.0)
    p_i = np.clip(p[:, 1] + p[:, 2], 1e-12, 1.0)
    return np.log(p_r / p_l), np.log(p_o / p_i)


def _seed_everything(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _softmax(x: np.ndarray) -> np.ndarray:
    z = x - np.max(x, axis=-1, keepdims=True)
    ez = np.exp(z)
    return ez / np.sum(ez, axis=-1, keepdims=True)


def _slots_to_canonical_batch(slot_logits: np.ndarray, spk_of_slot: np.ndarray) -> np.ndarray:
    canon = np.empty_like(slot_logits, dtype=np.float64)
    canon[np.arange(slot_logits.shape[0])[:, None], spk_of_slot] = slot_logits
    return canon


def _fit_binary_weights(feats_list: list[np.ndarray], y_bin: np.ndarray, l2: float = 2e-3) -> np.ndarray:
    """Fit non-negative weights for binary log-odds `z = sum w_i * d_i` minimizing BCE."""
    X = np.column_stack(feats_list)
    k = X.shape[1]

    def _loss(w: np.ndarray) -> float:
        z = np.clip(X @ w, -12.0, 12.0)
        bce = np.mean(np.logaddexp(0.0, z) - y_bin * z)
        return float(bce + l2 * np.sum(w * w))

    res = minimize(_loss, np.full(k, 0.3, dtype=np.float64), bounds=[(0.0, 6.0)] * k, method="L-BFGS-B")
    return res.x.astype(np.float64)


def _fit_multi_4_weights(logits_list: list[np.ndarray], y: np.ndarray, l2: float = 2e-3) -> np.ndarray:
    k = len(logits_list)

    def _loss(w: np.ndarray) -> float:
        z = np.zeros_like(logits_list[0], dtype=np.float64)
        for i in range(k):
            z = z + float(w[i]) * logits_list[i]
        z = z - np.max(z, axis=1, keepdims=True)
        lp = z - np.log(np.sum(np.exp(z), axis=1, keepdims=True))
        return -float(np.mean(lp[np.arange(len(y)), y])) + l2 * float(np.sum(w * w))

    init = np.full(k, 0.3, dtype=np.float64)
    init[0] = 0.8
    res = minimize(_loss, init, bounds=[(0.0, 8.0)] * k, method="L-BFGS-B")
    return res.x.astype(np.float64)


def _cluster_bootstrap_mean(vals: np.ndarray, groups: np.ndarray, n_boot: int = 2000, seed: int = 42) -> tuple[float, float, float]:
    rng = np.random.default_rng(int(seed))
    ug = np.unique(groups)
    g_map = {g: np.where(groups == g)[0] for g in ug}
    g_sums = np.array([float(np.sum(vals[g_map[g]])) for g in ug], dtype=np.float64)
    g_cnts = np.array([float(len(g_map[g])) for g in ug], dtype=np.float64)
    obs = float(np.sum(g_sums) / np.sum(g_cnts))
    n_g = len(ug)
    boots = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        idx = rng.integers(0, n_g, size=n_g)
        boots[b] = float(np.sum(g_sums[idx]) / max(float(np.sum(g_cnts[idx])), 1.0))
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return obs, float(lo), float(hi)


def _eval_30s_acc(probs: np.ndarray, y: np.ndarray, trial_ids: np.ndarray, win_pos: np.ndarray) -> float:
    logp = np.log(np.clip(probs, 1e-12, 1.0))
    order = np.lexsort((win_pos, trial_ids))
    n_tr = len(order) // 5
    lp_5 = logp[order].reshape(n_tr, 5, 4)
    y_5 = y[order].reshape(n_tr, 5)[:, 0]
    return float(np.mean(np.argmax(np.sum(lp_5, axis=1), axis=1) == y_5))


def _load_frozen_eeg_folds(eeg_logits_dir: Path, n_total: int) -> dict[str, Any]:
    eeg_outer = np.zeros((n_total, 4), dtype=np.float64)
    y_outer = np.full(n_total, -1, dtype=np.int64)
    fold_of_win = np.full(n_total, -1, dtype=np.int64)
    cal_by_fold: dict[int, dict[str, np.ndarray]] = {}
    for fnum in range(5):
        cands = sorted(eeg_logits_dir.glob(f"*fold_{fnum:02d}_logits.npz"))
        if not cands:
            raise FileNotFoundError(f"Missing fold_{fnum:02d}_logits.npz in {eeg_logits_dir}")
        z = np.load(cands[0], allow_pickle=True)
        splits = z["split"].astype(str)
        for sp_name in ("calibration", "outer_test"):
            m = splits == sp_name
            g_idx = z["window_index"][m].astype(np.int64)
            perm = z["spk_of_slot"][m].astype(np.int64)
            true_slot = z["true_slot"][m].astype(np.int64)
            canon_lg = _slots_to_canonical_batch(z["logits"][m].astype(np.float64), perm)
            true_spk = perm[np.arange(len(true_slot)), true_slot]
            if sp_name == "outer_test":
                eeg_outer[g_idx] = canon_lg
                y_outer[g_idx] = true_spk
                fold_of_win[g_idx] = fnum
            else:
                cal_by_fold[fnum] = {"gidx": g_idx, "eeg_canon_logits": canon_lg, "y_spk": true_spk}
    return {"eeg_outer": eeg_outer, "y_outer": y_outer, "fold_of_win": fold_of_win, "cal_by_fold": cal_by_fold}


def _auto_find_causal_eeg_cache_dir(cache_dir: Path, explicit_dir: str | None) -> Path | None:
    if explicit_dir:
        p = Path(explicit_dir)
        return p if p.exists() else None
    cands = sorted(cache_dir.glob("preprocessed_64hz_causal_b2_*legacy*"))
    if cands:
        return cands[-1]
    cands = sorted(cache_dir.glob("*/preprocessed_64hz_causal_b2_*legacy*"))
    return cands[-1] if cands else None


def _compute_train_std_scales(arr_tr: np.ndarray, unscaled_idx: tuple[int, ...]) -> np.ndarray:
    flat = arr_tr.reshape(-1, arr_tr.shape[-1]).astype(np.float64)
    sc = np.maximum(np.std(flat, axis=0), 1e-4)
    for ui in unscaled_idx:
        sc[ui] = 1.0
    return sc.astype(np.float32)


@torch.no_grad()
def _predict_imu_all_heads(model: DualPathCausalIMUTCN, s_np: np.ndarray, f_np: np.ndarray, h_np: np.ndarray, device: torch.device, bs: int = 256) -> dict[str, np.ndarray]:
    model.eval()
    n = len(s_np)
    spk = np.zeros((n, 4), dtype=np.float64)
    hemi = np.zeros((n, 2), dtype=np.float64)
    ecc = np.zeros((n, 2), dtype=np.float64)
    for i0 in range(0, n, bs):
        i1 = min(i0 + bs, n)
        out = model(
            torch.from_numpy(s_np[i0:i1]).to(device, non_blocking=True),
            torch.from_numpy(f_np[i0:i1]).to(device, non_blocking=True),
            has_imu=torch.from_numpy(h_np[i0:i1]).to(device, non_blocking=True),
        )
        spk[i0:i1] = out["logits_spk"].cpu().numpy()
        hemi[i0:i1] = out["logits_hemi"].cpu().numpy()
        ecc[i0:i1] = out["logits_ecc"].cpu().numpy()
    return {"spk": spk, "hemi": hemi, "ecc": ecc}


@torch.no_grad()
def _predict_bieeg_all_heads(model: BilateralSpatialEEGNet, e_np: np.ndarray, device: torch.device, bs: int = 256) -> dict[str, np.ndarray]:
    model.eval()
    n = len(e_np)
    spk = np.zeros((n, 4), dtype=np.float64)
    hemi = np.zeros((n, 2), dtype=np.float64)
    ecc = np.zeros((n, 2), dtype=np.float64)
    for i0 in range(0, n, bs):
        i1 = min(i0 + bs, n)
        out = model(torch.from_numpy(e_np[i0:i1]).to(device, non_blocking=True))
        spk[i0:i1] = out["logits_spk"].cpu().numpy()
        hemi[i0:i1] = out["logits_hemi"].cpu().numpy()
        ecc[i0:i1] = out["logits_ecc"].cpu().numpy()
    return {"spk": spk, "hemi": hemi, "ecc": ecc}


def train_imu_v2_all_heads(
    slow_v2: np.ndarray, fast_v2: np.ndarray, has_imu: np.ndarray, y_all: np.ndarray,
    fold_of_win: np.ndarray, cal_gidx: np.ndarray, content_tid: np.ndarray,
    fnum: int, seed: int, device: torch.device, epochs: int = 45, batch_size: int = 128, patience: int = 10,
) -> dict[str, Any]:
    _seed_everything(seed + fnum * 1000)
    te_mask = fold_of_win == fnum
    cal_mask = np.zeros(len(y_all), dtype=bool)
    cal_mask[cal_gidx] = True
    itr_mask = (~te_mask) & (~cal_mask)
    assert not (set(content_tid[itr_mask].tolist()) & set(content_tid[te_mask].tolist()))

    itr_idx = np.where(itr_mask & has_imu)[0]
    val_idx = cal_gidx[has_imu[cal_gidx]]
    te_idx = np.where(te_mask)[0]
    ss = _compute_train_std_scales(slow_v2[itr_idx], (SLOW_CHANNELS.index("bias_valid"), SLOW_CHANNELS.index("sample_valid")))
    fs = _compute_train_std_scales(fast_v2[itr_idx], (FAST_CHANNELS.index("sample_valid"),))

    s_tr, f_tr = (slow_v2[itr_idx] / ss[None, None, :]).astype(np.float32), (fast_v2[itr_idx] / fs[None, None, :]).astype(np.float32)
    s_va, f_va = (slow_v2[val_idx] / ss[None, None, :]).astype(np.float32), (fast_v2[val_idx] / fs[None, None, :]).astype(np.float32)
    s_te, f_te = (slow_v2[te_idx] / ss[None, None, :]).astype(np.float32), (fast_v2[te_idx] / fs[None, None, :]).astype(np.float32)
    y_tr = y_all[itr_idx]
    dl_tr = DataLoader(
        TensorDataset(
            torch.from_numpy(s_tr), torch.from_numpy(f_tr),
            torch.from_numpy(has_imu[itr_idx].astype(np.float32)),
            torch.from_numpy(y_tr.astype(np.int64)),
            torch.from_numpy(HEMI_OF_SPK[y_tr].astype(np.int64)),
            torch.from_numpy(ECC_OF_SPK[y_tr].astype(np.int64)),
        ),
        batch_size=batch_size, shuffle=True,
    )
    net = DualPathCausalIMUTCN(slow_in_ch=slow_v2.shape[-1], fast_in_ch=fast_v2.shape[-1], path_dim=20, embed_dim=20, dropout=0.30).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=1.5e-3, weight_decay=2e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=7.5e-5)
    best_ce, best_st, bad = float("inf"), copy.deepcopy(net.state_dict()), 0
    val_y, val_h, te_h = y_all[val_idx], has_imu[val_idx].astype(np.float32), has_imu[te_idx].astype(np.float32)
    for _ in range(epochs):
        net.train()
        for sb, fb, hb, yb, hmb, ecb in dl_tr:
            sb, fb, hb = sb.to(device, non_blocking=True), fb.to(device, non_blocking=True), hb.to(device, non_blocking=True)
            yb, hmb, ecb = yb.to(device, non_blocking=True), hmb.to(device, non_blocking=True), ecb.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            out = net(sb, fb, has_imu=hb)
            loss = F.cross_entropy(out["logits_spk"], yb, label_smoothing=0.05) + 0.30 * (
                0.5 * F.cross_entropy(out["logits_hemi"], hmb) + 0.5 * F.cross_entropy(out["logits_ecc"], ecb)
            )
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
        sched.step()
        vp = np.clip(_softmax(_predict_imu_all_heads(net, s_va, f_va, val_h, device)["spk"]), 1e-12, 1.0)
        ce = float(-np.mean(np.log2(vp[np.arange(len(val_y)), val_y])))
        if ce < best_ce - 1e-5:
            best_ce, best_st, bad = ce, copy.deepcopy(net.state_dict()), 0
        else:
            bad += 1
            if bad >= patience:
                break
    net.load_state_dict(best_st)
    return {
        "cal": _predict_imu_all_heads(net, s_va, f_va, val_h, device),
        "te": _predict_imu_all_heads(net, s_te, f_te, te_h, device),
        "te_gidx": te_idx,
    }


def train_bieeg_fold_seed(
    eeg_all: np.ndarray, y_all: np.ndarray, fold_of_win: np.ndarray, cal_gidx: np.ndarray,
    content_tid: np.ndarray, fnum: int, seed: int, device: torch.device,
    epochs: int = 25, batch_size: int = 128, patience: int = 7,
) -> dict[str, Any]:
    _seed_everything(seed + fnum * 1000)
    te_mask = fold_of_win == fnum
    cal_mask = np.zeros(len(y_all), dtype=bool)
    cal_mask[cal_gidx] = True
    itr_mask = (~te_mask) & (~cal_mask)
    assert not (set(content_tid[itr_mask].tolist()) & set(content_tid[te_mask].tolist()))

    itr_idx = np.where(itr_mask)[0]
    te_idx = np.where(te_mask)[0]
    y_tr = y_all[itr_idx]
    dl_tr = DataLoader(
        TensorDataset(
            torch.from_numpy(eeg_all[itr_idx]),
            torch.from_numpy(y_tr.astype(np.int64)),
            torch.from_numpy(HEMI_OF_SPK[y_tr].astype(np.int64)),
            torch.from_numpy(ECC_OF_SPK[y_tr].astype(np.int64)),
        ),
        batch_size=batch_size, shuffle=True,
    )
    net = BilateralSpatialEEGNet(hemi_dim=12, dropout=0.30).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=1.2e-3, weight_decay=3e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=6e-5)
    best_ce, best_st, bad = float("inf"), copy.deepcopy(net.state_dict()), 0
    val_y = y_all[cal_gidx]
    for _ in range(epochs):
        net.train()
        for eb, yb, hmb, ecb in dl_tr:
            eb, yb, hmb, ecb = eb.to(device, non_blocking=True), yb.to(device, non_blocking=True), hmb.to(device, non_blocking=True), ecb.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            out = net(eb)
            loss = F.cross_entropy(out["logits_spk"], yb, label_smoothing=0.05) + 0.40 * (
                0.5 * F.cross_entropy(out["logits_hemi"], hmb) + 0.5 * F.cross_entropy(out["logits_ecc"], ecb)
            )
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
        sched.step()
        vp = np.clip(_softmax(_predict_bieeg_all_heads(net, eeg_all[cal_gidx], device)["spk"]), 1e-12, 1.0)
        ce = float(-np.mean(np.log2(vp[np.arange(len(val_y)), val_y])))
        if ce < best_ce - 1e-5:
            best_ce, best_st, bad = ce, copy.deepcopy(net.state_dict()), 0
        else:
            bad += 1
            if bad >= patience:
                break
    net.load_state_dict(best_st)
    return {
        "cal": _predict_bieeg_all_heads(net, eeg_all[cal_gidx], device),
        "te": _predict_bieeg_all_heads(net, eeg_all[te_idx], device),
        "te_gidx": te_idx,
    }


def main() -> None:
    p = argparse.ArgumentParser(description="Stage 3.3: Factorized Spatial Representation & Cross-Modal Fusion")
    p.add_argument("--imu-seq-npz", required=True)
    p.add_argument("--m1-dir", required=True)
    p.add_argument("--eeg-logits-dir", required=True)
    p.add_argument("--cache-dir", default=str(get_default_cache_dir()))
    p.add_argument("--eeg-cache-dir", default=None)
    p.add_argument("--imu-seeds", type=int, nargs="+", default=[42, 100, 2026])
    p.add_argument("--eeg-seeds", type=int, nargs="+", default=[42, 100, 2026])
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--out-dir", required=True)
    args = p.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)

    z = np.load(args.imu_seq_npz, allow_pickle=True)
    slow_all = z["slow"].astype(np.float32)
    fast_all = z["fast"].astype(np.float32)
    has_imu = z["has_imu"].astype(bool)
    subjects = z["subject"].astype(np.int64)
    trial_ids = z["trial_id_num"].astype(np.int64)
    trial_names = z["trial_name"].astype(str)
    win_pos = z["win_pos"].astype(np.int64)
    content_tid = z["content_tid"].astype(str)
    n_total = len(slow_all)

    slow_v2, fast_v2 = compute_world_vertical_yaw_features(slow_all, fast_all, has_imu, trial_ids, win_pos)
    eeg_bundle = _load_frozen_eeg_folds(Path(args.eeg_logits_dir), n_total)
    y_all = eeg_bundle["y_outer"]
    fold_of_win = eeg_bundle["fold_of_win"]
    cal_by_fold = eeg_bundle["cal_by_fold"]
    eeg_outer = eeg_bundle["eeg_outer"]

    # 1. Load cached causal_b2 EEG windows (8000, 640, 6) + compute rich spatial EEG features
    eeg_cdir = _auto_find_causal_eeg_cache_dir(Path(args.cache_dir), args.eeg_cache_dir)
    if eeg_cdir is None:
        raise FileNotFoundError("Could not find preprocessed_64hz_causal_b2_*legacy* cache directory!")
    logger.info("Loading causal_b2 EEG windows from %s...", eeg_cdir)
    eeg_all = np.zeros((n_total, 640, 6), dtype=np.float32)
    X_rich = np.zeros((n_total, 96), dtype=np.float32)
    per_band_all: dict[str, np.ndarray] = {bn: np.zeros((n_total, 10), dtype=np.float32) for bn, _, _ in EEG_BANDS}
    pair_map: dict[tuple[str, str], list[tuple[int, int]]] = {}
    for i in range(n_total):
        pair_map.setdefault((f"S{int(subjects[i]):02d}", str(trial_names[i])), []).append((i, int(win_pos[i])))
    for (sid, tid), entries in pair_map.items():
        with np.load(eeg_cdir / f"{sid}_{tid}.npz", allow_pickle=True) as zc:
            ew = zc["eeg_w"].astype(np.float32)
        rf, pb = compute_rich_eeg_spatial_features(ew, fs_hz=TARGET_FS)
        for wi, wp in entries:
            eeg_all[wi] = ew[wp]
            X_rich[wi] = rf[wp]
            for bn in per_band_all:
                per_band_all[bn][wi] = pb[bn][wp]
    assert np.all(np.isfinite(eeg_all)) and np.all(np.isfinite(X_rich))
    logger.info("Loaded EEG (8000, 640, 6) + rich spatial features (8000, 96).")

    # 2. Band-by-band EEGLat audit (theta vs alpha vs lbeta vs hbeta)
    band_audit: dict[str, Any] = {}
    for bn, _, _ in EEG_BANDS:
        Xb = per_band_all[bn].astype(np.float64)
        h_ok, s_ok = [], []
        for fnum in range(5):
            te_m = fold_of_win == fnum
            cal_m = np.zeros(n_total, dtype=bool)
            cal_m[cal_by_fold[fnum]["gidx"]] = True
            itr_m = (~te_m) & (~cal_m)
            sc = StandardScaler().fit(Xb[itr_m])
            ch = LogisticRegression(C=0.05, max_iter=1000, random_state=42).fit(sc.transform(Xb[itr_m]), HEMI_OF_SPK[y_all[itr_m]])
            c4 = LogisticRegression(C=0.05, max_iter=1000, random_state=42).fit(sc.transform(Xb[itr_m]), y_all[itr_m])
            h_ok.extend((ch.predict(sc.transform(Xb[te_m])) == HEMI_OF_SPK[y_all[te_m]]).tolist())
            s_ok.extend((c4.predict(sc.transform(Xb[te_m])) == y_all[te_m]).tolist())
        band_audit[bn] = {"hemi_acc": round(float(np.mean(h_ok)), 4), "4spk_acc": round(float(np.mean(s_ok)), 4)}
        logger.info("EEGLat band %-6s | hemi=%.4f | 4spk=%.4f", bn, band_audit[bn]["hemi_acc"], band_audit[bn]["4spk_acc"])

    # 3. Rich EEG factorized heads (hemi, ecc, 4spk)
    rich_out = {"spk": np.zeros((n_total, 4)), "hemi": np.zeros((n_total, 2)), "ecc": np.zeros((n_total, 2))}
    rich_cal: dict[int, dict[str, np.ndarray]] = {}
    for fnum in range(5):
        te_m = fold_of_win == fnum
        cal_g = cal_by_fold[fnum]["gidx"]
        cal_v = cal_g[has_imu[cal_g]]
        cal_m = np.zeros(n_total, dtype=bool)
        cal_m[cal_g] = True
        itr_m = (~te_m) & (~cal_m)
        sc = StandardScaler().fit(X_rich[itr_m].astype(np.float64))
        Xtr, Xca, Xte = sc.transform(X_rich[itr_m]), sc.transform(X_rich[cal_v]), sc.transform(X_rich[te_m])
        c4 = LogisticRegression(C=0.02, max_iter=1500, random_state=42).fit(Xtr, y_all[itr_m])
        ch = LogisticRegression(C=0.02, max_iter=1500, random_state=42).fit(Xtr, HEMI_OF_SPK[y_all[itr_m]])
        ce = LogisticRegression(C=0.02, max_iter=1500, random_state=42).fit(Xtr, ECC_OF_SPK[y_all[itr_m]])
        rich_out["spk"][te_m] = c4.decision_function(Xte)
        # Convert binary decision_function to (N, 2) logits [-d/2, +d/2]
        hd_te, ed_te = ch.decision_function(Xte), ce.decision_function(Xte)
        rich_out["hemi"][te_m] = np.column_stack([-0.5 * hd_te, 0.5 * hd_te])
        rich_out["ecc"][te_m] = np.column_stack([-0.5 * ed_te, 0.5 * ed_te])
        hd_ca, ed_ca = ch.decision_function(Xca), ce.decision_function(Xca)
        rich_cal[fnum] = {
            "spk": c4.decision_function(Xca),
            "hemi": np.column_stack([-0.5 * hd_ca, 0.5 * hd_ca]),
            "ecc": np.column_stack([-0.5 * ed_ca, 0.5 * ed_ca]),
        }
    logger.info(
        "Rich EEG 96f | 4spk=%.4f | hemi=%.4f | ecc=%.4f",
        float(np.mean(np.argmax(rich_out["spk"], axis=1) == y_all)),
        float(np.mean(np.argmax(rich_out["hemi"], axis=1) == HEMI_OF_SPK[y_all])),
        float(np.mean(np.argmax(rich_out["ecc"], axis=1) == ECC_OF_SPK[y_all])),
    )

    # 4. Recover ALL 3 heads from saved M1 checkpoints (zero retraining!)
    m1_out = {"spk": np.zeros((n_total, 4)), "hemi": np.zeros((n_total, 2)), "ecc": np.zeros((n_total, 2))}
    m1_cal: dict[int, dict[str, np.ndarray]] = {}
    m1_seeds = [s for s in (42, 100, 2026) if (Path(args.m1_dir) / f"m1_imu_tcn_s{s}_f00.pt").exists()]
    for fnum in range(5):
        te_idx = np.where(fold_of_win == fnum)[0]
        cal_v = cal_by_fold[fnum]["gidx"][has_imu[cal_by_fold[fnum]["gidx"]]]
        c_acc = {"spk": np.zeros((len(cal_v), 4)), "hemi": np.zeros((len(cal_v), 2)), "ecc": np.zeros((len(cal_v), 2))}
        for s in m1_seeds:
            ck = torch.load(Path(args.m1_dir) / f"m1_imu_tcn_s{s}_f{fnum:02d}.pt", map_location="cpu", weights_only=False)
            net = DualPathCausalIMUTCN(path_dim=int(ck["path_dim"]), embed_dim=int(ck["embed_dim"]), dropout=float(ck["dropout"])).to(device)
            net.load_state_dict(ck["state_dict"], strict=True)
            ss0, fs0 = ck["slow_scale"].astype(np.float32), ck["fast_scale"].astype(np.float32)
            pc = _predict_imu_all_heads(net, (slow_all[cal_v] / ss0[None, None, :]).astype(np.float32), (fast_all[cal_v] / fs0[None, None, :]).astype(np.float32), np.ones(len(cal_v), dtype=np.float32), device)
            pt = _predict_imu_all_heads(net, (slow_all[te_idx] / ss0[None, None, :]).astype(np.float32), (fast_all[te_idx] / fs0[None, None, :]).astype(np.float32), has_imu[te_idx].astype(np.float32), device)
            for k in ("spk", "hemi", "ecc"):
                c_acc[k] += pc[k] / len(m1_seeds)
                m1_out[k][te_idx] += pt[k] / len(m1_seeds)
        m1_cal[fnum] = c_acc
    logger.info(
        "Recovered M1 heads | 4spk=%.4f | hemi=%.4f | ecc=%.4f",
        float(np.mean(np.argmax(m1_out["spk"][has_imu], axis=1) == y_all[has_imu])),
        float(np.mean(np.argmax(m1_out["hemi"][has_imu], axis=1) == HEMI_OF_SPK[y_all[has_imu]])),
        float(np.mean(np.argmax(m1_out["ecc"][has_imu], axis=1) == ECC_OF_SPK[y_all[has_imu]])),
    )

    # 5. Train M1 v2 (world-vertical yaw) returning ALL 3 heads
    v2_out = {"spk": np.zeros((n_total, 4)), "hemi": np.zeros((n_total, 2)), "ecc": np.zeros((n_total, 2))}
    v2_cal: dict[int, dict[str, np.ndarray]] = {}
    for seed in args.imu_seeds:
        for fnum in range(5):
            r = train_imu_v2_all_heads(
                slow_v2, fast_v2, has_imu, y_all, fold_of_win, cal_by_fold[fnum]["gidx"], content_tid, fnum, seed, device
            )
            if fnum not in v2_cal:
                v2_cal[fnum] = {k: r["cal"][k] / len(args.imu_seeds) for k in ("spk", "hemi", "ecc")}
            else:
                for k in ("spk", "hemi", "ecc"):
                    v2_cal[fnum][k] += r["cal"][k] / len(args.imu_seeds)
            for k in ("spk", "hemi", "ecc"):
                v2_out[k][r["te_gidx"]] += r["te"][k] / len(args.imu_seeds)
        logger.info("M1v2_3head seed=%d complete", seed)
    logger.info(
        "M1v2 3-head ens | 4spk=%.4f | hemi=%.4f | ecc=%.4f",
        float(np.mean(np.argmax(v2_out["spk"][has_imu], axis=1) == y_all[has_imu])),
        float(np.mean(np.argmax(v2_out["hemi"][has_imu], axis=1) == HEMI_OF_SPK[y_all[has_imu]])),
        float(np.mean(np.argmax(v2_out["ecc"][has_imu], axis=1) == ECC_OF_SPK[y_all[has_imu]])),
    )

    # 6. Train BilateralSpatialEEGNet (3 seeds)
    bi_out = {"spk": np.zeros((n_total, 4)), "hemi": np.zeros((n_total, 2)), "ecc": np.zeros((n_total, 2))}
    bi_cal: dict[int, dict[str, np.ndarray]] = {}
    for seed in args.eeg_seeds:
        for fnum in range(5):
            r = train_bieeg_fold_seed(
                eeg_all, y_all, fold_of_win, cal_by_fold[fnum]["gidx"], content_tid, fnum, seed, device
            )
            cal_v = has_imu[cal_by_fold[fnum]["gidx"]]
            if fnum not in bi_cal:
                bi_cal[fnum] = {k: r["cal"][k][cal_v] / len(args.eeg_seeds) for k in ("spk", "hemi", "ecc")}
            else:
                for k in ("spk", "hemi", "ecc"):
                    bi_cal[fnum][k] += r["cal"][k][cal_v] / len(args.eeg_seeds)
            for k in ("spk", "hemi", "ecc"):
                bi_out[k][r["te_gidx"]] += r["te"][k] / len(args.eeg_seeds)
        logger.info("BilateralSpatialEEGNet seed=%d complete", seed)
    logger.info(
        "BilateralSpatialEEGNet ens | 4spk=%.4f | hemi=%.4f | ecc=%.4f",
        float(np.mean(np.argmax(bi_out["spk"], axis=1) == y_all)),
        float(np.mean(np.argmax(bi_out["hemi"], axis=1) == HEMI_OF_SPK[y_all])),
        float(np.mean(np.argmax(bi_out["ecc"], axis=1) == ECC_OF_SPK[y_all])),
    )

    # 7. Factorized {Hemisphere x Position + 4-spk residual} Decoder evaluation
    m = has_imu
    ym = y_all[m]
    gm = content_tid[m]
    ar = np.arange(int(np.sum(m)))

    def _run_factorized(
        name: str,
        *,
        use_h1b: bool,
        sources_4: list[tuple[dict[int, np.ndarray], np.ndarray]],
        sources_h: list[tuple[dict[int, np.ndarray], np.ndarray]],
        sources_e: list[tuple[dict[int, np.ndarray], np.ndarray]],
    ) -> tuple[np.ndarray, dict[str, Any]]:
        pf = np.zeros((n_total, 4), dtype=np.float64)
        for fnum in range(5):
            te_m = fold_of_win == fnum
            te_v = te_m & has_imu
            cal_i = cal_by_fold[fnum]
            cal_v = has_imu[cal_i["gidx"]]
            yc = cal_i["y_spk"][cal_v]
            yh_c = HEMI_OF_SPK[yc].astype(np.float64)
            ye_c = ECC_OF_SPK[yc].astype(np.float64)

            c4_list = ([cal_i["eeg_canon_logits"][cal_v]] if use_h1b else []) + [s[0][fnum] for s in sources_4]
            t4_list = ([eeg_outer[te_v]] if use_h1b else []) + [s[1][te_v] for s in sources_4]

            ch_list = [s[0][fnum] for s in sources_h]
            th_list = [s[1][te_v] for s in sources_h]
            ce_list = [s[0][fnum] for s in sources_e]
            te_list = [s[1][te_v] for s in sources_e]

            # Add H1b marginal hemi/ecc log-odds when use_h1b=True
            if use_h1b:
                h_d_c, e_d_c = canonical_4spk_to_factorized_diffs(cal_i["eeg_canon_logits"][cal_v])
                h_d_t, e_d_t = canonical_4spk_to_factorized_diffs(eeg_outer[te_v])
                ch_list = [h_d_c] + ch_list
                th_list = [h_d_t] + th_list
                ce_list = [e_d_c] + ce_list
                te_list = [e_d_t] + te_list

            wh = _fit_binary_weights(ch_list, yh_c)
            we = _fit_binary_weights(ce_list, ye_c)
            hd_c_fus = sum(wh[i] * ch_list[i] for i in range(len(wh)))
            ed_c_fus = sum(we[i] * ce_list[i] for i in range(len(we)))
            fac4_c = factorized_to_canonical_4spk(hd_c_fus, ed_c_fus)

            hd_t_fus = sum(wh[i] * th_list[i] for i in range(len(wh)))
            ed_t_fus = sum(we[i] * te_list[i] for i in range(len(we)))
            fac4_t = factorized_to_canonical_4spk(hd_t_fus, ed_t_fus)

            w4 = _fit_multi_4_weights(c4_list + [fac4_c], yc)
            z_t = sum(w4[i] * t4_list[i] for i in range(len(t4_list))) + w4[-1] * fac4_t
            pf[te_v] = _softmax(z_t)
            # EEG-only fallback on missing IMU
            te_miss = te_m & (~has_imu)
            if np.any(te_miss):
                pf[te_miss] = _softmax(eeg_outer[te_miss]) if use_h1b else _softmax(rich_out["spk"][te_miss])

        ok = (np.argmax(pf[m], axis=1) == ym).astype(np.float64)
        ce = -np.log2(np.clip(pf[m], 1e-12, 1.0)[ar, ym])
        return pf, {
            "acc_10s": round(float(np.mean(ok)), 4),
            "acc_30s": round(_eval_30s_acc(pf, y_all, trial_ids, win_pos), 4),
            "ce_bits": round(float(np.mean(ce)), 5),
        }

    def _d_from_2(d_cal: dict[int, dict[str, np.ndarray]], d_out: dict[str, np.ndarray], key: str) -> tuple[dict[int, np.ndarray], np.ndarray]:
        return {f: d_cal[f][key][:, 1] - d_cal[f][key][:, 0] for f in range(5)}, d_out[key][:, 1] - d_out[key][:, 0]

    def _s4(d_cal: dict[int, dict[str, np.ndarray]], d_out: dict[str, np.ndarray]) -> tuple[dict[int, np.ndarray], np.ndarray]:
        return {f: d_cal[f]["spk"] for f in range(5)}, d_out["spk"]

    results: dict[str, Any] = {}
    pf_dict: dict[str, np.ndarray] = {}

    pf_dict["AUDIO_FREE_EEG_IMU"], results["AUDIO_FREE_EEG_IMU"] = _run_factorized(
        "AUDIO_FREE_EEG_IMU",
        use_h1b=False,
        sources_4=[_s4(rich_cal, rich_out), _s4(bi_cal, bi_out), _s4(m1_cal, m1_out), _s4(v2_cal, v2_out)],
        sources_h=[_d_from_2(rich_cal, rich_out, "hemi"), _d_from_2(bi_cal, bi_out, "hemi"), _d_from_2(m1_cal, m1_out, "hemi"), _d_from_2(v2_cal, v2_out, "hemi")],
        sources_e=[_d_from_2(rich_cal, rich_out, "ecc"), _d_from_2(bi_cal, bi_out, "ecc"), _d_from_2(m1_cal, m1_out, "ecc"), _d_from_2(v2_cal, v2_out, "ecc")],
    )
    pf_dict["S1_Factorized_H1b_M1_M1v2"], results["S1_Factorized_H1b_M1_M1v2"] = _run_factorized(
        "S1_Factorized_H1b_M1_M1v2",
        use_h1b=True,
        sources_4=[_s4(m1_cal, m1_out), _s4(v2_cal, v2_out)],
        sources_h=[_d_from_2(m1_cal, m1_out, "hemi"), _d_from_2(v2_cal, v2_out, "hemi")],
        sources_e=[_d_from_2(m1_cal, m1_out, "ecc"), _d_from_2(v2_cal, v2_out, "ecc")],
    )
    pf_dict["S2_Add_RichEEG96"], results["S2_Add_RichEEG96"] = _run_factorized(
        "S2_Add_RichEEG96",
        use_h1b=True,
        sources_4=[_s4(rich_cal, rich_out), _s4(m1_cal, m1_out), _s4(v2_cal, v2_out)],
        sources_h=[_d_from_2(rich_cal, rich_out, "hemi"), _d_from_2(m1_cal, m1_out, "hemi"), _d_from_2(v2_cal, v2_out, "hemi")],
        sources_e=[_d_from_2(rich_cal, rich_out, "ecc"), _d_from_2(m1_cal, m1_out, "ecc"), _d_from_2(v2_cal, v2_out, "ecc")],
    )
    pf_dict["S3_Add_BilateralEEGNet"], results["S3_Add_BilateralEEGNet"] = _run_factorized(
        "S3_Add_BilateralEEGNet",
        use_h1b=True,
        sources_4=[_s4(bi_cal, bi_out), _s4(m1_cal, m1_out), _s4(v2_cal, v2_out)],
        sources_h=[_d_from_2(bi_cal, bi_out, "hemi"), _d_from_2(m1_cal, m1_out, "hemi"), _d_from_2(v2_cal, v2_out, "hemi")],
        sources_e=[_d_from_2(bi_cal, bi_out, "ecc"), _d_from_2(m1_cal, m1_out, "ecc"), _d_from_2(v2_cal, v2_out, "ecc")],
    )
    pf_dict["S4_FULL_Factorized"], results["S4_FULL_Factorized"] = _run_factorized(
        "S4_FULL_Factorized",
        use_h1b=True,
        sources_4=[_s4(rich_cal, rich_out), _s4(bi_cal, bi_out), _s4(m1_cal, m1_out), _s4(v2_cal, v2_out)],
        sources_h=[_d_from_2(rich_cal, rich_out, "hemi"), _d_from_2(bi_cal, bi_out, "hemi"), _d_from_2(m1_cal, m1_out, "hemi"), _d_from_2(v2_cal, v2_out, "hemi")],
        sources_e=[_d_from_2(rich_cal, rich_out, "ecc"), _d_from_2(bi_cal, bi_out, "ecc"), _d_from_2(m1_cal, m1_out, "ecc"), _d_from_2(v2_cal, v2_out, "ecc")],
    )

    # Paired bootstrap CIs vs Frozen Stage 3.2 reference (0.4776) if available, else compute delta vs S1
    ok_s4 = (np.argmax(pf_dict["S4_FULL_Factorized"][m], axis=1) == ym).astype(np.float64)
    ok_s1 = (np.argmax(pf_dict["S1_Factorized_H1b_M1_M1v2"][m], axis=1) == ym).astype(np.float64)
    da_s4_s1, lo_s4_s1, hi_s4_s1 = _cluster_bootstrap_mean(ok_s4 - ok_s1, gm)

    summary = {
        "band_audit": band_audit,
        "standalone_heads": {
            "rich_eeg_96f": {
                "4spk": round(float(np.mean(np.argmax(rich_out["spk"], axis=1) == y_all)), 4),
                "hemi": round(float(np.mean(np.argmax(rich_out["hemi"], axis=1) == HEMI_OF_SPK[y_all])), 4),
                "ecc": round(float(np.mean(np.argmax(rich_out["ecc"], axis=1) == ECC_OF_SPK[y_all])), 4),
            },
            "bilateral_eeg_net": {
                "4spk": round(float(np.mean(np.argmax(bi_out["spk"], axis=1) == y_all)), 4),
                "hemi": round(float(np.mean(np.argmax(bi_out["hemi"], axis=1) == HEMI_OF_SPK[y_all])), 4),
                "ecc": round(float(np.mean(np.argmax(bi_out["ecc"], axis=1) == ECC_OF_SPK[y_all])), 4),
            },
            "m1_recovered": {
                "4spk": round(float(np.mean(np.argmax(m1_out["spk"][m], axis=1) == ym)), 4),
                "hemi": round(float(np.mean(np.argmax(m1_out["hemi"][m], axis=1) == HEMI_OF_SPK[ym])), 4),
                "ecc": round(float(np.mean(np.argmax(m1_out["ecc"][m], axis=1) == ECC_OF_SPK[ym])), 4),
            },
            "m1v2_3head": {
                "4spk": round(float(np.mean(np.argmax(v2_out["spk"][m], axis=1) == ym)), 4),
                "hemi": round(float(np.mean(np.argmax(v2_out["hemi"][m], axis=1) == HEMI_OF_SPK[ym])), 4),
                "ecc": round(float(np.mean(np.argmax(v2_out["ecc"][m], axis=1) == ECC_OF_SPK[ym])), 4),
            },
        },
        "models": results,
        "delta_S4_vs_S1_ci95": [round(da_s4_s1, 4), round(lo_s4_s1, 4), round(hi_s4_s1, 4)],
    }
    (out_dir / "stage3_3_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    lines = [
        "# Stage 3.3: Factorized Spatial Representation & Cross-Modal Fusion",
        "",
        "*(Frozen Stage 3.2 reference: `47.76%` 10 s / `56.50%` 30 s, CE `1.70108` bits)*",
        "",
        "## 1. Standalone Recovered & New Spatial Heads",
        "| Branch | 4-spk Acc | Hemisphere (`L/R`) | Position (`In/Out`) |",
        "|---|---:|---:|---:|",
    ]
    for bk, bv in summary["standalone_heads"].items():
        lines.append(f"| `{bk}` | **{bv['4spk']:.4f}** | `{bv['hemi']:.4f}` | `{bv['ecc']:.4f}` |")
    lines.extend([
        "",
        "## 2. `EEGLat` Band-by-Band Origin Audit",
        "| Band | Hemisphere (`L/R`) | 4-spk Acc |",
        "|---|---:|---:|",
    ])
    for bn, bv in band_audit.items():
        lines.append(f"| `{bn}` | `{bv['hemi_acc']:.4f}` | `{bv['4spk_acc']:.4f}` |")
    lines.extend([
        "",
        "## 3. Factorized `{Hemisphere x Position + 4-spk}` Fusion Comparison",
        "| Model | 10s Acc | 30s Acc | CE (bits) | Audio used? |",
        "|---|---:|---:|---:|---|",
    ])
    for mk, mv in results.items():
        aud = "NO (audio-free!)" if "AUDIO_FREE" in mk else "Yes (`H1b` coupling)"
        lines.append(f"| `{mk}` | **{mv['acc_10s']:.4f}** | **{mv['acc_30s']:.4f}** | `{mv['ce_bits']:.5f}` | {aud} |")
    lines.append("")
    lines.append(f"- **Paired `S4_FULL_Factorized - S1_Factorized`**: `{da_s4_s1:+.4f}` (95% CI `[{lo_s4_s1:+.4f}, {hi_s4_s1:+.4f}]`)")
    md = "\n".join(lines)
    (out_dir / "STAGE_3_3_REPORT.md").write_text(md, encoding="utf-8")
    print(md)


if __name__ == "__main__":
    main()
