"""Stage 3.2: Strictly Causal Real-Time Accuracy Upgrades (Same 6-ch EEG + 6-axis IMU).

Two physics/neuroscience-grounded upgrades with zero new sensors and zero leakage:

1. Gravity-aligned tilt-compensated world-vertical yaw (`omega_up`) + `M1 v2` (5 seeds):
   - Projects bias-corrected 3-axis gyro onto the causal unit gravity vector:
       `omega_up(t) = g_corr(t) . u_grav(t)`
     Eliminates pitch/roll cross-axis leakage (mean head pitch is -9.5 deg, p01 = -41.4 deg).
   - Integrates `rel_yaw_world_rad` continuously across the full 30 s trial (never reset
     at overlapping window boundaries) and appends `omega_up_s` and `cum_abs_omega_up_s`
     to `DualPathCausalIMUTCN` (`slow=9 ch`, `fast=12 ch`, `path_dim=20`, 5 seeds).

2. Causal 6-ch EEG spectral lateralization (`FC5/T7/CP5` vs `FC6/T8/CP6`):
   - Computes Hann-windowed `theta (4-8)`, `alpha (8-12)`, `low_beta (12-20)`, `high_beta (20-30)`
     Hz hemispheric power asymmetry `(L - R) / (L + R)` and relative log-power directly from
     the cached `causal_b2` 64 Hz EEG windows (strictly causal per 10 s window).
   - Evaluates standalone Hemisphere (`L/R`) accuracy and whether it adds calibrated log-loss
     gain on top of `H1b-Causal v2` (`60.51%` hemisphere baseline).

All parameters, scalers, and multi-branch fusion weights are fit strictly inside each fold's
`inner_tr (64) -> calibration (16) -> outer_test (20)` partition, with paired 95% content-cluster
CIs against BOTH `M0` (`H1b-Causal v2`, `40.25%`) and `M1 + Static Cal` (`45.54%` / `56.56%`).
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
from src.models.imu_dual_path_tcn import DualPathCausalIMUTCN  # noqa: E402

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("stage3_2_upgrades")

HEMI_OF_SPK = np.array([0, 0, 1, 1], dtype=np.int64)  # Left {0,1}, Right {2,3}
ECC_OF_SPK = np.array([1, 0, 0, 1], dtype=np.int64)   # Outer {0,3}, Inner {1,2}
EEG_BANDS: tuple[tuple[str, float, float], ...] = (
    ("theta", 4.0, 8.0),
    ("alpha", 8.0, 12.0),
    ("lbeta", 12.0, 20.0),
    ("hbeta", 20.0, 30.0),
)
# Exact FROZEN_H1B_CHANNELS order: ("FC5", "T7", "CP5", "FC6", "T8", "CP6")
LEFT_CH_IDX = (0, 1, 2)
RIGHT_CH_IDX = (3, 4, 5)


def compute_world_vertical_yaw_features(
    slow_all: np.ndarray,
    fast_all: np.ndarray,
    has_imu: np.ndarray,
    trial_ids: np.ndarray,
    win_pos: np.ndarray,
    *,
    fs_hz: float = TARGET_FS,
) -> tuple[np.ndarray, np.ndarray]:
    """Augment `(slow, fast)` causally with gravity-aligned world-vertical yaw features.

    Continuous integration runs over each full 30 s trial (never reset at overlapping window
    boundaries):
      - `slow_v2` (`9` ch): appends `rel_yaw_world_rad`
      - `fast_v2` (`12` ch): appends `omega_up_s` and `cum_abs_omega_up_s`
    """
    n_win, n_t, c_s = slow_all.shape
    c_f = fast_all.shape[-1]
    slow_v2 = np.zeros((n_win, n_t, c_s + 1), dtype=np.float32)
    fast_v2 = np.zeros((n_win, n_t, c_f + 2), dtype=np.float32)
    slow_v2[..., :c_s] = slow_all
    fast_v2[..., :c_f] = fast_all

    dt = 1.0 / float(fs_hz)
    # Reconstruct continuous 1920-sample trial streams without resetting at window boundaries
    order = np.lexsort((win_pos, trial_ids))
    n_trials = n_win // 5
    for ti in range(n_trials):
        idxs = order[ti * 5 : (ti + 1) * 5]
        if not np.any(has_imu[idxs]):
            continue
        # Stitch unique segments: pos0 [0:640], pos1 [320:640], pos2 [320:640], pos3 [320:640], pos4 [320:640]
        s_segs = [slow_all[idxs[0]]] + [slow_all[idxs[p], HOP_SAMPLES_64HZ:] for p in range(1, 5)]
        f_segs = [fast_all[idxs[0]]] + [fast_all[idxs[p], HOP_SAMPLES_64HZ:] for p in range(1, 5)]
        s_full = np.concatenate(s_segs, axis=0).astype(np.float64)  # (1920, 8)
        f_full = np.concatenate(f_segs, axis=0).astype(np.float64)  # (1920, 10)

        u_grav = s_full[:, 0:3]  # unit gravity vector (grav_x, grav_y, grav_z)
        g_corr_s = f_full[:, 0:3]  # scaled bias-corrected gyro (gx/30, gy/30, gz/30)
        sv = s_full[:, -1] > 0.5  # sample_valid mask

        # World-vertical angular rate: dot product of gyro with unit gravity vector
        omega_up_s = np.sum(g_corr_s * u_grav, axis=1) * sv
        omega_up_rad = np.radians(omega_up_s * GYRO_SCALE_DPS)
        rel_yaw_world_rad = np.cumsum(omega_up_rad * dt)
        cum_abs_omega_up_s = np.cumsum(np.abs(omega_up_s) * dt) * 0.2  # O(1) excursion scale

        for wp in range(5):
            gi = idxs[wp]
            if not has_imu[gi]:
                continue
            i0 = wp * HOP_SAMPLES_64HZ
            i1 = i0 + n_t
            slow_v2[gi, :, c_s] = rel_yaw_world_rad[i0:i1].astype(np.float32)
            fast_v2[gi, :, c_f] = omega_up_s[i0:i1].astype(np.float32)
            fast_v2[gi, :, c_f + 1] = cum_abs_omega_up_s[i0:i1].astype(np.float32)

    return slow_v2, fast_v2


def compute_eeg_spectral_lat_features(eeg_w: np.ndarray, fs_hz: float = TARGET_FS) -> np.ndarray:
    """Compute 24 causal hemispheric spectral lateralization features from `(N_w, T, 6)` EEG.

    Channel order: `("FC5", "T7", "CP5", "FC6", "T8", "CP6")`.
    Per band (4 bands: theta, alpha, lbeta, hbeta):
      - 3 homologous pair asymmetries: `(L_i - R_i) / (L_i + R_i + eps)`
      - 1 hemisphere mean asymmetry
      - 2 log-relative band powers (L mean, R mean)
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
    p_tot = np.maximum(np.sum(psd[:, m_tot, :], axis=1), 1e-12)  # (N_w, 6)

    cols: list[np.ndarray] = []
    eps = 1e-12
    for _, f0, f1 in EEG_BANDS:
        mb = (freqs >= f0) & (freqs < f1)
        pb = np.sum(psd[:, mb, :], axis=1)  # (N_w, 6)
        pb_rel = pb / p_tot
        for li, ri in zip(LEFT_CH_IDX, RIGHT_CH_IDX):
            li_val = (pb[:, li] - pb[:, ri]) / (pb[:, li] + pb[:, ri] + eps)
            cols.append(li_val)
        l_mean = np.mean(pb[:, list(LEFT_CH_IDX)], axis=1)
        r_mean = np.mean(pb[:, list(RIGHT_CH_IDX)], axis=1)
        cols.append((l_mean - r_mean) / (l_mean + r_mean + eps))
        cols.append(np.log(np.maximum(np.mean(pb_rel[:, list(LEFT_CH_IDX)], axis=1), eps)))
        cols.append(np.log(np.maximum(np.mean(pb_rel[:, list(RIGHT_CH_IDX)], axis=1), eps)))
    return np.column_stack(cols).astype(np.float32)


def _auto_find_causal_eeg_cache_dir(cache_dir: Path, explicit_dir: str | None) -> Path | None:
    if explicit_dir:
        p = Path(explicit_dir)
        return p if p.exists() else None
    cands = sorted(cache_dir.glob("preprocessed_64hz_causal_b2_*legacy*"))
    if cands:
        return cands[-1]
    cands = sorted(cache_dir.glob("*/preprocessed_64hz_causal_b2_*legacy*"))
    if cands:
        return cands[-1]
    return None


def _extract_eeg_lat_features(
    subjects: np.ndarray,
    trial_names: np.ndarray,
    win_pos: np.ndarray,
    eeg_cache_dir: Path | None,
    out_dir: Path,
) -> tuple[np.ndarray, np.ndarray]:
    n = len(subjects)
    cache_p = out_dir / "eeg_spectral_lat_24f.npz"
    if cache_p.exists():
        z = np.load(cache_p, allow_pickle=True)
        return z["X"].astype(np.float64), z["valid"].astype(bool)

    X = np.zeros((n, 24), dtype=np.float32)
    valid = np.zeros(n, dtype=bool)
    if eeg_cache_dir is None or not eeg_cache_dir.exists():
        logger.warning("Causal EEG cache dir not found; skipping EEG spectral lateralization.")
        return X.astype(np.float64), valid

    pair_map: dict[tuple[str, str], list[tuple[int, int]]] = {}
    for i in range(n):
        pair_map.setdefault((f"S{int(subjects[i]):02d}", str(trial_names[i])), []).append((i, int(win_pos[i])))

    for (sid, tid), entries in pair_map.items():
        fp = eeg_cache_dir / f"{sid}_{tid}.npz"
        if not fp.exists():
            continue
        with np.load(fp, allow_pickle=True) as z:
            if "eeg_w" not in z:
                continue
            feats = compute_eeg_spectral_lat_features(z["eeg_w"], fs_hz=TARGET_FS)
        for wi, wp in entries:
            if 0 <= wp < len(feats) and np.all(np.isfinite(feats[wp])):
                X[wi] = feats[wp]
                valid[wi] = True

    if np.any(valid):
        np.savez_compressed(cache_p, X=X, valid=valid)
    logger.info("Extracted EEG spectral lateralization features: %d/%d valid windows", int(valid.sum()), n)
    return X.astype(np.float64), valid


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
    n = slot_logits.shape[0]
    canon = np.empty_like(slot_logits, dtype=np.float64)
    canon[np.arange(n)[:, None], spk_of_slot] = slot_logits
    return canon


def _fit_temperature_1d(logits: np.ndarray, y: np.ndarray) -> float:
    def _nll(u: np.ndarray) -> float:
        tau = float(np.exp(np.clip(u[0], -5.0, 5.0)))
        z = tau * logits
        z = z - np.max(z, axis=1, keepdims=True)
        lp = z - np.log(np.sum(np.exp(z), axis=1, keepdims=True))
        return -float(np.mean(lp[np.arange(len(y)), y]))

    res = minimize(_nll, np.array([0.0], dtype=np.float64), method="L-BFGS-B")
    return float(np.exp(np.clip(res.x[0], -5.0, 5.0)))


def _fit_multi_weights(logits_list: list[np.ndarray], y: np.ndarray, l2: float = 1e-3) -> np.ndarray:
    k = len(logits_list)

    def _nll(w: np.ndarray) -> float:
        z = np.zeros_like(logits_list[0], dtype=np.float64)
        for i in range(k):
            z = z + float(w[i]) * logits_list[i]
        z = z - np.max(z, axis=1, keepdims=True)
        lp = z - np.log(np.sum(np.exp(z), axis=1, keepdims=True))
        return -float(np.mean(lp[np.arange(len(y)), y])) + l2 * float(np.sum(w * w))

    init = np.full(k, 0.5, dtype=np.float64)
    init[0] = 1.0
    res = minimize(_nll, init, bounds=[(0.0, 10.0)] * k, method="L-BFGS-B")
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


def _compute_train_std_scales(arr_tr: np.ndarray, unscaled_idx: tuple[int, ...]) -> np.ndarray:
    flat = arr_tr.reshape(-1, arr_tr.shape[-1]).astype(np.float64)
    sc = np.maximum(np.std(flat, axis=0), 1e-4)
    for ui in unscaled_idx:
        sc[ui] = 1.0
    return sc.astype(np.float32)


@torch.no_grad()
def _predict_m1v2(model: nn.Module, s_np: np.ndarray, f_np: np.ndarray, h_np: np.ndarray, device: torch.device, bs: int = 256) -> np.ndarray:
    model.eval()
    n = len(s_np)
    out = np.zeros((n, 4), dtype=np.float64)
    for i0 in range(0, n, bs):
        i1 = min(i0 + bs, n)
        out[i0:i1] = model(
            torch.from_numpy(s_np[i0:i1]).to(device, non_blocking=True),
            torch.from_numpy(f_np[i0:i1]).to(device, non_blocking=True),
            has_imu=torch.from_numpy(h_np[i0:i1]).to(device, non_blocking=True),
        )["logits_spk"].detach().cpu().numpy().astype(np.float64)
    return out


def train_m1v2_fold_seed(
    *,
    slow_v2: np.ndarray,
    fast_v2: np.ndarray,
    has_imu: np.ndarray,
    y_all: np.ndarray,
    fold_of_win: np.ndarray,
    cal_gidx: np.ndarray,
    content_tid: np.ndarray,
    fnum: int,
    seed: int,
    device: torch.device,
    path_dim: int = 20,
    embed_dim: int = 20,
    epochs: int = 45,
    batch_size: int = 128,
    lr: float = 1.5e-3,
    weight_decay: float = 2e-2,
    dropout: float = 0.30,
    patience: int = 10,
) -> dict[str, Any]:
    _seed_everything(seed + fnum * 1000)
    te_mask = fold_of_win == fnum
    cal_mask = np.zeros(len(y_all), dtype=bool)
    cal_mask[cal_gidx] = True
    itr_mask = (~te_mask) & (~cal_mask)
    assert not (set(content_tid[itr_mask].tolist()) & set(content_tid[te_mask].tolist()))
    assert not (set(content_tid[cal_mask].tolist()) & set(content_tid[te_mask].tolist()))

    itr_idx = np.where(itr_mask & has_imu)[0]
    val_idx = cal_gidx[has_imu[cal_gidx]]
    te_idx = np.where(te_mask)[0]

    slow_unscaled = (SLOW_CHANNELS.index("bias_valid"), SLOW_CHANNELS.index("sample_valid"))
    fast_unscaled = (FAST_CHANNELS.index("sample_valid"),)
    ss = _compute_train_std_scales(slow_v2[itr_idx], slow_unscaled)
    fs = _compute_train_std_scales(fast_v2[itr_idx], fast_unscaled)

    s_tr, f_tr = (slow_v2[itr_idx] / ss[None, None, :]).astype(np.float32), (fast_v2[itr_idx] / fs[None, None, :]).astype(np.float32)
    s_va, f_va = (slow_v2[val_idx] / ss[None, None, :]).astype(np.float32), (fast_v2[val_idx] / fs[None, None, :]).astype(np.float32)
    s_te, f_te = (slow_v2[te_idx] / ss[None, None, :]).astype(np.float32), (fast_v2[te_idx] / fs[None, None, :]).astype(np.float32)

    y_tr = y_all[itr_idx]
    dl_tr = DataLoader(
        TensorDataset(
            torch.from_numpy(s_tr),
            torch.from_numpy(f_tr),
            torch.from_numpy(has_imu[itr_idx].astype(np.float32)),
            torch.from_numpy(y_tr.astype(np.int64)),
            torch.from_numpy(HEMI_OF_SPK[y_tr].astype(np.int64)),
            torch.from_numpy(ECC_OF_SPK[y_tr].astype(np.int64)),
        ),
        batch_size=batch_size,
        shuffle=True,
    )
    model = DualPathCausalIMUTCN(
        slow_in_ch=slow_v2.shape[-1],
        fast_in_ch=fast_v2.shape[-1],
        path_dim=path_dim,
        embed_dim=embed_dim,
        dropout=dropout,
    ).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.05)

    best_ce, best_state, bad = float("inf"), copy.deepcopy(model.state_dict()), 0
    val_y = y_all[val_idx]
    val_h = has_imu[val_idx].astype(np.float32)
    te_h = has_imu[te_idx].astype(np.float32)

    for _ in range(epochs):
        model.train()
        for sb, fb, hb, yb, hmb, ecb in dl_tr:
            sb, fb, hb = sb.to(device, non_blocking=True), fb.to(device, non_blocking=True), hb.to(device, non_blocking=True)
            yb, hmb, ecb = yb.to(device, non_blocking=True), hmb.to(device, non_blocking=True), ecb.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            out = model(sb, fb, has_imu=hb)
            loss = F.cross_entropy(out["logits_spk"], yb, label_smoothing=0.05) + 0.25 * (
                0.5 * F.cross_entropy(out["logits_hemi"], hmb) + 0.5 * F.cross_entropy(out["logits_ecc"], ecb)
            )
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()
        vl = _predict_m1v2(model, s_va, f_va, val_h, device)
        vp = np.clip(_softmax(vl), 1e-12, 1.0)
        ce = float(-np.mean(np.log2(vp[np.arange(len(val_y)), val_y])))
        if ce < best_ce - 1e-5:
            best_ce, best_state, bad = ce, copy.deepcopy(model.state_dict()), 0
        else:
            bad += 1
            if bad >= patience:
                break

    model.load_state_dict(best_state)
    cal_lg = _predict_m1v2(model, s_va, f_va, val_h, device)
    te_lg = _predict_m1v2(model, s_te, f_te, te_h, device)
    zero_lg = _predict_m1v2(model, np.zeros_like(s_te[:4]), np.zeros_like(f_te[:4]), np.ones(4, dtype=np.float32), device)
    return {
        "best_state": {k: v.detach().cpu() for k, v in best_state.items()},
        "slow_scale": ss,
        "fast_scale": fs,
        "cal_lg": cal_lg,
        "te_gidx": te_idx,
        "te_lg": te_lg,
        "zero_max_abs": float(np.max(np.abs(zero_lg))),
    }


def main() -> None:
    p = argparse.ArgumentParser(description="Stage 3.2: World-vertical yaw M1v2 + Causal EEG lateralization")
    p.add_argument("--imu-seq-npz", required=True)
    p.add_argument("--m1-dir", required=True)
    p.add_argument("--eeg-logits-dir", required=True)
    p.add_argument("--cache-dir", default=str(get_default_cache_dir()))
    p.add_argument("--eeg-cache-dir", default=None)
    p.add_argument("--seeds", type=int, nargs="+", default=[42, 100, 2026, 7, 123])
    p.add_argument("--path-dim", type=int, default=20)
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

    # 1. Compute gravity-aligned tilt-compensated world-vertical yaw features
    logger.info("Computing causal gravity-aligned world-vertical yaw features across %d windows...", n_total)
    slow_v2, fast_v2 = compute_world_vertical_yaw_features(slow_all, fast_all, has_imu, trial_ids, win_pos)
    assert np.all(np.isfinite(slow_v2)) and np.all(np.isfinite(fast_v2))
    assert float(np.max(np.abs(slow_v2[~has_imu]))) == 0.0
    assert float(np.max(np.abs(fast_v2[~has_imu]))) == 0.0

    eeg_bundle = _load_frozen_eeg_folds(Path(args.eeg_logits_dir), n_total)
    y_all = eeg_bundle["y_outer"]
    fold_of_win = eeg_bundle["fold_of_win"]
    cal_by_fold = eeg_bundle["cal_by_fold"]
    eeg_outer = eeg_bundle["eeg_outer"]

    # Load M1 reference (45.54% / 56.56%)
    m1_oof = np.load(Path(args.m1_dir) / "m1_imu_tcn_ensemble_oof.npz", allow_pickle=True)
    probs_eeg_cal = m1_oof["probs_eeg_cal"].astype(np.float64)
    probs_m1_fus = m1_oof["probs_fus_cal"].astype(np.float64)
    m1_imu_outer_lg = m1_oof["ens_outer_logits"].astype(np.float64)

    # 2. Train 5-seed M1 v2 (world-vertical yaw, path_dim=20)
    ens_v2_outer = np.zeros((n_total, 4), dtype=np.float64)
    ens_v2_cal: dict[int, np.ndarray] = {}
    zero_max = 0.0
    seed_accs = []
    for seed in args.seeds:
        so = np.zeros((n_total, 4), dtype=np.float64)
        for fnum in range(5):
            r = train_m1v2_fold_seed(
                slow_v2=slow_v2, fast_v2=fast_v2, has_imu=has_imu, y_all=y_all,
                fold_of_win=fold_of_win, cal_gidx=cal_by_fold[fnum]["gidx"],
                content_tid=content_tid, fnum=fnum, seed=seed, device=device,
                path_dim=args.path_dim, embed_dim=args.path_dim,
            )
            so[r["te_gidx"]] = r["te_lg"]
            ens_v2_cal[fnum] = ens_v2_cal.get(fnum, 0.0) + r["cal_lg"] / len(args.seeds)
            zero_max = max(zero_max, r["zero_max_abs"])
        ens_v2_outer += so / len(args.seeds)
        acc_s = float(np.mean(np.argmax(so[has_imu], axis=1) == y_all[has_imu]))
        seed_accs.append(round(acc_s, 4))
        logger.info("M1_v2 seed=%d | IMU 10s_acc=%.4f", seed, acc_s)

    # 3. Extract & evaluate causal 6-ch EEG spectral lateralization (L vs R + 4-class)
    eeg_cdir = _auto_find_causal_eeg_cache_dir(Path(args.cache_dir), args.eeg_cache_dir)
    X_lat, valid_lat = _extract_eeg_lat_features(subjects, trial_names, win_pos, eeg_cdir, out_dir)
    has_lat = bool(np.sum(valid_lat) >= int(0.95 * n_total))
    lat_outer_4 = np.zeros((n_total, 4), dtype=np.float64)
    lat_cal_4: dict[int, np.ndarray] = {}
    lat_hemi_acc = float("nan")
    lat_4_acc = float("nan")
    if has_lat:
        hemi_ok = []
        for fnum in range(5):
            te_m = fold_of_win == fnum
            cal_g = cal_by_fold[fnum]["gidx"]
            cal_m = np.zeros(n_total, dtype=bool)
            cal_m[cal_g] = True
            itr_m = (~te_m) & (~cal_m) & valid_lat
            sc = StandardScaler().fit(X_lat[itr_m])
            clf_h = LogisticRegression(C=0.05, max_iter=1000, random_state=42).fit(sc.transform(X_lat[itr_m]), HEMI_OF_SPK[y_all[itr_m]])
            hemi_ok.extend((clf_h.predict(sc.transform(X_lat[te_m & valid_lat])) == HEMI_OF_SPK[y_all[te_m & valid_lat]]).tolist())
            clf_4 = LogisticRegression(C=0.05, max_iter=1000, random_state=42).fit(sc.transform(X_lat[itr_m]), y_all[itr_m])
            cal_v = cal_g[has_imu[cal_g]]
            lat_cal_4[fnum] = clf_4.decision_function(sc.transform(X_lat[cal_v]))
            lat_outer_4[te_m & valid_lat] = clf_4.decision_function(sc.transform(X_lat[te_m & valid_lat]))
        lat_hemi_acc = float(np.mean(hemi_ok))
        lat_4_acc = float(np.mean(np.argmax(lat_outer_4[has_imu], axis=1) == y_all[has_imu]))
        logger.info("Causal 6-ch EEG spectral lat | hemi_acc=%.4f | 4spk_acc=%.4f", lat_hemi_acc, lat_4_acc)

    # 4. Evaluate calibrated stacks strictly on outer_test
    m = has_imu
    ym = y_all[m]
    gm = content_tid[m]
    ar = np.arange(int(np.sum(m)))
    pe_v = np.clip(probs_eeg_cal[m], 1e-12, 1.0)
    ok_e = (np.argmax(pe_v, axis=1) == ym).astype(np.float64)
    ce_e = -np.log2(pe_v[ar, ym])
    p1_v = np.clip(probs_m1_fus[m], 1e-12, 1.0)
    ok_1 = (np.argmax(p1_v, axis=1) == ym).astype(np.float64)
    ce_1 = -np.log2(p1_v[ar, ym])

    # Load M1 cal logits? Use saved m1_imu_tcn_s{s}_f{f:02d}.pt for the 3 original seeds for M1+M1v2 blend
    m1_cal_lg: dict[int, np.ndarray] = {}
    orig_seeds = [s for s in (42, 100, 2026) if (Path(args.m1_dir) / f"m1_imu_tcn_s{s}_f00.pt").exists()]
    if orig_seeds:
        for fnum in range(5):
            cal_v = cal_by_fold[fnum]["gidx"][has_imu[cal_by_fold[fnum]["gidx"]]]
            acc = np.zeros((len(cal_v), 4), dtype=np.float64)
            for s in orig_seeds:
                ck = torch.load(Path(args.m1_dir) / f"m1_imu_tcn_s{s}_f{fnum:02d}.pt", map_location="cpu", weights_only=False)
                net = DualPathCausalIMUTCN(path_dim=int(ck["path_dim"]), embed_dim=int(ck["embed_dim"]), dropout=float(ck["dropout"])).to(device)
                net.load_state_dict(ck["state_dict"], strict=True)
                net.eval()
                ss0, fs0 = ck["slow_scale"].astype(np.float32), ck["fast_scale"].astype(np.float32)
                acc += _predict_m1v2(
                    net,
                    (slow_all[cal_v] / ss0[None, None, :]).astype(np.float32),
                    (fast_all[cal_v] / fs0[None, None, :]).astype(np.float32),
                    np.ones(len(cal_v), dtype=np.float32),
                    device,
                ) / len(orig_seeds)
            m1_cal_lg[fnum] = acc

    def _eval_stack(name: str, extra_cal: list[dict[int, np.ndarray]], extra_outer: list[np.ndarray]) -> dict[str, Any]:
        pf = np.zeros((n_total, 4), dtype=np.float64)
        for fnum in range(5):
            te_m = fold_of_win == fnum
            te_v = te_m & has_imu
            cal_i = cal_by_fold[fnum]
            cal_v = has_imu[cal_i["gidx"]]
            w = _fit_multi_weights([cal_i["eeg_canon_logits"][cal_v]] + [ec[fnum] for ec in extra_cal], cal_i["y_spk"][cal_v])
            pf[te_m] = probs_eeg_cal[te_m]
            if np.any(te_v):
                z_sum = w[0] * eeg_outer[te_v]
                for idx_e, eo in enumerate(extra_outer):
                    z_sum = z_sum + w[1 + idx_e] * eo[te_v]
                pf[te_v] = _softmax(z_sum)
        ok_f = (np.argmax(pf[m], axis=1) == ym).astype(np.float64)
        ce_f = -np.log2(np.clip(pf[m], 1e-12, 1.0)[ar, ym])
        da_e, da_e_lo, da_e_hi = _cluster_bootstrap_mean(ok_f - ok_e, gm)
        da_1, da_1_lo, da_1_hi = _cluster_bootstrap_mean(ok_f - ok_1, gm)
        dl_1, dl_1_lo, dl_1_hi = _cluster_bootstrap_mean(ce_1 - ce_f, gm)
        pos_accs = {f"pos{p}": round(float(np.mean(ok_f[win_pos[m] == p])), 4) for p in range(5)}
        return {
            "acc_10s": round(float(np.mean(ok_f)), 4),
            "acc_30s": round(_eval_30s_acc(pf, y_all, trial_ids, win_pos), 4),
            "ce_bits": round(float(np.mean(ce_f)), 5),
            "delta_acc_vs_eeg": round(da_e, 4),
            "delta_acc_vs_eeg_ci95": [round(da_e_lo, 4), round(da_e_hi, 4)],
            "delta_acc_vs_m1": round(da_1, 4),
            "delta_acc_vs_m1_ci95": [round(da_1_lo, 4), round(da_1_hi, 4)],
            "delta_ce_vs_m1": round(dl_1, 5),
            "delta_ce_vs_m1_ci95": [round(dl_1_lo, 5), round(dl_1_hi, 5)],
            "pos_accs": pos_accs,
        }

    # Standalone M1v2 IMU-only 10s
    imu_v2_acc = float(np.mean(np.argmax(ens_v2_outer[m], axis=1) == ym))
    stacks: dict[str, Any] = {
        "H1b_plus_M1v2": _eval_stack("H1b_plus_M1v2", [ens_v2_cal], [ens_v2_outer]),
    }
    if m1_cal_lg:
        stacks["H1b_plus_M1_plus_M1v2"] = _eval_stack("H1b_plus_M1_plus_M1v2", [m1_cal_lg, ens_v2_cal], [m1_imu_outer_lg, ens_v2_outer])
    if has_lat:
        stacks["H1b_plus_EEGLat"] = _eval_stack("H1b_plus_EEGLat", [lat_cal_4], [lat_outer_4])
        stacks["H1b_plus_M1v2_plus_EEGLat"] = _eval_stack("H1b_plus_M1v2_plus_EEGLat", [ens_v2_cal, lat_cal_4], [ens_v2_outer, lat_outer_4])
        if m1_cal_lg:
            stacks["FULL_H1b_M1_M1v2_EEGLat"] = _eval_stack(
                "FULL_H1b_M1_M1v2_EEGLat", [m1_cal_lg, ens_v2_cal, lat_cal_4], [m1_imu_outer_lg, ens_v2_outer, lat_outer_4]
            )

    summary = {
        "m1v2_seeds": args.seeds,
        "m1v2_seed_accs": seed_accs,
        "m1v2_imu_ens_10s": round(imu_v2_acc, 4),
        "m1v2_zero_max_abs": zero_max,
        "has_eeg_lat": has_lat,
        "eeg_lat_hemi_acc": round(lat_hemi_acc, 4) if has_lat else None,
        "eeg_lat_4spk_acc": round(lat_4_acc, 4) if has_lat else None,
        "stacks": stacks,
    }
    (out_dir / "stage3_2_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    lines = [
        "# Stage 3.2: World-Vertical Yaw (`M1 v2`) & Causal 6-ch EEG Lateralization",
        "",
        f"- **Reference `M0` Frozen `H1b-Causal v2` EEG**: 10 s = `{float(np.mean(ok_e)):.4f}`, 30 s = `{_eval_30s_acc(probs_eeg_cal, y_all, trial_ids, win_pos):.4f}`",
        f"- **Reference `M1 + Static Cal` (3-seed)**: IMU = `0.3752` | Fusion 10 s = **`{float(np.mean(ok_1)):.4f}`** | 30 s = **`{_eval_30s_acc(probs_m1_fus, y_all, trial_ids, win_pos):.4f}`**",
        f"- **`M1 v2` (world-vertical yaw, 5-seed)**: IMU 10 s = **`{imu_v2_acc:.4f}`** | seeds = `{seed_accs}` | `zero_imu` = `{zero_max:.2e}`",
        f"- **Causal 6-ch EEG Spectral Lateralization**: `hemi_acc` = **`{lat_hemi_acc:.4f}`** | `4spk_acc` = **`{lat_4_acc:.4f}`**" if has_lat else "- **Causal 6-ch EEG Spectral Lateralization**: unavailable",
        "",
        "## Model Comparison (Paired 95% CIs vs `M1 + Static Cal`)",
        "| Model | 10s Acc | 30s Acc | CE (bits) | `ΔAcc` vs EEG | `ΔAcc` vs M1 (CI95) | `ΔCE` vs M1 (CI95) |",
        "|---|---:|---:|---:|---:|---|---|",
    ]
    for sn, sr in stacks.items():
        lines.append(
            f"| `{sn}` | **{sr['acc_10s']:.4f}** | **{sr['acc_30s']:.4f}** | `{sr['ce_bits']:.5f}` | "
            f"`{sr['delta_acc_vs_eeg']:+.4f}` | "
            f"`{sr['delta_acc_vs_m1']:+.4f}` `[{sr['delta_acc_vs_m1_ci95'][0]:+.4f}, {sr['delta_acc_vs_m1_ci95'][1]:+.4f}]` | "
            f"`{sr['delta_ce_vs_m1']:+.5f}` `[{sr['delta_ce_vs_m1_ci95'][0]:+.5f}, {sr['delta_ce_vs_m1_ci95'][1]:+.5f}]` |"
        )
    md = "\n".join(lines)
    (out_dir / "STAGE_3_2_REPORT.md").write_text(md, encoding="utf-8")
    print(md)


if __name__ == "__main__":
    main()
