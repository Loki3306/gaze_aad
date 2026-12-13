"""Stage 3.5: Warm-Started Joint Temporal Cross-Modal Network + 5-Seed Factorized Stack.

Fixes Stage 3.4's modality starvation (`-3.4 pp` per branch when trained from scratch on 52 items)
while keeping the STRICT 4-way content-disjoint split (ZERO calibration reuse):
  - `train_c` (`52` contents): pretrains `BilateralSpatialEEGNet` and `DualPathCausalIMUTCN`
    (world-vertical yaw) independently, then warm-starts `JointTemporalCrossModalNet` with
    differential LRs (`lr_enc=3e-4`, `lr_cross=1.5e-3`). Also fits `RichEEG96` linear heads.
  - `inner_val_c` (`12` contents, carved from `inner_tr`): early stopping ONLY.
  - `calibration` (`16` official contents): temperature & factorized fusion calibration ONLY.
  - `outer_test` (`20` official contents): evaluated strictly once.

Runs 5 seeds (`42, 100, 2026, 7, 123`) and evaluates:
  - `AUDIO_FREE_WarmJoint` (single model, vs Stage 3.4 `0.3917`)
  - `AUDIO_FREE_Ens_Factorized` (zero audio, vs Stage 3.3 `0.4160`)
  - `H1b_plus_WarmJoint` (audio-backed, vs Stage 3.4 `0.4751`)
  - `STAGE3_5_FULL_FACTORIZED` (all strictly OOS 5-seed encoders + `H1b-Causal v2`)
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
from src.models.joint_cross_modal_aad import JointTemporalCrossModalNet  # noqa: E402

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("stage3_5_warm_joint")

HEMI_OF_SPK = np.array([0, 0, 1, 1], dtype=np.int64)
ECC_OF_SPK = np.array([1, 0, 0, 1], dtype=np.int64)
EEG_BANDS: tuple[tuple[str, float, float], ...] = (
    ("theta", 4.0, 8.0),
    ("alpha", 8.0, 12.0),
    ("lbeta", 12.0, 20.0),
    ("hbeta", 20.0, 30.0),
)
_TRI_I, _TRI_J = np.triu_indices(6, k=1)


def _compute_world_yaw(slow_all: np.ndarray, fast_all: np.ndarray, has_imu: np.ndarray, trial_ids: np.ndarray, win_pos: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    n_win, n_t, c_s = slow_all.shape
    c_f = fast_all.shape[-1]
    sv2 = np.zeros((n_win, n_t, c_s + 1), dtype=np.float32)
    fv2 = np.zeros((n_win, n_t, c_f + 2), dtype=np.float32)
    sv2[..., :c_s], fv2[..., :c_f] = slow_all, fast_all
    dt = 1.0 / float(TARGET_FS)
    order = np.lexsort((win_pos, trial_ids))
    for ti in range(n_win // 5):
        idxs = order[ti * 5 : (ti + 1) * 5]
        if not np.any(has_imu[idxs]):
            continue
        sf = np.concatenate([slow_all[idxs[0]]] + [slow_all[idxs[p], HOP_SAMPLES_64HZ:] for p in range(1, 5)], axis=0).astype(np.float64)
        ff = np.concatenate([fast_all[idxs[0]]] + [fast_all[idxs[p], HOP_SAMPLES_64HZ:] for p in range(1, 5)], axis=0).astype(np.float64)
        sv = sf[:, -1] > 0.5
        om = np.sum(ff[:, 0:3] * sf[:, 0:3], axis=1) * sv
        ry = np.cumsum(np.radians(om * GYRO_SCALE_DPS) * dt)
        ca = np.cumsum(np.abs(om) * dt) * 0.2
        for wp in range(5):
            gi = idxs[wp]
            if not has_imu[gi]:
                continue
            i0 = wp * HOP_SAMPLES_64HZ
            sv2[gi, :, c_s] = ry[i0 : i0 + n_t].astype(np.float32)
            fv2[gi, :, c_f] = om[i0 : i0 + n_t].astype(np.float32)
            fv2[gi, :, c_f + 1] = ca[i0 : i0 + n_t].astype(np.float32)
    return sv2, fv2


def _compute_rich_eeg96(eeg_w: np.ndarray, fs_hz: float = TARGET_FS) -> np.ndarray:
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
            sfeats.append(np.log(np.maximum(np.mean(pb[:, list(LEFT_CH_IDX)] / pt[:, list(LEFT_CH_IDX)], axis=1), eps)) - np.log(np.maximum(np.mean(pb[:, list(RIGHT_CH_IDX)] / pt[:, list(RIGHT_CH_IDX)], axis=1), eps)))
    return np.column_stack(blocks + [np.column_stack(sfeats), ap, conn]).astype(np.float32)


def _seed(s: int) -> None:
    np.random.seed(s)
    torch.manual_seed(s)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(s)


def _softmax(x: np.ndarray) -> np.ndarray:
    z = x - np.max(x, axis=-1, keepdims=True)
    ez = np.exp(z)
    return ez / np.sum(ez, axis=-1, keepdims=True)


def _slots_to_canon(lg: np.ndarray, perm: np.ndarray) -> np.ndarray:
    out = np.empty_like(lg, dtype=np.float64)
    out[np.arange(lg.shape[0])[:, None], perm] = lg
    return out


def _fac4(dh: np.ndarray, de: np.ndarray) -> np.ndarray:
    return dh[:, None] * np.array([[-0.5, -0.5, 0.5, 0.5]]) + de[:, None] * np.array([[0.5, -0.5, -0.5, 0.5]])


def _marg(lg4: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    p = _softmax(lg4)
    return np.log(np.clip(p[:, 2] + p[:, 3], 1e-12, 1.0) / np.clip(p[:, 0] + p[:, 1], 1e-12, 1.0)), np.log(np.clip(p[:, 0] + p[:, 3], 1e-12, 1.0) / np.clip(p[:, 1] + p[:, 2], 1e-12, 1.0))


def _fit_bin_w(xs: list[np.ndarray], yb: np.ndarray, l2: float = 2e-3) -> np.ndarray:
    X = np.column_stack(xs)
    res = minimize(lambda w: float(np.mean(np.logaddexp(0.0, np.clip(X @ w, -12, 12)) - yb * np.clip(X @ w, -12, 12)) + l2 * np.sum(w * w)), np.full(X.shape[1], 0.3), bounds=[(0.0, 6.0)] * X.shape[1], method="L-BFGS-B")
    return res.x.astype(np.float64)


def _fit_4_w(xs: list[np.ndarray], y: np.ndarray, l2: float = 2e-3) -> np.ndarray:
    k = len(xs)
    def _loss(w: np.ndarray) -> float:
        z = sum(float(w[i]) * xs[i] for i in range(k))
        z = z - np.max(z, axis=1, keepdims=True)
        return float(-np.mean((z - np.log(np.sum(np.exp(z), axis=1, keepdims=True)))[np.arange(len(y)), y]) + l2 * np.sum(w * w))
    init = np.full(k, 0.3); init[0] = 0.8
    return minimize(_loss, init, bounds=[(0.0, 8.0)] * k, method="L-BFGS-B").x.astype(np.float64)


def _fit_temp(lg: np.ndarray, y: np.ndarray) -> float:
    def _nll(u: np.ndarray) -> float:
        z = float(np.exp(np.clip(u[0], -5.0, 5.0))) * lg
        z = z - np.max(z, axis=1, keepdims=True)
        return float(-np.mean((z - np.log(np.sum(np.exp(z), axis=1, keepdims=True)))[np.arange(len(y)), y]))
    return float(np.exp(np.clip(minimize(_nll, np.array([0.0]), method="L-BFGS-B").x[0], -5.0, 5.0)))


def _boot_ci(vals: np.ndarray, groups: np.ndarray, n_boot: int = 2000, seed: int = 42) -> tuple[float, float, float]:
    rng = np.random.default_rng(seed)
    ug = np.unique(groups)
    gm = {g: np.where(groups == g)[0] for g in ug}
    gs = np.array([float(np.sum(vals[gm[g]])) for g in ug])
    gc = np.array([float(len(gm[g])) for g in ug])
    obs = float(np.sum(gs) / np.sum(gc))
    boots = [float(np.sum(gs[idx]) / max(float(np.sum(gc[idx])), 1.0)) for idx in (rng.integers(0, len(ug), size=len(ug)) for _ in range(n_boot))]
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return obs, float(lo), float(hi)


def _eval_30s(probs: np.ndarray, y: np.ndarray, tids: np.ndarray, wpos: np.ndarray) -> float:
    order = np.lexsort((wpos, tids))
    nt = len(order) // 5
    lp = np.log(np.clip(probs[order], 1e-12, 1.0)).reshape(nt, 5, 4)
    return float(np.mean(np.argmax(np.sum(lp, axis=1), axis=1) == y[order].reshape(nt, 5)[:, 0]))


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
    out = {k0: np.zeros((n, 4)), "hemi": np.zeros((n, 2)), "ecc": np.zeros((n, 2))}
    for i0 in range(0, n, bs):
        i1 = min(i0 + bs, n)
        if mode == "eeg":
            o = net(torch.from_numpy(inputs[0][i0:i1]).to(device, non_blocking=True))
        elif mode == "imu":
            o = net(torch.from_numpy(inputs[0][i0:i1]).to(device, non_blocking=True), torch.from_numpy(inputs[1][i0:i1]).to(device, non_blocking=True), has_imu=torch.from_numpy(inputs[2][i0:i1]).to(device, non_blocking=True))
        else:
            o = net(torch.from_numpy(inputs[0][i0:i1]).to(device, non_blocking=True), torch.from_numpy(inputs[1][i0:i1]).to(device, non_blocking=True), torch.from_numpy(inputs[2][i0:i1]).to(device, non_blocking=True), has_imu=torch.from_numpy(inputs[3][i0:i1]).to(device, non_blocking=True))
        out[k0][i0:i1] = o["logits_joint" if mode == "joint" else "logits_spk"].cpu().numpy()
        out["hemi"][i0:i1] = o["logits_hemi"].cpu().numpy()
        out["ecc"][i0:i1] = o["logits_ecc"].cpu().numpy()
    return out


def run_warm_joint_fold_seed(
    *,
    eeg_all: np.ndarray, sv2: np.ndarray, fv2: np.ndarray, has_imu: np.ndarray,
    y_all: np.ndarray, fold_of_win: np.ndarray, cal_gidx: np.ndarray, content_tid: np.ndarray,
    fnum: int, seed: int, device: torch.device,
    pre_ep_eeg: int = 22, pre_ep_imu: int = 38, ft_ep: int = 28, patience: int = 8,
    batch_size: int = 128, inner_val_frac: float = 0.19,
) -> dict[str, Any]:
    """Strict 4-way split: pretrain BiEEG + M1v2 on `train_c`, warm-start Joint, stop on `inner_val_c`."""
    _seed(seed + fnum * 1000)
    n = len(y_all)
    te_m = fold_of_win == fnum
    cal_m = np.zeros(n, dtype=bool); cal_m[cal_gidx] = True
    outer_itr = (~te_m) & (~cal_m)
    uc = np.sort(np.unique(content_tid[outer_itr]))
    rng_sp = np.random.default_rng(2000 + fnum * 17 + seed)
    perm_c = rng_sp.permutation(uc)
    n_iv = max(1, int(round(len(uc) * inner_val_frac)))
    iv_m = outer_itr & np.isin(content_tid, perm_c[:n_iv].tolist())
    tr_m = outer_itr & (~iv_m)
    # Hard 4-way content disjointness checks
    sets = [set(content_tid[m].tolist()) for m in (tr_m, iv_m, cal_m, te_m)]
    for i in range(4):
        for j in range(i + 1, 4):
            assert not (sets[i] & sets[j]), f"Fold {fnum}: content leak between split {i} and {j}"

    tr_idx, iv_idx, te_idx = np.where(tr_m)[0], np.where(iv_m)[0], np.where(te_m)[0]
    tr_iv = tr_idx[has_imu[tr_idx]]
    ss = _scales(sv2[tr_iv], (SLOW_CHANNELS.index("bias_valid"), SLOW_CHANNELS.index("sample_valid")))
    fs = _scales(fv2[tr_iv], (FAST_CHANNELS.index("sample_valid"),))
    sc = lambda idx: ((sv2[idx] / ss[None, None, :]).astype(np.float32), (fv2[idx] / fs[None, None, :]).astype(np.float32))
    s_tr, f_tr = sc(tr_idx); s_iv, f_iv = sc(iv_idx); s_ca, f_ca = sc(cal_gidx); s_te, f_te = sc(te_idx)
    s_tr_i, f_tr_i = sc(tr_iv)
    iv_i = iv_idx[has_imu[iv_idx]]
    s_iv_i, f_iv_i = sc(iv_i)
    yt_r, y_iv, y_ivi = y_all[tr_idx], y_all[iv_idx], y_all[iv_i]
    h_tr, h_iv, h_ca, h_te = [has_imu[x].astype(np.float32) for x in (tr_idx, iv_idx, cal_gidx, te_idx)]

    # 1. Pretrain BilateralSpatialEEGNet on train_c ONLY
    eeg_net = BilateralSpatialEEGNet(hemi_dim=12, dropout=0.30).to(device)
    dl_e = DataLoader(TensorDataset(torch.from_numpy(eeg_all[tr_idx]), torch.from_numpy(yt_r), torch.from_numpy(HEMI_OF_SPK[yt_r]), torch.from_numpy(ECC_OF_SPK[yt_r])), batch_size=batch_size, shuffle=True)
    opt_e = torch.optim.AdamW(eeg_net.parameters(), lr=1.2e-3, weight_decay=3e-2)
    sch_e = torch.optim.lr_scheduler.CosineAnnealingLR(opt_e, T_max=pre_ep_eeg, eta_min=6e-5)
    bce, bst, bad = float("inf"), copy.deepcopy(eeg_net.state_dict()), 0
    for _ in range(pre_ep_eeg):
        eeg_net.train()
        for eb, yb, hb, cb in dl_e:
            eb, yb, hb, cb = eb.to(device), yb.to(device), hb.to(device), cb.to(device)
            opt_e.zero_grad(set_to_none=True); o = eeg_net(eb)
            (F.cross_entropy(o["logits_spk"], yb, label_smoothing=0.05) + 0.4 * (0.5 * F.cross_entropy(o["logits_hemi"], hb) + 0.5 * F.cross_entropy(o["logits_ecc"], cb))).backward()
            nn.utils.clip_grad_norm_(eeg_net.parameters(), 1.0); opt_e.step()
        sch_e.step()
        vp = np.clip(_softmax(_pred3(eeg_net, (eeg_all[iv_idx],), "eeg", device)["spk"]), 1e-12, 1.0)
        ce = float(-np.mean(np.log2(vp[np.arange(len(y_iv)), y_iv])))
        if ce < bce - 1e-5:
            bce, bst, bad = ce, copy.deepcopy(eeg_net.state_dict()), 0
        else:
            bad += 1
            if bad >= patience: break
    eeg_net.load_state_dict(bst)

    # 2. Pretrain DualPathCausalIMUTCN (world-yaw) on train_c ONLY
    imu_net = DualPathCausalIMUTCN(slow_in_ch=sv2.shape[-1], fast_in_ch=fv2.shape[-1], path_dim=16, embed_dim=16, dropout=0.30).to(device)
    y_ti = y_all[tr_iv]
    dl_i = DataLoader(TensorDataset(torch.from_numpy(s_tr_i), torch.from_numpy(f_tr_i), torch.from_numpy(np.ones(len(tr_iv), dtype=np.float32)), torch.from_numpy(y_ti), torch.from_numpy(HEMI_OF_SPK[y_ti]), torch.from_numpy(ECC_OF_SPK[y_ti])), batch_size=batch_size, shuffle=True)
    opt_i = torch.optim.AdamW(imu_net.parameters(), lr=1.5e-3, weight_decay=2e-2)
    sch_i = torch.optim.lr_scheduler.CosineAnnealingLR(opt_i, T_max=pre_ep_imu, eta_min=7.5e-5)
    bce, bst, bad = float("inf"), copy.deepcopy(imu_net.state_dict()), 0
    for _ in range(pre_ep_imu):
        imu_net.train()
        for sb, fb, mb, yb, hb, cb in dl_i:
            sb, fb, mb, yb, hb, cb = sb.to(device), fb.to(device), mb.to(device), yb.to(device), hb.to(device), cb.to(device)
            opt_i.zero_grad(set_to_none=True); o = imu_net(sb, fb, has_imu=mb)
            (F.cross_entropy(o["logits_spk"], yb, label_smoothing=0.05) + 0.3 * (0.5 * F.cross_entropy(o["logits_hemi"], hb) + 0.5 * F.cross_entropy(o["logits_ecc"], cb))).backward()
            nn.utils.clip_grad_norm_(imu_net.parameters(), 1.0); opt_i.step()
        sch_i.step()
        vp = np.clip(_softmax(_pred3(imu_net, (s_iv_i, f_iv_i, np.ones(len(iv_i), dtype=np.float32)), "imu", device)["spk"]), 1e-12, 1.0)
        ce = float(-np.mean(np.log2(vp[np.arange(len(y_ivi)), y_ivi])))
        if ce < bce - 1e-5:
            bce, bst, bad = ce, copy.deepcopy(imu_net.state_dict()), 0
        else:
            bad += 1
            if bad >= patience: break
    imu_net.load_state_dict(bst)

    # 3. Warm-start JointTemporalCrossModalNet from pretrained encoders (ZERO starvation!)
    jnet = JointTemporalCrossModalNet(slow_in_ch=sv2.shape[-1], fast_in_ch=fv2.shape[-1], eeg_hemi_dim=12, imu_path_dim=16, token_dim=24, dropout=0.30).to(device)
    jnet.eeg_hemi_enc.load_state_dict(eeg_net.hemi_encoder.state_dict(), strict=True)
    jnet.imu_slow_enc.load_state_dict(imu_net.slow_path.state_dict(), strict=True)
    jnet.imu_fast_enc.load_state_dict(imu_net.fast_path.state_dict(), strict=True)
    enc_params = list(jnet.eeg_hemi_enc.parameters()) + list(jnet.imu_slow_enc.parameters()) + list(jnet.imu_fast_enc.parameters())
    enc_ids = {id(pt) for pt in enc_params}
    head_params = [pt for pt in jnet.parameters() if id(pt) not in enc_ids]
    opt_j = torch.optim.AdamW([{"params": enc_params, "lr": 3e-4}, {"params": head_params, "lr": 1.5e-3}], weight_decay=2e-2)
    sch_j = torch.optim.lr_scheduler.CosineAnnealingLR(opt_j, T_max=ft_ep, eta_min=5e-5)
    dl_j = DataLoader(TensorDataset(torch.from_numpy(eeg_all[tr_idx]), torch.from_numpy(s_tr), torch.from_numpy(f_tr), torch.from_numpy(h_tr), torch.from_numpy(yt_r), torch.from_numpy(HEMI_OF_SPK[yt_r]), torch.from_numpy(ECC_OF_SPK[yt_r])), batch_size=batch_size, shuffle=True)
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
            if torch.any(mb * (~di).float() > 0.5):
                vi = mb * (~di).float() > 0.5
                loss = loss + 0.15 * F.cross_entropy(o["logits_imu_aux"][vi], yb[vi])
            loss.backward(); nn.utils.clip_grad_norm_(jnet.parameters(), 1.0); opt_j.step()
        sch_j.step()
        vp = np.clip(_softmax(_pred3(jnet, (eeg_all[iv_idx], s_iv, f_iv, h_iv), "joint", device)["joint"]), 1e-12, 1.0)
        ce = float(-np.mean(np.log2(vp[np.arange(len(y_iv)), y_iv])))
        if ce < bce - 1e-5:
            bce, bst, bad = ce, copy.deepcopy(jnet.state_dict()), 0
        else:
            bad += 1
            if bad >= patience: break
    jnet.load_state_dict(bst)

    zb = _pred3(jnet, (np.zeros_like(eeg_all[te_idx[:8]]), np.zeros_like(s_te[:8]), np.zeros_like(f_te[:8]), np.ones(8, dtype=np.float32)), "joint", device)["joint"]
    return {
        "te_gidx": te_idx,
        "zero_max": float(np.max(np.abs(zb))),
        "eeg_cal": _pred3(eeg_net, (eeg_all[cal_gidx],), "eeg", device),
        "eeg_te": _pred3(eeg_net, (eeg_all[te_idx],), "eeg", device),
        "imu_cal": _pred3(imu_net, (s_ca, f_ca, h_ca), "imu", device),
        "imu_te": _pred3(imu_net, (s_te, f_te, h_te), "imu", device),
        "j_cal": _pred3(jnet, (eeg_all[cal_gidx], s_ca, f_ca, h_ca), "joint", device),
        "j_te": _pred3(jnet, (eeg_all[te_idx], s_te, f_te, h_te), "joint", device),
    }


def main() -> None:
    p = argparse.ArgumentParser(description="Stage 3.5: Warm-started Joint + 5-seed Factorized Stack")
    p.add_argument("--imu-seq-npz", required=True)
    p.add_argument("--eeg-logits-dir", required=True)
    p.add_argument("--cache-dir", default=str(get_default_cache_dir()))
    p.add_argument("--seeds", type=int, nargs="+", default=[42, 100, 2026, 7, 123])
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--out-dir", required=True)
    args = p.parse_args()

    out_dir = Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)

    z = np.load(args.imu_seq_npz, allow_pickle=True)
    slow_all, fast_all, has_imu = z["slow"].astype(np.float32), z["fast"].astype(np.float32), z["has_imu"].astype(bool)
    subjects, trial_ids, trial_names = z["subject"].astype(np.int64), z["trial_id_num"].astype(np.int64), z["trial_name"].astype(str)
    win_pos, content_tid = z["win_pos"].astype(np.int64), z["content_tid"].astype(str)
    n_total = len(slow_all)
    sv2, fv2 = _compute_world_yaw(slow_all, fast_all, has_imu, trial_ids, win_pos)

    eeg_outer, y_all, fold_of_win = np.zeros((n_total, 4)), np.full(n_total, -1, dtype=np.int64), np.full(n_total, -1, dtype=np.int64)
    cal_by_fold: dict[int, dict[str, np.ndarray]] = {}
    for fnum in range(5):
        zf = np.load(sorted(Path(args.eeg_logits_dir).glob(f"*fold_{fnum:02d}_logits.npz"))[0], allow_pickle=True)
        sp = zf["split"].astype(str)
        for sn in ("calibration", "outer_test"):
            m = sp == sn; gi = zf["window_index"][m].astype(np.int64); perm = zf["spk_of_slot"][m].astype(np.int64); ts = zf["true_slot"][m].astype(np.int64)
            cl = _slots_to_canon(zf["logits"][m].astype(np.float64), perm); yk = perm[np.arange(len(ts)), ts]
            if sn == "outer_test": eeg_outer[gi], y_all[gi], fold_of_win[gi] = cl, yk, fnum
            else: cal_by_fold[fnum] = {"gidx": gi, "eeg_lg": cl, "y_spk": yk}

    cands = sorted(Path(args.cache_dir).glob("preprocessed_64hz_causal_b2_*legacy*")) or sorted(Path(args.cache_dir).glob("*/preprocessed_64hz_causal_b2_*legacy*"))
    eeg_all, X_rich = np.zeros((n_total, 640, 6), dtype=np.float32), np.zeros((n_total, 96), dtype=np.float32)
    pmap: dict[tuple[str, str], list[tuple[int, int]]] = {}
    for i in range(n_total): pmap.setdefault((f"S{int(subjects[i]):02d}", str(trial_names[i])), []).append((i, int(win_pos[i])))
    for (sid, tid), ents in pmap.items():
        with np.load(cands[-1] / f"{sid}_{tid}.npz", allow_pickle=True) as zc: ew = zc["eeg_w"].astype(np.float32)
        rf = _compute_rich_eeg96(ew)
        for wi, wp in ents: eeg_all[wi], X_rich[wi] = ew[wp], rf[wp]

    # Fit RichEEG96 strictly on outer_itr (disjoint from calibration 16 & outer_test 20)
    r_te = {"spk": np.zeros((n_total, 4)), "hemi": np.zeros((n_total, 2)), "ecc": np.zeros((n_total, 2))}
    r_cal: dict[int, dict[str, np.ndarray]] = {}
    for fnum in range(5):
        te_m = fold_of_win == fnum; cal_g = cal_by_fold[fnum]["gidx"]; cal_m = np.zeros(n_total, dtype=bool); cal_m[cal_g] = True
        tr_m = (~te_m) & (~cal_m)
        sc = StandardScaler().fit(X_rich[tr_m].astype(np.float64))
        Xtr, Xca, Xte = sc.transform(X_rich[tr_m]), sc.transform(X_rich[cal_g]), sc.transform(X_rich[te_m])
        c4 = LogisticRegression(C=0.02, max_iter=1500, random_state=42).fit(Xtr, y_all[tr_m])
        ch = LogisticRegression(C=0.02, max_iter=1500, random_state=42).fit(Xtr, HEMI_OF_SPK[y_all[tr_m]])
        ce = LogisticRegression(C=0.02, max_iter=1500, random_state=42).fit(Xtr, ECC_OF_SPK[y_all[tr_m]])
        r_te["spk"][te_m] = c4.decision_function(Xte)
        hd, ed = ch.decision_function(Xte), ce.decision_function(Xte)
        r_te["hemi"][te_m], r_te["ecc"][te_m] = np.column_stack([-0.5 * hd, 0.5 * hd]), np.column_stack([-0.5 * ed, 0.5 * ed])
        hdc, edc = ch.decision_function(Xca), ce.decision_function(Xca)
        r_cal[fnum] = {"spk": c4.decision_function(Xca), "hemi": np.column_stack([-0.5 * hdc, 0.5 * hdc]), "ecc": np.column_stack([-0.5 * edc, 0.5 * edc])}

    # 5-seed Pretrain + Warm-Start Joint
    e_te = {"spk": np.zeros((n_total, 4)), "hemi": np.zeros((n_total, 2)), "ecc": np.zeros((n_total, 2))}
    i_te = {"spk": np.zeros((n_total, 4)), "hemi": np.zeros((n_total, 2)), "ecc": np.zeros((n_total, 2))}
    j_te = {"joint": np.zeros((n_total, 4)), "hemi": np.zeros((n_total, 2)), "ecc": np.zeros((n_total, 2))}
    e_cal, i_cal, j_cal = {}, {}, {}
    ns, zmax = len(args.seeds), 0.0
    for seed in args.seeds:
        sj = np.zeros((n_total, 4))
        for fnum in range(5):
            r = run_warm_joint_fold_seed(
                eeg_all=eeg_all, sv2=sv2, fv2=fv2, has_imu=has_imu, y_all=y_all,
                fold_of_win=fold_of_win, cal_gidx=cal_by_fold[fnum]["gidx"], content_tid=content_tid,
                fnum=fnum, seed=seed, device=device,
            )
            zmax = max(zmax, r["zero_max"]); sj[r["te_gidx"]] = r["j_te"]["joint"]
            for dst_t, dst_c, src_t, src_c, ks in (
                (e_te, e_cal, r["eeg_te"], r["eeg_cal"], ("spk", "hemi", "ecc")),
                (i_te, i_cal, r["imu_te"], r["imu_cal"], ("spk", "hemi", "ecc")),
                (j_te, j_cal, r["j_te"], r["j_cal"], ("joint", "hemi", "ecc")),
            ):
                for k in ks: dst_t[k][r["te_gidx"]] += src_t[k] / ns
                if fnum not in dst_c: dst_c[fnum] = {k: src_c[k] / ns for k in ks}
                else:
                    for k in ks: dst_c[fnum][k] += src_c[k] / ns
        logger.info("Stage 3.5 seed=%d | warm_joint_af=%.4f | bieeg=%.4f | m1v2=%.4f", seed, float(np.mean(np.argmax(sj[has_imu], axis=1) == y_all[has_imu])), float(np.mean(np.argmax(e_te["spk"][has_imu], axis=1) == y_all[has_imu])), float(np.mean(np.argmax(i_te["spk"][has_imu], axis=1) == y_all[has_imu])))

    m, ym, gm = has_imu, y_all[has_imu], content_tid[has_imu]
    ar = np.arange(int(np.sum(m)))

    def _eval_fac(use_h1b: bool, c4s, t4s, chs, ths, ces, tes) -> tuple[np.ndarray, dict[str, Any]]:
        pf = np.zeros((n_total, 4))
        for fnum in range(5):
            te_m = fold_of_win == fnum; ci = cal_by_fold[fnum]; yc = ci["y_spk"]
            yh_c, ye_c = HEMI_OF_SPK[yc].astype(np.float64), ECC_OF_SPK[yc].astype(np.float64)
            c4 = ([ci["eeg_lg"]] if use_h1b else []) + [x[fnum] for x in c4s]
            t4 = ([eeg_outer[te_m]] if use_h1b else []) + [x[te_m] for x in t4s]
            ch, th = [x[fnum] for x in chs], [x[te_m] for x in ths]
            ce, te = [x[fnum] for x in ces], [x[te_m] for x in tes]
            if use_h1b:
                hdc, edc = _marg(ci["eeg_lg"]); hdt, edt = _marg(eeg_outer[te_m])
                ch, th, ce, te = [hdc] + ch, [hdt] + th, [edc] + ce, [edt] + te
            wh, we = _fit_bin_w(ch, yh_c), _fit_bin_w(ce, ye_c)
            f4c = _fac4(sum(wh[i] * ch[i] for i in range(len(wh))), sum(we[i] * ce[i] for i in range(len(we))))
            f4t = _fac4(sum(wh[i] * th[i] for i in range(len(wh))), sum(we[i] * te[i] for i in range(len(we))))
            w4 = _fit_4_w(c4 + [f4c], yc)
            pf[te_m] = _softmax(sum(w4[i] * t4[i] for i in range(len(t4))) + w4[-1] * f4t)
        ok = (np.argmax(pf[m], axis=1) == ym).astype(np.float64)
        ce_b = float(np.mean(-np.log2(np.clip(pf[m], 1e-12, 1.0)[ar, ym])))
        return pf, {"acc_10s": round(float(np.mean(ok)), 4), "acc_30s": round(_eval_30s(pf, y_all, trial_ids, win_pos), 4), "ce_bits": round(ce_b, 5)}

    d2 = lambda dc, dt, k: ({f: dc[f][k][:, 1] - dc[f][k][:, 0] for f in range(5)}, dt[k][:, 1] - dt[k][:, 0])
    s4 = lambda dc, dt, k="spk": ({f: dc[f][k] for f in range(5)}, dt[k])

    # Standalone WarmJoint audio-free
    p_wj_af, p_wj_ab, p_h1b = np.zeros((n_total, 4)), np.zeros((n_total, 4)), np.zeros((n_total, 4))
    for fnum in range(5):
        te_m = fold_of_win == fnum; ci = cal_by_fold[fnum]; yc = ci["y_spk"]
        p_wj_af[te_m] = _softmax(_fit_temp(j_cal[fnum]["joint"], yc) * j_te["joint"][te_m])
        p_h1b[te_m] = _softmax(_fit_temp(ci["eeg_lg"], yc) * eeg_outer[te_m])
        w4 = _fit_4_w([ci["eeg_lg"], j_cal[fnum]["joint"]], yc)
        p_wj_ab[te_m] = _softmax(w4[0] * eeg_outer[te_m] + w4[1] * j_te["joint"][te_m])

    # Full factorized stacks (strict 4-way split, ZERO calibration reuse!)
    c4_all = [s4(j_cal, j_te, "joint")[0], s4(e_cal, e_te)[0], s4(i_cal, i_te)[0], s4(r_cal, r_te)[0]]
    t4_all = [s4(j_cal, j_te, "joint")[1], s4(e_cal, e_te)[1], s4(i_cal, i_te)[1], s4(r_cal, r_te)[1]]
    ch_all = [d2(j_cal, j_te, "hemi")[0], d2(e_cal, e_te, "hemi")[0], d2(i_cal, i_te, "hemi")[0], d2(r_cal, r_te, "hemi")[0]]
    th_all = [d2(j_cal, j_te, "hemi")[1], d2(e_cal, e_te, "hemi")[1], d2(i_cal, i_te, "hemi")[1], d2(r_cal, r_te, "hemi")[1]]
    ce_all = [d2(j_cal, j_te, "ecc")[0], d2(e_cal, e_te, "ecc")[0], d2(i_cal, i_te, "ecc")[0], d2(r_cal, r_te, "ecc")[0]]
    te_all = [d2(j_cal, j_te, "ecc")[1], d2(e_cal, e_te, "ecc")[1], d2(i_cal, i_te, "ecc")[1], d2(r_cal, r_te, "ecc")[1]]

    _, res_af_ens = _eval_fac(False, c4_all, t4_all, ch_all, th_all, ce_all, te_all)
    p_full, res_full = _eval_fac(True, c4_all, t4_all, ch_all, th_all, ce_all, te_all)

    ok_h = (np.argmax(p_h1b[m], axis=1) == ym).astype(np.float64)
    ok_f = (np.argmax(p_full[m], axis=1) == ym).astype(np.float64)
    da, lo, hi = _boot_ci(ok_f - ok_h, gm)

    lines = [
        "# Stage 3.5: Warm-Started Joint Cross-Modal + 5-Seed Factorized Stack (Strict 4-Way Split)",
        "",
        f"- **Seeds**: `{args.seeds}` | **`zero_both` max |logit|**: `{zmax:.2e}` | **Split**: `52 tr / 12 inner_val / 16 cal (ONLY) / 20 test`",
        f"- **Pretrained Branch 5-seed Accs**: `BiEEG` = `{float(np.mean(np.argmax(e_te['spk'][m], axis=1) == ym)):.4f}` (hemi `{float(np.mean(np.argmax(e_te['hemi'][m], axis=1) == HEMI_OF_SPK[ym])):.4f}`) | `M1v2` = `{float(np.mean(np.argmax(i_te['spk'][m], axis=1) == ym)):.4f}` (hemi `{float(np.mean(np.argmax(i_te['hemi'][m], axis=1) == HEMI_OF_SPK[ym])):.4f}`)",
        "",
        "| Model | 10s Acc | 30s Acc | CE (bits) | Audio used? |",
        "|---|---:|---:|---:|---|",
        f"| `H1b_Causal_v2` *(ref)* | `{float(np.mean(ok_h)):.4f}` | `{_eval_30s(p_h1b, y_all, trial_ids, win_pos):.4f}` | — | Yes |",
        f"| `AUDIO_FREE_WarmJoint` (5-seed) | **`{float(np.mean(np.argmax(p_wj_af[m], axis=1) == ym)):.4f}`** | `{_eval_30s(p_wj_af, y_all, trial_ids, win_pos):.4f}` | `{float(np.mean(-np.log2(np.clip(p_wj_af[m], 1e-12, 1.0)[ar, ym]))):.5f}` | **NO** |",
        f"| `AUDIO_FREE_Ens_Factorized` | **`{res_af_ens['acc_10s']:.4f}`** | `{res_af_ens['acc_30s']:.4f}` | `{res_af_ens['ce_bits']:.5f}` | **NO** |",
        f"| `H1b + WarmJoint` (5-seed) | **`{float(np.mean(np.argmax(p_wj_ab[m], axis=1) == ym)):.4f}`** | **`{_eval_30s(p_wj_ab, y_all, trial_ids, win_pos):.4f}`** | `{float(np.mean(-np.log2(np.clip(p_wj_ab[m], 1e-12, 1.0)[ar, ym]))):.5f}` | Yes |",
        f"| **`STAGE3_5_FULL_FACTORIZED`** | **`{res_full['acc_10s']:.4f}`** | **`{res_full['acc_30s']:.4f}`** | **`{res_full['ce_bits']:.5f}`** | Yes |",
        "",
        f"- **Paired `STAGE3_5_FULL − H1b`**: **`{da:+.4f}`** (95% CI `[{lo:+.4f}, {hi:+.4f}]`)",
    ]
    md = "\n".join(lines)
    (out_dir / "STAGE_3_5_REPORT.md").write_text(md, encoding="utf-8")
    (out_dir / "stage3_5_summary.json").write_text(json.dumps({"full": res_full, "audio_free_ens": res_af_ens}, indent=2), encoding="utf-8")
    print(md)


if __name__ == "__main__":
    main()
