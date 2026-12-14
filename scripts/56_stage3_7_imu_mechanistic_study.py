"""Stage 3.7: EEG + IMU Mechanistic Study on the Locked 52/12/16/20 Stage 3.6 Split.

Decomposes which physical IMU channels (accelerometer gravity/tilt, dynamic linear
acceleration, angular velocity, integrated yaw) drive the Stage 3.6 multimodal gain,
and measures strictly causal lagged cross-correlation between head-turn angular
velocity (`omega_up`) and causal 8-12 Hz EEG alpha lateralization.
"""
from __future__ import annotations

import argparse
import copy
import csv
import importlib.util
import json
import logging
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
from typing import Any

import numpy as np
from scipy.signal import butter, sosfilt, sosfilt_zi
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data.causal_dataset_builder import _causal_cache_dir_name, build_causal_mode_b_dataset  # noqa: E402
from src.data.imu_sequence_builder import FAST_CHANNELS, SLOW_CHANNELS  # noqa: E402
from src.deployment.imu_streaming_preprocessor import FAST_V2_CHANNELS, SLOW_V2_CHANNELS  # noqa: E402
from src.deployment.stage3_6_fixture import build_synthetic_stage3_6_freeze_fixture  # noqa: E402
from src.deployment.stage3_6_streaming_runtime import compute_world_yaw_batch  # noqa: E402
from src.models.eeg_spatial_net import BilateralSpatialEEGNet, LEFT_CH_IDX, RIGHT_CH_IDX  # noqa: E402
from src.models.imu_dual_path_tcn import DualPathCausalIMUTCN  # noqa: E402
from src.models.joint_cross_modal_aad import JointTemporalCrossModalNet  # noqa: E402
from src.models.ref_c_aad import RefCAADModel  # noqa: E402
from src.deployment.h1b_runtime import FROZEN_H1B_CONFIG  # noqa: E402

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("stage3_7_mechanistic")


def _load_stage3_6_module() -> Any:
    path = REPO_ROOT / "scripts" / "54_stage3_6_confirmatory_audit_and_run.py"
    spec = importlib.util.spec_from_file_location("stage3_6_confirm_mod", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Failed to load Stage 3.6 module from {path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_S54 = _load_stage3_6_module()
_fit_bin_w = _S54._fit_bin_w
_fit_4_w = _S54._fit_4_w
_fit_temp = _S54._fit_temp
_fac4 = _S54._fac4
_marg = _S54._marg
_softmax = _S54._softmax
_seed_all = _S54._seed_all
_scales = _S54._scales
_pred3 = _S54._pred3
cluster_bootstrap_ci = _S54.cluster_bootstrap_ci
eval_30s_overlap_agg = _S54.eval_30s_overlap_agg
fit_eval_richeeg96_split_locked = _S54.fit_eval_richeeg96_split_locked
HEMI_OF_SPK = _S54.HEMI_OF_SPK
ECC_OF_SPK = _S54.ECC_OF_SPK


def _slow_idx(*names: str) -> tuple[int, ...]:
    return tuple(SLOW_V2_CHANNELS.index(n) for n in names)


def _fast_idx(*names: str) -> tuple[int, ...]:
    return tuple(FAST_V2_CHANNELS.index(n) for n in names)


_SLOW_VALID_IDX: tuple[int, ...] = _slow_idx("bias_valid", "sample_valid")
_FAST_VALID_IDX: tuple[int, ...] = _fast_idx("sample_valid")

IMU_ABLATION_GROUPS: dict[str, dict[str, tuple[int, ...]]] = {
    "IMU-1_acc_only": {
        "slow_idx": _slow_idx("grav_x", "grav_y", "grav_z", "pitch_rad", "roll_rad", "bias_valid", "sample_valid"),
        "fast_idx": _fast_idx("acc_dyn_x_s", "acc_dyn_y_s", "acc_dyn_z_s", "acc_dyn_mag_s", "sample_valid"),
    },
    "IMU-2_gyro_only": {
        "slow_idx": _slow_idx("rel_yaw_rad", "bias_valid", "sample_valid", "world_yaw_rad"),
        "fast_idx": _fast_idx(
            "gx_corr_s", "gy_corr_s", "gz_corr_s", "g_corr_mag_s",
            "ang_rate_diff_s", "sample_valid", "omega_up_s", "cum_abs_yaw_s",
        ),
    },
    "IMU-3_static_gravity_tilt": {
        "slow_idx": _slow_idx("grav_x", "grav_y", "grav_z", "pitch_rad", "roll_rad", "bias_valid", "sample_valid"),
        "fast_idx": _FAST_VALID_IDX,
    },
    "IMU-4_dynamic_acc_only": {
        "slow_idx": _SLOW_VALID_IDX,
        "fast_idx": _fast_idx("acc_dyn_x_s", "acc_dyn_y_s", "acc_dyn_z_s", "acc_dyn_mag_s", "sample_valid"),
    },
    "IMU-5_angular_vel_no_yaw": {
        "slow_idx": _SLOW_VALID_IDX,
        "fast_idx": _fast_idx("gx_corr_s", "gy_corr_s", "gz_corr_s", "g_corr_mag_s", "ang_rate_diff_s", "sample_valid", "omega_up_s"),
    },
    "IMU-6_integrated_yaw_only": {
        "slow_idx": _slow_idx("rel_yaw_rad", "bias_valid", "sample_valid", "world_yaw_rad"),
        "fast_idx": _fast_idx("sample_valid", "cum_abs_yaw_s"),
    },
    "IMU-7_all_21ch": {
        "slow_idx": tuple(range(len(SLOW_V2_CHANNELS))),
        "fast_idx": tuple(range(len(FAST_V2_CHANNELS))),
    },
}


def apply_imu_group_mask(
    slow: np.ndarray,
    fast: np.ndarray,
    group_name: str,
) -> tuple[np.ndarray, np.ndarray]:
    """Mask non-group IMU signal channels to 0.0 while keeping validity flags unmasked."""
    if group_name not in IMU_ABLATION_GROUPS:
        raise KeyError(f"Unknown IMU ablation group '{group_name}'. Expected one of {list(IMU_ABLATION_GROUPS)}")
    spec = IMU_ABLATION_GROUPS[group_name]
    s_idx = list(spec["slow_idx"])
    f_idx = list(spec["fast_idx"])

    s_out = np.zeros_like(slow, dtype=np.float32)
    f_out = np.zeros_like(fast, dtype=np.float32)
    if s_idx:
        s_out[..., s_idx] = slow[..., s_idx]
    if f_idx:
        f_out[..., f_idx] = fast[..., f_idx]
    # Always preserve validity flags slow[..., 6:8] and fast[..., 9]
    s_out[..., 6:8] = slow[..., 6:8]
    f_out[..., 9] = fast[..., 9]
    return s_out, f_out


def compute_causal_alpha_lateralization(
    eeg_w: np.ndarray,
    fs_hz: float = 64.0,
) -> np.ndarray:
    """Strictly causal 8-12 Hz alpha lateralization index `(P_L - P_R) / (P_L + P_R + 1e-8)`."""
    x = np.asarray(eeg_w, dtype=np.float64)
    if x.ndim == 2:
        x = x[np.newaxis, ...]
    if x.ndim != 3 or x.shape[2] < 6:
        raise ValueError(f"Expected EEG shape (N, T, >=6), got {eeg_w.shape}")

    n_win, n_t, n_ch = x.shape
    nyq = 0.5 * float(fs_hz)
    lo = float(np.clip(8.0 / nyq, 1e-4, 0.95))
    hi = float(np.clip(12.0 / nyq, lo + 1e-3, 0.99))
    sos = butter(4, [lo, hi], btype="bandpass", output="sos")
    zi_1d = sosfilt_zi(sos)  # (n_sections, 2)
    zi = zi_1d[:, None, :, None] * x[:, 0:1, :][None, ...]  # (n_sections, N, 2, C)
    bp, _ = sosfilt(sos, x, axis=1, zi=zi)

    sq = bp * bp
    cs = np.cumsum(sq, axis=1)
    win_len = max(1, int(round(1.0 * float(fs_hz))))
    box_sum = cs.copy()
    if win_len < n_t:
        box_sum[:, win_len:, :] = cs[:, win_len:, :] - cs[:, :-win_len, :]
    counts = np.minimum(np.arange(1, n_t + 1, dtype=np.float64), float(win_len))[None, :, None]
    power = box_sum / counts

    p_l = np.mean(power[:, :, list(LEFT_CH_IDX)], axis=2)
    p_r = np.mean(power[:, :, list(RIGHT_CH_IDX)], axis=2)
    ali = (p_l - p_r) / (p_l + p_r + 1e-8)
    return ali.astype(np.float32)


def _pearson_1d(x: np.ndarray, y: np.ndarray) -> float:
    if len(x) < 2:
        return 0.0
    xm = x - float(np.mean(x))
    ym = y - float(np.mean(y))
    denom = float(np.sqrt(np.sum(xm * xm) * np.sum(ym * ym)))
    if denom <= 1e-12:
        return 0.0
    return float(np.sum(xm * ym) / denom)


def compute_subject_lagged_eeg_imu_correlation(
    eeg_w: np.ndarray,
    omega_up: np.ndarray,
    subjects: np.ndarray,
    has_imu: np.ndarray,
    fs_hz: float = 64.0,
    max_lag_sec: float = 2.0,
) -> dict[str, Any]:
    """Compute per-subject lagged correlation between `omega_up(t)` and causal `ALI(t + lag)`."""
    ali = compute_causal_alpha_lateralization(eeg_w, fs_hz=fs_hz).astype(np.float64)
    omega = np.asarray(omega_up, dtype=np.float64)
    subj_arr = np.asarray(subjects)
    valid = np.asarray(has_imu, dtype=bool)

    n_t = ali.shape[1]
    max_lag = min(n_t - 2, max(1, int(round(float(max_lag_sec) * float(fs_hz)))))
    lags = np.arange(-max_lag, max_lag + 1, dtype=np.int64)
    lags_sec = (lags / float(fs_hz)).astype(np.float64)

    uniq_subj = sorted(np.unique(subj_arr[valid]).tolist())
    per_subject: dict[str, dict[str, Any]] = {}
    curves: list[np.ndarray] = []

    for s in uniq_subj:
        m_s = valid & (subj_arr == s)
        a_s = ali[m_s]
        w_s = omega[m_s]
        r_curve = np.zeros(len(lags), dtype=np.float64)
        for li, k in enumerate(lags):
            if k >= 0:
                x = w_s[:, : n_t - k].ravel()
                y = a_s[:, k:].ravel()
            else:
                m = -int(k)
                x = w_s[:, m:].ravel()
                y = a_s[:, : n_t - m].ravel()
            r_curve[li] = _pearson_1d(x, y)
        pk_idx = int(np.argmax(np.abs(r_curve)))
        z_idx = int(np.where(lags == 0)[0][0])
        per_subject[str(s)] = {
            "n_windows": int(np.sum(m_s)),
            "peak_lag_sec": float(lags_sec[pk_idx]),
            "peak_r": float(r_curve[pk_idx]),
            "zero_lag_r": float(r_curve[z_idx]),
            "r_curve": r_curve.tolist(),
        }
        curves.append(r_curve)

    if curves:
        mat = np.stack(curves, axis=0)
        mean_r = np.mean(mat, axis=0)
        std_r = np.std(mat, axis=0)
        sem_r = std_r / max(1.0, float(np.sqrt(len(curves))))
        pk_idx = int(np.argmax(np.abs(mean_r)))
        z_idx = int(np.where(lags == 0)[0][0])
        peak_lag_sec = float(lags_sec[pk_idx])
        peak_r = float(mean_r[pk_idx])
        zero_lag_r = float(mean_r[z_idx])
    else:
        mean_r = np.zeros(len(lags), dtype=np.float64)
        std_r = np.zeros(len(lags), dtype=np.float64)
        sem_r = np.zeros(len(lags), dtype=np.float64)
        peak_lag_sec = 0.0
        peak_r = 0.0
        zero_lag_r = 0.0

    return {
        "fs_hz": float(fs_hz),
        "max_lag_sec": float(max_lag_sec),
        "n_subjects": len(uniq_subj),
        "lags_samples": lags.tolist(),
        "lags_sec": lags_sec.tolist(),
        "mean_r": mean_r.tolist(),
        "std_r": std_r.tolist(),
        "sem_r": sem_r.tolist(),
        "peak_lag_sec": peak_lag_sec,
        "peak_r": peak_r,
        "zero_lag_r": zero_lag_r,
        "per_subject": per_subject,
    }


def _load_frozen_bieeg_and_h1b(
    *,
    freeze_dir: Path,
    manifest: dict[str, Any],
    eeg_all: np.ndarray,
    seeds: list[int],
    device: torch.device,
    bank: dict[str, Any] | None = None,
    qm_all: np.ndarray | None = None,
) -> dict[str, Any]:
    """Load frozen BiEEG checkpoints and H1b calibration/test logits from `freeze_dir`."""
    n_total = len(eeg_all)
    n_folds = len(manifest["folds"])
    nj = float(len(seeds))

    # 1. BiEEG from freeze_dir/checkpoints/joint_s{seed}/bieeg_fold_{f:02d}.pt
    e_cal = {
        f: {k: np.zeros((len(manifest["folds"][f]["calibration_gidx"]), 4 if k == "spk" else 2), dtype=np.float64) for k in ("spk", "hemi", "ecc")}
        for f in range(n_folds)
    }
    e_te = {k: np.zeros((n_total, 4 if k == "spk" else 2), dtype=np.float64) for k in ("spk", "hemi", "ecc")}
    bieeg_encoders: dict[tuple[int, int], dict[str, torch.Tensor]] = {}

    for js in seeds:
        for mf in manifest["folds"]:
            fnum = int(mf["fold"])
            cal_idx = np.asarray(mf["calibration_gidx"], dtype=np.int64)
            te_idx = np.asarray(mf["outer_test_gidx"], dtype=np.int64)
            cp = freeze_dir / "checkpoints" / f"joint_s{js}" / f"bieeg_fold_{fnum:02d}.pt"
            if not cp.exists():
                raise FileNotFoundError(f"Missing frozen BiEEG checkpoint: {cp}")
            net = BilateralSpatialEEGNet(hemi_dim=12, dropout=0.30).to(device)
            net.load_state_dict(torch.load(cp, map_location=device, weights_only=True), strict=True)
            net.eval()
            bieeg_encoders[(js, fnum)] = copy.deepcopy(net.hemi_encoder.state_dict())

            pc = _pred3(net, (eeg_all[cal_idx],), "eeg", device)
            pt = _pred3(net, (eeg_all[te_idx],), "eeg", device)
            for k in ("spk", "hemi", "ecc"):
                e_cal[fnum][k] += pc[k] / nj
                e_te[k][te_idx] += pt[k] / nj

    # 2. H1b 3-seed calibration & outer_test logits
    summary_p = freeze_dir / "stage3_6_confirmatory_summary.json"
    h1b_seeds = [42, 100, 2026]
    if summary_p.exists():
        h1b_seeds = [int(s) for s in json.loads(summary_p.read_text(encoding="utf-8")).get("h1b_seeds", h1b_seeds)]
    nh = float(len(h1b_seeds))

    h1b_cal = {f: np.zeros((len(manifest["folds"][f]["calibration_gidx"]), 4), dtype=np.float64) for f in range(n_folds)}
    h1b_te = np.zeros((n_total, 4), dtype=np.float64)

    worker_files_ok = all((freeze_dir / f"worker_h1b_s{hs}.npz").exists() for hs in h1b_seeds)
    if worker_files_ok:
        for hs in h1b_seeds:
            zh = np.load(freeze_dir / f"worker_h1b_s{hs}.npz", allow_pickle=True)
            h1b_te += zh["te_real"] / nh
            for fnum in range(n_folds):
                h1b_cal[fnum] += zh[f"cal_real_f{fnum}"] / nh
    else:
        oof_p = freeze_dir / "stage3_6_oof_predictions.npz"
        if oof_p.exists():
            h1b_te = np.load(oof_p, allow_pickle=True)["h1b_3seed_logits"].astype(np.float64)
        cand_src = qm_all
        if cand_src is None and bank is not None:
            cand_src = bank["cand_audio"]
        if cand_src is None:
            raise RuntimeError("Need `worker_h1b_s*.npz` or `qm_all`/`bank` to evaluate H1b calibration logits.")
        with torch.inference_mode():
            for hs in h1b_seeds:
                for mf in manifest["folds"]:
                    fnum = int(mf["fold"])
                    cal_idx = np.asarray(mf["calibration_gidx"], dtype=np.int64)
                    cp = freeze_dir / "checkpoints" / f"h1b_s{hs}" / f"fold_{fnum:02d}.pt"
                    m_h = RefCAADModel(
                        n_eeg_ch=FROZEN_H1B_CONFIG["n_eeg_ch"],
                        norm_mode=FROZEN_H1B_CONFIG["norm_mode"],
                        eeg_backbone=FROZEN_H1B_CONFIG["eeg_backbone"],
                        n_segments=FROZEN_H1B_CONFIG["n_segments"],
                        audio_n_bands=FROZEN_H1B_CONFIG["n_audio_bands"],
                    ).to(device)
                    m_h.load_state_dict(torch.load(cp, map_location=device, weights_only=True), strict=True)
                    m_h.eval()
                    perms = np.stack([np.random.default_rng(int(g)).permutation(4) for g in cal_idx], axis=0).astype(np.int64)
                    cands = np.take_along_axis(cand_src[cal_idx], perms[:, :, None, None], axis=1)
                    et = torch.from_numpy(eeg_all[cal_idx]).to(device)
                    ct = [torch.from_numpy(cands[:, k]).to(device) for k in range(4)]
                    pt = torch.from_numpy(perms).to(device)
                    sl = m_h(eeg=et, audio=ct, spk_of_slot=pt)["logits"].detach().cpu().numpy().astype(np.float64)
                    can = np.empty_like(sl)
                    can[np.arange(len(cal_idx))[:, None], perms] = sl
                    h1b_cal[fnum] += can / nh

    return {
        "e_cal": e_cal,
        "e_te": e_te,
        "bieeg_encoders": bieeg_encoders,
        "h1b_cal": h1b_cal,
        "h1b_te": h1b_te,
    }


def _train_group_5seed(
    *,
    group_name: str,
    eeg_all: np.ndarray,
    sv2_g: np.ndarray,
    fv2_g: np.ndarray,
    has_imu: np.ndarray,
    y_all: np.ndarray,
    manifest: dict[str, Any],
    bieeg_encoders: dict[tuple[int, int], dict[str, torch.Tensor]],
    seeds: list[int],
    device: torch.device,
    pre_ep_imu: int,
    ft_ep: int,
    patience: int,
    batch_size: int,
) -> dict[str, Any]:
    """Train 5-seed M1v2_g + WarmJoint_g (from frozen BiEEG) strictly on train_52 -> inner_val_12."""
    n_total = len(y_all)
    n_folds = len(manifest["folds"])
    nj = float(len(seeds))

    i_cal = {
        f: {k: np.zeros((len(manifest["folds"][f]["calibration_gidx"]), 4 if k == "spk" else 2), dtype=np.float64) for k in ("spk", "hemi", "ecc")}
        for f in range(n_folds)
    }
    j_cal = {
        f: {k: np.zeros((len(manifest["folds"][f]["calibration_gidx"]), 4 if k == "joint" else 2), dtype=np.float64) for k in ("joint", "hemi", "ecc")}
        for f in range(n_folds)
    }
    i_te = {k: np.zeros((n_total, 4 if k == "spk" else 2), dtype=np.float64) for k in ("spk", "hemi", "ecc")}
    j_te = {k: np.zeros((n_total, 4 if k == "joint" else 2), dtype=np.float64) for k in ("joint", "hemi", "ecc")}
    j_te_zero_imu = {k: np.zeros((n_total, 4 if k == "joint" else 2), dtype=np.float64) for k in ("joint", "hemi", "ecc")}

    use_amp = device.type == "cuda"
    if use_amp:
        torch.backends.cudnn.benchmark = True

    for s_idx, seed in enumerate(seeds, 1):
        t_seed = time.time()
        for mf in manifest["folds"]:
            fnum = int(mf["fold"])
            _seed_all(int(seed) + fnum * 1000)
            tr_idx = np.asarray(mf["train_gidx"], dtype=np.int64)
            iv_idx = np.asarray(mf["inner_val_gidx"], dtype=np.int64)
            cal_idx = np.asarray(mf["calibration_gidx"], dtype=np.int64)
            te_idx = np.asarray(mf["outer_test_gidx"], dtype=np.int64)

            tr_iv = tr_idx[has_imu[tr_idx]]
            iv_i = iv_idx[has_imu[iv_idx]]
            if len(tr_iv) == 0:
                tr_iv = tr_idx
            if len(iv_i) == 0:
                iv_i = iv_idx

            ss = _scales(sv2_g[tr_iv], (SLOW_CHANNELS.index("bias_valid"), SLOW_CHANNELS.index("sample_valid")))
            fs = _scales(fv2_g[tr_iv], (FAST_CHANNELS.index("sample_valid"),))

            def _sc(idx: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
                return (sv2_g[idx] / ss[None, None, :]).astype(np.float32), (fv2_g[idx] / fs[None, None, :]).astype(np.float32)

            s_tr, f_tr = _sc(tr_idx)
            s_iv, f_iv = _sc(iv_idx)
            s_ca, f_ca = _sc(cal_idx)
            s_te, f_te = _sc(te_idx)
            s_tr_i, f_tr_i = _sc(tr_iv)
            s_iv_i, f_iv_i = _sc(iv_i)

            yt_r, y_iv, y_ivi = y_all[tr_idx], y_all[iv_idx], y_all[iv_i]
            h_tr, h_iv, h_ca, h_te = [has_imu[x].astype(np.float32) for x in (tr_idx, iv_idx, cal_idx, te_idx)]

            # 1. Pretrain M1v2_g on train_52 ONLY (GPU-resident tensors: zero DataLoader/H2D overhead)
            imu_net = DualPathCausalIMUTCN(
                slow_in_ch=sv2_g.shape[-1], fast_in_ch=fv2_g.shape[-1], path_dim=16, embed_dim=16, dropout=0.30
            ).to(device)
            y_ti = y_all[tr_iv]
            s_tr_i_t = torch.from_numpy(s_tr_i).to(device)
            f_tr_i_t = torch.from_numpy(f_tr_i).to(device)
            m_tr_i_t = torch.ones(len(tr_iv), dtype=torch.float32, device=device)
            y_ti_t = torch.from_numpy(y_ti).to(device)
            h_ti_t = torch.from_numpy(HEMI_OF_SPK[y_ti]).to(device)
            e_ti_t = torch.from_numpy(ECC_OF_SPK[y_ti]).to(device)
            n_tr_i = len(tr_iv)

            s_iv_i_t = torch.from_numpy(s_iv_i).to(device)
            f_iv_i_t = torch.from_numpy(f_iv_i).to(device)
            m_iv_i_t = torch.ones(len(iv_i), dtype=torch.float32, device=device)
            y_ivi_t = torch.from_numpy(y_ivi).to(device)

            opt_i = torch.optim.AdamW(imu_net.parameters(), lr=1.5e-3, weight_decay=2e-2)
            sch_i = torch.optim.lr_scheduler.CosineAnnealingLR(opt_i, T_max=max(1, pre_ep_imu), eta_min=7.5e-5)
            scaler_i = torch.amp.GradScaler("cuda", enabled=use_amp)
            bce, bst, bad = float("inf"), copy.deepcopy(imu_net.state_dict()), 0
            for _ in range(pre_ep_imu):
                imu_net.train()
                perm_i = torch.randperm(n_tr_i, device=device)
                for b0 in range(0, n_tr_i, batch_size):
                    idx_b = perm_i[b0 : b0 + batch_size]
                    sb, fb, mb = s_tr_i_t[idx_b], f_tr_i_t[idx_b], m_tr_i_t[idx_b]
                    yb, hb, cb = y_ti_t[idx_b], h_ti_t[idx_b], e_ti_t[idx_b]
                    opt_i.zero_grad(set_to_none=True)
                    with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                        o = imu_net(sb, fb, has_imu=mb)
                        loss = F.cross_entropy(o["logits_spk"], yb, label_smoothing=0.05) + 0.3 * (
                            0.5 * F.cross_entropy(o["logits_hemi"], hb) + 0.5 * F.cross_entropy(o["logits_ecc"], cb)
                        )
                    scaler_i.scale(loss).backward()
                    scaler_i.unscale_(opt_i)
                    nn.utils.clip_grad_norm_(imu_net.parameters(), 1.0)
                    scaler_i.step(opt_i)
                    scaler_i.update()
                sch_i.step()
                imu_net.eval()
                with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                    iv_logits = imu_net(s_iv_i_t, f_iv_i_t, has_imu=m_iv_i_t)["logits_spk"]
                    ce = float(F.cross_entropy(iv_logits.float(), y_ivi_t).item() / np.log(2.0))
                if ce < bce - 1e-5:
                    bce, bst, bad = ce, copy.deepcopy(imu_net.state_dict()), 0
                else:
                    bad += 1
                    if bad >= patience:
                        break
            imu_net.load_state_dict(bst)
            imu_net.eval()

            # 2. Warm-start WarmJoint_g from frozen BiEEG encoder + M1v2_g (GPU-resident tensors)
            jnet = JointTemporalCrossModalNet(
                slow_in_ch=sv2_g.shape[-1], fast_in_ch=fv2_g.shape[-1], eeg_hemi_dim=12, imu_path_dim=16, token_dim=24, dropout=0.30
            ).to(device)
            jnet.eeg_hemi_enc.load_state_dict(bieeg_encoders[(seed, fnum)], strict=True)
            jnet.imu_slow_enc.load_state_dict(imu_net.slow_path.state_dict(), strict=True)
            jnet.imu_fast_enc.load_state_dict(imu_net.fast_path.state_dict(), strict=True)
            enc_params = list(jnet.eeg_hemi_enc.parameters()) + list(jnet.imu_slow_enc.parameters()) + list(jnet.imu_fast_enc.parameters())
            enc_ids = {id(pt) for pt in enc_params}
            head_params = [pt for pt in jnet.parameters() if id(pt) not in enc_ids]
            opt_j = torch.optim.AdamW([{"params": enc_params, "lr": 3e-4}, {"params": head_params, "lr": 1.5e-3}], weight_decay=2e-2)
            sch_j = torch.optim.lr_scheduler.CosineAnnealingLR(opt_j, T_max=max(1, ft_ep), eta_min=5e-5)
            scaler_j = torch.amp.GradScaler("cuda", enabled=use_amp)

            e_tr_t = torch.from_numpy(eeg_all[tr_idx]).to(device)
            s_tr_t = torch.from_numpy(s_tr).to(device)
            f_tr_t = torch.from_numpy(f_tr).to(device)
            m_tr_t = torch.from_numpy(h_tr).to(device)
            y_tr_t = torch.from_numpy(yt_r).to(device)
            hy_tr_t = torch.from_numpy(HEMI_OF_SPK[yt_r]).to(device)
            ey_tr_t = torch.from_numpy(ECC_OF_SPK[yt_r]).to(device)
            n_tr_j = len(tr_idx)

            e_iv_t = torch.from_numpy(eeg_all[iv_idx]).to(device)
            s_iv_t = torch.from_numpy(s_iv).to(device)
            f_iv_t = torch.from_numpy(f_iv).to(device)
            m_iv_t = torch.from_numpy(h_iv).to(device)
            y_iv_t = torch.from_numpy(y_iv).to(device)

            bce, bst, bad = float("inf"), copy.deepcopy(jnet.state_dict()), 0
            for _ in range(ft_ep):
                jnet.train()
                perm_j = torch.randperm(n_tr_j, device=device)
                for b0 in range(0, n_tr_j, batch_size):
                    idx_b = perm_j[b0 : b0 + batch_size]
                    eb, sb, fb, mb = e_tr_t[idx_b], s_tr_t[idx_b], f_tr_t[idx_b], m_tr_t[idx_b]
                    yb, hb, cb = y_tr_t[idx_b], hy_tr_t[idx_b], ey_tr_t[idx_b]
                    di = torch.rand(eb.shape[0], device=device) < 0.20
                    de = (torch.rand(eb.shape[0], device=device) < 0.15) & (~di)
                    opt_j.zero_grad(set_to_none=True)
                    with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                        o = jnet(eb * (~de).float().view(-1, 1, 1), sb, fb, has_imu=mb * (~di).float())
                        loss = F.cross_entropy(o["logits_joint"], yb, label_smoothing=0.05) + 0.25 * F.cross_entropy(o["logits_hemi"], hb) + 0.35 * F.cross_entropy(o["logits_ecc"], cb)
                        if torch.any(~de):
                            loss = loss + 0.15 * F.cross_entropy(o["logits_eeg_aux"][~de], yb[~de])
                        vi = mb * (~di).float() > 0.5
                        if torch.any(vi):
                            loss = loss + 0.15 * F.cross_entropy(o["logits_imu_aux"][vi], yb[vi])
                    scaler_j.scale(loss).backward()
                    scaler_j.unscale_(opt_j)
                    nn.utils.clip_grad_norm_(jnet.parameters(), 1.0)
                    scaler_j.step(opt_j)
                    scaler_j.update()
                sch_j.step()
                jnet.eval()
                with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                    iv_j_logits = jnet(e_iv_t, s_iv_t, f_iv_t, has_imu=m_iv_t)["logits_joint"]
                    ce = float(F.cross_entropy(iv_j_logits.float(), y_iv_t).item() / np.log(2.0))
                if ce < bce - 1e-5:
                    bce, bst, bad = ce, copy.deepcopy(jnet.state_dict()), 0
                else:
                    bad += 1
                    if bad >= patience:
                        break
            jnet.load_state_dict(bst)
            jnet.eval()

            ic = _pred3(imu_net, (s_ca, f_ca, h_ca), "imu", device)
            jc = _pred3(jnet, (eeg_all[cal_idx], s_ca, f_ca, h_ca), "joint", device)
            it = _pred3(imu_net, (s_te, f_te, h_te), "imu", device)
            jt = _pred3(jnet, (eeg_all[te_idx], s_te, f_te, h_te), "joint", device)
            jt_z = _pred3(jnet, (eeg_all[te_idx], np.zeros_like(s_te), np.zeros_like(f_te), np.zeros_like(h_te)), "joint", device)

            for k in ("spk", "hemi", "ecc"):
                i_cal[fnum][k] += ic[k] / nj
                i_te[k][te_idx] += it[k] / nj
            for k in ("joint", "hemi", "ecc"):
                j_cal[fnum][k] += jc[k] / nj
                j_te[k][te_idx] += jt[k] / nj
                j_te_zero_imu[k][te_idx] += jt_z[k] / nj
        logger.info("[%s] seed=%d (%d/%d) complete in %.1fs", group_name, seed, s_idx, len(seeds), time.time() - t_seed)

    logger.info("[%s] %d-seed training complete.", group_name, len(seeds))
    return {"i_cal": i_cal, "i_te": i_te, "j_cal": j_cal, "j_te": j_te, "j_te_zero_imu": j_te_zero_imu}


def _calibrate_and_eval_group(
    *,
    manifest: dict[str, Any],
    y_all: np.ndarray,
    has_imu: np.ndarray,
    trial_ids: np.ndarray,
    win_pos: np.ndarray,
    content_tid: np.ndarray,
    h1b_cal: dict[int, np.ndarray],
    h1b_te: np.ndarray,
    e_cal: dict[int, dict[str, np.ndarray]],
    e_te: dict[str, np.ndarray],
    r_cal: dict[int, dict[str, np.ndarray]],
    r_te: dict[str, np.ndarray],
    group_res: dict[str, Any],
    n_boot: int,
) -> dict[str, Any]:
    """Calibrate IMU-8 (`H1b_3Seed + WarmJoint_g + BiEEG + M1v2_g + RichEEG96`) on `calibration_16`."""
    n_total = len(y_all)
    i_cal, i_te = group_res["i_cal"], group_res["i_te"]
    j_cal, j_te = group_res["j_cal"], group_res["j_te"]
    j_te_z = group_res["j_te_zero_imu"]

    fold_params: dict[int, dict[str, Any]] = {}
    for mf in manifest["folds"]:
        fnum = int(mf["fold"])
        cal_idx = np.asarray(mf["calibration_gidx"], dtype=np.int64)
        yc = y_all[cal_idx]
        yh_c = HEMI_OF_SPK[yc].astype(np.float64)
        ye_c = ECC_OF_SPK[yc].astype(np.float64)

        ch_af = [x[fnum]["hemi"][:, 1] - x[fnum]["hemi"][:, 0] for x in (j_cal, e_cal, i_cal, r_cal)]
        ce_af = [x[fnum]["ecc"][:, 1] - x[fnum]["ecc"][:, 0] for x in (j_cal, e_cal, i_cal, r_cal)]
        hdc, edc = _marg(h1b_cal[fnum])
        ch_ab = [hdc] + ch_af
        ce_ab = [edc] + ce_af
        wh_ab, we_ab = _fit_bin_w(ch_ab, yh_c), _fit_bin_w(ce_ab, ye_c)
        f4c_ab = _fac4(sum(wh_ab[i] * ch_ab[i] for i in range(5)), sum(we_ab[i] * ce_ab[i] for i in range(5)))
        c4_ab = [h1b_cal[fnum], j_cal[fnum]["joint"], e_cal[fnum]["spk"], i_cal[fnum]["spk"], r_cal[fnum]["spk"], f4c_ab]
        w4_ab = _fit_4_w(c4_ab, yc)
        fold_params[fnum] = {"wh_ab": wh_ab, "we_ab": we_ab, "w4_ab": w4_ab}

    def _apply(j_d: dict[str, np.ndarray], i_d: dict[str, np.ndarray]) -> np.ndarray:
        p_full = np.zeros((n_total, 4), dtype=np.float64)
        for mf in manifest["folds"]:
            fnum = int(mf["fold"])
            te_idx = np.asarray(mf["outer_test_gidx"], dtype=np.int64)
            fp = fold_params[fnum]
            ht = h1b_te[te_idx]
            jt = j_d["joint"][te_idx]
            th_af = [x["hemi"][te_idx, 1] - x["hemi"][te_idx, 0] for x in (j_d, e_te, i_d, r_te)]
            te_af = [x["ecc"][te_idx, 1] - x["ecc"][te_idx, 0] for x in (j_d, e_te, i_d, r_te)]
            hdt, edt = _marg(ht)
            th_ab, te_ab = [hdt] + th_af, [edt] + te_af
            f4t_ab = _fac4(sum(fp["wh_ab"][k] * th_ab[k] for k in range(5)), sum(fp["we_ab"][k] * te_ab[k] for k in range(5)))
            t4_ab = [ht, jt, e_te["spk"][te_idx], i_d["spk"][te_idx], r_te["spk"][te_idx], f4t_ab]
            p_full[te_idx] = _softmax(sum(fp["w4_ab"][k] * t4_ab[k] for k in range(6)))
        return p_full

    probs_real = _apply(j_te, i_te)
    i_zero = {k: np.zeros_like(v) for k, v in i_te.items()}
    probs_zero_imu = _apply(j_te_z, i_zero)

    m = has_imu
    ym, gm = y_all[m], content_tid[m]
    ok_4 = (np.argmax(probs_real[m], axis=1) == ym).astype(np.float64)
    ok_h = ((probs_real[m, 2] + probs_real[m, 3] >= 0.5).astype(np.int64) == HEMI_OF_SPK[ym]).astype(np.float64)
    ok_e = ((probs_real[m, 0] + probs_real[m, 3] >= 0.5).astype(np.int64) == ECC_OF_SPK[ym]).astype(np.float64)
    ok_zero = (np.argmax(probs_zero_imu[m], axis=1) == ym).astype(np.float64)

    a4, l4, h4 = cluster_bootstrap_ci(ok_4, gm, n_boot=n_boot, seed=42)
    ah, lh, hh = cluster_bootstrap_ci(ok_h, gm, n_boot=n_boot, seed=43)
    ae, le, he = cluster_bootstrap_ci(ok_e, gm, n_boot=n_boot, seed=44)
    a30, ok30, idx30 = eval_30s_overlap_agg(probs_real, y_all, trial_ids, win_pos)
    _, l30, h30 = cluster_bootstrap_ci(ok30, content_tid[idx30], n_boot=n_boot, seed=45)

    # Branch accuracies (M1v2_g & WarmJoint_g)
    m1_a4, m1_l4, m1_h4 = cluster_bootstrap_ci((np.argmax(i_te["spk"][m], axis=1) == ym).astype(np.float64), gm, n_boot=n_boot, seed=51)
    m1_ah, m1_lh, m1_hh = cluster_bootstrap_ci((np.argmax(i_te["hemi"][m], axis=1) == HEMI_OF_SPK[ym]).astype(np.float64), gm, n_boot=n_boot, seed=52)
    m1_ae, m1_le, m1_he = cluster_bootstrap_ci((np.argmax(i_te["ecc"][m], axis=1) == ECC_OF_SPK[ym]).astype(np.float64), gm, n_boot=n_boot, seed=53)

    wj_a4, wj_l4, wj_h4 = cluster_bootstrap_ci((np.argmax(j_te["joint"][m], axis=1) == ym).astype(np.float64), gm, n_boot=n_boot, seed=61)
    wj_ah, wj_lh, wj_hh = cluster_bootstrap_ci((np.argmax(j_te["hemi"][m], axis=1) == HEMI_OF_SPK[ym]).astype(np.float64), gm, n_boot=n_boot, seed=62)
    wj_ae, wj_le, wj_he = cluster_bootstrap_ci((np.argmax(j_te["ecc"][m], axis=1) == ECC_OF_SPK[ym]).astype(np.float64), gm, n_boot=n_boot, seed=63)

    pos_acc: dict[str, float] = {}
    for wp in sorted(np.unique(win_pos).tolist()):
        mw = m & (win_pos == int(wp))
        pos_acc[f"pos_{int(wp)}"] = round(float(np.mean(np.argmax(probs_real[mw], axis=1) == y_all[mw])), 4) if np.any(mw) else float("nan")

    return {
        "probs_real": probs_real,
        "probs_zero_imu": probs_zero_imu,
        "ok_4": ok_4,
        "ok_zero": ok_zero,
        "imu8": {
            "acc_4spk": round(a4, 4),
            "ci95_4spk": [round(l4, 4), round(h4, 4)],
            "acc_hemi": round(ah, 4),
            "ci95_hemi": [round(lh, 4), round(hh, 4)],
            "acc_ecc": round(ae, 4),
            "ci95_ecc": [round(le, 4), round(he, 4)],
            "acc_30s_agg": round(a30, 4),
            "ci95_30s_agg": [round(l30, 4), round(h30, 4)],
            "acc_zero_imu": round(float(np.mean(ok_zero)), 4),
            "pos_acc": pos_acc,
        },
        "m1v2": {
            "acc_4spk": round(m1_a4, 4), "ci95_4spk": [round(m1_l4, 4), round(m1_h4, 4)],
            "acc_hemi": round(m1_ah, 4), "ci95_hemi": [round(m1_lh, 4), round(m1_hh, 4)],
            "acc_ecc": round(m1_ae, 4), "ci95_ecc": [round(m1_le, 4), round(m1_he, 4)],
        },
        "warmjoint": {
            "acc_4spk": round(wj_a4, 4), "ci95_4spk": [round(wj_l4, 4), round(wj_h4, 4)],
            "acc_hemi": round(wj_ah, 4), "ci95_hemi": [round(wj_lh, 4), round(wj_hh, 4)],
            "acc_ecc": round(wj_ae, 4), "ci95_ecc": [round(wj_le, 4), round(wj_he, 4)],
        },
    }


def _write_outputs(
    *,
    out_dir: Path,
    groups: list[str],
    group_metrics: dict[str, Any],
    lagged_corr: dict[str, Any],
    summary: dict[str, Any],
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "stage3_7_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # stage3_7_group_metrics.csv
    csv_p = out_dir / "stage3_7_group_metrics.csv"
    fieldnames = [
        "group",
        "imu8_acc_4spk", "imu8_ci95_lo", "imu8_ci95_hi",
        "imu8_acc_hemi", "imu8_acc_ecc", "imu8_acc_30s_agg",
        "imu8_acc_zero_imu",
        "delta_vs_zero_imu", "ci95_vs_zero_lo", "ci95_vs_zero_hi",
        "delta_vs_imu7", "ci95_vs_imu7_lo", "ci95_vs_imu7_hi",
        "m1v2_acc_4spk", "m1v2_acc_hemi", "m1v2_acc_ecc",
        "warmjoint_acc_4spk", "warmjoint_acc_hemi", "warmjoint_acc_ecc",
        "pos_0", "pos_1", "pos_2", "pos_3", "pos_4",
    ]
    with open(csv_p, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for g in groups:
            gm = group_metrics[g]
            i8 = gm["imu8"]
            m1 = gm["m1v2"]
            wj = gm["warmjoint"]
            dz = gm["delta_vs_zero_imu"]
            d7 = gm["delta_vs_imu7"]
            row = {
                "group": g,
                "imu8_acc_4spk": i8["acc_4spk"],
                "imu8_ci95_lo": i8["ci95_4spk"][0],
                "imu8_ci95_hi": i8["ci95_4spk"][1],
                "imu8_acc_hemi": i8["acc_hemi"],
                "imu8_acc_ecc": i8["acc_ecc"],
                "imu8_acc_30s_agg": i8["acc_30s_agg"],
                "imu8_acc_zero_imu": i8["acc_zero_imu"],
                "delta_vs_zero_imu": dz["delta"],
                "ci95_vs_zero_lo": dz["ci95_content"][0],
                "ci95_vs_zero_hi": dz["ci95_content"][1],
                "delta_vs_imu7": d7["delta"],
                "ci95_vs_imu7_lo": d7["ci95_content"][0],
                "ci95_vs_imu7_hi": d7["ci95_content"][1],
                "m1v2_acc_4spk": m1["acc_4spk"],
                "m1v2_acc_hemi": m1["acc_hemi"],
                "m1v2_acc_ecc": m1["acc_ecc"],
                "warmjoint_acc_4spk": wj["acc_4spk"],
                "warmjoint_acc_hemi": wj["acc_hemi"],
                "warmjoint_acc_ecc": wj["acc_ecc"],
            }
            for p_idx in range(5):
                row[f"pos_{p_idx}"] = i8["pos_acc"].get(f"pos_{p_idx}", "")
            w.writerow(row)

    # stage3_7_lagged_corr.csv
    lag_csv = out_dir / "stage3_7_lagged_corr.csv"
    with open(lag_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["lag_samples", "lag_sec", "mean_r", "std_r", "sem_r"])
        w.writeheader()
        for ls, lt, mr, sr, er in zip(
            lagged_corr["lags_samples"],
            lagged_corr["lags_sec"],
            lagged_corr["mean_r"],
            lagged_corr["std_r"],
            lagged_corr["sem_r"],
        ):
            w.writerow({"lag_samples": ls, "lag_sec": lt, "mean_r": mr, "std_r": sr, "sem_r": er})

    # STAGE_3_7_IMU_MECHANISTIC_REPORT.md
    lines = [
        "# Stage 3.7: EEG + IMU Mechanistic Study Report",
        "",
        f"- **Protocol**: Locked 52/12/16/20 Stage 3.6 split (`synthetic_smoke={summary['synthetic_smoke']}`)",
        f"- **Seeds**: `{summary['seeds']}`",
        f"- **Lagged EEG-IMU Coupling (`omega_up` vs causal 8-12 Hz ALI)**: "
        f"peak `r = {lagged_corr['peak_r']:.4f}` at `lag = {lagged_corr['peak_lag_sec']:+.3f}s` "
        f"(zero-lag `r = {lagged_corr['zero_lag_r']:.4f}`, `n_subjects = {lagged_corr['n_subjects']}`).",
        "",
        "## Physical IMU Ablation Groups (Outer Test, `has_imu=True`)",
        "",
        "| Group | IMU-8 4-Spk | Hemi | Ecc | 30s Agg | Delta vs Zero-IMU (95% CI) | Delta vs IMU-7 (95% CI) | M1v2 4-Spk | WarmJoint 4-Spk |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for g in groups:
        gm = group_metrics[g]
        i8 = gm["imu8"]
        dz = gm["delta_vs_zero_imu"]
        d7 = gm["delta_vs_imu7"]
        m1 = gm["m1v2"]
        wj = gm["warmjoint"]
        lines.append(
            f"| `{g}` | {i8['acc_4spk']:.4f} | {i8['acc_hemi']:.4f} | {i8['acc_ecc']:.4f} | "
            f"{i8['acc_30s_agg']:.4f} | {dz['delta']:+.4f} [{dz['ci95_content'][0]:+.4f}, {dz['ci95_content'][1]:+.4f}] | "
            f"{d7['delta']:+.4f} [{d7['ci95_content'][0]:+.4f}, {d7['ci95_content'][1]:+.4f}] | "
            f"{m1['acc_4spk']:.4f} | {wj['acc_4spk']:.4f} |"
        )
    lines.append("")
    (out_dir / "STAGE_3_7_IMU_MECHANISTIC_REPORT.md").write_text("\n".join(lines), encoding="utf-8")


def main(argv: list[str] | None = None) -> None:
    t0 = time.time()
    p = argparse.ArgumentParser(description="Stage 3.7 EEG + IMU Mechanistic Study")
    p.add_argument("--freeze-dir", type=Path, default=Path("results/stage3_6_confirmatory"))
    p.add_argument("--imu-seq-npz", type=Path, default=Path("cache/imu_seq_64hz.npz"))
    p.add_argument("--cache-dir", type=Path, default=Path("cache"))
    p.add_argument("--out-dir", type=Path, default=Path("results/stage3_7_mechanistic"))
    p.add_argument("--seeds", type=int, nargs="+", default=[42, 100, 2026, 7, 123])
    p.add_argument("--pre-ep-imu", type=int, default=38)
    p.add_argument("--ft-ep", type=int, default=28)
    p.add_argument("--patience", type=int, default=8)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--n-boot", type=int, default=2000)
    p.add_argument("--groups", type=str, nargs="*", default=None)
    p.add_argument("--synthetic-smoke", action="store_true")
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--worker-out-json", type=Path, default=None)
    args = p.parse_args(argv)

    groups = list(args.groups) if args.groups else list(IMU_ABLATION_GROUPS.keys())
    for g in groups:
        if g not in IMU_ABLATION_GROUPS:
            raise ValueError(f"Unknown group '{g}'. Valid groups: {list(IMU_ABLATION_GROUPS)}")

    device = torch.device(args.device)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if (
        args.worker_out_json is None
        and not args.synthetic_smoke
        and device.type == "cuda"
        and args.device == "cuda"
        and torch.cuda.device_count() >= 2
        and len(groups) >= 2
    ):
        n_gpus = min(torch.cuda.device_count(), len(groups))
        logger.info("Detected %d CUDA GPUs; running %d ablation groups in parallel across GPUs.", n_gpus, len(groups))
        w_dir = Path(tempfile.mkdtemp(prefix="stage3_7_gpu_workers_"))
        procs: list[tuple[int, Path, subprocess.Popen[str]]] = []
        for gi in range(n_gpus):
            sub_groups = groups[gi::n_gpus]
            w_json = w_dir / f"worker_gpu{gi}.json"
            cmd = [
                sys.executable,
                "-u",
                str(Path(__file__).resolve()),
                "--freeze-dir", str(args.freeze_dir),
                "--imu-seq-npz", str(args.imu_seq_npz),
                "--cache-dir", str(args.cache_dir),
                "--out-dir", str(out_dir),
                "--seeds", *[str(s) for s in args.seeds],
                "--pre-ep-imu", str(args.pre_ep_imu),
                "--ft-ep", str(args.ft_ep),
                "--patience", str(args.patience),
                "--batch-size", str(args.batch_size),
                "--n-boot", str(args.n_boot),
                "--groups", *sub_groups,
                "--device", "cuda",
                "--worker-out-json", str(w_json),
            ]
            env = dict(os.environ)
            env["CUDA_VISIBLE_DEVICES"] = str(gi)
            procs.append((gi, w_json, subprocess.Popen(cmd, env=env)))
        for gi, _, proc in procs:
            rc = proc.wait()
            if rc != 0:
                raise RuntimeError(f"GPU worker {gi} failed with exit code {rc}")
        raw_evals: dict[str, dict[str, Any]] = {}
        lagged_corr: dict[str, Any] = {}
        gm_clusters: np.ndarray | None = None
        for gi, w_json, _ in procs:
            payload = json.loads(w_json.read_text(encoding="utf-8"))
            if gi == 0:
                lagged_corr = payload["lagged_corr"]
                gm_clusters = np.asarray(payload["gm_clusters"], dtype=str)
            for g, ev in payload["raw_evals"].items():
                raw_evals[g] = {
                    "imu8": ev["imu8"],
                    "m1v2": ev["m1v2"],
                    "warmjoint": ev["warmjoint"],
                    "ok_4": np.asarray(ev["ok_4"], dtype=np.float64),
                    "ok_zero": np.asarray(ev["ok_zero"], dtype=np.float64),
                }
        assert gm_clusters is not None
        manifest = json.loads((Path(args.freeze_dir) / "split_manifest_52_12_16_20.json").read_text(encoding="utf-8"))
        ref_imu7_ok = raw_evals["IMU-7_all_21ch"]["ok_4"] if "IMU-7_all_21ch" in raw_evals else raw_evals[groups[-1]]["ok_4"]
        group_metrics: dict[str, Any] = {}
        for g in groups:
            ev = raw_evals[g]
            dz, ldz, hdz = cluster_bootstrap_ci(ev["ok_4"] - ev["ok_zero"], gm_clusters, n_boot=int(args.n_boot), seed=71)
            d7, ld7, hd7 = cluster_bootstrap_ci(ev["ok_4"] - ref_imu7_ok, gm_clusters, n_boot=int(args.n_boot), seed=72)
            group_metrics[g] = {
                "imu8": ev["imu8"],
                "m1v2": ev["m1v2"],
                "warmjoint": ev["warmjoint"],
                "delta_vs_zero_imu": {"delta": round(dz, 4), "ci95_content": [round(ldz, 4), round(hdz, 4)]},
                "delta_vs_imu7": {"delta": round(d7, 4), "ci95_content": [round(ld7, 4), round(hd7, 4)]},
            }
        summary = {
            "protocol": manifest.get("protocol", "Stage3_7_IMU_Mechanistic"),
            "synthetic_smoke": False,
            "elapsed_sec": round(time.time() - t0, 2),
            "seeds": list(args.seeds),
            "groups": groups,
            "group_metrics": group_metrics,
            "lagged_corr_summary": {
                "fs_hz": lagged_corr["fs_hz"],
                "max_lag_sec": lagged_corr["max_lag_sec"],
                "n_subjects": lagged_corr["n_subjects"],
                "peak_lag_sec": lagged_corr["peak_lag_sec"],
                "peak_r": lagged_corr["peak_r"],
                "zero_lag_r": lagged_corr["zero_lag_r"],
            },
        }
        _write_outputs(out_dir=out_dir, groups=groups, group_metrics=group_metrics, lagged_corr=lagged_corr, summary=summary)
        logger.info("Stage 3.7 (multi-GPU) complete in %.1fs -> %s", time.time() - t0, out_dir)
        return

    qm_all: np.ndarray | None = None
    bank: dict[str, Any] | None = None
    if args.synthetic_smoke:
        fix_dir = Path(tempfile.mkdtemp(prefix="stage3_7_synth_"))
        fix = build_synthetic_stage3_6_freeze_fixture(
            fix_dir,
            n_subjects=2,
            n_contents=20,
            h1b_seeds=(42,),
            joint_seeds=tuple(args.seeds),
        )
        freeze_dir = Path(fix["freeze_dir"])
        eeg_all = fix["ref_eeg_w"].astype(np.float32)
        y_all = fix["y_all"].astype(np.int64)
        subjects = fix["subjects"].astype(np.int64)
        content_tid = fix["content_tid"].astype(str)
        trial_ids = fix["trial_ids"].astype(np.int64)
        win_pos = fix["win_pos"].astype(np.int64)
        has_imu = fix["ref_has_imu"].astype(bool)
        sv2 = fix["ref_imu_sv2"].astype(np.float32)
        fv2 = fix["ref_imu_fv2"].astype(np.float32)
        qm_all = fix["ref_qmatch"].astype(np.float32)
    else:
        freeze_dir = Path(args.freeze_dir)
        cache_dir = Path(args.cache_dir)
        summary_p = freeze_dir / "stage3_6_confirmatory_summary.json"
        h1b_seeds = [42, 100, 2026]
        if summary_p.exists():
            h1b_seeds = [int(s) for s in json.loads(summary_p.read_text(encoding="utf-8")).get("h1b_seeds", h1b_seeds)]
        worker_files_ok = all((freeze_dir / f"worker_h1b_s{hs}.npz").exists() for hs in h1b_seeds)
        full_cache_dir = cache_dir / _causal_cache_dir_name(
            "temporal_6ch_fc_cp", "good_subset_car", "legacy", "rolling_30s", 0.5, 500.0, include_audio=True
        )
        full_cache_ready = full_cache_dir.exists() and len(list(full_cache_dir.glob("*.npz"))) >= 1600
        if worker_files_ok and not full_cache_ready:
            logger.info(
                "Frozen worker_h1b_s*.npz found in %s and full audio+EEG cache not yet complete; "
                "loading EEG-only causal Mode B windows (skipping 4-speaker Gammatone audio).",
                freeze_dir,
            )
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
                include_audio=False,
            )
            win_content = _S54.content_per_window(data).astype(str)
            win_subjects = _S54.subject_per_window(data).astype(np.int64)
            z_imu = np.load(Path(args.imu_seq_npz), allow_pickle=True)
            has_imu = z_imu["has_imu"].astype(bool)
            trial_ids = z_imu["trial_id_num"].astype(np.int64)
            win_pos = z_imu["win_pos"].astype(np.int64)
            imu_subj = z_imu["subject"].astype(np.int64)
            imu_ctid = z_imu["content_tid"].astype(str)
            imu_att = (z_imu["attended_speaker"] if "attended_speaker" in z_imu else z_imu["att_spk"]).astype(np.int64)
            assert np.array_equal(win_subjects, imu_subj), "EEG vs IMU window subject alignment mismatch!"
            assert np.array_equal(win_content, imu_ctid), "EEG vs IMU window content_tid alignment mismatch!"
            assert np.array_equal(data["att_idxs"].astype(np.int64), imu_att), "EEG vs IMU attended speaker mismatch!"
            eeg_all = data["eeg"].astype(np.float32)
            y_all = data["att_idxs"].astype(np.int64)
            subjects = win_subjects
            content_tid = win_content
            bank = None
        else:
            bundle = _S54._load_causal_b2_and_imu(cache_dir, Path(args.imu_seq_npz), None)
            eeg_all = bundle["eeg_all"]
            y_all = bundle["y_all"]
            subjects = bundle["subjects"]
            content_tid = bundle["content_tid"]
            trial_ids = bundle["trial_ids"]
            win_pos = bundle["win_pos"]
            has_imu = bundle["has_imu"]
            z_imu = np.load(Path(args.imu_seq_npz), allow_pickle=True)
            bank = bundle["bank"]
        sv2, fv2 = compute_world_yaw_batch(
            z_imu["slow"].astype(np.float32),
            z_imu["fast"].astype(np.float32),
            has_imu,
            trial_ids,
            win_pos,
        )

    manifest_path = freeze_dir / "split_manifest_52_12_16_20.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"Missing locked split manifest: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    # 1. Lagged EEG-IMU cross-correlation on omega_up
    omega_up_idx = FAST_V2_CHANNELS.index("omega_up_s")
    lagged_corr = compute_subject_lagged_eeg_imu_correlation(
        eeg_w=eeg_all,
        omega_up=fv2[..., omega_up_idx],
        subjects=subjects,
        has_imu=has_imu,
        fs_hz=64.0,
        max_lag_sec=2.0,
    )

    # 2. Load frozen BiEEG, H1b, and RichEEG96
    frozen = _load_frozen_bieeg_and_h1b(
        freeze_dir=freeze_dir,
        manifest=manifest,
        eeg_all=eeg_all,
        seeds=list(args.seeds),
        device=device,
        bank=bank,
        qm_all=qm_all,
    )
    rich_res = fit_eval_richeeg96_split_locked(eeg_all, y_all, manifest)

    # 3. Train & evaluate each IMU ablation group (with incremental group cache)
    raw_evals: dict[str, dict[str, Any]] = {}
    seed_tag = "_".join(str(s) for s in args.seeds)
    gcache_dir = out_dir / "group_cache"
    for g in groups:
        gcache_p = gcache_dir / f"{g}_s{seed_tag}.json"
        if not args.synthetic_smoke and gcache_p.exists():
            cached_ev = json.loads(gcache_p.read_text(encoding="utf-8"))
            raw_evals[g] = {
                "imu8": cached_ev["imu8"],
                "m1v2": cached_ev["m1v2"],
                "warmjoint": cached_ev["warmjoint"],
                "ok_4": np.asarray(cached_ev["ok_4"], dtype=np.float64),
                "ok_zero": np.asarray(cached_ev["ok_zero"], dtype=np.float64),
            }
            logger.info("[%s] Loaded from group cache -> %s", g, gcache_p)
            continue
        sv2_g, fv2_g = apply_imu_group_mask(sv2, fv2, g)
        tr_res = _train_group_5seed(
            group_name=g,
            eeg_all=eeg_all,
            sv2_g=sv2_g,
            fv2_g=fv2_g,
            has_imu=has_imu,
            y_all=y_all,
            manifest=manifest,
            bieeg_encoders=frozen["bieeg_encoders"],
            seeds=list(args.seeds),
            device=device,
            pre_ep_imu=int(args.pre_ep_imu),
            ft_ep=int(args.ft_ep),
            patience=int(args.patience),
            batch_size=int(args.batch_size),
        )
        ev_g = _calibrate_and_eval_group(
            manifest=manifest,
            y_all=y_all,
            has_imu=has_imu,
            trial_ids=trial_ids,
            win_pos=win_pos,
            content_tid=content_tid,
            h1b_cal=frozen["h1b_cal"],
            h1b_te=frozen["h1b_te"],
            e_cal=frozen["e_cal"],
            e_te=frozen["e_te"],
            r_cal=rich_res["cal"],
            r_te=rich_res["te"]["real"],
            group_res=tr_res,
            n_boot=int(args.n_boot),
        )
        raw_evals[g] = ev_g
        if not args.synthetic_smoke:
            gcache_dir.mkdir(parents=True, exist_ok=True)
            gcache_p.write_text(
                json.dumps(
                    {
                        "imu8": ev_g["imu8"],
                        "m1v2": ev_g["m1v2"],
                        "warmjoint": ev_g["warmjoint"],
                        "ok_4": ev_g["ok_4"].tolist(),
                        "ok_zero": ev_g["ok_zero"].tolist(),
                    }
                ),
                encoding="utf-8",
            )

    # 4. If running as a multi-GPU worker, serialize raw_evals + lagged_corr and return early
    gm_clusters = content_tid[has_imu]
    if args.worker_out_json is not None:
        serial_evals = {
            g: {
                "imu8": ev["imu8"],
                "m1v2": ev["m1v2"],
                "warmjoint": ev["warmjoint"],
                "ok_4": ev["ok_4"].tolist(),
                "ok_zero": ev["ok_zero"].tolist(),
            }
            for g, ev in raw_evals.items()
        }
        args.worker_out_json.parent.mkdir(parents=True, exist_ok=True)
        args.worker_out_json.write_text(
            json.dumps({"raw_evals": serial_evals, "lagged_corr": lagged_corr, "gm_clusters": gm_clusters.tolist()}),
            encoding="utf-8",
        )
        logger.info("GPU worker wrote %d groups -> %s", len(raw_evals), args.worker_out_json)
        return

    # 5. Paired 95% content-cluster CIs vs Zero-IMU and vs IMU-7
    ref_imu7_ok = raw_evals["IMU-7_all_21ch"]["ok_4"] if "IMU-7_all_21ch" in raw_evals else raw_evals[groups[-1]]["ok_4"]
    group_metrics: dict[str, Any] = {}
    for g in groups:
        ev = raw_evals[g]
        dz, ldz, hdz = cluster_bootstrap_ci(ev["ok_4"] - ev["ok_zero"], gm_clusters, n_boot=int(args.n_boot), seed=71)
        d7, ld7, hd7 = cluster_bootstrap_ci(ev["ok_4"] - ref_imu7_ok, gm_clusters, n_boot=int(args.n_boot), seed=72)
        group_metrics[g] = {
            "imu8": ev["imu8"],
            "m1v2": ev["m1v2"],
            "warmjoint": ev["warmjoint"],
            "delta_vs_zero_imu": {"delta": round(dz, 4), "ci95_content": [round(ldz, 4), round(hdz, 4)]},
            "delta_vs_imu7": {"delta": round(d7, 4), "ci95_content": [round(ld7, 4), round(hd7, 4)]},
        }

    summary = {
        "protocol": manifest.get("protocol", "Stage3_7_IMU_Mechanistic"),
        "synthetic_smoke": bool(args.synthetic_smoke),
        "elapsed_sec": round(time.time() - t0, 2),
        "seeds": list(args.seeds),
        "groups": groups,
        "group_metrics": group_metrics,
        "lagged_corr_summary": {
            "fs_hz": lagged_corr["fs_hz"],
            "max_lag_sec": lagged_corr["max_lag_sec"],
            "n_subjects": lagged_corr["n_subjects"],
            "peak_lag_sec": lagged_corr["peak_lag_sec"],
            "peak_r": lagged_corr["peak_r"],
            "zero_lag_r": lagged_corr["zero_lag_r"],
        },
    }
    _write_outputs(
        out_dir=out_dir,
        groups=groups,
        group_metrics=group_metrics,
        lagged_corr=lagged_corr,
        summary=summary,
    )
    logger.info("Stage 3.7 complete in %.1fs -> %s", time.time() - t0, out_dir)


if __name__ == "__main__":
    main()
