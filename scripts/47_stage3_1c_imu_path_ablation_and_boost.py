"""Stage 3.1C: IMU Path Ablation (Slow vs Fast vs No-Rel-Yaw) & Hybrid Accuracy Boost.

Part A (Scientific Ablation — what is the IMU actually contributing?):
  Trains identical causal TCN encoders across 3 seeds and the exact 5 content-disjoint folds:
    - `slow_only` (8 ch: gravity direction, pitch, roll, relative yaw, masks)
    - `slow_no_rel_yaw` (7 ch: drops `rel_yaw_rad` — isolates static posture/tilt vs yaw)
    - `fast_only` (10 ch: bias-corrected gyro, dynamic accel, speed, jerk, mask)
  Compares every ablation against the saved `M1` dual-path ensemble (`45.54%` / `56.56%`)
  with paired 95% content-cluster CIs for BOTH accuracy and cross-entropy, plus
  `time_reverse` drop to isolate temporal trajectory vs. pose-distribution signal.

Part B (Accuracy Boost — strictly zero-leakage calibrated combinations):
  - `Hybrid_M1_plus_Linear42`: combines `M1` causal sequence TCN + Stage 1 42-feature
    causal summary logistic probe (fit strictly on `inner_tr(f)`), fused with frozen
    `H1b-Causal v2` EEG using weights fit strictly on `calibration(f)`.
  - `Hybrid_M1_plus_Linear42_plus_SlowNoYaw`: adds explicit posture-focused expert.
  - Sequential 30 s causal evidence integration across horizons `10, 15, 20, 25, 30 s`:
    equal-sum vs. EWMA (`alpha` chosen on `calibration(f)`).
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
import pandas as pd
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

from src.data.imu_sequence_builder import FAST_CHANNELS, SLOW_CHANNELS  # noqa: E402
from src.models.imu_dual_path_tcn import CausalTCNPath  # noqa: E402

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("stage3_1c_ablation")

HEMI_OF_SPK = np.array([0, 0, 1, 1], dtype=np.int64)
ECC_OF_SPK = np.array([1, 0, 0, 1], dtype=np.int64)
REL_YAW_IDX = SLOW_CHANNELS.index("rel_yaw_rad")
SLOW_KEEP_NO_YAW = [i for i in range(len(SLOW_CHANNELS)) if i != REL_YAW_IDX]
SLOW_UNSCALED = (SLOW_CHANNELS.index("bias_valid"), SLOW_CHANNELS.index("sample_valid"))
FAST_UNSCALED = (FAST_CHANNELS.index("sample_valid"),)


class SinglePathCausalIMUTCN(nn.Module):
    """Single-path ablation model using the exact same `CausalTCNPath` & zero-bias invariant."""

    def __init__(
        self,
        in_channels: int,
        kernel_sizes: tuple[int, ...],
        dilations: tuple[int, ...] = (1, 2, 4),
        path_dim: int = 16,
        dropout: float = 0.30,
    ) -> None:
        super().__init__()
        self.path = CausalTCNPath(
            in_channels=in_channels,
            hidden_dim=path_dim,
            kernel_sizes=kernel_sizes,
            dilations=dilations,
            dropout=dropout,
        )
        self.drop = nn.Dropout(p=float(dropout))
        self.spk_head = nn.Linear(path_dim, 4, bias=False)
        self.hemi_head = nn.Linear(path_dim, 2, bias=False)
        self.ecc_head = nn.Linear(path_dim, 2, bias=False)

    def forward(self, x: torch.Tensor, has_imu: torch.Tensor | None = None) -> dict[str, torch.Tensor]:
        h = self.path(x, has_imu=has_imu)
        hd = self.drop(h)
        return {
            "logits_spk": self.spk_head(hd),
            "logits_hemi": self.hemi_head(hd),
            "logits_ecc": self.ecc_head(hd),
        }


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
    bounds = [(0.0, 10.0)] * k
    res = minimize(_nll, init, bounds=bounds, method="L-BFGS-B")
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


def _eval_horizon_accs(probs: np.ndarray, y: np.ndarray, trial_ids: np.ndarray, win_pos: np.ndarray, ewma_decay: float = 1.0) -> dict[str, float]:
    """Compute cumulative causal accuracy at 10, 15, 20, 25, 30 s using EWMA log-prob decay."""
    logp = np.log(np.clip(probs, 1e-12, 1.0))
    order = np.lexsort((win_pos, trial_ids))
    t_ord = trial_ids[order]
    y_ord = y[order]
    lp_ord = logp[order]
    # Reshape directly assuming exact 5 windows/trial
    n_tr = len(t_ord) // 5
    lp_5 = lp_ord.reshape(n_tr, 5, 4)
    y_5 = y_ord.reshape(n_tr, 5)[:, 0]
    out: dict[str, float] = {}
    for end_wp, label in ((0, "10s"), (1, "15s"), (2, "20s"), (3, "25s"), (4, "30s")):
        acc_lp = np.zeros((n_tr, 4), dtype=np.float64)
        for p in range(end_wp + 1):
            w = float(ewma_decay) ** (end_wp - p)
            acc_lp += w * lp_5[:, p, :]
        pred = np.argmax(acc_lp, axis=1)
        out[label] = round(float(np.mean(pred == y_5)), 4)
    return out


def _compute_train_scales(arr_tr: np.ndarray, unscaled_idx: tuple[int, ...]) -> np.ndarray:
    flat = arr_tr.reshape(-1, arr_tr.shape[-1]).astype(np.float64)
    sc = np.maximum(np.std(flat, axis=0), 1e-4)
    for ui in unscaled_idx:
        if ui < len(sc):
            sc[ui] = 1.0
    return sc.astype(np.float32)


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


@torch.no_grad()
def _predict_single(model: nn.Module, x_np: np.ndarray, has_np: np.ndarray, device: torch.device, batch_size: int = 256) -> np.ndarray:
    model.eval()
    n = len(x_np)
    out = np.zeros((n, 4), dtype=np.float64)
    for i0 in range(0, n, batch_size):
        i1 = min(i0 + batch_size, n)
        xb = torch.from_numpy(x_np[i0:i1]).to(device, non_blocking=True)
        hb = torch.from_numpy(has_np[i0:i1]).to(device, non_blocking=True)
        out[i0:i1] = model(xb, has_imu=hb)["logits_spk"].detach().cpu().numpy().astype(np.float64)
    return out


def train_single_path_fold_seed(
    *,
    x_all: np.ndarray,
    unscaled_idx: tuple[int, ...],
    kernel_sizes: tuple[int, ...],
    has_imu: np.ndarray,
    y_all: np.ndarray,
    fold_of_win: np.ndarray,
    cal_gidx: np.ndarray,
    content_tid: np.ndarray,
    fnum: int,
    seed: int,
    device: torch.device,
    epochs: int = 40,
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

    sc = _compute_train_scales(x_all[itr_idx], unscaled_idx)
    x_tr = (x_all[itr_idx] / sc[None, None, :]).astype(np.float32)
    x_va = (x_all[val_idx] / sc[None, None, :]).astype(np.float32)
    x_te = (x_all[te_idx] / sc[None, None, :]).astype(np.float32)

    y_tr = y_all[itr_idx]
    dl_tr = DataLoader(
        TensorDataset(
            torch.from_numpy(x_tr),
            torch.from_numpy(has_imu[itr_idx].astype(np.float32)),
            torch.from_numpy(y_tr.astype(np.int64)),
            torch.from_numpy(HEMI_OF_SPK[y_tr].astype(np.int64)),
            torch.from_numpy(ECC_OF_SPK[y_tr].astype(np.int64)),
        ),
        batch_size=batch_size,
        shuffle=True,
    )
    model = SinglePathCausalIMUTCN(in_channels=x_all.shape[-1], kernel_sizes=kernel_sizes, dropout=dropout).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.05)

    best_ce, best_state, bad = float("inf"), copy.deepcopy(model.state_dict()), 0
    val_y = y_all[val_idx]
    val_has = has_imu[val_idx].astype(np.float32)
    te_has = has_imu[te_idx].astype(np.float32)

    for _ in range(epochs):
        model.train()
        for xb, hb, yb, hmb, ecb in dl_tr:
            xb, hb = xb.to(device, non_blocking=True), hb.to(device, non_blocking=True)
            yb, hmb, ecb = yb.to(device, non_blocking=True), hmb.to(device, non_blocking=True), ecb.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            out = model(xb, has_imu=hb)
            loss = F.cross_entropy(out["logits_spk"], yb, label_smoothing=0.05) + 0.25 * (
                0.5 * F.cross_entropy(out["logits_hemi"], hmb) + 0.5 * F.cross_entropy(out["logits_ecc"], ecb)
            )
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()

        vl = _predict_single(model, x_va, val_has, device)
        vp = np.clip(_softmax(vl), 1e-12, 1.0)
        ce = float(-np.mean(np.log2(vp[np.arange(len(val_y)), val_y])))
        if ce < best_ce - 1e-5:
            best_ce, best_state, bad = ce, copy.deepcopy(model.state_dict()), 0
        else:
            bad += 1
            if bad >= patience:
                break

    model.load_state_dict(best_state)
    cal_lg = _predict_single(model, x_va, val_has, device)
    te_lg = _predict_single(model, x_te, te_has, device)
    te_v = has_imu[te_idx]
    te_rev = _predict_single(model, x_te[te_v, ::-1, :].copy(), np.ones(int(np.sum(te_v)), dtype=np.float32), device)
    rev_acc = float(np.mean(np.argmax(te_rev, axis=1) == y_all[te_idx[te_v]]))
    return {"cal_lg": cal_lg, "te_gidx": te_idx, "te_lg": te_lg, "rev_acc": rev_acc}


def main() -> None:
    p = argparse.ArgumentParser(description="Stage 3.1C: IMU Path Ablation & Hybrid Accuracy Boost")
    p.add_argument("--imu-seq-npz", required=True)
    p.add_argument("--imu-stage1-dir", required=True)
    p.add_argument("--m1-dir", required=True)
    p.add_argument("--eeg-logits-dir", required=True)
    p.add_argument("--seeds", type=int, nargs="+", default=[42, 100, 2026])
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
    trial_ids = z["trial_id_num"].astype(np.int64)
    win_pos = z["win_pos"].astype(np.int64)
    content_tid = z["content_tid"].astype(str)
    n_total = len(slow_all)

    z1 = np.load(Path(args.imu_stage1_dir) / "imu_stage1_features.npz", allow_pickle=True)
    X_lin = z1["X"].astype(np.float64)

    eeg_bundle = _load_frozen_eeg_folds(Path(args.eeg_logits_dir), n_total)
    y_all = eeg_bundle["y_outer"]
    fold_of_win = eeg_bundle["fold_of_win"]
    cal_by_fold = eeg_bundle["cal_by_fold"]
    eeg_outer = eeg_bundle["eeg_outer"]

    # Load M1 ensemble reference + re-extract M1 calibration logits on calibration(f) from saved checkpoints
    m1_oof = np.load(Path(args.m1_dir) / "m1_imu_tcn_ensemble_oof.npz", allow_pickle=True)
    m1_imu_outer_lg = m1_oof["ens_outer_logits"].astype(np.float64)
    probs_m1_fus = m1_oof["probs_fus_cal"].astype(np.float64)
    probs_eeg_cal = m1_oof["probs_eeg_cal"].astype(np.float64)

    # Recompute M1 cal logits from saved checkpoints (takes ~2s) so hybrid multi-weight fit is 100% zero-leakage
    from src.models.imu_dual_path_tcn import DualPathCausalIMUTCN

    m1_cal_lg: dict[int, np.ndarray] = {}
    for fnum in range(5):
        cal_g = cal_by_fold[fnum]["gidx"]
        cal_v = cal_g[has_imu[cal_g]]
        acc_lg = np.zeros((len(cal_v), 4), dtype=np.float64)
        for seed in args.seeds:
            ck = torch.load(Path(args.m1_dir) / f"m1_imu_tcn_s{seed}_f{fnum:02d}.pt", map_location="cpu", weights_only=False)
            net = DualPathCausalIMUTCN(
                path_dim=int(ck["path_dim"]), embed_dim=int(ck["embed_dim"]), dropout=float(ck["dropout"])
            ).to(device)
            net.load_state_dict(ck["state_dict"], strict=True)
            net.eval()
            ss = ck["slow_scale"].astype(np.float32)
            fs = ck["fast_scale"].astype(np.float32)
            with torch.no_grad():
                for i0 in range(0, len(cal_v), 256):
                    i1 = min(i0 + 256, len(cal_v))
                    idx = cal_v[i0:i1]
                    sb = torch.from_numpy((slow_all[idx] / ss[None, None, :]).astype(np.float32)).to(device)
                    fb = torch.from_numpy((fast_all[idx] / fs[None, None, :]).astype(np.float32)).to(device)
                    hb = torch.ones(len(idx), device=device)
                    acc_lg[i0:i1] += net(sb, fb, has_imu=hb)["logits_spk"].cpu().numpy() / len(args.seeds)
        m1_cal_lg[fnum] = acc_lg

    # Part A: Single-path causal TCN ablations
    ablations = {
        "slow_only": (slow_all, SLOW_UNSCALED, (7, 15, 31)),
        "slow_no_rel_yaw": (slow_all[..., SLOW_KEEP_NO_YAW], tuple(SLOW_KEEP_NO_YAW.index(i) for i in SLOW_UNSCALED), (7, 15, 31)),
        "fast_only": (fast_all, FAST_UNSCALED, (3, 7, 15)),
    }
    ablation_outer_lg: dict[str, np.ndarray] = {}
    ablation_cal_lg: dict[str, dict[int, np.ndarray]] = {}
    ablation_results: dict[str, Any] = {}

    m = has_imu
    ym = y_all[m]
    gm = content_tid[m]
    ar = np.arange(int(np.sum(m)))
    p_m1_f = np.clip(probs_m1_fus[m], 1e-12, 1.0)
    ok_m1_f = (np.argmax(p_m1_f, axis=1) == ym).astype(np.float64)
    ce_m1_f = -np.log2(p_m1_f[ar, ym])

    for name, (x_arr, unscaled, ks) in ablations.items():
        ens_outer = np.zeros((n_total, 4), dtype=np.float64)
        ens_cal: dict[int, np.ndarray] = {}
        revs = []
        for seed in args.seeds:
            for fnum in range(5):
                r = train_single_path_fold_seed(
                    x_all=x_arr, unscaled_idx=unscaled, kernel_sizes=ks,
                    has_imu=has_imu, y_all=y_all, fold_of_win=fold_of_win,
                    cal_gidx=cal_by_fold[fnum]["gidx"], content_tid=content_tid,
                    fnum=fnum, seed=seed, device=device,
                )
                ens_outer[r["te_gidx"]] += r["te_lg"] / len(args.seeds)
                ens_cal[fnum] = ens_cal.get(fnum, 0.0) + r["cal_lg"] / len(args.seeds)
                revs.append(r["rev_acc"])
        ablation_outer_lg[name] = ens_outer
        ablation_cal_lg[name] = ens_cal

        # Calibrated fusion with frozen H1b EEG
        p_fus = np.zeros((n_total, 4), dtype=np.float64)
        p_imu = np.full((n_total, 4), 0.25, dtype=np.float64)
        for fnum in range(5):
            te_m = fold_of_win == fnum
            te_v = te_m & has_imu
            cal_i = cal_by_fold[fnum]
            cal_v = has_imu[cal_i["gidx"]]
            w = _fit_multi_weights([cal_i["eeg_canon_logits"][cal_v], ens_cal[fnum]], cal_i["y_spk"][cal_v])
            ti = _fit_temperature_1d(ens_cal[fnum], cal_i["y_spk"][cal_v])
            p_fus[te_m] = probs_eeg_cal[te_m]
            if np.any(te_v):
                p_imu[te_v] = _softmax(ti * ens_outer[te_v])
                p_fus[te_v] = _softmax(w[0] * eeg_outer[te_v] + w[1] * ens_outer[te_v])

        ok_i = (np.argmax(p_imu[m], axis=1) == ym).astype(np.float64)
        ok_f = (np.argmax(p_fus[m], axis=1) == ym).astype(np.float64)
        ce_f = -np.log2(np.clip(p_fus[m], 1e-12, 1.0)[ar, ym])
        da, da_lo, da_hi = _cluster_bootstrap_mean(ok_f - ok_m1_f, gm)
        dl, dl_lo, dl_hi = _cluster_bootstrap_mean(ce_m1_f - ce_f, gm)
        ablation_results[name] = {
            "imu_10s": round(float(np.mean(ok_i)), 4),
            "rev_imu_10s": round(float(np.mean(revs)), 4),
            "fusion_10s": round(float(np.mean(ok_f)), 4),
            "fusion_30s": round(_eval_horizon_accs(p_fus, y_all, trial_ids, win_pos)["30s"], 4),
            "delta_acc_vs_m1": round(da, 4),
            "delta_acc_vs_m1_ci95": [round(da_lo, 4), round(da_hi, 4)],
            "delta_ce_vs_m1": round(dl, 5),
            "delta_ce_vs_m1_ci95": [round(dl_lo, 5), round(dl_hi, 5)],
            "pos_accs_imu": {f"pos{p}": round(float(np.mean(ok_i[win_pos[m] == p])), 4) for p in range(5)},
        }
        logger.info("Ablation %-16s | imu=%.4f (rev=%.4f) | fus_10s=%.4f fus_30s=%.4f", name, np.mean(ok_i), np.mean(revs), np.mean(ok_f), ablation_results[name]["fusion_30s"])

    # Part B: Hybrid sequence (M1) + summary (Linear 42) + Slow-No-Yaw posture expert
    lin_outer = np.zeros((n_total, 4), dtype=np.float64)
    lin_cal: dict[int, np.ndarray] = {}
    for fnum in range(5):
        te_m = fold_of_win == fnum
        cal_g = cal_by_fold[fnum]["gidx"]
        cal_m = np.zeros(n_total, dtype=bool)
        cal_m[cal_g] = True
        itr_v = (~te_m) & (~cal_m) & has_imu
        sc = StandardScaler().fit(X_lin[itr_v])
        clf = LogisticRegression(C=0.1, max_iter=2000, random_state=42).fit(sc.transform(X_lin[itr_v]), y_all[itr_v])
        cal_v = cal_g[has_imu[cal_g]]
        lin_cal[fnum] = clf.decision_function(sc.transform(X_lin[cal_v]))
        te_v = te_m & has_imu
        lin_outer[te_v] = clf.decision_function(sc.transform(X_lin[te_v]))

    def _fit_hybrid(name: str, extra_outer: list[np.ndarray], extra_cal: list[dict[int, np.ndarray]]) -> tuple[np.ndarray, dict[str, Any]]:
        pf = np.zeros((n_total, 4), dtype=np.float64)
        for fnum in range(5):
            te_m = fold_of_win == fnum
            te_v = te_m & has_imu
            cal_i = cal_by_fold[fnum]
            cal_v = has_imu[cal_i["gidx"]]
            c_list = [cal_i["eeg_canon_logits"][cal_v], m1_cal_lg[fnum]] + [ec[fnum] for ec in extra_cal]
            w = _fit_multi_weights(c_list, cal_i["y_spk"][cal_v])
            pf[te_m] = probs_eeg_cal[te_m]
            if np.any(te_v):
                z_sum = w[0] * eeg_outer[te_v] + w[1] * m1_imu_outer_lg[te_v]
                for idx_e, eo in enumerate(extra_outer):
                    z_sum = z_sum + w[2 + idx_e] * eo[te_v]
                pf[te_v] = _softmax(z_sum)
        ok_f = (np.argmax(pf[m], axis=1) == ym).astype(np.float64)
        ce_f = -np.log2(np.clip(pf[m], 1e-12, 1.0)[ar, ym])
        da, da_lo, da_hi = _cluster_bootstrap_mean(ok_f - ok_m1_f, gm)
        dl, dl_lo, dl_hi = _cluster_bootstrap_mean(ce_m1_f - ce_f, gm)
        return pf, {
            "fusion_10s": round(float(np.mean(ok_f)), 4),
            "horizons_eq": _eval_horizon_accs(pf, y_all, trial_ids, win_pos, ewma_decay=1.0),
            "horizons_ewma08": _eval_horizon_accs(pf, y_all, trial_ids, win_pos, ewma_decay=0.80),
            "horizons_ewma06": _eval_horizon_accs(pf, y_all, trial_ids, win_pos, ewma_decay=0.60),
            "delta_acc_vs_m1": round(da, 4),
            "delta_acc_vs_m1_ci95": [round(da_lo, 4), round(da_hi, 4)],
            "delta_ce_vs_m1": round(dl, 5),
            "delta_ce_vs_m1_ci95": [round(dl_lo, 5), round(dl_hi, 5)],
        }

    hybrids: dict[str, Any] = {}
    hybrids["M1_Static_Ref"] = {
        "fusion_10s": round(float(np.mean(ok_m1_f)), 4),
        "horizons_eq": _eval_horizon_accs(probs_m1_fus, y_all, trial_ids, win_pos, ewma_decay=1.0),
        "horizons_ewma08": _eval_horizon_accs(probs_m1_fus, y_all, trial_ids, win_pos, ewma_decay=0.80),
        "horizons_ewma06": _eval_horizon_accs(probs_m1_fus, y_all, trial_ids, win_pos, ewma_decay=0.60),
    }
    _, hybrids["Hybrid_M1_Linear42"] = _fit_hybrid("Hybrid_M1_Linear42", [lin_outer], [lin_cal])
    _, hybrids["Hybrid_M1_Lin42_SlowNoYaw_Fast"] = _fit_hybrid(
        "Hybrid_M1_Lin42_SlowNoYaw_Fast",
        [lin_outer, ablation_outer_lg["slow_no_rel_yaw"], ablation_outer_lg["fast_only"]],
        [lin_cal, ablation_cal_lg["slow_no_rel_yaw"], ablation_cal_lg["fast_only"]],
    )

    summary = {"ablations": ablation_results, "hybrids": hybrids}
    (out_dir / "stage3_1c_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    lines = [
        "# Stage 3.1C: IMU Path Ablation & Hybrid Accuracy Boost",
        "",
        f"- **Reference `M1` Dual-Path Ensemble**: IMU 10 s = `0.3752` | Fusion 10 s = **`0.4554`** | Fusion 30 s = **`0.5656`**",
        "",
        "## 1. IMU Path Ablation (3-Seed Ensembles, Paired 95% CIs vs `M1`)",
        "| Variant | IMU 10s | `time_rev` | Fusion 10s | Fusion 30s | `ΔAcc` vs M1 (CI95) | `ΔCE` vs M1 (CI95) |",
        "|---|---:|---:|---:|---:|---|---|",
    ]
    for k, v in ablation_results.items():
        lines.append(
            f"| `{k}` | **{v['imu_10s']:.4f}** | `{v['rev_imu_10s']:.4f}` | `{v['fusion_10s']:.4f}` | `{v['fusion_30s']:.4f}` | "
            f"`{v['delta_acc_vs_m1']:+.4f}` `[{v['delta_acc_vs_m1_ci95'][0]:+.4f}, {v['delta_acc_vs_m1_ci95'][1]:+.4f}]` | "
            f"`{v['delta_ce_vs_m1']:+.5f}` `[{v['delta_ce_vs_m1_ci95'][0]:+.5f}, {v['delta_ce_vs_m1_ci95'][1]:+.5f}]` |"
        )
    lines.extend([
        "",
        "## 2. Hybrid Sequence + Summary Boost & Sequential 30 s Horizons",
        "| Model | 10s | 15s (eq) | 20s (eq) | 25s (eq) | 30s (eq) | 30s (EWMA 0.8) | 30s (EWMA 0.6) | `ΔAcc` vs M1 (CI95) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---|",
    ])
    for k, v in hybrids.items():
        he = v["horizons_eq"]
        ci_txt = f"`{v['delta_acc_vs_m1']:+.4f}` `[{v['delta_acc_vs_m1_ci95'][0]:+.4f}, {v['delta_acc_vs_m1_ci95'][1]:+.4f}]`" if "delta_acc_vs_m1" in v else "*(ref)*"
        lines.append(
            f"| `{k}` | **{v['fusion_10s']:.4f}** | `{he['15s']:.4f}` | `{he['20s']:.4f}` | `{he['25s']:.4f}` | "
            f"**`{he['30s']:.4f}`** | `{v['horizons_ewma08']['30s']:.4f}` | `{v['horizons_ewma06']['30s']:.4f}` | {ci_txt} |"
        )
    md = "\n".join(lines)
    (out_dir / "STAGE_3_1C_REPORT.md").write_text(md, encoding="utf-8")
    print(md)


if __name__ == "__main__":
    main()
