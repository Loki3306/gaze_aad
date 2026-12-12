"""Stage 3.1B Phase A (`M1`): Train and audit DualPathCausalIMUTCN (IMU-only).

Uses the exact 5 content-disjoint outer folds from `h1b_causal_v2_fold_{f:02d}_logits.npz`:
  - `inner_tr(f)` (64 content items): fits train-only per-channel scale + trains TCN.
  - `inner_vl(f)` (16 content items, `split == "calibration"`): early stopping (min CE)
    and temperature calibration.
  - `outer_test(f)` (20 content items): evaluated strictly once per fold.

Runs multiple seeds (default: 42, 100, 2026), saves fold checkpoints + logits, runs
negative controls (`zero_imu`, `shuffled_imu`, `same_subj_same_label_donor`,
`same_subj_diff_label_donor`, `time_reverse_imu`), and reports direct calibrated fusion
with frozen `H1b-Causal v2` EEG as a benchmark against Stage 3.1A (`43.53% / 43.60%`).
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
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data.imu_sequence_builder import FAST_CHANNELS, SLOW_CHANNELS  # noqa: E402
from src.models.imu_dual_path_tcn import DualPathCausalIMUTCN  # noqa: E402

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("stage3_1b_m1")

HEMI_OF_SPK = np.array([0, 0, 1, 1], dtype=np.int64)  # Left {0,1}, Right {2,3}
ECC_OF_SPK = np.array([1, 0, 0, 1], dtype=np.int64)   # Outer {0,3}, Inner {1,2}

# Binary mask channels kept unscaled in [0, 1]
SLOW_UNSCALED_IDX = (SLOW_CHANNELS.index("bias_valid"), SLOW_CHANNELS.index("sample_valid"))
FAST_UNSCALED_IDX = (FAST_CHANNELS.index("sample_valid"),)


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


def _fit_static_two_branch_weights(eeg_lg: np.ndarray, imu_lg: np.ndarray, y: np.ndarray, l2: float = 1e-3) -> tuple[float, float]:
    def _nll(params: np.ndarray) -> float:
        we, wi = float(params[0]), float(params[1])
        z = we * eeg_lg + wi * imu_lg
        z = z - np.max(z, axis=1, keepdims=True)
        lp = z - np.log(np.sum(np.exp(z), axis=1, keepdims=True))
        return -float(np.mean(lp[np.arange(len(y)), y])) + l2 * (we * we + wi * wi)

    res = minimize(_nll, np.array([1.0, 0.5], dtype=np.float64), bounds=[(0.0, 10.0), (0.0, 10.0)], method="L-BFGS-B")
    return float(res.x[0]), float(res.x[1])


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


def _compute_train_std_scales(arr_tr: np.ndarray, unscaled_idx: tuple[int, ...]) -> np.ndarray:
    """Compute per-channel std strictly on valid training windows (mean-preserving, zero-anchored)."""
    flat = arr_tr.reshape(-1, arr_tr.shape[-1]).astype(np.float64)
    scales = np.maximum(np.std(flat, axis=0), 1e-4)
    for ui in unscaled_idx:
        scales[ui] = 1.0
    return scales.astype(np.float32)


def _load_frozen_eeg_folds(eeg_logits_dir: Path, n_total: int) -> dict[str, Any]:
    eeg_outer = np.zeros((n_total, 4), dtype=np.float64)
    y_outer = np.full(n_total, -1, dtype=np.int64)
    fold_of_win = np.full(n_total, -1, dtype=np.int64)
    seen_outer = np.zeros(n_total, dtype=bool)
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
                seen_outer[g_idx] = True
            else:
                cal_by_fold[fnum] = {
                    "gidx": g_idx,
                    "eeg_canon_logits": canon_lg,
                    "y_spk": true_spk,
                }
    if not np.all(seen_outer):
        raise RuntimeError(f"Incomplete outer_test coverage: {int(seen_outer.sum())}/{n_total}")
    return {"eeg_outer": eeg_outer, "y_outer": y_outer, "fold_of_win": fold_of_win, "cal_by_fold": cal_by_fold}


@torch.no_grad()
def _predict_logits(
    model: nn.Module,
    slow_np: np.ndarray,
    fast_np: np.ndarray,
    has_np: np.ndarray,
    device: torch.device,
    batch_size: int = 256,
) -> np.ndarray:
    model.eval()
    n = len(slow_np)
    out = np.zeros((n, 4), dtype=np.float64)
    for i0 in range(0, n, batch_size):
        i1 = min(i0 + batch_size, n)
        sb = torch.from_numpy(slow_np[i0:i1]).to(device, non_blocking=True)
        fb = torch.from_numpy(fast_np[i0:i1]).to(device, non_blocking=True)
        hb = torch.from_numpy(has_np[i0:i1]).to(device, non_blocking=True)
        lg = model(sb, fb, has_imu=hb)["logits_spk"]
        out[i0:i1] = lg.detach().cpu().numpy().astype(np.float64)
    return out


def _make_donor_indices(
    indices: np.ndarray,
    subjects: np.ndarray,
    y: np.ndarray,
    trial_ids: np.ndarray,
    win_pos: np.ndarray,
    *,
    same_label: bool,
    seed: int,
) -> np.ndarray:
    """For each window in `indices`, sample a different trial from the same subject (and same/diff label)."""
    rng = np.random.default_rng(seed)
    donor = indices.copy()
    for k, gi in enumerate(indices):
        s = subjects[gi]
        lbl = y[gi]
        tid = trial_ids[gi]
        wp = win_pos[gi]
        if same_label:
            cands = indices[(subjects[indices] == s) & (y[indices] == lbl) & (trial_ids[indices] != tid) & (win_pos[indices] == wp)]
        else:
            cands = indices[(subjects[indices] == s) & (y[indices] != lbl) & (trial_ids[indices] != tid) & (win_pos[indices] == wp)]
        if len(cands) > 0:
            donor[k] = int(rng.choice(cands))
    return donor


def train_one_fold_seed(
    *,
    fnum: int,
    seed: int,
    slow_all: np.ndarray,
    fast_all: np.ndarray,
    has_imu: np.ndarray,
    y_all: np.ndarray,
    fold_of_win: np.ndarray,
    cal_gidx: np.ndarray,
    subjects: np.ndarray,
    trial_ids: np.ndarray,
    win_pos: np.ndarray,
    content_tid: np.ndarray,
    device: torch.device,
    epochs: int,
    batch_size: int,
    lr: float,
    weight_decay: float,
    dropout: float,
    label_smoothing: float,
    lambda_hier: float,
    patience: int,
    path_dim: int,
    embed_dim: int,
) -> dict[str, Any]:
    _seed_everything(seed + fnum * 1000)

    te_mask = fold_of_win == fnum
    cal_mask = np.zeros(len(y_all), dtype=bool)
    cal_mask[cal_gidx] = True
    itr_mask = (~te_mask) & (~cal_mask)

    # Zero-leakage assertions
    assert not np.any(itr_mask & cal_mask)
    assert not np.any(itr_mask & te_mask)
    assert not np.any(cal_mask & te_mask)
    assert not (set(content_tid[itr_mask].tolist()) & set(content_tid[cal_mask].tolist()))
    assert not (set(content_tid[itr_mask].tolist()) & set(content_tid[te_mask].tolist()))
    assert not (set(content_tid[cal_mask].tolist()) & set(content_tid[te_mask].tolist()))

    itr_idx = np.where(itr_mask & has_imu)[0]
    val_idx = cal_gidx[has_imu[cal_gidx]]
    te_idx = np.where(te_mask)[0]

    # Train-only per-channel std scaling (mean-preserving, zero-anchored)
    slow_scale = _compute_train_std_scales(slow_all[itr_idx], SLOW_UNSCALED_IDX)
    fast_scale = _compute_train_std_scales(fast_all[itr_idx], FAST_UNSCALED_IDX)

    def _scale(s_arr: np.ndarray, f_arr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return (s_arr / slow_scale[None, None, :]).astype(np.float32), (f_arr / fast_scale[None, None, :]).astype(np.float32)

    s_tr, f_tr = _scale(slow_all[itr_idx], fast_all[itr_idx])
    s_va, f_va = _scale(slow_all[val_idx], fast_all[val_idx])
    s_te, f_te = _scale(slow_all[te_idx], fast_all[te_idx])

    y_tr = y_all[itr_idx]
    h_tr = HEMI_OF_SPK[y_tr]
    e_tr = ECC_OF_SPK[y_tr]
    ds_tr = TensorDataset(
        torch.from_numpy(s_tr),
        torch.from_numpy(f_tr),
        torch.from_numpy(has_imu[itr_idx].astype(np.float32)),
        torch.from_numpy(y_tr.astype(np.int64)),
        torch.from_numpy(h_tr.astype(np.int64)),
        torch.from_numpy(e_tr.astype(np.int64)),
    )
    dl_tr = DataLoader(ds_tr, batch_size=batch_size, shuffle=True, drop_last=False)

    model = DualPathCausalIMUTCN(
        slow_in_ch=len(SLOW_CHANNELS),
        fast_in_ch=len(FAST_CHANNELS),
        path_dim=path_dim,
        embed_dim=embed_dim,
        dropout=dropout,
    ).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.05)

    best_val_ce = float("inf")
    best_state = copy.deepcopy(model.state_dict())
    best_ep = 0
    bad_eps = 0

    val_y = y_all[val_idx]
    val_has = has_imu[val_idx].astype(np.float32)
    te_has = has_imu[te_idx].astype(np.float32)

    for ep in range(1, epochs + 1):
        model.train()
        for sb, fb, hb, yb, hmb, ecb in dl_tr:
            sb = sb.to(device, non_blocking=True)
            fb = fb.to(device, non_blocking=True)
            hb = hb.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)
            hmb = hmb.to(device, non_blocking=True)
            ecb = ecb.to(device, non_blocking=True)

            opt.zero_grad(set_to_none=True)
            out = model(sb, fb, has_imu=hb)
            l_spk = F.cross_entropy(out["logits_spk"], yb, label_smoothing=label_smoothing)
            l_h = F.cross_entropy(out["logits_hemi"], hmb)
            l_e = F.cross_entropy(out["logits_ecc"], ecb)
            loss = l_spk + lambda_hier * (0.5 * l_h + 0.5 * l_e)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()

        # Early stopping on inner_vl (16 content items) CE
        val_lg = _predict_logits(model, s_va, f_va, val_has, device)
        val_p = np.clip(_softmax(val_lg), 1e-12, 1.0)
        val_ce = float(-np.mean(np.log2(val_p[np.arange(len(val_y)), val_y])))
        if val_ce < best_val_ce - 1e-5:
            best_val_ce = val_ce
            best_state = copy.deepcopy(model.state_dict())
            best_ep = ep
            bad_eps = 0
        else:
            bad_eps += 1
            if bad_eps >= patience:
                break

    model.load_state_dict(best_state)
    cal_lg_v = _predict_logits(model, s_va, f_va, val_has, device)
    te_lg = _predict_logits(model, s_te, f_te, te_has, device)
    cal_acc = float(np.mean(np.argmax(cal_lg_v, axis=1) == val_y))
    te_v_loc = has_imu[te_idx]
    te_acc = float(np.mean(np.argmax(te_lg[te_v_loc], axis=1) == y_all[te_idx[te_v_loc]]))

    # Negative controls on valid outer_test windows
    te_v_gidx = te_idx[te_v_loc]
    s_tev, f_tev = s_te[te_v_loc], f_te[te_v_loc]
    h_tev = np.ones(len(te_v_gidx), dtype=np.float32)

    lg_zero = _predict_logits(model, np.zeros_like(s_tev), np.zeros_like(f_tev), h_tev, device)
    rng = np.random.default_rng(seed + fnum * 97)
    shuf = rng.permutation(len(te_v_gidx))
    lg_shuf = _predict_logits(model, s_tev[shuf], f_tev[shuf], h_tev, device)
    lg_rev = _predict_logits(model, s_tev[:, ::-1, :].copy(), f_tev[:, ::-1, :].copy(), h_tev, device)

    d_same = _make_donor_indices(te_v_gidx, subjects, y_all, trial_ids, win_pos, same_label=True, seed=seed + 11 + fnum)
    sd_s, fd_s = _scale(slow_all[d_same], fast_all[d_same])
    lg_same_d = _predict_logits(model, sd_s, fd_s, h_tev, device)

    d_diff = _make_donor_indices(te_v_gidx, subjects, y_all, trial_ids, win_pos, same_label=False, seed=seed + 23 + fnum)
    sd_d, fd_d = _scale(slow_all[d_diff], fast_all[d_diff])
    lg_diff_d = _predict_logits(model, sd_d, fd_d, h_tev, device)

    return {
        "best_state": {k: v.detach().cpu() for k, v in best_state.items()},
        "slow_scale": slow_scale,
        "fast_scale": fast_scale,
        "best_ep": best_ep,
        "best_val_ce_bits": round(best_val_ce, 5),
        "val_acc": round(cal_acc, 4),
        "te_acc": round(te_acc, 4),
        "cal_gidx_valid": val_idx,
        "cal_logits_valid": cal_lg_v,
        "te_gidx": te_idx,
        "te_logits": te_lg,
        "neg_zero_logits": lg_zero,
        "neg_shuf_acc": float(np.mean(np.argmax(lg_shuf, axis=1) == y_all[te_v_gidx])),
        "neg_rev_acc": float(np.mean(np.argmax(lg_rev, axis=1) == y_all[te_v_gidx])),
        "neg_same_label_donor_acc": float(np.mean(np.argmax(lg_same_d, axis=1) == y_all[te_v_gidx])),
        "neg_diff_label_donor_acc": float(np.mean(np.argmax(lg_diff_d, axis=1) == y_all[te_v_gidx])),
    }


def _eval_30s_acc(probs: np.ndarray, y: np.ndarray, trial_ids: np.ndarray) -> float:
    import pandas as pd

    df = pd.DataFrame({
        "tid": trial_ids,
        "y": y,
        "l0": np.log(np.clip(probs[:, 0], 1e-12, 1.0)),
        "l1": np.log(np.clip(probs[:, 1], 1e-12, 1.0)),
        "l2": np.log(np.clip(probs[:, 2], 1e-12, 1.0)),
        "l3": np.log(np.clip(probs[:, 3], 1e-12, 1.0)),
    })
    agg = df.groupby("tid", sort=False).agg({"y": "first", "l0": "sum", "l1": "sum", "l2": "sum", "l3": "sum"})
    pred = np.argmax(agg[["l0", "l1", "l2", "l3"]].to_numpy(), axis=1)
    return float(np.mean(pred == agg["y"].to_numpy()))


def main() -> None:
    p = argparse.ArgumentParser(description="Stage 3.1B Phase A (M1): Dual-Path Causal IMU TCN")
    p.add_argument("--imu-seq-npz", required=True)
    p.add_argument("--eeg-logits-dir", required=True)
    p.add_argument("--seeds", type=int, nargs="+", default=[42, 100, 2026])
    p.add_argument("--epochs", type=int, default=45)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--lr", type=float, default=1.5e-3)
    p.add_argument("--weight-decay", type=float, default=2e-2)
    p.add_argument("--dropout", type=float, default=0.30)
    p.add_argument("--label-smoothing", type=float, default=0.05)
    p.add_argument("--lambda-hier", type=float, default=0.25)
    p.add_argument("--patience", type=int, default=10)
    p.add_argument("--path-dim", type=int, default=16)
    p.add_argument("--embed-dim", type=int, default=16)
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
    win_pos = z["win_pos"].astype(np.int64)
    content_tid = z["content_tid"].astype(str)
    y_seq = z["attended_speaker"].astype(np.int64)
    n_total = len(slow_all)

    eeg_bundle = _load_frozen_eeg_folds(Path(args.eeg_logits_dir), n_total)
    y_all = eeg_bundle["y_outer"]
    assert np.array_equal(y_all, y_seq), "Label mismatch between IMU sequences and H1b-Causal v2 exported logits!"
    fold_of_win = eeg_bundle["fold_of_win"]
    cal_by_fold = eeg_bundle["cal_by_fold"]
    eeg_outer = eeg_bundle["eeg_outer"]

    # Parameter count sanity log
    _tmp = DualPathCausalIMUTCN(path_dim=args.path_dim, embed_dim=args.embed_dim, dropout=args.dropout)
    n_params = sum(pt.numel() for pt in _tmp.parameters() if pt.requires_grad)
    logger.info("M1 DualPathCausalIMUTCN params=%d | device=%s | seeds=%s", n_params, device, args.seeds)

    ens_outer_lg = np.zeros((n_total, 4), dtype=np.float64)
    ens_cal_lg: dict[int, np.ndarray] = {}
    per_seed_summaries = []
    zero_max_abs = 0.0

    for seed in args.seeds:
        seed_outer = np.zeros((n_total, 4), dtype=np.float64)
        neg_shufs, neg_revs, neg_same, neg_diff, fold_eps = [], [], [], [], []
        for fnum in range(5):
            cal_info = cal_by_fold[fnum]
            res = train_one_fold_seed(
                fnum=fnum,
                seed=seed,
                slow_all=slow_all,
                fast_all=fast_all,
                has_imu=has_imu,
                y_all=y_all,
                fold_of_win=fold_of_win,
                cal_gidx=cal_info["gidx"],
                subjects=subjects,
                trial_ids=trial_ids,
                win_pos=win_pos,
                content_tid=content_tid,
                device=device,
                epochs=args.epochs,
                batch_size=args.batch_size,
                lr=args.lr,
                weight_decay=args.weight_decay,
                dropout=args.dropout,
                label_smoothing=args.label_smoothing,
                lambda_hier=args.lambda_hier,
                patience=args.patience,
                path_dim=args.path_dim,
                embed_dim=args.embed_dim,
            )
            seed_outer[res["te_gidx"]] = res["te_logits"]
            ens_cal_lg[fnum] = ens_cal_lg.get(fnum, 0.0) + res["cal_logits_valid"] / len(args.seeds)
            zero_max_abs = max(zero_max_abs, float(np.max(np.abs(res["neg_zero_logits"]))))
            neg_shufs.append(res["neg_shuf_acc"])
            neg_revs.append(res["neg_rev_acc"])
            neg_same.append(res["neg_same_label_donor_acc"])
            neg_diff.append(res["neg_diff_label_donor_acc"])
            fold_eps.append(res["best_ep"])

            # Save checkpoint + out-of-sample logits for Stage 3.1B M2/M3/M4/M5 reuse
            torch.save(
                {
                    "state_dict": res["best_state"],
                    "slow_scale": res["slow_scale"],
                    "fast_scale": res["fast_scale"],
                    "path_dim": args.path_dim,
                    "embed_dim": args.embed_dim,
                    "dropout": args.dropout,
                    "seed": seed,
                    "fold": fnum,
                    "best_ep": res["best_ep"],
                    "best_val_ce_bits": res["best_val_ce_bits"],
                },
                out_dir / f"m1_imu_tcn_s{seed}_f{fnum:02d}.pt",
            )
            logger.info(
                "seed=%d fold=%d | best_ep=%02d | val_ce=%.4f val_acc=%.4f | te_acc=%.4f",
                seed, fnum, res["best_ep"], res["best_val_ce_bits"], res["val_acc"], res["te_acc"],
            )

        ens_outer_lg += seed_outer / len(args.seeds)
        ok_s = np.argmax(seed_outer[has_imu], axis=1) == y_all[has_imu]
        p_s = np.clip(_softmax(seed_outer[has_imu]), 1e-12, 1.0)
        ce_s = float(-np.mean(np.log2(p_s[np.arange(len(p_s)), y_all[has_imu]])))
        per_seed_summaries.append({
            "seed": seed,
            "acc_10s": round(float(np.mean(ok_s)), 4),
            "ce_bits": round(ce_s, 5),
            "neg_shuf_acc": round(float(np.mean(neg_shufs)), 4),
            "neg_rev_acc": round(float(np.mean(neg_revs)), 4),
            "neg_same_label_donor_acc": round(float(np.mean(neg_same)), 4),
            "neg_diff_label_donor_acc": round(float(np.mean(neg_diff)), 4),
            "mean_best_ep": round(float(np.mean(fold_eps)), 1),
        })

    # Calibrated 3-seed ensemble IMU-only + calibrated static fusion with frozen H1b-Causal v2 EEG
    probs_eeg_cal = np.zeros((n_total, 4), dtype=np.float64)
    probs_imu_cal = np.full((n_total, 4), 0.25, dtype=np.float64)
    probs_fus_cal = np.zeros((n_total, 4), dtype=np.float64)
    for fnum in range(5):
        te_mask = fold_of_win == fnum
        te_v = te_mask & has_imu
        cal_info = cal_by_fold[fnum]
        cal_v = has_imu[cal_info["gidx"]]
        cal_y = cal_info["y_spk"]
        tau_e = _fit_temperature_1d(cal_info["eeg_canon_logits"], cal_y)
        tau_i = _fit_temperature_1d(ens_cal_lg[fnum], cal_y[cal_v])
        we, wi = _fit_static_two_branch_weights(cal_info["eeg_canon_logits"][cal_v], ens_cal_lg[fnum], cal_y[cal_v])

        pe_te = _softmax(tau_e * eeg_outer[te_mask])
        probs_eeg_cal[te_mask] = pe_te
        probs_fus_cal[te_mask] = pe_te
        if np.any(te_v):
            probs_imu_cal[te_v] = _softmax(tau_i * ens_outer_lg[te_v])
            probs_fus_cal[te_v] = _softmax(we * eeg_outer[te_v] + wi * ens_outer_lg[te_v])

    ok_e = np.argmax(probs_eeg_cal[has_imu], axis=1) == y_all[has_imu]
    ok_i = np.argmax(probs_imu_cal[has_imu], axis=1) == y_all[has_imu]
    ok_f = np.argmax(probs_fus_cal[has_imu], axis=1) == y_all[has_imu]
    gm = content_tid[has_imu]
    pe_v = np.clip(probs_eeg_cal[has_imu], 1e-12, 1.0)
    pi_v = np.clip(probs_imu_cal[has_imu], 1e-12, 1.0)
    pf_v = np.clip(probs_fus_cal[has_imu], 1e-12, 1.0)
    ar = np.arange(int(np.sum(has_imu)))
    ce_e = -np.log2(pe_v[ar, y_all[has_imu]])
    ce_i = -np.log2(pi_v[ar, y_all[has_imu]])
    ce_f = -np.log2(pf_v[ar, y_all[has_imu]])
    dl_f, dl_lo, dl_hi = _cluster_bootstrap_mean(ce_e - ce_f, gm)
    da_f, da_lo, da_hi = _cluster_bootstrap_mean(ok_f.astype(np.float64) - ok_e.astype(np.float64), gm)
    rescue = float(np.mean(ok_i[~ok_e]))
    oracle = float(np.mean(ok_e | ok_i))

    seg_accs_i = {f"pos{p}": round(float(np.mean(ok_i[win_pos[has_imu] == p])), 4) for p in range(5)}
    seg_accs_f = {f"pos{p}": round(float(np.mean(ok_f[win_pos[has_imu] == p])), 4) for p in range(5)}
    acc30_eeg = _eval_30s_acc(probs_eeg_cal, y_all, trial_ids)
    acc30_fus = _eval_30s_acc(probs_fus_cal, y_all, trial_ids)

    np.savez_compressed(
        out_dir / "m1_imu_tcn_ensemble_oof.npz",
        ens_outer_logits=ens_outer_lg.astype(np.float32),
        probs_imu_cal=probs_imu_cal.astype(np.float32),
        probs_fus_cal=probs_fus_cal.astype(np.float32),
        probs_eeg_cal=probs_eeg_cal.astype(np.float32),
        y=y_all,
        has_imu=has_imu,
    )

    summary = {
        "n_params": n_params,
        "seeds": args.seeds,
        "zero_imu_max_abs_logit": zero_max_abs,
        "per_seed": per_seed_summaries,
        "ensemble_imu_10s": round(float(np.mean(ok_i)), 4),
        "ensemble_imu_ce_bits": round(float(np.mean(ce_i)), 5),
        "ensemble_imu_pos_accs": seg_accs_i,
        "eeg_10s": round(float(np.mean(ok_e)), 4),
        "eeg_30s": round(acc30_eeg, 4),
        "fusion_10s": round(float(np.mean(ok_f)), 4),
        "fusion_30s": round(acc30_fus, 4),
        "fusion_ce_bits": round(float(np.mean(ce_f)), 5),
        "fusion_pos_accs": seg_accs_f,
        "delta_acc_vs_eeg": round(da_f, 4),
        "delta_acc_vs_eeg_ci95": [round(da_lo, 4), round(da_hi, 4)],
        "delta_ce_vs_eeg_bits": round(dl_f, 5),
        "delta_ce_vs_eeg_ci95": [round(dl_lo, 5), round(dl_hi, 5)],
        "rescue_rate": round(rescue, 4),
        "oracle_union": round(oracle, 4),
    }
    (out_dir / "m1_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    lines = [
        "# Stage 3.1B Phase A (`M1`): Dual-Path Causal IMU TCN",
        "",
        f"- **Model params**: `{n_params}` | **Seeds**: `{args.seeds}` | **`zero_imu` max |logit|**: `{zero_max_abs:.2e}`",
        f"- **3-seed Ensemble IMU-only 10 s**: **`{summary['ensemble_imu_10s']:.4f}`** (CE = `{summary['ensemble_imu_ce_bits']:.5f}` bits) *(vs. Stage 3.0 linear probe `0.3533`)*",
        f"- **Calibrated Static Fusion (`H1b-Causal v2` + `M1` TCN)**:",
        f"  - 10 s: **`{summary['fusion_10s']:.4f}`** (`{summary['delta_acc_vs_eeg']:+.4f}`, CI `[{da_lo:+.4f}, {da_hi:+.4f}]`) *(vs. Stage 3.1A `0.4353 / 0.4360`)*",
        f"  - 30 s: **`{summary['fusion_30s']:.4f}`** *(vs. EEG `0.5200`, Stage 3.1A `0.5487 / 0.5525`)*",
        f"  - `ΔCE vs EEG`: **`{dl_f:+.5f}` bits** (CI `[{dl_lo:+.5f}, {dl_hi:+.5f}]`)",
        f"  - Rescue `P(IMU ✓ | EEG ✗)`: **`{rescue:.4f}`** | Oracle Union: **`{oracle:.4f}`**",
        "",
        "## Per-Seed & Negative Controls",
        "| Seed | IMU 10s | CE (bits) | Best ep | `shuffled` | `time_rev` | `same_lbl_donor` | `diff_lbl_donor` |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in per_seed_summaries:
        lines.append(
            f"| `{r['seed']}` | **{r['acc_10s']:.4f}** | `{r['ce_bits']:.5f}` | `{r['mean_best_ep']}` | "
            f"`{r['neg_shuf_acc']:.4f}` | `{r['neg_rev_acc']:.4f}` | `{r['neg_same_label_donor_acc']:.4f}` | `{r['neg_diff_label_donor_acc']:.4f}` |"
        )
    lines.extend([
        "",
        "## Window Position Profile (`pos 0..4`)",
        "| Stream | `pos0` | `pos1` | `pos2` | `pos3` | `pos4` |",
        "|---|---:|---:|---:|---:|---:|",
        f"| `M1 IMU TCN` | `{seg_accs_i['pos0']:.4f}` | `{seg_accs_i['pos1']:.4f}` | `{seg_accs_i['pos2']:.4f}` | `{seg_accs_i['pos3']:.4f}` | `{seg_accs_i['pos4']:.4f}` |",
        f"| `H1b + M1 Fusion` | `{seg_accs_f['pos0']:.4f}` | `{seg_accs_f['pos1']:.4f}` | `{seg_accs_f['pos2']:.4f}` | `{seg_accs_f['pos3']:.4f}` | `{seg_accs_f['pos4']:.4f}` |",
    ])
    md = "\n".join(lines)
    (out_dir / "M1_IMU_TCN_REPORT.md").write_text(md, encoding="utf-8")
    print(md)


if __name__ == "__main__":
    main()
