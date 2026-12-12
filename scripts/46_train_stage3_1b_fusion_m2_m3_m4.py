"""Stage 3.1B Phase B: Train & compare M2 (Concat), M3 (Reliability Gate), M4 (FiLM).

Warm-starts each fold-seed `DualPathCausalIMUTCN` from the saved `M1` checkpoint
(`m1_imu_tcn_s{s}_f{f:02d}.pt`), keeps `H1b-Causal v2` EEG logits strictly frozen as the
residual anchor (`z_final = w_eeg * z_eeg + delta_z`), and trains with:
  - Modality dropout (default p=0.15 on IMU, p=0.15 on EEG logits)
  - Auxiliary losses: `L_fused + lambda_imu * L_imu + lambda_hier * L_hier`
  - Lower LR on warm-started `imu_encoder`, higher LR on the new fusion head
  - Early stopping strictly on `calibration(f)` (`split == "calibration"`, 16 content items)
  - Exact temperature scaling on `calibration(f)` before one-shot `outer_test(f)` evaluation.

Transparency note:
  - `calibration(f)` and `outer_test(f)` use strictly `fold_{f:02d}` frozen `H1b-Causal v2` logits.
  - Because `24_train_ref_c.py` only exports `calibration` and `outer_test`, `inner_tr(f)` EEG
    logits use the outer-OOF frozen `H1b` predictions with Gaussian jitter/dropout during training;
    any final confirmatory claim must be re-verified with full nested inner-OOF EEG training.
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
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data.imu_sequence_builder import FAST_CHANNELS, SLOW_CHANNELS  # noqa: E402
from src.models.imu_dual_path_tcn import DualPathCausalIMUTCN  # noqa: E402
from src.models.stage3_1b_fusion import build_stage3_1b_fusion_model  # noqa: E402

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("stage3_1b_fusion")

HEMI_OF_SPK = np.array([0, 0, 1, 1], dtype=np.int64)
ECC_OF_SPK = np.array([1, 0, 0, 1], dtype=np.int64)
VARIANTS: tuple[str, ...] = ("m2_concat", "m3_gate", "m4_film")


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


def _eval_30s_acc(probs: np.ndarray, y: np.ndarray, trial_ids: np.ndarray) -> float:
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
                cal_by_fold[fnum] = {"gidx": g_idx, "eeg_canon_logits": canon_lg, "y_spk": true_spk}
    if not np.all(seen_outer):
        raise RuntimeError(f"Incomplete outer_test coverage: {int(seen_outer.sum())}/{n_total}")
    return {"eeg_outer": eeg_outer, "y_outer": y_outer, "fold_of_win": fold_of_win, "cal_by_fold": cal_by_fold}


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
    rng = np.random.default_rng(seed)
    donor = indices.copy()
    for k, gi in enumerate(indices):
        s, lbl, tid, wp = subjects[gi], y[gi], trial_ids[gi], win_pos[gi]
        if same_label:
            cands = indices[(subjects[indices] == s) & (y[indices] == lbl) & (trial_ids[indices] != tid) & (win_pos[indices] == wp)]
        else:
            cands = indices[(subjects[indices] == s) & (y[indices] != lbl) & (trial_ids[indices] != tid) & (win_pos[indices] == wp)]
        if len(cands) > 0:
            donor[k] = int(rng.choice(cands))
    return donor


@torch.no_grad()
def _predict_fusion(
    model: nn.Module,
    z_eeg_np: np.ndarray,
    slow_np: np.ndarray,
    fast_np: np.ndarray,
    t_norm_np: np.ndarray,
    has_np: np.ndarray,
    device: torch.device,
    batch_size: int = 256,
) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    n = len(z_eeg_np)
    lg_out = np.zeros((n, 4), dtype=np.float64)
    g_out = np.zeros(n, dtype=np.float64)
    for i0 in range(0, n, batch_size):
        i1 = min(i0 + batch_size, n)
        out = model(
            torch.from_numpy(z_eeg_np[i0:i1]).to(device, non_blocking=True),
            torch.from_numpy(slow_np[i0:i1]).to(device, non_blocking=True),
            torch.from_numpy(fast_np[i0:i1]).to(device, non_blocking=True),
            torch.from_numpy(t_norm_np[i0:i1]).to(device, non_blocking=True),
            has_imu=torch.from_numpy(has_np[i0:i1]).to(device, non_blocking=True),
        )
        lg_out[i0:i1] = out["logits_fused"].detach().cpu().numpy().astype(np.float64)
        g_out[i0:i1] = out["gate_eff"].detach().cpu().numpy().astype(np.float64)
    return lg_out, g_out


def train_fusion_fold_seed(
    *,
    variant: str,
    fnum: int,
    seed: int,
    m1_ckpt: dict[str, Any],
    eeg_outer: np.ndarray,
    cal_eeg_lg: np.ndarray,
    cal_gidx: np.ndarray,
    slow_all: np.ndarray,
    fast_all: np.ndarray,
    has_imu: np.ndarray,
    y_all: np.ndarray,
    fold_of_win: np.ndarray,
    subjects: np.ndarray,
    trial_ids: np.ndarray,
    win_pos: np.ndarray,
    content_tid: np.ndarray,
    device: torch.device,
    epochs: int = 30,
    batch_size: int = 128,
    lr_head: float = 2e-3,
    lr_imu: float = 3e-4,
    weight_decay: float = 2e-2,
    dropout: float = 0.25,
    mod_drop_imu: float = 0.15,
    mod_drop_eeg: float = 0.15,
    eeg_jitter_std: float = 0.05,
    lambda_imu: float = 0.25,
    lambda_hier: float = 0.15,
    patience: int = 8,
) -> dict[str, Any]:
    _seed_everything(seed + fnum * 1000)

    te_mask = fold_of_win == fnum
    cal_mask = np.zeros(len(y_all), dtype=bool)
    cal_mask[cal_gidx] = True
    itr_mask = (~te_mask) & (~cal_mask)

    assert not np.any(itr_mask & cal_mask)
    assert not np.any(itr_mask & te_mask)
    assert not np.any(cal_mask & te_mask)
    assert not (set(content_tid[itr_mask].tolist()) & set(content_tid[cal_mask].tolist()))
    assert not (set(content_tid[itr_mask].tolist()) & set(content_tid[te_mask].tolist()))
    assert not (set(content_tid[cal_mask].tolist()) & set(content_tid[te_mask].tolist()))

    itr_idx = np.where(itr_mask)[0]
    te_idx = np.where(te_mask)[0]
    t_norm_all = (win_pos.astype(np.float32) / 4.0)

    slow_scale = m1_ckpt["slow_scale"].astype(np.float32)
    fast_scale = m1_ckpt["fast_scale"].astype(np.float32)

    def _scale(s_a: np.ndarray, f_a: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return (s_a / slow_scale[None, None, :]).astype(np.float32), (f_a / fast_scale[None, None, :]).astype(np.float32)

    # Temperature-scale EEG anchor strictly on calibration(f)
    tau_eeg = _fit_temperature_1d(cal_eeg_lg, y_all[cal_gidx])
    ze_tr = (tau_eeg * eeg_outer[itr_idx]).astype(np.float32)
    ze_va = (tau_eeg * cal_eeg_lg).astype(np.float32)
    ze_te = (tau_eeg * eeg_outer[te_idx]).astype(np.float32)

    s_tr, f_tr = _scale(slow_all[itr_idx], fast_all[itr_idx])
    s_va, f_va = _scale(slow_all[cal_gidx], fast_all[cal_gidx])
    s_te, f_te = _scale(slow_all[te_idx], fast_all[te_idx])

    y_tr = y_all[itr_idx]
    h_tr = HEMI_OF_SPK[y_tr]
    e_tr = ECC_OF_SPK[y_tr]

    ds_tr = TensorDataset(
        torch.from_numpy(ze_tr),
        torch.from_numpy(s_tr),
        torch.from_numpy(f_tr),
        torch.from_numpy(t_norm_all[itr_idx]),
        torch.from_numpy(has_imu[itr_idx].astype(np.float32)),
        torch.from_numpy(y_tr.astype(np.int64)),
        torch.from_numpy(h_tr.astype(np.int64)),
        torch.from_numpy(e_tr.astype(np.int64)),
    )
    dl_tr = DataLoader(ds_tr, batch_size=batch_size, shuffle=True, drop_last=False)

    imu_enc = DualPathCausalIMUTCN(
        slow_in_ch=len(SLOW_CHANNELS),
        fast_in_ch=len(FAST_CHANNELS),
        path_dim=int(m1_ckpt["path_dim"]),
        embed_dim=int(m1_ckpt["embed_dim"]),
        dropout=float(m1_ckpt["dropout"]),
    )
    imu_enc.load_state_dict(m1_ckpt["state_dict"], strict=True)
    model = build_stage3_1b_fusion_model(variant, imu_enc, embed_dim=int(m1_ckpt["embed_dim"]), dropout=dropout).to(device)

    imu_params = list(model.imu_encoder.parameters())
    imu_ids = {id(pt) for pt in imu_params}
    head_params = [pt for pt in model.parameters() if id(pt) not in imu_ids]
    opt = torch.optim.AdamW(
        [{"params": imu_params, "lr": lr_imu}, {"params": head_params, "lr": lr_head}],
        weight_decay=weight_decay,
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr_head * 0.05)

    best_val_ce = float("inf")
    best_state = copy.deepcopy(model.state_dict())
    best_ep = 0
    bad_eps = 0
    va_y = y_all[cal_gidx]
    va_has = has_imu[cal_gidx].astype(np.float32)
    te_has = has_imu[te_idx].astype(np.float32)

    for ep in range(1, epochs + 1):
        model.train()
        for zeb, sb, fb, tnb, hb, yb, hmb, ecb in dl_tr:
            zeb = zeb.to(device, non_blocking=True)
            sb = sb.to(device, non_blocking=True)
            fb = fb.to(device, non_blocking=True)
            tnb = tnb.to(device, non_blocking=True)
            hb = hb.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)
            hmb = hmb.to(device, non_blocking=True)
            ecb = ecb.to(device, non_blocking=True)

            # Mild modality dropout (never drops both simultaneously) + EEG logit jitter
            if eeg_jitter_std > 0:
                zeb = zeb + eeg_jitter_std * torch.randn_like(zeb)
            bsz = zeb.shape[0]
            drop_i = (torch.rand(bsz, device=device) < mod_drop_imu)
            drop_e = (torch.rand(bsz, device=device) < mod_drop_eeg) & (~drop_i)
            hb_eff = hb * (~drop_i).float()
            zeb_eff = zeb * (~drop_e).float().unsqueeze(-1)

            opt.zero_grad(set_to_none=True)
            out = model(zeb_eff, sb, fb, tnb, has_imu=hb_eff)
            l_fus = F.cross_entropy(out["logits_fused"], yb)
            vi = hb_eff > 0.5
            if torch.any(vi):
                l_imu = F.cross_entropy(out["logits_imu"][vi], yb[vi])
                l_h = 0.5 * F.cross_entropy(out["logits_hemi"][vi], hmb[vi]) + 0.5 * F.cross_entropy(out["logits_ecc"][vi], ecb[vi])
            else:
                l_imu = torch.tensor(0.0, device=device)
                l_h = torch.tensor(0.0, device=device)
            loss = l_fus + lambda_imu * l_imu + lambda_hier * l_h
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()

        va_lg, _ = _predict_fusion(model, ze_va, s_va, f_va, t_norm_all[cal_gidx], va_has, device)
        va_p = np.clip(_softmax(va_lg), 1e-12, 1.0)
        va_ce = float(-np.mean(np.log2(va_p[np.arange(len(va_y)), va_y])))
        if va_ce < best_val_ce - 1e-5:
            best_val_ce = va_ce
            best_state = copy.deepcopy(model.state_dict())
            best_ep = ep
            bad_eps = 0
        else:
            bad_eps += 1
            if bad_eps >= patience:
                break

    model.load_state_dict(best_state)
    cal_lg_out, _ = _predict_fusion(model, ze_va, s_va, f_va, t_norm_all[cal_gidx], va_has, device)
    te_lg, te_gate = _predict_fusion(model, ze_te, s_te, f_te, t_norm_all[te_idx], te_has, device)

    # Exact fallback & negative controls on outer_test
    lg_zero_imu, _ = _predict_fusion(model, ze_te, np.zeros_like(s_te), np.zeros_like(f_te), t_norm_all[te_idx], te_has, device)
    lg_zero_eeg, _ = _predict_fusion(model, np.zeros_like(ze_te), s_te, f_te, t_norm_all[te_idx], te_has, device)
    w_e_val = float(model.w_eeg.detach().cpu().item())
    zero_imu_diff = float(np.max(np.abs(lg_zero_imu - w_e_val * ze_te)))

    te_v_loc = has_imu[te_idx]
    te_v_gidx = te_idx[te_v_loc]
    rng = np.random.default_rng(seed + fnum * 97)
    shuf = rng.permutation(len(te_v_gidx))
    lg_shuf, _ = _predict_fusion(model, ze_te[te_v_loc], s_te[te_v_loc][shuf], f_te[te_v_loc][shuf], t_norm_all[te_v_gidx], np.ones(len(te_v_gidx), dtype=np.float32), device)
    lg_rev, _ = _predict_fusion(model, ze_te[te_v_loc], s_te[te_v_loc][:, ::-1, :].copy(), f_te[te_v_loc][:, ::-1, :].copy(), t_norm_all[te_v_gidx], np.ones(len(te_v_gidx), dtype=np.float32), device)

    d_diff = _make_donor_indices(te_v_gidx, subjects, y_all, trial_ids, win_pos, same_label=False, seed=seed + 23 + fnum)
    sd_d, fd_d = _scale(slow_all[d_diff], fast_all[d_diff])
    lg_diff_d, _ = _predict_fusion(model, ze_te[te_v_loc], sd_d, fd_d, t_norm_all[te_v_gidx], np.ones(len(te_v_gidx), dtype=np.float32), device)

    return {
        "best_ep": best_ep,
        "best_val_ce_bits": round(best_val_ce, 5),
        "tau_eeg": tau_eeg,
        "cal_gidx": cal_gidx,
        "cal_logits": cal_lg_out,
        "te_gidx": te_idx,
        "te_logits": te_lg,
        "te_gate": te_gate,
        "zero_imu_max_diff": zero_imu_diff,
        "zero_eeg_acc": float(np.mean(np.argmax(lg_zero_eeg[te_v_loc], axis=1) == y_all[te_v_gidx])),
        "shuf_imu_acc": float(np.mean(np.argmax(lg_shuf, axis=1) == y_all[te_v_gidx])),
        "rev_imu_acc": float(np.mean(np.argmax(lg_rev, axis=1) == y_all[te_v_gidx])),
        "diff_donor_acc": float(np.mean(np.argmax(lg_diff_d, axis=1) == y_all[te_v_gidx])),
    }


def main() -> None:
    p = argparse.ArgumentParser(description="Stage 3.1B Phase B: M2/M3/M4 residual fusion suite")
    p.add_argument("--imu-seq-npz", required=True)
    p.add_argument("--m1-dir", required=True)
    p.add_argument("--eeg-logits-dir", required=True)
    p.add_argument("--seeds", type=int, nargs="+", default=[42, 100, 2026])
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--lr-head", type=float, default=2e-3)
    p.add_argument("--lr-imu", type=float, default=3e-4)
    p.add_argument("--mod-drop-imu", type=float, default=0.15)
    p.add_argument("--mod-drop-eeg", type=float, default=0.15)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--out-dir", required=True)
    args = p.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    m1_dir = Path(args.m1_dir)

    z = np.load(args.imu_seq_npz, allow_pickle=True)
    slow_all = z["slow"].astype(np.float32)
    fast_all = z["fast"].astype(np.float32)
    has_imu = z["has_imu"].astype(bool)
    subjects = z["subject"].astype(np.int64)
    trial_ids = z["trial_id_num"].astype(np.int64)
    win_pos = z["win_pos"].astype(np.int64)
    content_tid = z["content_tid"].astype(str)
    n_total = len(slow_all)

    eeg_bundle = _load_frozen_eeg_folds(Path(args.eeg_logits_dir), n_total)
    y_all = eeg_bundle["y_outer"]
    fold_of_win = eeg_bundle["fold_of_win"]
    cal_by_fold = eeg_bundle["cal_by_fold"]
    eeg_outer = eeg_bundle["eeg_outer"]

    # Load M1 ensemble reference (45.54% / 56.56%) for paired comparison
    m1_oof = np.load(m1_dir / "m1_imu_tcn_ensemble_oof.npz", allow_pickle=True)
    probs_eeg_ref = m1_oof["probs_eeg_cal"].astype(np.float64)
    probs_m1_fus_ref = m1_oof["probs_fus_cal"].astype(np.float64)

    summary_rows: dict[str, Any] = {}
    all_probs: dict[str, np.ndarray] = {}
    for variant in VARIANTS:
        ens_outer_lg = np.zeros((n_total, 4), dtype=np.float64)
        ens_outer_gate = np.zeros(n_total, dtype=np.float64)
        ens_cal_lg: dict[int, np.ndarray] = {}
        zero_diffs, z_eeg_accs, shuf_accs, rev_accs, diff_accs = [], [], [], [], []
        seed_accs = []

        for seed in args.seeds:
            seed_outer = np.zeros((n_total, 4), dtype=np.float64)
            for fnum in range(5):
                ckpt_p = m1_dir / f"m1_imu_tcn_s{seed}_f{fnum:02d}.pt"
                if not ckpt_p.exists():
                    raise FileNotFoundError(f"Missing M1 checkpoint: {ckpt_p}")
                m1_ckpt = torch.load(ckpt_p, map_location="cpu", weights_only=False)
                cal_info = cal_by_fold[fnum]
                res = train_fusion_fold_seed(
                    variant=variant,
                    fnum=fnum,
                    seed=seed,
                    m1_ckpt=m1_ckpt,
                    eeg_outer=eeg_outer,
                    cal_eeg_lg=cal_info["eeg_canon_logits"],
                    cal_gidx=cal_info["gidx"],
                    slow_all=slow_all,
                    fast_all=fast_all,
                    has_imu=has_imu,
                    y_all=y_all,
                    fold_of_win=fold_of_win,
                    subjects=subjects,
                    trial_ids=trial_ids,
                    win_pos=win_pos,
                    content_tid=content_tid,
                    device=device,
                    epochs=args.epochs,
                    batch_size=args.batch_size,
                    lr_head=args.lr_head,
                    lr_imu=args.lr_imu,
                    mod_drop_imu=args.mod_drop_imu,
                    mod_drop_eeg=args.mod_drop_eeg,
                )
                seed_outer[res["te_gidx"]] = res["te_logits"]
                ens_outer_gate[res["te_gidx"]] += res["te_gate"] / len(args.seeds)
                ens_cal_lg[fnum] = ens_cal_lg.get(fnum, 0.0) + res["cal_logits"] / len(args.seeds)
                zero_diffs.append(res["zero_imu_max_diff"])
                z_eeg_accs.append(res["zero_eeg_acc"])
                shuf_accs.append(res["shuf_imu_acc"])
                rev_accs.append(res["rev_imu_acc"])
                diff_accs.append(res["diff_donor_acc"])
            ens_outer_lg += seed_outer / len(args.seeds)
            seed_accs.append(round(float(np.mean(np.argmax(seed_outer[has_imu], axis=1) == y_all[has_imu])), 4))
            logger.info("%s seed=%d | 10s_acc=%.4f", variant, seed, seed_accs[-1])

        # Fold-wise calibration on calibration(f) before outer_test evaluation
        probs_cal = np.zeros((n_total, 4), dtype=np.float64)
        for fnum in range(5):
            te_mask = fold_of_win == fnum
            cal_info = cal_by_fold[fnum]
            tau_f = _fit_temperature_1d(ens_cal_lg[fnum], cal_info["y_spk"])
            probs_cal[te_mask] = _softmax(tau_f * ens_outer_lg[te_mask])
        all_probs[variant] = probs_cal

        m = has_imu
        ym = y_all[m]
        gm = content_tid[m]
        pm = np.clip(probs_cal[m], 1e-12, 1.0)
        pe = np.clip(probs_eeg_ref[m], 1e-12, 1.0)
        p1 = np.clip(probs_m1_fus_ref[m], 1e-12, 1.0)
        ar = np.arange(len(ym))
        ok_m = (np.argmax(pm, axis=1) == ym).astype(np.float64)
        ok_e = (np.argmax(pe, axis=1) == ym).astype(np.float64)
        ok_1 = (np.argmax(p1, axis=1) == ym).astype(np.float64)
        ce_m = -np.log2(pm[ar, ym])
        ce_e = -np.log2(pe[ar, ym])
        ce_1 = -np.log2(p1[ar, ym])

        da_e, da_e_lo, da_e_hi = _cluster_bootstrap_mean(ok_m - ok_e, gm)
        dl_e, dl_e_lo, dl_e_hi = _cluster_bootstrap_mean(ce_e - ce_m, gm)
        da_1, da_1_lo, da_1_hi = _cluster_bootstrap_mean(ok_m - ok_1, gm)
        dl_1, dl_1_lo, dl_1_hi = _cluster_bootstrap_mean(ce_1 - ce_m, gm)
        n_subj_beat_eeg = sum(
            1 for s in range(1, 17)
            if float(np.mean(ok_m[subjects[m] == s])) > float(np.mean(ok_e[subjects[m] == s]))
        )
        pos_accs = {f"pos{wp}": round(float(np.mean(ok_m[win_pos[m] == wp])), 4) for wp in range(5)}
        pos_gates = {f"pos{wp}": round(float(np.mean(ens_outer_gate[m][win_pos[m] == wp])), 4) for wp in range(5)}

        summary_rows[variant] = {
            "seed_accs": seed_accs,
            "acc_10s": round(float(np.mean(ok_m)), 4),
            "acc_30s": round(_eval_30s_acc(probs_cal, y_all, trial_ids), 4),
            "ce_bits": round(float(np.mean(ce_m)), 5),
            "delta_acc_vs_eeg": round(da_e, 4),
            "delta_acc_vs_eeg_ci95": [round(da_e_lo, 4), round(da_e_hi, 4)],
            "delta_ce_vs_eeg": round(dl_e, 5),
            "delta_ce_vs_eeg_ci95": [round(dl_e_lo, 5), round(dl_e_hi, 5)],
            "delta_acc_vs_m1_static": round(da_1, 4),
            "delta_acc_vs_m1_static_ci95": [round(da_1_lo, 4), round(da_1_hi, 4)],
            "delta_ce_vs_m1_static": round(dl_1, 5),
            "delta_ce_vs_m1_static_ci95": [round(dl_1_lo, 5), round(dl_1_hi, 5)],
            "n_subj_beat_eeg": n_subj_beat_eeg,
            "pos_accs": pos_accs,
            "pos_gates": pos_gates,
            "zero_imu_max_diff": round(float(np.max(zero_diffs)), 8),
            "zero_eeg_acc": round(float(np.mean(z_eeg_accs)), 4),
            "shuf_imu_acc": round(float(np.mean(shuf_accs)), 4),
            "rev_imu_acc": round(float(np.mean(rev_accs)), 4),
            "diff_donor_acc": round(float(np.mean(diff_accs)), 4),
        }

    (out_dir / "stage3_1b_fusion_summary.json").write_text(json.dumps(summary_rows, indent=2), encoding="utf-8")
    np.savez_compressed(out_dir / "stage3_1b_fusion_oof.npz", y=y_all, has_imu=has_imu, **all_probs)

    # Markdown report
    ref_eeg_10 = float(np.mean(np.argmax(probs_eeg_ref[has_imu], axis=1) == y_all[has_imu]))
    ref_m1_10 = float(np.mean(np.argmax(probs_m1_fus_ref[has_imu], axis=1) == y_all[has_imu]))
    ref_m1_30 = _eval_30s_acc(probs_m1_fus_ref, y_all, trial_ids)
    lines = [
        "# Stage 3.1B Phase B: Representation-Level Residual Fusion (`M2`, `M3`, `M4`)",
        "",
        f"- **Reference `M0` Frozen `H1b-Causal v2` EEG**: 10 s = `{ref_eeg_10:.4f}`, 30 s = `{_eval_30s_acc(probs_eeg_ref, y_all, trial_ids):.4f}`",
        f"- **Reference `M1 + Static Cal`**: 10 s = **`{ref_m1_10:.4f}`**, 30 s = **`{ref_m1_30:.4f}`**",
        f"- **Seeds**: `{args.seeds}` | **ModDrop**: `imu={args.mod_drop_imu}`, `eeg={args.mod_drop_eeg}`",
        "",
        "## 1. Model Comparison (3-Seed Ensembles, Calibrated on `calibration(f)`)",
        "| Variant | 10s Acc | 30s Acc | CE (bits) | `ΔAcc` vs EEG | `ΔCE` vs M1-Static (CI95) | Subj > EEG | `zero_imu` diff |",
        "|---|---:|---:|---:|---:|---|---:|---:|",
    ]
    for vn, r in summary_rows.items():
        lines.append(
            f"| `{vn}` | **{r['acc_10s']:.4f}** | **{r['acc_30s']:.4f}** | `{r['ce_bits']:.5f}` | "
            f"`{r['delta_acc_vs_eeg']:+.4f}` | `{r['delta_ce_vs_m1_static']:+.5f}` `[{r['delta_ce_vs_m1_static_ci95'][0]:+.5f}, {r['delta_ce_vs_m1_static_ci95'][1]:+.5f}]` | "
            f"`{r['n_subj_beat_eeg']}/16` | `{r['zero_imu_max_diff']:.2e}` |"
        )
    lines.extend([
        "",
        "## 2. Window Position Accuracy (`pos 0..4`) & Negative Controls",
        "| Variant | `pos0` | `pos1` | `pos2` | `pos3` | `pos4` | `zero_eeg` | `shuf_imu` | `rev_imu` | `diff_donor` |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for vn, r in summary_rows.items():
        pa = r["pos_accs"]
        lines.append(
            f"| `{vn}` | `{pa['pos0']:.4f}` | `{pa['pos1']:.4f}` | `{pa['pos2']:.4f}` | `{pa['pos3']:.4f}` | `{pa['pos4']:.4f}` | "
            f"`{r['zero_eeg_acc']:.4f}` | `{r['shuf_imu_acc']:.4f}` | `{r['rev_imu_acc']:.4f}` | `{r['diff_donor_acc']:.4f}` |"
        )
    if "m3_gate" in summary_rows:
        pg = summary_rows["m3_gate"]["pos_gates"]
        lines.extend([
            "",
            "## 3. Learned `M3` Effective Gate Weights Across Trial Time",
            f"- `pos0`: **`{pg['pos0']:.3f}`** | `pos1`: `{pg['pos1']:.3f}` | `pos2`: `{pg['pos2']:.3f}` | `pos3`: `{pg['pos3']:.3f}` | `pos4`: **`{pg['pos4']:.3f}`**",
        ])
    md = "\n".join(lines)
    (out_dir / "STAGE_3_1B_FUSION_REPORT.md").write_text(md, encoding="utf-8")
    print(md)


if __name__ == "__main__":
    main()
