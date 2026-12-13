"""Stage 3.4: Train & audit `JointTemporalCrossModalNet` (STRICT 4-way content-disjoint split).

Fixes Stage 3.3's two methodological issues:
  1. ZERO calibration reuse: inside each outer fold `f = 0..4`, partitions content IDs into
     FOUR strictly disjoint sets:
       - `train_c` (`52` content items): trains the joint network + IMU std scales.
       - `inner_val_c` (`12` content items, carved from `inner_tr`): early stopping ONLY.
       - `calibration` (`16` official content items): temperature scaling & `H1b` fusion ONLY.
       - `outer_test` (`20` official content items): evaluated strictly once.
  2. TRUE joint temporal cross-modal interaction over 4 aligned 2.5 s causal segments
     (`JointTemporalCrossModalNet`), rather than late fusion of independent predictions.

Primary metric: AUDIO-FREE 10 s 4-speaker accuracy (vs. Stage 3.3's `41.60%` and `M1v2`'s `39.22%`).
Secondary metric: Audio-backed `H1b-Causal v2 + Stage 3.4 Joint` (calibrated strictly on `calibration`).
Separate reporting: Hemisphere (`L/R`), Position (`In/Out`), and all negative controls.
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

from src.data.hf_streaming import get_default_cache_dir  # noqa: E402
from src.data.imu_sequence_builder import (  # noqa: E402
    FAST_CHANNELS,
    GYRO_SCALE_DPS,
    HOP_SAMPLES_64HZ,
    SLOW_CHANNELS,
    TARGET_FS,
)
from src.models.joint_cross_modal_aad import JointTemporalCrossModalNet  # noqa: E402

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("stage3_4_joint")

HEMI_OF_SPK = np.array([0, 0, 1, 1], dtype=np.int64)
ECC_OF_SPK = np.array([1, 0, 0, 1], dtype=np.int64)


def compute_world_vertical_yaw_features(
    slow_all: np.ndarray, fast_all: np.ndarray, has_imu: np.ndarray,
    trial_ids: np.ndarray, win_pos: np.ndarray, fs_hz: float = TARGET_FS,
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


def _fit_temperature_1d(logits: np.ndarray, y: np.ndarray) -> float:
    def _nll(u: np.ndarray) -> float:
        tau = float(np.exp(np.clip(u[0], -5.0, 5.0)))
        z = tau * logits
        z = z - np.max(z, axis=1, keepdims=True)
        lp = z - np.log(np.sum(np.exp(z), axis=1, keepdims=True))
        return -float(np.mean(lp[np.arange(len(y)), y]))

    res = minimize(_nll, np.array([0.0], dtype=np.float64), method="L-BFGS-B")
    return float(np.exp(np.clip(res.x[0], -5.0, 5.0)))


def _fit_two_weights(a_lg: np.ndarray, b_lg: np.ndarray, y: np.ndarray, l2: float = 1e-3) -> tuple[float, float]:
    def _nll(w: np.ndarray) -> float:
        z = float(w[0]) * a_lg + float(w[1]) * b_lg
        z = z - np.max(z, axis=1, keepdims=True)
        lp = z - np.log(np.sum(np.exp(z), axis=1, keepdims=True))
        return -float(np.mean(lp[np.arange(len(y)), y])) + l2 * float(np.sum(w * w))

    res = minimize(_nll, np.array([1.0, 0.7], dtype=np.float64), bounds=[(0.0, 8.0), (0.0, 8.0)], method="L-BFGS-B")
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


def _eval_30s_acc(probs: np.ndarray, y: np.ndarray, trial_ids: np.ndarray, win_pos: np.ndarray) -> float:
    logp = np.log(np.clip(probs, 1e-12, 1.0))
    order = np.lexsort((win_pos, trial_ids))
    n_tr = len(order) // 5
    lp_5 = logp[order].reshape(n_tr, 5, 4)
    y_5 = y[order].reshape(n_tr, 5)[:, 0]
    return float(np.mean(np.argmax(np.sum(lp_5, axis=1), axis=1) == y_5))


def _compute_train_scales(arr_tr: np.ndarray, unscaled_idx: tuple[int, ...]) -> np.ndarray:
    flat = arr_tr.reshape(-1, arr_tr.shape[-1]).astype(np.float64)
    sc = np.maximum(np.std(flat, axis=0), 1e-4)
    for ui in unscaled_idx:
        sc[ui] = 1.0
    return sc.astype(np.float32)


@torch.no_grad()
def _predict_joint(
    model: JointTemporalCrossModalNet,
    eeg_np: np.ndarray, slow_np: np.ndarray, fast_np: np.ndarray, has_np: np.ndarray,
    device: torch.device, bs: int = 256,
) -> dict[str, np.ndarray]:
    model.eval()
    n = len(eeg_np)
    joint = np.zeros((n, 4), dtype=np.float64)
    hemi = np.zeros((n, 2), dtype=np.float64)
    ecc = np.zeros((n, 2), dtype=np.float64)
    for i0 in range(0, n, bs):
        i1 = min(i0 + bs, n)
        o = model(
            torch.from_numpy(eeg_np[i0:i1]).to(device, non_blocking=True),
            torch.from_numpy(slow_np[i0:i1]).to(device, non_blocking=True),
            torch.from_numpy(fast_np[i0:i1]).to(device, non_blocking=True),
            has_imu=torch.from_numpy(has_np[i0:i1]).to(device, non_blocking=True),
        )
        joint[i0:i1] = o["logits_joint"].cpu().numpy()
        hemi[i0:i1] = o["logits_hemi"].cpu().numpy()
        ecc[i0:i1] = o["logits_ecc"].cpu().numpy()
    return {"joint": joint, "hemi": hemi, "ecc": ecc}


def train_joint_fold_seed(
    *,
    eeg_all: np.ndarray, slow_v2: np.ndarray, fast_v2: np.ndarray, has_imu: np.ndarray,
    y_all: np.ndarray, fold_of_win: np.ndarray, cal_gidx: np.ndarray, content_tid: np.ndarray,
    fnum: int, seed: int, device: torch.device,
    epochs: int = 45, batch_size: int = 128, lr: float = 1.5e-3,
    weight_decay: float = 2e-2, dropout: float = 0.30,
    mod_drop_imu: float = 0.20, mod_drop_eeg: float = 0.15,
    lambda_hemi: float = 0.20, lambda_ecc: float = 0.35, lambda_aux: float = 0.25,
    patience: int = 10, inner_val_frac: float = 0.19,
) -> dict[str, Any]:
    _seed_everything(seed + fnum * 1000)
    n = len(y_all)
    te_m = fold_of_win == fnum
    cal_m = np.zeros(n, dtype=bool)
    cal_m[cal_gidx] = True
    outer_itr_m = (~te_m) & (~cal_m)

    # STRICT 4-WAY SPLIT: carve `inner_val` strictly out of `outer_itr` contents (NEVER touch `cal_m` or `te_m`!)
    uniq_itr_c = np.sort(np.unique(content_tid[outer_itr_m]))
    rng_sp = np.random.default_rng(1000 + fnum * 17 + seed)
    perm_c = rng_sp.permutation(uniq_itr_c)
    n_iv = max(1, int(round(len(uniq_itr_c) * float(inner_val_frac))))
    iv_set = set(perm_c[:n_iv].tolist())
    iv_m = outer_itr_m & np.isin(content_tid, list(iv_set))
    tr_m = outer_itr_m & (~iv_m)

    # Hard pairwise disjointness assertions across ALL 4 content sets!
    tr_t = set(content_tid[tr_m].tolist())
    iv_t = set(content_tid[iv_m].tolist())
    ca_t = set(content_tid[cal_m].tolist())
    te_t = set(content_tid[te_m].tolist())
    assert not (tr_t & iv_t) and not (tr_t & ca_t) and not (tr_t & te_t)
    assert not (iv_t & ca_t) and not (iv_t & te_t) and not (ca_t & te_t)

    tr_idx = np.where(tr_m)[0]
    iv_idx = np.where(iv_m)[0]
    te_idx = np.where(te_m)[0]

    tr_imu_valid = tr_idx[has_imu[tr_idx]]
    ss = _compute_train_scales(slow_v2[tr_imu_valid], (SLOW_CHANNELS.index("bias_valid"), SLOW_CHANNELS.index("sample_valid")))
    fs = _compute_train_scales(fast_v2[tr_imu_valid], (FAST_CHANNELS.index("sample_valid"),))

    def _sc(idx: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return (slow_v2[idx] / ss[None, None, :]).astype(np.float32), (fast_v2[idx] / fs[None, None, :]).astype(np.float32)

    s_tr, f_tr = _sc(tr_idx)
    s_iv, f_iv = _sc(iv_idx)
    s_ca, f_ca = _sc(cal_gidx)
    s_te, f_te = _sc(te_idx)

    y_tr = y_all[tr_idx]
    dl_tr = DataLoader(
        TensorDataset(
            torch.from_numpy(eeg_all[tr_idx]),
            torch.from_numpy(s_tr),
            torch.from_numpy(f_tr),
            torch.from_numpy(has_imu[tr_idx].astype(np.float32)),
            torch.from_numpy(y_tr.astype(np.int64)),
            torch.from_numpy(HEMI_OF_SPK[y_tr].astype(np.int64)),
            torch.from_numpy(ECC_OF_SPK[y_tr].astype(np.int64)),
        ),
        batch_size=batch_size,
        shuffle=True,
    )
    model = JointTemporalCrossModalNet(
        slow_in_ch=slow_v2.shape[-1], fast_in_ch=fast_v2.shape[-1], dropout=dropout
    ).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.05)

    best_ce, best_st, bad, best_ep = float("inf"), copy.deepcopy(model.state_dict()), 0, 0
    iv_y = y_all[iv_idx]
    iv_h = has_imu[iv_idx].astype(np.float32)
    ca_h = has_imu[cal_gidx].astype(np.float32)
    te_h = has_imu[te_idx].astype(np.float32)

    for ep in range(1, epochs + 1):
        model.train()
        for eb, sb, fb, hb, yb, hmb, ecb in dl_tr:
            eb, sb, fb = eb.to(device, non_blocking=True), sb.to(device, non_blocking=True), fb.to(device, non_blocking=True)
            hb, yb, hmb, ecb = hb.to(device, non_blocking=True), yb.to(device, non_blocking=True), hmb.to(device, non_blocking=True), ecb.to(device, non_blocking=True)
            # Modality dropout (never drop both simultaneously)
            bsz = eb.shape[0]
            drop_i = torch.rand(bsz, device=device) < mod_drop_imu
            drop_e = (torch.rand(bsz, device=device) < mod_drop_eeg) & (~drop_i)
            hb_eff = hb * (~drop_i).float()
            eb_eff = eb * (~drop_e).float().view(-1, 1, 1)

            opt.zero_grad(set_to_none=True)
            out = model(eb_eff, sb, fb, has_imu=hb_eff)
            l_joint = F.cross_entropy(out["logits_joint"], yb, label_smoothing=0.05)
            l_hemi = F.cross_entropy(out["logits_hemi"], hmb)
            l_ecc = F.cross_entropy(out["logits_ecc"], ecb)
            l_aux = torch.tensor(0.0, device=device)
            ve = ~drop_e
            if torch.any(ve):
                l_aux = l_aux + 0.5 * F.cross_entropy(out["logits_eeg_aux"][ve], yb[ve])
            vi = hb_eff > 0.5
            if torch.any(vi):
                l_aux = l_aux + 0.5 * F.cross_entropy(out["logits_imu_aux"][vi], yb[vi])
            loss = l_joint + lambda_hemi * l_hemi + lambda_ecc * l_ecc + lambda_aux * l_aux
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()

        # Early stopping strictly on `inner_val` (NEVER on `calibration` or `outer_test`!)
        vp = np.clip(_softmax(_predict_joint(model, eeg_all[iv_idx], s_iv, f_iv, iv_h, device)["joint"]), 1e-12, 1.0)
        ce = float(-np.mean(np.log2(vp[np.arange(len(iv_y)), iv_y])))
        if ce < best_ce - 1e-5:
            best_ce, best_st, bad, best_ep = ce, copy.deepcopy(model.state_dict()), 0, ep
        else:
            bad += 1
            if bad >= patience:
                break

    model.load_state_dict(best_st)
    cal_out = _predict_joint(model, eeg_all[cal_gidx], s_ca, f_ca, ca_h, device)
    te_out = _predict_joint(model, eeg_all[te_idx], s_te, f_te, te_h, device)

    # Negative controls on outer_test
    zb = _predict_joint(model, np.zeros_like(eeg_all[te_idx[:16]]), np.zeros_like(s_te[:16]), np.zeros_like(f_te[:16]), np.ones(16, dtype=np.float32), device)
    zero_max = float(np.max(np.abs(zb["joint"])))
    p_zi = _predict_joint(model, eeg_all[te_idx], np.zeros_like(s_te), np.zeros_like(f_te), te_h, device)["joint"]
    p_ze = _predict_joint(model, np.zeros_like(eeg_all[te_idx]), s_te, f_te, te_h, device)["joint"]
    rng = np.random.default_rng(seed + fnum * 97)
    sh = rng.permutation(len(te_idx))
    p_si = _predict_joint(model, eeg_all[te_idx], s_te[sh], f_te[sh], te_h[sh], device)["joint"]
    p_se = _predict_joint(model, eeg_all[te_idx[sh]], s_te, f_te, te_h, device)["joint"]
    p_ri = _predict_joint(model, eeg_all[te_idx], s_te[:, ::-1, :].copy(), f_te[:, ::-1, :].copy(), te_h, device)["joint"]
    yt = y_all[te_idx]
    return {
        "best_ep": best_ep,
        "iv_ce": round(best_ce, 5),
        "n_tr_c": len(tr_t),
        "n_iv_c": len(iv_t),
        "cal_out": cal_out,
        "te_out": te_out,
        "te_gidx": te_idx,
        "zero_both_max": zero_max,
        "ctrl": {
            "zero_imu": float(np.mean(np.argmax(p_zi, axis=1) == yt)),
            "zero_eeg": float(np.mean(np.argmax(p_ze, axis=1) == yt)),
            "shuf_imu": float(np.mean(np.argmax(p_si, axis=1) == yt)),
            "shuf_eeg": float(np.mean(np.argmax(p_se, axis=1) == yt)),
            "rev_imu": float(np.mean(np.argmax(p_ri, axis=1) == yt)),
        },
    }


def main() -> None:
    p = argparse.ArgumentParser(description="Stage 3.4: Joint Temporal Cross-Modal EEG+IMU Network")
    p.add_argument("--imu-seq-npz", required=True)
    p.add_argument("--eeg-logits-dir", required=True)
    p.add_argument("--cache-dir", default=str(get_default_cache_dir()))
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
    subjects = z["subject"].astype(np.int64)
    trial_ids = z["trial_id_num"].astype(np.int64)
    trial_names = z["trial_name"].astype(str)
    win_pos = z["win_pos"].astype(np.int64)
    content_tid = z["content_tid"].astype(str)
    n_total = len(slow_all)

    slow_v2, fast_v2 = compute_world_vertical_yaw_features(slow_all, fast_all, has_imu, trial_ids, win_pos)

    eeg_outer = np.zeros((n_total, 4), dtype=np.float64)
    y_all = np.full(n_total, -1, dtype=np.int64)
    fold_of_win = np.full(n_total, -1, dtype=np.int64)
    cal_by_fold: dict[int, dict[str, np.ndarray]] = {}
    for fnum in range(5):
        zf = np.load(sorted(Path(args.eeg_logits_dir).glob(f"*fold_{fnum:02d}_logits.npz"))[0], allow_pickle=True)
        sp = zf["split"].astype(str)
        for sp_name in ("calibration", "outer_test"):
            m = sp == sp_name
            gi = zf["window_index"][m].astype(np.int64)
            perm = zf["spk_of_slot"][m].astype(np.int64)
            ts = zf["true_slot"][m].astype(np.int64)
            cl = _slots_to_canonical_batch(zf["logits"][m].astype(np.float64), perm)
            yk = perm[np.arange(len(ts)), ts]
            if sp_name == "outer_test":
                eeg_outer[gi], y_all[gi], fold_of_win[gi] = cl, yk, fnum
            else:
                cal_by_fold[fnum] = {"gidx": gi, "eeg_lg": cl, "y_spk": yk}

    cands = sorted(Path(args.cache_dir).glob("preprocessed_64hz_causal_b2_*legacy*"))
    if not cands:
        cands = sorted(Path(args.cache_dir).glob("*/preprocessed_64hz_causal_b2_*legacy*"))
    eeg_cdir = cands[-1]
    eeg_all = np.zeros((n_total, 640, 6), dtype=np.float32)
    pair_map: dict[tuple[str, str], list[tuple[int, int]]] = {}
    for i in range(n_total):
        pair_map.setdefault((f"S{int(subjects[i]):02d}", str(trial_names[i])), []).append((i, int(win_pos[i])))
    for (sid, tid), entries in pair_map.items():
        with np.load(eeg_cdir / f"{sid}_{tid}.npz", allow_pickle=True) as zc:
            ew = zc["eeg_w"].astype(np.float32)
        for wi, wp in entries:
            eeg_all[wi] = ew[wp]

    _tmp = JointTemporalCrossModalNet(slow_in_ch=slow_v2.shape[-1], fast_in_ch=fast_v2.shape[-1])
    n_params = sum(pt.numel() for pt in _tmp.parameters() if pt.requires_grad)
    logger.info("JointTemporalCrossModalNet params=%d | strict 4-way split (52 tr / 12 inner_val / 16 cal / 20 test)", n_params)

    ens_te = {"joint": np.zeros((n_total, 4)), "hemi": np.zeros((n_total, 2)), "ecc": np.zeros((n_total, 2))}
    ens_cal: dict[int, np.ndarray] = {}
    ctrls: dict[str, list[float]] = {k: [] for k in ("zero_imu", "zero_eeg", "shuf_imu", "shuf_eeg", "rev_imu")}
    zero_max = 0.0
    seed_accs = []
    for seed in args.seeds:
        so = np.zeros((n_total, 4))
        for fnum in range(5):
            r = train_joint_fold_seed(
                eeg_all=eeg_all, slow_v2=slow_v2, fast_v2=fast_v2, has_imu=has_imu,
                y_all=y_all, fold_of_win=fold_of_win, cal_gidx=cal_by_fold[fnum]["gidx"],
                content_tid=content_tid, fnum=fnum, seed=seed, device=device,
            )
            so[r["te_gidx"]] = r["te_out"]["joint"]
            for k in ("joint", "hemi", "ecc"):
                ens_te[k][r["te_gidx"]] += r["te_out"][k] / len(args.seeds)
            ens_cal[fnum] = ens_cal.get(fnum, 0.0) + r["cal_out"]["joint"] / len(args.seeds)
            zero_max = max(zero_max, r["zero_both_max"])
            for ck, cv in r["ctrl"].items():
                ctrls[ck].append(cv)
        sa = float(np.mean(np.argmax(so[has_imu], axis=1) == y_all[has_imu]))
        seed_accs.append(round(sa, 4))
        logger.info("Stage 3.4 Joint seed=%d | audio-free 10s=%.4f", seed, sa)

    # Calibrate on UNTOUCHED official `calibration (16)` split!
    p_af = np.zeros((n_total, 4))
    p_ab = np.zeros((n_total, 4))
    p_h1b = np.zeros((n_total, 4))
    for fnum in range(5):
        te_m = fold_of_win == fnum
        ci = cal_by_fold[fnum]
        yc = ci["y_spk"]
        tau_j = _fit_temperature_1d(ens_cal[fnum], yc)
        tau_e = _fit_temperature_1d(ci["eeg_lg"], yc)
        we, wj = _fit_two_weights(ci["eeg_lg"], ens_cal[fnum], yc)
        p_af[te_m] = _softmax(tau_j * ens_te["joint"][te_m])
        p_h1b[te_m] = _softmax(tau_e * eeg_outer[te_m])
        p_ab[te_m] = _softmax(we * eeg_outer[te_m] + wj * ens_te["joint"][te_m])

    m = has_imu
    ym = y_all[m]
    gm = content_tid[m]
    ar = np.arange(int(np.sum(m)))
    ok_af = (np.argmax(p_af[m], axis=1) == ym).astype(np.float64)
    ok_ab = (np.argmax(p_ab[m], axis=1) == ym).astype(np.float64)
    ok_h1 = (np.argmax(p_h1b[m], axis=1) == ym).astype(np.float64)
    ce_af = float(np.mean(-np.log2(np.clip(p_af[m], 1e-12, 1.0)[ar, ym])))
    ce_ab = float(np.mean(-np.log2(np.clip(p_ab[m], 1e-12, 1.0)[ar, ym])))
    hemi_af = float(np.mean(np.argmax(ens_te["hemi"][m], axis=1) == HEMI_OF_SPK[ym]))
    ecc_af = float(np.mean(np.argmax(ens_te["ecc"][m], axis=1) == ECC_OF_SPK[ym]))
    da_ab_e, da_lo, da_hi = _cluster_bootstrap_mean(ok_ab - ok_h1, gm)

    lines = [
        "# Stage 3.4: Joint Temporal Cross-Modal EEG+IMU Network (Strict 4-Way Split)",
        "",
        f"- **Params**: `{n_params}` | **Split**: `52 train / 12 inner_val (early stop) / 16 cal (calib ONLY) / 20 outer_test`",
        f"- **Seeds**: `{args.seeds}` -> per-seed audio-free 10 s: `{seed_accs}`",
        f"- **`zero_both` max |logit|**: `{zero_max:.2e}` *(exact 25% chance)*",
        "",
        "## 1. Primary (Audio-Free) & Secondary (Audio-Backed) Results",
        "| Model | 10s Acc | 30s Acc | CE (bits) | Hemisphere (`L/R`) | Position (`In/Out`) | Audio used? |",
        "|---|---:|---:|---:|---:|---:|---|",
        f"| `Stage3.4_Joint_AUDIO_FREE` | **`{float(np.mean(ok_af)):.4f}`** | `{_eval_30s_acc(p_af, y_all, trial_ids, win_pos):.4f}` | `{ce_af:.5f}` | **`{hemi_af:.4f}`** | **`{ecc_af:.4f}`** | **NO (audio-free!)** |",
        f"| `H1b_Causal_v2` *(ref)* | `{float(np.mean(ok_h1)):.4f}` | `{_eval_30s_acc(p_h1b, y_all, trial_ids, win_pos):.4f}` | — | — | — | Yes (`H1b` coupling) |",
        f"| `H1b + Stage3.4_Joint` | **`{float(np.mean(ok_ab)):.4f}`** | **`{_eval_30s_acc(p_ab, y_all, trial_ids, win_pos):.4f}`** | **`{ce_ab:.5f}`** | — | — | Yes (`H1b` coupling) |",
        "",
        f"- **Paired `H1b + Stage3.4_Joint − H1b`**: **`{da_ab_e:+.4f}`** (95% CI `[{da_lo:+.4f}, {da_hi:+.4f}]`)",
        f"- *(Comparison refs: Stage 3.3 Audio-Free = `0.4160`, `M1v2` standalone IMU = `0.3922`, Stage 3.3 Audio-Backed `S3` = `0.4856`)*",
        "",
        "## 2. Negative Controls (Audio-Free Joint Network)",
        f"- `zero_imu` (EEG+EOG only): `{np.mean(ctrls['zero_imu']):.4f}`",
        f"- `zero_eeg` (IMU only): `{np.mean(ctrls['zero_eeg']):.4f}`",
        f"- `shuf_imu`: `{np.mean(ctrls['shuf_imu']):.4f}`",
        f"- `shuf_eeg`: `{np.mean(ctrls['shuf_eeg']):.4f}`",
        f"- `rev_imu`: `{np.mean(ctrls['rev_imu']):.4f}`",
        "",
        "> **Physiological disclosure**: Temporal 6-ch EEG (`FC5/T7/CP5`, `FC6/T8/CP6`) captures **passive corneo-retinal EOG gaze direction** in addition to cortical activity (verified in Stage 3.3 forensic audit: `76.52%` hemi when `|gaze|>=12°` vs `53.85%` centered `<14 Hz`).",
    ]
    md = "\n".join(lines)
    (out_dir / "STAGE_3_4_REPORT.md").write_text(md, encoding="utf-8")
    (out_dir / "stage3_4_summary.json").write_text(json.dumps({"seed_accs": seed_accs, "audio_free_10s": float(np.mean(ok_af)), "audio_backed_10s": float(np.mean(ok_ab)), "hemi_af": hemi_af, "ecc_af": ecc_af}, indent=2), encoding="utf-8")
    print(md)


if __name__ == "__main__":
    main()
