"""Stage 3.3 Forensic Anti-Cheating Audit: Is `BilateralSpatialEEGNet` / `RichEEG96` genuine cortical AAD or EMG/EOG/pose?

Tests FOUR decisive hypotheses on the exact 5 content-disjoint folds (`64 / 16 / 20`):
  1. Negative controls (`zero_eeg`, `shuffled_eeg`, `time_rev_eeg`, `same_subj_diff_label_donor`,
     `same_subj_same_label_donor`).
  2. Strict EMG / high-beta removal: causal 4th-order Butterworth low-pass at `14.0 Hz`
     (strips all `14-30 Hz` high-beta/EMG content) on `BilateralSpatialEEGNet` and `RichEEG_LF`.
  3. Head-still (`stationary_frac >= 0.95`) & eye-centered (`|gaze_az| < 8 deg`) stratification,
     side-by-side with genuine `H1b-Causal v2` as the true cortical reference.
  4. Within-trial window consistency (mean pairwise correlation of predicted P(Right) across
     `pos 0..4` inside each 30 s trial) comparing `H1b-Causal v2` vs `BiEEG` vs `RichEEG96`.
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
from scipy.signal import butter, sosfilt, sosfilt_zi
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
from src.data.imu_sequence_builder import TARGET_FS  # noqa: E402
from src.models.eeg_spatial_net import BilateralSpatialEEGNet, LEFT_CH_IDX, RIGHT_CH_IDX  # noqa: E402
from src.preprocessing.imu_preprocessing import IMU_FEATURE_NAMES  # noqa: E402

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("forensic_stage3_3")

HEMI_OF_SPK = np.array([0, 0, 1, 1], dtype=np.int64)
ECC_OF_SPK = np.array([1, 0, 0, 1], dtype=np.int64)


def causal_lowpass_eeg(eeg_w: np.ndarray, cutoff_hz: float = 14.0, fs_hz: float = TARGET_FS, order: int = 4) -> np.ndarray:
    """Apply strictly causal Butterworth low-pass per window along time axis 1."""
    sos = butter(int(order), float(cutoff_hz) / (0.5 * float(fs_hz)), btype="low", output="sos")
    zi_base = sosfilt_zi(sos)  # (S, 2)
    out = np.empty_like(eeg_w, dtype=np.float32)
    for i in range(eeg_w.shape[0]):
        xi = eeg_w[i].astype(np.float64)
        zi = zi_base[:, :, None] * xi[0:1, :]
        yi, _ = sosfilt(sos, xi, axis=0, zi=zi)
        out[i] = yi.astype(np.float32)
    return out


def compute_lf_alpha_theta_features(eeg_w: np.ndarray, fs_hz: float = TARGET_FS) -> np.ndarray:
    """Compute strictly `< 14 Hz` (theta 4-8 + alpha 8-12) power & asymmetry features `(N, 20)`."""
    x = np.asarray(eeg_w, dtype=np.float64)
    n_w, n_t, _ = x.shape
    freqs = np.fft.rfftfreq(n_t, d=1.0 / float(fs_hz))
    m_tot = (freqs >= 1.0) & (freqs <= 14.0)
    win = np.hanning(n_t)[None, :, None]
    xw = (x - np.mean(x, axis=1, keepdims=True)) * win
    psd = np.abs(np.fft.rfft(xw, axis=1)) ** 2
    p_tot = np.maximum(np.sum(psd[:, m_tot, :], axis=1), 1e-12)
    eps = 1e-12
    blocks = []
    for f0, f1 in ((4.0, 8.0), (8.0, 12.0)):
        mb = (freqs >= f0) & (freqs < f1)
        pb = np.sum(psd[:, mb, :], axis=1)
        pr = np.log(np.maximum(pb / p_tot, eps))
        pa = np.column_stack([
            (pb[:, li] - pb[:, ri]) / (pb[:, li] + pb[:, ri] + eps)
            for li, ri in zip(LEFT_CH_IDX, RIGHT_CH_IDX)
        ])
        lm = np.mean(pb[:, list(LEFT_CH_IDX)], axis=1)
        rm = np.mean(pb[:, list(RIGHT_CH_IDX)], axis=1)
        ha = ((lm - rm) / (lm + rm + eps))[:, None]
        blocks.append(np.column_stack([pr, pa, ha]))
    return np.column_stack(blocks).astype(np.float32)


def _softmax(x: np.ndarray) -> np.ndarray:
    z = x - np.max(x, axis=-1, keepdims=True)
    ez = np.exp(z)
    return ez / np.sum(ez, axis=-1, keepdims=True)


def _slots_to_canonical_batch(slot_logits: np.ndarray, spk_of_slot: np.ndarray) -> np.ndarray:
    canon = np.empty_like(slot_logits, dtype=np.float64)
    canon[np.arange(slot_logits.shape[0])[:, None], spk_of_slot] = slot_logits
    return canon


def _within_trial_p_right_corr(p_right: np.ndarray, trial_ids: np.ndarray, win_pos: np.ndarray) -> float:
    order = np.lexsort((win_pos, trial_ids))
    n_tr = len(order) // 5
    mat = p_right[order].reshape(n_tr, 5)
    corrs = []
    for i in range(5):
        for j in range(i + 1, 5):
            if np.std(mat[:, i]) > 1e-8 and np.std(mat[:, j]) > 1e-8:
                corrs.append(float(np.corrcoef(mat[:, i], mat[:, j])[0, 1]))
    return float(np.mean(corrs)) if corrs else 0.0


def _make_donor_indices(indices: np.ndarray, subjects: np.ndarray, y: np.ndarray, trial_ids: np.ndarray, win_pos: np.ndarray, same_label: bool, seed: int) -> np.ndarray:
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
def _pred_bieeg(net: BilateralSpatialEEGNet, x: np.ndarray, device: torch.device, bs: int = 256) -> dict[str, np.ndarray]:
    net.eval()
    n = len(x)
    spk = np.zeros((n, 4), dtype=np.float64)
    hemi = np.zeros((n, 2), dtype=np.float64)
    for i0 in range(0, n, bs):
        i1 = min(i0 + bs, n)
        o = net(torch.from_numpy(x[i0:i1]).to(device, non_blocking=True))
        spk[i0:i1] = o["logits_spk"].cpu().numpy()
        hemi[i0:i1] = o["logits_hemi"].cpu().numpy()
    return {"spk": spk, "hemi": hemi}


def _train_eval_bieeg(
    eeg_all: np.ndarray,
    y_all: np.ndarray,
    fold_of_win: np.ndarray,
    cal_by_fold: dict[int, np.ndarray],
    subjects: np.ndarray,
    trial_ids: np.ndarray,
    win_pos: np.ndarray,
    device: torch.device,
    *,
    run_controls: bool = False,
    seed: int = 42,
    epochs: int = 22,
    patience: int = 6,
) -> dict[str, Any]:
    n = len(y_all)
    out_spk = np.zeros((n, 4), dtype=np.float64)
    out_hemi = np.zeros((n, 2), dtype=np.float64)
    ctrl = {"zero_max": 0.0, "shuf_h": [], "shuf_4": [], "rev_h": [], "rev_4": [], "same_h": [], "diff_h": []}

    for fnum in range(5):
        np.random.seed(seed + fnum * 1000)
        torch.manual_seed(seed + fnum * 1000)
        te_m = fold_of_win == fnum
        cal_g = cal_by_fold[fnum]
        cal_m = np.zeros(n, dtype=bool)
        cal_m[cal_g] = True
        itr_idx = np.where((~te_m) & (~cal_m))[0]
        te_idx = np.where(te_m)[0]
        y_tr = y_all[itr_idx]
        dl = DataLoader(
            TensorDataset(
                torch.from_numpy(eeg_all[itr_idx]),
                torch.from_numpy(y_tr.astype(np.int64)),
                torch.from_numpy(HEMI_OF_SPK[y_tr].astype(np.int64)),
                torch.from_numpy(ECC_OF_SPK[y_tr].astype(np.int64)),
            ),
            batch_size=128,
            shuffle=True,
        )
        net = BilateralSpatialEEGNet(hemi_dim=12, dropout=0.30).to(device)
        opt = torch.optim.AdamW(net.parameters(), lr=1.2e-3, weight_decay=3e-2)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=6e-5)
        best_ce, best_st, bad = float("inf"), copy.deepcopy(net.state_dict()), 0
        vy = y_all[cal_g]
        for _ in range(epochs):
            net.train()
            for eb, yb, hmb, ecb in dl:
                eb, yb, hmb, ecb = eb.to(device), yb.to(device), hmb.to(device), ecb.to(device)
                opt.zero_grad(set_to_none=True)
                o = net(eb)
                loss = F.cross_entropy(o["logits_spk"], yb, label_smoothing=0.05) + 0.40 * (
                    0.5 * F.cross_entropy(o["logits_hemi"], hmb) + 0.5 * F.cross_entropy(o["logits_ecc"], ecb)
                )
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                opt.step()
            sched.step()
            vp = np.clip(_softmax(_pred_bieeg(net, eeg_all[cal_g], device)["spk"]), 1e-12, 1.0)
            ce = float(-np.mean(np.log2(vp[np.arange(len(vy)), vy])))
            if ce < best_ce - 1e-5:
                best_ce, best_st, bad = ce, copy.deepcopy(net.state_dict()), 0
            else:
                bad += 1
                if bad >= patience:
                    break
        net.load_state_dict(best_st)
        pte = _pred_bieeg(net, eeg_all[te_idx], device)
        out_spk[te_idx] = pte["spk"]
        out_hemi[te_idx] = pte["hemi"]

        if run_controls:
            pz = _pred_bieeg(net, np.zeros_like(eeg_all[te_idx[:16]]), device)
            ctrl["zero_max"] = max(ctrl["zero_max"], float(np.max(np.abs(pz["spk"]))))
            rng = np.random.default_rng(seed + fnum * 97)
            sh = rng.permutation(len(te_idx))
            ps = _pred_bieeg(net, eeg_all[te_idx[sh]], device)
            pr = _pred_bieeg(net, eeg_all[te_idx, ::-1, :].copy(), device)
            ds = _make_donor_indices(te_idx, subjects, y_all, trial_ids, win_pos, True, seed + 11 + fnum)
            dd = _make_donor_indices(te_idx, subjects, y_all, trial_ids, win_pos, False, seed + 23 + fnum)
            psm = _pred_bieeg(net, eeg_all[ds], device)
            pdd = _pred_bieeg(net, eeg_all[dd], device)
            yt = y_all[te_idx]
            ht = HEMI_OF_SPK[yt]
            ctrl["shuf_h"].append(float(np.mean(np.argmax(ps["hemi"], axis=1) == ht)))
            ctrl["shuf_4"].append(float(np.mean(np.argmax(ps["spk"], axis=1) == yt)))
            ctrl["rev_h"].append(float(np.mean(np.argmax(pr["hemi"], axis=1) == ht)))
            ctrl["rev_4"].append(float(np.mean(np.argmax(pr["spk"], axis=1) == yt)))
            ctrl["same_h"].append(float(np.mean(np.argmax(psm["hemi"], axis=1) == ht)))
            ctrl["diff_h"].append(float(np.mean(np.argmax(pdd["hemi"], axis=1) == ht)))

    return {"spk": out_spk, "hemi": out_hemi, "ctrl": ctrl}


def main() -> None:
    p = argparse.ArgumentParser(description="Stage 3.3 Forensic Anti-Cheating Audit")
    p.add_argument("--eeg-logits-dir", required=True)
    p.add_argument("--imu-stage1-dir", required=True)
    p.add_argument("--stage3-0-dir", default="/kaggle/working/stage3_0_complementarity_audit")
    p.add_argument("--cache-dir", default=str(get_default_cache_dir()))
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--out-dir", required=True)
    args = p.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)

    z_i = np.load(Path(args.imu_stage1_dir) / "imu_stage1_features.npz", allow_pickle=True)
    subjects = z_i["subject"].astype(np.int64)
    trial_ids = z_i["trial_id_num"].astype(np.int64)
    trial_names = z_i["trial_name"].astype(str) if "trial_name" in z_i else z_i["content_tid"].astype(str)
    win_pos = z_i["win_pos"].astype(np.int64)
    stat_frac = z_i["X"][:, IMU_FEATURE_NAMES.index("stationary_frac")].astype(np.float64)
    valid_imu = z_i["valid"].astype(bool)
    n = len(subjects)

    # Optional cached Tobii gaze diagnostic (zero downloads!)
    gaze_p = Path(args.stage3_0_dir) / "stage3_0_gaze_diagnostics.npz"
    has_gaze = gaze_p.exists()
    g_az = np.full(n, np.nan, dtype=np.float64)
    g_vf = np.zeros(n, dtype=np.float64)
    if has_gaze:
        zg = np.load(gaze_p, allow_pickle=True)
        g_az = zg["gaze_az_head_mean_deg"].astype(np.float64)
        g_vf = zg["gaze_valid_frac"].astype(np.float64)

    # Load frozen H1b-Causal v2 outer logits
    h1b_lg = np.zeros((n, 4), dtype=np.float64)
    y_all = np.full(n, -1, dtype=np.int64)
    fold_of_win = np.full(n, -1, dtype=np.int64)
    cal_by_fold: dict[int, np.ndarray] = {}
    for fnum in range(5):
        z = np.load(sorted(Path(args.eeg_logits_dir).glob(f"*fold_{fnum:02d}_logits.npz"))[0], allow_pickle=True)
        sp = z["split"].astype(str)
        m_te = sp == "outer_test"
        g_te = z["window_index"][m_te].astype(np.int64)
        perm = z["spk_of_slot"][m_te].astype(np.int64)
        ts = z["true_slot"][m_te].astype(np.int64)
        h1b_lg[g_te] = _slots_to_canonical_batch(z["logits"][m_te].astype(np.float64), perm)
        y_all[g_te] = perm[np.arange(len(ts)), ts]
        fold_of_win[g_te] = fnum
        cal_by_fold[fnum] = z["window_index"][sp == "calibration"].astype(np.int64)

    # Load cached causal_b2 EEG
    cands = sorted(Path(args.cache_dir).glob("preprocessed_64hz_causal_b2_*legacy*"))
    if not cands:
        cands = sorted(Path(args.cache_dir).glob("*/preprocessed_64hz_causal_b2_*legacy*"))
    eeg_cdir = cands[-1]
    eeg_raw = np.zeros((n, 640, 6), dtype=np.float32)
    pair_map: dict[tuple[str, str], list[tuple[int, int]]] = {}
    for i in range(n):
        pair_map.setdefault((f"S{int(subjects[i]):02d}", str(trial_names[i])), []).append((i, int(win_pos[i])))
    for (sid, tid), entries in pair_map.items():
        with np.load(eeg_cdir / f"{sid}_{tid}.npz", allow_pickle=True) as zc:
            ew = zc["eeg_w"].astype(np.float32)
        for wi, wp in entries:
            eeg_raw[wi] = ew[wp]

    logger.info("Running Test 1: BilateralSpatialEEGNet (raw 0.5-30 Hz) + negative controls...")
    res_raw = _train_eval_bieeg(eeg_raw, y_all, fold_of_win, cal_by_fold, subjects, trial_ids, win_pos, device, run_controls=True)

    logger.info("Running Test 2: BilateralSpatialEEGNet (<14 Hz causal low-pass, EMG/hbeta stripped)...")
    eeg_lf = causal_lowpass_eeg(eeg_raw, cutoff_hz=14.0, fs_hz=TARGET_FS, order=4)
    res_lf = _train_eval_bieeg(eeg_lf, y_all, fold_of_win, cal_by_fold, subjects, trial_ids, win_pos, device, run_controls=False)

    # Linear LF theta+alpha probe (strictly <14 Hz)
    X_lf = compute_lf_alpha_theta_features(eeg_raw, fs_hz=TARGET_FS).astype(np.float64)
    lf_h_ok, lf_4_ok = [], []
    for fnum in range(5):
        te_m = fold_of_win == fnum
        cal_m = np.zeros(n, dtype=bool)
        cal_m[cal_by_fold[fnum]] = True
        itr_m = (~te_m) & (~cal_m)
        sc = StandardScaler().fit(X_lf[itr_m])
        ch = LogisticRegression(C=0.05, max_iter=1000, random_state=42).fit(sc.transform(X_lf[itr_m]), HEMI_OF_SPK[y_all[itr_m]])
        c4 = LogisticRegression(C=0.05, max_iter=1000, random_state=42).fit(sc.transform(X_lf[itr_m]), y_all[itr_m])
        lf_h_ok.extend((ch.predict(sc.transform(X_lf[te_m])) == HEMI_OF_SPK[y_all[te_m]]).tolist())
        lf_4_ok.extend((c4.predict(sc.transform(X_lf[te_m])) == y_all[te_m]).tolist())

    yh = HEMI_OF_SPK[y_all]
    h1b_p = _softmax(h1b_lg)
    h1b_pr = h1b_p[:, 2] + h1b_p[:, 3]
    raw_pr = _softmax(res_raw["hemi"])[:, 1]
    lf_pr = _softmax(res_lf["hemi"])[:, 1]

    # Test 3: Motion & Gaze stratification
    strata: list[tuple[str, np.ndarray]] = [
        ("ALL_WINDOWS", np.ones(n, dtype=bool)),
        ("Active_Head_Moving (stat<0.70)", valid_imu & (stat_frac < 0.70)),
        ("Moderate_Motion (0.70<=stat<0.95)", valid_imu & (stat_frac >= 0.70) & (stat_frac < 0.95)),
        ("Head_STILL (stat>=0.95)", valid_imu & (stat_frac >= 0.95)),
    ]
    if has_gaze:
        g_ok = g_vf >= 0.5
        strata.extend([
            ("Head_STILL & Eye_CENTERED (|gaze|<8°)", valid_imu & (stat_frac >= 0.95) & g_ok & (np.abs(g_az) < 8.0)),
            ("Eye_ECCENTRIC (|gaze|>=12°)", g_ok & (np.abs(g_az) >= 12.0)),
        ])

    lines = [
        "# Stage 3.3 Forensic Anti-Cheating Audit (`BilateralSpatialEEGNet` & Low-Freq EEG)",
        "",
        "## 1. Negative Controls (`BilateralSpatialEEGNet`, raw 0.5–30 Hz)",
        f"- **`zero_eeg` max |logit|**: `{res_raw['ctrl']['zero_max']:.2e}` *(must be 0.0 -> 50% hemi / 25% 4-spk)*",
        f"- **`real_eeg`**: hemi = **`{float(np.mean(np.argmax(res_raw['hemi'], axis=1) == yh)):.4f}`** | 4-spk = **`{float(np.mean(np.argmax(res_raw['spk'], axis=1) == y_all)):.4f}`**",
        f"- **`shuffled_eeg`**: hemi = `{np.mean(res_raw['ctrl']['shuf_h']):.4f}` | 4-spk = `{np.mean(res_raw['ctrl']['shuf_4']):.4f}`",
        f"- **`time_rev_eeg`**: hemi = `{np.mean(res_raw['ctrl']['rev_h']):.4f}` | 4-spk = `{np.mean(res_raw['ctrl']['rev_4']):.4f}`",
        f"- **`same_subj_same_label_donor`**: hemi = **`{np.mean(res_raw['ctrl']['same_h']):.4f}`**",
        f"- **`same_subj_diff_label_donor`**: hemi = **`{np.mean(res_raw['ctrl']['diff_h']):.4f}`**",
        "",
        "## 2. EMG / High-Beta Removal Test (`< 14 Hz` Strictly Causal Low-Pass)",
        "| Model | Frequency Range | Hemi (`L/R`) | 4-spk Acc |",
        "|---|---|---:|---:|",
        f"| `BiEEG` (full) | `0.5–30 Hz` | **`{float(np.mean(np.argmax(res_raw['hemi'], axis=1) == yh)):.4f}`** | **`{float(np.mean(np.argmax(res_raw['spk'], axis=1) == y_all)):.4f}`** |",
        f"| `BiEEG` (`<14 Hz`, no EMG/hbeta) | `0.5–14 Hz` | **`{float(np.mean(np.argmax(res_lf['hemi'], axis=1) == yh)):.4f}`** | **`{float(np.mean(np.argmax(res_lf['spk'], axis=1) == y_all)):.4f}`** |",
        f"| Linear `theta+alpha` probe | `4–12 Hz` | **`{float(np.mean(lf_h_ok)):.4f}`** | **`{float(np.mean(lf_4_ok)):.4f}`** |",
        "",
        "## 3. Head-Still & Eye-Centered Check (EMG / EOG Test!)",
        "| Stratum | `n` | `H1b` Hemi | `BiEEG` (full) Hemi | `BiEEG` (`<14Hz`) Hemi | `H1b` 4-spk | `BiEEG` (full) 4-spk |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for sname, sm in strata:
        if not np.any(sm):
            continue
        lines.append(
            f"| `{sname}` | `{int(np.sum(sm))}` | "
            f"`{float(np.mean((h1b_pr[sm] >= 0.5).astype(int) == yh[sm])):.4f}` | "
            f"**`{float(np.mean(np.argmax(res_raw['hemi'][sm], axis=1) == yh[sm])):.4f}`** | "
            f"**`{float(np.mean(np.argmax(res_lf['hemi'][sm], axis=1) == yh[sm])):.4f}`** | "
            f"`{float(np.mean(np.argmax(h1b_lg[sm], axis=1) == y_all[sm])):.4f}` | "
            f"`{float(np.mean(np.argmax(res_raw['spk'][sm], axis=1) == y_all[sm])):.4f}` |"
        )
    lines.extend([
        "",
        "## 4. Within-Trial P(Right) Consistency (`pos 0..4` Mean Pairwise Pearson r)",
        f"- **`H1b-Causal v2` (true AAD reference)**: `r = {_within_trial_p_right_corr(h1b_pr, trial_ids, win_pos):.4f}`",
        f"- **`BiEEG` (full 0.5–30 Hz)**: `r = {_within_trial_p_right_corr(raw_pr, trial_ids, win_pos):.4f}`",
        f"- **`BiEEG` (`<14 Hz`)**: `r = {_within_trial_p_right_corr(lf_pr, trial_ids, win_pos):.4f}`",
    ])
    md = "\n".join(lines)
    (out_dir / "FORENSIC_STAGE3_3_REPORT.md").write_text(md, encoding="utf-8")
    (out_dir / "forensic_stage3_3_summary.json").write_text(json.dumps({"report": md}, indent=2), encoding="utf-8")
    print(md)


if __name__ == "__main__":
    main()
