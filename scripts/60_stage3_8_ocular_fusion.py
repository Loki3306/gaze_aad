"""Phase F: Incremental Multimodal Contribution & Late Fusion (Stage 3.8).

Evaluates whether causal ocular signals add independent predictive value
beyond the frozen Stage 3.6 EEG + IMU system on the exact locked 52/12/16/20
content-disjoint split.

Compares:
  - M0: Frozen Stage 3.6 EEG + IMU (`probs_stage3_6_full`)
  - M1: Ocular-only (causal ocular model from Phase C)
  - M2: EEG (H1b) + Ocular
  - M3: IMU (WarmJoint) + Ocular
  - M4: EEG + IMU + Ocular (M0 + M1)

All fusion weights are fit strictly on `calibration_gidx` per fold and
evaluated on `outer_test_gidx`. Zero leakage; frozen Stage 3.6 artifacts are
read-only.
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
from pathlib import Path
import sys
from typing import Any

import numpy as np
from scipy.optimize import minimize

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("stage3_8_ocular_fusion")

HEMI_OF_SPK = np.array([0, 0, 1, 1], dtype=np.int64)
ECC_OF_SPK = np.array([1, 0, 0, 1], dtype=np.int64)


def _softmax(logits: np.ndarray) -> np.ndarray:
    z = logits - np.max(logits, axis=1, keepdims=True)
    e = np.exp(z)
    return e / np.sum(e, axis=1, keepdims=True)


def _ce_bits(y: np.ndarray, probs: np.ndarray) -> float:
    p = np.clip(probs[np.arange(len(y)), y], 1e-12, 1.0)
    return float(-np.mean(np.log2(p)))


def _brier(y: np.ndarray, probs: np.ndarray) -> float:
    oh = np.eye(probs.shape[1], dtype=np.float64)[y]
    return float(np.mean(np.sum((probs - oh) ** 2, axis=1)))


def _ece(y: np.ndarray, probs: np.ndarray, n_bins: int = 10) -> float:
    conf = np.max(probs, axis=1)
    corr = (np.argmax(probs, axis=1) == y).astype(np.float64)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = max(len(y), 1)
    for i in range(n_bins):
        m = (conf > bins[i]) & (conf <= bins[i + 1]) if i > 0 else (conf >= bins[i]) & (conf <= bins[i + 1])
        if np.any(m):
            ece += (np.sum(m) / n) * abs(float(np.mean(corr[m])) - float(np.mean(conf[m])))
    return float(ece)


def _fit_late_fusion_weights(
    logits_list: list[np.ndarray],
    y: np.ndarray,
    cal_idx: np.ndarray,
    has_gaze: np.ndarray,
) -> np.ndarray:
    """Fit non-negative log-linear fusion weights strictly on `cal_idx`."""
    m = cal_idx[has_gaze[cal_idx]]
    if len(m) == 0:
        w = np.zeros(len(logits_list), dtype=np.float64)
        w[0] = 1.0
        return w

    sub_logits = [lg[m] for lg in logits_list]
    y_cal = y[m]

    def _loss(w: np.ndarray) -> float:
        comb = np.zeros_like(sub_logits[0])
        for wi, lg in zip(w, sub_logits):
            comb += wi * lg
        pr = _softmax(comb)
        p = np.clip(pr[np.arange(len(y_cal)), y_cal], 1e-12, 1.0)
        return float(-np.mean(np.log(p)) + 1e-4 * np.sum(w ** 2))

    w0 = np.ones(len(logits_list), dtype=np.float64)
    bounds = [(0.0, 5.0)] * len(logits_list)
    res = minimize(_loss, w0, method="L-BFGS-B", bounds=bounds)
    return np.asarray(res.x, dtype=np.float64)


def _cluster_bootstrap_delta_ci(
    correct_a: np.ndarray,
    correct_b: np.ndarray,
    cluster_ids: np.ndarray,
    n_boot: int = 1000,
    seed: int = 42,
) -> tuple[float, float, float]:
    rng = np.random.default_rng(seed)
    uniq = np.unique(cluster_ids)
    groups = [np.where(cluster_ids == c)[0] for c in uniq]
    obs = float(np.mean(correct_a - correct_b))
    deltas = np.zeros(n_boot, dtype=np.float64)
    for b in range(n_boot):
        draw = rng.integers(0, len(groups), size=len(groups))
        idx = np.concatenate([groups[g] for g in draw])
        deltas[b] = float(np.mean(correct_a[idx] - correct_b[idx]))
    lo, hi = np.percentile(deltas, [2.5, 97.5])
    return obs, float(lo), float(hi)


def _mcnemar_exact_or_approx_p(c_a: np.ndarray, c_b: np.ndarray) -> float:
    from scipy.stats import binomtest

    n10 = int(np.sum((c_a == 1) & (c_b == 0)))
    n01 = int(np.sum((c_a == 0) & (c_b == 1)))
    n = n10 + n01
    if n == 0:
        return 1.0
    return float(binomtest(n10, n, p=0.5, alternative="two-sided").pvalue)


def _eval_probs(
    name: str,
    y: np.ndarray,
    probs: np.ndarray,
    trial_ids: np.ndarray,
    has_gaze: np.ndarray,
) -> dict[str, Any]:
    pred = np.argmax(probs, axis=1)
    m = has_gaze
    p_l = probs[:, 0] + probs[:, 1]
    p_r = probs[:, 2] + probs[:, 3]
    p_in = probs[:, 1] + probs[:, 2]
    p_out = probs[:, 0] + probs[:, 3]

    # 30s trial agg
    log_p = np.log(np.clip(probs, 1e-12, 1.0))
    uniq_t = np.unique(trial_ids)
    t_preds, t_ys = [], []
    for t in uniq_t:
        mt = trial_ids == t
        t_preds.append(int(np.argmax(np.sum(log_p[mt], axis=0))))
        t_ys.append(int(y[mt][0]))

    return {
        "model": name,
        "acc_10s_all": float(np.mean(pred == y)),
        "acc_10s_valid_gaze": float(np.mean(pred[m] == y[m])) if np.any(m) else 0.0,
        "acc_30s_all": float(np.mean(np.array(t_preds) == np.array(t_ys))),
        "hemi_acc_all": float(np.mean((p_r > p_l).astype(np.int64) == HEMI_OF_SPK[y])),
        "ecc_acc_all": float(np.mean((p_out > p_in).astype(np.int64) == ECC_OF_SPK[y])),
        "ce_bits": _ce_bits(y, probs),
        "brier": _brier(y, probs),
        "ece": _ece(y, probs),
    }


def run_ocular_fusion(
    stage3_6_oof: dict[str, np.ndarray],
    ocular_oof: dict[str, np.ndarray],
    folds: list[dict[str, Any]],
    out_dir: Path,
    *,
    ocular_key: str = "probs_O6_causal_G1_G5__logreg",
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    y = np.asarray(stage3_6_oof["y_all"], dtype=np.int64)
    subjects = np.asarray(stage3_6_oof["subjects"], dtype=np.int64)
    trial_ids = np.asarray(stage3_6_oof["trial_ids"], dtype=np.int64)
    content_tid = np.asarray(stage3_6_oof["content_tid"])
    has_gaze = np.asarray(ocular_oof["has_gaze"], dtype=bool)

    pr_m0 = np.asarray(stage3_6_oof["probs_stage3_6_full"], dtype=np.float64)
    lg_m0 = np.log(np.clip(pr_m0, 1e-12, 1.0))
    lg_h1b = np.asarray(stage3_6_oof["h1b_3seed_logits"], dtype=np.float64)
    lg_wj = np.asarray(stage3_6_oof["warmjoint_af_logits"], dtype=np.float64)

    pr_oc = np.asarray(ocular_oof[ocular_key], dtype=np.float64)
    lg_oc = np.log(np.clip(pr_oc, 1e-12, 1.0))
    # Zero out ocular logits when missing gaze so fusion gracefully falls back to M0
    lg_oc_safe = np.where(has_gaze[:, None], lg_oc, 0.0)

    def _fuse_model(base_lg: np.ndarray) -> tuple[np.ndarray, list[list[float]]]:
        n = len(y)
        out_p = np.zeros((n, 4), dtype=np.float64)
        ws: list[list[float]] = []
        for f in folds:
            cal_idx = np.asarray(f["calibration_gidx"], dtype=np.int64)
            te_idx = np.asarray(f["outer_test_gidx"], dtype=np.int64)
            w = _fit_late_fusion_weights([base_lg, lg_oc_safe], y, cal_idx, has_gaze)
            ws.append([round(float(x), 4) for x in w])
            comb = w[0] * base_lg[te_idx] + w[1] * lg_oc_safe[te_idx]
            out_p[te_idx] = _softmax(comb)
        return out_p, ws

    pr_m2, w_m2 = _fuse_model(lg_h1b)
    pr_m3, w_m3 = _fuse_model(lg_wj)
    pr_m4, w_m4 = _fuse_model(lg_m0)

    metrics = [
        _eval_probs("M0_stage3_6_eeg_imu", y, pr_m0, trial_ids, has_gaze),
        _eval_probs("M1_ocular_only", y, pr_oc, trial_ids, has_gaze),
        _eval_probs("M2_eeg_plus_ocular", y, pr_m2, trial_ids, has_gaze),
        _eval_probs("M3_imu_plus_ocular", y, pr_m3, trial_ids, has_gaze),
        _eval_probs("M4_eeg_imu_plus_ocular", y, pr_m4, trial_ids, has_gaze),
    ]

    c_m0 = (np.argmax(pr_m0, axis=1) == y).astype(np.float64)
    c_m1 = (np.argmax(pr_oc, axis=1) == y).astype(np.float64)
    c_m4 = (np.argmax(pr_m4, axis=1) == y).astype(np.float64)

    d_c, lo_c, hi_c = _cluster_bootstrap_delta_ci(c_m4, c_m0, content_tid)
    d_s, lo_s, hi_s = _cluster_bootstrap_delta_ci(c_m4, c_m0, subjects)
    p_mcnemar = _mcnemar_exact_or_approx_p(c_m4, c_m0)

    # Disagreement analysis on valid gaze windows
    m_v = has_gaze
    rescued = int(np.sum((c_m0[m_v] == 0) & (c_m1[m_v] == 1)))
    hurt = int(np.sum((c_m0[m_v] == 1) & (c_m1[m_v] == 0)))
    both_right = int(np.sum((c_m0[m_v] == 1) & (c_m1[m_v] == 1)))
    both_wrong = int(np.sum((c_m0[m_v] == 0) & (c_m1[m_v] == 0)))

    # Per-subject fusion table
    subj_rows = []
    for s in sorted(np.unique(subjects)):
        ms = subjects == s
        subj_rows.append({
            "subject_id": f"S{int(s):02d}",
            "acc_M0": float(np.mean(c_m0[ms])),
            "acc_M1_ocular": float(np.mean(c_m1[ms])),
            "acc_M4_fused": float(np.mean(c_m4[ms])),
            "delta_M4_minus_M0": float(np.mean(c_m4[ms] - c_m0[ms])),
        })
    with (out_dir / "stage3_8_fusion_per_subject.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(subj_rows[0].keys()))
        w.writeheader()
        w.writerows(subj_rows)

    summary = {
        "protocol": "Stage3_8_Multimodal_Fusion_52_12_16_20",
        "ocular_key": ocular_key,
        "m3_note": "M3 fuses `warmjoint_af_logits` (Stage 3.6 IMU-bearing EEG+IMU stream) with ocular logits.",
        "metrics": metrics,
        "paired_delta_M4_minus_M0": {
            "delta_acc_all": d_c,
            "ci95_content": [lo_c, hi_c],
            "ci95_subject": [lo_s, hi_s],
            "mcnemar_p_value": p_mcnemar,
        },
        "disagreement_M0_vs_M1_valid_gaze": {
            "n_valid": int(np.sum(m_v)),
            "both_right": both_right,
            "both_wrong": both_wrong,
            "M0_wrong_M1_right_rescued": rescued,
            "M0_right_M1_wrong_hurt": hurt,
        },
        "fold_weights": {
            "M2_eeg_plus_ocular": w_m2,
            "M3_imu_plus_ocular": w_m3,
            "M4_eeg_imu_plus_ocular": w_m4,
        },
    }
    (out_dir / "stage3_8_fusion_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    logger.info(
        "Fusion complete: M0=%.4f, M1=%.4f, M4=%.4f (delta=%+.4f, p=%.4g)",
        metrics[0]["acc_10s_all"],
        metrics[1]["acc_10s_all"],
        metrics[4]["acc_10s_all"],
        d_c,
        p_mcnemar,
    )
    return summary


def _build_synthetic_fusion_inputs(n_subjects: int = 4, n_contents: int = 20, seed: int = 3804) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], list[dict[str, Any]]]:
    rng = np.random.default_rng(seed)
    n_win = n_subjects * n_contents * 5
    y = np.zeros(n_win, dtype=np.int64)
    subjects = np.zeros(n_win, dtype=np.int64)
    trial_ids = np.zeros(n_win, dtype=np.int64)
    content_tid = np.empty(n_win, dtype="<U8")
    has_gaze = np.ones(n_win, dtype=bool)
    lg_m0 = rng.normal(0, 0.5, size=(n_win, 4))
    lg_oc = rng.normal(0, 0.5, size=(n_win, 4))

    idx = 0
    for s in range(1, n_subjects + 1):
        for c in range(n_contents):
            yt = (s + c) % 4
            for _ in range(5):
                y[idx] = yt
                subjects[idx] = s
                trial_ids[idx] = (s - 1) * n_contents + c
                content_tid[idx] = f"eval_{c + 1:03d}"
                lg_m0[idx, yt] += 0.8
                lg_oc[idx, yt] += 0.6
                idx += 1

    pr_m0 = _softmax(lg_m0)
    pr_oc = _softmax(lg_oc)

    all_c = [f"eval_{c + 1:03d}" for c in range(n_contents)]
    folds = []
    fsz = max(1, n_contents // 5)
    for k in range(5):
        te_c = set(all_c[k * fsz:(k + 1) * fsz])
        rem = [x for x in all_c if x not in te_c]
        va_c = set(rem[:fsz])
        cal_c = set(rem[fsz:2 * fsz])
        tr_c = set(rem) - va_c - cal_c
        folds.append({
            "fold": k,
            "train_gidx": np.where(np.isin(content_tid, list(tr_c)))[0].tolist(),
            "inner_val_gidx": np.where(np.isin(content_tid, list(va_c)))[0].tolist(),
            "calibration_gidx": np.where(np.isin(content_tid, list(cal_c)))[0].tolist(),
            "outer_test_gidx": np.where(np.isin(content_tid, list(te_c)))[0].tolist(),
        })

    s36 = {
        "y_all": y,
        "subjects": subjects,
        "trial_ids": trial_ids,
        "content_tid": content_tid,
        "probs_stage3_6_full": pr_m0,
        "h1b_3seed_logits": lg_m0 * 0.6,
        "warmjoint_af_logits": lg_m0 * 0.5,
    }
    oc = {
        "has_gaze": has_gaze,
        "probs_O6_causal_G1_G5__logreg": pr_oc,
    }
    return s36, oc, folds


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 3.8 Multimodal Ocular Fusion")
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "outputs" / "stage3_8_fusion")
    parser.add_argument("--stage3-6-oof", type=Path, default=None)
    parser.add_argument("--ocular-oof", type=Path, default=None)
    parser.add_argument("--split-manifest", type=Path, default=None)
    parser.add_argument("--ocular-key", type=str, default="probs_O6_causal_G1_G5__logreg")
    parser.add_argument("--synthetic-smoke", action="store_true")
    args = parser.parse_args()

    if args.synthetic_smoke:
        s36, oc, folds = _build_synthetic_fusion_inputs()
        run_ocular_fusion(s36, oc, folds, args.out_dir, ocular_key=args.ocular_key)
        return

    if args.stage3_6_oof is None or args.ocular_oof is None or args.split_manifest is None:
        raise ValueError("--stage3-6-oof, --ocular-oof, and --split-manifest are required")

    s36 = dict(np.load(args.stage3_6_oof, allow_pickle=False))
    oc = dict(np.load(args.ocular_oof, allow_pickle=False))
    folds = json.loads(args.split_manifest.read_text(encoding="utf-8"))["folds"]
    run_ocular_fusion(s36, oc, folds, args.out_dir, ocular_key=args.ocular_key)


if __name__ == "__main__":
    main()
