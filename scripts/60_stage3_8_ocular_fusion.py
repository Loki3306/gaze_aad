"""Phase F: Incremental Multimodal Contribution & Late Fusion (Stage 3.8).

Evaluates whether causal ocular signals add independent predictive value
beyond the frozen Stage 3.6 EEG + IMU system on the exact locked 52/12/16/20
content-disjoint split.

Compares:
  - M0: Frozen Stage 3.6 EEG + IMU (`probs_stage3_6_full`)
  - M1: Ocular-only (causal ocular model from Phase C)
  - M2: EEG (H1b) + Ocular
  - M3: IMU-only (M1v2) + Ocular
  - M3b: WarmJoint (EEG + IMU) + Ocular
  - M4: EEG + IMU + Ocular (M0 + M1)

All fusion weights are fit strictly on `calibration_gidx` per fold using
fold-specific calibration logits (zero cross-fold leakage) and evaluated
on `outer_test_gidx`. Frozen Stage 3.6 artifacts are read-only.
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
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


def _fit_late_fusion_weights_cal(
    base_cal_lg: np.ndarray,
    oc_cal_lg: np.ndarray,
    y_cal: np.ndarray,
    cal_has_gaze: np.ndarray,
) -> np.ndarray:
    """Fit non-negative log-linear fusion weights strictly on fold-local `cal` logits."""
    m = np.asarray(cal_has_gaze, dtype=bool)
    if not np.any(m):
        return np.array([1.0, 0.0], dtype=np.float64)

    b_sub = base_cal_lg[m]
    o_sub = oc_cal_lg[m]
    y_sub = y_cal[m]

    def _loss(w: np.ndarray) -> float:
        comb = w[0] * b_sub + w[1] * o_sub
        pr = _softmax(comb)
        p = np.clip(pr[np.arange(len(y_sub)), y_sub], 1e-12, 1.0)
        return float(-np.mean(np.log(p)) + 1e-4 * np.sum(w ** 2))

    w0 = np.array([1.0, 1.0], dtype=np.float64)
    bounds = [(0.0, 5.0), (0.0, 5.0)]
    res = minimize(_loss, w0, method="L-BFGS-B", bounds=bounds)
    return np.asarray(res.x, dtype=np.float64)


def _load_stage3_6_module() -> Any:
    path = REPO_ROOT / "scripts" / "54_stage3_6_confirmatory_audit_and_run.py"
    spec = importlib.util.spec_from_file_location("stage3_6_confirm_mod", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Failed to load Stage 3.6 module from {path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _resolve_b2_trial_dir(b2_cache_dir: Path, sample_sid: str, sample_tid: str) -> Path:
    direct = b2_cache_dir / f"{sample_sid}_{sample_tid}.npz"
    if direct.exists():
        return b2_cache_dir
    sub_name = "preprocessed_64hz_causal_b2_temporal_6ch_fc_cp_good_subset_car_legacy_rolling_30s_w0.5_500ms"
    nested = b2_cache_dir / sub_name
    if (nested / f"{sample_sid}_{sample_tid}.npz").exists():
        return nested
    raise FileNotFoundError(
        f"Could not find B2 trial cache {sample_sid}_{sample_tid}.npz in {b2_cache_dir} or {nested}"
    )


def _load_b2_eeg_aligned(
    b2_cache_dir: Path,
    subjects: np.ndarray,
    content_tid: np.ndarray,
) -> np.ndarray:
    n_total = len(subjects)
    sid0 = f"S{int(subjects[0]):02d}"
    tid0 = str(content_tid[0])
    trial_dir = _resolve_b2_trial_dir(b2_cache_dir, sid0, tid0)
    eeg_all = np.zeros((n_total, 640, 6), dtype=np.float32)
    for i in range(0, n_total, 5):
        sid = f"S{int(subjects[i]):02d}"
        tid = str(content_tid[i])
        p = trial_dir / f"{sid}_{tid}.npz"
        if not p.exists():
            raise FileNotFoundError(f"Missing B2 EEG trial cache: {p}")
        with np.load(p, allow_pickle=False) as z:
            if "sid" in z and str(z["sid"].item()) != sid:
                raise ValueError(f"B2 cache sid mismatch in {p}: {z['sid'].item()} != {sid}")
            if "tid" in z and str(z["tid"].item()) != tid:
                raise ValueError(f"B2 cache tid mismatch in {p}: {z['tid'].item()} != {tid}")
            eeg_all[i:i + 5] = z["eeg_w"].astype(np.float32)
    return eeg_all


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


def _trial_30s_correctness(
    y: np.ndarray,
    probs: np.ndarray,
    trial_ids: np.ndarray,
    content_tid: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    log_p = np.log(np.clip(probs, 1e-12, 1.0))
    uniq_t = np.unique(trial_ids)
    ok = np.zeros(len(uniq_t), dtype=np.float64)
    ctids = np.empty(len(uniq_t), dtype=object)
    for idx_t, t in enumerate(uniq_t):
        mt = trial_ids == t
        pred = int(np.argmax(np.sum(log_p[mt], axis=0)))
        ok[idx_t] = float(pred == int(y[mt][0]))
        ctids[idx_t] = str(content_tid[mt][0])
    return ok, ctids


def run_ocular_fusion(
    stage3_6_oof: dict[str, np.ndarray],
    ocular_oof: dict[str, np.ndarray],
    folds: list[dict[str, Any]],
    out_dir: Path,
    *,
    ocular_key: str = "probs_O6_causal_G1_G5__logreg",
    stage3_6_freeze_dir: Path | None = None,
    b2_cache_dir: Path | None = None,
    manifest: dict[str, Any] | None = None,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    y = np.asarray(stage3_6_oof["y_all"], dtype=np.int64)
    subjects = np.asarray(stage3_6_oof["subjects"], dtype=np.int64)
    trial_ids = np.asarray(stage3_6_oof["trial_ids"], dtype=np.int64)
    content_tid = np.asarray(stage3_6_oof["content_tid"])
    has_gaze = np.asarray(ocular_oof["has_gaze"], dtype=bool)
    n_total = len(y)
    n_folds = len(folds)

    pr_m0 = np.asarray(stage3_6_oof["probs_stage3_6_full"], dtype=np.float64)
    lg_m0_te = np.log(np.clip(pr_m0, 1e-12, 1.0))
    lg_h1b_te = np.asarray(stage3_6_oof["h1b_3seed_logits"], dtype=np.float64)
    lg_wj_te = np.asarray(stage3_6_oof["warmjoint_af_logits"], dtype=np.float64)
    if "m1v2_5seed_logits" in stage3_6_oof:
        lg_m1v2_te = np.asarray(stage3_6_oof["m1v2_5seed_logits"], dtype=np.float64)
    else:
        logger.warning("`m1v2_5seed_logits` missing from stage3_6_oof; using `warmjoint_af_logits` fallback for M3 outer-test.")
        lg_m1v2_te = lg_wj_te

    pr_oc = np.asarray(ocular_oof[ocular_key], dtype=np.float64)
    model_key = ocular_key[len("probs_"):] if ocular_key.startswith("probs_") else ocular_key
    logits_key = f"logits_{model_key}"
    if logits_key in ocular_oof:
        lg_oc_te = np.asarray(ocular_oof[logits_key], dtype=np.float64)
    else:
        lg_oc_te = np.log(np.clip(pr_oc, 1e-12, 1.0))
    # Zero out ocular logits when missing gaze so fusion gracefully falls back to base model
    lg_oc_te_safe = np.where(has_gaze[:, None], lg_oc_te, 0.0)

    # 1. Resolve fold-specific Stage 3.8 ocular calibration logits
    oc_cal: dict[int, np.ndarray] = {}
    has_fold_oc_cal = all(f"cal_logits_{model_key}_f{int(f.get('fold', fi))}" in ocular_oof for fi, f in enumerate(folds))
    if has_fold_oc_cal:
        for fi, f in enumerate(folds):
            fnum = int(f.get("fold", fi))
            cal_idx = np.asarray(f["calibration_gidx"], dtype=np.int64)
            gidx_key = f"cal_gidx_f{fnum}"
            if gidx_key in ocular_oof:
                assert np.array_equal(
                    np.asarray(ocular_oof[gidx_key], dtype=np.int64),
                    cal_idx,
                ), f"Ocular {gidx_key} mismatch against manifest calibration_gidx!"
            raw_cal = np.asarray(ocular_oof[f"cal_logits_{model_key}_f{fnum}"], dtype=np.float64)
            oc_cal[fnum] = np.where(has_gaze[cal_idx, None], raw_cal, 0.0)
        ocular_cal_source = f"fold_specific_cal_logits_{model_key}"
    else:
        logger.warning(
            "Fold-specific `cal_logits_%s_f{k}` not found in ocular_oof; falling back to OOF arrays (only valid in synthetic tests).",
            model_key,
        )
        for fi, f in enumerate(folds):
            fnum = int(f.get("fold", fi))
            cal_idx = np.asarray(f["calibration_gidx"], dtype=np.int64)
            oc_cal[fnum] = lg_oc_te_safe[cal_idx]
        ocular_cal_source = "oof_fallback_missing_cal_logits"

    # 2. Resolve fold-specific Stage 3.6 calibration logits from worker NPZs (+ optional RichEEG96 via --b2-cache-dir)
    h1b_cal: dict[int, np.ndarray] = {}
    i_cal_spk: dict[int, np.ndarray] = {}
    j_cal_joint: dict[int, np.ndarray] = {}
    m4_cal: dict[int, np.ndarray] = {}
    s36_cal_source = "oof_fallback_no_freeze_dir"
    m4_cal_source = "oof_fallback_no_freeze_dir"
    m0_parity_max_diff: float | None = None

    summary_p = (stage3_6_freeze_dir / "stage3_6_confirmatory_summary.json") if stage3_6_freeze_dir is not None else None
    workers_ok = False
    if stage3_6_freeze_dir is not None and summary_p is not None and summary_p.exists():
        s36_summary = json.loads(summary_p.read_text(encoding="utf-8"))
        h1b_seeds = [int(s) for s in s36_summary.get("h1b_seeds", [42, 100, 2026])]
        joint_seeds = [int(s) for s in s36_summary.get("joint_seeds", [42, 100, 2026, 7, 123])]
        fold_fusion_weights = s36_summary.get("fold_fusion_weights", {})
        h1b_files = [stage3_6_freeze_dir / f"worker_h1b_s{hs}.npz" for hs in h1b_seeds]
        joint_files = [stage3_6_freeze_dir / f"worker_joint_s{js}.npz" for js in joint_seeds]
        workers_ok = all(p.exists() for p in h1b_files + joint_files)

        if workers_ok:
            nh = float(len(h1b_seeds))
            nj = float(len(joint_seeds))
            h1b_cal = {int(f.get("fold", fi)): np.zeros((len(f["calibration_gidx"]), 4), dtype=np.float64) for fi, f in enumerate(folds)}
            e_cal = {
                int(f.get("fold", fi)): {k: np.zeros((len(f["calibration_gidx"]), 4 if k == "spk" else 2), dtype=np.float64) for k in ("spk", "hemi", "ecc")}
                for fi, f in enumerate(folds)
            }
            i_cal = {
                int(f.get("fold", fi)): {k: np.zeros((len(f["calibration_gidx"]), 4 if k == "spk" else 2), dtype=np.float64) for k in ("spk", "hemi", "ecc")}
                for fi, f in enumerate(folds)
            }
            j_cal = {
                int(f.get("fold", fi)): {k: np.zeros((len(f["calibration_gidx"]), 4 if k == "joint" else 2), dtype=np.float64) for k in ("joint", "hemi", "ecc")}
                for fi, f in enumerate(folds)
            }

            h1b_te_workers = np.zeros((n_total, 4), dtype=np.float64)
            e_te_workers = {k: np.zeros((n_total, 4 if k == "spk" else 2), dtype=np.float64) for k in ("spk", "hemi", "ecc")}
            i_te_workers = {k: np.zeros((n_total, 4 if k == "spk" else 2), dtype=np.float64) for k in ("spk", "hemi", "ecc")}
            j_te_workers = {k: np.zeros((n_total, 4 if k == "joint" else 2), dtype=np.float64) for k in ("joint", "hemi", "ecc")}

            for p_h in h1b_files:
                with np.load(p_h, allow_pickle=True) as zh:
                    h1b_te_workers += zh["te_real"].astype(np.float64) / nh
                    for fi, f in enumerate(folds):
                        fnum = int(f.get("fold", fi))
                        cal_idx = np.asarray(f["calibration_gidx"], dtype=np.int64)
                        assert np.array_equal(zh[f"cal_gidx_f{fnum}"].astype(np.int64), cal_idx), (
                            f"Stage 3.6 {p_h.name} cal_gidx_f{fnum} mismatch!"
                        )
                        h1b_cal[fnum] += zh[f"cal_real_f{fnum}"].astype(np.float64) / nh

            for p_j in joint_files:
                with np.load(p_j, allow_pickle=True) as zj:
                    for k in ("spk", "hemi", "ecc"):
                        e_te_workers[k] += zj[f"e_te_real_{k}"].astype(np.float64) / nj
                        i_te_workers[k] += zj[f"i_te_real_{k}"].astype(np.float64) / nj
                    for k in ("joint", "hemi", "ecc"):
                        j_te_workers[k] += zj[f"j_te_real_{k}"].astype(np.float64) / nj
                    for fi, f in enumerate(folds):
                        fnum = int(f.get("fold", fi))
                        for k in ("spk", "hemi", "ecc"):
                            e_cal[fnum][k] += zj[f"e_cal_f{fnum}_{k}"].astype(np.float64) / nj
                            i_cal[fnum][k] += zj[f"i_cal_f{fnum}_{k}"].astype(np.float64) / nj
                        for k in ("joint", "hemi", "ecc"):
                            j_cal[fnum][k] += zj[f"j_cal_f{fnum}_{k}"].astype(np.float64) / nj

            for fi, f in enumerate(folds):
                fnum = int(f.get("fold", fi))
                i_cal_spk[fnum] = i_cal[fnum]["spk"]
                j_cal_joint[fnum] = j_cal[fnum]["joint"]
            s36_cal_source = "worker_npz_fold_specific_cal"

            if b2_cache_dir is not None:
                logger.info("Reconstructing exact 5-stream Stage 3.6 M0 cal logits via RichEEG96 (--b2-cache-dir=%s)...", b2_cache_dir)
                s54 = _load_stage3_6_module()
                eeg_all = _load_b2_eeg_aligned(b2_cache_dir, subjects, content_tid)
                full_manifest = manifest if manifest is not None else {"folds": folds}
                r_res = s54.fit_eval_richeeg96_split_locked(eeg_all, y, full_manifest)
                r_cal = r_res["cal"]
                r_te = r_res["te"]["real"]

                p_m0_reconstructed = np.zeros((n_total, 4), dtype=np.float64)
                for fi, f in enumerate(folds):
                    fnum = int(f.get("fold", fi))
                    fp = fold_fusion_weights[str(fnum)]
                    wh_ab = np.asarray(fp["wh_ab"], dtype=np.float64)
                    we_ab = np.asarray(fp["we_ab"], dtype=np.float64)
                    w4_ab = np.asarray(fp["w4_ab"], dtype=np.float64)

                    # Cal 5-stream M0 logits
                    ch_af = [x[fnum]["hemi"][:, 1] - x[fnum]["hemi"][:, 0] for x in (j_cal, e_cal, i_cal, r_cal)]
                    ce_af = [x[fnum]["ecc"][:, 1] - x[fnum]["ecc"][:, 0] for x in (j_cal, e_cal, i_cal, r_cal)]
                    hdc, edc = s54._marg(h1b_cal[fnum])
                    ch_ab, ce_ab = [hdc] + ch_af, [edc] + ce_af
                    f4c_ab = s54._fac4(sum(wh_ab[k] * ch_ab[k] for k in range(5)), sum(we_ab[k] * ce_ab[k] for k in range(5)))
                    c4_ab = [h1b_cal[fnum], j_cal[fnum]["joint"], e_cal[fnum]["spk"], i_cal[fnum]["spk"], r_cal[fnum]["spk"], f4c_ab]
                    m4_cal[fnum] = sum(w4_ab[k] * c4_ab[k] for k in range(6))

                    # Outer-test parity verification against probs_stage3_6_full
                    te_idx = np.asarray(f["outer_test_gidx"], dtype=np.int64)
                    ht = h1b_te_workers[te_idx]
                    jt = j_te_workers["joint"][te_idx]
                    th_af = [x["hemi"][te_idx, 1] - x["hemi"][te_idx, 0] for x in (j_te_workers, e_te_workers, i_te_workers, r_te)]
                    te_af = [x["ecc"][te_idx, 1] - x["ecc"][te_idx, 0] for x in (j_te_workers, e_te_workers, i_te_workers, r_te)]
                    hdt, edt = s54._marg(ht)
                    th_ab, te_ab = [hdt] + th_af, [edt] + te_af
                    f4t_ab = s54._fac4(sum(wh_ab[k] * th_ab[k] for k in range(5)), sum(we_ab[k] * te_ab[k] for k in range(5)))
                    t4_ab = [ht, jt, e_te_workers["spk"][te_idx], i_te_workers["spk"][te_idx], r_te["spk"][te_idx], f4t_ab]
                    p_m0_reconstructed[te_idx] = _softmax(sum(w4_ab[k] * t4_ab[k] for k in range(6)))

                m0_parity_max_diff = float(np.max(np.abs(p_m0_reconstructed - pr_m0)))
                assert m0_parity_max_diff < 1e-5, (
                    f"Exact 5-stream M0 outer-test parity check failed: max_diff={m0_parity_max_diff:.3e} >= 1e-5"
                )
                logger.info("M0 exact 5-stream outer-test parity verified (max |diff| = %.2e < 1e-5).", m0_parity_max_diff)
                m4_cal_source = "exact_5stream_stage3_6_full_cal"
            else:
                logger.info("--b2-cache-dir omitted; using H1b_plus_WarmJoint (w_h1b_wj) worker cal logits for M4 calibration.")
                for fi, f in enumerate(folds):
                    fnum = int(f.get("fold", fi))
                    fp = fold_fusion_weights[str(fnum)]
                    w_hw = np.asarray(fp["w_h1b_wj"], dtype=np.float64)
                    m4_cal[fnum] = w_hw[0] * h1b_cal[fnum] + w_hw[1] * j_cal[fnum]["joint"]
                m4_cal_source = "h1b_plus_warmjoint_cal_no_b2_cache"

    if not workers_ok:
        logger.warning(
            "Stage 3.6 worker NPZs unavailable (freeze_dir=%s); falling back to OOF arrays for calibration (valid only in synthetic smoke).",
            stage3_6_freeze_dir,
        )
        for fi, f in enumerate(folds):
            fnum = int(f.get("fold", fi))
            cal_idx = np.asarray(f["calibration_gidx"], dtype=np.int64)
            h1b_cal[fnum] = lg_h1b_te[cal_idx]
            i_cal_spk[fnum] = lg_m1v2_te[cal_idx]
            j_cal_joint[fnum] = lg_wj_te[cal_idx]
            m4_cal[fnum] = lg_m0_te[cal_idx]

    def _fuse_model(base_cal_by_fold: dict[int, np.ndarray], base_te: np.ndarray) -> tuple[np.ndarray, list[list[float]]]:
        out_p = np.zeros((n_total, 4), dtype=np.float64)
        ws: list[list[float]] = []
        for fi, f in enumerate(folds):
            fnum = int(f.get("fold", fi))
            cal_idx = np.asarray(f["calibration_gidx"], dtype=np.int64)
            te_idx = np.asarray(f["outer_test_gidx"], dtype=np.int64)
            w = _fit_late_fusion_weights_cal(
                base_cal_by_fold[fnum],
                oc_cal[fnum],
                y[cal_idx],
                has_gaze[cal_idx],
            )
            ws.append([round(float(x), 4) for x in w])
            comb = w[0] * base_te[te_idx] + w[1] * lg_oc_te_safe[te_idx]
            out_p[te_idx] = _softmax(comb)
        return out_p, ws

    pr_m2, w_m2 = _fuse_model(h1b_cal, lg_h1b_te)
    pr_m3, w_m3 = _fuse_model(i_cal_spk, lg_m1v2_te)
    pr_m3b, w_m3b = _fuse_model(j_cal_joint, lg_wj_te)
    pr_m4, w_m4 = _fuse_model(m4_cal, lg_m0_te)

    metrics = [
        _eval_probs("M0_stage3_6_eeg_imu", y, pr_m0, trial_ids, has_gaze),
        _eval_probs("M1_ocular_only", y, pr_oc, trial_ids, has_gaze),
        _eval_probs("M2_eeg_plus_ocular", y, pr_m2, trial_ids, has_gaze),
        _eval_probs("M3_imu_only_plus_ocular", y, pr_m3, trial_ids, has_gaze),
        _eval_probs("M3b_warmjoint_plus_ocular", y, pr_m3b, trial_ids, has_gaze),
        _eval_probs("M4_eeg_imu_plus_ocular", y, pr_m4, trial_ids, has_gaze),
    ]

    c_m0 = (np.argmax(pr_m0, axis=1) == y).astype(np.float64)
    c_m1 = (np.argmax(pr_oc, axis=1) == y).astype(np.float64)
    c_m4 = (np.argmax(pr_m4, axis=1) == y).astype(np.float64)

    m_v = has_gaze
    d_c, lo_c, hi_c = _cluster_bootstrap_delta_ci(c_m4, c_m0, content_tid)
    d_s, lo_s, hi_s = _cluster_bootstrap_delta_ci(c_m4, c_m0, subjects)
    p_mcnemar = _mcnemar_exact_or_approx_p(c_m4, c_m0)

    if np.any(m_v):
        d_cv, lo_cv, hi_cv = _cluster_bootstrap_delta_ci(c_m4[m_v], c_m0[m_v], content_tid[m_v])
        d_sv, lo_sv, hi_sv = _cluster_bootstrap_delta_ci(c_m4[m_v], c_m0[m_v], subjects[m_v])
        p_mcnemar_vg = _mcnemar_exact_or_approx_p(c_m4[m_v], c_m0[m_v])
    else:
        d_cv = lo_cv = hi_cv = d_sv = lo_sv = hi_sv = 0.0
        p_mcnemar_vg = 1.0

    ok30_m0, ctid30 = _trial_30s_correctness(y, pr_m0, trial_ids, content_tid)
    ok30_m4, _ = _trial_30s_correctness(y, pr_m4, trial_ids, content_tid)
    d_30, lo_30, hi_30 = _cluster_bootstrap_delta_ci(ok30_m4, ok30_m0, ctid30)
    p_mcnemar_30s = _mcnemar_exact_or_approx_p(ok30_m4, ok30_m0)

    # Disagreement analysis on valid gaze windows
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
        "calibration_provenance": {
            "ocular_cal_source": ocular_cal_source,
            "stage3_6_cal_source": s36_cal_source,
            "m4_cal_source": m4_cal_source,
            "m0_outer_test_parity_max_diff": m0_parity_max_diff,
            "n_folds": n_folds,
        },
        "m3_note": (
            "M3_imu_only_plus_ocular fuses pure IMU (`m1v2_5seed_logits` / `i_cal`); "
            "M3b_warmjoint_plus_ocular fuses EEG+IMU (`warmjoint_af_logits` / `j_cal`)."
        ),
        "metrics": metrics,
        "paired_delta_M4_minus_M0": {
            "delta_acc_all": d_c,
            "ci95_content": [lo_c, hi_c],
            "ci95_subject": [lo_s, hi_s],
            "mcnemar_p_value": p_mcnemar,
            "delta_acc_valid_gaze": d_cv,
            "ci95_content_valid_gaze": [lo_cv, hi_cv],
            "ci95_subject_valid_gaze": [lo_sv, hi_sv],
            "mcnemar_p_value_valid_gaze": p_mcnemar_vg,
            "delta_acc_30s_all": d_30,
            "ci95_content_30s": [lo_30, hi_30],
            "mcnemar_p_value_30s_trial": p_mcnemar_30s,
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
            "M3_imu_only_plus_ocular": w_m3,
            "M3b_warmjoint_plus_ocular": w_m3b,
            "M4_eeg_imu_plus_ocular": w_m4,
        },
    }
    (out_dir / "stage3_8_fusion_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    logger.info(
        "Fusion complete: M0=%.4f, M1=%.4f, M4=%.4f (delta=%+.4f, 30s_p=%.4g)",
        metrics[0]["acc_10s_all"],
        metrics[1]["acc_10s_all"],
        metrics[-1]["acc_10s_all"],
        d_c,
        p_mcnemar_30s,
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
        "m1v2_5seed_logits": lg_m0 * 0.4,
        "warmjoint_af_logits": lg_m0 * 0.5,
    }
    oc: dict[str, np.ndarray] = {
        "has_gaze": has_gaze,
        "logits_O6_causal_G1_G5__logreg": lg_oc,
        "probs_O6_causal_G1_G5__logreg": pr_oc,
    }
    for f in folds:
        k = int(f["fold"])
        cal_idx = np.asarray(f["calibration_gidx"], dtype=np.int64)
        oc[f"cal_gidx_f{k}"] = cal_idx
        oc[f"cal_logits_O6_causal_G1_G5__logreg_f{k}"] = lg_oc[cal_idx]
    return s36, oc, folds


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 3.8 Multimodal Ocular Fusion")
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "outputs" / "stage3_8_fusion")
    parser.add_argument("--stage3-6-oof", type=Path, default=None)
    parser.add_argument("--stage3-6-freeze-dir", type=Path, default=None)
    parser.add_argument("--b2-cache-dir", type=Path, default=None)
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

    freeze_dir = args.stage3_6_freeze_dir if args.stage3_6_freeze_dir is not None else args.stage3_6_oof.parent
    with np.load(args.stage3_6_oof, allow_pickle=False) as z36:
        s36 = {k: z36[k] for k in z36.files}
    with np.load(args.ocular_oof, allow_pickle=False) as zoc:
        oc = {k: zoc[k] for k in zoc.files}
    manifest = json.loads(args.split_manifest.read_text(encoding="utf-8"))
    run_ocular_fusion(
        s36,
        oc,
        manifest["folds"],
        args.out_dir,
        ocular_key=args.ocular_key,
        stage3_6_freeze_dir=freeze_dir,
        b2_cache_dir=args.b2_cache_dir,
        manifest=manifest,
    )


if __name__ == "__main__":
    main()
