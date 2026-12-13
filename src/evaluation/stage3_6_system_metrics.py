"""Stage 3.6 Raw-Stream Parity Gate, Scientific/Calibration Metrics, 11 Full-Stack Negative Controls,
25-Stage Latency & Real-Time Slack Analysis, Multi-Branch Complexity Accounting, and Benchmark Charts.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
import torch
import torch.nn as nn

from src.deployment.stage3_6_streaming_runtime import (
    ECC_OF_SPK,
    HEMI_OF_SPK,
    RUNTIME_IDENTITY,
    Stage36DecisionEvent,
    Stage36DeploymentBundle,
    apply_stage3_6_factorized_fusion,
)
from src.evaluation.melt_telemetry import (
    STAGE3_6_LATENCY_SPAN_KEYS,
    STAGE3_6_SUMMARY_LATENCY_KEYS,
)
from src.evaluation.resource_monitor import (
    estimate_dsp_ops_per_10s_window,
    estimate_ref_c_h1b_model_macs,
)


class ParityGateFailureError(RuntimeError):
    """Raised when Run 1 (`pilot_parity`) exceeds hard numerical parity tolerances."""


def _pearson_flat(a: np.ndarray, b: np.ndarray) -> float:
    af = np.asarray(a, dtype=np.float64).reshape(-1)
    bf = np.asarray(b, dtype=np.float64).reshape(-1)
    if af.size < 2:
        return 1.0
    sa = float(np.std(af))
    sb = float(np.std(bf))
    if sa < 1e-12 and sb < 1e-12:
        return 1.0
    if sa < 1e-12 or sb < 1e-12:
        return 0.0
    return float(np.corrcoef(af, bf)[0, 1])


def _diff_stats(actual: np.ndarray, ref: np.ndarray, tol: float) -> dict[str, Any]:
    a = np.asarray(actual, dtype=np.float64)
    r = np.asarray(ref, dtype=np.float64)
    diff = np.abs(a - r)
    max_abs = float(np.max(diff)) if diff.size > 0 else 0.0
    mae = float(np.mean(diff)) if diff.size > 0 else 0.0
    pr = _pearson_flat(a, r)
    return {
        "shape": list(a.shape),
        "max_abs_err": round(max_abs, 8),
        "mean_abs_err": round(mae, 8),
        "pearson_r": round(pr, 8),
        "tolerance": tol,
        "passed": bool(max_abs <= tol and np.all(np.isfinite(a))),
    }


def evaluate_raw_stream_parity_gate(
    decisions: Sequence[Stage36DecisionEvent],
    *,
    device_type: str,
    ref_eeg_w: np.ndarray | None = None,
    ref_aud_w_ktm: np.ndarray | None = None,
    ref_mod_eq_ktm: np.ndarray | None = None,
    ref_qmatch_ktm: np.ndarray | None = None,
    ref_imu_sv2: np.ndarray | None = None,
    ref_imu_fv2: np.ndarray | None = None,
    ref_has_imu: np.ndarray | None = None,
    oof_npz: dict[str, np.ndarray] | None = None,
    raise_on_failure: bool = True,
) -> dict[str, Any]:
    """Verify raw-stream pipeline outputs across all 10 Part E checkpoints against Stage 3.6 references.

    Tolerances are explicitly separated and justified:
      - `dsp_tol = 5e-5`: deterministic float32/float64 CPU polyphase/FFT/argsort rounding across packet sizes.
      - `imu_tol = 5e-3`: causal warmup `fs_src` estimation (`t <= 0s`, ~60 samples) vs full-trial `median(dt)`
        in 2nd-order 1 Hz / 20 Hz Butterworth filters (typical observed max diff `< 5e-4`).
      - `logit_prob_tol = 3e-3` (CPU) / `5e-3` (CUDA): float32 cuDNN/CPU reduction order + causal IMU warmup
        filter delta propagated through 5-seed TCN/WarmJoint branches.
      - `min_pred_agreement = 0.990`: >=99% hard argmax agreement with offline OOF predictions on pilot windows.
    """
    if not decisions:
        raise ValueError("Cannot run parity gate on empty `decisions` list.")

    evs = sorted(decisions, key=lambda d: int(d.global_window_index))
    gidx = np.array([int(d.global_window_index) for d in evs], dtype=np.int64)
    is_gpu = str(device_type).startswith("cuda")

    dsp_tol = 5e-5
    imu_tol = 5e-3
    logit_tol = 5e-3 if is_gpu else 3e-3
    prob_tol = 3e-3 if is_gpu else 2e-3

    checks: dict[str, dict[str, Any]] = {}

    if ref_eeg_w is not None and all(d.eeg_window_tc is not None for d in evs):
        act_eeg = np.stack([d.eeg_window_tc for d in evs], axis=0)  # type: ignore[arg-type]
        checks["1_eeg_64hz_windows"] = _diff_stats(act_eeg, ref_eeg_w[gidx], dsp_tol)

    if ref_aud_w_ktm is not None and all(d.audio_windows_ktm is not None for d in evs):
        act_aud = np.stack([d.audio_windows_ktm for d in evs], axis=0)  # type: ignore[arg-type]
        checks["2_audio_gammatone_64hz_windows"] = _diff_stats(act_aud, ref_aud_w_ktm[gidx], dsp_tol)

    if ref_mod_eq_ktm is not None and all(d.mod_eq_cands is not None for d in evs):
        act_meq = np.stack([d.mod_eq_cands for d in evs], axis=0)  # type: ignore[arg-type]
        checks["3_audio_mod_eq_4_8hz"] = _diff_stats(act_meq, ref_mod_eq_ktm[gidx], dsp_tol)

    if ref_qmatch_ktm is not None and all(d.qmatch_cands is not None for d in evs):
        act_qm = np.stack([d.qmatch_cands for d in evs], axis=0)  # type: ignore[arg-type]
        checks["4_audio_qmatch_candidates"] = _diff_stats(act_qm, ref_qmatch_ktm[gidx], dsp_tol)

    if ref_imu_sv2 is not None and all(d.imu_slow_v2 is not None for d in evs):
        act_sv2 = np.stack([d.imu_slow_v2 for d in evs], axis=0)  # type: ignore[arg-type]
        checks["5_imu_slow_8ch"] = _diff_stats(act_sv2[..., :8], ref_imu_sv2[gidx, :, :8], imu_tol)
        checks["7a_imu_world_yaw_rad"] = _diff_stats(act_sv2[..., 8], ref_imu_sv2[gidx, :, 8], imu_tol)

    if ref_imu_fv2 is not None and all(d.imu_fast_v2 is not None for d in evs):
        act_fv2 = np.stack([d.imu_fast_v2 for d in evs], axis=0)  # type: ignore[arg-type]
        checks["6_imu_fast_10ch"] = _diff_stats(act_fv2[..., :10], ref_imu_fv2[gidx, :, :10], imu_tol)
        checks["7b_imu_world_omega_and_cumyaw"] = _diff_stats(act_fv2[..., 10:12], ref_imu_fv2[gidx, :, 10:12], imu_tol)

    if ref_has_imu is not None:
        act_hi = np.array([bool(d.has_imu) for d in evs], dtype=bool)
        hi_match = bool(np.array_equal(act_hi, ref_has_imu[gidx].astype(bool)))
        checks["7c_has_imu_validity_mask"] = {
            "n_windows": int(len(gidx)),
            "exact_match": hi_match,
            "passed": hi_match,
        }

    if oof_npz is not None:
        branch_pairs = [
            ("8a_h1b_3seed_logits", np.stack([d.h1b_3seed_logits for d in evs]), oof_npz["h1b_3seed_logits"][gidx], logit_tol),
            ("8b_warmjoint_5seed_logits", np.stack([d.warmjoint_5seed_logits for d in evs]), oof_npz["warmjoint_af_logits"][gidx], logit_tol),
            ("8c_bieeg_5seed_logits", np.stack([d.bieeg_5seed_logits for d in evs]), oof_npz["bieeg_5seed_logits"][gidx], logit_tol),
            ("8d_m1v2_5seed_logits", np.stack([d.m1v2_5seed_logits for d in evs]), oof_npz["m1v2_5seed_logits"][gidx], logit_tol),
            ("8e_richeeg96_logits", np.stack([d.richeeg96_logits for d in evs]), oof_npz["richeeg96_logits"][gidx], logit_tol),
            ("9a_probs_h1b_3seed", np.stack([d.probs_h1b_3seed for d in evs]), oof_npz["probs_h1b_3seed"][gidx], prob_tol),
            ("9b_probs_warmjoint_af", np.stack([d.probs_warmjoint_af for d in evs]), oof_npz["probs_warmjoint_af"][gidx], prob_tol),
            ("9c_probs_af_ens", np.stack([d.probs_af_ens for d in evs]), oof_npz["probs_af_ens"][gidx], prob_tol),
            ("9d_probs_h1b_plus_warmjoint", np.stack([d.probs_h1b_plus_warmjoint for d in evs]), oof_npz["probs_h1b_plus_warmjoint"][gidx], prob_tol),
            ("9e_probs_stage3_6_full", np.stack([d.probs_stage3_6_full for d in evs]), oof_npz["probs_stage3_6_full"][gidx], prob_tol),
        ]
        for name, act_arr, ref_arr, tol_v in branch_pairs:
            checks[name] = _diff_stats(act_arr, ref_arr, tol_v)

        act_preds = np.array([int(d.pred_speaker) for d in evs], dtype=np.int64)
        ref_preds = np.argmax(oof_npz["probs_stage3_6_full"][gidx], axis=1).astype(np.int64)
        agree = float(np.mean(act_preds == ref_preds))
        n_disagree = int(np.sum(act_preds != ref_preds))
        checks["10_final_argmax_predictions"] = {
            "n_windows": int(len(gidx)),
            "agreement_rate": round(agree, 6),
            "n_disagreements": n_disagree,
            "min_required_agreement": 0.990,
            "passed": bool(agree >= 0.990),
        }

    failed = [k for k, v in checks.items() if not v.get("passed", False)]
    summary = {
        "runtime_identity": RUNTIME_IDENTITY,
        "device_type": str(device_type),
        "n_evaluated_windows": int(len(evs)),
        "tolerances_justification": {
            "dsp_tol": dsp_tol,
            "imu_tol": imu_tol,
            "logit_tol": logit_tol,
            "prob_tol": prob_tol,
            "note": (
                "EEG/Audio causal DSP is mathematically identical across packet sizes (`<=5e-5`). "
                "Streaming IMU estimates `fs_src` causally from pre-anchor warmup (`t <= 0s`) rather than "
                "full-trial `median(dt)`, yielding `~1e-4` IIR filter difference (`<=5e-3`)."
            ),
        },
        "all_passed": len(failed) == 0,
        "failed_checks": failed,
        "checks": checks,
    }
    if failed and raise_on_failure:
        details = {k: checks[k] for k in failed}
        raise ParityGateFailureError(f"Stage 3.6 Raw-Stream Parity Gate FAILED on {failed}: {details}")
    return summary


def cluster_bootstrap_ci(
    vals: np.ndarray,
    groups: np.ndarray,
    *,
    n_boot: int = 2000,
    seed: int = 42,
) -> tuple[float, float, float]:
    """Cluster-weighted bootstrap mean & 95% percentile CI (matching Stage 3.6 `cluster_bootstrap_ci`)."""
    v = np.asarray(vals, dtype=np.float64)
    g = np.asarray(groups)
    if v.size == 0:
        return float("nan"), float("nan"), float("nan")
    ug = np.unique(g)
    if ug.size < 2:
        m = float(np.mean(v))
        return m, m, m
    rng = np.random.default_rng(int(seed))
    gm = {u: np.where(g == u)[0] for u in ug}
    gs = np.array([float(np.sum(v[gm[u]])) for u in ug], dtype=np.float64)
    gc = np.array([float(len(gm[u])) for u in ug], dtype=np.float64)
    obs = float(np.sum(gs) / max(1.0, float(np.sum(gc))))
    n_g = len(ug)
    picks = rng.integers(0, n_g, size=(int(n_boot), n_g))
    num = gs[picks].sum(axis=1)
    den = np.maximum(gc[picks].sum(axis=1), 1.0)
    boots = num / den
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return obs, float(lo), float(hi)


def _prob_calibration_summary(probs: np.ndarray, y: np.ndarray, n_bins: int = 10) -> dict[str, Any]:
    p = np.clip(np.asarray(probs, dtype=np.float64), 1e-12, 1.0)
    p = p / np.sum(p, axis=1, keepdims=True)
    y_i = np.asarray(y, dtype=np.int64)
    n = len(y_i)
    if n == 0:
        return {}

    p_true = p[np.arange(n), y_i]
    ce_bits = float(-np.mean(np.log2(p_true)))
    nll_nats = float(-np.mean(np.log(p_true)))
    skill_bits = float(2.0 - ce_bits)

    oh = np.zeros_like(p)
    oh[np.arange(n), y_i] = 1.0
    brier = float(np.mean(np.sum((p - oh) ** 2, axis=1)))
    entropy_bits = float(np.mean(-np.sum(p * np.log2(p), axis=1)))
    max_p = np.max(p, axis=1)
    preds = np.argmax(p, axis=1)
    ok = (preds == y_i).astype(np.float64)

    conf_correct = float(np.mean(max_p[ok == 1.0])) if np.any(ok == 1.0) else None
    conf_incorrect = float(np.mean(max_p[ok == 0.0])) if np.any(ok == 0.0) else None

    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    bins: list[dict[str, Any]] = []
    for b in range(n_bins):
        lo, hi = float(edges[b]), float(edges[b + 1])
        m = ((max_p >= lo) & (max_p <= hi)) if b == 0 else ((max_p > lo) & (max_p <= hi))
        cnt = int(np.sum(m))
        if cnt > 0:
            bc = float(np.mean(max_p[m]))
            ba = float(np.mean(ok[m]))
            gap = abs(ba - bc)
            ece += (cnt / float(n)) * gap
        else:
            bc, ba, gap = 0.0, 0.0, 0.0
        bins.append({
            "bin": b,
            "low": round(lo, 2),
            "high": round(hi, 2),
            "count": cnt,
            "mean_confidence": round(bc, 6),
            "empirical_accuracy": round(ba, 6),
            "abs_calibration_gap": round(gap, 6),
        })

    return {
        "n_windows": int(n),
        "ce_bits": round(ce_bits, 6),
        "nll_nats": round(nll_nats, 6),
        "skill_bits_over_uniform": round(skill_bits, 6),
        "brier_score": round(brier, 6),
        "ece_10bin": round(float(ece), 6),
        "mean_entropy_bits": round(entropy_bits, 6),
        "mean_max_probability": round(float(np.mean(max_p)), 6),
        "mean_confidence_when_correct": round(conf_correct, 6) if conf_correct is not None else None,
        "mean_confidence_when_incorrect": round(conf_incorrect, 6) if conf_incorrect is not None else None,
        "reliability_bins": bins,
    }


def _evaluate_temporal_horizons(
    probs: np.ndarray,
    logits: np.ndarray,
    y: np.ndarray,
    trial_ids: np.ndarray,
    win_pos: np.ndarray,
    ewma_alpha: float = 0.5,
) -> dict[str, Any]:
    """Evaluate all 4 causal temporal aggregation rules across `10s, 15s, 20s, 25s, 30s` horizons."""
    p = np.clip(np.asarray(probs, dtype=np.float64), 1e-12, 1.0)
    p = p / np.sum(p, axis=1, keepdims=True)
    lp = np.log(p)
    lg = np.asarray(logits, dtype=np.float64)
    y_i = np.asarray(y, dtype=np.int64)
    tids = np.asarray(trial_ids, dtype=np.int64)
    wpos = np.asarray(win_pos, dtype=np.int64)

    uniq_trials = np.unique(tids)
    horizons = [(0, "10s"), (1, "15s"), (2, "20s"), (3, "25s"), (4, "30s")]
    rules = {
        "stage3_6_overlap_logprob": {},
        "cumulative_sum_logits": {},
        "non_overlapping_logprob": {},
        "ewma_logprob": {},
    }

    for max_pos, h_name in horizons:
        c_ov, c_cu, c_no, c_ew, n_tr = 0, 0, 0, 0, 0
        for tu in uniq_trials:
            m_tr = (tids == tu) & (wpos <= max_pos)
            if not np.any(m_tr):
                continue
            idxs = np.where(m_tr)[0]
            idxs = idxs[np.argsort(wpos[idxs], kind="mergesort")]
            true_spk = int(y_i[idxs[0]])

            ov_vec = np.sum(lp[idxs], axis=0)
            cu_vec = np.sum(lg[idxs], axis=0)
            no_idxs = [i for i in idxs if int(wpos[i]) % 2 == 0]
            no_vec = np.sum(lp[no_idxs], axis=0) if no_idxs else lp[idxs[0]]
            ew_vec = lp[idxs[0]].copy()
            for i_next in idxs[1:]:
                ew_vec = ewma_alpha * lp[i_next] + (1.0 - ewma_alpha) * ew_vec

            c_ov += int(int(np.argmax(ov_vec)) == true_spk)
            c_cu += int(int(np.argmax(cu_vec)) == true_spk)
            c_no += int(int(np.argmax(no_vec)) == true_spk)
            c_ew += int(int(np.argmax(ew_vec)) == true_spk)
            n_tr += 1

        denom = float(max(1, n_tr))
        rules["stage3_6_overlap_logprob"][h_name] = round(c_ov / denom, 6)
        rules["cumulative_sum_logits"][h_name] = round(c_cu / denom, 6)
        rules["non_overlapping_logprob"][h_name] = round(c_no / denom, 6)
        rules["ewma_logprob"][h_name] = round(c_ew / denom, 6)

    return {
        "n_trials_evaluated": int(len(uniq_trials)),
        "note": (
            "MAESTRO 30s trials contain 5 overlapping 10s windows at 5s hop; 30s horizons represent "
            "trial-level multi-window evidence aggregation, NOT independent 30s single-window measurements."
        ),
        "by_rule": rules,
    }


def evaluate_stage3_6_scientific_suite(
    decisions: Sequence[Stage36DecisionEvent],
    *,
    bundle: Stage36DeploymentBundle,
    y_by_gidx: np.ndarray,
    subject_by_gidx: np.ndarray,
    trial_id_by_gidx: np.ndarray,
    content_by_gidx: np.ndarray,
    win_pos_by_gidx: np.ndarray,
    n_boot: int = 2000,
    seed: int = 42,
) -> dict[str, Any]:
    """Post-hoc scientific, spatial, calibration, temporal, and cluster-bootstrap evaluation.

    Under Policy B (`fixed_fold`), filters evaluation strictly to `bundle.allowed_scientific_eval_contents`
    (that fold's 20 held-out `outer_test` contents) so training/validation/calibration contents are never scored.
    """
    if not decisions:
        raise ValueError("No emitted decisions provided for scientific evaluation.")

    evs_all = sorted(decisions, key=lambda d: int(d.global_window_index))
    if bundle.fold_policy == "fixed_fold":
        evs = [
            d for d in evs_all
            if str(content_by_gidx[int(d.global_window_index)]) in bundle.allowed_scientific_eval_contents
        ]
    else:
        evs = evs_all

    if not evs:
        raise ValueError("Zero eligible outer_test windows after applying fold_policy content filter!")

    gidx = np.array([int(d.global_window_index) for d in evs], dtype=np.int64)
    y = np.asarray(y_by_gidx[gidx], dtype=np.int64)
    subj = np.asarray(subject_by_gidx[gidx], dtype=np.int64)
    tids = np.asarray(trial_id_by_gidx[gidx], dtype=np.int64)
    ctids = np.asarray(content_by_gidx[gidx]).astype(str)
    wpos = np.asarray(win_pos_by_gidx[gidx], dtype=np.int64)
    has_imu = np.array([bool(d.has_imu) for d in evs], dtype=bool)
    folds_w = np.array([int(d.fold) for d in evs], dtype=np.int64)

    probs_map = {
        "STAGE3_6_FULL_FACTORIZED": np.stack([d.probs_stage3_6_full for d in evs], axis=0),
        "H1b_plus_WarmJoint": np.stack([d.probs_h1b_plus_warmjoint for d in evs], axis=0),
        "H1b_3Seed": np.stack([d.probs_h1b_3seed for d in evs], axis=0),
        "AUDIO_FREE_Ens_Factorized": np.stack([d.probs_af_ens for d in evs], axis=0),
        "AUDIO_FREE_WarmJoint": np.stack([d.probs_warmjoint_af for d in evs], axis=0),
    }
    raw_branch_logits = {
        "BiEEG_5Seed": np.stack([d.bieeg_5seed_logits for d in evs], axis=0),
        "M1v2_5Seed": np.stack([d.m1v2_5seed_logits for d in evs], axis=0),
        "RichEEG96": np.stack([d.richeeg96_logits for d in evs], axis=0),
    }
    fused_lg = np.stack([d.fused_logits for d in evs], axis=0)

    def _subset_metrics(mask: np.ndarray) -> dict[str, Any]:
        n_sub = int(np.sum(mask))
        if n_sub == 0:
            return {"n_windows": 0}
        ym = y[mask]
        cm_g = ctids[mask]
        tm_g = tids[mask]
        pm = probs_map["STAGE3_6_FULL_FACTORIZED"][mask]
        pred = np.argmax(pm, axis=1)
        ok = (pred == ym).astype(np.float64)

        acc_c, lo_c, hi_c = cluster_bootstrap_ci(ok, cm_g, n_boot=n_boot, seed=seed)
        _, lo_t, hi_t = cluster_bootstrap_ci(ok, tm_g, n_boot=n_boot, seed=seed + 1)

        present = sorted(np.unique(ym).tolist())
        bal_acc = float(np.mean([(pred[ym == s] == s).mean() for s in present]))
        macro_p = float(precision_score(ym, pred, labels=present, average="macro", zero_division=0))
        macro_r = float(recall_score(ym, pred, labels=present, average="macro", zero_division=0))
        macro_f1 = float(f1_score(ym, pred, labels=present, average="macro", zero_division=0))
        cmat = confusion_matrix(ym, pred, labels=[0, 1, 2, 3]).tolist()

        # 2D spatial factorized accuracy (Hemisphere: Left {0,1} vs Right {2,3}; Position: Inner {1,2} vs Outer {0,3})
        hemi_p = np.stack([d.hemi_probs_full for d in evs], axis=0)[mask]
        ecc_p = np.stack([d.ecc_probs_full for d in evs], axis=0)[mask]
        yh = HEMI_OF_SPK[ym]
        ye = ECC_OF_SPK[ym]
        ok_h = (np.argmax(hemi_p, axis=1) == yh).astype(np.float64)
        ok_e = (np.argmax(ecc_p, axis=1) == ye).astype(np.float64)
        h_acc, h_lo, h_hi = cluster_bootstrap_ci(ok_h, cm_g, n_boot=n_boot, seed=seed + 2)
        e_acc, e_lo, e_hi = cluster_bootstrap_ci(ok_e, cm_g, n_boot=n_boot, seed=seed + 3)

        # Branch comparison table on this mask
        branches_out: dict[str, Any] = {}
        for bname, bp in probs_map.items():
            bpm = bp[mask]
            bok = (np.argmax(bpm, axis=1) == ym).astype(np.float64)
            ba, blo, bhi = cluster_bootstrap_ci(bok, cm_g, n_boot=n_boot, seed=seed + 10)
            bcal = _prob_calibration_summary(bpm, ym)
            b_th = _evaluate_temporal_horizons(bpm, np.log(np.clip(bpm, 1e-12, 1.0)), ym, tm_g, wpos[mask])
            branches_out[bname] = {
                "acc_10s": round(ba, 6),
                "ci95_content": [round(blo, 6), round(bhi, 6)],
                "acc_30s_overlap_agg": b_th["by_rule"]["stage3_6_overlap_logprob"]["30s"],
                "ce_bits": bcal["ce_bits"],
                "brier_score": bcal["brier_score"],
                "ece_10bin": bcal["ece_10bin"],
            }
        for bname, blg in raw_branch_logits.items():
            blm = blg[mask]
            bok = (np.argmax(blm, axis=1) == ym).astype(np.float64)
            ba, blo, bhi = cluster_bootstrap_ci(bok, cm_g, n_boot=n_boot, seed=seed + 20)
            branches_out[bname] = {
                "acc_10s": round(ba, 6),
                "ci95_content": [round(blo, 6), round(bhi, 6)],
            }

        # Paired cluster bootstrap deltas for Full Stack vs baselines
        paired_deltas: dict[str, Any] = {}
        for ref_name in ("H1b_3Seed", "H1b_plus_WarmJoint", "AUDIO_FREE_Ens_Factorized", "AUDIO_FREE_WarmJoint"):
            rok = (np.argmax(probs_map[ref_name][mask], axis=1) == ym).astype(np.float64)
            d_obs, d_lo, d_hi = cluster_bootstrap_ci(ok - rok, cm_g, n_boot=n_boot, seed=seed + 30)
            paired_deltas[f"FULL_minus_{ref_name}"] = {
                "delta_acc_10s": round(d_obs, 6),
                "ci95_content": [round(d_lo, 6), round(d_hi, 6)],
            }

        per_speaker = []
        for s_idx in range(4):
            ms = ym == s_idx
            mp = pred == s_idx
            rec = float(np.mean(pred[ms] == s_idx)) if np.any(ms) else 0.0
            prec = float(np.mean(ym[mp] == s_idx)) if np.any(mp) else 0.0
            per_speaker.append({
                "speaker_idx": s_idx,
                "speaker_label": f"Speaker {s_idx + 1}",
                "n_true_windows": int(np.sum(ms)),
                "recall": round(rec, 6),
                "precision": round(prec, 6),
                "pred_share": round(float(np.mean(mp)), 6),
            })

        per_subject = []
        for su in sorted(np.unique(subj[mask]).tolist()):
            msu = subj[mask] == su
            per_subject.append({
                "subject": f"S{int(su):02d}",
                "subject_num": int(su),
                "n_windows": int(np.sum(msu)),
                "acc_10s_full": round(float(np.mean(ok[msu])), 6),
                "acc_10s_h1b": round(
                    float(np.mean(np.argmax(probs_map["H1b_3Seed"][mask][msu], axis=1) == ym[msu])), 6
                ),
            })

        per_fold = []
        for fu in sorted(np.unique(folds_w[mask]).tolist()):
            mfu = folds_w[mask] == fu
            per_fold.append({
                "fold": int(fu),
                "n_windows": int(np.sum(mfu)),
                "acc_10s_full": round(float(np.mean(ok[mfu])), 6),
                "acc_10s_h1b": round(
                    float(np.mean(np.argmax(probs_map["H1b_3Seed"][mask][mfu], axis=1) == ym[mfu])), 6
                ),
            })

        per_wpos = []
        for wp in sorted(np.unique(wpos[mask]).tolist()):
            mwp = wpos[mask] == wp
            per_wpos.append({
                "window_pos": int(wp),
                "window_span_sec": f"[{int(wp)*5}, {int(wp)*5 + 10}]s",
                "n_windows": int(np.sum(mwp)),
                "acc_10s_full": round(float(np.mean(ok[mwp])), 6),
                "acc_10s_h1b": round(
                    float(np.mean(np.argmax(probs_map["H1b_3Seed"][mask][mwp], axis=1) == ym[mwp])), 6
                ),
                "acc_10s_af_ens": round(
                    float(np.mean(np.argmax(probs_map["AUDIO_FREE_Ens_Factorized"][mask][mwp], axis=1) == ym[mwp])), 6
                ),
            })

        return {
            "n_windows": n_sub,
            "n_trials": int(len(np.unique(tm_g))),
            "n_contents": int(len(np.unique(cm_g))),
            "acc_10s": round(float(accuracy_score(ym, pred)), 6),
            "ci95_content": [round(lo_c, 6), round(hi_c, 6)],
            "ci95_trial": [round(lo_t, 6), round(hi_t, 6)],
            "balanced_accuracy": round(bal_acc, 6),
            "macro_precision": round(macro_p, 6),
            "macro_recall": round(macro_r, 6),
            "macro_f1": round(macro_f1, 6),
            "spatial_2d": {
                "hemisphere_acc": round(h_acc, 6),
                "hemisphere_ci95_content": [round(h_lo, 6), round(h_hi, 6)],
                "position_inout_acc": round(e_acc, 6),
                "position_inout_ci95_content": [round(e_lo, 6), round(e_hi, 6)],
            },
            "calibration": _prob_calibration_summary(pm, ym),
            "temporal_aggregation": _evaluate_temporal_horizons(pm, fused_lg[mask], ym, tm_g, wpos[mask]),
            "branches": branches_out,
            "paired_deltas": paired_deltas,
            "per_speaker": per_speaker,
            "per_subject": per_subject,
            "per_fold": per_fold,
            "per_window_position": per_wpos,
            "confusion_matrix_4x4": cmat,
        }

    all_mask = np.ones(len(evs), dtype=bool)
    return {
        "runtime_identity": RUNTIME_IDENTITY,
        "fold_policy": bundle.fold_policy,
        "fixed_fold": bundle.fixed_fold,
        "scope_statement": (
            "5-fold within-subject content-disjoint generalization on MAESTRO (`534710be3a11`). "
            "Does NOT establish unseen-subject (LOSO) or new-room generalization."
        ),
        "all_windows": _subset_metrics(all_mask),
        "valid_imu_windows": _subset_metrics(has_imu),
    }


@torch.inference_mode()
def evaluate_stage3_6_full_stack_negative_controls(
    decisions: Sequence[Stage36DecisionEvent],
    *,
    bundle: Stage36DeploymentBundle,
    y_by_gidx: np.ndarray,
    content_by_gidx: np.ndarray,
    trial_id_by_gidx: np.ndarray,
    win_pos_by_gidx: np.ndarray,
    batch_size: int = 256,
    n_boot: int = 2000,
    seed: int = 42,
) -> dict[str, Any]:
    """Run all 11 complete-pipeline negative controls on streamed raw-derived window tensors.

    Requires `decisions` to have been captured with `retain_intermediate_tensors=True` (or runs on
    the captured subset). Uses strictly frozen fold calibration & factorized fusion weights.
    """
    evs = [
        d for d in sorted(decisions, key=lambda x: int(x.global_window_index))
        if d.eeg_window_tc is not None
        and d.qmatch_cands is not None
        and d.imu_slow_v2 is not None
        and d.imu_fast_v2 is not None
    ]
    if bundle.fold_policy == "fixed_fold":
        evs = [
            d for d in evs
            if str(content_by_gidx[int(d.global_window_index)]) in bundle.allowed_scientific_eval_contents
        ]
    if not evs:
        raise ValueError("Negative control audit requires streamed windows with `retain_intermediate_tensors=True`.")

    n_ev = len(evs)
    gidx = np.array([int(d.global_window_index) for d in evs], dtype=np.int64)
    y = np.asarray(y_by_gidx[gidx], dtype=np.int64)
    ctids = np.asarray(content_by_gidx[gidx]).astype(str)
    tids = np.asarray(trial_id_by_gidx[gidx], dtype=np.int64)
    wpos = np.asarray(win_pos_by_gidx[gidx], dtype=np.int64)
    folds_w = np.array([int(d.fold) for d in evs], dtype=np.int64)
    has_imu = np.array([1.0 if d.has_imu else 0.0 for d in evs], dtype=np.float32)

    eeg_arr = np.stack([d.eeg_window_tc for d in evs], axis=0).astype(np.float32)       # type: ignore[arg-type]
    qm_arr = np.stack([d.qmatch_cands for d in evs], axis=0).astype(np.float32)         # type: ignore[arg-type]
    sv2_arr = np.stack([d.imu_slow_v2 for d in evs], axis=0).astype(np.float32)         # type: ignore[arg-type]
    fv2_arr = np.stack([d.imu_fast_v2 for d in evs], axis=0).astype(np.float32)         # type: ignore[arg-type]
    perms_slot = np.stack([d.perm_slot_to_spk for d in evs], axis=0).astype(np.int64)

    dev = bundle.device
    mf_by_fold = {int(mf["fold"]): mf for mf in bundle.split_manifest["folds"]}
    n_perm = int(bundle.split_manifest.get("n_perm", 20))

    cond_names = (
        "real",
        "zero_eeg",
        "zero_imu",
        "zero_both",
        "shuffled_eeg",
        "shuffled_imu",
        "time_rev_eeg",
        "time_rev_imu",
        "mismatched_audio",
        "within_trial_paired_perm",
    )
    probs_by_cond = {c: np.zeros((n_ev, 4), dtype=np.float64) for c in cond_names}
    perm_probs = np.zeros((n_perm, n_ev, 4), dtype=np.float64)
    h1b_zero_couple_max = 0.0
    af_zero_both_max = 0.0

    for fnum in sorted(np.unique(folds_w).tolist()):
        f_loc = np.where(folds_w == fnum)[0]
        nf = len(f_loc)
        fb = bundle.folds[int(fnum)]
        nn_art = fb.non_neural

        eeg_f = eeg_arr[f_loc]
        qm_f = qm_arr[f_loc]
        ps_f = perms_slot[f_loc]
        hi_f = has_imu[f_loc]
        s_f = (sv2_arr[f_loc] / nn_art.imu_slow_scales[None, None, :]).astype(np.float32)
        f_f = (fv2_arr[f_loc] / nn_art.imu_fast_scales[None, None, :]).astype(np.float32)

        # Permuted candidate audio slots `(nf, 4, 640, 8)` matching `eval_cands`
        eval_cands = np.take_along_axis(qm_f, ps_f[:, :, None, None], axis=1)

        # Build fold-local permutation indices:
        # If evaluating the exact full fold outer_test_gidx, reuse manifest `outer_test_perms` verbatim!
        mf = mf_by_fold[int(fnum)]
        te_gidx_ref = np.asarray(mf["outer_test_gidx"], dtype=np.int64)
        if np.array_equal(gidx[f_loc], te_gidx_ref):
            p_lists = [np.asarray(pl, dtype=np.int64) for pl in mf["outer_test_perms"]]
        else:
            p_lists = [
                np.random.default_rng(9000 + int(fnum) * 100 + p).permutation(nf).astype(np.int64)
                for p in range(n_perm)
            ]
        perm0 = p_lists[0]

        # Within-window-position cross-trial paired permutation (preserves window position 0..4 while breaking trial link)
        rng_wt = np.random.default_rng(7700 + int(fnum))
        wt_perm = np.arange(nf, dtype=np.int64)
        for wp_u in np.unique(wpos[f_loc]):
            m_wp = np.where(wpos[f_loc] == wp_u)[0]
            if len(m_wp) >= 2:
                # Cyclic shift by >=1 trial so no trial keeps its own recording when >=2 trials exist
                wt_perm[m_wp] = np.roll(rng_wt.permutation(m_wp), 1)
                if np.any(wt_perm[m_wp] == m_wp) and len(m_wp) >= 2:
                    wt_perm[m_wp] = np.roll(m_wp, 1)

        # Mismatched audio: shift candidate audio to a different content_tid inside the same fold
        mm_aud_idx = np.arange(nf, dtype=np.int64)
        uniq_c_f = np.unique(ctids[f_loc])
        if len(uniq_c_f) >= 2:
            c_map = {c: uniq_c_f[(i + 1) % len(uniq_c_f)] for i, c in enumerate(uniq_c_f)}
            for ii in range(nf):
                target_c = c_map[ctids[f_loc[ii]]]
                cand_pool = np.where((ctids[f_loc] == target_c) & (wpos[f_loc] == wpos[f_loc[ii]]))[0]
                if len(cand_pool) == 0:
                    cand_pool = np.where(ctids[f_loc] == target_c)[0]
                mm_aud_idx[ii] = int(cand_pool[ii % len(cand_pool)])

        eeg_z = np.zeros_like(eeg_f)
        eeg_rev = np.ascontiguousarray(eeg_f[:, ::-1, :])
        s_z, f_z = np.zeros_like(s_f), np.zeros_like(f_f)
        hi_z = np.zeros_like(hi_f)
        hi_ones = np.ones_like(hi_f)
        s_rev = np.ascontiguousarray(s_f[:, ::-1, :])
        f_rev = np.ascontiguousarray(f_f[:, ::-1, :])

        # 1. H1b 3-seed across real, zero_eeg, rev_eeg, mismatched_audio, and 20 recording perms
        nh = float(len(bundle.h1b_seeds))
        h_real = np.zeros((nf, 4), dtype=np.float64)
        h_zero = np.zeros((nf, 4), dtype=np.float64)
        h_rev = np.zeros((nf, 4), dtype=np.float64)
        h_mm_aud = np.zeros((nf, 4), dtype=np.float64)
        h_wt = np.zeros((nf, 4), dtype=np.float64)
        h_perms = np.zeros((n_perm, nf, 4), dtype=np.float64)

        for hs in bundle.h1b_seeds:
            mh = fb.h1b_models[hs]
            eb_real_l, eb_zero_l, eb_rev_l, ab_real_l = [], [], [], []
            for s0 in range(0, nf, batch_size):
                s1 = min(s0 + batch_size, nf)
                et = torch.from_numpy(eeg_f[s0:s1]).to(dev)
                ct = [torch.from_numpy(eval_cands[s0:s1, k]).to(dev) for k in range(4)]
                eb_real_l.append(mh.encode({"eeg": et})["eeg"])
                eb_zero_l.append(mh.encode({"eeg": torch.zeros_like(et)})["eeg"])
                eb_rev_l.append(mh.encode({"eeg": torch.flip(et, dims=[1])})["eeg"])
                ab_real_l.append(torch.stack(mh._encode_audio_bands(ct), dim=1))
            eb_real = torch.cat(eb_real_l, dim=0)
            eb_zero = torch.cat(eb_zero_l, dim=0)
            eb_rev = torch.cat(eb_rev_l, dim=0)
            ab_real = torch.cat(ab_real_l, dim=0)
            ps_t = torch.from_numpy(ps_f).to(device=dev, dtype=torch.long)

            def _couple_canon(eb_src: torch.Tensor, ab_src: torch.Tensor, ps_np: np.ndarray, ps_ten: torch.Tensor) -> tuple[np.ndarray, float]:
                sl_l = []
                cmax = 0.0
                for s0 in range(0, nf, batch_size):
                    s1 = min(s0 + batch_size, nf)
                    lg_c, _ = mh.couple_from_encoded_audio_bands(
                        eb_src[s0:s1], [ab_src[s0:s1, k] for k in range(4)]
                    )
                    cmax = max(cmax, float(torch.max(torch.abs(lg_c)).item()))
                    sp_slot = torch.gather(mh.spatial_heads["eeg"](eb_src[s0:s1]), 1, ps_ten[s0:s1])
                    sl_l.append((lg_c + sp_slot).cpu().numpy().astype(np.float64))
                sl_all = np.concatenate(sl_l, axis=0)
                can = np.empty_like(sl_all)
                can[np.arange(nf)[:, None], ps_np] = sl_all
                return can, cmax

            c_r, _ = _couple_canon(eb_real, ab_real, ps_f, ps_t)
            c_z, zcm = _couple_canon(eb_zero, ab_real, ps_f, ps_t)
            c_rv, _ = _couple_canon(eb_rev, ab_real, ps_f, ps_t)
            mm_t = torch.from_numpy(mm_aud_idx).to(device=dev, dtype=torch.long)
            c_mm, _ = _couple_canon(eb_real, ab_real[mm_t], ps_f[mm_aud_idx], ps_t[mm_t])
            wt_t = torch.from_numpy(wt_perm).to(device=dev, dtype=torch.long)
            c_wt, _ = _couple_canon(eb_real[wt_t], ab_real, ps_f, ps_t)

            h1b_zero_couple_max = max(h1b_zero_couple_max, zcm)
            h_real += c_r / nh
            h_zero += c_z / nh
            h_rev += c_rv / nh
            h_mm_aud += c_mm / nh
            h_wt += c_wt / nh
            for pi, pl in enumerate(p_lists):
                pt = torch.from_numpy(pl).to(device=dev, dtype=torch.long)
                cp_i, _ = _couple_canon(eb_real[pt], ab_real, ps_f, ps_t)
                h_perms[pi] += cp_i / nh

        # 2. BiEEG, M1v2, WarmJoint 5-seed predictions
        def _batch_net(models_d: dict[int, nn.Module], mode: str, *arrs: np.ndarray) -> dict[str, np.ndarray]:
            k0 = "joint" if mode == "joint" else "spk"
            acc = {k0: np.zeros((nf, 4), dtype=np.float64), "hemi": np.zeros((nf, 2), dtype=np.float64), "ecc": np.zeros((nf, 2), dtype=np.float64)}
            n_m = float(len(models_d))
            for mod in models_d.values():
                for s0 in range(0, nf, batch_size):
                    s1 = min(s0 + batch_size, nf)
                    if mode == "eeg":
                        o = mod(torch.from_numpy(arrs[0][s0:s1]).to(dev))
                    elif mode == "imu":
                        o = mod(
                            torch.from_numpy(arrs[0][s0:s1]).to(dev),
                            torch.from_numpy(arrs[1][s0:s1]).to(dev),
                            has_imu=torch.from_numpy(arrs[2][s0:s1]).to(dev),
                        )
                    else:
                        o = mod(
                            torch.from_numpy(arrs[0][s0:s1]).to(dev),
                            torch.from_numpy(arrs[1][s0:s1]).to(dev),
                            torch.from_numpy(arrs[2][s0:s1]).to(dev),
                            has_imu=torch.from_numpy(arrs[3][s0:s1]).to(dev),
                        )
                    acc[k0][s0:s1] += o["logits_joint" if mode == "joint" else "logits_spk"].cpu().numpy().astype(np.float64) / n_m
                    acc["hemi"][s0:s1] += o["logits_hemi"].cpu().numpy().astype(np.float64) / n_m
                    acc["ecc"][s0:s1] += o["logits_ecc"].cpu().numpy().astype(np.float64) / n_m
            return acc

        e_real = _batch_net(fb.bieeg_models, "eeg", eeg_f)
        e_zero = _batch_net(fb.bieeg_models, "eeg", eeg_z)
        e_rev = _batch_net(fb.bieeg_models, "eeg", eeg_rev)

        i_real = _batch_net(fb.m1v2_models, "imu", s_f, f_f, hi_f)
        i_zero = _batch_net(fb.m1v2_models, "imu", s_z, f_z, hi_ones)
        i_rev = _batch_net(fb.m1v2_models, "imu", s_rev, f_rev, hi_f)

        j_real = _batch_net(fb.warmjoint_models, "joint", eeg_f, s_f, f_f, hi_f)
        j_zboth = _batch_net(fb.warmjoint_models, "joint", eeg_z, s_z, f_z, hi_ones)
        j_zeeg = _batch_net(fb.warmjoint_models, "joint", eeg_z, s_f, f_f, hi_f)
        j_zimu = _batch_net(fb.warmjoint_models, "joint", eeg_f, s_z, f_z, hi_z)
        j_seeg = _batch_net(fb.warmjoint_models, "joint", eeg_f[perm0], s_f, f_f, hi_f)
        j_simu = _batch_net(fb.warmjoint_models, "joint", eeg_f, s_f[perm0], f_f[perm0], hi_f[perm0])
        j_reeeg = _batch_net(fb.warmjoint_models, "joint", eeg_rev, s_f, f_f, hi_f)
        j_reimu = _batch_net(fb.warmjoint_models, "joint", eeg_f, s_rev, f_rev, hi_f)

        af_zero_both_max = max(
            af_zero_both_max,
            float(np.max(np.abs(j_zboth["joint"]))),
            float(np.max(np.abs(e_zero["spk"]))),
            float(np.max(np.abs(i_zero["spk"]))),
        )

        r_real = nn_art.predict_richeeg96(eeg_f)
        r_zero = nn_art.predict_richeeg96(eeg_z)
        r_rev = nn_art.predict_richeeg96(eeg_rev)

        def _idx_d(d_in: dict[str, np.ndarray], idx_p: np.ndarray) -> dict[str, np.ndarray]:
            return {k: v[idx_p] for k, v in d_in.items()}

        fw = nn_art.fusion_weights
        z3_4 = {"spk": np.zeros((nf, 4)), "hemi": np.zeros((nf, 2)), "ecc": np.zeros((nf, 2))}

        cond_inputs = {
            "real": (h_real, j_real, e_real, i_real, r_real),
            "zero_eeg": (h_zero, j_zeeg, z3_4, i_real, r_zero),
            "zero_imu": (h_real, j_zimu, e_real, z3_4, r_real),
            "zero_both": (h_zero, j_zboth, z3_4, z3_4, r_zero),
            "shuffled_eeg": (h_perms[0], j_seeg, _idx_d(e_real, perm0), i_real, _idx_d(r_real, perm0)),
            "shuffled_imu": (h_real, j_simu, e_real, _idx_d(i_real, perm0), r_real),
            "time_rev_eeg": (h_rev, j_reeeg, e_rev, i_real, r_rev),
            "time_rev_imu": (h_real, j_reimu, e_real, i_rev, r_real),
            "mismatched_audio": (h_mm_aud, j_real, e_real, i_real, r_real),
            "within_trial_paired_perm": (
                h_wt,
                _idx_d(j_real, wt_perm),
                _idx_d(e_real, wt_perm),
                _idx_d(i_real, wt_perm),
                _idx_d(r_real, wt_perm),
            ),
        }
        for cname, (hc, jc, ec, ic, rc) in cond_inputs.items():
            probs_by_cond[cname][f_loc] = apply_stage3_6_factorized_fusion(
                h1b_logits=hc,
                warmjoint_out=jc,
                bieeg_out=ec,
                m1v2_out=ic,
                richeeg96_out=rc,
                fusion_weights=fw,
            )["probs_stage3_6_full"]

        for pi, pl in enumerate(p_lists):
            perm_probs[pi, f_loc] = apply_stage3_6_factorized_fusion(
                h1b_logits=h_perms[pi],
                warmjoint_out=_idx_d(j_real, pl),
                bieeg_out=_idx_d(e_real, pl),
                m1v2_out=_idx_d(i_real, pl),
                richeeg96_out=_idx_d(r_real, pl),
                fusion_weights=fw,
            )["probs_stage3_6_full"]

    real_ok = (np.argmax(probs_by_cond["real"], axis=1) == y).astype(np.float64)
    controls_summary: dict[str, Any] = {}
    for cname in cond_names:
        pc = probs_by_cond[cname]
        cok = (np.argmax(pc, axis=1) == y).astype(np.float64)
        acc_c, lo_c, hi_c = cluster_bootstrap_ci(cok, ctids, n_boot=n_boot, seed=seed)
        d_obs, d_lo, d_hi = cluster_bootstrap_ci(real_ok - cok, ctids, n_boot=n_boot, seed=seed + 5)
        th_c = _evaluate_temporal_horizons(pc, np.log(np.clip(pc, 1e-12, 1.0)), y, tids, wpos)
        cal_c = _prob_calibration_summary(pc, y)
        controls_summary[cname] = {
            "acc_10s": round(acc_c, 6),
            "ci95_content": [round(lo_c, 6), round(hi_c, 6)],
            "acc_30s_overlap_agg": th_c["by_rule"]["stage3_6_overlap_logprob"]["30s"],
            "ce_bits": cal_c["ce_bits"],
            "delta_real_minus_control": round(d_obs, 6),
            "delta_ci95_content": [round(d_lo, 6), round(d_hi, 6)],
        }

    # 10. Full-stack 20-perm paired recording null (`Raw - PermutedFloor`)
    perm_ok_mat = np.array(
        [(np.argmax(perm_probs[pi], axis=1) == y).astype(np.float64) for pi in range(n_perm)],
        dtype=np.float64,
    )  # (n_perm, n_ev)
    perm_accs_10s = perm_ok_mat.mean(axis=1)
    win_floor_expectation = perm_ok_mat.mean(axis=0)
    floor_mean, floor_lo, floor_hi = cluster_bootstrap_ci(win_floor_expectation, ctids, n_boot=n_boot, seed=seed + 7)
    contrib_mean, contrib_lo, contrib_hi = cluster_bootstrap_ci(
        real_ok - win_floor_expectation, ctids, n_boot=n_boot, seed=seed + 8
    )

    controls_summary["full_stack_recording_perm_20"] = {
        "n_perm": n_perm,
        "floor_acc_10s_mean": round(float(np.mean(perm_accs_10s)), 6),
        "floor_acc_10s_sd_across_perms": round(float(np.std(perm_accs_10s)), 6),
        "floor_ci95_content": [round(floor_lo, 6), round(floor_hi, 6)],
        "recording_contribution_10s": round(contrib_mean, 6),
        "recording_contribution_ci95_content": [round(contrib_lo, 6), round(contrib_hi, 6)],
    }

    return {
        "n_windows": n_ev,
        "zero_invariants": {
            "h1b_zero_eeg_couple_max_abs_logit": float(h1b_zero_couple_max),
            "audio_free_zero_both_max_abs_logit": float(af_zero_both_max),
            "h1b_zero_passed": bool(h1b_zero_couple_max <= 1e-6),
            "audio_free_zero_passed": bool(af_zero_both_max <= 1e-6),
        },
        "controls": controls_summary,
    }


def summarize_stage3_6_latencies_and_realtime(
    decisions: Sequence[Stage36DecisionEvent],
    *,
    pace_mode: str,
    pace_speedup: float = 1.0,
    cadence_budget_ms: float = 5000.0,
    acquisition_window_ms: float = 10000.0,
    queue_summary: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Compute 25-stage latency percentiles, cold vs warm split, RTF, slack, and throughput."""
    if not decisions:
        return {"rows": [], "passes_realtime_5s_gate": False}

    evs = sorted(decisions, key=lambda d: int(d.window_seq_id))

    def _stats_for(subset: Sequence[Stage36DecisionEvent]) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        for k in STAGE3_6_SUMMARY_LATENCY_KEYS:
            vals = np.array([float(d.stage_timings_ms.get(k, 0.0)) for d in subset], dtype=np.float64)
            rows.append({
                "stage": k,
                "count": int(len(vals)),
                "mean_ms": round(float(np.mean(vals)), 4),
                "median_ms": round(float(np.percentile(vals, 50)), 4),
                "p90_ms": round(float(np.percentile(vals, 90)), 4),
                "p95_ms": round(float(np.percentile(vals, 95)), 4),
                "p99_ms": round(float(np.percentile(vals, 99)), 4),
                "max_ms": round(float(np.max(vals)), 4),
                "std_ms": round(float(np.std(vals)), 4),
            })
        return rows

    all_rows = _stats_for(evs)
    cold_ev = evs[0]
    warm_evs = evs[1:] if len(evs) > 1 else evs
    warm_rows = _stats_for(warm_evs)

    comp = np.array([float(d.total_window_compute_ms) for d in evs], dtype=np.float64)
    e2e = np.array([float(d.end_to_end_window_latency_ms) for d in evs], dtype=np.float64)
    qwait = np.array([float(d.queue_wait_ms) for d in evs], dtype=np.float64)
    slack = float(cadence_budget_ms) - e2e

    warm_comp = np.array([float(d.total_window_compute_ms) for d in warm_evs], dtype=np.float64)
    warm_e2e = np.array([float(d.end_to_end_window_latency_ms) for d in warm_evs], dtype=np.float64)

    p95_comp = float(np.percentile(comp, 95))
    p95_e2e = float(np.percentile(e2e, 95))
    misses = int(np.sum(e2e > cadence_budget_ms))
    dropped = int((queue_summary or {}).get("dropped_window_count", 0))

    return {
        "runtime_identity": RUNTIME_IDENTITY,
        "pace_mode": pace_mode,
        "pace_speedup": float(pace_speedup),
        "is_true_wall_clock_realtime_1x": bool(pace_mode == "realtime" and abs(float(pace_speedup) - 1.0) < 1e-6),
        "n_predictions": int(len(evs)),
        "cadence_budget_ms": float(cadence_budget_ms),
        "acquisition_window_ms": float(acquisition_window_ms),
        "cold_first_window": {
            "compute_ms": round(float(cold_ev.total_window_compute_ms), 4),
            "end_to_end_latency_ms": round(float(cold_ev.end_to_end_window_latency_ms), 4),
            "first_decision_from_session_start_ms": round(
                float(acquisition_window_ms + cold_ev.end_to_end_window_latency_ms), 4
            ),
        },
        "warm_steady_state": {
            "n_windows": int(len(warm_evs)),
            "compute_mean_ms": round(float(np.mean(warm_comp)), 4),
            "compute_p95_ms": round(float(np.percentile(warm_comp, 95)), 4),
            "e2e_mean_ms": round(float(np.mean(warm_e2e)), 4),
            "e2e_p95_ms": round(float(np.percentile(warm_e2e, 95)), 4),
            "e2e_p99_ms": round(float(np.percentile(warm_e2e, 99)), 4),
            "e2e_max_ms": round(float(np.max(warm_e2e)), 4),
        },
        "overall": {
            "compute_mean_ms": round(float(np.mean(comp)), 4),
            "compute_p95_ms": round(p95_comp, 4),
            "compute_max_ms": round(float(np.max(comp)), 4),
            "queue_wait_mean_ms": round(float(np.mean(qwait)), 4),
            "queue_wait_p95_ms": round(float(np.percentile(qwait, 95)), 4),
            "queue_wait_max_ms": round(float(np.max(qwait)), 4),
            "e2e_mean_ms": round(float(np.mean(e2e)), 4),
            "e2e_median_ms": round(float(np.percentile(e2e, 50)), 4),
            "e2e_p95_ms": round(p95_e2e, 4),
            "e2e_p99_ms": round(float(np.percentile(e2e, 99)), 4),
            "e2e_max_ms": round(float(np.max(e2e)), 4),
            "slack_mean_ms": round(float(np.mean(slack)), 4),
            "slack_p05_ms": round(float(np.percentile(slack, 5)), 4),
            "slack_min_ms": round(float(np.min(slack)), 4),
            "realtime_factor_compute_mean": round(float(np.mean(comp)) / cadence_budget_ms, 6),
            "realtime_factor_compute_p95": round(p95_comp / cadence_budget_ms, 6),
            "realtime_factor_e2e_p95": round(p95_e2e / cadence_budget_ms, 6),
            "max_sustainable_throughput_windows_per_sec": round(1000.0 / max(1e-6, float(np.mean(comp))), 3),
            "deadline_miss_count": misses,
            "deadline_miss_pct": round(100.0 * misses / max(1, len(evs)), 4),
            "dropped_window_count": dropped,
            "passes_realtime_5s_gate": bool(p95_e2e < cadence_budget_ms and misses == 0 and dropped == 0),
        },
        "stage_breakdown_all": all_rows,
        "stage_breakdown_warm": warm_rows,
    }


def _hook_module_macs(model: nn.Module, forward_fn: Any) -> dict[str, int]:
    """Measure exact Conv1d + Linear + MultiheadAttention MACs for a single forward pass."""
    macs_total = 0
    handles = []

    def _conv1d_hk(mod: nn.Conv1d, inp: Any, out: torch.Tensor) -> None:
        nonlocal macs_total
        bsz, c_out, l_out = out.shape
        k_sz = mod.kernel_size[0]
        c_in_g = mod.in_channels // mod.groups
        macs_total += int(bsz * c_out * l_out * c_in_g * k_sz)

    def _linear_hk(mod: nn.Linear, inp: Any, out: torch.Tensor) -> None:
        nonlocal macs_total
        n_el = int(out.numel() // max(1, mod.out_features))
        macs_total += int(n_el * mod.in_features * mod.out_features)

    def _mha_hk(mod: nn.MultiheadAttention, inp: tuple[torch.Tensor, ...], out: Any) -> None:
        nonlocal macs_total
        # Query/Key/Value + Out linear projections (`4 * L * E * E`) + QK^T & Attn*V (`2 * B * L_q * L_k * E`)
        q = inp[0]
        k = inp[1] if len(inp) > 1 and inp[1] is not None else q
        if mod.batch_first:
            bsz, l_q, emb = q.shape
            l_k = k.shape[1]
        else:
            l_q, bsz, emb = q.shape
            l_k = k.shape[0]
        proj_macs = int(bsz * (2 * l_q + 2 * l_k) * emb * emb)
        attn_macs = int(2 * bsz * l_q * l_k * emb)
        macs_total += proj_macs + attn_macs

    mha_children: set[int] = set()
    for m in model.modules():
        if isinstance(m, nn.MultiheadAttention):
            handles.append(m.register_forward_hook(_mha_hk))
            for sub in m.modules():
                if sub is not m:
                    mha_children.add(id(sub))

    for m in model.modules():
        if id(m) in mha_children:
            continue
        if isinstance(m, nn.Conv1d):
            handles.append(m.register_forward_hook(_conv1d_hk))
        elif isinstance(m, nn.Linear):
            handles.append(m.register_forward_hook(_linear_hk))

    try:
        with torch.inference_mode():
            forward_fn()
    finally:
        for h in handles:
            h.remove()

    n_params = sum(p.numel() for p in model.parameters())
    param_bytes = sum(p.numel() * p.element_size() for p in model.parameters())
    buf_bytes = sum(b.numel() * b.element_size() for b in model.buffers())
    return {
        "params": int(n_params),
        "size_bytes": int(param_bytes + buf_bytes),
        "macs": int(macs_total),
        "flops": int(2 * macs_total),
    }


def compute_stage3_6_complexity_accounting(bundle: Stage36DeploymentBundle) -> dict[str, Any]:
    """Compute exact per-branch parameter counts, model memory, forward MACs/FLOPs, and DSP ops."""
    f0 = sorted(bundle.folds.keys())[0]
    fb = bundle.folds[f0]
    dev = bundle.device

    eeg_1 = torch.zeros((1, 640, 6), device=dev, dtype=torch.float32)
    slow_1 = torch.zeros((1, 640, 9), device=dev, dtype=torch.float32)
    fast_1 = torch.zeros((1, 640, 12), device=dev, dtype=torch.float32)
    hi_1 = torch.ones((1,), device=dev, dtype=torch.float32)

    m_h1b = next(iter(fb.h1b_models.values()))
    h1b_single = estimate_ref_c_h1b_model_macs(m_h1b)
    h1b_bytes_single = sum(p.numel() * p.element_size() for p in m_h1b.parameters()) + sum(
        b.numel() * b.element_size() for b in m_h1b.buffers()
    )

    m_bieeg = next(iter(fb.bieeg_models.values()))
    bieeg_single = _hook_module_macs(m_bieeg, lambda: m_bieeg(eeg_1))

    m_m1v2 = next(iter(fb.m1v2_models.values()))
    m1v2_single = _hook_module_macs(m_m1v2, lambda: m_m1v2(slow_1, fast_1, has_imu=hi_1))

    m_wj = next(iter(fb.warmjoint_models.values()))
    wj_single = _hook_module_macs(m_wj, lambda: m_wj(eeg_1, slow_1, fast_1, has_imu=hi_1))

    # RichEEG96: 96-dim scaler + 3 linear heads (4*96 + 1*96 + 1*96 = 576 MACs; 96*2 + 576 + 6 = 774 floats)
    rich_params = int(fb.non_neural.rich_c4_coef.size + fb.non_neural.rich_c4_intercept.size
                      + fb.non_neural.rich_ch_coef.size + fb.non_neural.rich_ch_intercept.size
                      + fb.non_neural.rich_ce_coef.size + fb.non_neural.rich_ce_intercept.size
                      + fb.non_neural.rich_scaler_mean.size + fb.non_neural.rich_scaler_scale.size)
    rich_linear_macs = int(4 * 96 + 1 * 96 + 1 * 96)

    nh = len(bundle.h1b_seeds)
    nj = len(bundle.joint_seeds)

    branches = {
        "H1b_RefCAAD": {
            "n_seeds_active_per_window": nh,
            "params_per_seed": h1b_single["n_total_params"],
            "active_params_per_window": nh * h1b_single["n_total_params"],
            "active_weight_mb": round((nh * h1b_bytes_single) / (1024.0 ** 2), 4),
            "macs_per_seed": h1b_single["total_model_macs_per_window"],
            "macs_per_window": nh * h1b_single["total_model_macs_per_window"],
            "flops_per_window": nh * h1b_single["total_model_flops_per_window"],
        },
        "BiEEG_BilateralSpatialEEGNet": {
            "n_seeds_active_per_window": nj,
            "params_per_seed": bieeg_single["params"],
            "active_params_per_window": nj * bieeg_single["params"],
            "active_weight_mb": round((nj * bieeg_single["size_bytes"]) / (1024.0 ** 2), 4),
            "macs_per_seed": bieeg_single["macs"],
            "macs_per_window": nj * bieeg_single["macs"],
            "flops_per_window": nj * bieeg_single["flops"],
        },
        "M1v2_DualPathCausalIMUTCN": {
            "n_seeds_active_per_window": nj,
            "params_per_seed": m1v2_single["params"],
            "active_params_per_window": nj * m1v2_single["params"],
            "active_weight_mb": round((nj * m1v2_single["size_bytes"]) / (1024.0 ** 2), 4),
            "macs_per_seed": m1v2_single["macs"],
            "macs_per_window": nj * m1v2_single["macs"],
            "flops_per_window": nj * m1v2_single["flops"],
        },
        "WarmJoint_JointTemporalCrossModalNet": {
            "n_seeds_active_per_window": nj,
            "params_per_seed": wj_single["params"],
            "active_params_per_window": nj * wj_single["params"],
            "active_weight_mb": round((nj * wj_single["size_bytes"]) / (1024.0 ** 2), 4),
            "macs_per_seed": wj_single["macs"],
            "macs_per_window": nj * wj_single["macs"],
            "flops_per_window": nj * wj_single["flops"],
        },
        "RichEEG96_LinearHeads": {
            "n_seeds_active_per_window": 1,
            "params_per_seed": rich_params,
            "active_params_per_window": rich_params,
            "active_weight_mb": round((rich_params * 8) / (1024.0 ** 2), 6),
            "macs_per_seed": rich_linear_macs,
            "macs_per_window": rich_linear_macs,
            "flops_per_window": 2 * rich_linear_macs,
        },
    }

    tot_active_params = sum(b["active_params_per_window"] for b in branches.values())
    tot_active_mb = sum(b["active_weight_mb"] for b in branches.values())
    tot_model_macs = sum(b["macs_per_window"] for b in branches.values())
    tot_model_flops = sum(b["flops_per_window"] for b in branches.values())
    n_loaded_folds = len(bundle.folds)

    # Analytical DSP operations (strictly separated from neural MACs/FLOPs!)
    base_dsp = estimate_dsp_ops_per_10s_window()
    # Add IMU causal DSP (~1,206 samples/10s * [3-ch 1Hz biquad + 7-ch 20Hz biquad + kinematics] + 640 ZOH/world-yaw)
    imu_dsp_ops = int(1206 * (3 * 5 + 7 * 5 + 25) + 640 * 12)
    # Add RichEEG96 DSP (6-ch 640-pt rFFT + 4x 160-pt rFFT + 6x6 corrcoef)
    richeeg_dsp_ops = int(6 * 5 * 640 * np.log2(640) + 4 * 6 * 5 * 160 * np.log2(160) + 36 * 640)
    total_dsp_ops = int(base_dsp["total_estimated_dsp_ops_per_10s"] + imu_dsp_ops + richeeg_dsp_ops)

    # Ring-buffer footprint & PCIe transfer per 10s window
    ring_cap = int(round(35.0 * 64))
    ring_bytes = int(ring_cap * (6 + 4 * 8 + 9 + 12) * 4)
    h2d_bytes_per_window = int((640 * 6 + 4 * 640 * 8 + 640 * 9 + 640 * 12 + 1) * 4 + 4 * 8)

    return {
        "runtime_identity": RUNTIME_IDENTITY,
        "fold_policy": bundle.fold_policy,
        "n_loaded_folds_in_memory": n_loaded_folds,
        "branches": branches,
        "neural_and_linear_model_totals_per_window": {
            "active_params_per_window": int(tot_active_params),
            "total_loaded_params_across_folds": int(tot_active_params * n_loaded_folds),
            "active_single_fold_weight_mb": round(tot_active_mb, 4),
            "total_loaded_weight_mb_across_folds": round(tot_active_mb * n_loaded_folds, 4),
            "total_model_macs_per_10s_window": int(tot_model_macs),
            "total_model_flops_per_10s_window": int(tot_model_flops),
            "realtime_steady_state_model_mflops_per_sec_at_5s_hop": round((tot_model_flops / 5.0) / 1e6, 4),
        },
        "dsp_operations_per_10s_window_separate_from_neural": {
            **base_dsp,
            "imu_kinematics_iir_zoh_ops": imu_dsp_ops,
            "richeeg96_fft_connectivity_ops": richeeg_dsp_ops,
            "total_estimated_multimodal_dsp_ops_per_10s": total_dsp_ops,
            "realtime_steady_state_dsp_mops_per_sec_at_5s_hop": round((total_dsp_ops / 5.0) / 1e6, 4),
        },
        "memory_and_transfer_accounting": {
            "ring_buffers_allocated_kb": round(ring_bytes / 1024.0, 2),
            "host_to_device_bytes_per_window_on_cuda": h2d_bytes_per_window,
            "host_to_device_kb_per_sec_at_5s_hop": round((h2d_bytes_per_window / 5.0) / 1024.0, 3),
        },
    }


def generate_stage3_6_benchmark_charts(
    out_dir: str | Path,
    *,
    scientific: dict[str, Any],
    negative_controls: dict[str, Any] | None,
    latency: dict[str, Any],
    resource_samples: Sequence[dict[str, Any]],
    decisions: Sequence[Stage36DecisionEvent],
) -> list[str]:
    """Render PNG + SVG benchmark figures into `out_dir / 'charts'`."""
    cdir = Path(out_dir) / "charts"
    cdir.mkdir(parents=True, exist_ok=True)
    saved: list[str] = []

    plt.rcParams.update({
        "font.size": 9,
        "axes.titlesize": 10,
        "axes.labelsize": 9,
        "figure.dpi": 140,
    })

    def _save(fig: plt.Figure, stem: str) -> None:
        for ext in ("png", "svg"):
            p = cdir / f"{stem}.{ext}"
            fig.savefig(p, bbox_inches="tight")
            saved.append(str(p.relative_to(Path(out_dir))))
        plt.close(fig)

    sci_main = scientific.get("valid_imu_windows") or scientific.get("all_windows", {})
    if sci_main.get("n_windows", 0) == 0:
        sci_main = scientific.get("all_windows", {})

    # 1. Accuracy by Branch & Negative Controls
    if sci_main.get("branches"):
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.2))
        br = sci_main["branches"]
        b_labels = list(br.keys())
        b_accs = [100.0 * float(br[k]["acc_10s"]) for k in b_labels]
        colors = ["#1b5e20" if k == "STAGE3_6_FULL_FACTORIZED" else "#1976d2" for k in b_labels]
        y_pos = np.arange(len(b_labels))
        ax1.barh(y_pos, b_accs, color=colors, alpha=0.88)
        ax1.axvline(25.0, color="#b71c1c", linestyle="--", linewidth=1.0, label="25% Uniform Chance")
        ax1.set_yticks(y_pos)
        ax1.set_yticklabels(b_labels)
        ax1.invert_yaxis()
        ax1.set_xlabel("10s Window Accuracy (%)")
        ax1.set_title("Stage 3.6 Branch & Ensemble Accuracy")
        ax1.legend(loc="lower right", fontsize=8)
        for yi, v in enumerate(b_accs):
            ax1.text(v + 0.4, yi, f"{v:.2f}%", va="center", fontsize=8)
        ax1.set_xlim(0, max(65.0, max(b_accs) + 8.0))

        if negative_controls and negative_controls.get("controls"):
            ctrls = negative_controls["controls"]
            c_keys = [k for k in ctrls.keys() if k != "full_stack_recording_perm_20"]
            c_vals = [100.0 * float(ctrls[k]["acc_10s"]) for k in c_keys]
            if "full_stack_recording_perm_20" in ctrls:
                c_keys.append("recording_perm_20_floor")
                c_vals.append(100.0 * float(ctrls["full_stack_recording_perm_20"]["floor_acc_10s_mean"]))
            yp2 = np.arange(len(c_keys))
            c_cols = ["#1b5e20" if k == "real" else "#546e7a" for k in c_keys]
            ax2.barh(yp2, c_vals, color=c_cols, alpha=0.88)
            ax2.axvline(25.0, color="#b71c1c", linestyle="--", linewidth=1.0)
            ax2.set_yticks(yp2)
            ax2.set_yticklabels(c_keys)
            ax2.invert_yaxis()
            ax2.set_xlabel("Full-Stack 10s Accuracy (%)")
            ax2.set_title("Complete-Pipeline Negative Controls")
            for yi, v in enumerate(c_vals):
                ax2.text(v + 0.4, yi, f"{v:.2f}%", va="center", fontsize=8)
            ax2.set_xlim(0, max(65.0, max(c_vals) + 8.0))
        else:
            ax2.text(0.5, 0.5, "Negative controls not run in this mode", ha="center", va="center")
            ax2.set_axis_off()
        fig.tight_layout()
        _save(fig, "chart_accuracy_branches_and_controls")

    # 2. Temporal Horizon & Window Position Profile
    if sci_main.get("per_window_position") and sci_main.get("temporal_aggregation"):
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.0, 4.0))
        pwp = sci_main["per_window_position"]
        xs = [r["window_span_sec"] for r in pwp]
        ax1.plot(xs, [100.0 * r["acc_10s_full"] for r in pwp], "o-", lw=2.0, color="#1b5e20", label="Stage 3.6 Full")
        ax1.plot(xs, [100.0 * r["acc_10s_h1b"] for r in pwp], "s--", lw=1.5, color="#1976d2", label="H1b 3-Seed")
        ax1.plot(xs, [100.0 * r["acc_10s_af_ens"] for r in pwp], "^:", lw=1.5, color="#ef6c00", label="Audio-Free Ens")
        ax1.axhline(25.0, color="#b71c1c", ls="--", lw=1.0)
        ax1.set_ylabel("10s Window Accuracy (%)")
        ax1.set_xlabel("Window Span Within 30s Trial")
        ax1.set_title("Accuracy by Window Position")
        ax1.grid(alpha=0.3)
        ax1.legend(fontsize=8)

        by_rule = sci_main["temporal_aggregation"]["by_rule"]
        h_keys = ["10s", "15s", "20s", "25s", "30s"]
        for rname, style in (
            ("stage3_6_overlap_logprob", "o-"),
            ("cumulative_sum_logits", "s--"),
            ("non_overlapping_logprob", "^-."),
            ("ewma_logprob", "d:"),
        ):
            rdict = by_rule.get(rname, {})
            present_h = [h for h in h_keys if h in rdict]
            if present_h:
                ax2.plot(present_h, [100.0 * float(rdict[h]) for h in present_h], style, lw=1.7, label=rname)
        ax2.set_ylabel("Aggregated Trial Accuracy (%)")
        ax2.set_xlabel("Elapsed Trial Horizon")
        ax2.set_title("Online Multi-Window Aggregation (10s..30s)")
        ax2.grid(alpha=0.3)
        ax2.legend(fontsize=8)
        fig.tight_layout()
        _save(fig, "chart_temporal_horizon_and_position")

    # 3. 4x4 Confusion Matrix & 10-Bin Reliability Diagram
    if sci_main.get("confusion_matrix_4x4") and sci_main.get("calibration"):
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.2))
        cmat = np.asarray(sci_main["confusion_matrix_4x4"], dtype=np.float64)
        row_sums = np.maximum(cmat.sum(axis=1, keepdims=True), 1.0)
        cm_norm = 100.0 * cmat / row_sums
        im = ax1.imshow(cm_norm, cmap="Blues", vmin=0.0, vmax=max(50.0, float(np.max(cm_norm))))
        spk_lbls = ["S1 (L-Out)", "S2 (L-In)", "S3 (R-In)", "S4 (R-Out)"]
        ax1.set_xticks(range(4))
        ax1.set_xticklabels(spk_lbls, rotation=20)
        ax1.set_yticks(range(4))
        ax1.set_yticklabels(spk_lbls)
        ax1.set_xlabel("Predicted Speaker")
        ax1.set_ylabel("True Attended Speaker")
        ax1.set_title("Canonical 4-Speaker Confusion Matrix (%)")
        for i in range(4):
            for j in range(4):
                ax1.text(j, i, f"{cm_norm[i, j]:.1f}%\n({int(cmat[i, j])})", ha="center", va="center", fontsize=7.5)
        fig.colorbar(im, ax=ax1, fraction=0.046, pad=0.04)

        bins = sci_main["calibration"].get("reliability_bins", [])
        valid_b = [b for b in bins if b["count"] > 0]
        ax2.plot([0, 1], [0, 1], "k--", lw=1.0, label="Perfect Calibration")
        if valid_b:
            confs = [b["mean_confidence"] for b in valid_b]
            accs = [b["empirical_accuracy"] for b in valid_b]
            ax2.plot(confs, accs, "o-", color="#1b5e20", lw=2.0, label=f"Stage 3.6 (ECE={sci_main['calibration']['ece_10bin']:.4f})")
        ax2.set_xlim(0.2, 1.0)
        ax2.set_ylim(0.0, 1.0)
        ax2.set_xlabel("Mean Predicted Confidence")
        ax2.set_ylabel("Empirical Accuracy")
        ax2.set_title("10-Bin Reliability Diagram")
        ax2.grid(alpha=0.3)
        ax2.legend(loc="upper left", fontsize=8)
        fig.tight_layout()
        _save(fig, "chart_confusion_and_calibration")

    # 4. 25-Stage Latency Breakdown & End-to-End CDF
    if latency.get("stage_breakdown_all") and decisions:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 6.2))
        srows = [r for r in latency["stage_breakdown_all"] if r["stage"] in STAGE3_6_LATENCY_SPAN_KEYS]
        s_names = [r["stage"][:-3] for r in srows]
        s_means = [float(r["mean_ms"]) for r in srows]
        s_p95s = [float(r["p95_ms"]) for r in srows]
        yp = np.arange(len(s_names))
        ax1.barh(yp - 0.18, s_means, height=0.35, color="#1976d2", label="Mean (ms)")
        ax1.barh(yp + 0.18, s_p95s, height=0.35, color="#ef6c00", alpha=0.85, label="P95 (ms)")
        ax1.set_yticks(yp)
        ax1.set_yticklabels(s_names, fontsize=7.5)
        ax1.invert_yaxis()
        ax1.set_xlabel("Stage Duration (ms)")
        ax1.set_title("25-Stage End-to-End Latency Breakdown")
        ax1.grid(axis="x", alpha=0.3)
        ax1.legend(fontsize=8)

        e2e_vals = np.sort([float(d.end_to_end_window_latency_ms) for d in decisions])
        cdf = np.arange(1, len(e2e_vals) + 1) / float(len(e2e_vals))
        ax2.plot(e2e_vals, 100.0 * cdf, color="#1b5e20", lw=2.0)
        ax2.axvline(float(np.percentile(e2e_vals, 95)), color="#ef6c00", ls="--", lw=1.2, label=f"P95 = {np.percentile(e2e_vals, 95):.2f} ms")
        ax2.set_xlabel("End-to-End Window Latency (ms)")
        ax2.set_ylabel("Cumulative Percentile (%)")
        ax2.set_title("End-to-End Window Latency Empirical CDF")
        ax2.grid(alpha=0.3)
        ax2.legend(fontsize=8)
        fig.tight_layout()
        _save(fig, "chart_latency_breakdown_25stages")

    # 5. Resource, Power & Queue Depth Timeseries
    if resource_samples or decisions:
        fig, axes = plt.subplots(2, 2, figsize=(11.5, 5.8))
        if resource_samples:
            ts = [float(s["elapsed_sec"]) for s in resource_samples]
            pcpu = [float(s["proc_cpu_pct"]) for s in resource_samples]
            pram = [float(s["proc_rss_mb"]) for s in resource_samples]
            axes[0, 0].plot(ts, pcpu, color="#1976d2", lw=1.4, label="Process CPU %")
            axes[0, 0].set_xlabel("Elapsed (s)")
            axes[0, 0].set_ylabel("CPU (%)")
            axes[0, 0].set_title("CPU Utilization Over Time")
            axes[0, 0].grid(alpha=0.3)

            axes[0, 1].plot(ts, pram, color="#6a1b9a", lw=1.4, label="Process RSS (MB)")
            gmem_pts = [(float(s["elapsed_sec"]), float(s["gpu_mem_mb"])) for s in resource_samples if s.get("gpu_mem_mb", "") != ""]
            if gmem_pts:
                axes[0, 1].plot([x[0] for x in gmem_pts], [x[1] for x in gmem_pts], color="#00838f", lw=1.4, label="GPU VRAM (MB)")
            axes[0, 1].set_xlabel("Elapsed (s)")
            axes[0, 1].set_ylabel("Memory (MB)")
            axes[0, 1].set_title("RAM / VRAM Footprint Over Time")
            axes[0, 1].legend(fontsize=8)
            axes[0, 1].grid(alpha=0.3)

            pwr_pts = [
                (float(s["elapsed_sec"]), float(s["total_measured_power_w"]))
                for s in resource_samples
                if s.get("total_measured_power_w", "") != ""
            ]
            if pwr_pts:
                axes[1, 0].plot([x[0] for x in pwr_pts], [x[1] for x in pwr_pts], color="#c62828", lw=1.4)
                axes[1, 0].set_ylabel("Measured Power (W)")
            else:
                axes[1, 0].text(0.5, 0.5, "Hardware Power Telemetry Unavailable\n(Zero TDP Fabrication)", ha="center", va="center")
            axes[1, 0].set_xlabel("Elapsed (s)")
            axes[1, 0].set_title("Hardware Power Draw Over Time")
            axes[1, 0].grid(alpha=0.3)

        if decisions:
            evs_s = sorted(decisions, key=lambda d: int(d.window_seq_id))
            w_ids = [int(d.window_seq_id) for d in evs_s]
            q_d = [int(d.queue_depth_at_enqueue) for d in evs_s]
            axes[1, 1].step(w_ids, q_d, where="post", color="#2e7d32", lw=1.5)
            axes[1, 1].set_xlabel("Window Sequence ID")
            axes[1, 1].set_ylabel("Queue Depth at Enqueue")
            axes[1, 1].set_title("Bounded Inference Queue Occupancy")
            axes[1, 1].grid(alpha=0.3)

        fig.tight_layout()
        _save(fig, "chart_resource_and_queue_timeseries")

    return saved


__all__ = [
    "ParityGateFailureError",
    "cluster_bootstrap_ci",
    "compute_stage3_6_complexity_accounting",
    "evaluate_raw_stream_parity_gate",
    "evaluate_stage3_6_full_stack_negative_controls",
    "evaluate_stage3_6_scientific_suite",
    "generate_stage3_6_benchmark_charts",
    "summarize_stage3_6_latencies_and_realtime",
]
