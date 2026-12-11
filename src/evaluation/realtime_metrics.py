"""Scientific, probabilistic/calibration, statistical significance, and latency metrics for H1b deployment."""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.optimize import minimize_scalar
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

from src.evaluation.information_screen import _softmax_np, compute_prob_metrics


def _slots_to_canonical_logits(logits: np.ndarray, spk_of_slot: np.ndarray) -> np.ndarray:
    """Invert slot permutation `spk_of_slot` (N, 4) so column `c` corresponds to canonical speaker `c`."""
    n, k = logits.shape
    canon = np.zeros_like(logits, dtype=np.float64)
    rows = np.arange(n)[:, None]
    canon[rows, spk_of_slot] = logits
    return canon


def compute_scientific_performance(
    logits: np.ndarray,
    true_slot: np.ndarray,
    spk_of_slot: np.ndarray,
    subjects: np.ndarray,
    trial_ids: np.ndarray,
    win_pos_in_trial: np.ndarray | None = None,
    zero_eeg_preds: np.ndarray | None = None,
    n_classes: int = 4,
) -> dict[str, Any]:
    """Compute Group A metrics: 10s window, per-subject, per-speaker, confusion, and cumulative 10..30s trial accuracy."""
    lg = np.asarray(logits, dtype=np.float64)
    y_slot = np.asarray(true_slot, dtype=np.int64)
    perm = np.asarray(spk_of_slot, dtype=np.int64)
    subj = np.asarray(subjects, dtype=np.int64)
    tids = np.asarray(trial_ids, dtype=np.int64)
    n = len(y_slot)

    pred_slot = np.argmax(lg, axis=1)
    true_spk = perm[np.arange(n), y_slot]
    pred_spk = perm[np.arange(n), pred_slot]
    labels_list = list(range(n_classes))

    acc_10s = float(accuracy_score(true_spk, pred_spk))
    present_spks = np.unique(true_spk)
    bal_acc = (
        float(np.mean([(pred_spk[true_spk == s] == s).mean() for s in present_spks]))
        if len(present_spks) > 0
        else 0.0
    )
    # Macro metrics use only classes present in the ground truth so absent classes cannot silently deflate recall.
    present_list = [int(s) for s in present_spks.tolist()]
    four_class_valid = len(present_list) == n_classes
    macro_p = float(precision_score(true_spk, pred_spk, labels=present_list, average="macro", zero_division=0))
    macro_r = float(recall_score(true_spk, pred_spk, labels=present_list, average="macro", zero_division=0))
    macro_f1 = float(f1_score(true_spk, pred_spk, labels=present_list, average="macro", zero_division=0))
    cm = confusion_matrix(true_spk, pred_spk, labels=labels_list).tolist()

    per_speaker: list[dict[str, Any]] = []
    for spk in labels_list:
        m = true_spk == spk
        per_speaker.append({
            "speaker": int(spk),
            "n_windows": int(m.sum()),
            "accuracy": float((pred_spk[m] == spk).mean()) if m.any() else 0.0,
            "pred_rate": float((pred_spk == spk).mean()),
        })

    per_subject: list[dict[str, Any]] = []
    n_beat_chance = 0
    n_beat_zero = 0
    for s in sorted(np.unique(subj).tolist()):
        m = subj == s
        s_acc = float((pred_slot[m] == y_slot[m]).mean())
        if s_acc > 1.0 / n_classes:
            n_beat_chance += 1
        row: dict[str, Any] = {
            "subject": int(s),
            "n_windows": int(m.sum()),
            "accuracy_10s": s_acc,
        }
        if zero_eeg_preds is not None:
            z_acc = float((np.asarray(zero_eeg_preds)[m] == y_slot[m]).mean())
            row["zero_eeg_acc"] = z_acc
            if s_acc > z_acc:
                n_beat_zero += 1
        per_subject.append(row)

    # Cumulative trial accuracy at 10s (pos 0), 15s (<=1), 20s (<=2), 25s (<=3), 30s (all / <=4)
    canon_lg = _slots_to_canonical_logits(lg, perm)
    if win_pos_in_trial is None:
        win_pos = np.zeros(n, dtype=np.int64)
        for t_u in np.unique(tids):
            idx_t = np.where(tids == t_u)[0]
            win_pos[idx_t] = np.arange(len(idx_t), dtype=np.int64)
    else:
        win_pos = np.asarray(win_pos_in_trial, dtype=np.int64)

    uniq_trials = np.unique(tids)
    cumulative_by_horizon: dict[str, float] = {}
    horizon_map = [(0, "10s"), (1, "15s"), (2, "20s"), (3, "25s"), (4, "30s")]
    for max_pos, label_sec in horizon_map:
        correct_t = 0
        valid_t = 0
        for t_u in uniq_trials:
            m_t = (tids == t_u) & (win_pos <= max_pos)
            if not np.any(m_t):
                continue
            agg_logit = canon_lg[m_t].sum(axis=0)
            t_true = int(true_spk[tids == t_u][0])
            if int(np.argmax(agg_logit)) == t_true:
                correct_t += 1
            valid_t += 1
        cumulative_by_horizon[label_sec] = float(correct_t / max(1, valid_t))

    # Full trial aggregation across all windows belonging to each trial
    trial_correct = 0
    for t_u in uniq_trials:
        m_t = tids == t_u
        agg_logit = canon_lg[m_t].sum(axis=0)
        if int(np.argmax(agg_logit)) == int(true_spk[m_t][0]):
            trial_correct += 1
    trial_30s_acc = float(trial_correct / max(1, len(uniq_trials)))

    return {
        "n_windows": int(n),
        "n_trials": int(len(uniq_trials)),
        "window_10s_accuracy": acc_10s,
        "balanced_accuracy": bal_acc,
        "classes_present": present_list,
        "four_class_metrics_valid": bool(four_class_valid),
        "macro_precision": macro_p,
        "macro_recall": macro_r,
        "macro_f1": macro_f1,
        "trial_30s_accuracy": trial_30s_acc,
        "cumulative_trial_accuracy": cumulative_by_horizon,
        "n_subjects_total": len(per_subject),
        "n_subjects_above_chance": int(n_beat_chance),
        "n_subjects_above_zero_eeg": int(n_beat_zero) if zero_eeg_preds is not None else None,
        "per_speaker": per_speaker,
        "per_subject": per_subject,
        "confusion_matrix_canonical": cm,
    }


def compute_probability_and_calibration_metrics(
    logits: np.ndarray,
    true_slot: np.ndarray,
    n_bins: int = 10,
) -> dict[str, Any]:
    """Compute Group B metrics: NLL (nats), CE (bits), skill, Brier, entropy, max-prob, ECE, reliability bins."""
    lg = np.asarray(logits, dtype=np.float64)
    y = np.asarray(true_slot, dtype=np.int64)
    n = len(y)
    probs = _softmax_np(lg)
    p_clip = np.clip(probs, 1e-12, 1.0)
    p_true = p_clip[np.arange(n), y]

    nll_nats = float(-np.mean(np.log(p_true)))
    base = compute_prob_metrics(lg, y)
    entropy_bits = float(np.mean(-np.sum(probs * np.log2(p_clip), axis=1)))
    max_probs = np.max(probs, axis=1)
    preds = np.argmax(lg, axis=1)
    correct = (preds == y).astype(np.float64)

    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    bins_table: list[dict[str, Any]] = []
    for b in range(n_bins):
        lo, hi = float(edges[b]), float(edges[b + 1])
        if b == 0:
            m = (max_probs >= lo) & (max_probs <= hi)
        else:
            m = (max_probs > lo) & (max_probs <= hi)
        cnt = int(m.sum())
        if cnt > 0:
            b_conf = float(max_probs[m].mean())
            b_acc = float(correct[m].mean())
            gap = abs(b_acc - b_conf)
            ece += (cnt / max(1, n)) * gap
        else:
            b_conf, b_acc, gap = 0.0, 0.0, 0.0
        bins_table.append({
            "bin": b,
            "low": round(lo, 2),
            "high": round(hi, 2),
            "count": cnt,
            "mean_confidence": round(b_conf, 6),
            "empirical_accuracy": round(b_acc, 6),
            "abs_calibration_gap": round(gap, 6),
        })

    return {
        "nll_nats": nll_nats,
        "ce_bits": base["ce_bits"],
        "skill_bits_vs_uniform": base["skill_bits"],
        "brier_score": base["brier_score"],
        "ece_10bin": float(ece),
        "mean_prediction_entropy_bits": entropy_bits,
        "mean_max_probability": float(np.mean(max_probs)),
        "reliability_diagram_bins": bins_table,
    }


def fit_temperature_scaling(cal_logits: np.ndarray, cal_true_slot: np.ndarray) -> float:
    """Fit post-hoc temperature T > 0 minimizing NLL on a content-disjoint calibration split."""
    lg = np.asarray(cal_logits, dtype=np.float64)
    y = np.asarray(cal_true_slot, dtype=np.int64)
    n = len(y)

    def _obj(temp: float) -> float:
        probs = _softmax_np(lg / max(temp, 1e-3))
        p_true = np.clip(probs[np.arange(n), y], 1e-12, 1.0)
        return float(-np.mean(np.log(p_true)))

    res = minimize_scalar(_obj, bounds=(0.05, 10.0), method="bounded")
    return float(res.x)


def compute_statistical_significance(
    logits: np.ndarray,
    true_slot: np.ndarray,
    spk_of_slot: np.ndarray,
    subjects: np.ndarray,
    trial_ids: np.ndarray,
    content_tids: np.ndarray,
    control_preds: dict[str, np.ndarray] | None = None,
    *,
    n_perm: int = 5000,
    n_boot: int = 2000,
    seed: int = 42,
) -> dict[str, Any]:
    """Compute Group C significance tests: 5,000 trial-blocked permutations & 2,000 content-cluster bootstrap CIs."""
    lg = np.asarray(logits, dtype=np.float64)
    y_slot = np.asarray(true_slot, dtype=np.int64)
    perm = np.asarray(spk_of_slot, dtype=np.int64)
    subj = np.asarray(subjects, dtype=np.int64)
    tids = np.asarray(trial_ids, dtype=np.int64)
    ctids = np.asarray(content_tids)
    n = len(y_slot)

    pred_slot = np.argmax(lg, axis=1)
    pred_spk = perm[np.arange(n), pred_slot]
    true_spk = perm[np.arange(n), y_slot]
    real_correct = (pred_slot == y_slot).astype(np.float64)
    obs_acc_window_weighted = float(real_correct.mean())

    # 1. Trial-blocked, subject-stratified permutation test against chance
    uniq_trials = np.unique(tids)
    trial_to_win = [np.where(tids == t)[0] for t in uniq_trials]
    trial_subj = np.array([int(subj[idx[0]]) for idx in trial_to_win], dtype=np.int64)
    trial_true_spk = np.array([int(true_spk[idx[0]]) for idx in trial_to_win], dtype=np.int64)
    trial_pred_counts = np.zeros((len(uniq_trials), 4), dtype=np.float64)
    trial_lens = np.array([len(idx) for idx in trial_to_win], dtype=np.float64)
    for ti, idx in enumerate(trial_to_win):
        for c in range(4):
            trial_pred_counts[ti, c] = float(np.sum(pred_spk[idx] == c))

    subj_trial_groups = [np.where(trial_subj == s)[0] for s in np.unique(trial_subj)]
    n_permutable = int(sum(len(g) for g in subj_trial_groups if len(g) >= 2))
    perm_scheme = "subject_stratified"
    if n_permutable < 0.5 * len(uniq_trials):
        # Subject-stratified shuffling is degenerate when most subjects have a single trial.
        subj_trial_groups = [np.arange(len(uniq_trials))]
        perm_scheme = "global_trial_fallback"
    rng = np.random.default_rng(seed)
    null_accs = np.empty(n_perm, dtype=np.float64)
    tot_w = float(trial_lens.sum())
    t_arange = np.arange(len(uniq_trials))
    for b in range(n_perm):
        perm_t_spk = np.empty_like(trial_true_spk)
        for s_t_idx in subj_trial_groups:
            perm_t_spk[s_t_idx] = rng.permutation(trial_true_spk[s_t_idx])
        null_accs[b] = trial_pred_counts[t_arange, perm_t_spk].sum() / max(1.0, tot_w)

    p_vs_chance = float((1 + np.sum(null_accs >= obs_acc_window_weighted)) / (n_perm + 1))

    # 2. Content-group cluster bootstrap 95% CI for accuracy
    uniq_c = np.unique(ctids)
    n_g = len(uniq_c)
    c_means_real = np.array([real_correct[ctids == u].mean() for u in uniq_c], dtype=np.float64)
    obs_acc_group_weighted = float(c_means_real.mean())
    picks = rng.integers(0, n_g, size=(n_boot, n_g))
    boot_real = c_means_real[picks].mean(axis=1)

    # 3. Paired content-cluster sign-flip permutation test & bootstrap CI vs each negative control.
    # Group-level estimand: equal-weight mean of per-content-group accuracy differences, used consistently
    # for the observed delta, bootstrap CI and sign-flip null.
    paired_controls: dict[str, Any] = {}
    if control_preds:
        for cname, c_pred_slot in control_preds.items():
            ctrl_ok = (np.asarray(c_pred_slot, dtype=np.int64) == y_slot).astype(np.float64)
            c_means_ctrl = np.array([ctrl_ok[ctids == u].mean() for u in uniq_c], dtype=np.float64)
            diff_g = c_means_real - c_means_ctrl
            obs_delta = float(diff_g.mean())
            obs_delta_window_weighted = float(real_correct.mean() - ctrl_ok.mean())

            boot_d = diff_g[picks].mean(axis=1)
            # Paired cluster sign-flip permutation test (n_perm replicates)
            signs = rng.choice(np.array([-1.0, 1.0]), size=(n_perm, n_g))
            null_deltas = (signs * diff_g[None, :]).mean(axis=1)
            p_paired = float((1 + np.sum(null_deltas >= obs_delta)) / (n_perm + 1))
            paired_controls[cname] = {
                "control_acc": float(ctrl_ok.mean()),
                "delta_acc": obs_delta,
                "delta_acc_window_weighted": obs_delta_window_weighted,
                "ci_low": float(np.percentile(boot_d, 2.5)),
                "ci_high": float(np.percentile(boot_d, 97.5)),
                "p_value_paired_cluster_perm": p_paired,
            }

    return {
        "n_perm": int(n_perm),
        "n_boot": int(n_boot),
        "n_trials": int(len(uniq_trials)),
        "n_content_groups": int(n_g),
        "n_distinct_sign_flip_configs": int(2 ** min(n_g, 62)),
        "inference_reliable": bool(n_g >= 20),
        "inference_note": (
            "OK" if n_g >= 20 else f"Only {n_g} content groups (<20): CIs and p-values are not reliable."
        ),
        "observed_10s_acc": obs_acc_group_weighted,
        "observed_10s_acc_window_weighted": obs_acc_window_weighted,
        "acc_ci_low": float(np.percentile(boot_real, 2.5)),
        "acc_ci_high": float(np.percentile(boot_real, 97.5)),
        "trial_blocked_perm_vs_chance": {
            "scheme": perm_scheme,
            "null_mean": float(null_accs.mean()),
            "null_std": float(null_accs.std()),
            "null_p95": float(np.percentile(null_accs, 95)),
            "null_p99": float(np.percentile(null_accs, 99)),
            "p_value": p_vs_chance,
        },
        "paired_vs_controls": paired_controls,
    }


def summarize_stage_latencies(
    window_records: list[dict[str, float]],
    stage_keys: tuple[str, ...],
    cadence_budget_ms: float = 5000.0,
    acquisition_window_ms: float = 10000.0,
) -> dict[str, Any]:
    """Compute Group D stage latency percentiles, RTF, throughput, first-decision delay, and 5s deadline check."""
    if not window_records:
        return {"rows": [], "passes_p95_5s_gate": False}

    rows: list[dict[str, Any]] = []
    for k in stage_keys:
        vals = np.array([float(r.get(k, 0.0)) for r in window_records], dtype=np.float64)
        rows.append({
            "stage": k,
            "count": int(len(vals)),
            "mean_ms": round(float(np.mean(vals)), 4),
            "median_ms": round(float(np.percentile(vals, 50)), 4),
            "p90_ms": round(float(np.percentile(vals, 90)), 4),
            "p95_ms": round(float(np.percentile(vals, 95)), 4),
            "p99_ms": round(float(np.percentile(vals, 99)), 4),
            "max_ms": round(float(np.max(vals)), 4),
        })

    tot = np.array([float(r["total_window_processing_ms"]) for r in window_records], dtype=np.float64)
    p95_tot = float(np.percentile(tot, 95))
    mean_tot = float(np.mean(tot))
    misses = int(np.sum(tot > cadence_budget_ms))
    first_comp = float(tot[0])
    return {
        "rows": rows,
        "n_predictions": int(len(tot)),
        "cadence_budget_ms": float(cadence_budget_ms),
        "mean_processing_ms": round(mean_tot, 4),
        "p95_processing_ms": round(p95_tot, 4),
        "max_processing_ms": round(float(np.max(tot)), 4),
        "mean_throughput_pred_per_sec": round(1000.0 / max(1e-6, mean_tot), 3),
        "realtime_factor_mean": round(mean_tot / cadence_budget_ms, 6),
        "realtime_factor_p95": round(p95_tot / cadence_budget_ms, 6),
        "deadline_miss_count": misses,
        "deadline_miss_pct": round(100.0 * misses / max(1, len(tot)), 4),
        "passes_p95_5s_gate": bool(p95_tot < cadence_budget_ms),
        "first_window_acquisition_delay_ms": float(acquisition_window_ms),
        "first_window_computation_ms": round(first_comp, 4),
        "first_decision_total_ms": round(acquisition_window_ms + first_comp, 4),
    }
