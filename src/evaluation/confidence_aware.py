"""CONF-001: Confidence estimation, temperature scaling, grouped conformal prediction,
and selective-prediction evaluation utilities for EEG-only AAD.
"""
from __future__ import annotations

import math
from typing import Any, Callable, Sequence

import numpy as np
from scipy.optimize import minimize_scalar

from src.evaluation.metrics import compute_classification_metrics

EPS = 1e-12


def softmax_stable(logits: np.ndarray) -> np.ndarray:
    """Numerically stable row-wise softmax over (N, K) logits."""
    z = np.asarray(logits, dtype=np.float64)
    z_shift = z - np.max(z, axis=-1, keepdims=True)
    exp_z = np.exp(z_shift)
    return exp_z / np.sum(exp_z, axis=-1, keepdims=True)


def score_msp(logits: np.ndarray) -> np.ndarray:
    """Maximum softmax probability: max_k p_k."""
    return np.max(softmax_stable(logits), axis=-1)


def score_margin(logits: np.ndarray) -> np.ndarray:
    """Top-two probability margin: p_(1) - p_(2)."""
    probs = softmax_stable(logits)
    sorted_p = np.sort(probs, axis=-1)[:, ::-1]
    return sorted_p[:, 0] - sorted_p[:, 1]


def score_neg_entropy(logits: np.ndarray, eps: float = EPS) -> np.ndarray:
    """Negative predictive Shannon entropy: sum_k p_k log(p_k + eps)."""
    probs = softmax_stable(logits)
    entropy = -np.sum(probs * np.log(probs + eps), axis=-1)
    return -entropy


def score_maxlogit_pnorm(
    logits: np.ndarray,
    p: float = 2.0,
    eps: float = EPS,
) -> np.ndarray:
    """MaxLogit-pNorm ranking score (Cattelan & Silva, 2023).

    Note: this is an uncalibrated ranking score, not a probability.
    """
    z = np.asarray(logits, dtype=np.float64)
    z_centered = z - np.mean(z, axis=-1, keepdims=True)
    num = np.max(z_centered, axis=-1)
    den = np.power(np.sum(np.power(np.abs(z_centered), p), axis=-1), 1.0 / p) + eps
    return num / den


def compute_nll(logits: np.ndarray, labels: np.ndarray, eps: float = EPS) -> float:
    """Mean cross-entropy negative log-likelihood."""
    probs = softmax_stable(logits)
    idx = np.arange(len(labels))
    p_true = np.clip(probs[idx, labels], eps, 1.0)
    return float(-np.mean(np.log(p_true)))


def fit_temperature(
    val_logits: np.ndarray,
    val_labels: np.ndarray,
    t_min: float = 0.05,
    t_max: float = 20.0,
) -> float:
    """Fit scalar temperature T > 0 by minimizing validation NLL."""
    z = np.asarray(val_logits, dtype=np.float64)
    y = np.asarray(val_labels, dtype=np.int64)

    def _obj(log_t: float) -> float:
        t_val = math.exp(log_t)
        return compute_nll(z / t_val, y)

    res = minimize_scalar(
        _obj,
        bounds=(math.log(t_min), math.log(t_max)),
        method="bounded",
        options={"xatol": 1e-5},
    )
    t_opt = float(math.exp(res.x))
    return float(np.clip(t_opt, t_min, t_max))


def apply_temperature(logits: np.ndarray, temperature: float) -> np.ndarray:
    """Scale logits by fitted positive temperature T."""
    if temperature <= 0.0:
        raise ValueError(f"Temperature must be > 0, got {temperature}")
    return np.asarray(logits, dtype=np.float64) / float(temperature)


def _deterministic_desc_order(probs: np.ndarray) -> np.ndarray:
    """Deterministic descending class order (smallest class index breaks ties)."""
    n, k = probs.shape
    order = np.empty((n, k), dtype=np.int64)
    tie_key = np.arange(k, dtype=np.int64)
    for i in range(n):
        order[i] = np.lexsort((tie_key, -probs[i]))
    return order


def nonconformity_thr(probs: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """THR/LAC nonconformity score: 1 - p_{i, y_i}."""
    idx = np.arange(len(labels))
    return 1.0 - probs[idx, labels]


def nonconformity_aps(probs: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """Deterministic APS nonconformity score: cumulative prob up to y's rank."""
    return nonconformity_raps(probs, labels, lam=0.0, k_reg=1)


def nonconformity_raps(
    probs: np.ndarray,
    labels: np.ndarray,
    lam: float = 0.01,
    k_reg: int = 1,
) -> np.ndarray:
    """Canonical deterministic RAPS nonconformity score.

    Score(x, y) = sum_{j=1}^{r_y} p_{(j)} + lam * max(0, r_y - k_reg),
    where r_y in {1..K} is the 1-indexed rank of y under deterministic tie-breaking.
    """
    probs = np.asarray(probs, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.int64)
    order = _deterministic_desc_order(probs)
    n, _ = probs.shape
    scores = np.empty(n, dtype=np.float64)
    for i in range(n):
        ord_i = order[i]
        rank_0 = int(np.where(ord_i == labels[i])[0][0])
        r_y = rank_0 + 1
        cum_p = float(np.sum(probs[i, ord_i[:r_y]]))
        penalty = float(lam) * max(0, r_y - int(k_reg))
        scores[i] = cum_p + penalty
    return scores


def aggregate_group_max_scores(
    window_scores: np.ndarray,
    groups: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute S_g = max_{w in g} s(x_{g,w}, y_{g,w}) per unique content group."""
    scores = np.asarray(window_scores, dtype=np.float64)
    grp = np.asarray(groups)
    unique_groups = np.unique(grp)
    group_max = np.array(
        [float(np.max(scores[grp == g])) for g in unique_groups],
        dtype=np.float64,
    )
    return unique_groups, group_max


def calibrate_grouped_conformal(
    cal_window_scores: np.ndarray,
    cal_groups: np.ndarray,
    alpha: float,
) -> dict[str, Any]:
    """Finite-sample grouped conformal quantile over content-group max scores."""
    unique_groups, group_max = aggregate_group_max_scores(cal_window_scores, cal_groups)
    n_groups = int(len(unique_groups))
    rank = int(math.ceil((n_groups + 1) * (1.0 - float(alpha))))
    if n_groups == 0 or rank > n_groups or rank <= 0:
        q = float("inf")
    else:
        q = float(np.sort(group_max)[rank - 1])
    return {
        "q": q,
        "alpha": float(alpha),
        "n_groups": n_groups,
        "rank": rank,
        "unique_groups": unique_groups,
        "group_scores": group_max,
    }


def predict_sets_thr(probs: np.ndarray, q: float) -> np.ndarray:
    """Boolean prediction-set mask (N, K): {c : 1 - p_c <= q}."""
    probs = np.asarray(probs, dtype=np.float64)
    return (1.0 - probs) <= float(q)


def predict_sets_raps(
    probs: np.ndarray,
    q: float,
    lam: float = 0.0,
    k_reg: int = 1,
) -> np.ndarray:
    """Boolean prediction-set mask (N, K) for deterministic APS (lam=0) and RAPS."""
    probs = np.asarray(probs, dtype=np.float64)
    n, k = probs.shape
    order = _deterministic_desc_order(probs)
    mask = np.zeros((n, k), dtype=bool)
    for i in range(n):
        ord_i = order[i]
        cum_p = 0.0
        for rank_0 in range(k):
            c = ord_i[rank_0]
            r = rank_0 + 1
            cum_p += float(probs[i, c])
            score_r = cum_p + float(lam) * max(0, r - int(k_reg))
            if score_r <= float(q):
                mask[i, c] = True
            else:
                break
    return mask


def evaluate_conformal_sets(
    set_mask: np.ndarray,
    labels: np.ndarray,
    groups: np.ndarray | None = None,
    n_classes: int = 4,
) -> dict[str, Any]:
    """Evaluate conformal set coverage, size, and singleton/abstain selective metrics."""
    mask = np.asarray(set_mask, dtype=bool)
    y = np.asarray(labels, dtype=np.int64)
    n = len(y)
    sizes = mask.sum(axis=1)
    covered = mask[np.arange(n), y]

    singleton = sizes == 1
    empty = sizes == 0
    multi = sizes > 1

    # Singleton/abstain decision policy
    preds = np.full(n, -1, dtype=np.int64)
    if singleton.any():
        preds[singleton] = np.argmax(mask[singleton], axis=1)

    n_acc = int(singleton.sum())
    n_corr = int(np.sum(preds[singleton] == y[singleton])) if n_acc > 0 else 0
    acc_acc = float(n_corr / n_acc) if n_acc > 0 else float("nan")
    sel_risk = float(1.0 - acc_acc) if n_acc > 0 else float("nan")
    wrong_decisive = float(np.sum(singleton & (preds != y)) / n) if n > 0 else 0.0
    correct_decisive = float(n_corr / n) if n > 0 else 0.0

    classwise_cov = []
    for c in range(n_classes):
        cm = y == c
        classwise_cov.append(float(covered[cm].mean()) if cm.any() else float("nan"))

    group_sim_cov = float("nan")
    if groups is not None:
        grp = np.asarray(groups)
        u_g = np.unique(grp)
        group_sim_cov = float(np.mean([bool(np.all(covered[grp == g])) for g in u_g]))

    return {
        "marginal_set_coverage": float(covered.mean()),
        "group_simultaneous_coverage": group_sim_cov,
        "mean_set_size": float(sizes.mean()),
        "median_set_size": float(np.median(sizes)),
        "singleton_rate": float(singleton.mean()),
        "empty_set_rate": float(empty.mean()),
        "multi_class_set_rate": float(multi.mean()),
        "classwise_set_coverage": classwise_cov,
        "coverage": float(singleton.mean()),
        "abstention_rate": float(1.0 - singleton.mean()),
        "accepted_accuracy": acc_acc,
        "selective_risk": sel_risk,
        "wrong_decisive_rate": wrong_decisive,
        "correct_decisive_rate": correct_decisive,
    }


def compute_calibration_metrics(
    probs: np.ndarray,
    labels: np.ndarray,
    n_bins: int = 10,
    eps: float = EPS,
) -> dict[str, Any]:
    """Compute NLL, multiclass Brier, top-label ECE, classwise ECE, and reliability bins."""
    p = np.asarray(probs, dtype=np.float64)
    y = np.asarray(labels, dtype=np.int64)
    n, k = p.shape
    p_true = np.clip(p[np.arange(n), y], eps, 1.0)
    nll = float(-np.mean(np.log(p_true)))

    y_oh = np.eye(k, dtype=np.float64)[y]
    brier = float(np.mean(np.sum((p - y_oh) ** 2, axis=1)))

    confs = np.max(p, axis=1)
    preds = np.argmax(p, axis=1)
    correct = (preds == y).astype(np.float64)

    edges = np.linspace(0.0, 1.0, n_bins + 1)
    bins_data: list[dict[str, Any]] = []
    top_ece = 0.0
    for b_idx in range(n_bins):
        lo, hi = float(edges[b_idx]), float(edges[b_idx + 1])
        if b_idx == 0:
            in_bin = (confs >= lo) & (confs <= hi)
        else:
            in_bin = (confs > lo) & (confs <= hi)
        cnt = int(in_bin.sum())
        if cnt > 0:
            avg_conf = float(confs[in_bin].mean())
            avg_acc = float(correct[in_bin].mean())
            top_ece += (cnt / n) * abs(avg_acc - avg_conf)
        else:
            avg_conf = float("nan")
            avg_acc = float("nan")
        bins_data.append({
            "bin": b_idx,
            "low": lo,
            "high": hi,
            "count": cnt,
            "confidence": avg_conf,
            "accuracy": avg_acc,
        })

    cw_ece = 0.0
    for c in range(k):
        p_c = p[:, c]
        y_c = (y == c).astype(np.float64)
        for b_idx in range(n_bins):
            lo, hi = float(edges[b_idx]), float(edges[b_idx + 1])
            in_bin = (p_c >= lo) & (p_c <= hi) if b_idx == 0 else (p_c > lo) & (p_c <= hi)
            cnt = int(in_bin.sum())
            if cnt > 0:
                cw_ece += (cnt / (n * k)) * abs(float(y_c[in_bin].mean()) - float(p_c[in_bin].mean()))

    return {
        "nll": nll,
        "brier": brier,
        "top_label_ece": float(top_ece),
        "classwise_ece": float(cw_ece),
        "bins": bins_data,
    }


def calibrate_confidence_threshold(
    cal_scores: np.ndarray,
    target_coverage: float,
) -> float:
    """Derive threshold tau on calibration scores for target acceptance coverage.

    Higher confidence means higher acceptance probability: accept iff score >= tau.
    """
    scores = np.asarray(cal_scores, dtype=np.float64)
    q_level = float(np.clip(1.0 - float(target_coverage), 0.0, 1.0))
    return float(np.quantile(scores, q_level))


def compute_selective_metrics(
    conf_scores: np.ndarray,
    y_pred: np.ndarray,
    y_true: np.ndarray,
    threshold: float,
    subjects: np.ndarray | None = None,
    n_classes: int = 4,
) -> dict[str, Any]:
    """Compute selective-prediction metrics for accept = (conf_scores >= threshold)."""
    scores = np.asarray(conf_scores, dtype=np.float64)
    pred = np.asarray(y_pred, dtype=np.int64)
    true = np.asarray(y_true, dtype=np.int64)
    n = len(true)
    acc_mask = scores >= float(threshold)
    n_acc = int(acc_mask.sum())

    cov = float(n_acc / n) if n > 0 else 0.0
    abst = float(1.0 - cov)
    if n_acc > 0:
        acc_acc = float((pred[acc_mask] == true[acc_mask]).mean())
        sel_risk = float(1.0 - acc_acc)
    else:
        acc_acc = float("nan")
        sel_risk = float("nan")

    wrong_dec = float(np.sum(acc_mask & (pred != true)) / n) if n > 0 else 0.0
    corr_dec = float(np.sum(acc_mask & (pred == true)) / n) if n > 0 else 0.0

    per_class_acc = {}
    for c in range(n_classes):
        cm = true == c
        per_class_acc[str(c)] = float(acc_mask[cm].mean()) if cm.any() else float("nan")

    per_subj_acc = {}
    if subjects is not None:
        sub = np.asarray(subjects)
        for s in np.unique(sub):
            sm = sub == s
            per_subj_acc[str(int(s))] = float(acc_mask[sm].mean())

    return {
        "threshold": float(threshold),
        "coverage": cov,
        "abstention_rate": abst,
        "accepted_accuracy": acc_acc,
        "selective_risk": sel_risk,
        "wrong_decisive_rate": wrong_dec,
        "correct_decisive_rate": corr_dec,
        "per_class_acceptance": per_class_acc,
        "per_subject_acceptance": per_subj_acc,
    }


def compute_risk_coverage_curve(
    conf_scores: np.ndarray,
    y_pred: np.ndarray,
    y_true: np.ndarray,
    coverages: Sequence[float] | None = None,
) -> dict[str, Any]:
    """Compute discrete risk-coverage curve, AURC, and excess AURC (vs oracle)."""
    scores = np.asarray(conf_scores, dtype=np.float64)
    pred = np.asarray(y_pred, dtype=np.int64)
    true = np.asarray(y_true, dtype=np.int64)
    n = len(true)

    order = np.argsort(-scores, kind="mergesort")
    correct_sorted = (pred[order] == true[order]).astype(np.float64)
    cum_correct = np.cumsum(correct_sorted)
    ranks = np.arange(1, n + 1, dtype=np.float64)
    all_cov = ranks / n
    all_acc = cum_correct / ranks
    all_risk = 1.0 - all_acc

    # Include (0, 0) anchor or integrate over [1/n, 1]
    aurc = float(np.trapezoid(all_risk, all_cov))

    # Oracle sorting: all correct predictions ranked first
    n_corr = int(correct_sorted.sum())
    oracle_corr = np.concatenate([np.ones(n_corr), np.zeros(n - n_corr)])
    oracle_risk = 1.0 - (np.cumsum(oracle_corr) / ranks)
    oracle_aurc = float(np.trapezoid(oracle_risk, all_cov))
    excess_aurc = float(aurc - oracle_aurc)

    if coverages is None:
        cov_grid = np.linspace(0.1, 1.0, 19)
    else:
        cov_grid = np.asarray(list(coverages), dtype=np.float64)

    grid_rows = []
    for c_target in cov_grid:
        k_idx = max(1, min(n, int(round(float(c_target) * n)))) - 1
        grid_rows.append({
            "target_coverage": float(c_target),
            "actual_coverage": float(all_cov[k_idx]),
            "accuracy": float(all_acc[k_idx]),
            "risk": float(all_risk[k_idx]),
        })

    return {
        "aurc": aurc,
        "oracle_aurc": oracle_aurc,
        "excess_aurc": excess_aurc,
        "curve": grid_rows,
    }


def coverage_at_target_risk(
    rc_result: dict[str, Any],
    conf_scores: np.ndarray,
    y_pred: np.ndarray,
    y_true: np.ndarray,
    target_risk: float,
) -> float:
    """Maximum decision coverage achieving empirical selective risk <= target_risk."""
    scores = np.asarray(conf_scores, dtype=np.float64)
    pred = np.asarray(y_pred, dtype=np.int64)
    true = np.asarray(y_true, dtype=np.int64)
    n = len(true)
    order = np.argsort(-scores, kind="mergesort")
    correct_sorted = (pred[order] == true[order]).astype(np.float64)
    ranks = np.arange(1, n + 1, dtype=np.float64)
    risks = 1.0 - (np.cumsum(correct_sorted) / ranks)
    valid = np.where(risks <= float(target_risk))[0]
    if len(valid) == 0:
        return 0.0
    return float((valid[-1] + 1) / n)


def group_bootstrap_ci(
    stat_fn: Callable[[np.ndarray], float],
    groups: np.ndarray,
    n_boot: int = 500,
    seed: int = 42,
) -> dict[str, float]:
    """Content-group-level bootstrap CI (never treating overlapping windows as i.i.d.)."""
    grp = np.asarray(groups)
    unique_g = np.unique(grp)
    n_g = len(unique_g)
    g_indices = [np.where(grp == g)[0] for g in unique_g]
    all_idx = np.arange(len(grp))
    point = float(stat_fn(all_idx))

    rng = np.random.default_rng(seed)
    boots = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        sampled_g = rng.integers(0, n_g, size=n_g)
        b_idx = np.concatenate([g_indices[gi] for gi in sampled_g])
        boots[b] = float(stat_fn(b_idx))

    valid = boots[np.isfinite(boots)]
    if len(valid) == 0:
        return {"mean": point, "std": float("nan"), "ci_low": float("nan"), "ci_high": float("nan"), "n_groups": n_g}
    return {
        "mean": point,
        "std": float(np.std(valid)),
        "ci_low": float(np.percentile(valid, 2.5)),
        "ci_high": float(np.percentile(valid, 97.5)),
        "n_groups": int(n_g),
    }


def paired_group_bootstrap(
    stat_fn_a: Callable[[np.ndarray], float],
    stat_fn_b: Callable[[np.ndarray], float],
    groups: np.ndarray,
    n_boot: int = 500,
    seed: int = 42,
) -> dict[str, float]:
    """Paired content-group bootstrap difference (stat_a - stat_b)."""
    grp = np.asarray(groups)
    unique_g = np.unique(grp)
    n_g = len(unique_g)
    g_indices = [np.where(grp == g)[0] for g in unique_g]
    all_idx = np.arange(len(grp))
    diff_point = float(stat_fn_a(all_idx) - stat_fn_b(all_idx))

    rng = np.random.default_rng(seed)
    diffs = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        sampled_g = rng.integers(0, n_g, size=n_g)
        b_idx = np.concatenate([g_indices[gi] for gi in sampled_g])
        diffs[b] = float(stat_fn_a(b_idx) - stat_fn_b(b_idx))

    valid = diffs[np.isfinite(diffs)]
    if len(valid) == 0:
        return {"diff": diff_point, "ci_low": float("nan"), "ci_high": float("nan"), "p_two_sided": float("nan"), "n_groups": n_g}
    p_le = float((np.sum(valid <= 0.0) + 1) / (len(valid) + 1))
    p_ge = float((np.sum(valid >= 0.0) + 1) / (len(valid) + 1))
    return {
        "diff": diff_point,
        "ci_low": float(np.percentile(valid, 2.5)),
        "ci_high": float(np.percentile(valid, 97.5)),
        "p_two_sided": float(min(1.0, 2.0 * min(p_le, p_ge))),
        "n_groups": int(n_g),
    }


def full_coverage_summary(
    logits: np.ndarray,
    labels: np.ndarray,
    n_classes: int = 4,
) -> dict[str, Any]:
    """Full-coverage 4-class accuracy, macro-F1, balanced accuracy, confusion matrix."""
    from sklearn.metrics import balanced_accuracy_score

    preds = np.argmax(logits, axis=-1)
    cm_metrics = compute_classification_metrics(labels, preds, n_classes=n_classes)
    cm_metrics["balanced_accuracy"] = float(balanced_accuracy_score(labels, preds))
    return cm_metrics
