"""Per-subject metrics, above-chance retention, and paired statistical comparisons."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
from scipy import stats


def compute_per_subject_accuracy(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    subject_ids: np.ndarray,
) -> dict[str, float]:
    """Compute `{S01: acc, ...}` for all subjects present in `subject_ids`."""
    y_t = np.asarray(y_true)
    y_p = np.asarray(y_pred)
    subjs = np.asarray(subject_ids)
    out: dict[str, float] = {}
    for s in sorted(np.unique(subjs).tolist()):
        mask = subjs == s
        label = s if isinstance(s, str) and s.startswith("S") else f"S{int(s):02d}"
        out[label] = float((y_t[mask] == y_p[mask]).mean())
    return out


def above_chance_retention(
    acc_reduced: float,
    acc_baseline: float,
    chance: float = 0.25,
) -> float | None:
    """Return `((acc_reduced - chance) / (acc_baseline - chance)) * 100`, or `None` if baseline <= chance."""
    denom = float(acc_baseline) - float(chance)
    if denom <= 1e-12:
        return None
    return float(((float(acc_reduced) - float(chance)) / denom) * 100.0)


def paired_comparison_stats(
    scores_a: Sequence[float],
    scores_b: Sequence[float],
    seed: int = 42,
    n_boot: int = 10_000,
) -> dict[str, Any]:
    """Compute paired difference `A - B`, 95% bootstrap CI, paired t-test, and Wilcoxon test."""
    a = np.asarray(scores_a, dtype=np.float64)
    b = np.asarray(scores_b, dtype=np.float64)
    if a.shape != b.shape or a.ndim != 1 or len(a) == 0:
        raise ValueError(f"scores_a and scores_b must be non-empty 1D sequences of equal length; got {a.shape} vs {b.shape}")

    diffs = a - b
    n = len(diffs)
    mean_diff = float(diffs.mean())
    std_diff = float(diffs.std(ddof=1)) if n > 1 else 0.0

    rng = np.random.default_rng(seed)
    boot_means = np.empty(n_boot, dtype=np.float64)
    for i in range(n_boot):
        idx = rng.integers(0, n, size=n)
        boot_means[i] = diffs[idx].mean()
    ci_low, ci_high = float(np.percentile(boot_means, 2.5)), float(np.percentile(boot_means, 97.5))

    t_p: float | None = None
    w_p: float | None = None
    if n >= 2 and np.any(diffs != 0.0):
        _, t_p_val = stats.ttest_rel(a, b)
        t_p = float(t_p_val) if np.isfinite(t_p_val) else None
        try:
            _, w_p_val = stats.wilcoxon(diffs, zero_method="wilcox")
            w_p = float(w_p_val) if np.isfinite(w_p_val) else None
        except Exception:
            w_p = None

    return {
        "n_pairs": int(n),
        "mean_a": float(a.mean()),
        "mean_b": float(b.mean()),
        "mean_diff_a_minus_b": mean_diff,
        "std_diff": std_diff,
        "bootstrap_ci_95": [ci_low, ci_high],
        "paired_t_p": t_p,
        "wilcoxon_p": w_p,
        "small_sample_note": (
            f"Small paired sample size (n={n}); interpret p-values and CIs with caution."
            if n < 16
            else None
        ),
    }


def compare_summaries_paired(
    target_summary: dict[str, Any],
    reference_summary: dict[str, Any],
    chance: float = 0.25,
    seed: int = 42,
) -> dict[str, Any]:
    """Compare matched folds between `target_summary` and `reference_summary`."""
    t_folds = target_summary.get("folds", {})
    r_folds = reference_summary.get("folds", {})
    common_keys = sorted(set(t_folds) & set(r_folds), key=lambda k: int(k))
    if not common_keys:
        return {"error": "No overlapping fold IDs between target and reference summaries."}

    t_acc = [float(t_folds[k]["accuracy"]) for k in common_keys]
    r_acc = [float(r_folds[k]["accuracy"]) for k in common_keys]
    stats_dict = paired_comparison_stats(t_acc, r_acc, seed=seed)
    stats_dict["matched_folds"] = common_keys
    stats_dict["above_chance_retention_pct"] = above_chance_retention(
        stats_dict["mean_a"], stats_dict["mean_b"], chance=chance
    )
    return stats_dict
