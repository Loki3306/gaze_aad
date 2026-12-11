"""Reusable held-out probabilistic evaluator and content-clustered comparison utilities."""

from __future__ import annotations

import csv
import math
from pathlib import Path
from typing import Any

import numpy as np


def _softmax_np(logits: np.ndarray) -> np.ndarray:
    x = np.asarray(logits, dtype=np.float64)
    x = x - np.max(x, axis=1, keepdims=True)
    ex = np.exp(x)
    return ex / np.maximum(np.sum(ex, axis=1, keepdims=True), 1e-12)


def compute_prob_metrics(logits: np.ndarray, true_slot: np.ndarray) -> dict[str, float]:
    """Compute accuracy, cross-entropy (bits), skill score (log2(K) - CE), and Brier score.

    Note: `skill_bits = log2(K) - CE_bits` is a predictive-information skill score relative to a
    uniform K-class baseline (can be negative), not an exact mutual information measurement.
    """
    lg = np.asarray(logits, dtype=np.float64)
    y = np.asarray(true_slot, dtype=np.int64)
    if lg.ndim != 2 or len(lg) != len(y):
        raise ValueError(f"Shape mismatch: logits={lg.shape}, true_slot={y.shape}")
    n, k = lg.shape
    probs = _softmax_np(lg)
    p_true = np.clip(probs[np.arange(n), y], 1e-12, 1.0)
    ce_bits_vec = -np.log2(p_true)
    y_oh = np.zeros_like(probs)
    y_oh[np.arange(n), y] = 1.0
    brier_vec = np.sum((probs - y_oh) ** 2, axis=1)

    preds = np.argmax(lg, axis=1)
    acc = float(np.mean(preds == y))
    ce_bits = float(np.mean(ce_bits_vec))
    return {
        "n_windows": int(n),
        "accuracy": acc,
        "ce_bits": ce_bits,
        "skill_bits": float(math.log2(k) - ce_bits),
        "brier_score": float(np.mean(brier_vec)),
    }


def compare_against_reference(
    cand_logits: np.ndarray,
    ref_logits: np.ndarray,
    true_slot: np.ndarray,
    content_tid: np.ndarray,
    *,
    n_boot: int = 2000,
    seed: int = 42,
) -> dict[str, Any]:
    """Compare candidate logits against reference logits with content-cluster bootstrap 95% CIs."""
    y = np.asarray(true_slot, dtype=np.int64)
    c_lg = np.asarray(cand_logits, dtype=np.float64)
    r_lg = np.asarray(ref_logits, dtype=np.float64)
    ctid = np.asarray(content_tid)
    n = len(y)
    if c_lg.shape != r_lg.shape or len(c_lg) != n or len(ctid) != n:
        raise ValueError("Input shapes must match across cand_logits, ref_logits, true_slot, content_tid")

    c_probs = _softmax_np(c_lg)
    r_probs = _softmax_np(r_lg)
    c_ce = -np.log2(np.clip(c_probs[np.arange(n), y], 1e-12, 1.0))
    r_ce = -np.log2(np.clip(r_probs[np.arange(n), y], 1e-12, 1.0))
    c_ok = (np.argmax(c_lg, axis=1) == y).astype(np.float64)
    r_ok = (np.argmax(r_lg, axis=1) == y).astype(np.float64)

    d_acc_vec = c_ok - r_ok
    d_ce_vec = r_ce - c_ce  # positive = candidate has lower CE (better)

    ref_wrong = r_ok == 0.0
    ref_right = r_ok == 1.0
    fixed = int(np.sum((c_ok == 1.0) & ref_wrong))
    broken = int(np.sum((c_ok == 0.0) & ref_right))
    n_ref_wrong = int(np.sum(ref_wrong))
    n_ref_right = int(np.sum(ref_right))

    uniq = np.unique(ctid)
    n_g = len(uniq)
    grp_d_acc = np.array([d_acc_vec[ctid == u].mean() for u in uniq], dtype=np.float64)
    grp_d_ce = np.array([d_ce_vec[ctid == u].mean() for u in uniq], dtype=np.float64)
    rng = np.random.default_rng(seed)
    picks = rng.integers(0, n_g, size=(n_boot, n_g))
    boot_acc = grp_d_acc[picks].mean(axis=1)
    boot_ce = grp_d_ce[picks].mean(axis=1)

    c_metrics = compute_prob_metrics(c_lg, y)
    r_metrics = compute_prob_metrics(r_lg, y)
    return {
        **c_metrics,
        "ref_accuracy": r_metrics["accuracy"],
        "ref_ce_bits": r_metrics["ce_bits"],
        "ref_brier_score": r_metrics["brier_score"],
        "delta_acc": float(c_metrics["accuracy"] - r_metrics["accuracy"]),
        "delta_ce_bits": float(r_metrics["ce_bits"] - c_metrics["ce_bits"]),
        "delta_brier": float(r_metrics["brier_score"] - c_metrics["brier_score"]),
        "delta_acc_ci_low": float(np.percentile(boot_acc, 2.5)),
        "delta_acc_ci_high": float(np.percentile(boot_acc, 97.5)),
        "delta_ce_ci_low": float(np.percentile(boot_ce, 2.5)),
        "delta_ce_ci_high": float(np.percentile(boot_ce, 97.5)),
        "n_content_groups": int(n_g),
        "n_ref_wrong": n_ref_wrong,
        "fixed_count": fixed,
        "fixed_rate": float(fixed / max(1, n_ref_wrong)),
        "n_ref_right": n_ref_right,
        "broken_count": broken,
        "broken_rate": float(broken / max(1, n_ref_right)),
        "net_complementary_gain": float((fixed - broken) / max(1, n)),
    }


def load_fold_logits_npz(npz_path: str | Path, split_filter: str | None = None) -> dict[str, np.ndarray]:
    """Load saved per-fold logits `.npz`, optionally filtering by `split` ('calibration' or 'outer_test')."""
    z = np.load(npz_path, allow_pickle=False)
    out = {k: z[k] for k in z.files}
    if split_filter is not None:
        mask = out["split"].astype(str) == str(split_filter)
        out = {k: v[mask] for k, v in out.items()}
    return out


def write_csv_rows(path: str | Path, rows: list[dict[str, Any]]) -> Path:
    """Write list of flat dicts to CSV."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        p.write_text("", encoding="utf-8")
        return p
    fieldnames = list(rows[0].keys())
    with p.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow(r)
    return p
