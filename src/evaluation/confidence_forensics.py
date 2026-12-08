"""CONF-002: EEG-only zero-input and confidence forensic analysis utilities."""
from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve


def compute_pathway_metrics(
    couple_logits: np.ndarray,
    spatial_slot_logits: np.ndarray,
    fused_logits: np.ndarray,
    labels: np.ndarray,
    atol: float = 1e-6,
) -> dict[str, Any]:
    """Verify fused == couple + spatial_slot within atol and compute per-path accuracy."""
    c_lg = np.asarray(couple_logits, dtype=np.float64)
    s_lg = np.asarray(spatial_slot_logits, dtype=np.float64)
    f_lg = np.asarray(fused_logits, dtype=np.float64)
    y = np.asarray(labels, dtype=np.int64)

    max_diff = float(np.max(np.abs(f_lg - (c_lg + s_lg))))
    if max_diff > atol:
        raise AssertionError(
            f"fused_logits != couple_logits + spatial_slot_logits: max_diff={max_diff:.3e} > {atol:.3e}"
        )

    c_pred = np.argmax(c_lg, axis=-1)
    s_pred = np.argmax(s_lg, axis=-1)
    f_pred = np.argmax(f_lg, axis=-1)
    n_classes = f_lg.shape[-1]

    def _dist(preds: np.ndarray) -> list[float]:
        return [float(np.mean(preds == k)) for k in range(n_classes)]

    return {
        "fused_identity_max_diff": max_diff,
        "coupling_only_acc": float(np.mean(c_pred == y)),
        "spatial_only_acc": float(np.mean(s_pred == y)),
        "fused_acc": float(np.mean(f_pred == y)),
        "coupling_pred_dist": _dist(c_pred),
        "spatial_pred_dist": _dist(s_pred),
        "fused_pred_dist": _dist(f_pred),
    }


def compute_embedding_boundary_stats(
    brain_enc: np.ndarray,
    receptive_field: int,
) -> dict[str, Any]:
    """Measure overall, central, and receptive-field boundary RMS on (N, T, D) embeddings."""
    z = np.asarray(brain_enc, dtype=np.float64)
    if z.ndim != 3:
        raise ValueError(f"Expected 3D (N, T, D) embedding, got {z.shape}")
    _, n_t, _ = z.shape
    bw = max(1, (int(receptive_field) - 1) // 2)
    if 2 * bw >= n_t:
        bw = max(1, n_t // 4)

    overall_rms = float(np.sqrt(np.mean(z ** 2)))
    temporal_std = float(np.mean(np.std(z, axis=1)))
    mean_abs = float(np.mean(np.abs(z)))

    first_edge_rms = float(np.sqrt(np.mean(z[:, :bw, :] ** 2)))
    last_edge_rms = float(np.sqrt(np.mean(z[:, -bw:, :] ** 2)))
    center_rms = float(np.sqrt(np.mean(z[:, bw:-bw, :] ** 2)))
    edge_mean_rms = 0.5 * (first_edge_rms + last_edge_rms)
    boundary_to_center = float(edge_mean_rms / (center_rms + 1e-12))
    temporal_rms_profile = np.sqrt(np.mean(z ** 2, axis=(0, 2)))  # (T,)

    return {
        "receptive_field": int(receptive_field),
        "boundary_width": int(bw),
        "overall_rms": overall_rms,
        "temporal_std": temporal_std,
        "mean_abs": mean_abs,
        "first_edge_rms": first_edge_rms,
        "last_edge_rms": last_edge_rms,
        "center_rms": center_rms,
        "boundary_to_center_rms_ratio": boundary_to_center,
        "temporal_rms_profile": temporal_rms_profile,
    }


def compute_binary_auroc(
    pos_scores: np.ndarray,
    neg_scores: np.ndarray,
) -> dict[str, Any]:
    """Compute AUROC where positive=genuine EEG and negative=corrupted input."""
    pos = np.asarray(pos_scores, dtype=np.float64)
    neg = np.asarray(neg_scores, dtype=np.float64)
    if len(pos) == 0 or len(neg) == 0:
        return {"auroc": float("nan"), "fpr": np.array([]), "tpr": np.array([])}

    y_true = np.concatenate([np.ones(len(pos), dtype=np.int64), np.zeros(len(neg), dtype=np.int64)])
    y_score = np.concatenate([pos, neg])
    if np.unique(y_score).size < 2:
        return {"auroc": 0.5, "fpr": np.array([0.0, 1.0]), "tpr": np.array([0.0, 1.0])}

    auc = float(roc_auc_score(y_true, y_score))
    fpr, tpr, _ = roc_curve(y_true, y_score)
    return {"auroc": auc, "fpr": fpr, "tpr": tpr}


def compute_correct_vs_incorrect_auroc(
    scores: np.ndarray,
    preds: np.ndarray,
    labels: np.ndarray,
) -> float:
    """Compute AUROC for separating correct vs incorrect predictions on real EEG."""
    s = np.asarray(scores, dtype=np.float64)
    y_bin = (np.asarray(preds) == np.asarray(labels)).astype(np.int64)
    if np.unique(y_bin).size < 2 or np.unique(s).size < 2:
        return float("nan")
    return float(roc_auc_score(y_bin, s))


def paired_auroc_group_bootstrap(
    pos_scores: np.ndarray,
    neg_scores: np.ndarray,
    groups: np.ndarray,
    n_boot: int = 500,
    seed: int = 42,
) -> dict[str, float]:
    """Content-group bootstrap CI for paired Real-vs-Corrupted AUROC."""
    pos = np.asarray(pos_scores, dtype=np.float64)
    neg = np.asarray(neg_scores, dtype=np.float64)
    grp = np.asarray(groups)
    unique_g = np.unique(grp)
    n_g = len(unique_g)
    g_indices = [np.where(grp == g)[0] for g in unique_g]
    point = float(compute_binary_auroc(pos, neg)["auroc"])

    rng = np.random.default_rng(seed)
    boots = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        sampled_g = rng.integers(0, n_g, size=n_g)
        b_idx = np.concatenate([g_indices[gi] for gi in sampled_g])
        boots[b] = float(compute_binary_auroc(pos[b_idx], neg[b_idx])["auroc"])

    valid = boots[np.isfinite(boots)]
    if len(valid) == 0:
        return {"auroc": point, "ci_low": float("nan"), "ci_high": float("nan"), "n_groups": int(n_g)}
    return {
        "auroc": point,
        "ci_low": float(np.percentile(valid, 2.5)),
        "ci_high": float(np.percentile(valid, 97.5)),
        "n_groups": int(n_g),
    }


def evaluate_fold_threshold_acceptance(
    real_scores: np.ndarray,
    zero_scores: np.ndarray,
    shuf_scores: np.ndarray,
    mismatch_scores: np.ndarray,
    threshold: float,
) -> dict[str, float]:
    """Evaluate acceptance rates under one fold-specific threshold across paired interventions."""
    t = float(threshold)
    return {
        "threshold": t,
        "real_acceptance": float(np.mean(np.asarray(real_scores) >= t)),
        "zero_acceptance": float(np.mean(np.asarray(zero_scores) >= t)),
        "shuffled_acceptance": float(np.mean(np.asarray(shuf_scores) >= t)),
        "mismatched_audio_acceptance": float(np.mean(np.asarray(mismatch_scores) >= t)),
    }
