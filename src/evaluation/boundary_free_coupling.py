"""CONF-004: Boundary-free centre-cropped coupling diagnostic utilities."""
from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from src.evaluation.temporal_artifact_analysis import (
    crop_to_center,
    make_temporally_constant,
    resolve_boundary_width,
    score_coupling_condition,
    score_coupling_stable,
)


def compute_file_sha256(path: str | Path) -> str:
    """Compute SHA-256 hex digest of a checkpoint or artifact file."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def crop_modalities_for_coupling(
    brain_enc: torch.Tensor,
    audio_encs: list[torch.Tensor],
    receptive_field: int,
) -> tuple[torch.Tensor, list[torch.Tensor], int]:
    """Crop EEG and candidate-audio embeddings symmetrically by bw=(RF-1)//2 with strict alignment checks."""
    n_t = int(brain_enc.shape[1])
    for k, ak in enumerate(audio_encs):
        if int(ak.shape[1]) != n_t:
            raise AssertionError(
                f"Temporal length mismatch before crop: brain={n_t}, audio[{k}]={int(ak.shape[1])}"
            )
    bw = resolve_boundary_width(n_t, receptive_field)
    if bw <= 0 or 2 * bw >= n_t:
        raise AssertionError(
            f"Invalid boundary width bw={bw} for n_t={n_t}, receptive_field={receptive_field}"
        )

    b_center = crop_to_center(brain_enc, bw)
    a_center = [crop_to_center(ak, bw) for ak in audio_encs]
    expected_len = n_t - 2 * bw
    assert int(b_center.shape[1]) == expected_len, (
        f"Unexpected cropped brain length {int(b_center.shape[1])} != {expected_len}"
    )
    for k, ak_c in enumerate(a_center):
        assert int(ak_c.shape[1]) == int(b_center.shape[1]), (
            f"Cropped length mismatch: brain={int(b_center.shape[1])}, audio[{k}]={int(ak_c.shape[1])}"
        )
    return b_center, a_center, bw


def compute_confusion_matrix_rows(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    condition: str,
    scope: str,
    n_classes: int = 4,
) -> list[dict[str, Any]]:
    """Return confusion matrix rows (true_label x pred_label) for CSV export."""
    yt = np.asarray(y_true, dtype=np.int64)
    yp = np.asarray(y_pred, dtype=np.int64)
    rows: list[dict[str, Any]] = []
    for t_cls in range(n_classes):
        t_mask = yt == t_cls
        row_total = int(np.sum(t_mask))
        counts = {f"pred_{p_cls}": int(np.sum(t_mask & (yp == p_cls))) for p_cls in range(n_classes)}
        rows.append({
            "scope": scope,
            "condition": condition,
            "true_label": t_cls,
            "support": row_total,
            **counts,
        })
    return rows


def verify_pooled_fold_consistency(
    fold_accs: list[float],
    fold_weights: list[int],
    concat_preds: np.ndarray,
    concat_labels: np.ndarray,
    condition: str,
    atol: float = 1e-12,
) -> float:
    """Assert concatenated prediction accuracy matches sample-weighted fold accuracy."""
    pooled_acc = float(np.mean(np.asarray(concat_preds) == np.asarray(concat_labels)))
    weighted_acc = float(np.average(np.asarray(fold_accs, dtype=np.float64), weights=np.asarray(fold_weights)))
    if abs(pooled_acc - weighted_acc) > atol:
        raise AssertionError(
            f"Pooled vs weighted fold accuracy mismatch for '{condition}': "
            f"pooled={pooled_acc:.8f}, weighted={weighted_acc:.8f}"
        )
    return pooled_acc


@torch.no_grad()
def evaluate_boundary_free_conditions(
    head: nn.Module,
    z_real: torch.Tensor,
    z_zero: torch.Tensor,
    z_shuf: torch.Tensor,
    a_orig: list[torch.Tensor],
    a_mis: list[torch.Tensor],
    labels: np.ndarray,
    receptive_field: int,
) -> dict[str, dict[str, Any]]:
    """Evaluate uncropped references + Task B/C centre-cropped conditions (raw & stable Pearson)."""
    b_real_c, a_orig_c, bw = crop_modalities_for_coupling(z_real, a_orig, receptive_field)
    b_zero_c, _, _ = crop_modalities_for_coupling(z_zero, a_orig, receptive_field)
    b_shuf_c, _, _ = crop_modalities_for_coupling(z_shuf, a_orig, receptive_field)
    _, a_mis_c, _ = crop_modalities_for_coupling(z_real, a_mis, receptive_field)
    b_const_c = make_temporally_constant(b_zero_c)

    specs: dict[str, tuple[torch.Tensor, list[torch.Tensor]]] = {
        "real_eeg_uncropped": (z_real, a_orig),
        "zero_eeg_uncropped": (z_zero, a_orig),
        "real_eeg_cropped": (b_real_c, a_orig_c),
        "zero_eeg_cropped": (b_zero_c, a_orig_c),
        "shuffled_eeg_cropped": (b_shuf_c, a_orig_c),
        "mismatched_audio_cropped": (b_real_c, a_mis_c),
        "constant_eeg_cropped": (b_const_c, a_orig_c),
    }

    results: dict[str, dict[str, Any]] = {}
    for cname, (b_in, a_in) in specs.items():
        raw_res = score_coupling_condition(head, b_in, a_in, labels)
        stable_res = score_coupling_stable(head, b_in, a_in, labels)
        results[cname] = {
            "raw": raw_res,
            "stable": stable_res,
            "boundary_width": bw if cname.endswith("_cropped") else 0,
            "seq_len": int(b_in.shape[1]),
        }
    return results
