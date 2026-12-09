"""Strict trial/content-disjoint cross-fitting and KL distillation helpers for Ref-C."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from src.preprocessing.windowing import content_per_window, subject_per_window


def compute_distill_config_fingerprint(
    *,
    teacher_montage: str,
    ref_mode: str,
    cache_version: str,
    align_mode: str,
    bad_ch_policy: str,
    norm_mode: str,
    n_segments: int,
    loss_mode: str,
    lambda_nce: float,
    lambda_rank: float,
    window_sec: float,
    hop_sec: float,
    seed: int,
    n_inner_folds: int,
    outer_fold: int,
) -> str:
    """Deterministic SHA-256 fingerprint binding OOF teacher targets to exact split/model/cache config."""
    payload = {
        "teacher_montage": str(teacher_montage),
        "ref_mode": str(ref_mode),
        "cache_version": str(cache_version),
        "align_mode": str(align_mode),
        "bad_ch_policy": str(bad_ch_policy),
        "norm_mode": str(norm_mode),
        "n_segments": int(n_segments),
        "loss_mode": str(loss_mode),
        "lambda_nce": round(float(lambda_nce), 6),
        "lambda_rank": round(float(lambda_rank), 6),
        "window_sec": round(float(window_sec), 4),
        "hop_sec": round(float(hop_sec), 4),
        "seed": int(seed),
        "n_inner_folds": int(n_inner_folds),
        "outer_fold": int(outer_fold),
    }
    raw = json.dumps(payload, sort_keys=True).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:24]


def build_content_disjoint_inner_folds(
    data: dict[str, Any],
    inner_tr_idx: np.ndarray,
    n_inner_folds: int = 5,
    seed: int = 42,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Partition `inner_tr_idx` into `n_inner_folds` content- & trial-disjoint `(train_pool_idx, oof_idx)` splits.

    Grouping by `content_tid` guarantees that:
    1. All overlapping windows of every `(subject_id, trial_id)` stay in the same fold.
    2. Shared stimulus content never crosses teacher train / OOF boundaries.
    """
    inner_tr_idx = np.asarray(inner_tr_idx, dtype=np.int64)
    if n_inner_folds < 2:
        raise ValueError(f"n_inner_folds must be >= 2, got {n_inner_folds}")

    win_content = content_per_window(data)[inner_tr_idx]
    win_trials = data["trial_ids"][inner_tr_idx]
    unique_contents = np.unique(win_content)
    if len(unique_contents) < n_inner_folds:
        raise ValueError(
            f"Not enough unique content trials ({len(unique_contents)}) for {n_inner_folds} inner folds."
        )

    # Stratify content IDs by their canonical attended speaker when possible
    content_to_att: dict[str, int] = {}
    for c in unique_contents:
        m = data["trial_meta_tid"] == c
        content_to_att[str(c)] = int(data["trial_meta_att_idx"][m][0]) if np.any(m) else 0

    rng = np.random.default_rng(seed)
    by_att: dict[int, list[str]] = {}
    for c in unique_contents:
        by_att.setdefault(content_to_att[str(c)], []).append(str(c))

    ordered_contents: list[str] = []
    for att in sorted(by_att.keys()):
        grp = list(by_att[att])
        rng.shuffle(grp)
        ordered_contents.extend(grp)

    fold_contents: list[list[str]] = [[] for _ in range(n_inner_folds)]
    for i, c in enumerate(ordered_contents):
        fold_contents[i % n_inner_folds].append(c)

    splits: list[tuple[np.ndarray, np.ndarray]] = []
    seen_oof: list[np.ndarray] = []
    for j in range(n_inner_folds):
        oof_c_set = set(fold_contents[j])
        is_oof = np.isin(win_content, list(oof_c_set))
        oof_idx = inner_tr_idx[is_oof]
        train_pool_idx = inner_tr_idx[~is_oof]
        if len(oof_idx) == 0 or len(train_pool_idx) == 0:
            raise RuntimeError(f"Empty inner fold {j}: train={len(train_pool_idx)}, oof={len(oof_idx)}")

        # Strict isolation assertions
        tr_tids = set(data["trial_ids"][train_pool_idx].tolist())
        oof_tids = set(data["trial_ids"][oof_idx].tolist())
        if tr_tids & oof_tids:
            raise AssertionError("Trial ID overlap between inner teacher train_pool and OOF!")
        if set(content_per_window(data)[train_pool_idx].tolist()) & oof_c_set:
            raise AssertionError("Content ID overlap between inner teacher train_pool and OOF!")

        seen_oof.append(oof_idx)
        splits.append((train_pool_idx, oof_idx))

    all_oof = np.sort(np.concatenate(seen_oof))
    expected = np.sort(inner_tr_idx)
    if len(all_oof) != len(expected) or not np.array_equal(all_oof, expected):
        raise AssertionError("Inner OOF partitions do not form an exact 1-to-1 cover of inner_tr_idx!")
    return splits


def save_oof_teacher_targets(
    out_dir: str | Path,
    *,
    outer_fold: int,
    data: dict[str, Any],
    inner_tr_idx: np.ndarray,
    oof_logits_canonical: np.ndarray,
    inner_fold_ids: np.ndarray,
    config_fingerprint: str,
    teacher_ckpt_ids: list[str],
    inner_folds_audit: list[dict[str, Any]],
) -> tuple[Path, Path]:
    """Save verified OOF teacher predictions and audit manifest for one outer fold."""
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    inner_tr_idx = np.asarray(inner_tr_idx, dtype=np.int64)
    oof_logits_canonical = np.asarray(oof_logits_canonical, dtype=np.float32)
    inner_fold_ids = np.asarray(inner_fold_ids, dtype=np.int64)

    if oof_logits_canonical.shape != (len(inner_tr_idx), 4):
        raise ValueError(
            f"Expected OOF logits shape ({len(inner_tr_idx)}, 4), got {oof_logits_canonical.shape}"
        )
    if not np.all(np.isfinite(oof_logits_canonical)):
        raise ValueError("Non-finite values detected in OOF teacher logits!")
    if np.any(inner_fold_ids < 0):
        raise ValueError("Missing OOF predictions (inner_fold_ids < 0 detected)!")

    subj_ids = subject_per_window(data)[inner_tr_idx].astype(np.int64)
    trial_ids = data["trial_ids"][inner_tr_idx].astype(np.int64)
    content_tids = content_per_window(data)[inner_tr_idx].astype(str)

    npz_path = out_path / f"oof_fold_{outer_fold:02d}.npz"
    np.savez_compressed(
        npz_path,
        gidx=inner_tr_idx,
        teacher_couple_logits=oof_logits_canonical,
        subject_ids=subj_ids,
        trial_ids=trial_ids,
        content_tids=content_tids,
        inner_fold_ids=inner_fold_ids,
        outer_fold=np.array(outer_fold, dtype=np.int64),
        config_fingerprint=np.array(config_fingerprint),
    )

    manifest = {
        "outer_fold": int(outer_fold),
        "config_fingerprint": str(config_fingerprint),
        "n_windows": int(len(inner_tr_idx)),
        "output_shape": list(oof_logits_canonical.shape),
        "teacher_ckpt_ids": list(teacher_ckpt_ids),
        "inner_folds_audit": inner_folds_audit,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    }
    manifest_path = out_path / f"oof_fold_{outer_fold:02d}_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return npz_path, manifest_path


def load_and_verify_oof_teacher_targets(
    oof_dir: str | Path,
    *,
    outer_fold: int,
    data: dict[str, Any],
    inner_tr_idx: np.ndarray,
    expected_fingerprint: str,
) -> np.ndarray:
    """Load OOF teacher logits and enforce strict provenance, completeness, and index alignment."""
    d = Path(oof_dir)
    npz_path = d / f"oof_fold_{outer_fold:02d}.npz"
    manifest_path = d / f"oof_fold_{outer_fold:02d}_manifest.json"
    if not npz_path.exists() or not manifest_path.exists():
        raise FileNotFoundError(f"Missing OOF teacher artifacts for fold {outer_fold:02d} in {d}")

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if str(manifest.get("config_fingerprint")) != str(expected_fingerprint):
        raise ValueError(
            f"OOF config_fingerprint mismatch for fold {outer_fold:02d}: "
            f"manifest={manifest.get('config_fingerprint')} vs expected={expected_fingerprint}"
        )

    z = np.load(npz_path, allow_pickle=False)
    if str(z["config_fingerprint"].item()) != str(expected_fingerprint):
        raise ValueError("OOF .npz config_fingerprint mismatch!")
    if int(z["outer_fold"].item()) != int(outer_fold):
        raise ValueError(f"OOF outer_fold mismatch: {int(z['outer_fold'].item())} vs {outer_fold}")

    saved_gidx = z["gidx"].astype(np.int64)
    inner_tr_idx = np.asarray(inner_tr_idx, dtype=np.int64)
    if len(saved_gidx) != len(inner_tr_idx) or len(np.unique(saved_gidx)) != len(saved_gidx):
        raise ValueError("OOF gidx length mismatch or duplicate gidx entries detected!")

    # Map saved_gidx -> position in case ordering differs, or require exact 1-to-1 match
    pos_map = {int(g): i for i, g in enumerate(saved_gidx.tolist())}
    missing = [int(g) for g in inner_tr_idx.tolist() if int(g) not in pos_map]
    if missing:
        raise ValueError(f"Missing {len(missing)} OOF predictions for inner_tr_idx!")
    order = np.array([pos_map[int(g)] for g in inner_tr_idx.tolist()], dtype=np.int64)

    logits = z["teacher_couple_logits"][order].astype(np.float32)
    if logits.shape != (len(inner_tr_idx), 4) or not np.all(np.isfinite(logits)):
        raise ValueError(f"Invalid or non-finite OOF logits shape {logits.shape}")

    if not np.array_equal(z["subject_ids"][order], subject_per_window(data)[inner_tr_idx]):
        raise ValueError("Subject ID alignment mismatch between OOF targets and student dataset!")
    if not np.array_equal(z["trial_ids"][order], data["trial_ids"][inner_tr_idx]):
        raise ValueError("Trial ID alignment mismatch between OOF targets and student dataset!")
    if not np.array_equal(z["content_tids"][order].astype(str), content_per_window(data)[inner_tr_idx].astype(str)):
        raise ValueError("Content ID alignment mismatch between OOF targets and student dataset!")

    return logits


def compute_kl_distillation_loss(
    student_couple_logits: torch.Tensor,
    teacher_canonical_couple_logits: torch.Tensor,
    perm: torch.Tensor,
    temperature: float = 2.0,
) -> torch.Tensor:
    """Compute temperature-scaled KL divergence aligning canonical teacher logits to student slot `perm`."""
    if temperature <= 0.0:
        raise ValueError(f"temperature must be > 0, got {temperature}")
    teacher_slot_logits = torch.gather(teacher_canonical_couple_logits.detach(), 1, perm)
    log_p_student = F.log_softmax(student_couple_logits / temperature, dim=-1)
    p_teacher = F.softmax(teacher_slot_logits / temperature, dim=-1)
    return (temperature ** 2) * F.kl_div(log_p_student, p_teacher, reduction="batchmean")
