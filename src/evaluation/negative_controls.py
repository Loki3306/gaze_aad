"""Stage 2.3: Negative controls and invariance diagnostics for MAESTRO EEG-only AAD.

Implements 7 controlled conditions on a frozen checkpoint and identical held-out
test windows:
  1. real_eeg
  2. zero_eeg
  3. shuffled_eeg_time
  4. eeg_audio_mismatch (subject- and trial-disjoint)
  5. wrong_labels (balanced independent label corruption)
  6. candidate_audio_permutation (slot-permutation invariance check)
  7. eeg_time_shift (positive and negative deterministic sample shifts)
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import numpy as np
import torch

from src.evaluation.metrics import compute_classification_metrics


def compute_file_sha256(path: str | Path) -> str:
    """Compute SHA-256 hex digest of a checkpoint file."""
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def shift_eeg_temporal(eeg: np.ndarray, shift_samples: int) -> np.ndarray:
    """Shift `(N, T, C)` EEG along time axis with deterministic zero-padding.

    Positive `shift_samples` delays EEG (moves content right: `out[:, shift:, :] = eeg[:, :-shift, :]`).
    Negative `shift_samples` advances EEG (moves content left: `out[:, :T+shift, :] = eeg[:, -shift:, :]`).
    """
    if shift_samples == 0:
        return eeg.copy()
    N, T, C = eeg.shape
    out = np.zeros_like(eeg)
    if abs(shift_samples) >= T:
        return out
    if shift_samples > 0:
        out[:, shift_samples:, :] = eeg[:, :-shift_samples, :]
    else:
        k = -shift_samples
        out[:, : T - k, :] = eeg[:, k:, :]
    return out


def shuffle_eeg_time_per_window(eeg: np.ndarray, seed: int) -> np.ndarray:
    """Permute temporal order independently per window, preserving per-channel value distributions."""
    rng = np.random.default_rng(seed)
    N, T, _ = eeg.shape
    out = np.empty_like(eeg)
    for i in range(N):
        perm = rng.permutation(T)
        out[i] = eeg[i, perm, :]
    return out


def build_subject_trial_disjoint_mismatch(
    subjects: np.ndarray,
    trial_ids: np.ndarray,
    content_tids: np.ndarray,
    seed: int,
) -> np.ndarray:
    """Return permutation `perm` of `0..N-1` where `perm[i]` differs in trial_id, content_tid, and subject (when possible)."""
    rng = np.random.default_rng(seed)
    N = len(trial_ids)
    multi_subj = len(np.unique(subjects)) > 1

    for _ in range(500):
        perm = rng.permutation(N)
        diff_trial = trial_ids[perm] != trial_ids
        diff_tid = content_tids[perm] != content_tids
        diff_subj = (subjects[perm] != subjects) if multi_subj else True
        if np.all(diff_trial & diff_tid & diff_subj):
            return perm

    # Deterministic greedy fallback if random search hits rare constraint
    perm = np.full(N, -1, dtype=np.int64)
    unused = list(range(N))
    rng.shuffle(unused)
    for i in range(N):
        picked = None
        for idx, j in enumerate(unused):
            ok = (
                j != i
                and trial_ids[j] != trial_ids[i]
                and content_tids[j] != content_tids[i]
                and (not multi_subj or subjects[j] != subjects[i])
            )
            if ok:
                picked = unused.pop(idx)
                break
        if picked is None:
            # Relax subject constraint only if mathematically unavoidable
            for idx, j in enumerate(unused):
                if j != i and trial_ids[j] != trial_ids[i] and content_tids[j] != content_tids[i]:
                    picked = unused.pop(idx)
                    break
        if picked is None:
            raise RuntimeError("Could not construct trial-disjoint EEG/audio mismatch permutation.")
        perm[i] = picked
    return perm


def generate_balanced_wrong_labels(labels: np.ndarray, seed: int) -> np.ndarray:
    """Generate class-balanced corrupted labels independent of original ordering."""
    rng = np.random.default_rng(seed)
    # Permute the exact multiset of labels so class counts are identical
    return rng.permutation(labels.copy())


@torch.no_grad()
def _infer_windows(
    model: torch.nn.Module,
    eeg: torch.Tensor,
    cands: torch.Tensor,
    spk_of_slot: torch.Tensor,
    device: torch.device,
    batch_size: int = 64,
) -> np.ndarray:
    """Run deterministic model inference on `(N, T, C)` EEG and `(N, K, T, 1)` candidates."""
    model.eval()
    N, K = cands.shape[0], cands.shape[1]
    preds = []
    for s0 in range(0, N, batch_size):
        s1 = min(s0 + batch_size, N)
        e_b = eeg[s0:s1].to(device)
        a_b = [cands[s0:s1, k].to(device) for k in range(K)]
        sp_b = spk_of_slot[s0:s1].to(device)
        out = model(eeg=e_b, audio=a_b, spk_of_slot=sp_b)
        preds.append(out["logits"].argmax(1).cpu().numpy())
    return np.concatenate(preds, axis=0)


def run_all_seven_controls(
    model: torch.nn.Module,
    eeg_np: np.ndarray,
    cands_np: np.ndarray,
    labels_np: np.ndarray,
    spk_of_slot_np: np.ndarray,
    subjects_np: np.ndarray,
    trial_ids_np: np.ndarray,
    content_tids_np: np.ndarray,
    device: torch.device,
    seed: int = 42,
    shift_samples_list: list[int] | None = None,
) -> dict[str, Any]:
    """Execute all 7 Stage 2.3 controls on identical held-out test windows."""
    N = len(labels_np)
    shifts = shift_samples_list or [-32, -16, -8, 8, 16, 32]

    eeg_t = torch.from_numpy(eeg_np.astype(np.float32))
    cands_t = torch.from_numpy(cands_np.astype(np.float32))
    spk_t = torch.from_numpy(spk_of_slot_np.astype(np.int64))

    def _score(name: str, y_true: np.ndarray, y_pred: np.ndarray, base_acc: float | None, meta: dict) -> dict[str, Any]:
        m = compute_classification_metrics(y_true, y_pred, n_classes=cands_np.shape[1])
        m["condition"] = name
        m["n_windows"] = int(N)
        m["acc_diff_from_real"] = float(m["accuracy"] - base_acc) if base_acc is not None else 0.0
        m["metadata"] = meta
        return m

    # 1. Real EEG
    pred_real = _infer_windows(model, eeg_t, cands_t, spk_t, device)
    res_real = _score(
        "real_eeg",
        labels_np,
        pred_real,
        base_acc=None,
        meta={"changes": "none", "seed": seed},
    )
    base_acc = res_real["accuracy"]

    # 2. Zero EEG
    pred_zero = _infer_windows(model, torch.zeros_like(eeg_t), cands_t, spk_t, device)
    res_zero = _score(
        "zero_eeg",
        labels_np,
        pred_zero,
        base_acc=base_acc,
        meta={"changes": "inputs (EEG=0)", "seed": seed},
    )

    # 3. Shuffled EEG time
    eeg_shuf = shuffle_eeg_time_per_window(eeg_np, seed=seed + 101)
    pred_shuf = _infer_windows(model, torch.from_numpy(eeg_shuf), cands_t, spk_t, device)
    res_shuf = _score(
        "shuffled_eeg_time",
        labels_np,
        pred_shuf,
        base_acc=base_acc,
        meta={"changes": "inputs (per-window temporal permutation)", "seed": seed + 101},
    )

    # 4. EEG/audio mismatch (subject- and trial-disjoint)
    mm_perm = build_subject_trial_disjoint_mismatch(subjects_np, trial_ids_np, content_tids_np, seed=seed + 202)
    cands_mm = cands_t[torch.from_numpy(mm_perm)]
    spk_mm = spk_t[torch.from_numpy(mm_perm)]
    labels_mm = labels_np[mm_perm]
    pred_mm = _infer_windows(model, eeg_t, cands_mm, spk_mm, device)
    res_mm = _score(
        "eeg_audio_mismatch",
        labels_mm,
        pred_mm,
        base_acc=base_acc,
        meta={
            "changes": "inputs (EEG paired with subject/trial-disjoint audio & its label)",
            "seed": seed + 202,
            "same_trial_pairs": int(np.sum(trial_ids_np[mm_perm] == trial_ids_np)),
            "same_tid_pairs": int(np.sum(content_tids_np[mm_perm] == content_tids_np)),
            "same_subject_pairs": int(np.sum(subjects_np[mm_perm] == subjects_np)),
        },
    )

    # 5. Wrong attended-speaker labels
    wrong_y = generate_balanced_wrong_labels(labels_np, seed=seed + 303)
    res_wrong = _score(
        "wrong_labels",
        wrong_y,
        pred_real,
        base_acc=base_acc,
        meta={
            "changes": "labels (independent balanced permutation)",
            "seed": seed + 303,
            "accidental_match_rate": float(np.mean(wrong_y == labels_np)),
        },
    )

    # 6. Candidate audio permutation invariance
    rng_perm = np.random.default_rng(seed + 404)
    K = cands_np.shape[1]
    slot_perms = np.stack([rng_perm.permutation(K) for _ in range(N)], axis=0)
    cands_perm = np.empty_like(cands_np)
    spk_perm = np.empty_like(spk_of_slot_np)
    labels_perm = np.empty_like(labels_np)
    for i in range(N):
        pi = slot_perms[i]
        cands_perm[i] = cands_np[i, pi]
        spk_perm[i] = spk_of_slot_np[i, pi]
        labels_perm[i] = int(np.where(pi == labels_np[i])[0][0])

    pred_perm_slots = _infer_windows(
        model, eeg_t, torch.from_numpy(cands_perm), torch.from_numpy(spk_perm), device
    )
    # Map predictions back to original candidate ordering via pi[pred_perm_slots[i]]
    pred_inv_mapped = np.array([slot_perms[i, pred_perm_slots[i]] for i in range(N)], dtype=np.int64)
    res_cand_perm = _score(
        "candidate_audio_permutation",
        labels_perm,
        pred_perm_slots,
        base_acc=base_acc,
        meta={
            "changes": "candidate_ordering + consistent labels (invariance test)",
            "seed": seed + 404,
            "inverse_mapped_exact_agreement": float(np.mean(pred_inv_mapped == pred_real)),
        },
    )

    # 7. EEG time shift (positive and negative offsets)
    shift_results: dict[str, Any] = {}
    for s in shifts:
        eeg_s = shift_eeg_temporal(eeg_np, s)
        pred_s = _infer_windows(model, torch.from_numpy(eeg_s), cands_t, spk_t, device)
        shift_results[f"shift_{s:+d}_samp"] = _score(
            f"eeg_time_shift_{s:+d}",
            labels_np,
            pred_s,
            base_acc=base_acc,
            meta={
                "changes": "inputs (temporal shift with zero-padded boundary)",
                "shift_samples": int(s),
                "shift_ms_at_64hz": float(s * 1000.0 / 64.0),
            },
        )

    return {
        "real_eeg": res_real,
        "zero_eeg": res_zero,
        "shuffled_eeg_time": res_shuf,
        "eeg_audio_mismatch": res_mm,
        "wrong_labels": res_wrong,
        "candidate_audio_permutation": res_cand_perm,
        "eeg_time_shifts": shift_results,
    }
