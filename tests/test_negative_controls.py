"""Automated tests for Stage 2.3 negative controls and invariance assertions."""

from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import DataLoader

from src.evaluation.maestro_evaluator import Evaluator
from src.evaluation.negative_controls import (
    build_subject_trial_disjoint_mismatch,
    generate_balanced_wrong_labels,
    run_all_seven_controls,
    shift_eeg_temporal,
    shuffle_eeg_time_per_window,
)
from src.models.maestro_classification import AADModel
from src.preprocessing.audio_preprocessing import make_candidate_bank
from src.preprocessing.windowing import AADDataset, collate_fn


def _make_synthetic_test_set(seed: int = 0):
    rng = np.random.default_rng(seed)
    n_win, T = 24, 320
    # 4 subjects x 6 distinct trials = 24 windows
    trial_ids = np.arange(n_win, dtype=np.int64)
    subjects = np.repeat(np.arange(1, 5, dtype=np.int64), 6)
    tids = np.array([f"eval_{i + 1:03d}" for i in range(n_win)], dtype=object)

    data = {
        "eeg": rng.normal(size=(n_win, T, 32)).astype(np.float32),
        "audio": [rng.normal(size=(n_win, T, 1)).astype(np.float32) for _ in range(4)],
        "att_idxs": np.array([i % 4 for i in range(n_win)], dtype=np.int64),
        "trial_ids": trial_ids,
        "trial_meta_ids": trial_ids.copy(),
        "trial_meta_subject": subjects,
        "trial_meta_tid": tids,
    }
    bank = make_candidate_bank(data, construction="qmatch", window_sec=5.0, hop_sec=5.0)
    idx = np.arange(n_win)
    ds = AADDataset(data, idx, bank, train=False)

    eeg_np = np.stack([ds[i][0].numpy() for i in range(n_win)], axis=0)
    cands_np = np.stack([ds[i][4].numpy() for i in range(n_win)], axis=0)
    labels_np = np.array([ds[i][5] for i in range(n_win)], dtype=np.int64)
    spk_np = np.stack([ds[i][6].numpy() for i in range(n_win)], axis=0)
    return data, ds, eeg_np, cands_np, labels_np, spk_np, subjects, trial_ids, tids


def test_shuffle_eeg_preserves_channel_distributions():
    rng = np.random.default_rng(1)
    eeg = rng.normal(size=(6, 128, 32)).astype(np.float32)
    shuf = shuffle_eeg_time_per_window(eeg, seed=123)
    assert not np.allclose(eeg, shuf)
    np.testing.assert_allclose(np.sort(eeg, axis=1), np.sort(shuf, axis=1), atol=1e-7)


def test_mismatch_never_pairs_same_trial_or_subject():
    subjects = np.repeat(np.arange(1, 5), 6)
    trial_ids = np.arange(24)
    tids = np.array([f"eval_{i + 1:03d}" for i in range(24)], dtype=object)
    perm = build_subject_trial_disjoint_mismatch(subjects, trial_ids, tids, seed=99)
    assert np.all(perm != np.arange(24))
    assert np.all(trial_ids[perm] != trial_ids)
    assert np.all(tids[perm] != tids)
    assert np.all(subjects[perm] != subjects)


def test_wrong_labels_preserve_exact_class_balance():
    labels = np.array([0, 1, 2, 3] * 10, dtype=np.int64)
    wrong = generate_balanced_wrong_labels(labels, seed=7)
    assert np.array_equal(np.bincount(labels), np.bincount(wrong))


def test_time_shift_deterministic_boundary_handling():
    eeg = np.arange(10, dtype=np.float32).reshape(1, 10, 1)
    pos = shift_eeg_temporal(eeg, 3)
    neg = shift_eeg_temporal(eeg, -3)
    np.testing.assert_allclose(pos[0, :3, 0], 0.0)
    np.testing.assert_allclose(pos[0, 3:, 0], np.arange(7, dtype=np.float32))
    np.testing.assert_allclose(neg[0, :7, 0], np.arange(3, 10, dtype=np.float32))
    np.testing.assert_allclose(neg[0, 7:, 0], 0.0)


def test_all_seven_controls_reproducibility_and_candidate_invariance():
    torch.manual_seed(0)
    _, ds, eeg_np, cands_np, labels_np, spk_np, subjects, trial_ids, tids = _make_synthetic_test_set(seed=0)
    model = AADModel(mode="eeg")
    loader = DataLoader(ds, batch_size=8, shuffle=False, collate_fn=collate_fn)
    eval_res = Evaluator(model, loader, torch.device("cpu")).battery(n_shuffle=2)

    rep1 = run_all_seven_controls(
        model, eeg_np, cands_np, labels_np, spk_np, subjects, trial_ids, tids,
        device=torch.device("cpu"), seed=42,
    )
    rep2 = run_all_seven_controls(
        model, eeg_np, cands_np, labels_np, spk_np, subjects, trial_ids, tids,
        device=torch.device("cpu"), seed=42,
    )

    # Real EEG reproduces Evaluator accuracy within numerical tolerance
    assert abs(rep1["real_eeg"]["accuracy"] - eval_res["accuracy"]) <= 1e-5
    # Candidate permutation invariance is exact (1.0)
    assert rep1["candidate_audio_permutation"]["metadata"]["inverse_mapped_exact_agreement"] == 1.0
    # Identical test window count across all controls
    assert rep1["real_eeg"]["n_windows"] == rep1["zero_eeg"]["n_windows"] == len(labels_np)
    # Repeated execution with same seed produces identical results
    assert rep1["shuffled_eeg_time"]["accuracy"] == rep2["shuffled_eeg_time"]["accuracy"]
    assert rep1["eeg_audio_mismatch"]["accuracy"] == rep2["eeg_audio_mismatch"]["accuracy"]
