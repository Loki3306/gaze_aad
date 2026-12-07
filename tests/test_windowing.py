"""Unit tests for MAESTRO windowing, nominal 30s padding, and AADDataset."""

from __future__ import annotations

import numpy as np
import pytest

from src.preprocessing.audio_preprocessing import make_candidate_bank
from src.preprocessing.windowing import AADDataset, window_trial_arrays


@pytest.mark.parametrize(
    "window_sec,hop_sec,expected_n_win",
    [
        (30.0, 30.0, 1),
        (20.0, 10.0, 2),
        (15.0, 7.5, 3),
        (10.0, 5.0, 5),
        (5.0, 2.5, 11),
    ],
)
def test_window_counts_with_nominal_30s_padding(window_sec, hop_sec, expected_n_win):
    rng = np.random.default_rng(0)
    # Simulate 1915-sample aligned trial (within 1s of nominal 1920 at 64 Hz)
    eeg = rng.normal(size=(1915, 32)).astype(np.float32)
    envs = [rng.normal(size=(1915, 1)).astype(np.float32) for _ in range(4)]

    out = window_trial_arrays(eeg, envs, attended_speaker=2, window_sec=window_sec, hop_sec=hop_sec)
    assert out is not None
    assert out["n_windows"] == expected_n_win
    assert out["effective_len"] == 1920
    assert out["eeg"].shape == (expected_n_win, int(round(window_sec * 64)), 32)
    assert (out["att_idxs"] == 1).all()


def test_aad_dataset_permutation_and_label_invariance():
    rng = np.random.default_rng(1)
    n_win, T = 10, 640
    # Make each speaker's envelope uniquely identifiable by constant offset + noise
    audio = [
        np.full((n_win, T, 1), float(k + 1), dtype=np.float32) + rng.normal(0, 0.01, (n_win, T, 1)).astype(np.float32)
        for k in range(4)
    ]
    att_idxs = np.array([i % 4 for i in range(n_win)], dtype=np.int64)
    data = {
        "eeg": rng.normal(size=(n_win, T, 32)).astype(np.float32),
        "audio": audio,
        "att_idxs": att_idxs,
        "trial_ids": np.arange(n_win, dtype=np.int64) // 5,
        "trial_meta_ids": np.array([0, 1], dtype=np.int64),
        "trial_meta_subject": np.array([1, 2], dtype=np.int64),
        "trial_meta_tid": np.array(["eval_001", "eval_002"], dtype=object),
    }
    bank = make_candidate_bank(data, construction="raw", window_sec=10.0, hop_sec=5.0)
    idx = np.arange(n_win)

    ds_eval_a = AADDataset(data, idx, bank, train=False)
    ds_eval_b = AADDataset(data, idx, bank, train=False)
    for i in range(n_win):
        item_a = ds_eval_a[i]
        item_b = ds_eval_b[i]
        # Eval slot permutation is deterministic
        assert item_a[5] == item_b[5]
        assert (item_a[6] == item_b[6]).all()
        # Label always points to the true attended speaker regardless of slot permutation
        true_spk = int(att_idxs[i])
        assert int(item_a[6][item_a[5]]) == true_spk
        # Gaze/IMU/Video are strictly None
        assert item_a[1] is None and item_a[2] is None and item_a[3] is None

    # Train mode permutes slots across calls while preserving true speaker at label index
    ds_train = AADDataset(data, idx, bank, train=True)
    perms = [tuple(ds_train[0][6].tolist()) for _ in range(12)]
    assert len(set(perms)) > 1
    for p_idx in range(12):
        item = ds_train[0]
        assert int(item[6][item[5]]) == int(att_idxs[0])
