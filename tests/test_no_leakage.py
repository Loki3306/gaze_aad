"""Unit tests for data-leakage audit and split/batch isolation assertions."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.preprocessing.audio_preprocessing import make_candidate_bank
from src.preprocessing.windowing import (
    AADDataset,
    SubjectBatchSampler,
    carve_inner_val,
    carve_inner_val_content,
    get_official_split_windows,
)
from src.splits.leakage_audit import run_leakage_audit
from src.splits.split_validator import EXPECTED_SUBJECTS


def _make_valid_loso_folds() -> list[dict]:
    return [
        {
            "fold": i,
            "setting": "loso",
            "test_subjects": [te_subj],
            "train_subjects": [s for s in EXPECTED_SUBJECTS if s != te_subj],
            "trial_disjoint": True,
        }
        for i, te_subj in enumerate(EXPECTED_SUBJECTS)
    ]


def _make_valid_within_folds_and_df():
    main_ids = [f"eval_{i:03d}" for i in range(1, 101)]
    rows = [
        {"trial_id": tid, "kind": "main", "attended_speaker": (i % 4) + 1}
        for i, tid in enumerate(main_ids)
    ]
    rows.append({"trial_id": "training_001", "kind": "training", "attended_speaker": 1})
    df = pd.DataFrame(rows)
    folds = []
    for k in range(5):
        te = main_ids[k * 20:(k + 1) * 20]
        tr = [t for t in main_ids if t not in set(te)]
        folds.append({
            "fold": k,
            "setting": "intra",
            "train_trials": tr,
            "test_trials": te,
            "trial_disjoint": True,
        })
    return folds, df


def test_run_leakage_audit_reports_known_stimulus_sharing():
    loso = _make_valid_loso_folds()
    within, df = _make_valid_within_folds_and_df()
    manifest = {f"eval_{i:03d}": {"1": "a.flac"} for i in range(1, 101)}

    rep = run_leakage_audit(loso, within, df, manifest)
    by_id = {c["id"]: c for c in rep["checks"]}

    assert by_id["L1_same_trial_in_multiple_partitions_within"]["status"] == "PASS"
    assert by_id["L3_audio_stimulus_shared_across_loso_folds"]["status"] == "KNOWN_LIMITATION"
    assert by_id["L7_participant_identity_leakage"]["status"] == "PASS"
    assert by_id["L11_validation_checkpoint_selection_contamination"]["status"] == "UNKNOWN"


def test_train_val_test_isolation_and_single_subject_batches():
    rng = np.random.default_rng(42)
    n_subj, n_trials_per_subj, w_per_t = 4, 5, 3
    n_trials = n_subj * n_trials_per_subj
    n_win = n_trials * w_per_t

    trial_ids = np.repeat(np.arange(n_trials), w_per_t)
    meta_subj = np.repeat(np.arange(1, n_subj + 1), n_trials_per_subj)
    meta_tid = np.tile([f"eval_{i:03d}" for i in range(1, n_trials_per_subj + 1)], n_subj)

    data = {
        "eeg": rng.normal(size=(n_win, 320, 32)).astype(np.float32),
        "audio": [rng.normal(size=(n_win, 320, 1)).astype(np.float32) for _ in range(4)],
        "att_idxs": np.zeros(n_win, dtype=np.int64),
        "trial_ids": trial_ids,
        "trial_meta_ids": np.arange(n_trials, dtype=np.int64),
        "trial_meta_subject": meta_subj,
        "trial_meta_tid": meta_tid,
    }

    loso_fold = {"setting": "loso", "train_subjects": ["S01", "S02", "S03"], "test_subjects": ["S04"]}
    tr_idx, te_idx = get_official_split_windows(data, loso_fold)
    assert len(set(tr_idx) & set(te_idx)) == 0
    tr_in, va_in = carve_inner_val(data, tr_idx, val_frac=0.33, seed=42)
    assert len(set(tr_in) & set(va_in)) == 0
    assert len(set(tr_in) & set(te_idx)) == 0
    assert len(set(va_in) & set(te_idx)) == 0

    within_fold = {
        "setting": "intra",
        "train_trials": ["eval_001", "eval_002", "eval_003", "eval_004"],
        "test_trials": ["eval_005"],
    }
    tr_w, te_w = get_official_split_windows(data, within_fold)
    tr_wc, va_wc = carve_inner_val_content(data, tr_w, val_frac=0.25, seed=42)
    assert len(set(tr_wc) & set(va_wc)) == 0
    assert len(set(va_wc) & set(te_w)) == 0

    bank = make_candidate_bank(data, construction="qmatch", window_sec=5.0, hop_sec=5.0)
    ds = AADDataset(data, tr_in, bank, train=True)
    sampler = SubjectBatchSampler(ds.subject, batch_size=4, shuffle=True, seed=0, min_batch=2)
    batches = list(sampler)
    assert len(batches) > 0
    for b in batches:
        assert len(set(ds.subject[b].tolist())) == 1
