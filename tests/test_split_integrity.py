"""Unit tests for official LOSO and within-subject split validation."""

from __future__ import annotations

import pandas as pd

from src.splits.split_validator import (
    EXPECTED_SUBJECTS,
    validate_loso_folds,
    validate_within_folds,
)


def _make_valid_loso_folds() -> list[dict]:
    folds = []
    for i, te_subj in enumerate(EXPECTED_SUBJECTS):
        folds.append({
            "fold": i,
            "setting": "loso",
            "test_subjects": [te_subj],
            "train_subjects": [s for s in EXPECTED_SUBJECTS if s != te_subj],
            "trial_disjoint": True,
        })
    return folds


def _make_valid_within_folds_and_df():
    main_ids = [f"eval_{i:03d}" for i in range(1, 101)]
    rows = [{"trial_id": tid, "kind": "main", "attended_speaker": (i % 4) + 1} for i, tid in enumerate(main_ids)]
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


def test_validate_loso_folds_passes_and_catches_overlap():
    folds = _make_valid_loso_folds()
    res = validate_loso_folds(folds)
    assert res["all_folds_passed"] is True
    assert res["each_subject_held_out_once"] is True

    folds[0]["train_subjects"].append("S01")
    bad = validate_loso_folds(folds)
    assert bad["all_folds_passed"] is False


def test_validate_within_folds_passes_and_catches_training_leak():
    folds, df = _make_valid_within_folds_and_df()
    res = validate_within_folds(folds, df)
    assert res["all_folds_passed"] is True
    assert res["each_main_trial_tested_once"] is True

    folds[0]["train_trials"].append("training_001")
    bad = validate_within_folds(folds, df)
    assert bad["all_folds_passed"] is False
