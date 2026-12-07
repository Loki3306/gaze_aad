"""Automated integrity validation for MAESTRO official LOSO and within-subject splits."""

from __future__ import annotations

from collections import Counter
from typing import Any

import pandas as pd

EXPECTED_SUBJECTS = [f"S{i:02d}" for i in range(1, 17)]


def validate_loso_folds(
    folds: list[dict[str, Any]],
    expected_subjects: list[str] = EXPECTED_SUBJECTS,
) -> dict[str, Any]:
    """Validate all 16 LOSO folds for subject disjointness and full coverage."""
    exp_set = set(expected_subjects)
    seen_test_subjects: list[str] = []
    fold_reports: list[dict[str, Any]] = []
    all_passed = True

    for f in folds:
        tr = set(f.get("train_subjects", []))
        te = set(f.get("test_subjects", []))
        overlap = sorted(tr & te)
        union = tr | te
        ok = (
            f.get("setting") == "loso"
            and len(te) == 1
            and len(tr) == len(expected_subjects) - 1
            and len(overlap) == 0
            and union == exp_set
            and bool(f.get("trial_disjoint", False))
        )
        if not ok:
            all_passed = False
        seen_test_subjects.extend(sorted(te))
        fold_reports.append({
            "fold": f.get("fold"),
            "setting": f.get("setting"),
            "n_train_subjects": len(tr),
            "n_test_subjects": len(te),
            "test_subjects": sorted(te),
            "subject_overlap": overlap,
            "covers_all_subjects": union == exp_set,
            "passed": ok,
        })

    covers_each_once = sorted(seen_test_subjects) == sorted(expected_subjects)
    if not covers_each_once:
        all_passed = False

    return {
        "n_folds": len(folds),
        "all_folds_passed": all_passed,
        "each_subject_held_out_once": covers_each_once,
        "folds": fold_reports,
    }


def validate_within_folds(
    folds: list[dict[str, Any]],
    trials_df: pd.DataFrame,
) -> dict[str, Any]:
    """Validate all 5 within-subject folds for trial/content disjointness and label balance."""
    main_df = trials_df[trials_df["kind"] == "main"].copy()
    main_trials = set(main_df["trial_id"].tolist())
    training_trials = set(trials_df[trials_df["kind"] != "main"]["trial_id"].tolist())
    att_map = dict(zip(main_df["trial_id"], main_df["attended_speaker"]))

    seen_test_trials: list[str] = []
    fold_reports: list[dict[str, Any]] = []
    all_passed = True

    for f in folds:
        tr = set(f.get("train_trials", []))
        te = set(f.get("test_trials", []))
        overlap = sorted(tr & te)
        union = tr | te
        has_training_leak = sorted((tr | te) & training_trials)

        te_labels = Counter(int(att_map[t]) for t in te if t in att_map)
        tr_labels = Counter(int(att_map[t]) for t in tr if t in att_map)

        ok = (
            f.get("setting") in ("intra", "within")
            and len(overlap) == 0
            and len(has_training_leak) == 0
            and union == main_trials
            and bool(f.get("trial_disjoint", False))
        )
        if not ok:
            all_passed = False
        seen_test_trials.extend(sorted(te))
        fold_reports.append({
            "fold": f.get("fold"),
            "setting": f.get("setting"),
            "n_train_trials": len(tr),
            "n_test_trials": len(te),
            "trial_overlap": overlap,
            "training_trials_included": has_training_leak,
            "covers_all_main_trials": union == main_trials,
            "train_label_dist": dict(sorted(tr_labels.items())),
            "test_label_dist": dict(sorted(te_labels.items())),
            "passed": ok,
        })

    covers_each_once = sorted(seen_test_trials) == sorted(main_trials)
    if not covers_each_once:
        all_passed = False

    return {
        "n_folds": len(folds),
        "all_folds_passed": all_passed,
        "each_main_trial_tested_once": covers_each_once,
        "n_main_trials": len(main_trials),
        "n_training_trials_excluded": len(training_trials),
        "folds": fold_reports,
    }
