"""Comprehensive data-leakage audit checks for MAESTRO splits and pipeline."""

from __future__ import annotations

from typing import Any

import pandas as pd

from src.splits.split_validator import validate_loso_folds, validate_within_folds


def run_leakage_audit(
    loso_folds: list[dict[str, Any]],
    within_folds: list[dict[str, Any]],
    trials_df: pd.DataFrame,
    audio_manifest: dict[str, dict[str, str]],
) -> dict[str, Any]:
    """Audit all 12 potential leakage vectors for MAESTRO Stage 1."""
    loso_res = validate_loso_folds(loso_folds)
    within_res = validate_within_folds(within_folds, trials_df)

    # Check whether audio stimuli are shared across subjects
    n_manifest_trials = len(audio_manifest)
    main_df = trials_df[trials_df["kind"] == "main"]
    labels_valid = bool(set(main_df["attended_speaker"].unique()).issubset({1, 2, 3, 4}))

    checks: list[dict[str, Any]] = [
        {
            "id": "L1_same_trial_in_multiple_partitions_within",
            "description": "Within-subject folds have zero trial overlap between train and test.",
            "status": "PASS" if within_res["all_folds_passed"] else "FAIL",
            "evidence": f"all_folds_passed={within_res['all_folds_passed']}",
        },
        {
            "id": "L2_overlapping_windows_across_partitions",
            "description": "Windowing operates strictly per-trial inside load_trial(), never crossing trial boundaries.",
            "status": "PASS_BY_DESIGN_TO_VERIFY_AT_STAGE2",
            "evidence": "Official dataloader.py slices windows inside load_trial(); Stage 2 windowing tests will assert disjoint trial_ids across splits.",
        },
        {
            "id": "L3_audio_stimulus_shared_across_loso_folds",
            "description": "Audio stimuli (105 trials) are shared across all 16 subjects; LOSO is subject-disjoint but NOT stimulus-disjoint.",
            "status": "KNOWN_LIMITATION",
            "evidence": f"audio_manifest has {n_manifest_trials} shared trial directories across 16 subjects. Do not claim stimulus generalization from LOSO alone.",
        },
        {
            "id": "L4_within_subject_stimulus_disjoint",
            "description": "Within-subject 5-fold split holds out disjoint trial_id stimuli per fold.",
            "status": "PASS" if within_res["each_main_trial_tested_once"] else "FAIL",
            "evidence": f"each_main_trial_tested_once={within_res['each_main_trial_tested_once']}",
        },
        {
            "id": "L5_candidate_audio_envelope_confound",
            "description": "Raw attended envelopes have ~4.8x higher RMS and distinct kurtosis; qmatch equalizes value multisets.",
            "status": "MITIGATED_BY_QMATCH",
            "evidence": "Verified in 04_audit_audio.py; Stage 2 must run audio_only_probe() before training.",
        },
        {
            "id": "L6_label_encoded_in_candidate_ordering",
            "description": "Candidate slots must be randomly/deterministically permuted per window in AADDataset.",
            "status": "PENDING_STAGE2_DATASET_TEST",
            "evidence": "Will be asserted on AADDataset in Stage 2.",
        },
        {
            "id": "L7_participant_identity_leakage",
            "description": "LOSO holds out entire subject(s) from training and validation.",
            "status": "PASS" if loso_res["all_folds_passed"] else "FAIL",
            "evidence": f"loso all_folds_passed={loso_res['all_folds_passed']}, each_subject_held_out_once={loso_res['each_subject_held_out_once']}",
        },
        {
            "id": "L8_trial_metadata_entering_model",
            "description": "trials.csv metadata (snr_db, device powers, attended_speaker) must never enter model inputs.",
            "status": "PASS_BY_DESIGN_STAGE1",
            "evidence": "Stage 1 only audits metadata; Stage 2 DataLoader will exclude metadata columns.",
        },
        {
            "id": "L9_normalization_using_test_statistics",
            "description": "Official EEG/audio z-scoring is strictly per-trial (never across-trial/test-set statistics).",
            "status": "PASS_BY_INSPECTION",
            "evidence": "Verified in MAESTRO_ref/scripts/dataloader.py (_zscore runs per trial).",
        },
        {
            "id": "L10_preprocessing_across_train_test_boundaries",
            "description": "Filtering/referencing runs per-trial independently.",
            "status": "PASS_BY_INSPECTION",
            "evidence": "Verified in MAESTRO_ref/scripts/dataloader.py (filter_reference_eeg runs per trial).",
        },
        {
            "id": "L11_validation_checkpoint_selection_contamination",
            "description": "Inner validation must be carved strictly from train_subjects (LOSO) or train_trials (within), never test.",
            "status": "UNKNOWN",
            "evidence": "Training has not started; must be asserted in Stage 2 training loop.",
        },
        {
            "id": "L12_labels_valid_and_training_trials_excluded",
            "description": "All main trial labels are in {1,2,3,4} and training_* trials are excluded from official eval folds.",
            "status": "PASS" if (labels_valid and within_res["all_folds_passed"]) else "FAIL",
            "evidence": f"labels_valid={labels_valid}, n_training_excluded={within_res['n_training_trials_excluded']}",
        },
    ]

    return {
        "loso_summary": {k: v for k, v in loso_res.items() if k != "folds"},
        "within_summary": {k: v for k, v in within_res.items() if k != "folds"},
        "checks": checks,
    }
