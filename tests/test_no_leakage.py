"""Unit tests for data-leakage audit assertions."""

from __future__ import annotations

from src.splits.leakage_audit import run_leakage_audit
from tests.test_split_integrity import _make_valid_loso_folds, _make_valid_within_folds_and_df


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
