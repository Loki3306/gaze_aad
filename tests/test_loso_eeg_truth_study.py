"""Unit tests for forensic 16-fold LOSO & doubly-disjoint truth study (`scripts/80_loso_eeg_truth_study.py`)."""

from __future__ import annotations

import importlib
import json
from pathlib import Path

import numpy as np
import pytest


def test_verify_disjoint_indices_catches_subject_and_content_leakage() -> None:
    s80 = importlib.import_module("scripts.80_loso_eeg_truth_study")
    subjs = np.array([1, 1, 2, 2, 3, 3])
    conts = np.array([10, 11, 10, 11, 10, 11])

    # Valid LOSO (S3 in test, S2 in val, S1 in train)
    s80.verify_disjoint_indices(
        np.array([0, 1]), np.array([2, 3]), np.array([4, 5]), subjs, conts, require_content_disjoint=False
    )

    # Fails when require_content_disjoint=True because content 10 & 11 overlap
    with pytest.raises(AssertionError, match="CONTENT LEAKAGE"):
        s80.verify_disjoint_indices(
            np.array([0, 1]), np.array([2, 3]), np.array([4, 5]), subjs, conts, require_content_disjoint=True
        )

    # Valid Doubly-Disjoint (S1/c10 in train, S2/c10 in val, S3/c11 in test)
    s80.verify_disjoint_indices(
        np.array([0]), np.array([2]), np.array([5]), subjs, conts, require_content_disjoint=True
    )

    # Fails on subject leakage
    with pytest.raises(AssertionError, match="SUBJECT LEAKAGE"):
        s80.verify_disjoint_indices(
            np.array([0, 4]), np.array([2]), np.array([5]), subjs, conts, require_content_disjoint=False
        )


def test_loso_study_synthetic_smoke(tmp_path: Path) -> None:
    s80 = importlib.import_module("scripts.80_loso_eeg_truth_study")
    rc = s80.main(["--synthetic-smoke", "--out-dir", str(tmp_path)])
    assert rc == 0
    rep = json.loads((tmp_path / "loso_truth_summary.json").read_text(encoding="utf-8"))
    assert "loso_unseen_subject_8000" in rep
    assert "doubly_disjoint_unseen_subj_unseen_content" in rep
    assert "loso_zero_eeg_control" in rep
    # Zero-EEG on centred RefCAADModel without spatial head yields exact 0 logits -> 0.50 2-way tie accuracy
    assert abs(rep["loso_zero_eeg_control"]["acc_2way_10s"] - 0.5) < 1e-6
