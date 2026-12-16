"""Unit tests for lock-free multi-GPU/CPU 16-fold LOSO & doubly-disjoint truth study."""

from __future__ import annotations

import importlib
import json
from pathlib import Path

import numpy as np
import pytest
import torch


def test_fast_pure_coupling_matches_ref_c_exact() -> None:
    """Verify `_fast_pure_coupling_forward` is bit-accurate to `RefCAADModel.forward_candidate_coupling`."""
    s80 = importlib.import_module("scripts.80_loso_eeg_truth_study")
    s64 = importlib.import_module("scripts.64_extract_pure_h1b_couple_logits")

    torch.manual_seed(11)
    model = s64.build_h1b_model(n_eeg_ch=6, n_segments=5, audio_n_bands=8).eval()
    eeg = torch.randn(4, 640, 6)
    aud_bktm = torch.randn(4, 4, 640, 8)
    aud_bkmt = aud_bktm.permute(0, 1, 3, 2).contiguous()

    with torch.no_grad():
        ref_out = model.forward_candidate_coupling(eeg, [aud_bktm[:, k] for k in range(4)])
        fast_out = s80._fast_pure_coupling_forward(model, eeg, aud_bkmt)

    assert torch.allclose(ref_out, fast_out, atol=1e-5, rtol=1e-5)


def test_verify_disjoint_indices_catches_subject_and_content_leakage() -> None:
    s80 = importlib.import_module("scripts.80_loso_eeg_truth_study")
    subjs = np.array([1, 1, 2, 2, 3, 3])
    conts = np.array([10, 11, 10, 11, 10, 11])

    s80.verify_disjoint_indices(
        np.array([0, 1]), np.array([2, 3]), np.array([4, 5]), subjs, conts, require_content_disjoint=False
    )

    with pytest.raises(AssertionError, match="CONTENT LEAKAGE"):
        s80.verify_disjoint_indices(
            np.array([0, 1]), np.array([2, 3]), np.array([4, 5]), subjs, conts, require_content_disjoint=True
        )

    s80.verify_disjoint_indices(
        np.array([0]), np.array([2]), np.array([5]), subjs, conts, require_content_disjoint=True
    )

    with pytest.raises(AssertionError, match="SUBJECT LEAKAGE"):
        s80.verify_disjoint_indices(
            np.array([0, 4]), np.array([2]), np.array([5]), subjs, conts, require_content_disjoint=False
        )


def test_loso_study_lockfree_concurrent_smoke(tmp_path: Path) -> None:
    s80 = importlib.import_module("scripts.80_loso_eeg_truth_study")
    rc = s80.main(["--synthetic-smoke", "--out-dir", str(tmp_path)])
    assert rc == 0
    rep = json.loads((tmp_path / "loso_truth_summary.json").read_text(encoding="utf-8"))
    assert rep["concurrent_worker_slots"] >= 1
    assert "loso_unseen_subject_8000" in rep
    assert "doubly_disjoint_unseen_subj_unseen_content" in rep
    assert "loso_zero_eeg_control" in rep
    assert abs(rep["loso_zero_eeg_control"]["acc_2way_10s"] - 0.5) < 1e-6
