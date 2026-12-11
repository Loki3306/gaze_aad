"""Unit and integration tests for Stage 0 logit export, information evaluator, and Stage 1 C1 CCA."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from src.evaluation.information_screen import (
    compare_against_reference,
    compute_prob_metrics,
    load_fold_logits_npz,
)
from src.models.e7_gammatone_cca import E7GammatoneCCACompatibility
from src.models.ref_c_aad import RefCAADModel

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_mod(rel_path: str, name: str):
    p = REPO_ROOT / rel_path
    spec = importlib.util.spec_from_file_location(name, p)
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(mod)
    return mod


def test_information_screen_metrics_and_paired_comparison() -> None:
    # Uniform logits -> ce_bits == 2.0, skill_bits == 0.0, acc == 0.25
    lg_unif = np.zeros((4, 4), dtype=np.float32)
    y = np.array([0, 1, 2, 3], dtype=np.int64)
    m_u = compute_prob_metrics(lg_unif, y)
    assert abs(m_u["ce_bits"] - 2.0) < 1e-6
    assert abs(m_u["skill_bits"]) < 1e-6
    assert abs(m_u["brier_score"] - 0.75) < 1e-6

    # Worse-than-uniform logits -> negative skill_bits
    lg_bad = np.array([[0, 5, 5, 5], [5, 0, 5, 5], [5, 5, 0, 5], [5, 5, 5, 0]], dtype=np.float32)
    m_b = compute_prob_metrics(lg_bad, y)
    assert m_b["skill_bits"] < 0.0

    # Good logits vs uniform reference
    lg_good = np.eye(4, dtype=np.float32) * 4.0
    ctid = np.array(["c0", "c0", "c1", "c1"])
    cmp_res = compare_against_reference(lg_good, lg_unif, y, ctid, n_boot=100, seed=42)
    assert cmp_res["delta_acc"] == 0.75
    assert cmp_res["delta_ce_bits"] > 1.5
    assert cmp_res["fixed_count"] == 3 and cmp_res["broken_count"] == 0


def test_e7_gammatone_cca_shapes_and_zero_eeg_invariant() -> None:
    rng = np.random.default_rng(11)
    N, T, C, K = 16, 640, 6, 4
    eeg_b = rng.normal(0.0, 1.0, size=(N, T, C, 4)).astype(np.float32)
    cands = rng.normal(0.0, 1.0, size=(N, K, T, 8)).astype(np.float32)
    att = np.arange(N) % K
    groups = np.arange(N) // 2

    cca = E7GammatoneCCACompatibility(n_components=3, cca_reg=1.0)
    cca.fit_cca_projections(eeg_b, cands[np.arange(N), att])
    phi = cca.extract_compatibility_features(eeg_b, cands)
    assert phi.shape == (N, K, 32)
    assert np.all(np.isfinite(phi))

    scale, theta, _ = cca.fit_shared_head(phi, att, groups, seed=42)
    logits = cca.score_shared_head(phi, scale, theta)
    assert logits.shape == (N, K)

    # Zero-EEG invariant
    phi_z = cca.extract_compatibility_features(np.zeros_like(eeg_b), cands)
    logits_z = cca.score_shared_head(phi_z, scale, theta)
    assert np.max(np.abs(logits_z)) <= 1e-6


def test_stage0_export_and_stage1_cca_end_to_end_smoke(tmp_path: Path) -> None:
    m24 = _load_mod("scripts/24_train_ref_c.py", "m24_export_smoke")
    m26 = _load_mod("scripts/26_screen_e7_gammatone_cca.py", "m26_cca_smoke")

    rng = np.random.default_rng(77)
    n_trials, win_per_trial, T, C, K, M = 40, 2, 640, 6, 4, 8
    N = n_trials * win_per_trial
    fake_data = {
        "eeg": rng.normal(0.0, 1.0, size=(N, T, C)).astype(np.float32),
        "eeg_bands": rng.normal(0.0, 1.0, size=(N, T, C, 4)).astype(np.float32),
        "audio": [rng.normal(0.0, 1.0, size=(N, T, M)).astype(np.float32) for _ in range(K)],
        "att_idxs": np.repeat(np.arange(n_trials) % K, win_per_trial).astype(np.int64),
        "trial_ids": np.repeat(np.arange(n_trials), win_per_trial).astype(np.int64),
        "trial_meta_ids": np.arange(n_trials, dtype=np.int64),
        "trial_meta_att_idx": (np.arange(n_trials) % K).astype(np.int64),
        "trial_meta_subject": np.array([1 if i < 20 else 2 for i in range(n_trials)], dtype=np.int64),
        "trial_meta_tid": np.array([f"eval_{i + 1:03d}" for i in range(n_trials)], dtype=object),
    }
    fake_folds = [
        {
            "fold": 0,
            "setting": "within",
            "train_trials": [f"eval_{i + 1:03d}" for i in range(32)],
            "test_trials": [f"eval_{i + 1:03d}" for i in range(32, 40)],
        }
    ]

    ckpt_dir = tmp_path / "ckpts"
    ckpt_dir.mkdir()
    ref_model = RefCAADModel(n_eeg_ch=6, norm_mode="group", n_segments=5, audio_n_bands=8)
    torch.save(ref_model.state_dict(), ckpt_dir / "fold_00.pt")

    export_dir = tmp_path / "exported"
    with (
        patch.object(m24, "build_eeg_subset_dataset", return_value=fake_data),
        patch.object(m24, "load_within_splits", return_value=fake_folds),
    ):
        exp_res = m24.main([
            "--export-logits-only",
            "--ckpt-dir", str(ckpt_dir),
            "--out-dir", str(export_dir),
            "--norm-mode", "group",
            "--n-segments", "5",
            "--audio-feature-type", "gammatone8_modeq4_8_qmatch",
            "--audio-n-bands", "8",
            "--folds", "0",
            "--cpu",
        ])

    npz_path = export_dir / "h1b_fold_00_logits.npz"
    assert npz_path.exists()
    cal = load_fold_logits_npz(npz_path, split_filter="calibration")
    te = load_fold_logits_npz(npz_path, split_filter="outer_test")
    assert set(cal.keys()) >= {"logits", "true_slot", "spk_of_slot", "subject", "content_tid", "trial_id", "window_index", "split"}
    assert len(te["logits"]) == 16
    assert exp_res["folds"][0]["negative_controls"]["zero_eeg"] == 0.25

    screen_dir = tmp_path / "screen"
    with (
        patch.object(m26, "build_e7_and_gammatone8_dataset", return_value=fake_data),
        patch.object(m26, "load_within_splits", return_value=fake_folds),
    ):
        scr_res = m26.run_screening(m26.parse_args([
            "--h1b-logits-dir", str(export_dir),
            "--out-dir", str(screen_dir),
            "--folds", "0",
        ]))

    assert (screen_dir / "information_screen.csv").exists()
    assert (screen_dir / "representation_ablation.csv").exists()
    assert (screen_dir / "e7_gammatone_compatibility.csv").exists()
    assert len(scr_res["compat_rows"]) == 32
    assert scr_res["negative_controls"]["zero_eeg_max_abs_logit"] <= 1e-6
