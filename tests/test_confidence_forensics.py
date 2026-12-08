"""Unit and CPU smoke tests for CONF-002 EEG zero-input and confidence forensics."""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.evaluation.confidence_forensics import (
    compute_binary_auroc,
    compute_correct_vs_incorrect_auroc,
    compute_embedding_boundary_stats,
    compute_pathway_metrics,
    evaluate_fold_threshold_acceptance,
    paired_auroc_group_bootstrap,
)
from src.models.wave1_aad import Wave1AADModel


def _load_script21():
    p = REPO_ROOT / "scripts" / "21_run_conf002_forensic.py"
    spec = importlib.util.spec_from_file_location("conf002_forensic_21", p)
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(mod)
    return mod


def test_fused_equals_couple_plus_spatial_and_raises_on_mismatch():
    rng = np.random.default_rng(0)
    couple = rng.normal(size=(24, 4))
    spatial = rng.normal(size=(24, 4))
    fused = couple + spatial
    labels = np.argmax(fused, axis=-1)

    metrics = compute_pathway_metrics(couple, spatial, fused, labels, atol=1e-6)
    assert metrics["fused_identity_max_diff"] <= 1e-12
    assert metrics["fused_acc"] == 1.0

    bad_fused = fused.copy()
    bad_fused[0, 0] += 1e-4
    with pytest.raises(AssertionError):
        compute_pathway_metrics(couple, spatial, bad_fused, labels, atol=1e-6)


def test_branch_ablations_coupling_spatial_fused():
    # Construct logits where coupling-only is 100% accurate, spatial-only is 0%, fused is 50%
    labels = np.array([0, 1, 2, 3], dtype=np.int64)
    couple = np.array(
        [
            [3.0, 0.0, 0.0, 0.0],
            [0.0, 3.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    spatial = np.array(
        [
            [0.0, 1.0, 0.0, 0.0],
            [1.0, 0.0, 0.0, 0.0],
            [2.0, 0.0, 0.0, 0.0],
            [2.0, 0.0, 0.0, 0.0],
        ],
        dtype=np.float64,
    )
    fused = couple + spatial
    pm = compute_pathway_metrics(couple, spatial, fused, labels, atol=1e-6)
    assert pm["coupling_only_acc"] == pytest.approx(1.0)
    assert pm["spatial_only_acc"] == pytest.approx(0.0)
    assert pm["fused_acc"] == pytest.approx(0.5)
    assert len(pm["coupling_pred_dist"]) == 4
    assert sum(pm["fused_pred_dist"]) == pytest.approx(1.0)


def test_brain_override_zero_gives_zero_coupling_while_zero_eeg_gives_nonzero_embedding():
    torch.manual_seed(7)
    model = Wave1AADModel(n_eeg_ch=6)
    model.eval()

    bsz, n_t = 3, 192
    eeg_zero = torch.zeros(bsz, n_t, 6)
    audio = [torch.randn(bsz, n_t, 1) for _ in range(4)]
    spk_of_slot = torch.tensor([[0, 1, 2, 3]] * bsz, dtype=torch.long)

    with torch.no_grad():
        out_zero_eeg = model(eeg=eeg_zero, audio=audio, spk_of_slot=spk_of_slot)
        brain_enc_from_zero = out_zero_eeg["brain_enc"]
        # DilatedEncoder has learned biases / GroupNorm / zero-padding -> non-zero embedding
        assert float(brain_enc_from_zero.abs().max().item()) > 1e-6

        zero_brain = torch.zeros_like(brain_enc_from_zero)
        out_zero_brain = model(
            eeg=eeg_zero,
            audio=audio,
            spk_of_slot=spk_of_slot,
            brain_override=zero_brain,
        )
        assert float(out_zero_brain["couple_logits"].abs().max().item()) == 0.0
        # Spatial logits still match because brain_override only replaces coupling input
        assert torch.allclose(
            out_zero_brain["spk_logits"]["eeg"],
            out_zero_eeg["spk_logits"]["eeg"],
            atol=1e-6,
        )


def test_candidate_slot_and_audio_invariance_under_paired_interventions():
    s21 = _load_script21()
    torch.manual_seed(11)
    model = Wave1AADModel(n_eeg_ch=6)
    model.eval()

    n_tot, n_t, k_cands = 8, 128, 4
    eeg = torch.randn(n_tot, n_t, 6)
    cands = torch.randn(n_tot, k_cands, n_t, 1)
    labels = torch.randint(0, k_cands, (n_tot,))
    perms = torch.stack([torch.randperm(k_cands) for _ in range(n_tot)], dim=0)

    class DummySplitGPU:
        def __init__(self):
            self.N = n_tot
            self.K = k_cands
            self.device = torch.device("cpu")
            self.eeg = eeg
            self.eval_cands = cands

        def iter_eval_batches(self, batch_size: int):
            for start in range(0, self.N, batch_size):
                end = min(self.N, start + batch_size)
                aud = [self.eval_cands[start:end, k] for k in range(self.K)]
                yield (
                    self.eeg[start:end],
                    None,
                    None,
                    None,
                    aud,
                    labels[start:end],
                    perms[start:end],
                    None,
                    None,
                )

    res = s21._evaluate_paired_interventions(model, DummySplitGPU(), seed=42, batch_size=4)
    assert res["audio_max_abs_diff"] == 0.0
    assert res["spk_of_slot_max_abs_diff"] == 0.0
    assert np.array_equal(res["spk_of_slot"], perms.numpy())
    assert np.array_equal(res["labels"], labels.numpy())
    assert res["real_eeg"]["fused"].shape == (n_tot, k_cands)
    assert float(np.max(np.abs(res["zero_brain_emb"]["couple"]))) == 0.0


def test_embedding_boundary_stats_uses_receptive_field():
    rf = 15  # bw = (15 - 1) // 2 = 7
    z = np.ones((4, 64, 8), dtype=np.float64)
    z[:, :7, :] = 3.0
    z[:, -7:, :] = 3.0

    stats = compute_embedding_boundary_stats(z, receptive_field=rf)
    assert stats["receptive_field"] == 15
    assert stats["boundary_width"] == 7
    assert stats["first_edge_rms"] == pytest.approx(3.0)
    assert stats["last_edge_rms"] == pytest.approx(3.0)
    assert stats["center_rms"] == pytest.approx(1.0)
    assert stats["boundary_to_center_rms_ratio"] == pytest.approx(3.0)
    assert stats["temporal_rms_profile"].shape == (64,)


def test_binary_auroc_orientation_and_degenerate_cases():
    pos = np.array([0.8, 0.9, 0.95])
    neg = np.array([0.1, 0.2, 0.3])
    assert compute_binary_auroc(pos, neg)["auroc"] == pytest.approx(1.0)
    assert compute_binary_auroc(neg, pos)["auroc"] == pytest.approx(0.0)
    assert compute_binary_auroc(np.ones(4), np.ones(4))["auroc"] == pytest.approx(0.5)
    assert np.isnan(compute_binary_auroc(np.array([]), neg)["auroc"])


def test_correct_vs_incorrect_auroc_and_undefined_cases():
    scores = np.array([0.9, 0.85, 0.2, 0.1])
    preds = np.array([0, 1, 2, 3])
    labels = np.array([0, 1, 0, 0])
    assert compute_correct_vs_incorrect_auroc(scores, preds, labels) == pytest.approx(1.0)
    # All correct -> undefined (nan)
    assert np.isnan(compute_correct_vs_incorrect_auroc(scores, labels, labels))
    # Constant scores -> undefined (nan)
    assert np.isnan(compute_correct_vs_incorrect_auroc(np.ones(4), preds, labels))


def test_group_bootstrap_samples_content_groups_not_windows():
    # Single group: resampling at the group level always picks the same full group,
    # so ci_low == ci_high == point AUROC (unlike window-level resampling).
    pos_1g = np.array([0.9, 0.8, 0.2, 0.7])
    neg_1g = np.array([0.1, 0.3, 0.6, 0.4])
    groups_1g = np.array([10, 10, 10, 10])
    res_1g = paired_auroc_group_bootstrap(pos_1g, neg_1g, groups_1g, n_boot=50, seed=123)
    assert res_1g["n_groups"] == 1
    assert res_1g["ci_low"] == pytest.approx(res_1g["auroc"])
    assert res_1g["ci_high"] == pytest.approx(res_1g["auroc"])

    # Multiple groups: CI brackets point estimate
    pos_mg = np.array([0.9, 0.85, 0.55, 0.6, 0.95, 0.4])
    neg_mg = np.array([0.2, 0.3, 0.5, 0.45, 0.1, 0.5])
    groups_mg = np.array([1, 1, 2, 2, 3, 3])
    res_mg = paired_auroc_group_bootstrap(pos_mg, neg_mg, groups_mg, n_boot=100, seed=7)
    assert res_mg["n_groups"] == 3
    assert res_mg["ci_low"] <= res_mg["auroc"] <= res_mg["ci_high"]


def test_evaluate_fold_threshold_acceptance_fold_specific():
    tbl = evaluate_fold_threshold_acceptance(
        real_scores=np.array([0.9, 0.7, 0.4, 0.8]),
        zero_scores=np.array([0.6, 0.5, 0.3, 0.75]),
        shuf_scores=np.array([0.8, 0.2, 0.1, 0.3]),
        mismatch_scores=np.array([0.1, 0.2, 0.3, 0.4]),
        threshold=0.7,
    )
    assert tbl["threshold"] == pytest.approx(0.7)
    assert tbl["real_acceptance"] == pytest.approx(0.75)
    assert tbl["zero_acceptance"] == pytest.approx(0.25)
    assert tbl["shuffled_acceptance"] == pytest.approx(0.25)
    assert tbl["mismatched_audio_acceptance"] == pytest.approx(0.0)


def test_conf002_end_to_end_cpu_smoke(tmp_path, monkeypatch):
    s21 = _load_script21()
    torch.manual_seed(42)

    base_dir = tmp_path / "ref_b"
    base_dir.mkdir()
    model = Wave1AADModel(n_eeg_ch=6)
    torch.save(model.state_dict(), base_dir / "fold_01.pt")

    n_tot, n_t, k_cands = 12, 128, 4
    eeg = torch.randn(n_tot, n_t, 6)
    cands = torch.randn(n_tot, k_cands, n_t, 1)
    labels = torch.randint(0, k_cands, (n_tot,))
    perms = torch.stack([torch.randperm(k_cands) for _ in range(n_tot)], dim=0)
    win_content = np.array([0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5], dtype=np.int64)
    win_subjects = np.zeros(n_tot, dtype=np.int64)

    class FakeSplitGPU:
        def __init__(self, _data, _bank, idx, device, train=False):
            idx_t = torch.as_tensor(idx, dtype=torch.long)
            self.N = len(idx)
            self.K = k_cands
            self.device = device
            self.eeg = eeg[idx_t]
            self.eval_cands = cands[idx_t]
            self._labels = labels[idx_t]
            self._perms = perms[idx_t]

        def iter_eval_batches(self, batch_size: int):
            for start in range(0, self.N, batch_size):
                end = min(self.N, start + batch_size)
                aud = [self.eval_cands[start:end, k] for k in range(self.K)]
                yield (
                    self.eeg[start:end],
                    None,
                    None,
                    None,
                    aud,
                    self._labels[start:end],
                    self._perms[start:end],
                    None,
                    None,
                )

    monkeypatch.setattr(s21, "get_default_cache_dir", lambda cache_dir=None: tmp_path)
    monkeypatch.setattr(s21, "resolve_montage_channels", lambda _m: [f"C{i}" for i in range(6)])
    monkeypatch.setattr(s21, "_load_h16", lambda: SimpleNamespace(MultiViewGPUSplitTensors=FakeSplitGPU))
    monkeypatch.setattr(s21, "build_eeg_subset_dataset", lambda **_kw: {"n": n_tot})
    monkeypatch.setattr(s21, "make_candidate_bank", lambda _d, **_kw: {"k": k_cands})
    monkeypatch.setattr(s21, "content_per_window", lambda _d: win_content)
    monkeypatch.setattr(s21, "subject_per_window", lambda _d: win_subjects)
    monkeypatch.setattr(s21, "audio_only_probe", lambda _b, _c, seed=42: {"accuracy": 0.25, "n": n_tot})
    monkeypatch.setattr(s21, "load_within_splits", lambda cache_dir=None: [{"fold": 1}])
    monkeypatch.setattr(
        s21,
        "get_official_split_windows",
        lambda _d, _f: (np.arange(0, 6), np.arange(6, 12)),
    )
    monkeypatch.setattr(
        s21,
        "carve_inner_val_content",
        lambda _d, tr_idx, val_frac=0.2, seed=42: (tr_idx[:3], tr_idx[3:]),
    )

    out_dir = tmp_path / "outputs"
    args = s21.parse_args(
        [
            "--base-dir",
            str(base_dir),
            "--out-dir",
            str(out_dir),
            "--folds",
            "1",
            "--n-boot",
            "20",
            "--cpu",
        ]
    )
    summary = s21.run_conf_002(args)
    run_dir = out_dir / summary["metadata"]["run_id"]

    expected_outputs = [
        "experiment_metadata.json",
        "fold_pathway_metrics.csv",
        "paired_window_predictions.csv",
        "embedding_boundary_metrics.csv",
        "confidence_distributions.csv",
        "real_vs_corrupted_auroc.csv",
        "fold_threshold_acceptance.csv",
        "group_bootstrap_intervals.csv",
        "forensic_summary.json",
        "CONF_002_FORENSIC_REPORT.md",
    ]
    expected_figures = [
        "pathway_accuracy_by_intervention.png",
        "zero_input_embedding_profile.png",
        "confidence_distribution_comparison.png",
        "real_vs_corrupted_roc.png",
        "fold_threshold_acceptance.png",
    ]
    for fname in expected_outputs + expected_figures:
        fpath = run_dir / fname
        assert fpath.exists(), f"Missing output: {fname}"
        assert fpath.stat().st_size > 0, f"Empty output: {fname}"
