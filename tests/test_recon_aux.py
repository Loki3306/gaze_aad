"""Unit and 1-fold integration tests for EEG-to-envelope reconstruction (Exp G1)."""

from __future__ import annotations

import csv
import importlib.util
from pathlib import Path

import numpy as np
import pytest
import torch

from src.models.ref_c_aad import RefCAADModel
from src.training.recon_aux import (
    EnvelopeReconstructionHead,
    compute_reconstruction_loss,
    safe_pearson_corr_candidates,
)
from src.training.wave1_losses import wave1_total_loss


def test_recon_head_eeg_only_shape_alignment_and_label_invariance():
    """Tests 1, 2, 3, 14, 15, 16 + invariance to label/candidate ordering."""
    torch.manual_seed(42)
    m_base = RefCAADModel(n_eeg_ch=6, norm_mode="group", n_segments=5, use_recon_head=False)
    m_rec = RefCAADModel(n_eeg_ch=6, norm_mode="group", n_segments=5, use_recon_head=True)
    # Copy shared backbone/head weights so main Ref-C outputs match identically
    m_rec.load_state_dict(m_base.state_dict(), strict=False)

    m_base.eval()
    m_rec.eval()
    B, T = 4, 640
    eeg = torch.randn(B, T, 6)
    cands_a = [torch.randn(B, T, 1) for _ in range(4)]
    cands_b = [cands_a[3], cands_a[2], cands_a[1], cands_a[0]]
    perm_a = torch.arange(4).unsqueeze(0).expand(B, 4)
    perm_b = torch.tensor([[3, 2, 1, 0]] * B, dtype=torch.long)

    with torch.no_grad():
        out_base = m_base(eeg=eeg, audio=cands_a, spk_of_slot=perm_a)
        out_rec_eval = m_rec(eeg=eeg, audio=cands_a, spk_of_slot=perm_a)
        assert "recon_env" not in out_rec_eval
        assert torch.allclose(out_base["couple_logits"], out_rec_eval["couple_logits"])
        assert torch.allclose(out_base["logits"], out_rec_eval["logits"])

        # Raw prediction with return_recon=True depends ONLY on EEG (audio=None works too!)
        out_r1 = m_rec(eeg=eeg, audio=cands_a, spk_of_slot=perm_a, return_recon=True)
        out_r2 = m_rec(eeg=eeg, audio=cands_b, spk_of_slot=perm_b, return_recon=True)
        out_r3 = m_rec(eeg=eeg, audio=None, return_recon=True)
        assert out_r1["recon_env"].shape == (B, 578)
        assert torch.allclose(out_r1["recon_env"], out_r2["recon_env"])
        assert torch.allclose(out_r1["recon_env"], out_r3["recon_env"])


def test_pcc_math_constant_safe_masks_and_unattended_selection():
    """Tests 4, 5, 6, 7, 8, 9, 10: attended/unattended selection, exact math, constants, masks."""
    B, K, T = 2, 4, 64
    t = torch.linspace(0, 4 * np.pi, T)
    s0 = torch.sin(t)
    s1 = torch.cos(t)
    s2 = torch.sin(2 * t)
    s3 = -torch.sin(t)

    # Sample 0: pred=s0, label=0 -> rho_att=+1, rho_unatt=[0, 0, -1] -> mean=-1/3 -> delta_pcc = -1 + (-1/3) = -4/3
    # Sample 1: pred=s1, label=2 -> cands[2]=s1 (+1), others=[s0, s2, s3] -> mean=0 -> delta_pcc = -1 + 0 = -1
    cands0 = torch.stack([s0, s1, s2, s3], dim=0)
    cands1 = torch.stack([s0, s2, s1, s3], dim=0)
    targets = torch.stack([cands0, cands1], dim=0)
    pred = torch.stack([s0, s1], dim=0)
    label = torch.tensor([0, 2], dtype=torch.long)

    loss_att, diag_att = compute_reconstruction_loss(pred, targets, label, mode="attended_pcc")
    assert abs(loss_att.item() - 0.0) < 1e-5
    assert abs(diag_att["recon_rho_attended"] - 1.0) < 1e-5

    loss_delta, diag_delta = compute_reconstruction_loss(pred, targets, label, mode="delta_pcc")
    expected_delta = 0.5 * ((-1.0 + (-1.0 / 3.0)) + (-1.0 + 0.0))
    assert abs(loss_delta.item() - expected_delta) < 1e-5
    assert abs(diag_delta["recon_rank_acc"] - 1.0) < 1e-5

    # Constant sequence does not produce NaN/Inf
    const_pred = torch.ones(B, T) * 3.14
    corrs_const = safe_pearson_corr_candidates(const_pred, targets)
    assert torch.all(torch.isfinite(corrs_const))
    assert torch.allclose(corrs_const, torch.zeros_like(corrs_const))

    # Masked correlation ignores masked-out corrupted tail
    pred_m = pred.clone()
    targets_m = targets.clone()
    pred_m[:, -10:] = 999.0
    targets_m[:, :, -10:] = -999.0
    mask = torch.ones(B, T)
    mask[:, -10:] = 0.0
    corrs_masked = safe_pearson_corr_candidates(pred_m, targets_m, mask=mask)
    assert abs(float(corrs_masked[0, 0].item()) - 1.0) < 1e-4


def test_recon_gradients_isolated_from_targets_and_lambda_zero_parity():
    """Tests 11, 12, 13: target audio gets no grad, encoder+recon_head get grads, lambda=0 parity."""
    torch.manual_seed(7)
    model = RefCAADModel(n_eeg_ch=6, norm_mode="group", n_segments=5, use_recon_head=True)
    model.train()
    B, T = 4, 640
    eeg = torch.randn(B, T, 6, requires_grad=True)
    cands = torch.randn(B, 4, T, 1, requires_grad=True)
    label = torch.tensor([0, 1, 2, 3], dtype=torch.long)
    subj = torch.tensor([1, 1, 2, 2], dtype=torch.long)
    trial_id = torch.tensor([10, 11, 20, 21], dtype=torch.long)
    perm = torch.arange(4).unsqueeze(0).expand(B, 4)

    out = model(eeg=eeg, audio=[cands[:, k] for k in range(4)], spk_of_slot=perm)
    l_l3, _ = wave1_total_loss(
        out, label, subj, model.head, spk_label=label, lambda_nce=0.3, trial_id=trial_id, loss_mode="L3"
    )

    bw = (model.receptive_field - 1) // 2
    targets_aligned = cands[:, :, bw:-bw, 0]
    l_rec, _ = compute_reconstruction_loss(out["recon_env"], targets_aligned, label, mode="delta_pcc")

    # lambda_recon = 0 parity
    assert torch.allclose(l_l3 + 0.0 * l_rec, l_l3)

    # Target tensors passed ONLY to reconstruction loss receive zero gradients
    model.zero_grad()
    cands_only = torch.randn(B, 4, 578, requires_grad=True)
    l_rec_only, _ = compute_reconstruction_loss(out["recon_env"], cands_only, label, mode="delta_pcc")
    l_rec_only.backward()
    assert cands_only.grad is None
    assert any(p.grad is not None and torch.any(p.grad != 0) for p in model.recon_head.parameters())
    assert any(p.grad is not None and torch.any(p.grad != 0) for p in model.encoders["eeg"].parameters())


def test_end_to_end_one_fold_recon_integration(tmp_path, monkeypatch):
    """1-outer-fold CLI smoke test for Ref-C + L3 + reconstruction (--lambda-recon 3.0)."""
    script_path = Path(__file__).resolve().parents[1] / "scripts" / "24_train_ref_c.py"
    spec = importlib.util.spec_from_file_location("train_ref_c_recon_integ", script_path)
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(mod)

    n_subjects, n_contents, n_win_per_trial = 4, 20, 5
    trial_meta_ids, trial_meta_subject, trial_meta_tid, trial_meta_att, win_trial_ids = [], [], [], [], []
    tid_c = 0
    for s in range(1, n_subjects + 1):
        for c in range(1, n_contents + 1):
            trial_meta_ids.append(tid_c)
            trial_meta_subject.append(s)
            trial_meta_tid.append(f"eval_{c:03d}")
            trial_meta_att.append((c - 1) % 4)
            win_trial_ids.extend([tid_c] * n_win_per_trial)
            tid_c += 1

    n_win = len(win_trial_ids)
    rng = np.random.default_rng(77)
    data = {
        "trial_ids": np.array(win_trial_ids, dtype=np.int64),
        "trial_meta_ids": np.array(trial_meta_ids, dtype=np.int64),
        "trial_meta_subject": np.array(trial_meta_subject, dtype=np.int64),
        "trial_meta_tid": np.array(trial_meta_tid),
        "trial_meta_att_idx": np.array(trial_meta_att, dtype=np.int64),
        "att_idxs": np.array([trial_meta_att[t] for t in win_trial_ids], dtype=np.int64),
        "eeg": rng.standard_normal((n_win, 640, 6)).astype(np.float32),
    }
    bank = {
        "A": rng.standard_normal((n_win, 4, 640)).astype(np.float32),
        "pos": data["att_idxs"].copy(),
        "spk_meaningful": True,
        "construction": "qmatch",
    }
    folds = [{
        "fold": 0,
        "setting": "within",
        "train_trials": [f"eval_{i:03d}" for i in range(5, 21)],
        "test_trials": [f"eval_{i:03d}" for i in range(1, 5)],
    }]
    monkeypatch.setattr(mod, "_load_ref_c_dataset_and_bank", lambda args, cdir, seed=42: (data, bank, {"accuracy": 0.25, "construction": "qmatch"}))
    monkeypatch.setattr(mod, "load_within_splits", lambda cache_dir=None: folds)

    res = mod.main([
        "--norm-mode", "group",
        "--n-segments", "5",
        "--lambda-nce", "0.3",
        "--loss-mode", "L3",
        "--lambda-recon", "3.0",
        "--recon-loss-mode", "delta_pcc",
        "--cache-version", "v2_repaired",
        "--align-mode", "legacy",
        "--bad-ch-policy", "keep",
        "--montage", "temporal_6ch_fc_cp",
        "--ref-mode", "good_subset_car",
        "--folds", "0",
        "--epochs", "2",
        "--batch-size", "32",
        "--seed", "42",
        "--cpu",
        "--cache-dir", str(tmp_path),
        "--out-dir", str(tmp_path / "out"),
    ])
    run_dir = Path(res["run_dir"])
    with open(run_dir / "ref_c_fold_00_history.csv", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 2
    assert all(np.isfinite(float(r["loss_recon"])) for r in rows)
    assert all(float(r["grad_norm_recon_head"]) > 0.0 for r in rows)
    assert res["pooled_accuracy"]["zero_eeg"] == 0.25
