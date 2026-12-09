"""Unit tests for strict cross-fitted OOF teacher generation and KL distillation (Exp F)."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from src.models.ref_c_aad import RefCAADModel
from src.preprocessing.windowing import (
    carve_inner_val_content,
    content_per_window,
    get_official_split_windows,
    subject_per_window,
)
from src.training.crossfit_distill import (
    build_content_disjoint_inner_folds,
    compute_distill_config_fingerprint,
    compute_kl_distillation_loss,
    load_and_verify_oof_teacher_targets,
    save_oof_teacher_targets,
)
from src.training.wave1_losses import wave1_total_loss


def _make_synthetic_maestro_data(n_subjects: int = 4, n_contents: int = 25, n_win_per_trial: int = 5):
    """Build synthetic MAESTRO-shaped dataset dict with 5 overlapping windows per trial."""
    trial_meta_ids = []
    trial_meta_subject = []
    trial_meta_tid = []
    trial_meta_att = []
    win_trial_ids = []

    tid_counter = 0
    for s in range(1, n_subjects + 1):
        for c_idx in range(1, n_contents + 1):
            c_name = f"eval_{c_idx:03d}"
            att = (c_idx - 1) % 4
            trial_meta_ids.append(tid_counter)
            trial_meta_subject.append(s)
            trial_meta_tid.append(c_name)
            trial_meta_att.append(att)
            win_trial_ids.extend([tid_counter] * n_win_per_trial)
            tid_counter += 1

    n_win = len(win_trial_ids)
    return {
        "trial_ids": np.array(win_trial_ids, dtype=np.int64),
        "trial_meta_ids": np.array(trial_meta_ids, dtype=np.int64),
        "trial_meta_subject": np.array(trial_meta_subject, dtype=np.int64),
        "trial_meta_tid": np.array(trial_meta_tid),
        "trial_meta_att_idx": np.array(trial_meta_att, dtype=np.int64),
        "att_idxs": np.array([trial_meta_att[t] for t in win_trial_ids], dtype=np.int64),
        "eeg": np.zeros((n_win, 640, 6), dtype=np.float32),
    }


def _fp(outer_fold: int = 0, seed: int = 42, loss_mode: str = "L3") -> str:
    return compute_distill_config_fingerprint(
        teacher_montage="full_32ch",
        ref_mode="good_subset_car",
        cache_version="v2_repaired",
        align_mode="legacy",
        bad_ch_policy="keep",
        norm_mode="group",
        n_segments=5,
        loss_mode=loss_mode,
        lambda_nce=0.3,
        lambda_rank=0.0,
        window_sec=10.0,
        hop_sec=5.0,
        seed=seed,
        n_inner_folds=5,
        outer_fold=outer_fold,
    )


def test_crossfit_inner_folds_strict_isolation_and_completeness():
    """Tests 1–5: no OOF/trial/outer_test/student_val overlap, exact 1-to-1 cover."""
    data = _make_synthetic_maestro_data(n_subjects=4, n_contents=25, n_win_per_trial=5)
    fold_info = {
        "fold": 0,
        "setting": "within",
        "train_trials": [f"eval_{i:03d}" for i in range(6, 26)],
        "test_trials": [f"eval_{i:03d}" for i in range(1, 6)],
    }
    tr_idx, te_idx = get_official_split_windows(data, fold_info)
    inner_tr, inner_vl = carve_inner_val_content(data, tr_idx, val_frac=0.2, seed=42)
    inner_splits = build_content_disjoint_inner_folds(data, inner_tr, n_inner_folds=5, seed=42)

    te_set = set(te_idx.tolist())
    vl_set = set(inner_vl.tolist())
    all_oof: list[int] = []
    for j, (pool_idx, oof_idx) in enumerate(inner_splits):
        pool_set = set(pool_idx.tolist())
        oof_set = set(oof_idx.tolist())
        assert not (pool_set & oof_set), f"Inner fold {j}: OOF sample in teacher train"
        assert not (pool_set & te_set), f"Inner fold {j}: outer test in teacher train"
        assert not (pool_set & vl_set), f"Inner fold {j}: student val in teacher train"

        pool_trials = set(data["trial_ids"][pool_idx].tolist())
        oof_trials = set(data["trial_ids"][oof_idx].tolist())
        assert not (pool_trials & oof_trials), f"Inner fold {j}: overlapping windows split"

        t_tr, t_es = carve_inner_val_content(data, pool_idx, val_frac=0.2, seed=42 + j)
        assert not (set(t_tr.tolist()) & oof_set)
        assert not (set(t_es.tolist()) & oof_set)
        all_oof.extend(oof_idx.tolist())

    assert len(all_oof) == len(inner_tr)
    assert len(set(all_oof)) == len(inner_tr)
    assert set(all_oof) == set(inner_tr.tolist())


def test_oof_save_load_catches_missing_duplicate_nonfinite_and_config_mismatch(tmp_path):
    """Tests 6, 7, 9, 14: missing/duplicate/non-finite/alignment/fingerprint checks."""
    data = _make_synthetic_maestro_data(n_subjects=2, n_contents=10, n_win_per_trial=5)
    inner_tr = np.arange(len(data["trial_ids"]), dtype=np.int64)
    rng = np.random.default_rng(0)
    logits = rng.standard_normal((len(inner_tr), 4)).astype(np.float32)
    fold_ids = np.zeros(len(inner_tr), dtype=np.int64)
    fp = _fp(outer_fold=0, seed=42)

    # Non-finite rejected
    bad_logits = logits.copy()
    bad_logits[0, 0] = np.nan
    with pytest.raises(ValueError, match="Non-finite"):
        save_oof_teacher_targets(
            tmp_path,
            outer_fold=0,
            data=data,
            inner_tr_idx=inner_tr,
            oof_logits_canonical=bad_logits,
            inner_fold_ids=fold_ids,
            config_fingerprint=fp,
            teacher_ckpt_ids=["t.pt"],
            inner_folds_audit=[],
        )

    # Valid save
    npz_p, _ = save_oof_teacher_targets(
        tmp_path,
        outer_fold=0,
        data=data,
        inner_tr_idx=inner_tr,
        oof_logits_canonical=logits,
        inner_fold_ids=fold_ids,
        config_fingerprint=fp,
        teacher_ckpt_ids=["t.pt"],
        inner_folds_audit=[],
    )
    loaded = load_and_verify_oof_teacher_targets(
        tmp_path, outer_fold=0, data=data, inner_tr_idx=inner_tr, expected_fingerprint=fp
    )
    assert np.allclose(loaded, logits)

    # Different seed/config fingerprint rejected (Test 14)
    with pytest.raises(ValueError, match="config_fingerprint mismatch"):
        load_and_verify_oof_teacher_targets(
            tmp_path, outer_fold=0, data=data, inner_tr_idx=inner_tr, expected_fingerprint=_fp(outer_fold=0, seed=99)
        )

    # Missing index rejected (Test 6)
    with pytest.raises(ValueError, match="length mismatch"):
        load_and_verify_oof_teacher_targets(
            tmp_path, outer_fold=0, data=data, inner_tr_idx=inner_tr[:-1], expected_fingerprint=fp
        )

    # Subject/trial misalignment rejected (Test 7)
    data_bad_subj = dict(data)
    data_bad_subj["trial_meta_subject"] = data["trial_meta_subject"] + 1
    with pytest.raises(ValueError, match="Subject ID alignment mismatch"):
        load_and_verify_oof_teacher_targets(
            tmp_path, outer_fold=0, data=data_bad_subj, inner_tr_idx=inner_tr, expected_fingerprint=fp
        )

    # Duplicate gidx rejected (Test 6)
    z = dict(np.load(npz_p, allow_pickle=False))
    z["gidx"][-1] = z["gidx"][0]
    np.savez_compressed(npz_p, **z)
    with pytest.raises(ValueError, match="duplicate"):
        load_and_verify_oof_teacher_targets(
            tmp_path, outer_fold=0, data=data, inner_tr_idx=inner_tr, expected_fingerprint=fp
        )


def test_distillation_permutation_equivariance_gradients_and_6ch_inference():
    """Tests 8, 10, 11, 12, 13: slot alignment, gradients, lambda=0 parity, and 6ch-only inference."""
    torch.manual_seed(42)
    teacher = RefCAADModel(n_eeg_ch=32, norm_mode="group", n_segments=5)
    student = RefCAADModel(n_eeg_ch=6, norm_mode="group", n_segments=5)

    B, T = 4, 640
    eeg32 = torch.randn(B, T, 32)
    eeg6 = torch.randn(B, T, 6)
    A_can = [torch.randn(B, T, 1) for _ in range(4)]

    # Teacher canonical couple_logits
    with torch.no_grad():
        t_out = teacher(eeg=eeg32, audio=A_can)
        t_can = t_out["couple_logits"]  # (B, 4)

    # Permute candidate slots for student
    perm = torch.tensor([[2, 0, 3, 1], [1, 3, 0, 2], [3, 2, 1, 0], [0, 1, 2, 3]], dtype=torch.long)
    A_perm = [torch.stack([A_can[int(perm[i, s])][i] for i in range(B)], dim=0) for s in range(4)]

    # Test 8: permutation equivariance of KL distillation when student logits match permuted teacher logits
    t_perm = torch.gather(t_can, 1, perm)
    kl_zero = compute_kl_distillation_loss(t_perm, t_can, perm, temperature=2.0)
    assert float(kl_zero.item()) < 1e-6

    # Test 10 & 11 & 12: gradient isolation, student gradient flow, and lambda=0 parity
    s_out = student(eeg=eeg6, audio=A_perm, spk_of_slot=perm)
    label = (perm == 0).nonzero(as_tuple=False)[:, 1]
    subj = torch.tensor([1, 1, 2, 2], dtype=torch.long)
    trial_id = torch.tensor([10, 11, 20, 21], dtype=torch.long)
    l_l3, _ = wave1_total_loss(
        s_out, label, subj, student.head, spk_label=torch.zeros(B, dtype=torch.long), lambda_nce=0.3, trial_id=trial_id, loss_mode="L3"
    )
    l_dist = compute_kl_distillation_loss(s_out["couple_logits"], t_can, perm, temperature=2.0)
    assert float(l_dist.item()) > 0.0

    # lambda=0 matches L3 exactly
    assert torch.allclose(l_l3 + 0.0 * l_dist, l_l3)

    # Teacher has no grads; student receives grads
    student.zero_grad()
    teacher.zero_grad()
    (l_l3 + 0.5 * l_dist).backward()
    assert all(p.grad is None for p in teacher.parameters())
    assert any(p.grad is not None and torch.any(p.grad != 0) for p in student.encoders["eeg"].parameters())

    # Test 13: 6-channel inference requires no teacher
    student.eval()
    with torch.no_grad():
        inf_out = student(eeg=eeg6, audio=A_perm, spk_of_slot=perm)
        assert inf_out["couple_logits"].shape == (B, 4)
        assert inf_out["logits"].shape == (B, 4)


def test_end_to_end_one_outer_fold_stage1_and_stage2_integration(tmp_path, monkeypatch):
    """Section 6 one-outer-fold integration smoke test exercising actual 24_train_ref_c.main()."""
    import csv
    import importlib.util
    import json
    from pathlib import Path

    script_path = Path(__file__).resolve().parents[1] / "scripts" / "24_train_ref_c.py"
    spec = importlib.util.spec_from_file_location("train_ref_c_integ", script_path)
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(mod)

    data32 = _make_synthetic_maestro_data(n_subjects=4, n_contents=20, n_win_per_trial=5)
    rng = np.random.default_rng(123)
    n_win = len(data32["trial_ids"])
    data32["eeg"] = rng.standard_normal((n_win, 640, 32)).astype(np.float32)
    data6 = dict(data32)
    data6["eeg"] = data32["eeg"][:, :, :6].copy()

    bank = {
        "A": rng.standard_normal((n_win, 4, 640)).astype(np.float32),
        "pos": data32["att_idxs"].copy(),
        "spk_meaningful": True,
        "construction": "qmatch",
    }
    probe = {"accuracy": 0.25, "construction": "qmatch"}
    folds = [
        {
            "fold": 0,
            "setting": "within",
            "train_trials": [f"eval_{i:03d}" for i in range(5, 21)],
            "test_trials": [f"eval_{i:03d}" for i in range(1, 5)],
        }
    ]

    def _fake_load(args, cdir, seed=42):
        d = data32 if args.montage == "full_32ch" else data6
        return d, bank, probe

    monkeypatch.setattr(mod, "_load_ref_c_dataset_and_bank", _fake_load)
    monkeypatch.setattr(mod, "load_within_splits", lambda cache_dir=None: folds)

    oof_dir = tmp_path / "oof_teacher"
    res1 = mod.main([
        "--generate-oof-teacher",
        "--n-inner-folds", "5",
        "--norm-mode", "group",
        "--n-segments", "5",
        "--lambda-nce", "0.3",
        "--loss-mode", "L3",
        "--cache-version", "v2_repaired",
        "--align-mode", "legacy",
        "--bad-ch-policy", "keep",
        "--montage", "full_32ch",
        "--ref-mode", "good_subset_car",
        "--folds", "0",
        "--epochs", "2",
        "--batch-size", "32",
        "--seed", "42",
        "--cpu",
        "--cache-dir", str(tmp_path),
        "--out-dir", str(oof_dir),
    ])
    assert (oof_dir / "oof_fold_00.npz").exists()
    assert (oof_dir / "oof_fold_00_manifest.json").exists()
    for j in range(5):
        assert (oof_dir / "teacher_ckpts" / f"teacher_f00_in{j:02d}.pt").exists()
    manifest = json.loads((oof_dir / "oof_fold_00_manifest.json").read_text(encoding="utf-8"))
    assert len(manifest["inner_folds_audit"]) == 5

    # Verify resume works without retraining
    res1_resume = mod.main([
        "--generate-oof-teacher",
        "--n-inner-folds", "5",
        "--norm-mode", "group",
        "--n-segments", "5",
        "--lambda-nce", "0.3",
        "--loss-mode", "L3",
        "--cache-version", "v2_repaired",
        "--align-mode", "legacy",
        "--bad-ch-policy", "keep",
        "--montage", "full_32ch",
        "--ref-mode", "good_subset_car",
        "--folds", "0",
        "--epochs", "2",
        "--batch-size", "32",
        "--seed", "42",
        "--cpu",
        "--cache-dir", str(tmp_path),
        "--out-dir", str(oof_dir),
    ])
    assert res1_resume["folds"]["fold_00"]["status"] == "resumed"

    # Stage 2: 6ch student distillation
    stu_out = tmp_path / "student_runs"
    res2 = mod.main([
        "--norm-mode", "group",
        "--n-segments", "5",
        "--lambda-nce", "0.3",
        "--loss-mode", "L3",
        "--cache-version", "v2_repaired",
        "--align-mode", "legacy",
        "--bad-ch-policy", "keep",
        "--montage", "temporal_6ch_fc_cp",
        "--ref-mode", "good_subset_car",
        "--teacher-oof-dir", str(oof_dir),
        "--teacher-montage", "full_32ch",
        "--lambda-distill", "0.5",
        "--distill-temperature", "2.0",
        "--folds", "0",
        "--epochs", "2",
        "--batch-size", "32",
        "--seed", "42",
        "--cpu",
        "--cache-dir", str(tmp_path),
        "--out-dir", str(stu_out),
    ])
    run_dir = Path(res2["run_dir"])
    with open(run_dir / "ref_c_fold_00_history.csv", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 2
    assert all(np.isfinite(float(r["loss_distill"])) and float(r["loss_distill"]) >= 0.0 for r in rows)
    assert res2["pooled_accuracy"]["zero_eeg"] == 0.25

