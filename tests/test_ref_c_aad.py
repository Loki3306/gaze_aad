"""Unit and CPU smoke tests for Ref-C boundary-free EEG-only AAD."""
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

from src.evaluation.maestro_evaluator import Evaluator
from src.models.maestro_losses import total_loss
from src.models.ref_c_aad import RefCAADModel


def _load_script24():
    p = REPO_ROOT / "scripts" / "24_train_ref_c.py"
    spec = importlib.util.spec_from_file_location("train_ref_c_24", p)
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.parametrize("norm_mode", ["group", "step_layer"])
def test_ref_c_crops_to_578_and_zero_eeg_gives_exact_zero_coupling(norm_mode: str):
    torch.manual_seed(0)
    model = RefCAADModel(n_eeg_ch=6, norm_mode=norm_mode)
    model.eval()

    bsz, n_t = 4, 640
    eeg_real = torch.randn(bsz, n_t, 6)
    eeg_zero = torch.zeros(bsz, n_t, 6)
    audio = [torch.randn(bsz, n_t, 1) for _ in range(4)]
    spk_of_slot = torch.tensor([[0, 1, 2, 3]] * bsz, dtype=torch.long)

    with torch.no_grad():
        out_real = model(eeg=eeg_real, audio=audio, spk_of_slot=spk_of_slot)
        assert out_real["brain_enc"].shape == (bsz, 578, 16)
        assert out_real["cropped_seq_len"] == 578
        for a_enc in out_real["audio_encs"]:
            assert a_enc.shape == (bsz, 578, 16)

        out_zero = model(eeg=eeg_zero, audio=audio, spk_of_slot=spk_of_slot)
        assert out_zero["brain_enc"].shape == (bsz, 578, 16)
        assert float(out_zero["couple_logits"].abs().max().item()) == 0.0


@pytest.mark.parametrize("norm_mode", ["group", "step_layer"])
def test_ref_c_training_loss_and_evaluator_compatibility(norm_mode: str):
    torch.manual_seed(4)
    model = RefCAADModel(n_eeg_ch=6, norm_mode=norm_mode)
    model.train()

    bsz, n_t = 6, 128
    eeg = torch.randn(bsz, n_t, 6)
    audio = [torch.randn(bsz, n_t, 1) for _ in range(4)]
    labels = torch.randint(0, 4, (bsz,))
    subjects = torch.tensor([1, 1, 1, 2, 2, 2], dtype=torch.long)
    spk_of_slot = torch.tensor([[0, 1, 2, 3]] * bsz, dtype=torch.long)

    out = model(eeg=eeg, audio=audio, spk_of_slot=spk_of_slot)
    loss, parts = total_loss(out, labels, subjects, model.head, spk_label=labels)
    assert torch.isfinite(loss)
    assert "task" in parts and "clip" in parts and "null" in parts
    loss.backward()

    grad_count = sum(1 for p in model.parameters() if p.grad is not None and float(p.grad.abs().max()) > 0)
    assert grad_count > 0

    model.eval()
    loader = [(eeg, None, None, None, audio, labels, spk_of_slot, labels, subjects)]
    ev = Evaluator(model, loader, torch.device("cpu"))
    res = ev.battery(n_shuffle=2)
    assert np.isfinite(res["accuracy"])
    assert np.isfinite(res["zeros_accuracy"])


@pytest.mark.parametrize("lambda_nce,lambda_rank", [(0.0, 0.0), (0.3, 0.3)])
def test_ref_c_runner_cpu_smoke(tmp_path, monkeypatch, lambda_nce: float, lambda_rank: float):
    s24 = _load_script24()
    torch.manual_seed(42)

    n_tot, n_t, k_cands = 12, 128, 4
    eeg = torch.randn(n_tot, n_t, 6)
    cands = torch.randn(n_tot, k_cands, n_t, 1)
    labels = torch.randint(0, k_cands, (n_tot,))
    perms = torch.stack([torch.randperm(k_cands) for _ in range(n_tot)], dim=0)
    win_content = np.array([f"eval_{i // 2:03d}" for i in range(n_tot)], dtype=object)
    win_subjects = np.array([1, 1, 1, 1, 2, 2, 2, 2, 1, 1, 2, 2], dtype=np.int64)
    trial_ids = np.array([0, 0, 1, 1, 2, 2, 3, 3, 4, 5, 6, 7], dtype=np.int64)

    class FakeSplitGPU:
        def __init__(self, _data, _bank, idx, device, train=False):
            idx_t = torch.as_tensor(idx, dtype=torch.long)
            self.N = len(idx)
            self.K = k_cands
            self.T = n_t
            self.F = 1
            self.device = device
            self.eeg = eeg[idx_t]
            self.A = cands[idx_t]
            self.pos = labels[idx_t]
            self.att = labels[idx_t]
            self.subj = torch.from_numpy(win_subjects[idx]).to(device)
            self.eval_perm = perms[idx_t]
            self.eval_cands = cands[idx_t]
            self.eval_labels = (self.eval_perm == self.pos.unsqueeze(1)).nonzero(as_tuple=False)[:, 1]

        def iter_eval_batches(self, batch_size: int):
            for s0 in range(0, self.N, batch_size):
                s1 = min(self.N, s0 + batch_size)
                yield (
                    self.eeg[s0:s1],
                    None,
                    None,
                    None,
                    [self.eval_cands[s0:s1, k] for k in range(self.K)],
                    self.eval_labels[s0:s1],
                    self.eval_perm[s0:s1],
                    self.att[s0:s1],
                    self.subj[s0:s1],
                )

        def iter_eval_batches(self, batch_size: int):
            for s0 in range(0, self.N, batch_size):
                s1 = min(self.N, s0 + batch_size)
                yield (
                    self.eeg[s0:s1],
                    None,
                    None,
                    None,
                    [self.eval_cands[s0:s1, k] for k in range(self.K)],
                    self.eval_labels[s0:s1],
                    self.eval_perm[s0:s1],
                    self.att[s0:s1],
                    self.subj[s0:s1],
                )

    monkeypatch.setattr(s24, "get_default_cache_dir", lambda cache_dir=None: tmp_path)
    monkeypatch.setattr(s24, "resolve_montage_channels", lambda _m: [f"C{i}" for i in range(6)])
    monkeypatch.setattr(s24, "_load_h16", lambda: SimpleNamespace(MultiViewGPUSplitTensors=FakeSplitGPU))
    monkeypatch.setattr(s24, "_load_h12", lambda: SimpleNamespace(_mode_seed=lambda s, _m: s))
    monkeypatch.setattr(s24, "build_eeg_subset_dataset", lambda **_kw: {"trial_ids": trial_ids})
    monkeypatch.setattr(s24, "make_candidate_bank", lambda _d, **_kw: {"k": k_cands})
    monkeypatch.setattr(s24, "content_per_window", lambda _d: win_content)
    monkeypatch.setattr(s24, "subject_per_window", lambda _d: win_subjects)
    monkeypatch.setattr(s24, "audio_only_probe", lambda _b, _c, seed=42: {"accuracy": 0.25, "n": n_tot})
    monkeypatch.setattr(s24, "load_within_splits", lambda cache_dir=None: [{"fold": 1}])
    monkeypatch.setattr(s24, "get_official_split_windows", lambda _d, _f: (np.arange(0, 8), np.arange(8, 12)))
    monkeypatch.setattr(s24, "carve_inner_val_content", lambda _d, tr_idx, val_frac=0.2, seed=42: (tr_idx[:6], tr_idx[6:]))

    out_dir = tmp_path / "outputs"
    args = s24.parse_args(
        [
            "--lambda-nce",
            str(lambda_nce),
            "--lambda-rank",
            str(lambda_rank),
            "--out-dir",
            str(out_dir),
            "--folds",
            "1",
            "--epochs",
            "2",
            "--batch-size",
            "2",
            "--n-boot",
            "20",
            "--cpu",
        ]
    )
    summary = s24.run_ref_c_training(args)
    run_dir = Path(summary["run_dir"])

    for fname in [
        "fold_01.pt",
        "ref_c_fold_metrics.csv",
        "ref_c_anti_cheating_pathway.csv",
        "ref_c_subject_metrics.csv",
        "ref_c_experiment_metadata.json",
        "ref_c_summary.json",
        "REF_C_TRAINING_AND_AUDIT_REPORT.md",
    ]:
        fp = run_dir / fname
        assert fp.exists(), f"Missing Ref-C output: {fname}"
        assert fp.stat().st_size > 0, f"Empty Ref-C output: {fname}"

    assert summary["fold_metrics"][0]["zero_couple_max_abs"] <= 1e-6
    assert "same_subj_diff_trial" in summary["pooled_accuracy"]
    assert "time_shift" in summary["pooled_accuracy"]
    expected_val_metric = "coupling" if (lambda_nce > 0 or lambda_rank > 0) else "fused"
    assert summary["metadata"]["val_metric"] == expected_val_metric


def test_same_subject_diff_trial_indices_never_pick_same_trial():
    s24 = _load_script24()
    subjects = np.array([1, 1, 1, 1, 2, 2, 2, 2], dtype=np.int64)
    trials = np.array([10, 10, 11, 11, 20, 20, 21, 21], dtype=np.int64)
    idx = s24._build_same_subject_diff_trial_indices(subjects, trials, seed=7)
    assert np.array_equal(subjects[idx], subjects)
    assert np.all(trials[idx] != trials)


@pytest.mark.parametrize(
    "use_multilag,use_e7,use_onset",
    [
        (True, False, False),
        (False, True, False),
        (False, False, True),
    ],
)
def test_ref_c_extensions_crop_to_578_and_zero_eeg_stable(
    use_multilag: bool, use_e7: bool, use_onset: bool
):
    torch.manual_seed(11)
    model = RefCAADModel(
        n_eeg_ch=6,
        norm_mode="group",
        use_multilag=use_multilag,
        use_e7=use_e7,
        use_onset_audio=use_onset,
    )
    model.eval()

    bsz, n_t = 3, 640
    in_ch = 30 if use_e7 else 6
    aud_ch = 2 if use_onset else 1
    eeg_real = torch.randn(bsz, n_t, in_ch)
    eeg_zero = torch.zeros(bsz, n_t, in_ch)
    audio = [torch.randn(bsz, n_t, aud_ch) for _ in range(4)]
    spk_of_slot = torch.tensor([[0, 1, 2, 3]] * bsz, dtype=torch.long)

    with torch.no_grad():
        out_r = model(eeg=eeg_real, audio=audio, spk_of_slot=spk_of_slot)
        assert out_r["brain_enc"].shape == (bsz, 578, 16)
        out_z = model(eeg=eeg_zero, audio=audio, spk_of_slot=spk_of_slot)
        assert float(out_z["couple_logits"].abs().max().item()) <= 1e-6


def test_trial_aggregated_accuracy_unpermutes_slots():
    s24 = _load_script24()
    # 2 trials, 2 windows each; canonical true speaker for trial 0 is spk 2, trial 1 is spk 1
    perms = np.array(
        [
            [2, 0, 1, 3],
            [0, 1, 2, 3],
            [1, 3, 0, 2],
            [3, 2, 1, 0],
        ],
        dtype=np.int64,
    )
    labels = np.array([0, 2, 0, 2], dtype=np.int64)
    # Give high score to the true slot in every window
    logits = np.full((4, 4), -1.0, dtype=np.float64)
    logits[np.arange(4), labels] = 3.0
    trial_ids = np.array([100, 100, 200, 200], dtype=np.int64)
    res = s24._compute_trial_aggregated_accuracy(logits, logits, perms, labels, trial_ids)
    assert res["n_trials"] == 2
    assert res["trial_fused_acc"] == pytest.approx(1.0)
    assert res["trial_couple_acc"] == pytest.approx(1.0)


def test_ref_c_lag_diagnostic_inner_val_only_smoke(tmp_path, monkeypatch):
    s24 = _load_script24()
    torch.manual_seed(5)

    ckpt_dir = tmp_path / "ckpts"
    ckpt_dir.mkdir()
    m = RefCAADModel(n_eeg_ch=6, norm_mode="group")
    torch.save(m.state_dict(), ckpt_dir / "fold_01.pt")

    n_tot, n_t, k_cands = 10, 128, 4
    eeg = torch.randn(n_tot, n_t, 6)
    cands = torch.randn(n_tot, k_cands, n_t, 1)
    labels = torch.randint(0, k_cands, (n_tot,))
    perms = torch.stack([torch.randperm(k_cands) for _ in range(n_tot)], dim=0)
    win_content = np.array([f"eval_{i // 2:03d}" for i in range(n_tot)], dtype=object)
    win_subjects = np.array([1] * n_tot, dtype=np.int64)

    class FakeSplitGPU:
        def __init__(self, _data, _bank, idx, device, train=False):
            idx_t = torch.as_tensor(idx, dtype=torch.long)
            self.N = len(idx)
            self.K = k_cands
            self.T = n_t
            self.device = device
            self.eeg = eeg[idx_t]
            self.eval_cands = cands[idx_t]
            self.eval_perm = perms[idx_t]
            self.eval_labels = (self.eval_perm == labels[idx_t].unsqueeze(1)).nonzero(as_tuple=False)[:, 1]

    monkeypatch.setattr(s24, "get_default_cache_dir", lambda cache_dir=None: tmp_path)
    monkeypatch.setattr(s24, "resolve_montage_channels", lambda _m: [f"C{i}" for i in range(6)])
    monkeypatch.setattr(s24, "_load_h16", lambda: SimpleNamespace(MultiViewGPUSplitTensors=FakeSplitGPU))
    monkeypatch.setattr(s24, "build_eeg_subset_dataset", lambda **_kw: {"trial_ids": np.arange(n_tot)})
    monkeypatch.setattr(s24, "make_candidate_bank", lambda _d, **_kw: {"k": k_cands})
    monkeypatch.setattr(s24, "content_per_window", lambda _d: win_content)
    monkeypatch.setattr(s24, "audio_only_probe", lambda _b, _c, seed=42: {"accuracy": 0.25})
    monkeypatch.setattr(s24, "load_within_splits", lambda cache_dir=None: [{"fold": 1}])
    monkeypatch.setattr(s24, "get_official_split_windows", lambda _d, _f: (np.arange(0, 6), np.arange(6, 10)))
    monkeypatch.setattr(s24, "carve_inner_val_content", lambda _d, tr_idx, val_frac=0.2, seed=42: (tr_idx[:3], tr_idx[3:]))

    out_dir = tmp_path / "outputs"
    args = s24.parse_args(
        ["--lag-sweep-only", "--ckpt-dir", str(ckpt_dir), "--out-dir", str(out_dir), "--folds", "1", "--cpu"]
    )
    res = s24.run_ref_c_lag_diagnostic(args)
    assert (Path(res["run_dir"]) / "ref_c_a3_diag_summary.json").exists()
    assert res["best_inner_val_lag_ms"] in s24.LAG_SWEEP_MS


@pytest.mark.parametrize("extra_flag", ["--use-e7", "--use-onset", "--use-multilag", "--use-bilateral"])
def test_ref_c_e7_onset_multilag_runner_cpu_smoke(tmp_path, monkeypatch, extra_flag: str):
    s24 = _load_script24()
    torch.manual_seed(17)

    n_tot, n_t, k_cands = 12, 128, 4
    in_ch = 30 if extra_flag == "--use-e7" else 6
    aud_ch = 2 if extra_flag == "--use-onset" else 1
    eeg = torch.randn(n_tot, n_t, in_ch)
    cands = torch.randn(n_tot, k_cands, n_t, aud_ch)
    labels = torch.randint(0, k_cands, (n_tot,))
    perms = torch.stack([torch.randperm(k_cands) for _ in range(n_tot)], dim=0)
    win_content = np.array([f"eval_{i // 2:03d}" for i in range(n_tot)], dtype=object)
    win_subjects = np.array([1, 1, 1, 1, 2, 2, 2, 2, 1, 1, 2, 2], dtype=np.int64)
    trial_ids = np.array([0, 0, 1, 1, 2, 2, 3, 3, 4, 5, 6, 7], dtype=np.int64)

    class FakeSplitGPU:
        def __init__(self, _data, _bank, idx, device, train=False):
            idx_t = torch.as_tensor(idx, dtype=torch.long)
            self.N = len(idx)
            self.K = k_cands
            self.T = n_t
            self.F = aud_ch
            self.device = device
            self.eeg = eeg[idx_t]
            self.A = cands[idx_t]
            self.pos = labels[idx_t]
            self.att = labels[idx_t]
            self.subj = torch.from_numpy(win_subjects[idx]).to(device)
            self.eval_perm = perms[idx_t]
            self.eval_cands = cands[idx_t]
            self.eval_labels = (self.eval_perm == self.pos.unsqueeze(1)).nonzero(as_tuple=False)[:, 1]

        def iter_eval_batches(self, batch_size: int):
            for s0 in range(0, self.N, batch_size):
                s1 = min(self.N, s0 + batch_size)
                yield (
                    self.eeg[s0:s1],
                    None,
                    None,
                    None,
                    [self.eval_cands[s0:s1, k] for k in range(self.K)],
                    self.eval_labels[s0:s1],
                    self.eval_perm[s0:s1],
                    self.att[s0:s1],
                    self.subj[s0:s1],
                )

        def iter_eval_batches(self, batch_size: int):
            for s0 in range(0, self.N, batch_size):
                s1 = min(self.N, s0 + batch_size)
                yield (
                    self.eeg[s0:s1],
                    None,
                    None,
                    None,
                    [self.eval_cands[s0:s1, k] for k in range(self.K)],
                    self.eval_labels[s0:s1],
                    self.eval_perm[s0:s1],
                    self.att[s0:s1],
                    self.subj[s0:s1],
                )

    fake_e7_data = {"eeg": eeg.numpy(), "trial_ids": trial_ids}
    monkeypatch.setattr(s24, "get_default_cache_dir", lambda cache_dir=None: tmp_path)
    monkeypatch.setattr(s24, "resolve_montage_channels", lambda _m: [f"C{i}" for i in range(6)])
    monkeypatch.setattr(s24, "_load_h16", lambda: SimpleNamespace(MultiViewGPUSplitTensors=FakeSplitGPU))
    monkeypatch.setattr(s24, "_load_h17", lambda: SimpleNamespace(build_e7_multiband_dataset=lambda **_kw: fake_e7_data))
    monkeypatch.setattr(s24, "_load_h12", lambda: SimpleNamespace(_mode_seed=lambda s, _m: s))
    monkeypatch.setattr(s24, "build_eeg_subset_dataset", lambda **_kw: {"trial_ids": trial_ids})
    monkeypatch.setattr(s24, "make_candidate_bank", lambda _d, **_kw: {"k": k_cands, "construction": "qmatch", "A": cands.numpy()[..., 0], "pos": labels.numpy()})
    monkeypatch.setattr(s24, "make_multiview_candidate_bank", lambda _d, _b, use_onset=True: {"k": k_cands, "construction": "qmatch+env+onset", "A": cands.numpy(), "pos": labels.numpy()})
    monkeypatch.setattr(s24, "content_per_window", lambda _d: win_content)
    monkeypatch.setattr(s24, "subject_per_window", lambda _d: win_subjects)
    monkeypatch.setattr(s24, "audio_only_probe", lambda _b, _c, seed=42: {"accuracy": 0.25})
    monkeypatch.setattr(s24, "audio_only_probe_multiview", lambda _b, _c, seed=42: {"accuracy": 0.25, "passed_shortcut_gate": True})
    monkeypatch.setattr(s24, "load_within_splits", lambda cache_dir=None: [{"fold": 1}])
    monkeypatch.setattr(s24, "get_official_split_windows", lambda _d, _f: (np.arange(0, 8), np.arange(8, 12)))
    monkeypatch.setattr(s24, "carve_inner_val_content", lambda _d, tr_idx, val_frac=0.2, seed=42: (tr_idx[:6], tr_idx[6:]))

    out_dir = tmp_path / "outputs"
    args = s24.parse_args(
        [extra_flag, "--lambda-nce", "0.3", "--out-dir", str(out_dir), "--folds", "1", "--epochs", "2", "--batch-size", "2", "--n-boot", "10", "--cpu"]
    )
    summary = s24.run_ref_c_training(args)
    assert summary["fold_metrics"][0]["zero_couple_max_abs"] <= 1e-6
    assert (Path(summary["run_dir"]) / "REF_C_ERROR_AUDIT.md").exists()
    assert (Path(summary["run_dir"]) / "ref_c_per_window_predictions.csv").exists()


def test_error_audit_tables_unpermutation_and_positions():
    from src.evaluation.error_audit import (
        build_error_audit_tables,
        compute_within_trial_window_positions,
        format_error_audit_markdown,
    )

    all_trial_ids = np.array([10, 10, 10, 20, 20, 30, 30], dtype=np.int64)
    te_idx = np.array([0, 2, 3, 4, 6], dtype=np.int64)
    pos = compute_within_trial_window_positions(all_trial_ids, te_idx)
    assert np.array_equal(pos, np.array([0, 2, 0, 1, 1], dtype=np.int64))

    # Permuted candidate slots: row 0 true slot=1 -> canonical spk 2; pred slot=1 -> canonical spk 2 (correct)
    # row 1 true slot=0 -> canonical spk 3; pred slot=2 -> canonical spk 1 (wrong: 3 -> 1)
    spk_of_slot = np.array([
        [0, 2, 1, 3],
        [3, 0, 1, 2],
        [1, 3, 2, 0],
        [2, 1, 0, 3],
    ], dtype=np.int64)
    true_slots = np.array([1, 0, 2, 3], dtype=np.int64)  # canonical: [2, 3, 2, 3]
    pred_fused = np.array([1, 2, 2, 0], dtype=np.int64)  # canonical: [2, 1, 2, 2]
    pred_couple = np.array([1, 0, 2, 3], dtype=np.int64)  # all 4 canonical matches
    pred_zero = np.array([0, 1, 0, 1], dtype=np.int64)

    tables = build_error_audit_tables(
        folds=np.array([1, 1, 2, 2], dtype=np.int64),
        window_idx=np.array([0, 1, 2, 3], dtype=np.int64),
        subjects=np.array([1, 1, 2, 2], dtype=np.int64),
        content_tids=np.array([10, 10, 20, 20], dtype=np.int64),
        win_pos_in_trial=np.array([0, 1, 0, 1], dtype=np.int64),
        spk_of_slot=spk_of_slot,
        true_slots=true_slots,
        pred_slots_fused=pred_fused,
        pred_slots_couple=pred_couple,
        pred_slots_zero=pred_zero,
        n_classes=4,
    )
    assert tables["summary"]["pooled_fused_acc"] == pytest.approx(0.5)
    assert tables["summary"]["pooled_couple_acc"] == pytest.approx(1.0)
    assert len(tables["by_listener"]) == 2
    assert len(tables["by_speaker"]) == 4
    cm = tables["confusion_matrix"]
    row_spk2 = [r for r in cm if r["true_speaker"] == 2][0]
    row_spk3 = [r for r in cm if r["true_speaker"] == 3][0]
    assert row_spk2["pred_2"] == 2
    assert row_spk3["pred_1"] == 1
    assert row_spk3["pred_2"] == 1
    md = format_error_audit_markdown(tables, title="Unit Audit")
    assert "Unit Audit" in md
    assert "Full 4x4 Speaker Confusion Matrix" in md


def test_ref_c_error_audit_only_cpu_smoke(tmp_path, monkeypatch):
    s24 = _load_script24()
    from src.models.ref_c_aad import RefCAADModel

    torch.manual_seed(23)
    n_tot, n_t, k_cands = 10, 128, 4
    eeg = torch.randn(n_tot, n_t, 6)
    cands = torch.randn(n_tot, k_cands, n_t, 1)
    labels = torch.randint(0, k_cands, (n_tot,))
    perms = torch.stack([torch.randperm(k_cands) for _ in range(n_tot)], dim=0)
    win_content = np.array([f"eval_{i // 2:03d}" for i in range(n_tot)], dtype=object)
    win_subjects = np.array([1, 1, 1, 1, 2, 2, 1, 1, 2, 2], dtype=np.int64)
    trial_ids = np.array([0, 0, 1, 1, 2, 2, 3, 3, 4, 4], dtype=np.int64)

    ckpt_dir = tmp_path / "ckpts"
    ckpt_dir.mkdir()
    m = RefCAADModel(n_eeg_ch=6, norm_mode="group")
    torch.save(m.state_dict(), ckpt_dir / "fold_01.pt")

    class FakeSplitGPU:
        def __init__(self, _data, _bank, idx, device, train=False):
            idx_t = torch.as_tensor(idx, dtype=torch.long)
            self.N = len(idx)
            self.K = k_cands
            self.T = n_t
            self.F = 1
            self.device = device
            self.eeg = eeg[idx_t]
            self.A = cands[idx_t]
            self.pos = labels[idx_t]
            self.att = labels[idx_t]
            self.subj = torch.from_numpy(win_subjects[idx]).to(device)
            self.eval_perm = perms[idx_t]
            self.eval_cands = cands[idx_t]
            self.eval_labels = (self.eval_perm == self.pos.unsqueeze(1)).nonzero(as_tuple=False)[:, 1]

        def iter_eval_batches(self, batch_size: int):
            for s0 in range(0, self.N, batch_size):
                s1 = min(self.N, s0 + batch_size)
                yield (
                    self.eeg[s0:s1],
                    None,
                    None,
                    None,
                    [self.eval_cands[s0:s1, k] for k in range(self.K)],
                    self.eval_labels[s0:s1],
                    self.eval_perm[s0:s1],
                    self.att[s0:s1],
                    self.subj[s0:s1],
                )

    monkeypatch.setattr(s24, "get_default_cache_dir", lambda cache_dir=None: tmp_path)
    monkeypatch.setattr(s24, "resolve_montage_channels", lambda _m: [f"C{i}" for i in range(6)])
    monkeypatch.setattr(s24, "_load_h16", lambda: SimpleNamespace(MultiViewGPUSplitTensors=FakeSplitGPU))
    monkeypatch.setattr(s24, "_load_h12", lambda: SimpleNamespace(_mode_seed=lambda s, _m: s))
    monkeypatch.setattr(s24, "build_eeg_subset_dataset", lambda **_kw: {"trial_ids": trial_ids})
    monkeypatch.setattr(s24, "make_candidate_bank", lambda _d, **_kw: {"k": k_cands, "construction": "qmatch", "A": cands.numpy()[..., 0], "pos": labels.numpy()})
    monkeypatch.setattr(s24, "content_per_window", lambda _d: win_content)
    monkeypatch.setattr(s24, "subject_per_window", lambda _d: win_subjects)
    monkeypatch.setattr(s24, "audio_only_probe", lambda _b, _c, seed=42: {"accuracy": 0.25})
    monkeypatch.setattr(s24, "load_within_splits", lambda cache_dir=None: [{"fold": 1}])
    monkeypatch.setattr(s24, "get_official_split_windows", lambda _d, _f: (np.arange(0, 6), np.arange(6, 10)))

    out_dir = tmp_path / "outputs"
    res = s24.main(
        ["--error-audit-only", "--ckpt-dir", str(ckpt_dir), "--out-dir", str(out_dir), "--folds", "1", "--cpu"]
    )
    run_dir = Path(res["run_dir"])
    for fname in (
        "ref_c_per_window_predictions.csv",
        "ref_c_error_by_listener.csv",
        "ref_c_error_by_speaker.csv",
        "ref_c_confusion_matrix.csv",
        "ref_c_error_by_win_pos.csv",
        "ref_c_error_by_trial.csv",
        "REF_C_ERROR_AUDIT.md",
        "ref_c_error_audit_summary.json",
    ):
        assert (run_dir / fname).exists(), f"Missing {fname}"


def test_ref_c_bilateral_crop_zero_eeg_and_asymmetry():
    from src.models.ref_c_aad import RefCAADModel

    with pytest.raises(ValueError, match="even n_eeg_ch"):
        RefCAADModel(n_eeg_ch=5, use_bilateral=True)

    torch.manual_seed(31)
    model = RefCAADModel(n_eeg_ch=6, norm_mode="group", use_bilateral=True)
    model.eval()

    bsz, n_t, k_cands = 2, 640, 4
    eeg = torch.randn(bsz, n_t, 6)
    audio = [torch.randn(bsz, n_t, 1) for _ in range(k_cands)]
    out = model(eeg=eeg, audio=audio)
    assert out["cropped_seq_len"] == 578
    assert out["couple_logits"].shape == (bsz, k_cands)

    # Swapping Left (0:3) and Right (3:6) hemispheres flips h_L - h_R and changes brain_enc
    eeg_swapped = torch.cat([eeg[..., 3:], eeg[..., :3]], dim=-1)
    out_swap = model(eeg=eeg_swapped, audio=audio)
    assert not torch.allclose(out["brain_enc"], out_swap["brain_enc"], atol=1e-4)

    # Zero EEG must produce exact zero coupling logits (h_L == h_R -> h_diff=0, h_sum=const over time)
    out_zero = model(eeg=torch.zeros_like(eeg), audio=audio)
    assert float(out_zero["couple_logits"].abs().max()) <= 1e-6


@pytest.mark.parametrize("n_seg", [3, 5])
def test_ref_c_segmented_pooling_crop_zero_eeg_and_local_norm(n_seg: int):
    from src.models.ref_c_aad import RefCAADModel

    with pytest.raises(ValueError, match="Cannot combine use_multilag"):
        RefCAADModel(n_eeg_ch=6, use_multilag=True, n_segments=n_seg)

    torch.manual_seed(41)
    model = RefCAADModel(n_eeg_ch=6, norm_mode="group", n_segments=n_seg)
    model.eval()

    bsz, n_t, k_cands = 2, 640, 4
    eeg = torch.randn(bsz, n_t, 6)
    audio = [torch.randn(bsz, n_t, 1) for _ in range(k_cands)]
    out = model(eeg=eeg, audio=audio)
    assert out["cropped_seq_len"] == 578
    assert out["couple_logits"].shape == (bsz, k_cands)

    # Zero EEG must produce exact zero coupling logits across all segments
    out_zero = model(eeg=torch.zeros_like(eeg), audio=audio)
    assert float(out_zero["couple_logits"].abs().max()) <= 1e-6


@pytest.mark.parametrize("norm_mode", ["group", "step_layer"])
def test_ref_c_msr_tcn_backbone_crop_zero_eeg_and_params(norm_mode: str):
    from src.models.ref_c_aad import RefCAADModel

    with pytest.raises(ValueError, match="eeg_backbone"):
        RefCAADModel(n_eeg_ch=6, eeg_backbone="unknown")

    torch.manual_seed(53)
    model = RefCAADModel(n_eeg_ch=6, norm_mode=norm_mode, eeg_backbone="msr_tcn")
    model.eval()

    n_eeg_params = sum(p.numel() for p in model.encoders["eeg"].parameters())
    assert 5000 <= n_eeg_params <= 30000, f"Unexpected MSR-E param count: {n_eeg_params}"
    assert int(model.encoders["eeg"].receptive_field) == 57
    assert model.receptive_field == 63

    bsz, n_t, k_cands = 2, 640, 4
    eeg = torch.randn(bsz, n_t, 6)
    audio = [torch.randn(bsz, n_t, 1) for _ in range(k_cands)]
    out = model(eeg=eeg, audio=audio)
    assert out["cropped_seq_len"] == 578
    assert out["couple_logits"].shape == (bsz, k_cands)

    # Zero EEG must produce exact zero coupling logits (57 <= 63 -> interior [31:-31] is constant)
    out_zero = model(eeg=torch.zeros_like(eeg), audio=audio)
    assert float(out_zero["couple_logits"].abs().max()) <= 1e-6


def test_ref_c_msr_tcn_runner_and_error_audit_cpu_smoke(tmp_path, monkeypatch):
    """End-to-end training + checkpoint reload + anti-cheating & error audit smoke test for --eeg-backbone msr_tcn."""
    import json

    s24 = _load_script24()
    torch.manual_seed(61)

    n_tot, n_t, k_cands = 12, 128, 4
    eeg = torch.randn(n_tot, n_t, 6)
    cands = torch.randn(n_tot, k_cands, n_t, 1)
    labels = torch.randint(0, k_cands, (n_tot,))
    perms = torch.stack([torch.randperm(k_cands) for _ in range(n_tot)], dim=0)
    win_content = np.array([f"eval_{i // 2:03d}" for i in range(n_tot)], dtype=object)
    win_subjects = np.array([1, 1, 1, 1, 2, 2, 2, 2, 1, 1, 2, 2], dtype=np.int64)
    trial_ids = np.array([0, 0, 1, 1, 2, 2, 3, 3, 4, 5, 6, 7], dtype=np.int64)

    class FakeSplitGPU:
        def __init__(self, _data, _bank, idx, device, train=False):
            idx_t = torch.as_tensor(idx, dtype=torch.long)
            self.N = len(idx)
            self.K = k_cands
            self.T = n_t
            self.F = 1
            self.device = device
            self.eeg = eeg[idx_t]
            self.A = cands[idx_t]
            self.pos = labels[idx_t]
            self.att = labels[idx_t]
            self.subj = torch.from_numpy(win_subjects[idx]).to(device)
            self.eval_perm = perms[idx_t]
            self.eval_cands = cands[idx_t]
            self.eval_labels = (self.eval_perm == self.pos.unsqueeze(1)).nonzero(as_tuple=False)[:, 1]

        def iter_eval_batches(self, batch_size: int):
            for s0 in range(0, self.N, batch_size):
                s1 = min(self.N, s0 + batch_size)
                yield (
                    self.eeg[s0:s1],
                    None,
                    None,
                    None,
                    [self.eval_cands[s0:s1, k] for k in range(self.K)],
                    self.eval_labels[s0:s1],
                    self.eval_perm[s0:s1],
                    self.att[s0:s1],
                    self.subj[s0:s1],
                )

    monkeypatch.setattr(s24, "get_default_cache_dir", lambda cache_dir=None: tmp_path)
    monkeypatch.setattr(s24, "resolve_montage_channels", lambda _m: [f"C{i}" for i in range(6)])
    monkeypatch.setattr(s24, "_load_h16", lambda: SimpleNamespace(MultiViewGPUSplitTensors=FakeSplitGPU))
    monkeypatch.setattr(s24, "_load_h12", lambda: SimpleNamespace(_mode_seed=lambda s, _m: s))
    monkeypatch.setattr(s24, "build_eeg_subset_dataset", lambda **_kw: {"trial_ids": trial_ids})
    monkeypatch.setattr(
        s24,
        "make_candidate_bank",
        lambda _d, **_kw: {"k": k_cands, "construction": "qmatch", "A": cands.numpy()[..., 0], "pos": labels.numpy()},
    )
    monkeypatch.setattr(s24, "content_per_window", lambda _d: win_content)
    monkeypatch.setattr(s24, "subject_per_window", lambda _d: win_subjects)
    monkeypatch.setattr(s24, "audio_only_probe", lambda _b, _c, seed=42: {"accuracy": 0.25})
    monkeypatch.setattr(s24, "load_within_splits", lambda cache_dir=None: [{"fold": 1}])
    monkeypatch.setattr(s24, "get_official_split_windows", lambda _d, _f: (np.arange(0, 8), np.arange(8, 12)))
    monkeypatch.setattr(s24, "carve_inner_val_content", lambda _d, tr_idx, val_frac=0.2, seed=42: (tr_idx[:6], tr_idx[6:]))

    out_dir = tmp_path / "outputs"
    summary = s24.main(
        [
            "--norm-mode", "group",
            "--eeg-backbone", "msr_tcn",
            "--lambda-nce", "0.3",
            "--val-metric", "coupling",
            "--out-dir", str(out_dir),
            "--folds", "1",
            "--epochs", "2",
            "--batch-size", "2",
            "--n-boot", "10",
            "--cpu",
        ]
    )
    run_dir = Path(summary["run_dir"])
    assert "msr_tcn" in run_dir.name
    assert (run_dir / "fold_01.pt").exists()
    assert summary["fold_metrics"][0]["zero_couple_max_abs"] <= 1e-6

    meta = json.loads((run_dir / "ref_c_experiment_metadata.json").read_text(encoding="utf-8"))
    assert meta["eeg_backbone"] == "msr_tcn"
    assert meta["n_eeg_encoder_params"] == 11064
    assert meta["eeg_receptive_field"] == 57
    assert meta["eeg_norm_groups"] == 1

    # Strict checkpoint reload via --error-audit-only with --eeg-backbone msr_tcn
    audit_res = s24.main(
        [
            "--error-audit-only",
            "--eeg-backbone", "msr_tcn",
            "--ckpt-dir", str(run_dir),
            "--out-dir", str(out_dir),
            "--folds", "1",
            "--cpu",
        ]
    )
    assert (Path(audit_res["run_dir"]) / "REF_C_ERROR_AUDIT.md").exists()


def test_ref_c_boundary_perturbation_step_layer_vs_group():
    """Verify strict boundary independence for step_layer vs global stats coupling in group norm."""
    from src.models.ref_c_aad import RefCAADModel

    torch.manual_seed(71)
    eeg_base = torch.randn(2, 640, 6)
    eeg_pert = eeg_base.clone()
    # Perturb only outer samples 0:3 and 637:640 (strictly outside MSR-E RF=57 crop [31:609])
    eeg_pert[:, :3, :] += 50.0
    eeg_pert[:, 637:, :] -= 50.0

    aud_base = torch.randn(2, 640, 1)
    aud_pert = aud_base.clone()
    aud_pert[:, :3, :] += 50.0
    aud_pert[:, 637:, :] -= 50.0

    # 1. MSR-E (RF=57 <= 63): entire 578-sample crop [31:609] is outside raw 0:3 and 637:640
    m_msr_step = RefCAADModel(n_eeg_ch=6, norm_mode="step_layer", eeg_backbone="msr_tcn").eval()
    z_base_step = m_msr_step.encode({"eeg": eeg_base})["eeg"]
    z_pert_step = m_msr_step.encode({"eeg": eeg_pert})["eeg"]
    assert float((z_base_step - z_pert_step).abs().max()) <= 1e-5

    m_msr_grp = RefCAADModel(n_eeg_ch=6, norm_mode="group", eeg_backbone="msr_tcn").eval()
    z_base_grp = m_msr_grp.encode({"eeg": eeg_base})["eeg"]
    z_pert_grp = m_msr_grp.encode({"eeg": eeg_pert})["eeg"]
    # Temporal GroupNorm couples outer boundary spikes into interior statistics
    assert float((z_base_grp - z_pert_grp).abs().max()) > 1e-4

    # 2. Original Ref-C & Audio path (RF=63): inner 572 samples ([:, 3:-3, :] of cropped 578)
    # depend convolutionally only on raw [3:637].
    m_ref_step = RefCAADModel(n_eeg_ch=6, norm_mode="step_layer", eeg_backbone="ref_c").eval()
    zr_base_step = m_ref_step.encode({"eeg": eeg_base})["eeg"][:, 3:-3, :]
    zr_pert_step = m_ref_step.encode({"eeg": eeg_pert})["eeg"][:, 3:-3, :]
    assert float((zr_base_step - zr_pert_step).abs().max()) <= 1e-5

    za_base_step = m_ref_step.audio_encoder(aud_base)[:, 3:-3, :]
    za_pert_step = m_ref_step.audio_encoder(aud_pert)[:, 3:-3, :]
    assert float((za_base_step - za_pert_step).abs().max()) <= 1e-5

    m_ref_grp = RefCAADModel(n_eeg_ch=6, norm_mode="group", eeg_backbone="ref_c").eval()
    zr_base_grp = m_ref_grp.encode({"eeg": eeg_base})["eeg"][:, 3:-3, :]
    zr_pert_grp = m_ref_grp.encode({"eeg": eeg_pert})["eeg"][:, 3:-3, :]
    assert float((zr_base_grp - zr_pert_grp).abs().max()) > 1e-4

    za_base_grp = m_ref_grp.audio_encoder(aud_base)[:, 3:-3, :]
    za_pert_grp = m_ref_grp.audio_encoder(aud_pert)[:, 3:-3, :]
    assert float((za_base_grp - za_pert_grp).abs().max()) > 1e-4


@pytest.mark.parametrize("backbone", ["eegnet_tcn", "eeg_conformer", "graph_tcn"])
@pytest.mark.parametrize("n_seg", [1, 5])
def test_nextgen_backbones_shape_rf_boundary_zero_grad_and_ckpt(tmp_path, backbone: str, n_seg: int):
    """Verify shape, RF, strict boundary independence, zero-EEG, gradients, and ckpt reload for new backbones."""
    from src.models.ref_c_aad import RefCAADModel
    from src.training.wave1_losses import wave1_total_loss

    torch.manual_seed(83)
    model = RefCAADModel(n_eeg_ch=6, norm_mode="group", eeg_backbone=backbone, n_segments=n_seg)
    pb = model.parameter_breakdown()
    am = model.architecture_metadata()

    expected_rf = {"eegnet_tcn": 57, "eeg_conformer": 19, "graph_tcn": 47}[backbone]
    expected_range = {"eegnet_tcn": (5000, 20000), "eeg_conformer": (10000, 30000), "graph_tcn": (5000, 25000)}[backbone]
    lo, hi = expected_range
    assert lo <= pb["n_eeg_encoder_params"] <= hi
    assert am["eeg_receptive_field"] == expected_rf
    assert am["common_receptive_field"] == 63
    assert am["eeg_norm_type"] == "step_layer"
    assert am["eeg_norm_groups"] is None

    # 1. Forward & gradient propagation with wave1_total_loss (NCE 0.3)
    bsz, n_t, k_cands = 3, 640, 4
    eeg = torch.randn(bsz, n_t, 6, requires_grad=True)
    audio = [torch.randn(bsz, n_t, 1) for _ in range(k_cands)]
    labels = torch.tensor([0, 2, 1], dtype=torch.long)
    perms = torch.stack([torch.arange(k_cands) for _ in range(bsz)], dim=0)

    model.train()
    out_tr = model(eeg=eeg, audio=audio, spk_of_slot=perms)
    assert out_tr["brain_enc"].shape == (bsz, 578, 16)
    assert out_tr["cropped_seq_len"] == 578
    assert out_tr["logits"].shape == (bsz, k_cands)
    assert torch.isfinite(out_tr["logits"]).all()

    subjects = torch.tensor([1, 1, 2], dtype=torch.long)
    loss, _ = wave1_total_loss(
        out_tr,
        label=labels,
        subject=subjects,
        head=model.head,
        spk_label=labels,
        lambda_nce=0.3,
        lambda_rank=0.0,
        nce_tau=1.0,
        rank_margin=0.5,
    )
    assert torch.isfinite(loss)
    loss.backward()
    assert eeg.grad is not None and torch.isfinite(eeg.grad).all() and float(eeg.grad.abs().sum()) > 0.0
    for name, p in model.encoders["eeg"].named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), f"Missing/NaN grad on {backbone}.{name}"

    # 2. Eval-mode zero-EEG invariance & strict boundary-perturbation invariance
    model.eval()
    with torch.no_grad():
        out_zero = model(eeg=torch.zeros(bsz, n_t, 6), audio=audio, spk_of_slot=perms)
        assert float(out_zero["couple_logits"].abs().max()) <= 1e-6

        eeg_clean = torch.randn(2, n_t, 6)
        eeg_pert = eeg_clean.clone()
        # Outer boundary samples 0:3 and 637:640 cannot reach [31:609] for RF <= 57
        eeg_pert[:, :3, :] += 50.0
        eeg_pert[:, 637:, :] -= 50.0
        z1 = model.encode({"eeg": eeg_clean})["eeg"]
        z2 = model.encode({"eeg": eeg_pert})["eeg"]
        assert z1.shape == (2, 578, 16)
        assert float((z1 - z2).abs().max()) <= 1e-5

    # 3. Strict checkpoint save & reload equivalence
    ckpt_p = tmp_path / f"{backbone}_s{n_seg}.pt"
    torch.save(model.state_dict(), ckpt_p)
    reloaded = RefCAADModel(n_eeg_ch=6, norm_mode="group", eeg_backbone=backbone, n_segments=n_seg).eval()
    reloaded.load_state_dict(torch.load(ckpt_p, map_location="cpu"), strict=True)
    with torch.no_grad():
        z_rel = reloaded.encode({"eeg": eeg_clean})["eeg"]
        assert float((z1 - z_rel).abs().max()) <= 1e-6


def test_conformer_pre_attention_crop_and_head_variants():
    """Prove Conformer attention cannot leak outer 0:22 / 618:640 samples and is not double-cropped."""
    from src.models.ref_c_aad import RefCAADModel

    torch.manual_seed(97)
    for n_heads in (2, 4):
        m = RefCAADModel(
            n_eeg_ch=6,
            eeg_backbone="eeg_conformer",
            conformer_heads=n_heads,
            conformer_dim=24,
            n_segments=5,
        ).eval()
        eeg1 = torch.randn(2, 640, 6)
        eeg2 = eeg1.clone()
        # Stem RF = 19 (bw_stem = 9); pre-attention crop removes 31 samples -> raw [0:22] and [618:640] are unreachable
        eeg2[:, :22, :] += 100.0
        eeg2[:, 618:, :] -= 100.0
        with torch.no_grad():
            z1 = m.encode({"eeg": eeg1})["eeg"]
            z2 = m.encode({"eeg": eeg2})["eeg"]
            assert z1.shape == (2, 578, 16), f"Expected 578 (no double-crop), got {z1.shape}"
            assert float((z1 - z2).abs().max()) <= 1e-5


def test_graph_tcn_anatomical_adjacency_masking():
    """Verify 6-electrode graph topology and strict masking of non-anatomical edges."""
    from src.models.ref_c_aad import RefCAADModel

    m = RefCAADModel(n_eeg_ch=6, eeg_backbone="graph_tcn").eval()
    enc = m.encoders["eeg"]
    meta = enc.architecture_metadata()
    g_info = meta["graph_adjacency"]
    assert g_info["n_nodes"] == 6
    assert g_info["electrodes"] == ["FC5", "T7", "CP5", "FC6", "T8", "CP6"]
    # 6 self-loops + 2*(2 left chain + 2 right chain + 3 homologous) = 20 directed entries
    assert g_info["n_nonzero_mask_entries"] == 20

    blk0 = enc.blocks[0]
    with torch.no_grad():
        blk0.edge_delta.fill_(3.0)
        a_eff = blk0.effective_adjacency()
        off_mask = blk0.adj_mask == 0
        assert int(off_mask.sum().item()) == 16
        assert float(a_eff[off_mask].abs().max().item()) == 0.0


def test_temporal_position_analysis_trial_clustered_tables():
    """Unit test build_temporal_position_analysis & format_temporal_position_markdown."""
    from src.evaluation.temporal_position_analysis import (
        build_temporal_position_analysis,
        format_temporal_position_markdown,
    )

    rng = np.random.default_rng(101)
    # 4 trials x 5 positions = 20 windows across 2 subjects, 2 folds
    n_win = 20
    trial_ids = np.repeat(np.arange(4), 5)
    win_pos = np.tile(np.arange(5), 4)
    subjects = np.repeat([1, 2], 10)
    folds = np.repeat([0, 1], 10)
    content_tids = np.array([f"eval_{t:03d}" for t in trial_ids], dtype=object)
    spk_of_slot = np.tile(np.arange(4), (n_win, 1))
    true_slots = np.zeros(n_win, dtype=np.int64)

    # Make pos 0 wrong (slot 1 beats slot 0) and pos 1..4 correct (slot 0 wins)
    fused_logits = rng.normal(0.0, 0.1, size=(n_win, 4))
    for i in range(n_win):
        if win_pos[i] == 0:
            fused_logits[i, 1] = 2.0
            fused_logits[i, 0] = -1.0
        else:
            fused_logits[i, 0] = 2.0
            fused_logits[i, 1] = -1.0
    couple_logits = fused_logits.copy()
    pred_zero = np.ones(n_win, dtype=np.int64)

    eeg_all = rng.normal(0.0, 1.0, size=(n_win, 64, 6)).astype(np.float32)
    raw_aud = [rng.normal(0.0, 1.0, size=(n_win, 64, 1)).astype(np.float32) for _ in range(4)]
    qmatch_bank = rng.normal(0.0, 1.0, size=(n_win, 4, 64)).astype(np.float32)

    res = build_temporal_position_analysis(
        folds=folds,
        window_idx=np.arange(n_win),
        trial_ids=trial_ids,
        subjects=subjects,
        content_tids=content_tids,
        win_pos_in_trial=win_pos,
        spk_of_slot=spk_of_slot,
        true_slots=true_slots,
        fused_logits=fused_logits,
        couple_logits=couple_logits,
        pred_slots_zero=pred_zero,
        eeg_windows=eeg_all,
        raw_audio_list=raw_aud,
        qmatch_audio_bank=qmatch_bank,
        n_boot=25,
        seed=42,
    )
    assert res["by_position"][0]["fused_acc"] == pytest.approx(0.0)
    assert res["by_position"][3]["fused_acc"] == pytest.approx(1.0)
    assert res["summary"]["n_listeners_pos0_weaker_than_later"] == 2
    paired_all = [r for r in res["paired_deltas"] if r["comparison"] == "pos_1to4_mean_minus_pos_0"][0]
    assert paired_all["fused_delta"] == pytest.approx(1.0)
    md = format_temporal_position_markdown(res, title="Pos Unit Test")
    assert "Pos Unit Test" in md
    assert "EEG & Candidate Audio Envelope Signal Statistics" in md


@pytest.mark.parametrize("backbone", ["eegnet_tcn", "eeg_conformer", "graph_tcn"])
def test_nextgen_backbones_full_runner_and_position_analysis_cpu_smoke(tmp_path, monkeypatch, backbone: str):
    """Exercise scripts/24_train_ref_c.py training + position-analysis reload for all 3 new backbones with seg5."""
    import json

    s24 = _load_script24()
    torch.manual_seed(109)

    n_tot, n_t, k_cands = 12, 128, 4
    eeg = torch.randn(n_tot, n_t, 6)
    cands = torch.randn(n_tot, k_cands, n_t, 1)
    labels = torch.randint(0, k_cands, (n_tot,))
    perms = torch.stack([torch.randperm(k_cands) for _ in range(n_tot)], dim=0)
    win_content = np.array([f"eval_{i // 2:03d}" for i in range(n_tot)], dtype=object)
    win_subjects = np.array([1, 1, 1, 1, 2, 2, 2, 2, 1, 1, 2, 2], dtype=np.int64)
    trial_ids = np.array([0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5], dtype=np.int64)

    class FakeSplitGPU:
        def __init__(self, _data, _bank, idx, device, train=False):
            idx_t = torch.as_tensor(idx, dtype=torch.long)
            self.N = len(idx)
            self.K = k_cands
            self.T = n_t
            self.F = 1
            self.device = device
            self.eeg = eeg[idx_t]
            self.A = cands[idx_t]
            self.pos = labels[idx_t]
            self.att = labels[idx_t]
            self.subj = torch.from_numpy(win_subjects[idx]).to(device)
            self.eval_perm = perms[idx_t]
            self.eval_cands = cands[idx_t]
            self.eval_labels = (self.eval_perm == self.pos.unsqueeze(1)).nonzero(as_tuple=False)[:, 1]

        def iter_eval_batches(self, batch_size: int):
            for s0 in range(0, self.N, batch_size):
                s1 = min(self.N, s0 + batch_size)
                yield (
                    self.eeg[s0:s1],
                    None,
                    None,
                    None,
                    [self.eval_cands[s0:s1, k] for k in range(self.K)],
                    self.eval_labels[s0:s1],
                    self.eval_perm[s0:s1],
                    self.att[s0:s1],
                    self.subj[s0:s1],
                )

    fake_data = {
        "trial_ids": trial_ids,
        "eeg": eeg.numpy(),
        "audio": [cands[:, k].numpy() for k in range(k_cands)],
    }
    monkeypatch.setattr(s24, "get_default_cache_dir", lambda cache_dir=None: tmp_path)
    monkeypatch.setattr(s24, "resolve_montage_channels", lambda _m: ["FC5", "T7", "CP5", "FC6", "T8", "CP6"])
    monkeypatch.setattr(s24, "_load_h16", lambda: SimpleNamespace(MultiViewGPUSplitTensors=FakeSplitGPU))
    monkeypatch.setattr(s24, "_load_h12", lambda: SimpleNamespace(_mode_seed=lambda s, _m: s))
    monkeypatch.setattr(s24, "build_eeg_subset_dataset", lambda **_kw: fake_data)
    monkeypatch.setattr(
        s24,
        "make_candidate_bank",
        lambda _d, **_kw: {"k": k_cands, "construction": "qmatch", "A": cands.numpy()[..., 0], "pos": labels.numpy()},
    )
    monkeypatch.setattr(s24, "content_per_window", lambda _d: win_content)
    monkeypatch.setattr(s24, "subject_per_window", lambda _d: win_subjects)
    monkeypatch.setattr(s24, "audio_only_probe", lambda _b, _c, seed=42: {"accuracy": 0.25})
    monkeypatch.setattr(s24, "load_within_splits", lambda cache_dir=None: [{"fold": 1}])
    monkeypatch.setattr(s24, "get_official_split_windows", lambda _d, _f: (np.arange(0, 8), np.arange(8, 12)))
    monkeypatch.setattr(s24, "carve_inner_val_content", lambda _d, tr_idx, val_frac=0.2, seed=42: (tr_idx[:6], tr_idx[6:]))

    out_dir = tmp_path / "outputs"
    summary = s24.main(
        [
            "--norm-mode", "group",
            "--eeg-backbone", backbone,
            "--n-segments", "5",
            "--lambda-nce", "0.3",
            "--val-metric", "coupling",
            "--out-dir", str(out_dir),
            "--folds", "1",
            "--epochs", "2",
            "--batch-size", "2",
            "--n-boot", "10",
            "--cpu",
        ]
    )
    run_dir = Path(summary["run_dir"])
    assert backbone in run_dir.name and "seg5" in run_dir.name
    assert summary["fold_metrics"][0]["zero_couple_max_abs"] <= 1e-6
    assert (run_dir / "TEMPORAL_POSITION_REPORT.md").exists()
    assert (run_dir / "ref_c_pos_signal_stats.csv").exists()

    meta = json.loads((run_dir / "ref_c_experiment_metadata.json").read_text(encoding="utf-8"))
    assert meta["eeg_backbone"] == backbone
    assert meta["n_segments"] == 5
    assert meta["eeg_norm_type"] == "step_layer"
    assert meta["parameter_breakdown"]["n_total_params"] == meta["n_params"]

    pos_res = s24.main(
        [
            "--position-analysis-only",
            "--eeg-backbone", backbone,
            "--n-segments", "5",
            "--ckpt-dir", str(run_dir),
            "--out-dir", str(out_dir),
            "--folds", "1",
            "--n-boot", "10",
            "--cpu",
        ]
    )
    assert pos_res["task"] == "ref_c_pos_analysis"
    assert (Path(pos_res["run_dir"]) / "TEMPORAL_POSITION_REPORT.md").exists()
