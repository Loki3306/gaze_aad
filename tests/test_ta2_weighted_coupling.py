"""Unit and CPU smoke tests for TA2 EEG-conditioned weighted coupling."""
from __future__ import annotations

import numpy as np
import pytest
import torch

from src.evaluation.maestro_evaluator import Evaluator
from src.models.maestro_losses import total_loss
from src.models.ta2_weighted_coupling import (
    TA2WeightedCouplingAADModel,
    verify_ta2_initial_equivalence,
)
from src.models.wave1_aad import Wave1AADModel


def _make_batch(bsz: int = 8, n_t: int = 128, n_ch: int = 6, seed: int = 0):
    rng = np.random.default_rng(seed)
    eeg = torch.from_numpy(rng.normal(0.0, 1.0, size=(bsz, n_t, n_ch)).astype(np.float32))
    audio = [
        torch.from_numpy(rng.normal(0.0, 1.0, size=(bsz, n_t, 1)).astype(np.float32))
        for _ in range(4)
    ]
    labels = torch.randint(0, 4, (bsz,), dtype=torch.long)
    subjects = torch.randint(0, 16, (bsz,), dtype=torch.long)
    spk_of_slot = torch.arange(4, dtype=torch.long).unsqueeze(0).repeat(bsz, 1)
    return eeg, audio, labels, subjects, spk_of_slot


def test_ta2_uniform_alpha_and_ref_b_equivalence(tmp_path) -> None:
    torch.manual_seed(42)
    ref_b = Wave1AADModel(n_eeg_ch=6)
    ckpt = tmp_path / "fold_00.pt"
    torch.save(ref_b.state_dict(), ckpt)

    ta2 = TA2WeightedCouplingAADModel(n_eeg_ch=6)
    ta2.load_base_checkpoint(ckpt)

    eeg, audio, _, _, spk_of_slot = _make_batch(bsz=4, n_t=640, seed=7)
    z = ta2.encode({"eeg": eeg})["eeg"]
    alpha = ta2.head.compute_alpha(z)
    assert torch.allclose(alpha, torch.full_like(alpha, 1.0 / 640.0), atol=1e-7)

    diffs = verify_ta2_initial_equivalence(
        ta2, ref_b.e0_base, eeg, audio, spk_of_slot=spk_of_slot, atol=1e-6
    )
    assert diffs["brain_max_diff"] <= 1e-6
    assert diffs["corr_max_diff"] <= 1e-6
    assert diffs["couple_max_diff"] <= max(1e-6, 1e-6 * float(ta2.head.log_tau.exp().item()))


def test_ta2_weighted_corr_no_catastrophic_cancellation() -> None:
    from src.models.maestro_classification import CouplingHead
    from src.models.ta2_weighted_coupling import WeightedCouplingHead

    torch.manual_seed(0)
    b = torch.full((4, 640, 16), 10.0) + torch.randn(4, 640, 16) * 1e-5
    a = torch.randn(4, 640, 16)
    alpha = torch.softmax(torch.zeros(4, 640, 1), dim=1)
    c_base = CouplingHead.corr(b, a)
    c_ta2 = WeightedCouplingHead().weighted_corr(b, a, alpha)
    assert float((c_base - c_ta2).abs().max().item()) <= 1e-6


@pytest.mark.parametrize("mode", ["frozen_backbone", "finetune"])
def test_ta2_immediate_gradient_flow_and_frozen_protection(mode: str) -> None:
    torch.manual_seed(17)
    model = TA2WeightedCouplingAADModel(n_eeg_ch=6)
    e0_before = {k: v.detach().clone() for k, v in model.e0_model.state_dict().items()}
    w_before = model.head.w.weight.detach().clone()
    attn_before = model.head.attn_out.weight.detach().clone()

    model.set_training_mode(mode)
    opt = torch.optim.AdamW(model.get_optimizer_param_groups(backbone_lr=1e-3, attn_lr=1e-2))

    eeg, audio, labels, subjects, spk_of_slot = _make_batch(bsz=6, n_t=128, seed=11)
    spk_lbl = torch.gather(spk_of_slot, 1, labels.unsqueeze(1)).squeeze(1)

    for _ in range(2):
        opt.zero_grad()
        out = model(eeg=eeg, audio=audio, spk_of_slot=spk_of_slot)
        loss, _ = total_loss(out, labels, subjects, model.head, spk_label=spk_lbl)
        loss.backward()
        opt.step()

    assert not torch.allclose(model.head.attn_out.weight, attn_before)
    e0_changed = any(
        not torch.allclose(v, e0_before[k])
        for k, v in model.e0_model.state_dict().items()
        if v.is_floating_point()
    )
    w_changed = not torch.allclose(model.head.w.weight, w_before)
    if mode == "frozen_backbone":
        assert not e0_changed
        assert not w_changed
    else:
        assert e0_changed
        assert w_changed


def test_ta2_evaluator_battery_compatibility() -> None:
    class _Split:
        def __iter__(self):
            yield (
                self.eeg,
                None,
                None,
                None,
                self.audio,
                self.labels,
                self.spk_of_slot,
                self.att_speakers,
                self.subjects,
            )

    eeg, audio, labels, subjects, spk_of_slot = _make_batch(bsz=8, n_t=128, seed=19)
    sp = _Split()
    sp.eeg = eeg
    sp.audio = audio
    sp.labels = labels
    sp.subjects = subjects
    sp.spk_of_slot = spk_of_slot
    sp.att_speakers = torch.gather(spk_of_slot, 1, labels.unsqueeze(1)).squeeze(1)
    sp.trial_ids = torch.arange(8, dtype=torch.long)
    sp.n = 8

    model = TA2WeightedCouplingAADModel(n_eeg_ch=6)
    res = Evaluator(model, sp, torch.device("cpu")).battery(n_shuffle=3, include_metrics=True)
    assert 0.0 <= float(res["accuracy"]) <= 1.0
    assert 0.0 <= float(res["null_mean"]) <= 1.0
    assert 0.0 <= float(res["zeros_accuracy"]) <= 1.0


def test_ta2_runner_cpu_smoke(tmp_path, monkeypatch) -> None:
    import importlib.util
    from pathlib import Path

    spec = importlib.util.spec_from_file_location(
        "run_ta2_19", Path("scripts/19_run_ta2_weighted_coupling.py")
    )
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(mod)

    rng = np.random.default_rng(123)
    n_trials = 8
    win_per_trial = 4
    n_win = n_trials * win_per_trial
    n_t = 128
    data = {
        "eeg": rng.normal(0.0, 1.0, size=(n_win, n_t, 6)).astype(np.float32),
        "video": None,
        "gaze": None,
        "imu": None,
        "audio": [
            rng.normal(0.0, 1.0, size=(n_win, n_t, 1)).astype(np.float32)
            for _ in range(4)
        ],
        "att_idxs": np.repeat(np.arange(n_trials) % 4, win_per_trial).astype(np.int64),
        "trial_ids": np.repeat(np.arange(n_trials), win_per_trial).astype(np.int64),
        "trial_meta_ids": np.arange(n_trials, dtype=np.int64),
        "trial_meta_att_idx": (np.arange(n_trials) % 4).astype(np.int64),
        "trial_meta_subject": np.array([1, 1, 1, 1, 2, 2, 2, 2], dtype=np.int64),
        "trial_meta_tid": np.array([f"t{i % 4}" for i in range(n_trials)], dtype=object),
        "selected_channels": ["FC5", "T7", "CP5", "FC6", "T8", "CP6"],
        "montage": "temporal_6ch_fc_cp",
    }
    folds = [
        {
            "fold": 0,
            "setting": "within",
            "train_trials": ["t0", "t1", "t2"],
            "test_trials": ["t3"],
        }
    ]
    base_dir = tmp_path / "ref_b"
    base_dir.mkdir()
    torch.save(Wave1AADModel(n_eeg_ch=6).state_dict(), base_dir / "fold_00.pt")

    monkeypatch.setattr(mod, "build_eeg_subset_dataset", lambda **kw: data)
    monkeypatch.setattr(mod, "load_within_splits", lambda **kw: folds)
    monkeypatch.setattr(
        mod,
        "audio_only_probe",
        lambda *a, **kw: {"accuracy": 0.25, "passed_shortcut_gate": True},
    )

    out_dir = tmp_path / "out"
    args = mod.parse_args(
        [
            "--base-dir",
            str(base_dir),
            "--epochs",
            "2",
            "--batch-size",
            "4",
            "--folds",
            "0",
            "--out-dir",
            str(out_dir),
            "--cpu",
        ]
    )
    summary = mod.run_ta2_experiment(args)
    assert summary["exp"] == "TA2"
    assert summary["backbone_mode"] == "frozen_backbone"
    assert summary["folds"][0]["eq_brain_diff"] <= 1e-6
    assert summary["folds"][0]["eq_couple_diff"] <= 1e-6
    assert len(list(out_dir.glob("*/ta2_summary.json"))) == 1
    assert len(list(out_dir.glob("*/fold_metrics.csv"))) == 1
