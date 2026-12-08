"""Unit and CPU smoke tests for G1 (Channel Reliability) and G2 (Temporal Attention) gating."""
from __future__ import annotations

import numpy as np
import pytest
import torch

from src.evaluation.maestro_evaluator import Evaluator
from src.models.gated_ref_b_model import (
    GatedAADModel,
    verify_gated_initial_equivalence,
)
from src.models.maestro_classification import AADModel
from src.models.maestro_losses import total_loss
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


@pytest.mark.parametrize(
    "use_g1,use_g2",
    [(True, False), (False, True), (True, True)],
)
def test_zero_gamma_equivalence_with_wave1_ref_b(tmp_path, use_g1: bool, use_g2: bool) -> None:
    torch.manual_seed(42)
    ref_b = Wave1AADModel(n_eeg_ch=6)
    ckpt = tmp_path / "fold_00.pt"
    torch.save(ref_b.state_dict(), ckpt)

    gated = GatedAADModel(use_g1=use_g1, use_g2=use_g2, n_eeg_ch=6)
    gated.load_base_checkpoint(ckpt)

    eeg, audio, _, _, spk_of_slot = _make_batch(bsz=4, n_t=128, seed=7)
    diffs = verify_gated_initial_equivalence(
        gated, ref_b.e0_base, eeg, audio, spk_of_slot=spk_of_slot, atol=1e-6
    )
    assert diffs["brain_max_diff"] <= 1e-6
    assert diffs["couple_max_diff"] <= 1e-6


def test_zero_eeg_maps_to_exact_zero() -> None:
    gated = GatedAADModel(use_g1=True, use_g2=True, n_eeg_ch=6)
    with torch.no_grad():
        gated.channel_gate.gamma_ch.fill_(0.5)
        gated.temporal_gate.gamma_t.fill_(0.5)

    zeros = torch.zeros(4, 128, 6)
    out_ch = gated.channel_gate(zeros)
    assert torch.equal(out_ch, zeros)
    out_t = gated.temporal_gate(torch.zeros(4, 128, 16))
    assert torch.equal(out_t, torch.zeros(4, 128, 16))


@pytest.mark.parametrize("mode", ["frozen_backbone", "finetune"])
def test_gradient_flow_and_frozen_backbone_protection(mode: str) -> None:
    torch.manual_seed(17)
    model = GatedAADModel(use_g1=True, use_g2=True, n_eeg_ch=6)
    e0_before = {k: v.detach().clone() for k, v in model.e0_model.state_dict().items()}
    model.set_training_mode(mode)
    opt = torch.optim.AdamW(model.get_optimizer_param_groups(backbone_lr=1e-3, gate_lr=1e-2))

    eeg, audio, labels, subjects, spk_of_slot = _make_batch(bsz=6, n_t=128, seed=11)
    spk_lbl = torch.gather(spk_of_slot, 1, labels.unsqueeze(1)).squeeze(1)

    for _ in range(2):
        opt.zero_grad()
        out = model(eeg=eeg, audio=audio, spk_of_slot=spk_of_slot)
        loss, _ = total_loss(out, labels, subjects, model.head, spk_label=spk_lbl)
        loss.backward()
        opt.step()

    assert float(model.channel_gate.gamma_ch.abs().item()) > 0.0
    assert float(model.temporal_gate.gamma_t.abs().item()) > 0.0

    e0_changed = any(
        not torch.allclose(v, e0_before[k])
        for k, v in model.e0_model.state_dict().items()
        if v.is_floating_point()
    )
    if mode == "frozen_backbone":
        assert not e0_changed
    else:
        assert e0_changed


@pytest.mark.parametrize(
    "use_g1,use_g2",
    [(True, False), (False, True), (True, True)],
)
def test_evaluator_battery_compatibility(use_g1: bool, use_g2: bool) -> None:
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

    model = GatedAADModel(use_g1=use_g1, use_g2=use_g2, n_eeg_ch=6)
    res = Evaluator(model, sp, torch.device("cpu")).battery(n_shuffle=3, include_metrics=True)
    assert 0.0 <= float(res["accuracy"]) <= 1.0
    assert 0.0 <= float(res["null_mean"]) <= 1.0
    assert 0.0 <= float(res["zeros_accuracy"]) <= 1.0


@pytest.mark.parametrize("exp_name", ["G1", "G2", "G1_G2"])
def test_g1_g2_runner_cpu_smoke(tmp_path, monkeypatch, exp_name: str) -> None:
    import importlib.util
    from pathlib import Path

    spec = importlib.util.spec_from_file_location(
        "run_g1_g2_18", Path("scripts/18_run_g1_g2_gating.py")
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
            "--exp",
            exp_name,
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
    summary = mod.run_g1_g2_experiment(args)
    assert summary["exp"] == exp_name
    assert summary["backbone_mode"] == "frozen_backbone"
    assert summary["folds"][0]["eq_brain_diff"] <= 1e-6
    assert summary["folds"][0]["eq_couple_diff"] <= 1e-6
