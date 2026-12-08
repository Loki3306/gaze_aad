"""Unit and smoke tests for E7 (Multiband EEG) and E8 (6-Node GAT) residual models."""
from __future__ import annotations

import numpy as np
import pytest
import torch
import torch.nn as nn

from src.evaluation.maestro_evaluator import Evaluator
from src.models.bilateral_graph_residual import (
    EXPECTED_6CH_CHANNELS,
    SixNodeGraphAttentionResidualBranch,
    build_6ch_ear_adjacency,
    validate_6ch_topology,
)
from src.models.e7_e8_residual_model import (
    E7E8ResidualAADModel,
    verify_initial_equivalence,
)
from src.models.maestro_classification import AADModel
from src.models.maestro_losses import total_loss
from src.models.multiband_eeg_residual import (
    MultibandEEGResidualBranch,
    decompose_trial_multiband_sos,
)


def _make_synthetic_batch(
    bsz: int = 8,
    n_t: int = 640,
    n_ch: int = 6,
    with_bands: bool = True,
    seed: int = 0,
):
    rng = np.random.default_rng(seed)
    eeg_raw = rng.normal(0.0, 1.0, size=(bsz, n_t, n_ch)).astype(np.float32)
    if with_bands:
        bands = rng.normal(0.0, 1.0, size=(bsz, n_t, n_ch * 4)).astype(np.float32)
        eeg = torch.from_numpy(np.concatenate([eeg_raw, bands], axis=-1))
    else:
        eeg = torch.from_numpy(eeg_raw)
    audio = [
        torch.from_numpy(rng.normal(0.0, 1.0, size=(bsz, n_t, 1)).astype(np.float32))
        for _ in range(4)
    ]
    labels = torch.randint(0, 4, (bsz,), dtype=torch.long)
    subjects = torch.randint(0, 16, (bsz,), dtype=torch.long)
    spk_of_slot = torch.arange(4, dtype=torch.long).unsqueeze(0).repeat(bsz, 1)
    return eeg, audio, labels, subjects, spk_of_slot


def test_decompose_trial_multiband_sos_frequency_selectivity() -> None:
    fs = 64.0
    t_sec = 30.0
    t = np.arange(int(fs * t_sec), dtype=np.float64) / fs
    freqs = [2.0, 6.0, 10.0, 20.0]  # delta, theta, alpha, beta
    # Put all 4 sinusoids into 6 channels
    sig = sum(np.sin(2.0 * np.pi * f * t) for f in freqs)[:, None]
    eeg_tc = np.repeat(sig, 6, axis=1).astype(np.float32)

    out = decompose_trial_multiband_sos(eeg_tc, fs=fs)
    assert out.shape == (len(t), 6, 4)
    assert out.dtype == np.float32
    assert np.all(np.isfinite(out))

    # Each band should correlate strongly with its target sinusoid
    for b_idx, f in enumerate(freqs):
        target = np.sin(2.0 * np.pi * f * t)
        corr = np.corrcoef(out[:, 0, b_idx], target)[0, 1]
        assert corr > 0.90, f"Band {b_idx} ({f} Hz) corr={corr:.3f}"


def test_6ch_adjacency_and_topology_validation() -> None:
    adj = build_6ch_ear_adjacency()
    assert adj.shape == (6, 6)
    assert torch.equal(adj, adj.t())
    # Self-loops
    assert torch.all(torch.diag(adj) == 1.0)
    # Local L (FC5-T7-CP5) and R (FC6-T8-CP6)
    for u, v in [(0, 1), (1, 2), (3, 4), (4, 5)]:
        assert adj[u, v] == 1.0
    # Cross-hemisphere homologous
    for u, v in [(0, 3), (1, 4), (2, 5)]:
        assert adj[u, v] == 1.0
    # Non-adjacent edges must be zero
    for u, v in [(0, 2), (3, 5), (0, 4), (1, 5)]:
        assert adj[u, v] == 0.0

    validate_6ch_topology(EXPECTED_6CH_CHANNELS)
    with pytest.raises(ValueError):
        validate_6ch_topology(("FC6", "T8", "CP6", "FC5", "T7", "CP5"))


@pytest.mark.parametrize(
    "use_e7,use_e8,with_bands",
    [
        (True, False, True),
        (False, True, False),
        (True, True, True),
    ],
)
def test_zero_gamma_initial_equivalence(
    use_e7: bool, use_e8: bool, with_bands: bool
) -> None:
    torch.manual_seed(42)
    base = AADModel(mode="eeg", n_eeg_ch=6)
    res = E7E8ResidualAADModel(use_e7=use_e7, use_e8=use_e8, n_eeg_ch=6)
    res.e0_model.load_state_dict(base.state_dict(), strict=True)

    eeg, audio, _, _, spk_of_slot = _make_synthetic_batch(
        bsz=4, n_t=128, with_bands=with_bands, seed=7
    )
    diffs = verify_initial_equivalence(
        res, base, eeg, audio, spk_of_slot=spk_of_slot, atol=1e-6
    )
    assert diffs["brain_max_diff"] <= 1e-6
    assert diffs["couple_max_diff"] <= 1e-6


def test_no_final_output_dropout_on_residuals() -> None:
    e7 = MultibandEEGResidualBranch()
    assert isinstance(e7.proj, nn.Conv1d)
    for enc in e7.band_encoders:
        assert isinstance(enc.out_proj, nn.Conv1d)

    e8 = SixNodeGraphAttentionResidualBranch()
    assert isinstance(e8.readout, nn.Conv1d)


@pytest.mark.parametrize("mode", ["frozen_backbone", "finetune"])
def test_gradient_flow_and_training_modes(mode: str) -> None:
    torch.manual_seed(123)
    model = E7E8ResidualAADModel(use_e7=True, use_e8=True, n_eeg_ch=6)
    e0_before = {k: v.detach().clone() for k, v in model.e0_model.state_dict().items()}
    model.set_training_mode(mode)
    opt = torch.optim.AdamW(model.get_optimizer_param_groups(backbone_lr=1e-3, residual_lr=1e-2))

    eeg, audio, labels, subjects, spk_of_slot = _make_synthetic_batch(
        bsz=6, n_t=128, with_bands=True, seed=11
    )
    spk_lbl = torch.gather(spk_of_slot, 1, labels.unsqueeze(1)).squeeze(1)

    for _ in range(2):
        opt.zero_grad()
        out = model(eeg=eeg, audio=audio, spk_of_slot=spk_of_slot)
        loss, _ = total_loss(out, labels, subjects, head=model.head, cfg=None, spk_label=spk_lbl)
        loss.backward()
        opt.step()

    assert float(model.gamma_s.abs().item()) > 0.0
    assert float(model.gamma_g.abs().item()) > 0.0

    e0_changed = any(
        not torch.allclose(v, e0_before[k])
        for k, v in model.e0_model.state_dict().items()
        if v.is_floating_point()
    )
    if mode == "frozen_backbone":
        assert not e0_changed, "frozen_backbone must not mutate e0_model weights"
    else:
        assert e0_changed, "finetune must update e0_model weights"


@pytest.mark.parametrize(
    "use_e7,use_e8,with_bands",
    [
        (True, False, True),
        (False, True, False),
        (True, True, True),
    ],
)
def test_evaluator_battery_compatibility(
    use_e7: bool, use_e8: bool, with_bands: bool
) -> None:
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

    eeg, audio, labels, subjects, spk_of_slot = _make_synthetic_batch(
        bsz=8, n_t=128, with_bands=with_bands, seed=19
    )
    sp = _Split()
    sp.eeg = eeg
    sp.audio = audio
    sp.labels = labels
    sp.subjects = subjects
    sp.spk_of_slot = spk_of_slot
    sp.att_speakers = torch.gather(spk_of_slot, 1, labels.unsqueeze(1)).squeeze(1)
    sp.trial_ids = torch.arange(8, dtype=torch.long)
    sp.n = 8

    model = E7E8ResidualAADModel(use_e7=use_e7, use_e8=use_e8, n_eeg_ch=6)
    res = Evaluator(model, sp, torch.device("cpu")).battery(n_shuffle=3, include_metrics=True)
    assert 0.0 <= float(res["accuracy"]) <= 1.0
    assert 0.0 <= float(res["null_mean"]) <= 1.0
    assert 0.0 <= float(res["zeros_accuracy"]) <= 1.0


@pytest.mark.parametrize("exp_name", ["E7", "E8", "E7_E8"])
def test_e7_e8_runner_cpu_smoke(tmp_path, monkeypatch, exp_name: str) -> None:
    import importlib.util
    from pathlib import Path

    spec = importlib.util.spec_from_file_location(
        "run_e7_e8_17", Path("scripts/17_run_e7_e8_residual.py")
    )
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(mod)

    rng = np.random.default_rng(123)
    n_trials = 8
    win_per_trial = 2
    n_win = n_trials * win_per_trial
    n_t = 128
    n_ch = 30 if "E7" in exp_name else 6
    data = {
        "eeg": rng.normal(0.0, 1.0, size=(n_win, n_t, n_ch)).astype(np.float32),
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
        "selected_channels": list(EXPECTED_6CH_CHANNELS),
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
    torch.save(AADModel(mode="eeg", n_eeg_ch=6).state_dict(), base_dir / "fold_00.pt")

    monkeypatch.setattr(mod, "build_e7_multiband_dataset", lambda **kw: data)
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
    summary = mod.run_e7_e8_experiment(args)
    assert summary["exp"] == exp_name
    assert len(summary["folds"]) == 1
    assert summary["folds"][0]["eq_brain_diff"] <= 1e-6
    assert summary["folds"][0]["eq_couple_diff"] <= 1e-6


def test_load_wave1_prefixed_ref_b_checkpoint(tmp_path) -> None:
    from src.models.wave1_aad import Wave1AADModel

    w1 = Wave1AADModel(n_eeg_ch=6)
    ckpt = tmp_path / "fold_00.pt"
    torch.save(w1.state_dict(), ckpt)

    res = E7E8ResidualAADModel(use_e7=True, use_e8=False, n_eeg_ch=6)
    res.load_base_checkpoint(ckpt)
    for k, v in w1.e0_base.state_dict().items():
        assert torch.equal(res.e0_model.state_dict()[k], v)

