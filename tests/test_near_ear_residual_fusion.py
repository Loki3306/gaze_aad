"""Unit tests and CPU smoke test for E6 backbone-preserving residual fusion."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
import torch.nn as nn

from src.models.maestro_classification import AADModel
from src.models.maestro_losses import total_loss
from src.models.near_ear_residual_fusion import (
    E6_EXP_CONFIGS,
    EXPECTED_6CH_CHANNELS,
    NearEarResidualFusionAADModel,
    validate_bilateral_channel_order,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_runner_15():
    path = REPO_ROOT / "scripts" / "15_run_near_ear_residual_fusion.py"
    spec = importlib.util.spec_from_file_location("near_ear_residual_15", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _synthetic_batch(B: int = 4, T: int = 128, C: int = 6):
    torch.manual_seed(0)
    eeg = torch.randn(B, T, C)
    audio = [torch.randn(B, T, 1) for _ in range(4)]
    perm = torch.tensor([[0, 1, 2, 3]] * B, dtype=torch.long)
    label = torch.tensor([0, 1, 2, 3][:B], dtype=torch.long)
    subj = torch.tensor([1, 1, 2, 2][:B], dtype=torch.long)
    return eeg, audio, perm, label, subj


@pytest.mark.parametrize("exp_id", sorted(E6_EXP_CONFIGS))
def test_e6_with_zero_gamma_reproduces_pretrained_e0_outputs(tmp_path: Path, exp_id: str):
    torch.manual_seed(42)
    e0 = AADModel(mode="eeg", n_eeg_ch=6)
    # Give E0 non-default weights via a synthetic step or random init, save checkpoint
    ckpt = tmp_path / "fold_00.pt"
    torch.save(e0.state_dict(), ckpt)

    cfg = E6_EXP_CONFIGS[exp_id]
    e6 = NearEarResidualFusionAADModel(
        n_eeg_ch=6,
        channel_names=EXPECTED_6CH_CHANNELS,
        use_bilateral=cfg["use_bilateral"],
        use_spectral=cfg["use_spectral"],
        backbone_mode="frozen_backbone",
    )
    e6.load_e0_checkpoint(ckpt)
    e0.eval()
    e6.eval()

    eeg, audio, perm, _, _ = _synthetic_batch()
    with torch.no_grad():
        out_e0 = e0(eeg=eeg, audio=audio, spk_of_slot=perm)
        out_e6 = e6(eeg=eeg, audio=audio, spk_of_slot=perm)

    torch.testing.assert_close(out_e6["brain_enc"], out_e0["brain_enc"], atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(out_e6["couple_logits"], out_e0["couple_logits"], atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(out_e6["logits"], out_e0["logits"], atol=1e-6, rtol=1e-6)


def test_gamma_and_residual_branch_gradients_flow_in_two_steps():
    e6 = NearEarResidualFusionAADModel(
        n_eeg_ch=6,
        use_bilateral=True,
        use_spectral=True,
        backbone_mode="frozen_backbone",
    )
    opt = torch.optim.AdamW(e6.get_optimizer_param_groups(lr=1e-2))
    eeg, audio, perm, label, subj = _synthetic_batch()

    # Step 1: gamma=0 -> gamma_b & gamma_s receive non-zero gradients and step away from 0
    e6.train(True)
    out1 = e6(eeg=eeg, audio=audio, spk_of_slot=perm)
    loss1, _ = total_loss(out1, label, subj, e6.head, spk_label=label)
    opt.zero_grad()
    loss1.backward()
    assert e6.gamma_b.grad is not None and float(e6.gamma_b.grad.abs()) > 0.0
    assert e6.gamma_s.grad is not None and float(e6.gamma_s.grad.abs()) > 0.0
    opt.step()

    assert float(e6.gamma_b.abs()) > 0.0
    assert float(e6.gamma_s.abs()) > 0.0

    # Step 2: gamma != 0 -> residual branch parameters now receive non-zero gradients
    out2 = e6(eeg=eeg, audio=audio, spk_of_slot=perm)
    loss2, _ = total_loss(out2, label, subj, e6.head, spk_label=label)
    opt.zero_grad()
    loss2.backward()
    b_grad_sq = sum(float(p.grad.pow(2).sum()) for p in e6.bilateral_branch.parameters() if p.grad is not None)
    s_grad_sq = sum(float(p.grad.pow(2).sum()) for p in e6.spectral_branch.parameters() if p.grad is not None)
    assert b_grad_sq > 0.0
    assert s_grad_sq > 0.0


def test_frozen_vs_finetune_backbone_updates():
    eeg, audio, perm, label, subj = _synthetic_batch()

    # Frozen mode: E0 params must remain identical
    e6_frozen = NearEarResidualFusionAADModel(n_eeg_ch=6, use_bilateral=True, use_spectral=True, backbone_mode="frozen_backbone")
    e0_before = {k: v.clone() for k, v in e6_frozen.e0_model.state_dict().items()}
    opt_f = torch.optim.AdamW(e6_frozen.get_optimizer_param_groups(lr=1e-2))
    for _ in range(2):
        out = e6_frozen(eeg=eeg, audio=audio, spk_of_slot=perm)
        loss, _ = total_loss(out, label, subj, e6_frozen.head, spk_label=label)
        opt_f.zero_grad()
        loss.backward()
        opt_f.step()
    for k, v in e6_frozen.e0_model.state_dict().items():
        torch.testing.assert_close(v, e0_before[k], atol=0.0, rtol=0.0)

    # Finetune mode: E0 params must update with differential LR
    e6_ft = NearEarResidualFusionAADModel(n_eeg_ch=6, use_bilateral=True, use_spectral=True, backbone_mode="finetune")
    groups = e6_ft.get_optimizer_param_groups(lr=1e-2, backbone_lr_scale=0.1)
    assert len(groups) == 2
    assert groups[0]["lr"] == pytest.approx(1e-2)
    assert groups[1]["lr"] == pytest.approx(1e-3)

    e0_before_ft = {k: v.clone() for k, v in e6_ft.e0_model.state_dict().items()}
    opt_ft = torch.optim.AdamW(groups)
    out_ft = e6_ft(eeg=eeg, audio=audio, spk_of_slot=perm)
    loss_ft, _ = total_loss(out_ft, label, subj, e6_ft.head, spk_label=label)
    opt_ft.zero_grad()
    loss_ft.backward()
    opt_ft.step()
    changed = any(not torch.equal(v, e0_before_ft[k]) for k, v in e6_ft.e0_model.state_dict().items())
    assert changed


def test_channel_order_validated_and_no_final_dropout():
    validate_bilateral_channel_order(EXPECTED_6CH_CHANNELS)
    with pytest.raises(ValueError, match="Channel order mismatch"):
        NearEarResidualFusionAADModel(
            n_eeg_ch=6,
            channel_names=("FC5", "FC6", "T7", "T8", "CP5", "CP6"),
            use_bilateral=True,
        )

    e6 = NearEarResidualFusionAADModel(n_eeg_ch=6, use_bilateral=True, use_spectral=True)
    assert isinstance(e6.bilateral_branch.net[-1], nn.Conv1d)
    assert isinstance(e6.spectral_branch.net[-1], nn.Conv1d)


def test_e6_runner_cpu_smoke_end_to_end(tmp_path: Path, monkeypatch):
    runner = _load_runner_15()
    rng = np.random.default_rng(19)

    n_trials = 6
    win_per_trial = 4
    n_win = n_trials * win_per_trial
    t_samp = 320
    tids = ["T00", "T01", "T02", "T00", "T01", "T02"]
    trial_ids = np.repeat(np.arange(n_trials), win_per_trial)
    att_idxs = np.tile(np.arange(4), n_win // 4)[:n_win]

    fake_data = {
        "eeg": rng.standard_normal((n_win, t_samp, 6)).astype(np.float32),
        "video": None,
        "gaze": None,
        "imu": None,
        "audio": [rng.standard_normal((n_win, t_samp, 1)).astype(np.float32) for _ in range(4)],
        "att_idxs": att_idxs.astype(np.int64),
        "trial_ids": trial_ids.astype(np.int64),
        "trial_meta_ids": np.arange(n_trials, dtype=np.int64),
        "trial_meta_att_idx": np.array([att_idxs[i * win_per_trial] for i in range(n_trials)], dtype=np.int64),
        "trial_meta_subject": np.array([3, 3, 3, 4, 4, 4], dtype=np.int64),
        "trial_meta_tid": np.array(tids, dtype=object),
    }
    fake_bank = {
        "A": rng.standard_normal((n_win, 4, t_samp)).astype(np.float32),
        "pos": att_idxs.astype(np.int64),
    }
    bad_df = pd.DataFrame([{"subject_id": "S03", "bad_channels": ""}, {"subject_id": "S04", "bad_channels": ""}])

    e0_dir = tmp_path / "e0_run"
    e0_dir.mkdir()
    e0_model = AADModel(mode="eeg", n_eeg_ch=6)
    torch.save(e0_model.state_dict(), e0_dir / "fold_00.pt")
    (e0_dir / "fusion_summary.json").write_text(json.dumps({"folds": {"0": {"accuracy": 0.45}}}), encoding="utf-8")

    monkeypatch.setattr(runner, "load_metadata_bundle", lambda repo_id, cache_dir: {"bad_channels": bad_df})
    monkeypatch.setattr(runner, "build_eeg_subset_dataset", lambda **kwargs: fake_data)
    monkeypatch.setattr(runner, "make_candidate_bank", lambda *args, **kwargs: fake_bank)
    monkeypatch.setattr(runner, "audio_only_probe", lambda *args, **kwargs: {"accuracy": 0.25})
    monkeypatch.setattr(
        runner,
        "load_within_splits",
        lambda repo_id, cache_dir: [
            {"fold": 0, "setting": "within", "train_trials": ["T00", "T01"], "test_trials": ["T02"]}
        ],
    )

    summary = runner.run_residual_fusion(
        exp_id="E6c",
        e0_dir=e0_dir,
        split_setting="within",
        window_sec=5.0,
        hop_sec=2.5,
        montage="temporal_6ch_fc_cp",
        cohort="clean_mastoid",
        backbone_mode="frozen_backbone",
        epochs=2,
        batch_size=4,
        seed=42,
        cache_dir=str(tmp_path),
        output_dir=tmp_path / "out",
    )

    f0 = summary["folds"]["0"]
    assert f0["init_emb_max_diff"] <= 1e-6
    assert f0["init_logit_max_diff"] <= 1e-6
    assert len(f0["history"]) == 2
    assert "gamma_b" in f0["history"][0] and "bilateral_grad_norm" in f0["history"][0]
    assert set(f0["per_subject_accuracy"].keys()) == {"S03", "S04"}
    assert "paired_vs_e0" in summary
    assert len(list((tmp_path / "out").glob("*/e6_summary.json"))) == 1
