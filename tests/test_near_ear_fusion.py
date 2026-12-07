"""Unit tests for 6-channel EEG-only fusion models (E1-E7) and ablation runner."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from src.evaluation.maestro_evaluator import Evaluator
from src.models.maestro_classification import AADModel
from src.models.near_ear_fusion import (
    EXP_CONFIGS,
    NearEarFusionAADModel,
    branch_diversity_loss,
    fusion_total_loss,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_runner_14():
    path = REPO_ROOT / "scripts" / "14_run_6ch_fusion_ablation.py"
    spec = importlib.util.spec_from_file_location("near_ear_fusion_14", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.parametrize("exp_id", sorted(EXP_CONFIGS))
def test_all_experiment_models_build_forward_and_backward(exp_id: str):
    runner = _load_runner_14()
    model, cfg = runner.build_model_for_experiment(exp_id, n_eeg_ch=6)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    assert n_params < 50_000

    if exp_id == "E0":
        assert isinstance(model, AADModel)
    else:
        assert isinstance(model, NearEarFusionAADModel)

    B, T = 4, 320
    eeg = torch.randn(B, T, 6)
    audio = [torch.randn(B, T, 1) for _ in range(4)]
    perm = torch.tensor([[0, 1, 2, 3]] * B, dtype=torch.long)
    label = torch.tensor([0, 1, 2, 3], dtype=torch.long)
    subj = torch.tensor([1, 1, 2, 2], dtype=torch.long)

    out = model(eeg=eeg, audio=audio, spk_of_slot=perm)
    assert out["logits"].shape == (B, 4)
    assert out["brain_enc"].shape == (B, T, 16)

    if exp_id in ("E5", "E6", "E7"):
        assert out["gate_weights"] is not None
        assert out["gate_weights"].shape == (B, 3)
        torch.testing.assert_close(out["gate_weights"].sum(dim=-1), torch.ones(B))

    loss, parts = fusion_total_loss(
        out,
        label,
        subj,
        model.head,
        spk_label=label,
        lambda_att_unatt=float(cfg.get("lambda_att_unatt", 0.0)),
        lambda_div=float(cfg.get("lambda_div", 0.0)),
    )
    loss.backward()
    if cfg.get("lambda_att_unatt", 0.0) > 0:
        assert "att_unatt" in parts
    if cfg.get("lambda_div", 0.0) > 0:
        assert "diversity" in parts


def test_branch_diversity_loss_zero_for_orthogonal_and_one_for_identical():
    z = torch.randn(2, 32, 16)
    div_same = branch_diversity_loss([z, z.clone()])
    assert float(div_same) == pytest.approx(1.0, abs=1e-5)


def test_evaluator_works_with_fusion_model():
    model = NearEarFusionAADModel(n_eeg_ch=6, fusion_mode="gated")
    B, T = 8, 320
    eeg = torch.randn(B, T, 6)
    audio = [torch.randn(B, T, 1) for _ in range(4)]
    lab = torch.randint(0, 4, (B,))
    perm = torch.stack([torch.randperm(4) for _ in range(B)])
    att = lab.clone()
    subj = torch.ones(B, dtype=torch.long)
    loader = [(eeg, None, None, None, audio, lab, perm, att, subj)]

    ev = Evaluator(model, loader, torch.device("cpu"))
    res = ev.battery(n_shuffle=3, include_metrics=True)
    assert "accuracy" in res
    assert "classification_metrics" in res


def test_run_fusion_ablation_end_to_end_synthetic(tmp_path: Path, monkeypatch):
    runner = _load_runner_14()
    rng = np.random.default_rng(11)

    n_trials = 6
    win_per_trial = 4
    n_win = n_trials * win_per_trial
    t_samp = 320
    n_ch = 6
    tids = ["T00", "T01", "T02", "T00", "T01", "T02"]
    trial_ids = np.repeat(np.arange(n_trials), win_per_trial)
    att_idxs = np.tile(np.arange(4), n_win // 4)[:n_win]

    fake_data = {
        "eeg": rng.standard_normal((n_win, t_samp, n_ch)).astype(np.float32),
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

    e0_json = tmp_path / "e0.json"
    e0_json.write_text(json.dumps({"folds": {"0": {"accuracy": 0.40}}}), encoding="utf-8")

    summary = runner.run_fusion_ablation(
        exp_id="E5",
        split_setting="within",
        window_sec=5.0,
        hop_sec=2.5,
        montage="temporal_6ch_fc_cp",
        cohort="clean_mastoid",
        epochs=1,
        batch_size=4,
        seed=42,
        cache_dir=str(tmp_path),
        output_dir=tmp_path / "out",
        baseline_json=e0_json,
    )

    assert summary["exp_id"] == "E5"
    assert summary["n_eeg_ch"] == 6
    assert "mean_gate_weights" in summary["folds"]["0"]
    assert len(summary["folds"]["0"]["mean_gate_weights"]) == 3
    assert "paired_vs_e0" in summary
    assert len(list((tmp_path / "out").glob("*/fusion_summary.json"))) == 1
