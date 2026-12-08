"""Unit tests and CPU smoke tests for Wave 1 (Ref-B/C, A2, A3, A1a)."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest
import torch

from src.evaluation.maestro_evaluator import Evaluator
from src.models.maestro_classification import AADModel
from src.models.wave1_aad import (
    MultiLagCouplingHead,
    Wave1AADModel,
    audio_only_probe_multiview,
    compute_onset_envelope,
    make_multiview_candidate_bank,
)
from src.preprocessing.montage import (
    MAESTRO_32_CHANNELS,
    filter_reference_subset_eeg,
)
from src.training.wave1_losses import (
    hard_negative_ranking_loss,
    wave1_total_loss,
    within_window_contrastive_loss,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_runner_16():
    path = REPO_ROOT / "scripts" / "16_run_wave1_experiments.py"
    spec = importlib.util.spec_from_file_location("wave1_16", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_good_subset_car_and_robust_median_car_resist_single_bad_channel():
    rng = np.random.default_rng(7)
    n_samp = 500 * 6
    eeg_clean = rng.standard_normal((n_samp, 32)).astype(np.float64) * 1e-4
    eeg_bad = eeg_clean.copy()
    # Flatline CP6 (index of CP6 in MAESTRO_32_CHANNELS) -> detected as bad, excluded from good_subset_car
    idx_cp6 = MAESTRO_32_CHANNELS.index("CP6")
    eeg_bad[:, idx_cp6] = 0.0

    # Compare subset_car vs good_subset_car: good_subset_car excludes flat CP6 from reference mean
    out_good, chs, bads, ref_m = filter_reference_subset_eeg(
        eeg_bad, MAESTRO_32_CHANNELS, "temporal_6ch_fc_cp", ref_mode="good_subset_car"
    )
    assert "CP6" in bads
    assert ref_m == "good_subset_car(5/6ch)"
    assert np.all(np.isfinite(out_good))

    # Robust median CAR: inject huge common-mode pop on 1 channel (CP6 = +1.0) -> median is unaffected
    eeg_spike = eeg_clean.copy()
    eeg_spike[:, idx_cp6] += 1.0
    out_med_clean, _, _, ref_med = filter_reference_subset_eeg(
        eeg_clean, MAESTRO_32_CHANNELS, "temporal_6ch_fc_cp", ref_mode="robust_median_car"
    )
    out_med_spike, _, _, _ = filter_reference_subset_eeg(
        eeg_spike, MAESTRO_32_CHANNELS, "temporal_6ch_fc_cp", ref_mode="robust_median_car"
    )
    assert ref_med == "robust_median_car(6ch)"
    # Clean 5 channels under median ref remain highly correlated (> 0.99) despite 10,000x spike on CP6
    corr = np.corrcoef(out_med_clean[:, 0], out_med_spike[:, 0])[0, 1]
    assert corr > 0.99


def test_a2_losses_finite_and_backward():
    logits = torch.randn(8, 4, requires_grad=True)
    labels = torch.tensor([0, 1, 2, 3, 0, 1, 2, 3], dtype=torch.long)
    l_nce = within_window_contrastive_loss(logits, labels)
    l_rank = hard_negative_ranking_loss(logits, labels)
    assert torch.isfinite(l_nce) and float(l_nce) > 0
    assert torch.isfinite(l_rank) and float(l_rank) > 0
    (l_nce + l_rank).backward()
    assert logits.grad is not None and torch.all(torch.isfinite(logits.grad))


def test_a3b_multilag_and_a1a_onset_preserve_e0_parity_and_evaluator(tmp_path: Path):
    torch.manual_seed(42)
    e0 = AADModel(mode="eeg", n_eeg_ch=6)
    ckpt = tmp_path / "fold_00.pt"
    torch.save(e0.state_dict(), ckpt)
    e0.eval()

    eeg = torch.randn(4, 128, 6)
    audio1 = [torch.randn(4, 128, 1) for _ in range(4)]
    perm = torch.tensor([[0, 1, 2, 3]] * 4, dtype=torch.long)
    labels = torch.tensor([0, 1, 2, 3], dtype=torch.long)
    subj = torch.tensor([1, 1, 2, 2], dtype=torch.long)

    # A3b parity at init
    m_lag = Wave1AADModel(n_eeg_ch=6, use_multilag=True, use_onset_audio=False)
    m_lag.load_e0_checkpoint(ckpt)
    m_lag.eval()
    with torch.no_grad():
        out_e0 = e0(eeg=eeg, audio=audio1, spk_of_slot=perm)
        out_lag = m_lag(eeg=eeg, audio=audio1, spk_of_slot=perm)
    torch.testing.assert_close(out_lag["couple_logits"], out_e0["couple_logits"], atol=1e-6, rtol=1e-6)

    # A1a onset parity at beta_onset=0
    audio2 = [torch.cat([a, torch.randn_like(a)], dim=-1) for a in audio1]
    m_onset = Wave1AADModel(n_eeg_ch=6, use_multilag=False, use_onset_audio=True)
    m_onset.load_e0_checkpoint(ckpt)
    m_onset.eval()
    with torch.no_grad():
        out_on = m_onset(eeg=eeg, audio=audio2, spk_of_slot=perm)
    torch.testing.assert_close(out_on["couple_logits"], out_e0["couple_logits"], atol=1e-6, rtol=1e-6)

    # Backward + Evaluator compatibility
    m_onset.train(True)
    out_tr = m_onset(eeg=eeg, audio=audio2, spk_of_slot=perm)
    loss, parts = wave1_total_loss(out_tr, labels, subj, m_onset.head, spk_label=labels, lambda_nce=0.3, lambda_rank=0.3)
    assert "within_nce" in parts and "hard_rank" in parts
    loss.backward()
    assert m_onset.audio_encoder.beta_onset.grad is not None

    ev = Evaluator(m_onset, [(eeg, None, None, None, audio2, labels, perm, labels, subj)], torch.device("cpu"))
    res = ev.battery(n_shuffle=3, include_metrics=True)
    assert "accuracy" in res


def test_onset_and_multiview_probe_gate():
    rng = np.random.default_rng(5)
    A = rng.standard_normal((25, 4, 320)).astype(np.float32)
    onset = compute_onset_envelope(A)
    assert onset.shape == A.shape
    mv_bank = make_multiview_candidate_bank({}, {"construction": "qmatch", "A": A, "pos": rng.integers(0, 4, 25)})
    assert mv_bank["A"].shape == (25, 4, 320, 2)
    probe = audio_only_probe_multiview(mv_bank, groups=np.arange(25))
    assert "accuracy" in probe and probe["n_views"] == 2


@pytest.mark.parametrize("exp_id", ["A2d", "A3b", "A1a"])
def test_wave1_runner_cpu_smoke(tmp_path: Path, monkeypatch, exp_id: str):
    runner = _load_runner_16()
    rng = np.random.default_rng(21)
    n_trials, win_per_trial, t_samp = 6, 4, 320
    n_win = n_trials * win_per_trial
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
        "construction": "qmatch",
        "A": rng.standard_normal((n_win, 4, t_samp)).astype(np.float32),
        "pos": att_idxs.astype(np.int64),
    }

    e0_dir = tmp_path / "e0_dir"
    e0_dir.mkdir()
    torch.save(AADModel(mode="eeg", n_eeg_ch=6).state_dict(), e0_dir / "fold_00.pt")

    monkeypatch.setattr(runner, "build_eeg_subset_dataset", lambda **kwargs: fake_data)
    monkeypatch.setattr(runner, "make_candidate_bank", lambda *args, **kwargs: fake_bank)
    monkeypatch.setattr(runner, "audio_only_probe", lambda *args, **kwargs: {"accuracy": 0.25})
    monkeypatch.setattr(runner, "audio_only_probe_multiview", lambda *args, **kwargs: {"accuracy": 0.25, "passed_shortcut_gate": True})
    monkeypatch.setattr(
        runner,
        "load_within_splits",
        lambda repo_id, cache_dir: [{"fold": 0, "setting": "within", "train_trials": ["T00", "T01"], "test_trials": ["T02"]}],
    )

    summary = runner.run_wave1_experiment(
        exp_id=exp_id,
        split_setting="within",
        window_sec=5.0,
        hop_sec=2.5,
        epochs=1,
        batch_size=4,
        e0_dir=e0_dir,
        cache_dir=str(tmp_path),
        output_dir=tmp_path / "out",
    )
    assert summary["exp_id"] == exp_id
    assert len(list((tmp_path / "out").glob("*/wave1_summary.json"))) == 1
    assert len(list((tmp_path / "out").glob("*/fold_metrics.csv"))) == 1


def test_wave1_ref_mode_lr_override_and_ref_b_checkpoint_loading(tmp_path, monkeypatch) -> None:
    import importlib.util
    from pathlib import Path
    from src.models.wave1_aad import Wave1AADModel

    spec = importlib.util.spec_from_file_location(
        "run_wave1_16_override", Path("scripts/16_run_wave1_experiments.py")
    )
    runner = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(runner)

    # Original WAVE1_EXPS defaults must remain preserved
    for eid in ("A2b", "A2c", "A2d"):
        assert runner.WAVE1_EXPS[eid]["ref_mode"] == "subset_car"

    rng = np.random.default_rng(7)
    n_win, t_samp = 24, 320
    tids = ["T00", "T01", "T02", "T00", "T01", "T02"]
    att_idxs = np.repeat(np.array([0, 1, 2, 0, 1, 2], dtype=np.int64), 4)
    fake_data = {
        "eeg": rng.standard_normal((n_win, t_samp, 6)).astype(np.float32),
        "audio": [rng.standard_normal((n_win, t_samp, 1)).astype(np.float32) for _ in range(4)],
        "att_idxs": att_idxs,
        "trial_ids": np.repeat(np.arange(6, dtype=np.int64), 4),
        "trial_meta_ids": np.arange(6, dtype=np.int64),
        "trial_meta_att_idx": np.array([0, 1, 2, 0, 1, 2], dtype=np.int64),
        "trial_meta_subject": np.array([3, 3, 3, 4, 4, 4], dtype=np.int64),
        "trial_meta_tid": np.array(tids, dtype=object),
    }
    fake_bank = {
        "construction": "qmatch",
        "A": rng.standard_normal((n_win, 4, t_samp)).astype(np.float32),
        "pos": att_idxs.astype(np.int64),
    }

    # Save a Wave1AADModel checkpoint (e0_base.* prefixed, like Ref-B)
    ref_b_dir = tmp_path / "ref_b_dir"
    ref_b_dir.mkdir()
    torch.save(Wave1AADModel(n_eeg_ch=6).state_dict(), ref_b_dir / "fold_00.pt")

    seen_ref_modes = []

    def _fake_build(**kwargs):
        seen_ref_modes.append(kwargs.get("ref_mode"))
        return fake_data

    monkeypatch.setattr(runner, "build_eeg_subset_dataset", _fake_build)
    monkeypatch.setattr(runner, "make_candidate_bank", lambda *args, **kwargs: fake_bank)
    monkeypatch.setattr(runner, "audio_only_probe", lambda *args, **kwargs: {"accuracy": 0.25})
    monkeypatch.setattr(
        runner,
        "load_within_splits",
        lambda repo_id, cache_dir: [{"fold": 0, "setting": "within", "train_trials": ["T00", "T01"], "test_trials": ["T02"]}],
    )

    summary = runner.run_wave1_experiment(
        exp_id="A2d",
        split_setting="within",
        window_sec=5.0,
        hop_sec=2.5,
        epochs=1,
        batch_size=4,
        lr=1e-4,
        e0_dir=ref_b_dir,
        ref_mode="good_subset_car",
        cache_dir=str(tmp_path),
        output_dir=tmp_path / "out",
    )
    assert seen_ref_modes == ["good_subset_car"]
    assert summary["exp_config"]["effective_ref_mode"] == "good_subset_car"
    assert summary["folds"]["0"]["loaded_checkpoint"] == str(ref_b_dir / "fold_00.pt")
    assert "within_nce" in summary["folds"]["0"]["loss_parts"]
    assert "hard_rank" in summary["folds"]["0"]["loss_parts"]
