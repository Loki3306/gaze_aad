"""Tests for resumable, AMP-accelerated 6-modality x 3-regime benchmark (`scripts/81`)."""

from __future__ import annotations

import importlib
import json
from pathlib import Path

import numpy as np
import torch


def test_modality_masks_preserve_other_modalities_and_skip_branches() -> None:
    s81 = importlib.import_module("scripts.81_full_6mod_loto_loso_dd_benchmark")
    from src.models.dynamic_candidate_aad import DynamicCandidateAADNet

    torch.manual_seed(3)
    sel = DynamicCandidateAADNet(rel_dim=14, use_imu_encoder=True, use_rel_tcn=True, rel_seq_ch=9).eval()
    ea = torch.randn(2, 4)
    rel = torch.rand(2, 4, 14) + 0.1  # all confidences > 0
    rseq = torch.randn(2, 4, 9, 160)
    islow = torch.randn(2, 640, 8)
    ifast = torch.randn(2, 640, 10)
    himu = torch.ones(2, dtype=torch.bool)

    # Disabling IMU must keep gaze_conf (11), doa_conf (12), and gaze_speed seq (8) intact!
    _, rel_no_imu, rseq_no_imu, is_no_imu, if_no_imu, hi_no_imu = s81._apply_modality_masks(
        ea, rel, rseq, islow, ifast, himu, use_eeg=True, use_imu=False, use_gaze=True
    )
    assert float(rel_no_imu[..., 11].min()) > 0.0
    assert float(rel_no_imu[..., 12].min()) > 0.0
    assert float(rel_no_imu[..., 13].abs().max()) == 0.0
    assert not torch.allclose(rseq_no_imu[:, :, 8, :], torch.zeros_like(rseq_no_imu[:, :, 8, :]))
    assert float(rseq_no_imu[:, :, [6, 7], :].abs().max()) == 0.0
    assert is_no_imu is None and if_no_imu is None and hi_no_imu is None

    # Disabling Gaze must keep imu_conf (13) & doa_conf (12) intact and skip rel_tcn!
    _, rel_no_gaze, rseq_no_gaze, _, _, _ = s81._apply_modality_masks(
        ea, rel, rseq, islow, ifast, himu, use_eeg=True, use_imu=True, use_gaze=False
    )
    assert float(rel_no_gaze[..., 12].min()) > 0.0
    assert float(rel_no_gaze[..., 13].min()) > 0.0
    assert float(rel_no_gaze[..., 11].abs().max()) == 0.0
    assert rseq_no_gaze is None

    # Verify branch-skipping output matches exact zeroed-input output
    with torch.no_grad():
        out_skip = sel(ea_logits=ea, rel_feats=rel_no_imu, imu_slow=None, imu_fast=None, has_imu=None, rel_seq=rseq_no_imu)
        out_zero = sel(
            ea_logits=ea,
            rel_feats=rel_no_imu,
            imu_slow=torch.zeros_like(islow),
            imu_fast=torch.zeros_like(ifast),
            has_imu=torch.zeros_like(himu),
            rel_seq=rseq_no_imu,
        )
    assert torch.allclose(out_skip["probs"], out_zero["probs"], atol=1e-6)


def test_full_6mod_matrix_checkpoint_resume_and_strict_rt_load(tmp_path: Path) -> None:
    s81 = importlib.import_module("scripts.81_full_6mod_loto_loso_dd_benchmark")
    s67 = importlib.import_module("scripts.67_dynamic_aad_raw_realtime_e2e")
    s71 = importlib.import_module("scripts.71_realtime_neural_aad_e2e")
    from src.deployment.neural_separator import CausalNeuralSeparatorConfig, CausalOverlapNeuralSeparator
    from src.models.ref_c_aad import RefCAADModel

    # 1. Run synthetic offline matrix (writes selectors/ checkpoints)
    rc = s81.main(["--synthetic-smoke", "--out-dir", str(tmp_path)])
    assert rc == 0
    assert (tmp_path / "selectors" / "LOTO" / "eeg+imu+gaze" / "unit_0.pt").exists()

    # 2. Resume must succeed immediately from saved checkpoints
    rc2 = s81.main(["--synthetic-smoke", "--resume", "--out-dir", str(tmp_path)])
    assert rc2 == 0
    rep = json.loads((tmp_path / "full_6mod_summary.json").read_text(encoding="utf-8"))
    assert set(rep.keys()) == {"LOTO", "LOSO", "DD-LOSO"}

    # 3. Strict reconstruction of saved 14/9 selector into real-time script 71 pipeline
    sd = torch.load(str(tmp_path / "selectors" / "LOTO" / "eeg+imu+gaze" / "unit_0.pt"), map_location="cpu", weights_only=True)
    sel_rt = s81.build_selector_from_state_dict(sd)
    ref = RefCAADModel(n_eeg_ch=6, n_segments=1, audio_n_bands=8, direction="centred").eval()
    td = s67._make_synthetic_raw_trial(duration_sec=13.0, target_idx=0, seed=5)
    td_2, azs = s81.prepare_2spk_real_az_trial(td, "eeg+imu+gaze")
    sep = CausalOverlapNeuralSeparator(
        lambda x: np.stack([0.65 * x, 0.35 * x], axis=0),
        CausalNeuralSeparatorConfig(n_sources=2, input_sr_hz=16000, model_sr_hz=16000, context_sec=0.8, step_sec=0.20),
    )
    res = s71.run_realtime_neural_aad_e2e(
        ref_model=ref, selector=sel_rt, separator=sep, trial_data=td_2,
        out_dir=tmp_path / "rt_strict_check", n_sources=2, azimuths_deg=azs, save_wav=False,
    )
    assert np.isfinite(res["seg_si_sdr_gain_active_db"])
