"""End-to-end V3 runtime integration tests (`CausalConformerAADNet` + `V3RichLatentUnifiedNet` + `CausalSubjectCalibrator`)."""

from __future__ import annotations

import json
import math
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
import torch

from src.deployment.attention_switch_sim import build_spliced_switch_trial
from src.deployment.fast_cpu_inference import (
    FastCPUConformerWrapper,
    FastCPUV3UnifiedWrapper,
    compile_fast_cpu_conformer,
    compile_fast_cpu_v3_unified,
)
from src.deployment.maestro_live_runner import (
    MaestroDiscoveredPaths,
    MaestroLiveRunner,
    auto_discover_maestro_paths,
)
from src.deployment.raw_realtime_pipeline import RawDynamicAADPipeline
from src.deployment.stage3_6_streaming_runtime import (
    DynamicAADRuntimeConfig,
    DynamicAADStreamingRuntime,
)
from src.deployment.subject_calibration import CausalSubjectCalibrator
from src.deployment.v2_ensemble_loader import (
    ConformerEnsemble,
    V3UnifiedEnsemble,
    auto_discover_v2_paths,
    auto_discover_v3_paths,
)
from src.models.causal_conformer_aad import CausalConformerAADNet
from src.models.causal_switch_gru import CausalSwitchGRUHead
from src.models.cross_modal_dynamic_aad import CrossModalDynamicAADNet
from src.models.dynamic_candidate_aad import DynamicCandidateAADNet
from src.models.gammatone_onset_aad import GammatoneOnsetAADNet
from src.models.ref_c_aad import RefCAADModel
from src.models.v3_unified_multimodal import V3_HOP_FEATURE_DIM, V3RichLatentUnifiedNet


def _make_synthetic_maestro_trial(
    duration_sec: float = 3.0,
    seed: int = 7,
    target_idx: int = 0,
    gaze_az_deg: float = -67.5,
) -> dict[str, object]:
    """Build a synthetic raw MAESTRO-shaped trial dict (500Hz EEG, 120Hz IMU, 50Hz Gaze, 16kHz audio)."""
    rng = np.random.default_rng(seed)

    n_eeg = int(round(duration_sec * 500))
    t_eeg = np.arange(n_eeg, dtype=np.float32) / 500.0
    eeg_500 = np.stack(
        [
            8.0 * np.sin(2.0 * np.pi * (4.0 + 0.5 * ch) * t_eeg) + rng.normal(0.0, 1.0, n_eeg).astype(np.float32)
            for ch in range(6)
        ],
        axis=1,
    ).astype(np.float32)

    imu_t = np.arange(0.0, duration_sec, 1.0 / 120.0, dtype=np.float64)
    n_imu = len(imu_t)
    imu_acc = np.tile(np.array([[0.0, 0.0, 9.81]], dtype=np.float32), (n_imu, 1))
    imu_acc += rng.normal(0.0, 0.02, (n_imu, 3)).astype(np.float32)
    imu_gyro = np.zeros((n_imu, 3), dtype=np.float32)
    imu_gyro[:, 2] = (5.0 * np.sin(2.0 * np.pi * 0.4 * imu_t)).astype(np.float32)

    gaze_t = np.arange(0.0, duration_sec, 1.0 / 50.0, dtype=np.float64)
    n_gaze = len(gaze_t)
    az_rad = math.radians(gaze_az_deg)
    gaze_vec = np.array([math.sin(az_rad), 0.0, math.cos(az_rad)], dtype=np.float32)
    gaze_xyz = np.tile(gaze_vec[None, :], (n_gaze, 1))
    gaze_valid = np.ones(n_gaze, dtype=bool)
    gaze_pupil_lr = np.full((n_gaze, 2), 3.5, dtype=np.float32)

    n_aud = int(round(duration_sec * 16000))
    t_aud = np.arange(n_aud, dtype=np.float32) / 16000.0
    aud_4 = np.zeros((4, n_aud), dtype=np.float32)
    for ch in range(4):
        env = 0.5 * (1.0 + np.sin(2.0 * np.pi * (3.5 + 0.7 * ch) * t_aud))
        carrier = np.sin(2.0 * np.pi * (180.0 + 70.0 * ch) * t_aud) + 0.4 * rng.normal(0.0, 1.0, n_aud).astype(
            np.float32
        )
        aud_4[ch] = (0.1 * env * carrier).astype(np.float32)

    return {
        "eeg_500hz": eeg_500,
        "gaze_t": gaze_t,
        "gaze_xyz": gaze_xyz,
        "gaze_valid": gaze_valid,
        "gaze_pupil_lr": gaze_pupil_lr,
        "imu_t": imu_t,
        "imu_acc": imu_acc,
        "imu_gyro": imu_gyro,
        "aud_16khz": aud_4,
        "target_idx": int(target_idx),
    }


@pytest.mark.parametrize("n_cand", [2, 4])
def test_fast_cpu_conformer_parity_and_candidates(n_cand: int) -> None:
    torch.manual_seed(42)
    models = [CausalConformerAADNet().eval() for _ in range(2)]
    eager = ConformerEnsemble(models)
    fast = compile_fast_cpu_conformer(models)
    assert isinstance(fast, FastCPUConformerWrapper)
    assert fast.is_traced
    assert fast.parity_max_diff < 1e-3

    eeg = torch.randn(1, 640, 6)
    audio_list = [torch.randn(1, 640, 8) for _ in range(n_cand)]
    aud_bkmt = torch.stack(audio_list, dim=1).permute(0, 1, 3, 2).contiguous()

    with torch.no_grad():
        e_coup = eager.forward_candidate_coupling(eeg, audio_list)
        f_coup = fast.forward_candidate_coupling(eeg, audio_list)
        f_fwd = fast(eeg, aud_bkmt)
        assert (f_coup - e_coup).abs().max().item() < 1e-3
        assert (f_fwd - e_coup).abs().max().item() < 1e-3

        e_sf, e_smh = eager.forward_multihorizon_coupling(eeg, audio_list, horizons_64hz=(128, 320, 640))
        f_sf, f_smh = fast.forward_multihorizon_coupling(eeg, audio_list, horizons_64hz=(128, 320, 640))
        assert f_sf.shape == (1, n_cand)
        assert f_smh.shape == (1, n_cand, 3)
        assert (f_sf - e_sf).abs().max().item() < 1e-3
        assert (f_smh - e_smh).abs().max().item() < 1e-3

        # Graceful eager fallback parity
        fast.disable_jit()
        assert not fast.is_traced
        fb_sf, fb_smh = fast.forward_multihorizon_coupling(eeg, audio_list, horizons_64hz=(128, 320, 640))
        assert (fb_sf - e_sf).abs().max().item() < 1e-6
        assert (fb_smh - e_smh).abs().max().item() < 1e-6


@pytest.mark.parametrize("n_cand", [2, 4])
@pytest.mark.parametrize("use_cand_mask", [False, True])
def test_fast_cpu_v3_unified_parity_and_candidates(n_cand: int, use_cand_mask: bool) -> None:
    torch.manual_seed(99)
    models = [V3RichLatentUnifiedNet().eval() for _ in range(2)]
    eager = V3UnifiedEnsemble(models)
    fast = compile_fast_cpu_v3_unified(models)
    assert isinstance(fast, FastCPUV3UnifiedWrapper)
    assert fast.is_traced
    assert fast.parity_max_diff < 1e-3

    cm = torch.ones(1, n_cand, dtype=torch.bool) if use_cand_mask else None
    if cm is not None and n_cand == 4:
        cm[:, -1] = False

    h_e = None
    h_f = None
    x_seq = []
    with torch.no_grad():
        for _ in range(4):
            x = torch.randn(1, n_cand, V3_HOP_FEATURE_DIM)
            x_seq.append(x)
            out_e, h_e = eager.step(x, h_prev=h_e, cand_mask=cm)
            out_f, h_f = fast.step(x, h_prev=h_f, cand_mask=cm)
            assert (out_f["logits"] - out_e["logits"]).abs().max().item() < 1e-3
            assert (out_f["probs"] - out_e["probs"]).abs().max().item() < 1e-3
            assert (out_f["switch_prob"] - out_e["switch_prob"]).abs().max().item() < 1e-3
            assert (h_f - h_e).abs().max().item() < 1e-3

        x_bktd = torch.stack(x_seq, dim=1)
        seq_e = eager.forward_sequence(x_bktd, cand_mask=cm)
        seq_f = fast.forward_sequence(x_bktd, cand_mask=cm)
        assert (seq_f["logits"] - seq_e["logits"]).abs().max().item() < 1e-5

        fast.disable_jit()
        assert not fast.is_traced
        out_fb, _ = fast.step(x_seq[0], h_prev=None, cand_mask=cm)
        out_e0, _ = eager.step(x_seq[0], h_prev=None, cand_mask=cm)
        assert (out_fb["logits"] - out_e0["logits"]).abs().max().item() < 1e-6


def test_auto_discovery_v2_preserved_when_v3_empty_and_discovers_v3_when_present(tmp_path: Path) -> None:
    m_root = tmp_path / "models"
    v2_go = m_root / "v2" / "gammatone_onset"
    v2_cm = m_root / "v2" / "crossmodal"
    v2_gru = m_root / "v2" / "switch_gru"
    v3_dir = m_root / "v3"
    for d in (v2_go, v2_cm, v2_gru, v3_dir):
        d.mkdir(parents=True)

    torch.save(GammatoneOnsetAADNet().state_dict(), v2_go / "gammatone_onset_s42_fold00.pt")
    torch.save(
        CrossModalDynamicAADNet(rel_dim=14, rel_seq_ch=11, imu_rel_seq_ch=8, use_switch_head=True).state_dict(),
        v2_cm / "crossmodal_mh_s42_fold0.pt",
    )
    torch.save(CausalSwitchGRUHead().state_dict(), v2_gru / "gru_unified_s42_fold0.pt")

    # 1. With empty v3/, 3-tuple V2 discovery and Maestro discovery resolve V2 cleanly
    go_d, cm_d, gru_d = auto_discover_v2_paths(models_root=m_root)
    assert go_d == v2_go
    assert cm_d == v2_cm
    assert gru_d == v2_gru

    go5, cm5, gru5, conf5, v3u5 = auto_discover_v2_paths(models_root=m_root, include_v3=True)
    assert (go5, cm5, gru5) == (v2_go, v2_cm, v2_gru)
    assert conf5 is None and v3u5 is None

    maestro_empty_v3 = auto_discover_maestro_paths(models_root=m_root)
    assert maestro_empty_v3.go_ckpt_dir == v2_go
    assert maestro_empty_v3.cm_ckpt_dir == v2_cm
    assert maestro_empty_v3.gru_ckpt_dir == v2_gru
    assert maestro_empty_v3.conformer_ckpt_dir is None
    assert maestro_empty_v3.v3_unified_ckpt_dir is None

    # 2. Populate v3/ and verify both V3 discovery and 3-tuple V2 backwards compatibility
    torch.save(CausalConformerAADNet().state_dict(), v3_dir / "conformer_s42_fold00.pt")
    torch.save(V3RichLatentUnifiedNet().state_dict(), v3_dir / "v3_unified_s42_fold0.pt")

    go_d2, cm_d2, gru_d2 = auto_discover_v2_paths(models_root=m_root)
    assert (go_d2, cm_d2, gru_d2) == (v2_go, v2_cm, v2_gru)

    conf_d, v3u_d = auto_discover_v3_paths(models_root=m_root)
    assert conf_d == v3_dir
    assert v3u_d == v3_dir

    maestro_with_v3 = auto_discover_maestro_paths(models_root=m_root)
    assert maestro_with_v3.conformer_ckpt_dir == v3_dir
    assert maestro_with_v3.v3_unified_ckpt_dir == v3_dir
    assert maestro_with_v3.go_ckpt_dir == v2_go

    # Explicit V2 args must not be overridden by v3/ on disk
    maestro_explicit_v2 = auto_discover_maestro_paths(
        models_root=m_root,
        go_ckpt_dir=v2_go,
        cm_ckpt_dir=v2_cm,
    )
    assert maestro_explicit_v2.conformer_ckpt_dir is None
    assert maestro_explicit_v2.v3_unified_ckpt_dir is None


def test_raw_pipeline_causal_subject_calibrator_and_reset() -> None:
    ref_m = RefCAADModel().eval()
    sel_m = DynamicCandidateAADNet(rel_dim=14).eval()
    rt = DynamicAADStreamingRuntime(
        sel_m,
        cfg=DynamicAADRuntimeConfig(k_max=4, hop_sec=0.5, filter_mode="ema"),
        device="cpu",
    )
    pipe = RawDynamicAADPipeline(
        ref_model=ref_m,
        runtime=rt,
        window_samples_64hz=640,
        calibrate_subject=True,
    )
    assert isinstance(pipe.calibrator, CausalSubjectCalibrator)
    pipe.reset("calib_test")

    # Zero EEG neutrality preserved
    pipe.push_eeg_chunk(np.zeros((250, 6), dtype=np.float32))
    assert pipe.eeg_ring.total_written > 0
    zero_w = pipe.eeg_ring.read_window_ending_at(pipe.eeg_ring.total_written, pipe.eeg_ring.total_written)
    assert float(np.max(np.abs(zero_w))) == 0.0
    assert pipe.calibrator.n_eeg_samples == 0

    # Non-zero EEG updates causal calibrator and reset clears state
    rng = np.random.default_rng(11)
    pipe.push_eeg_chunk(rng.normal(0.0, 5.0, size=(500, 6)).astype(np.float32))
    assert pipe.calibrator.n_eeg_samples > 0
    pipe.reset("calib_test_2")
    assert pipe.calibrator.n_eeg_samples == 0


def test_v3_maestro_live_runner_steady_and_switch_e2e(tmp_path: Path) -> None:
    v3_dir = tmp_path / "models" / "v3"
    v3_dir.mkdir(parents=True)
    torch.manual_seed(7)
    for sv in (42, 100):
        torch.save(CausalConformerAADNet().state_dict(), v3_dir / f"conformer_s{sv}_fold00.pt")
        torch.save(V3RichLatentUnifiedNet().state_dict(), v3_dir / f"v3_unified_s{sv}_fold0.pt")

    disc = MaestroDiscoveredPaths(conformer_ckpt_dir=v3_dir, v3_unified_ckpt_dir=v3_dir)
    with patch("src.deployment.maestro_live_runner.auto_discover_maestro_paths", return_value=disc):
        runner = MaestroLiveRunner(
            conformer_ckpt_dir=v3_dir,
            v3_unified_ckpt_dir=v3_dir,
            sep_mode="oracle_streams",
            device="cpu",
            hop_sec=0.5,
            frame_ms=20.0,
            duration_sec=30.0,
            loop=False,
            enable_vad=True,
        )

    try:
        assert runner.calibrate_subject is True

        # 1. Steady trial e2e (run past 2.5s so fast-lock warmup + multiple hops run)
        td_steady = _make_synthetic_maestro_trial(duration_sec=12.0, seed=1, target_idx=0)
        runner.load_trial_data(td_steady, fold=0, trial_id="S01/eval_001")
        assert runner._pipe is not None
        assert runner._pipe.calibrate_subject is True
        assert isinstance(runner._pipe.calibrator, CausalSubjectCalibrator)

        for _ in range(520):  # 10.4 s -> reaches full 640-sample JIT path too
            runner.step_tick()

        pkt = runner.get_telemetry_frame()
        assert pkt["aad"]["backend"] == "v3_conformer_unified"
        assert runner._pipe.calibrator.n_eeg_samples >= 640
        assert len(pkt["aad"]["s_ea"]) == 2
        assert len(pkt["aad"]["s_gaze"]) == 2
        assert len(pkt["aad"]["s_imu"]) == 2
        assert len(pkt["aad"]["probs"]) == 2
        assert abs(sum(pkt["aad"]["probs"]) - 1.0) < 1e-3
        assert all(
            math.isfinite(x)
            for x in pkt["aad"]["s_ea"] + pkt["aad"]["s_gaze"] + pkt["aad"]["s_imu"] + pkt["aad"]["probs"]
        )
        assert not runner.audio_queue.empty()

        # Verify restart resets calibrator and audio_queue
        runner.restart()
        assert runner.audio_queue.empty()
        assert runner._pipe.calibrator.n_eeg_samples == 0

        # 2. SWITCH:: spliced trial e2e
        td_a = _make_synthetic_maestro_trial(duration_sec=30.0, seed=3, target_idx=0, gaze_az_deg=-67.5)
        td_b = _make_synthetic_maestro_trial(duration_sec=30.0, seed=4, target_idx=1, gaze_az_deg=22.5)
        sw_td = build_spliced_switch_trial(td_a, td_b, t_switch_sec=15.0, crossfade_ms=20.0)
        sw_td["azimuths_deg"] = [-45.0, 45.0]
        runner.load_trial_data(sw_td, fold=0, trial_id="SWITCH::S01/eval_001__TO__S02/eval_002")

        for _ in range(100):  # t = 2.0 s (pre-switch)
            runner.step_tick()
        pkt_pre = runner.get_telemetry_frame()
        assert pkt_pre["aad"]["backend"] == "v3_conformer_unified"
        assert pkt_pre["replay"]["target_slot"] == 0
        assert abs(float(pkt_pre["replay"]["t_switch_sec"]) - 15.0) < 1e-2

        for _ in range(700):  # t = 16.0 s (post-switch)
            runner.step_tick()
        pkt_post = runner.get_telemetry_frame()
        assert pkt_post["aad"]["backend"] == "v3_conformer_unified"
        assert pkt_post["replay"]["target_slot"] == 1
        assert math.isfinite(float(pkt_post["aad"]["changepoint_prob"]))
        assert json.dumps(pkt_post)
    finally:
        runner.stop()


def test_v2_runner_works_via_auto_discovery_when_v3_dir_empty(tmp_path: Path) -> None:
    m_root = tmp_path / "models"
    v2_go = m_root / "v2" / "gammatone_onset"
    v2_cm = m_root / "v2" / "crossmodal"
    v2_gru = m_root / "v2" / "switch_gru"
    v3_dir = m_root / "v3"
    for d in (v2_go, v2_cm, v2_gru, v3_dir):
        d.mkdir(parents=True)

    torch.save(GammatoneOnsetAADNet().state_dict(), v2_go / "gammatone_onset_s42_fold00.pt")
    torch.save(
        CrossModalDynamicAADNet(rel_dim=14, rel_seq_ch=11, imu_rel_seq_ch=8, use_switch_head=True).state_dict(),
        v2_cm / "crossmodal_mh_s42_fold0.pt",
    )
    torch.save(CausalSwitchGRUHead().state_dict(), v2_gru / "gru_unified_s42_fold0.pt")

    disc = auto_discover_maestro_paths(models_root=m_root)
    assert disc.conformer_ckpt_dir is None
    assert disc.v3_unified_ckpt_dir is None
    assert disc.go_ckpt_dir == v2_go
    disc.hf_root = None
    disc.oof_npz = None
    disc.split_manifest = None

    with patch("src.deployment.maestro_live_runner.auto_discover_maestro_paths", return_value=disc):
        runner = MaestroLiveRunner(
            sep_mode="oracle_streams",
            device="cpu",
            hop_sec=0.5,
            frame_ms=20.0,
            duration_sec=5.0,
            loop=False,
        )
    try:
        assert runner.calibrate_subject is False
        runner.load_trial_data(_make_synthetic_maestro_trial(duration_sec=5.0, seed=19), fold=0, trial_id="S01/eval_001")
        for _ in range(100):
            runner.step_tick()
        pkt = runner.get_telemetry_frame()
        assert pkt["aad"]["backend"] == "v2_unified_gru"
        assert runner._pipe is not None
        assert runner._pipe.calibrate_subject is False
    finally:
        runner.stop()
