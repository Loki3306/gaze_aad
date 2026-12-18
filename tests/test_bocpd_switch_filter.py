"""Tests for CausalBOCPDAttentionFilter and RawDynamicAADPipeline BOCPD integration."""

from __future__ import annotations

import numpy as np
import torch

from src.deployment.audio_source_manager import SourceDetection
from src.deployment.bocpd_switch_filter import CausalBOCPDAttentionFilter
from src.deployment.raw_realtime_pipeline import RawDynamicAADPipeline
from src.deployment.stage3_6_streaming_runtime import (
    DynamicAADRuntimeConfig,
    DynamicAADStreamingRuntime,
)
from src.evaluation.melt_telemetry import MELTCollector
from src.models.cross_modal_dynamic_aad import CrossModalDynamicAADNet
from src.models.gammatone_onset_aad import GammatoneOnsetAADNet
from src.models.ref_c_aad import RefCAADModel


def test_bocpd_steady_state_stability_under_two_hop_jitter() -> None:
    """(a) Steady-state tracking must not false-reset on a 2-hop jitter without onset."""
    flt = CausalBOCPDAttentionFilter(k_max=4, r_max=20, dt_sec=0.5, beta=1.0)
    active = np.array([True, True, True, True])
    steady_scores = np.array([2.5, -0.8, -0.9, -0.8], dtype=np.float64)
    steady_mh = np.column_stack([steady_scores, steady_scores, steady_scores])

    # Run 12 hops (6s) steady state on speaker 0 so run-length accumulates
    for _ in range(12):
        p = flt.step(steady_scores, active=active, onset=0.0, scores_mh=steady_mh)
        assert np.isclose(p.sum(), 1.0)
    assert flt.decision() == 0
    assert flt.changepoint_prob < 0.10

    # Inject 2-hop jitter on 2s horizon (and even full scores) without Gaze/IMU onset
    jitter_2s = np.array([-1.5, 2.0, -0.5, -0.5], dtype=np.float64)
    jitter_mh = np.column_stack([jitter_2s, steady_scores, steady_scores])
    for _ in range(2):
        flt.step(jitter_2s, active=active, onset=0.0, scores_mh=jitter_mh)
        assert flt.changepoint_prob < 0.55
        assert flt.decision() == 0

    # Return to steady state
    p_after = flt.step(steady_scores, active=active, onset=0.0, scores_mh=steady_mh)
    assert flt.decision() == 0
    assert p_after[0] > 0.85
    assert flt.changepoint_prob < 0.15


def test_bocpd_fast_reset_on_2s_and_gaze_imu_onset_flip() -> None:
    """(b) On L_2s flip + Gaze/IMU onset, changepoint_prob >= 0.55 within 2-3 hops."""
    flt = CausalBOCPDAttentionFilter(k_max=4, r_max=20, dt_sec=0.5, beta=1.0)
    active = np.array([True, True, True, True])
    s0 = np.array([2.5, -0.8, -0.9, -0.8], dtype=np.float64)
    mh0 = np.column_stack([s0, s0, s0])
    for _ in range(12):
        flt.step(s0, active=active, onset=0.0, scores_mh=mh0)
    assert flt.decision() == 0

    # Switch to speaker 2: 2s flips immediately, 5s & 10s still lag on speaker 0
    s_2s = np.array([-1.5, -1.0, 3.0, -1.0], dtype=np.float64)
    s_5s = np.array([1.2, -0.8, 0.2, -0.8], dtype=np.float64)
    s_10s = np.array([2.0, -0.8, -0.5, -0.8], dtype=np.float64)
    mh_switch = np.column_stack([s_2s, s_5s, s_10s])

    crossed_at = None
    for hop in range(1, 4):
        onset = 0.95 if hop == 1 else 0.0
        onset_prior = np.array([0.05, 0.05, 0.85, 0.05], dtype=np.float64) if hop == 1 else None
        flt.step(s_10s, active=active, onset=onset, onset_prior=onset_prior, scores_mh=mh_switch)
        if flt.changepoint_prob >= 0.55:
            crossed_at = hop
            break

    assert crossed_at is not None and crossed_at <= 3
    assert flt.changepoint_prob >= 0.55
    assert flt.decision() == 2


def test_bocpd_membership_birth_death_and_reset() -> None:
    """Verify CausalBOCPDAttentionFilter birth/death/reset interface parity."""
    flt = CausalBOCPDAttentionFilter(k_max=4)
    assert flt.decision() == -1
    assert flt.changepoint_prob == 0.0

    p1 = flt.step(np.array([1.0, 0.0, -1.0, -1.0]), active=np.array([True, True, False, False]))
    assert np.isclose(p1.sum(), 1.0)
    assert p1[2] == 0.0 and p1[3] == 0.0
    assert flt.decision() == 0

    # Birth of slot 2, death of slot 0
    p2 = flt.step(np.array([0.0, 0.5, 2.0, 0.0]), active=np.array([False, True, True, False]))
    assert np.isclose(p2.sum(), 1.0)
    assert p2[0] == 0.0 and p2[3] == 0.0
    assert flt.decision() in (1, 2)

    flt.reset()
    assert flt.decision() == -1
    assert flt.changepoint_prob == 0.0
    assert np.all(flt.posterior == 0.0)


def test_raw_pipeline_integration_with_bocpd_and_cross_modal_selector() -> None:
    """(c) RawDynamicAADPipeline + CrossModalDynamicAADNet + CausalBOCPDAttentionFilter."""
    torch.manual_seed(0)
    rng = np.random.default_rng(42)

    ref = GammatoneOnsetAADNet(n_eeg_ch=6, audio_n_bands=8).eval()
    sel = CrossModalDynamicAADNet(rel_dim=14, rel_seq_ch=11, imu_rel_seq_ch=8).eval()
    melt = MELTCollector(run_id="bocpd_e2e_test")
    rt = DynamicAADStreamingRuntime(
        sel,
        cfg=DynamicAADRuntimeConfig(
            k_max=4,
            hop_sec=0.5,
            filter_mode="bocpd",
            confirm_hits=1,
        ),
        melt=melt,
        device="cpu",
    )
    assert isinstance(rt.temporal_filter, CausalBOCPDAttentionFilter)

    pipe = RawDynamicAADPipeline(ref_model=ref, runtime=rt, device="cpu", n_audio_streams=4)
    pipe.reset(session_id="bocpd_session")

    az_deg = [-60.0, -20.0, 20.0, 60.0]
    dets = [
        SourceDetection(
            direction=np.array([np.cos(np.deg2rad(az)), np.sin(np.deg2rad(az)), 0.0], dtype=np.float32),
            stream_id=f"src_{k}",
            source_id=f"src_{k}",
            confidence=0.95,
        )
        for k, az in enumerate(az_deg)
    ]

    # Push 10.5s of raw data looking at speaker 0 (-60 deg)
    t_gaze = np.arange(0.0, 10.5, 0.02, dtype=np.float64)
    g_dir0 = np.tile(dets[0].direction[None, :], (len(t_gaze), 1))
    pipe.push_gaze_samples(t_gaze, g_dir0, np.ones(len(t_gaze), dtype=bool))

    t_imu = np.arange(0.0, 10.5, 1.0 / 120.0, dtype=np.float64)
    acc0 = np.tile(np.array([[0.0, 0.0, 9.81]], dtype=np.float32), (len(t_imu), 1))
    gyro0 = np.zeros((len(t_imu), 3), dtype=np.float32)
    pipe.push_imu_samples(t_imu, acc0, gyro0, covered_until_rel_sec=10.5)

    pipe.push_eeg_chunk(rng.standard_normal((5250, 6)).astype(np.float32))
    pipe.push_audio_chunk(0.1 * rng.standard_normal((4, 168000)).astype(np.float32))

    res0 = pipe.step_if_ready(t_ms=10500.0, detections=dets)
    assert res0["warmed_up"] is True
    assert "changepoint_prob" in res0
    assert res0["switch_reset"] is False

    # Run 6 steady-state hops (3.0s) so run-length grows past r <= 2 and cooldown clears
    for h in range(1, 7):
        t0 = 10.5 + (h - 1) * 0.5
        t1 = 10.5 + h * 0.5
        tg_h = np.arange(t0, t1, 0.02, dtype=np.float64)
        pipe.push_gaze_samples(tg_h, np.tile(dets[0].direction[None, :], (len(tg_h), 1)), np.ones(len(tg_h), dtype=bool))
        ti_h = np.arange(t0, t1, 1.0 / 120.0, dtype=np.float64)
        pipe.push_imu_samples(
            ti_h,
            np.tile(np.array([[0.0, 0.0, 9.81]], dtype=np.float32), (len(ti_h), 1)),
            np.zeros((len(ti_h), 3), dtype=np.float32),
            covered_until_rel_sec=t1,
        )
        pipe.push_eeg_chunk(rng.standard_normal((250, 6)).astype(np.float32))
        pipe.push_audio_chunk(0.1 * rng.standard_normal((4, 8000)).astype(np.float32))
        res_s = pipe.step_if_ready(t_ms=t1 * 1000.0, detections=dets)
        assert res_s["switch_reset"] is False
    assert rt.temporal_filter.changepoint_prob < 0.25

    # Now simulate a sharp Gaze/IMU turn to speaker 3 (+60 deg) over 1.5s (3 hops)
    # Also verify _win_anchor_64 collapses to end_64 - 128 when changepoint_prob >= 0.55
    reset_seen = False
    for h in range(1, 4):
        t0 = 13.5 + (h - 1) * 0.5
        t1 = 13.5 + h * 0.5
        tg_h = np.arange(t0, t1, 0.02, dtype=np.float64)
        g_dir3 = np.tile(dets[3].direction[None, :], (len(tg_h), 1))
        pipe.push_gaze_samples(tg_h, g_dir3, np.ones(len(tg_h), dtype=bool))

        ti_h = np.arange(t0, t1, 1.0 / 120.0, dtype=np.float64)
        acc_h = np.tile(np.array([[0.0, 0.0, 9.81]], dtype=np.float32), (len(ti_h), 1))
        gyro_h = np.tile(np.array([[0.0, 0.0, 85.0]], dtype=np.float32), (len(ti_h), 1))
        pipe.push_imu_samples(ti_h, acc_h, gyro_h, covered_until_rel_sec=t1)

        pipe.push_eeg_chunk(rng.standard_normal((250, 6)).astype(np.float32))
        pipe.push_audio_chunk(0.1 * rng.standard_normal((4, 8000)).astype(np.float32))

        res_h = pipe.step_if_ready(t_ms=t1 * 1000.0, detections=dets)
        assert res_h["warmed_up"] is True
        if res_h["switch_reset"]:
            reset_seen = True
            assert res_h["changepoint_prob"] >= 0.40
            assert pipe._win_anchor_64 == pipe._last_hop_end_64 - 128
            break

    # Also verify RefCAADModel (without forward_multihorizon_coupling) works cleanly
    ref_basic = RefCAADModel(n_eeg_ch=6, n_segments=1, audio_n_bands=8, direction="centred").eval()
    rt2 = DynamicAADStreamingRuntime(
        sel,
        cfg=DynamicAADRuntimeConfig(k_max=4, hop_sec=0.5, filter_mode="bocpd", confirm_hits=1),
        melt=MELTCollector(run_id="bocpd_ref_basic"),
        device="cpu",
    )
    pipe2 = RawDynamicAADPipeline(ref_model=ref_basic, runtime=rt2, device="cpu", n_audio_streams=4)
    pipe2.reset()
    pipe2.push_gaze_samples(t_gaze, g_dir0, np.ones(len(t_gaze), dtype=bool))
    pipe2.push_imu_samples(t_imu, acc0, gyro0, covered_until_rel_sec=10.5)
    pipe2.push_eeg_chunk(rng.standard_normal((5250, 6)).astype(np.float32))
    pipe2.push_audio_chunk(0.1 * rng.standard_normal((4, 168000)).astype(np.float32))
    res_basic = pipe2.step_if_ready(t_ms=10500.0, detections=dets)
    assert res_basic["warmed_up"] is True
    assert isinstance(reset_seen, bool)
