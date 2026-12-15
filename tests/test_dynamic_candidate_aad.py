"""Comprehensive automated tests (all 17 required checks + synthetic smoke)."""

from __future__ import annotations

import importlib.util
import math
from pathlib import Path
import threading
import time

import numpy as np
import pytest
import torch

from src.deployment.audio_controller import (
    AudioControllerConfig,
    ConfidenceAwareAudioController,
    compute_si_sdr_db,
    db_to_linear,
)
from src.deployment.stage3_6_streaming_runtime import DynamicCandidateRollingAdapter
from src.models.dynamic_candidate_aad import DynamicCandidateAADNet
from src.models.ref_c_aad import RefCAADModel
from src.preprocessing.candidate_relative_geometry import (
    azimuth_deg_to_head_unit_vec,
    compute_candidate_relative_features,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


def _load_mod(name: str, rel: str):
    p = REPO_ROOT / rel
    spec = importlib.util.spec_from_file_location(name, p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# --- 1, 2, 3, 4: Controller Confidence Levels & Continuous Interpolation ---
def test_controller_uniform_moderate_high_and_interpolation() -> None:
    ctrl = ConfidenceAwareAudioController(AudioControllerConfig(n_candidates=4, tau_sec=0.01))
    # 1. Uniform -> 0 dB / 0 dB
    st0 = ctrl.update_attention(np.array([0.25, 0.25, 0.25, 0.25]), delta_t=1.0)
    assert st0["confident"] is False
    assert st0["target_gain_db"] == 0.0
    assert st0["competitor_gain_db"] == 0.0

    # 2. Moderate confidence -> ~+2 dB / -3 dB
    ctrl.reset(4)
    st_mod = ctrl.update_attention(np.array([0.42, 0.24, 0.17, 0.17]), delta_t=1.0)
    assert st_mod["confident"] is True
    assert 0.5 < st_mod["target_gain_db"] <= 2.5
    assert -3.5 <= st_mod["competitor_gain_db"] < -0.5

    # 3. High confidence -> +4 dB / -6 dB
    ctrl.reset(4)
    st_hi = ctrl.update_attention(np.array([0.02, 0.94, 0.02, 0.02]), delta_t=1.0)
    assert st_hi["confident"] is True
    assert math.isclose(st_hi["target_gain_db"], 4.0, abs_tol=1e-4)
    assert math.isclose(st_hi["competitor_gain_db"], -6.0, abs_tol=1e-4)
    assert math.isclose(st_hi["target_gains_lin"][1], db_to_linear(4.0), rel_tol=1e-5)

    # 4. Continuous monotonic interpolation across confidence levels
    gains = []
    for p1 in (0.30, 0.38, 0.48, 0.65, 0.90):
        ctrl.reset(4)
        rem = (1.0 - p1) / 3.0
        st = ctrl.update_attention(np.array([p1, rem, rem, rem]), delta_t=1.0)
        gains.append(st["target_gain_db"])
    assert all(gains[i] <= gains[i + 1] + 1e-6 for i in range(len(gains) - 1))
    assert gains[-1] > gains[0]


# --- 5: Time-aware EMA at different inference hops ---
def test_time_aware_ema_across_hops() -> None:
    tau = 1.45
    c_half = ConfidenceAwareAudioController(AudioControllerConfig(n_candidates=4, tau_sec=tau))
    c_one = ConfidenceAwareAudioController(AudioControllerConfig(n_candidates=4, tau_sec=tau))
    p = np.array([0.85, 0.05, 0.05, 0.05])
    st_h = c_half.update_attention(p, delta_t=0.5)
    st_o = c_one.update_attention(p, delta_t=1.0)
    assert math.isclose(st_h["ema_alpha_used"], 1.0 - math.exp(-0.5 / tau), rel_tol=1e-6)
    assert math.isclose(st_o["ema_alpha_used"], 1.0 - math.exp(-1.0 / tau), rel_tol=1e-6)
    # Two 0.5s steps with identical p must equal one 1.0s step
    st_h2 = c_half.update_attention(p, delta_t=0.5)
    assert np.allclose(st_h2["ema_probs"], st_o["ema_probs"], atol=1e-6)


# --- 6, 7, 8, 9: Ramp continuity, switching, source_ids mapping, state persistence ---
def test_controller_ramp_switching_mapping_and_persistence() -> None:
    ctrl = ConfidenceAwareAudioController(AudioControllerConfig(n_candidates=4, tau_sec=0.2, gain_ramp_sec=0.25))
    # Persistent state across consecutive windows on source "judge_B"
    sids = ["judge_A", "judge_B", "judge_C", "judge_D"]
    ctrl.update_attention(np.array([0.02, 0.94, 0.02, 0.02]), delta_t=1.0, source_ids=sids)
    assert ctrl.active_source_id == "judge_B"

    # 6. Ramp continuity: gain trajectory moves smoothly without instant jump to target
    fr = np.ones((4, 320), dtype=np.float64) * 0.1
    ctrl.process_audio_frame(fr, source_ids=sids)
    g_mid = ctrl.current_gains_by_id["judge_B"]
    assert 1.0 < g_mid < db_to_linear(4.0)

    # 8. Reorder audio streams -> controller still boosts "judge_B" at its new index 0
    reordered_sids = ["judge_B", "judge_A", "judge_D", "judge_C"]
    fr_reord = np.zeros((4, 320), dtype=np.float64)
    fr_reord[0] = 0.2  # judge_B is now row 0
    out_reord = ctrl.process_audio_frame(fr_reord, source_ids=reordered_sids)
    assert float(np.mean(out_reord)) > 0.05

    # 7 & 9. Rapid source switch to judge_C updates switch counter and latency telemetry
    ctrl.update_attention(np.array([0.02, 0.02, 0.94, 0.02]), delta_t=0.5, source_ids=sids)
    ctrl.update_attention(np.array([0.02, 0.02, 0.94, 0.02]), delta_t=0.5, source_ids=sids)
    assert ctrl.active_source_id == "judge_C"
    tel = ctrl.get_telemetry()
    assert tel["source_switch_count"] == 1
    assert tel["mean_switching_latency"] > 0.0


# --- 10, 11, 12: No-DOA, Missing-IMU, Missing-Gaze ---
def test_modality_fallbacks_no_doa_no_imu_no_gaze() -> None:
    torch.manual_seed(3)
    bsz, n_cand, t_len = 2, 4, 64
    g = torch.randn(bsz, t_len, 3)
    g = g / torch.linalg.norm(g, dim=-1, keepdim=True).clamp(min=1e-6)
    c_dirs = azimuth_deg_to_head_unit_vec(torch.tensor([-60.0, -15.0, 15.0, 60.0])).unsqueeze(0).expand(bsz, -1, -1)
    gyro = torch.randn(bsz, t_len, 3) * 0.1
    acc = torch.randn(bsz, t_len, 3) * 0.1
    imu_slow = torch.randn(bsz, t_len, 8)
    imu_fast = torch.randn(bsz, t_len, 10)
    has_imu = torch.ones(bsz, dtype=torch.bool)
    ea = torch.tensor([[1.2, -0.3, 0.1, -1.0], [-0.5, 0.8, 0.2, -0.5]])

    model = DynamicCandidateAADNet(use_imu_encoder=True)
    model.eval()

    # 10. No DOA -> both alpha_gaze and alpha_imu == 0, logits == s_ea
    rel_no_doa = compute_candidate_relative_features(
        g, torch.ones(bsz, t_len), c_dirs, torch.zeros(bsz, n_cand),
        imu_gyro_head=gyro, imu_acc_head=acc, imu_valid=torch.ones(bsz, t_len),
    )
    with torch.no_grad():
        out_nd = model(rel_feats=rel_no_doa, ea_logits=ea, imu_slow=imu_slow, imu_fast=imu_fast, has_imu=has_imu)
    assert torch.all(out_nd["alpha_gaze"] == 0.0)
    assert torch.all(out_nd["alpha_imu"] == 0.0)
    assert torch.allclose(out_nd["logits"], out_nd["s_ea"])

    # 11. Missing IMU -> alpha_imu == 0, alpha_gaze > 0 (EEG-audio + gaze preserved)
    rel_no_imu = compute_candidate_relative_features(
        g, torch.ones(bsz, t_len), c_dirs, torch.ones(bsz, n_cand),
        imu_gyro_head=None, imu_acc_head=None, imu_valid=None,
    )
    with torch.no_grad():
        out_ni = model(rel_feats=rel_no_imu, ea_logits=ea)
    assert torch.all(out_ni["alpha_imu"] == 0.0)
    assert torch.all(out_ni["alpha_gaze"] > 0.0)

    # 12. Missing Gaze -> alpha_gaze == 0, alpha_imu > 0 (EEG-audio + IMU preserved)
    rel_no_gaze = compute_candidate_relative_features(
        g, torch.zeros(bsz, t_len), c_dirs, torch.ones(bsz, n_cand),
        imu_gyro_head=gyro, imu_acc_head=acc, imu_valid=torch.ones(bsz, t_len),
    )
    with torch.no_grad():
        out_ng = model(rel_feats=rel_no_gaze, ea_logits=ea, imu_slow=imu_slow, imu_fast=imu_fast, has_imu=has_imu)
    assert torch.all(out_ng["alpha_gaze"] == 0.0)
    assert torch.all(out_ng["alpha_imu"] > 0.0)


# --- 13 & 15: Candidate permutation equivariance & variable K ---
@pytest.mark.parametrize("n_cand", [2, 3, 4, 6])
def test_candidate_permutation_equivariance_and_variable_k(n_cand: int) -> None:
    torch.manual_seed(0)
    bsz, t_len = 3, 64
    g = torch.randn(bsz, t_len, 3)
    g = g / torch.linalg.norm(g, dim=-1, keepdim=True).clamp(min=1e-6)
    gv = torch.ones(bsz, t_len)
    c_dirs = torch.randn(bsz, n_cand, 3)
    c_dirs = c_dirs / torch.linalg.norm(c_dirs, dim=-1, keepdim=True).clamp(min=1e-6)
    doa_c = torch.rand(bsz, n_cand) * 0.8 + 0.2
    gyro = torch.randn(bsz, t_len, 3) * 0.1
    acc = torch.randn(bsz, t_len, 3) * 0.1
    imu_v = torch.ones(bsz, t_len)
    ea = torch.randn(bsz, n_cand)
    imu_slow = torch.randn(bsz, t_len, 8)
    imu_fast = torch.randn(bsz, t_len, 10)

    rel = compute_candidate_relative_features(
        g, gv, c_dirs, doa_c, imu_gyro_head=gyro, imu_acc_head=acc, imu_valid=imu_v
    )
    model = DynamicCandidateAADNet(use_imu_encoder=True)
    model.eval()
    with torch.no_grad():
        out1 = model(rel_feats=rel, ea_logits=ea, imu_slow=imu_slow, imu_fast=imu_fast)["probs"]

    perm = torch.randperm(n_cand)
    rel_p = compute_candidate_relative_features(
        g, gv, c_dirs[:, perm], doa_c[:, perm], imu_gyro_head=gyro, imu_acc_head=acc, imu_valid=imu_v
    )
    with torch.no_grad():
        out2 = model(rel_feats=rel_p, ea_logits=ea[:, perm], imu_slow=imu_slow, imu_fast=imu_fast)["probs"]

    assert torch.max(torch.abs(out1[:, perm] - out2)).item() < 1e-5


# --- 14: Arbitrary 3D SO(3) rotation invariance ---
def test_arbitrary_3d_so3_rotation_invariance() -> None:
    torch.manual_seed(7)
    bsz, n_cand, t_len = 2, 4, 64
    g = torch.randn(bsz, t_len, 3)
    g = g / torch.linalg.norm(g, dim=-1, keepdim=True).clamp(min=1e-6)
    gv = torch.ones(bsz, t_len)
    c_dirs = azimuth_deg_to_head_unit_vec(torch.tensor([-67.5, -22.5, 22.5, 67.5])).unsqueeze(0).expand(bsz, -1, -1)
    doa_c = torch.ones(bsz, n_cand)
    gyro = torch.randn(bsz, t_len, 3) * 0.2
    acc = torch.randn(bsz, t_len, 3) * 0.2
    imu_v = torch.ones(bsz, t_len)
    ea = torch.randn(bsz, n_cand)

    rel1 = compute_candidate_relative_features(
        g, gv, c_dirs, doa_c, imu_gyro_head=gyro, imu_acc_head=acc, imu_valid=imu_v
    )

    q, r = torch.linalg.qr(torch.randn(3, 3))
    q = q * torch.sign(torch.diag(r)).unsqueeze(0)
    if torch.linalg.det(q) < 0:
        q[:, 0] *= -1.0

    rel2 = compute_candidate_relative_features(
        torch.matmul(g, q.T),
        gv,
        torch.matmul(c_dirs, q.T),
        doa_c,
        imu_gyro_head=torch.matmul(gyro, q.T),
        imu_acc_head=torch.matmul(acc, q.T),
        imu_valid=imu_v,
    )
    assert torch.max(torch.abs(rel1 - rel2)).item() < 1e-4

    model = DynamicCandidateAADNet(use_imu_encoder=False)
    model.eval()
    with torch.no_grad():
        p1 = model(rel_feats=rel1, ea_logits=ea)["probs"]
        p2 = model(rel_feats=rel2, ea_logits=ea)["probs"]
    assert torch.max(torch.abs(p1 - p2)).item() < 1e-4


# --- 16 & 17: Safety peak/clipping & audio callback independence ---
def test_safety_peak_clipping_and_callback_independence() -> None:
    ctrl = ConfidenceAwareAudioController(AudioControllerConfig(n_candidates=4, safety_peak=0.85))
    loud = np.ones((4, 320), dtype=np.float64) * 5.0
    out = ctrl.process_audio_frame(loud)
    assert float(np.max(np.abs(out))) <= 0.85 + 1e-6
    tel = ctrl.get_telemetry()
    assert tel["clipping_rate"] == 1.0
    assert tel["safety_limiter_activation_frac"] == 1.0

    # 17. Audio callback thread executes independently without waiting on slow model inference
    adapter = DynamicCandidateRollingAdapter(DynamicCandidateAADNet(use_imu_encoder=False), ctrl, device=torch.device("cpu"))
    rel = torch.zeros(1, 4, 14)
    ea = torch.tensor([[0.0, 2.0, 0.0, 0.0]])
    frame_times = []

    def _audio_loop() -> None:
        fr = np.ones((4, 320), dtype=np.float64) * 0.1
        for _ in range(10):
            t0 = time.perf_counter()
            ctrl.process_audio_frame(fr)
            frame_times.append((time.perf_counter() - t0) * 1000.0)
            time.sleep(0.002)

    th = threading.Thread(target=_audio_loop)
    th.start()
    adapter.step_selector(rel_feats=rel, ea_logits=ea)
    th.join()
    assert len(frame_times) == 10
    assert max(frame_times) < 25.0


def test_ref_c_pure_candidate_coupling_variable_k() -> None:
    torch.manual_seed(11)
    model = RefCAADModel(eeg_backbone="ref_c", D_common=8, audio_n_bands=8, n_eeg_ch=6)
    model.eval()
    eeg = torch.randn(2, 640, 6)
    aud_3 = [torch.randn(2, 640, 8) for _ in range(3)]
    with torch.no_grad():
        lg_3 = model.forward_candidate_coupling(eeg, aud_3)
    assert lg_3.shape == (2, 3)

    perm = [2, 0, 1]
    with torch.no_grad():
        lg_3_perm = model.forward_candidate_coupling(eeg, [aud_3[i] for i in perm])
    assert torch.max(torch.abs(lg_3[:, perm] - lg_3_perm)).item() < 1e-5


def test_scripts_62_and_63_synthetic_smoke(tmp_path: Path) -> None:
    m62 = _load_mod("m62_smoke", "scripts/62_dynamic_candidate_aad_train.py")
    m63 = _load_mod("m63_smoke", "scripts/63_product_audio_benchmark.py")

    ea, rel, y, s_w, f_w, hi, folds = m62._build_synthetic_inputs(n_win=100, n_cand=4)
    out_dir = tmp_path / "dyn_train"
    s62 = m62.run_dynamic_candidate_training(
        ea_logits=ea, rel_feats=rel, y_all=y, folds=folds, out_dir=out_dir,
        imu_slow=s_w, imu_fast=f_w, has_imu=hi, epochs=3,
    )
    assert s62["imu_integrated"] is True
    assert s62["acc_ea_plus_gaze_plus_imu"] > 0.45

    with np.load(out_dir / "dynamic_candidate_oof.npz", allow_pickle=False) as z:
        s63 = m63.benchmark_controller_on_predictions(z["probs_full"], z["y_all"])
    assert s63["si_sdr_gain_db"] > 0.0
    assert s63["tir_gain_db"] > 0.0
    assert s63["max_output_peak"] <= s63["safety_peak_limit"] + 1e-6
    assert compute_si_sdr_db(np.sin(np.linspace(0, 20, 500)), np.sin(np.linspace(0, 20, 500))) > 30.0
