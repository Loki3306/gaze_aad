"""Core Stage 2 verification tests for dynamic candidate-conditioned AAD.

Covers:
  - Exact `cand_mask` invariance (< 1e-5) and active probability normalization
  - Permutation equivariance for K_t in {2, 3, 4, 5, 6} (< 1e-5)
  - SO(3) rotation invariance (< 1e-4)
  - Continuous multiplicative gate attenuation & gaze/IMU decoupling
  - Gravity-removed linear acceleration contract validation
  - AudioSourceManager lifecycle, Hungarian association, head-motion prediction,
    stale-track pruning, and active-source disappearance reporting
  - Temperature T > 0 calibration and state_dict backward compatibility
  - Zero KL-teacher dependency and clustered CIs / missingness audit in scripts/62
"""

from __future__ import annotations

import importlib.util
import inspect
import json
import math
from pathlib import Path

import numpy as np
import pytest
import torch

from src.deployment.audio_source_manager import (
    AudioSourceManager,
    AudioSourceManagerConfig,
    SourceDetection,
    TrackState,
    angle_deg,
    predict_direction_under_head_motion,
)
from src.models.dynamic_candidate_aad import DynamicCandidateAADNet
from src.preprocessing.candidate_relative_geometry import (
    azimuth_deg_to_head_unit_vec,
    compute_candidate_relative_features,
    validate_gravity_removed_linear_acc,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


def _load_script62():
    p = REPO_ROOT / "scripts" / "62_dynamic_candidate_aad_train.py"
    spec = importlib.util.spec_from_file_location("m62_core", p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _random_so3(seed: int = 123) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    q, r = torch.linalg.qr(torch.randn(3, 3, generator=g))
    q = q * torch.sign(torch.diag(r)).unsqueeze(0)
    if torch.linalg.det(q) < 0:
        q[:, 0] *= -1.0
    return q


def _make_inputs(bsz: int = 2, n_cand: int = 4, t_len: int = 48, seed: int = 0):
    torch.manual_seed(seed)
    g = torch.randn(bsz, t_len, 3)
    g = g / torch.linalg.norm(g, dim=-1, keepdim=True).clamp(min=1e-6)
    gv = torch.ones(bsz, t_len)
    c_dirs = torch.randn(bsz, n_cand, 3)
    c_dirs = c_dirs / torch.linalg.norm(c_dirs, dim=-1, keepdim=True).clamp(min=1e-6)
    doa_c = torch.rand(bsz, n_cand) * 0.7 + 0.3
    gyro = torch.randn(bsz, t_len, 3) * 0.15
    acc = torch.randn(bsz, t_len, 3) * 0.15  # gravity-removed linear accel
    imu_v = torch.ones(bsz, t_len)
    ea = torch.randn(bsz, n_cand)
    imu_slow = torch.randn(bsz, t_len, 8)
    imu_fast = torch.randn(bsz, t_len, 10)
    return g, gv, c_dirs, doa_c, gyro, acc, imu_v, ea, imu_slow, imu_fast


def test_cand_mask_exact_invariance_and_normalization() -> None:
    bsz, k_act, k_max, t_len = 3, 3, 6, 48
    g, gv, c_dirs_act, doa_act, gyro, acc, imu_v, ea_act, imu_slow, imu_fast = _make_inputs(bsz, k_act, t_len, seed=1)

    rel_act = compute_candidate_relative_features(
        g, gv, c_dirs_act, doa_act, imu_gyro_head=gyro, imu_acc_head=acc, imu_valid=imu_v
    )

    # Pad to K_max with arbitrary junk in inactive slots.
    torch.manual_seed(99)
    c_dirs_pad = torch.randn(bsz, k_max, 3)
    c_dirs_pad = c_dirs_pad / torch.linalg.norm(c_dirs_pad, dim=-1, keepdim=True).clamp(min=1e-6)
    doa_pad = torch.rand(bsz, k_max)
    ea_pad = torch.randn(bsz, k_max) * 100.0
    c_dirs_pad[:, :k_act] = c_dirs_act
    doa_pad[:, :k_act] = doa_act
    ea_pad[:, :k_act] = ea_act
    cand_mask = torch.zeros(bsz, k_max, dtype=torch.bool)
    cand_mask[:, :k_act] = True

    rel_pad = compute_candidate_relative_features(
        g, gv, c_dirs_pad, doa_pad, imu_gyro_head=gyro, imu_acc_head=acc, imu_valid=imu_v, cand_mask=cand_mask
    )
    assert torch.allclose(rel_pad[:, :k_act], rel_act, atol=1e-5)
    assert torch.all(rel_pad[:, k_act:] == 0.0)

    model = DynamicCandidateAADNet(use_imu_encoder=True)
    model.eval()
    with torch.no_grad():
        out_act = model(rel_feats=rel_act, ea_logits=ea_act, imu_slow=imu_slow, imu_fast=imu_fast)
        out_pad = model(rel_feats=rel_pad, ea_logits=ea_pad, imu_slow=imu_slow, imu_fast=imu_fast, cand_mask=cand_mask)

    assert torch.max(torch.abs(out_pad["probs"][:, :k_act] - out_act["probs"])).item() < 1e-5
    assert torch.max(torch.abs(out_pad["s_ea"][:, :k_act] - out_act["s_ea"])).item() < 1e-5
    assert torch.all(out_pad["probs"][:, k_act:] == 0.0)
    assert torch.allclose(out_pad["probs"].sum(dim=-1), torch.ones(bsz), atol=1e-6)


@pytest.mark.parametrize("k_t", [2, 3, 4, 5, 6])
def test_permutation_equivariance_variable_k_masked(k_t: int) -> None:
    k_max = 6
    bsz, t_len = 2, 48
    g, gv, c_dirs, doa_c, gyro, acc, imu_v, ea, imu_slow, imu_fast = _make_inputs(bsz, k_max, t_len, seed=10 + k_t)

    cand_mask = torch.zeros(bsz, k_max, dtype=torch.bool)
    cand_mask[:, :k_t] = True
    rel = compute_candidate_relative_features(
        g, gv, c_dirs, doa_c, imu_gyro_head=gyro, imu_acc_head=acc, imu_valid=imu_v, cand_mask=cand_mask
    )

    model = DynamicCandidateAADNet(use_imu_encoder=True)
    model.eval()
    with torch.no_grad():
        out1 = model(rel_feats=rel, ea_logits=ea, imu_slow=imu_slow, imu_fast=imu_fast, cand_mask=cand_mask)

    perm = torch.randperm(k_max)
    mask_p = cand_mask[:, perm]
    rel_p = compute_candidate_relative_features(
        g, gv, c_dirs[:, perm], doa_c[:, perm], imu_gyro_head=gyro, imu_acc_head=acc, imu_valid=imu_v, cand_mask=mask_p
    )
    with torch.no_grad():
        out2 = model(rel_feats=rel_p, ea_logits=ea[:, perm], imu_slow=imu_slow, imu_fast=imu_fast, cand_mask=mask_p)

    assert torch.max(torch.abs(out1["probs"][:, perm] - out2["probs"])).item() < 1e-5
    assert torch.allclose(out2["probs"].sum(dim=-1), torch.ones(bsz), atol=1e-6)


def test_so3_rotation_invariance() -> None:
    bsz, n_cand, t_len = 2, 4, 48
    g, gv, _, doa_c, gyro, acc, imu_v, ea, imu_slow, imu_fast = _make_inputs(bsz, n_cand, t_len, seed=7)
    c_dirs = azimuth_deg_to_head_unit_vec(torch.tensor([-67.5, -22.5, 22.5, 67.5])).unsqueeze(0).expand(bsz, -1, -1)
    q = _random_so3(42)

    rel1 = compute_candidate_relative_features(
        g, gv, c_dirs, doa_c, imu_gyro_head=gyro, imu_acc_head=acc, imu_valid=imu_v
    )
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

    model = DynamicCandidateAADNet(use_imu_encoder=True)
    model.eval()
    with torch.no_grad():
        p1 = model(rel_feats=rel1, ea_logits=ea, imu_slow=imu_slow, imu_fast=imu_fast)["probs"]
        p2 = model(rel_feats=rel2, ea_logits=ea, imu_slow=imu_slow, imu_fast=imu_fast)["probs"]
    assert torch.max(torch.abs(p1 - p2)).item() < 1e-4


def test_smooth_continuous_gate_attenuation_and_decoupling() -> None:
    bsz, n_cand, t_len = 2, 4, 48
    g, gv, c_dirs, _, gyro, acc, imu_v, ea, imu_slow, imu_fast = _make_inputs(bsz, n_cand, t_len, seed=21)
    model = DynamicCandidateAADNet(use_imu_encoder=True)
    model.eval()

    # 1. q_gaze = 0.01 -> alpha_gaze <= 0.01 (multiplicative continuous gating)
    rel = compute_candidate_relative_features(
        g, gv, c_dirs, torch.ones(bsz, n_cand), imu_gyro_head=gyro, imu_acc_head=acc, imu_valid=imu_v
    )
    rel_low_g = rel.clone()
    rel_low_g[:, :, 11] = 0.01  # gaze_conf
    with torch.no_grad():
        out_lg = model(rel_feats=rel_low_g, ea_logits=ea, imu_slow=imu_slow, imu_fast=imu_fast)
    assert torch.all(out_lg["alpha_gaze"] <= 0.01 + 1e-7)
    assert torch.all(out_lg["alpha_gaze"] > 0.0)

    # 2. q_imu = 0.01 -> alpha_imu <= 0.01
    rel_low_i = rel.clone()
    rel_low_i[:, :, 13] = 0.01  # imu_conf
    with torch.no_grad():
        out_li = model(rel_feats=rel_low_i, ea_logits=ea, imu_slow=imu_slow, imu_fast=imu_fast)
    assert torch.all(out_li["alpha_imu"] <= 0.01 + 1e-7)
    assert torch.all(out_li["alpha_imu"] > 0.0)

    # 3. q_doa = 0.0 -> logits == s_ea
    rel_no_doa = compute_candidate_relative_features(
        g, gv, c_dirs, torch.zeros(bsz, n_cand), imu_gyro_head=gyro, imu_acc_head=acc, imu_valid=imu_v
    )
    with torch.no_grad():
        out_nd = model(rel_feats=rel_no_doa, ea_logits=ea, imu_slow=imu_slow, imu_fast=imu_fast)
    assert torch.all(out_nd["alpha_gaze"] == 0.0)
    assert torch.all(out_nd["alpha_imu"] == 0.0)
    assert torch.allclose(out_nd["logits"], out_nd["s_ea"], atol=1e-6)

    # 4. Decoupling: gaze_conf = 0 must NOT zero head_acc_toward (col 8) or h_imu / s_imu
    rel_no_gaze = compute_candidate_relative_features(
        g, torch.zeros(bsz, t_len), c_dirs, torch.ones(bsz, n_cand),
        imu_gyro_head=gyro, imu_acc_head=acc, imu_valid=imu_v,
    )
    assert torch.any(rel_no_gaze[:, :, 8].abs() > 0.0)
    with torch.no_grad():
        out_ng_with_imu = model(rel_feats=rel_no_gaze, ea_logits=ea, imu_slow=imu_slow, imu_fast=imu_fast)
        out_ng_zero_imu = model(
            rel_feats=rel_no_gaze, ea_logits=ea,
            imu_slow=torch.zeros_like(imu_slow), imu_fast=torch.zeros_like(imu_fast),
        )
    assert torch.all(out_ng_with_imu["alpha_gaze"] == 0.0)
    assert torch.all(out_ng_with_imu["alpha_imu"] > 0.0)
    assert not torch.allclose(out_ng_with_imu["s_imu"], out_ng_zero_imu["s_imu"])


def test_gravity_removed_linear_acc_validation() -> None:
    raw_specific_force = torch.zeros(2, 32, 3)
    raw_specific_force[:, :, 1] = 9.81
    with pytest.raises(ValueError, match="gravity-removed"):
        validate_gravity_removed_linear_acc(raw_specific_force)

    dyn_acc = torch.randn(2, 32, 3) * 0.2
    validate_gravity_removed_linear_acc(dyn_acc)  # should not raise


def test_audio_source_manager_lifecycle_hungarian_and_disappearance() -> None:
    cfg = AudioSourceManagerConfig(
        k_max=3, confirm_hits=2, tentative_max_misses=1, max_coast_sec=1.0, max_assoc_angle_deg=30.0
    )
    mgr = AudioSourceManager(cfg)
    d_left = np.array([-0.7, 0.0, 0.7])
    d_right = np.array([0.7, 0.0, 0.7])
    d_front = np.array([0.0, 0.0, 1.0])

    # t=0.0: tentative tracks created (not yet candidates)
    r0 = mgr.update([SourceDetection(d_left, stream_id="sA"), SourceDetection(d_right, stream_id="sB")], t=0.0)
    assert len(r0.new_source_ids) == 2
    sid_a, sid_b = r0.new_source_ids
    assert not mgr.candidate_arrays()["cand_mask"].any()

    # t=0.5: detections arrive in reversed order -> Hungarian keeps identities & slots
    r1 = mgr.update([SourceDetection(d_right, stream_id="sB"), SourceDetection(d_left, stream_id="sA")], t=0.5)
    assert set(r1.confirmed_source_ids) == {sid_a, sid_b}
    tr_a, tr_b = mgr.get_by_source_id(sid_a), mgr.get_by_source_id(sid_b)
    assert tr_a is not None and tr_b is not None
    assert tr_a.stream_id == "sA" and tr_b.stream_id == "sB"
    assert tr_a.candidate_index != tr_b.candidate_index
    mgr.set_active_source(sid_a)

    # Head-motion prediction sanity: turning right (+omega_y in +y-up frame? Check Rodrigues directly)
    omega = np.array([0.0, 0.5, 0.0])
    d_pred = predict_direction_under_head_motion(d_front, omega, dt=0.4)
    assert math.isclose(angle_deg(d_front, d_pred), math.degrees(0.2), abs_tol=1e-4)

    # t=1.0: sid_a disappears -> COASTING, confidence decays
    r2 = mgr.update([SourceDetection(d_right, stream_id="sB")], t=1.0)
    assert sid_a in r2.coasting_source_ids
    arr2 = mgr.candidate_arrays(t=1.0)
    conf_a_coast = float(arr2["doa_conf"][tr_a.candidate_index])
    assert 0.0 < conf_a_coast < 1.0

    # t=2.0: sid_a exceeds max_coast_sec -> DELETED, active_source_disappeared reported
    r3 = mgr.update([SourceDetection(d_right, stream_id="sB")], t=2.0)
    assert sid_a in r3.deleted_source_ids
    assert r3.active_source_disappeared == sid_a
    assert mgr.active_source_id is None
    assert mgr.get_by_source_id(sid_a) is None
    assert not bool(mgr.candidate_arrays(t=2.0)["cand_mask"][tr_a.candidate_index])

    # Stale tentative pruning
    r4 = mgr.update([SourceDetection(d_right, stream_id="sB"), SourceDetection(d_front, stream_id="sC")], t=2.5)
    assert len(r4.new_source_ids) == 1
    sid_c = r4.new_source_ids[0]
    assert mgr.get_by_source_id(sid_c).state == TrackState.TENTATIVE
    mgr.update([SourceDetection(d_right, stream_id="sB")], t=3.0)
    r6 = mgr.update([SourceDetection(d_right, stream_id="sB")], t=3.5)
    assert sid_c in r6.deleted_source_ids


def test_temperature_calibration_and_backward_compat_state_dict() -> None:
    torch.manual_seed(0)
    model = DynamicCandidateAADNet(use_imu_encoder=False)
    assert math.isclose(model.get_temperature(), 1.0)

    with pytest.raises(ValueError):
        model.set_temperature(0.0)
    with pytest.raises(ValueError):
        model.set_temperature(-1.0)

    # Overconfident logits -> fitted T should be > 1.0
    n = 200
    y = torch.randint(0, 4, (n,))
    lg = torch.randn(n, 4) * 0.5
    lg[torch.arange(n), y] += 0.6
    lg = lg * 5.0
    t_fit = model.fit_temperature(lg, y)
    assert t_fit > 1.2
    assert math.isclose(model.get_temperature(), t_fit, rel_tol=1e-6)

    # Backward compat: loading a legacy state_dict without `temperature` defaults to 1.0
    legacy_sd = {k: v.clone() for k, v in model.state_dict().items() if k != "temperature"}
    model2 = DynamicCandidateAADNet(use_imu_encoder=False)
    model2.set_temperature(3.5)
    model2.load_state_dict(legacy_sd, strict=True)
    assert math.isclose(model2.get_temperature(), 1.0)


def test_script62_zero_kl_teacher_and_reporting(tmp_path: Path) -> None:
    m62 = _load_script62()
    src_text = (REPO_ROOT / "scripts" / "62_dynamic_candidate_aad_train.py").read_text(encoding="utf-8")
    assert "z36[" not in src_text
    assert "teacher_logits" not in inspect.signature(m62.run_dynamic_candidate_training).parameters
    assert "teacher_lg" not in inspect.signature(m62._permute_and_augment_batch).parameters
    assert "oracle" in m62.DOA_SOURCE_LABEL.lower()

    ea, rel, y, s_w, f_w, hi, folds = m62._build_synthetic_inputs(n_win=100, n_cand=4, seed=5)
    content_ids = np.repeat(np.arange(20), 5)
    subject_ids = np.tile(np.arange(5), 20)
    has_gaze_w = np.ones(len(y), dtype=bool)
    has_gaze_w[::10] = False
    summary = m62.run_dynamic_candidate_training(
        ea_logits=ea, rel_feats=rel, y_all=y, folds=folds, out_dir=tmp_path / "s62",
        imu_slow=s_w, imu_fast=f_w, has_imu=hi, epochs=2,
        content_ids=content_ids, subject_ids=subject_ids, has_gaze_w=has_gaze_w,
        n_boot=200,
    )
    assert summary["temperature_fit_split"] == ["calibration_gidx"]
    assert all(t > 0.0 for t in summary["temperature_per_fold"].values())
    boot = summary["bootstrap_acc_ea_plus_gaze_plus_imu"]
    assert "content_clustered" in boot and "subject_clustered" in boot
    assert boot["content_clustered"]["n_clusters"] == 20
    assert boot["subject_clustered"]["n_clusters"] == 5
    miss = summary["missingness_audit"]
    assert miss is not None and math.isclose(miss["has_gaze_w_frac"], 0.9, abs_tol=1e-6)
    assert (tmp_path / "s62" / "dynamic_candidate_summary.json").exists()
    loaded = json.loads((tmp_path / "s62" / "dynamic_candidate_summary.json").read_text(encoding="utf-8"))
    assert "teacher_policy" in loaded


def test_gaze_free_imu_16ch_and_masking() -> None:
    from src.preprocessing.candidate_relative_geometry import (
        azimuth_deg_to_head_unit_vec,
        compute_candidate_relative_features,
    )

    m62 = _load_script62()
    bsz, t_len, k_max = 4, 64, 5
    g_dir = torch.zeros((bsz, t_len, 3))
    g_val = torch.zeros((bsz, t_len))  # zero gaze!
    c_dirs = azimuth_deg_to_head_unit_vec(torch.tensor([-67.5, -22.5, 22.5, 67.5, 0.0])).unsqueeze(0).expand(bsz, -1, -1)
    doa_c = torch.ones((bsz, k_max))
    gyro = torch.zeros((bsz, t_len, 3))
    gyro[:, :, 1] = 0.8  # horizontal yaw rate omega_y
    acc = torch.zeros((bsz, t_len, 3))
    imu_v = torch.ones((bsz, t_len))
    mask = torch.tensor([[True, True, True, True, False]] * bsz)

    rf16 = compute_candidate_relative_features(
        g_dir, g_val, c_dirs, doa_c,
        imu_gyro_head=gyro, imu_acc_head=acc, imu_valid=imu_v,
        cand_mask=mask, include_gaze_free_yaw=True,
    )
    assert rf16.shape == (bsz, k_max, 16)
    assert torch.all(rf16[:, 4, :] == 0.0)
    # Channel 14 (imu_yaw_toward_cand) is non-zero even when gaze is zero
    assert torch.all(rf16[:, 0, 14].abs() > 0.1)

    masked_imu_only = m62._mask_rel_modality(rf16, keep_gaze=False, keep_imu=True, keep_doa=True)
    assert torch.all(masked_imu_only[:, :, :8] == 0.0)
    assert torch.all(masked_imu_only[:, 0, 14].abs() > 0.1)

    net16 = DynamicCandidateAADNet(rel_dim=16, use_imu_encoder=False)
    out = net16(rel_feats=rf16, ea_logits=torch.zeros((bsz, k_max)), cand_mask=mask)
    assert out["probs"].shape == (bsz, k_max)
    assert torch.allclose(out["probs"].sum(dim=1), torch.ones(bsz), atol=1e-5)
