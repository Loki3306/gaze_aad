"""Automated invariance, fallback, audio controller, and smoke tests for Dynamic Candidate AAD."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest
import torch

from src.deployment.audio_controller import (
    AudioControllerConfig,
    ConfidenceAwareAudioController,
    compute_si_sdr_db,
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


@pytest.mark.parametrize("n_cand", [2, 3, 4, 6])
def test_candidate_permutation_equivariance(n_cand: int) -> None:
    torch.manual_seed(0)
    bsz, t_len = 3, 64
    g = torch.randn(bsz, t_len, 3)
    g = g / torch.linalg.norm(g, dim=-1, keepdim=True).clamp(min=1e-6)
    gv = torch.ones(bsz, t_len)
    c_dirs = torch.randn(bsz, n_cand, 3)
    c_dirs = c_dirs / torch.linalg.norm(c_dirs, dim=-1, keepdim=True).clamp(min=1e-6)
    doa_c = torch.rand(bsz, n_cand) * 0.8 + 0.2
    ea = torch.randn(bsz, n_cand)

    rel = compute_candidate_relative_features(g, gv, c_dirs, doa_c)
    model = DynamicCandidateAADNet(rel_dim=rel.shape[-1], imu_in_ch=0)
    model.eval()

    with torch.no_grad():
        out1 = model(rel_feats=rel, ea_logits=ea)["probs"]

    perm = torch.randperm(n_cand)
    rel_p = compute_candidate_relative_features(g, gv, c_dirs[:, perm], doa_c[:, perm])
    with torch.no_grad():
        out2 = model(rel_feats=rel_p, ea_logits=ea[:, perm])["probs"]

    assert torch.max(torch.abs(out1[:, perm] - out2)).item() < 1e-5


def test_global_so3_rotation_invariance() -> None:
    torch.manual_seed(7)
    bsz, n_cand, t_len = 2, 4, 64
    g = torch.randn(bsz, t_len, 3)
    g = g / torch.linalg.norm(g, dim=-1, keepdim=True).clamp(min=1e-6)
    gv = torch.ones(bsz, t_len)
    c_dirs = azimuth_deg_to_head_unit_vec(torch.tensor([-67.5, -22.5, 22.5, 67.5])).unsqueeze(0).expand(bsz, -1, -1)
    doa_c = torch.ones(bsz, n_cand)
    imu_w = torch.randn(bsz, t_len, 3)
    imu_v = torch.ones(bsz, t_len)
    ea = torch.randn(bsz, n_cand)

    rel1 = compute_candidate_relative_features(g, gv, c_dirs, doa_c, imu_gyro_head=imu_w, imu_valid=imu_v)

    # Apply random 3D SO(3) rotation to gaze, candidate directions, and angular velocity together
    q, r = torch.linalg.qr(torch.randn(3, 3))
    q = q * torch.sign(torch.diag(r)).unsqueeze(0)
    if torch.linalg.det(q) < 0:
        q[:, 0] *= -1.0

    g_rot = torch.matmul(g, q.T)
    c_rot = torch.matmul(c_dirs, q.T)
    w_rot = torch.matmul(imu_w, q.T)
    rel2 = compute_candidate_relative_features(g_rot, gv, c_rot, doa_c, imu_gyro_head=w_rot, imu_valid=imu_v)

    assert torch.max(torch.abs(rel1 - rel2)).item() < 1e-4

    model = DynamicCandidateAADNet(rel_dim=rel1.shape[-1], imu_in_ch=0)
    model.eval()
    with torch.no_grad():
        p1 = model(rel_feats=rel1, ea_logits=ea)["probs"]
        p2 = model(rel_feats=rel2, ea_logits=ea)["probs"]
    assert torch.max(torch.abs(p1 - p2)).item() < 1e-4


def test_graceful_no_doa_and_no_gaze_fallback() -> None:
    torch.manual_seed(3)
    bsz, n_cand, t_len = 2, 4, 32
    g = torch.randn(bsz, t_len, 3)
    g = g / torch.linalg.norm(g, dim=-1, keepdim=True).clamp(min=1e-6)
    c_dirs = azimuth_deg_to_head_unit_vec(torch.tensor([-60.0, -15.0, 15.0, 60.0])).unsqueeze(0).expand(bsz, -1, -1)
    ea = torch.tensor([[1.2, -0.3, 0.1, -1.0], [-0.5, 0.8, 0.2, -0.5]])

    model = DynamicCandidateAADNet(imu_in_ch=0)
    model.eval()

    # No DOA -> alpha must be exact 0 and logits must equal s_ea
    rel_no_doa = compute_candidate_relative_features(g, torch.ones(bsz, t_len), c_dirs, torch.zeros(bsz, n_cand))
    with torch.no_grad():
        out_nd = model(rel_feats=rel_no_doa, ea_logits=ea)
    assert torch.all(out_nd["alpha"] == 0.0)
    assert torch.allclose(out_nd["logits"], out_nd["s_ea"])

    # No Gaze -> alpha must be exact 0 and logits must equal s_ea
    rel_no_gaze = compute_candidate_relative_features(g, torch.zeros(bsz, t_len), c_dirs, torch.ones(bsz, n_cand))
    with torch.no_grad():
        out_ng = model(rel_feats=rel_no_gaze, ea_logits=ea)
    assert torch.all(out_ng["alpha"] == 0.0)
    assert torch.allclose(out_ng["logits"], out_ng["s_ea"])


def test_ref_c_pure_candidate_coupling_variable_k() -> None:
    torch.manual_seed(11)
    model = RefCAADModel(eeg_backbone="ref_c", D_common=8, audio_n_bands=8, n_eeg_ch=6)
    model.eval()
    eeg = torch.randn(2, 640, 6)
    aud_3 = [torch.randn(2, 640, 8) for _ in range(3)]
    with torch.no_grad():
        lg_3 = model.forward_candidate_coupling(eeg, aud_3)
    assert lg_3.shape == (2, 3)

    # Permuting audio candidates permutes pure coupling logits identically
    perm = [2, 0, 1]
    with torch.no_grad():
        lg_3_perm = model.forward_candidate_coupling(eeg, [aud_3[i] for i in perm])
    assert torch.max(torch.abs(lg_3[:, perm] - lg_3_perm)).item() < 1e-5


def test_audio_controller_safety_and_si_sdr_gain() -> None:
    ctrl = ConfidenceAwareAudioController(
        AudioControllerConfig(n_candidates=4, min_margin=0.15, hysteresis_updates=2, safety_peak=0.90)
    )
    # Uniform probs -> fallback to 1.0 linear gains
    st_low = ctrl.update_attention(np.array([0.25, 0.25, 0.25, 0.25]))
    assert st_low["confident"] is False
    assert np.allclose(st_low["target_gains_lin"], 1.0)

    # Confident updates on speaker 1 -> EMA + hysteresis activates boost on speaker 1
    ctrl.update_attention(np.array([0.05, 0.85, 0.05, 0.05]))
    ctrl.update_attention(np.array([0.05, 0.85, 0.05, 0.05]))
    st_hi = ctrl.update_attention(np.array([0.05, 0.85, 0.05, 0.05]))
    assert st_hi["confident"] is True
    assert st_hi["active_target"] == 1

    # Loud frame must be softly capped below safety_peak
    loud = np.ones((4, 320), dtype=np.float64) * 5.0
    out = ctrl.process_audio_frame(loud)
    assert float(np.max(np.abs(out))) <= 0.90 + 1e-6

    # Adapter step smoke
    rel = torch.zeros(1, 4, 10)
    ea = torch.tensor([[0.0, 2.0, 0.0, 0.0]])
    adapter = DynamicCandidateRollingAdapter(DynamicCandidateAADNet(), ctrl, device=torch.device("cpu"))
    step = adapter.step_selector(rel_feats=rel, ea_logits=ea)
    assert step["probs"].shape == (4,)

    # SI-SDR sanity
    sig = np.sin(np.linspace(0, 20, 1000))
    assert compute_si_sdr_db(sig * 2.0, sig) > 30.0


def test_scripts_62_and_63_synthetic_smoke(tmp_path: Path) -> None:
    m62 = _load_mod("m62_smoke", "scripts/62_dynamic_candidate_aad_train.py")
    m63 = _load_mod("m63_smoke", "scripts/63_product_audio_benchmark.py")

    ea, rel, y, folds = m62._build_synthetic_inputs(n_win=100, n_cand=4)
    out_dir = tmp_path / "dyn_train"
    s62 = m62.run_dynamic_candidate_training(
        ea_logits=ea, rel_feats=rel, y_all=y, folds=folds, out_dir=out_dir, epochs=3
    )
    assert (out_dir / "dynamic_candidate_oof.npz").exists()
    assert s62["acc_dynamic_spatial_fused"] > 0.50

    with np.load(out_dir / "dynamic_candidate_oof.npz", allow_pickle=False) as z:
        s63 = m63.benchmark_controller_on_predictions(z["probs_full"], z["y_all"])
    assert s63["si_sdr_gain_db"] > 0.0
    assert s63["max_output_peak"] <= s63["safety_peak_limit"] + 1e-6
