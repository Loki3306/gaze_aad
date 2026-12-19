"""Tests for fast CPU TorchScript inference wrappers (`src/deployment/fast_cpu_inference.py`)."""

from __future__ import annotations

import pytest
import torch

from src.data.imu_sequence_builder import FAST_CHANNELS, SLOW_CHANNELS
from src.deployment.fast_cpu_inference import (
    FastCPUCrossModalWrapper,
    FastCPUGammatoneWrapper,
    FastCPUSwitchGRUWrapper,
    compile_fast_cpu_crossmodal,
    compile_fast_cpu_gammatone,
    compile_fast_cpu_switch_gru,
)
from src.deployment.v2_ensemble_loader import (
    CrossModalEnsemble,
    GammatoneOnsetEnsemble,
    SwitchGRUEnsemble,
)
from src.models.causal_switch_gru import CausalSwitchGRUHead
from src.models.cross_modal_dynamic_aad import CrossModalDynamicAADNet
from src.models.gammatone_onset_aad import GammatoneOnsetAADNet


@pytest.mark.parametrize("n_cand", [2, 4])
def test_fast_cpu_gammatone_parity_and_candidates(n_cand: int) -> None:
    torch.manual_seed(42)
    models = [GammatoneOnsetAADNet().eval() for _ in range(2)]
    eager = GammatoneOnsetEnsemble(models)
    fast = compile_fast_cpu_gammatone(models)
    assert isinstance(fast, FastCPUGammatoneWrapper)
    assert fast.is_traced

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


@pytest.mark.parametrize("n_cand", [2, 4])
@pytest.mark.parametrize("use_cand_mask", [False, True])
def test_fast_cpu_crossmodal_parity_and_candidates(n_cand: int, use_cand_mask: bool) -> None:
    torch.manual_seed(123)
    models = [CrossModalDynamicAADNet(use_switch_head=True).eval() for _ in range(2)]
    eager = CrossModalEnsemble(models)
    fast = compile_fast_cpu_crossmodal(models)
    assert isinstance(fast, FastCPUCrossModalWrapper)
    assert fast.is_traced

    # Property parity
    assert fast.rel_dim == eager.rel_dim
    assert fast.use_switch_head == eager.use_switch_head
    assert fast.rel_tcn is eager.rel_tcn
    assert fast.imu_rel_tcn is eager.imu_rel_tcn
    assert abs(fast.get_temperature() - eager.get_temperature()) < 1e-6

    rf = torch.randn(1, n_cand, 14)
    rf[:, :, 11:14] = 0.85
    rff = torch.randn(1, n_cand, 14)
    rff[:, :, 11:14] = 0.85
    kw: dict[str, torch.Tensor] = {
        "rel_feats": rf,
        "ea_logits": torch.randn(1, n_cand),
        "rel_seq": torch.randn(1, n_cand, 11, 160),
        "imu_rel_seq": torch.randn(1, n_cand, 8, 160),
        "imu_slow": torch.randn(1, 160, len(SLOW_CHANNELS)),
        "imu_fast": torch.randn(1, 64, len(FAST_CHANNELS)),
        "has_imu": torch.ones(1, dtype=torch.bool),
        "ea_logits_mh": torch.randn(1, n_cand, 3),
        "rel_feats_fast": rff,
    }
    if use_cand_mask:
        cm = torch.ones(1, n_cand, dtype=torch.bool)
        if n_cand == 4:
            cm[:, -1] = False
        kw["cand_mask"] = cm

    with torch.no_grad():
        e_out = eager(**kw)
        f_out = fast(**kw)

    expected_keys = ("logits", "probs", "alpha_gaze", "alpha_imu", "alpha_ea", "s_gaze", "s_imu", "switch_prob")
    for k in expected_keys:
        assert k in f_out, f"Missing key {k}"
        diff = (f_out[k] - e_out[k]).abs().max().item()
        assert diff < 1e-3, f"Key {k} diff={diff}"


def test_fast_cpu_crossmodal_missing_modality_fallback() -> None:
    torch.manual_seed(7)
    models = [CrossModalDynamicAADNet(use_switch_head=True).eval()]
    eager = CrossModalEnsemble(models)
    fast = compile_fast_cpu_crossmodal(models)

    rf = torch.randn(1, 2, 14)
    rf[:, :, 11] = 0.0  # missing gaze
    rf[:, :, 13] = 0.0  # missing imu
    kw = {
        "rel_feats": rf,
        "ea_logits": torch.randn(1, 2),
        "rel_seq": torch.randn(1, 2, 11, 160),
        "imu_rel_seq": torch.randn(1, 2, 8, 160),
        "imu_slow": torch.randn(1, 160, len(SLOW_CHANNELS)),
        "imu_fast": torch.randn(1, 64, len(FAST_CHANNELS)),
        "has_imu": torch.zeros(1, dtype=torch.bool),
        "ea_logits_mh": torch.randn(1, 2, 3),
        "rel_feats_fast": rf,
    }
    with torch.no_grad():
        e_out = eager(**kw)
        f_out = fast(**kw)
        assert (f_out["logits"] - e_out["logits"]).abs().max().item() < 1e-5
        assert (f_out["s_gaze"] - e_out["s_gaze"]).abs().max().item() < 1e-5
        assert (f_out["s_imu"] - e_out["s_imu"]).abs().max().item() < 1e-5


@pytest.mark.parametrize("n_cand", [2, 4])
@pytest.mark.parametrize("use_cand_mask", [False, True])
def test_fast_cpu_switch_gru_parity_and_candidates(n_cand: int, use_cand_mask: bool) -> None:
    torch.manual_seed(99)
    models = [CausalSwitchGRUHead().eval() for _ in range(2)]
    eager = SwitchGRUEnsemble(models)
    fast = compile_fast_cpu_switch_gru(models)
    assert isinstance(fast, FastCPUSwitchGRUWrapper)
    assert fast.is_traced

    cm = torch.ones(1, n_cand, dtype=torch.bool) if use_cand_mask else None
    if cm is not None and n_cand == 4:
        cm[:, -1] = False

    h_e = None
    h_f = None
    with torch.no_grad():
        for _ in range(4):
            x = torch.randn(1, n_cand, 9)
            out_e, h_e = eager.step(x, h_prev=h_e, cand_mask=cm)
            out_f, h_f = fast.step(x, h_prev=h_f, cand_mask=cm)
            assert (out_f["logits"] - out_e["logits"]).abs().max().item() < 1e-3
            assert (out_f["probs"] - out_e["probs"]).abs().max().item() < 1e-3
            assert (out_f["switch_prob"] - out_e["switch_prob"]).abs().max().item() < 1e-3
            assert (h_f - h_e).abs().max().item() < 1e-3
