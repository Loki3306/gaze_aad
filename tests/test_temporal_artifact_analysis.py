"""Automated unit and CPU smoke tests for CONF-003 temporal artifact attribution."""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.evaluation.temporal_artifact_analysis import (
    assert_model_parameters_unchanged,
    compute_temporal_centering_stats,
    crop_extended_output,
    crop_to_center,
    decompose_coupling_correlations,
    extend_input_context,
    inspect_dilated_encoder_layers,
    keep_edges_only_constant_center,
    make_temporally_constant,
    paired_delta_group_bootstrap,
    score_coupling_condition,
    score_coupling_stable,
    snapshot_model_parameters,
    suppress_edges_with_center_mean,
    verify_intervention_invariance,
)
from src.models.maestro_classification import CouplingHead
from src.models.wave1_aad import Wave1AADModel


def _load_script(script_name: str, mod_name: str):
    p = REPO_ROOT / "scripts" / script_name
    spec = importlib.util.spec_from_file_location(mod_name, p)
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(mod)
    return mod


# 1. Temporal centering removes constant per-channel embedding offsets.
def test_temporal_centering_removes_constant_per_channel_offsets():
    rng = np.random.default_rng(1)
    base = rng.normal(size=(6, 128, 8))
    offsets = rng.normal(loc=50.0, scale=20.0, size=(6, 1, 8))
    shifted = base + offsets

    st_base = compute_temporal_centering_stats(base, receptive_field=15)
    st_shift = compute_temporal_centering_stats(shifted, receptive_field=15)

    assert st_shift["raw_overall_rms"] > st_base["raw_overall_rms"] + 10.0
    assert st_shift["centered_overall_rms"] == pytest.approx(st_base["centered_overall_rms"], abs=1e-10)
    assert st_shift["centered_edge_rms"] == pytest.approx(st_base["centered_edge_rms"], abs=1e-10)
    assert st_shift["centered_center_rms"] == pytest.approx(st_base["centered_center_rms"], abs=1e-10)
    assert np.allclose(st_shift["centered_rms_profile"], st_base["centered_rms_profile"], atol=1e-10)


# 2. Constant temporal embedding produces zero centred Pearson correlation.
def test_constant_temporal_embedding_produces_zero_centered_pearson_corr():
    torch.manual_seed(2)
    head = CouplingHead(d_common=16)
    z = torch.randn(8, 128, 16)
    z_const = make_temporally_constant(z)
    audio = [torch.randn(8, 128, 16) for _ in range(4)]
    labels = np.array([0, 1, 2, 3, 0, 1, 2, 3], dtype=np.int64)

    for ak in audio:
        c = head.corr(z_const, ak)
        assert float(c.abs().max().item()) <= 1e-6

    sc_raw = score_coupling_condition(head, z_const, audio, labels)
    assert float(np.max(np.abs(sc_raw["couple_logits"]))) <= 1e-3

    sc = score_coupling_stable(head, z_const, audio, labels)
    assert float(np.max(np.abs(sc["couple_logits"]))) == 0.0
    assert sc["coupling_only_acc"] == pytest.approx(0.25)

    # Regression: T=640 with non-dyadic constant 0.3 and high temperature yields exact 0.0 under stable Pearson
    head_hi = CouplingHead(d_common=16, init_tau=0.01)
    z_640_const = make_temporally_constant(torch.full((8, 640, 16), 0.3))
    aud_640 = [torch.randn(8, 640, 16) for _ in range(4)]
    sc_hi_raw = score_coupling_condition(head_hi, z_640_const, aud_640, labels)
    assert float(np.max(np.abs(sc_hi_raw["couple_logits"]))) <= 1e-3
    sc_hi = score_coupling_stable(head_hi, z_640_const, aud_640, labels)
    assert float(np.max(np.abs(sc_hi["couple_logits"]))) == 0.0
    assert sc_hi["coupling_only_acc"] == pytest.approx(0.25)


# 3. Edge suppression preserves the expected tensor shape.
def test_edge_suppression_preserves_shape_and_replaces_edges():
    z = torch.randn(5, 640, 16)
    bw = 31
    z_sup = suppress_edges_with_center_mean(z, bw=bw)
    z_edge = keep_edges_only_constant_center(z, bw=bw)

    assert z_sup.shape == (5, 640, 16)
    assert z_edge.shape == (5, 640, 16)
    expected_c_mean = z[:, bw:-bw, :].mean(dim=1, keepdim=True)
    assert torch.allclose(z_sup[:, :bw, :], expected_c_mean.expand(-1, bw, -1))
    assert torch.allclose(z_sup[:, -bw:, :], expected_c_mean.expand(-1, bw, -1))
    assert torch.allclose(z_sup[:, bw:-bw, :], z[:, bw:-bw, :])
    assert torch.allclose(z_edge[:, :bw, :], z[:, :bw, :])
    assert torch.allclose(z_edge[:, bw:-bw, :], expected_c_mean.expand(-1, 640 - 2 * bw, -1))


# 4. Centre cropping applies identical indices to EEG and audio embeddings.
def test_centre_cropping_applies_identical_indices_to_eeg_and_audio():
    n_t, bw = 640, 31
    idx_trace = torch.arange(n_t, dtype=torch.float32).view(1, n_t, 1).repeat(3, 1, 4)
    aud_trace = torch.arange(n_t, dtype=torch.float32).view(1, n_t, 1).repeat(3, 1, 4)

    z_c = crop_to_center(idx_trace, bw=bw)
    a_c = crop_to_center(aud_trace, bw=bw)

    assert z_c.shape == (3, 640 - 2 * bw, 4)
    assert torch.equal(z_c, a_c)
    assert float(z_c[0, 0, 0].item()) == float(bw)
    assert float(z_c[0, -1, 0].item()) == float(n_t - bw - 1)


# 5. Edge and central numerator contributions sum to the full numerator.
def test_edge_and_central_numerators_sum_to_full_numerator():
    torch.manual_seed(5)
    head = CouplingHead(d_common=16)
    z = torch.randn(10, 128, 16)
    audio = [torch.randn(10, 128, 16) for _ in range(4)]
    labels = np.random.default_rng(5).integers(0, 4, size=10)

    dec = decompose_coupling_correlations(head, z, audio, labels, bw=31)
    assert dec["numerator_additivity_max_diff"] <= 1e-10
    assert dec["logit_additivity_max_diff"] <= 1e-10


# 6. Correlation calculation matches the existing CouplingHead implementation.
def test_correlation_decomposition_matches_coupling_head():
    torch.manual_seed(6)
    head = CouplingHead(d_common=16)
    z = torch.randn(12, 192, 16)
    audio = [torch.randn(12, 192, 16) for _ in range(4)]
    labels = np.random.default_rng(6).integers(0, 4, size=12)

    dec = decompose_coupling_correlations(head, z, audio, labels, bw=31)
    sc = score_coupling_condition(head, z, audio, labels)
    assert dec["corr_match_max_diff"] <= 1e-5
    assert sc["head_parity_max_diff"] <= 1e-6
    assert dec["full_acc"] == pytest.approx(sc["coupling_only_acc"])


# 7. Extended-context cropping preserves the expected 640 time samples.
def test_extended_context_cropping_preserves_640_samples():
    x = torch.randn(4, 640, 6)
    for mode in ("zeros", "reflect", "replicate"):
        x_ext = extend_input_context(x, bw=31, mode=mode)
        assert x_ext.shape == (4, 702, 6)
        x_back = crop_extended_output(x_ext, bw=31, orig_len=640)
        assert x_back.shape == (4, 640, 6)
        assert torch.equal(x_back, x)


# 8. Candidate-slot ordering and labels remain unchanged.
# 9. Every intervention uses identical audio except explicit audio manipulations.
def test_candidate_slot_labels_and_audio_invariance_in_conf003_encoding():
    s22 = _load_script("22_run_conf003_temporal_artifact.py", "conf003_s22_a")
    torch.manual_seed(8)
    model = Wave1AADModel(n_eeg_ch=6)
    model.eval()

    n_tot, n_t, k_cands = 8, 128, 4
    eeg = torch.randn(n_tot, n_t, 6)
    cands = torch.randn(n_tot, k_cands, n_t, 1)
    labels = torch.randint(0, k_cands, (n_tot,))
    perms = torch.stack([torch.randperm(k_cands) for _ in range(n_tot)], dim=0)

    class DummySplitGPU:
        def __init__(self):
            self.N = n_tot
            self.K = k_cands
            self.T = n_t
            self.device = torch.device("cpu")
            self.eeg = eeg
            self.eval_cands = cands

        def iter_eval_batches(self, batch_size: int):
            for s0 in range(0, self.N, batch_size):
                s1 = min(self.N, s0 + batch_size)
                yield (
                    self.eeg[s0:s1],
                    None,
                    None,
                    None,
                    [self.eval_cands[s0:s1, k] for k in range(self.K)],
                    labels[s0:s1],
                    perms[s0:s1],
                    None,
                    None,
                )

    enc = s22._encode_split_modalities(model, DummySplitGPU(), bw_ext=16, seed=42, batch_size=4)
    assert enc["audio_max_abs_diff"] == 0.0
    assert enc["spk_of_slot_max_abs_diff"] == 0.0
    assert np.array_equal(enc["labels"], labels.numpy())
    assert np.array_equal(enc["spk_of_slot"], perms.numpy())


# 10. Frozen model parameters remain unchanged before and after the experiment.
def test_frozen_model_parameters_unchanged_and_drift_detected():
    torch.manual_seed(10)
    model = Wave1AADModel(n_eeg_ch=6)
    snap = snapshot_model_parameters(model)

    x_r = torch.randn(3, 128, 6)
    x_z = torch.zeros_like(x_r)
    rows, _ = inspect_dilated_encoder_layers(
        model.e0_base.encoders["eeg"],
        x_r,
        x_z,
        proj=model.e0_base.projs["eeg"],
        modality_name="eeg",
    )
    assert len(rows) > 0
    assert assert_model_parameters_unchanged(model, snap) == 0.0

    # Deliberately mutate one parameter and verify drift check fails
    with torch.no_grad():
        model.e0_base.projs["eeg"].bias[0] += 1e-5
    with pytest.raises(AssertionError):
        assert_model_parameters_unchanged(model, snap)


# 11. Paired bootstrap samples content groups, not individual windows.
def test_paired_bootstrap_samples_content_groups_not_windows():
    # Single group: every group-level bootstrap sample is identical -> zero CI width
    vc_1g = np.array([1.0, 0.0, 1.0, 1.0, 0.0, 0.0])
    vr_1g = np.array([0.0, 0.0, 1.0, 0.0, 1.0, 0.0])
    grp_1g = np.array(["eval_001"] * 6)
    res_1g = paired_delta_group_bootstrap(vc_1g, vr_1g, grp_1g, n_boot=100, seed=42)
    assert res_1g["n_groups"] == 1
    assert res_1g["ci_low"] == pytest.approx(res_1g["delta"])
    assert res_1g["ci_high"] == pytest.approx(res_1g["delta"])

    # Multiple distinct content groups
    vc_mg = np.array([1.0, 1.0, 0.0, 0.0, 1.0, 0.0])
    vr_mg = np.array([0.0, 0.0, 0.0, 1.0, 0.0, 0.0])
    grp_mg = np.array(["g1", "g1", "g2", "g2", "g3", "g3"])
    res_mg = paired_delta_group_bootstrap(vc_mg, vr_mg, grp_mg, n_boot=100, seed=42)
    assert res_mg["n_groups"] == 3
    assert res_mg["ci_low"] <= res_mg["delta"] <= res_mg["ci_high"]


# 12. Invariance-check tests detect deliberate tensor mutations (direct + CONF-002 runner).
def test_invariance_checks_detect_deliberate_mutations_including_conf002():
    ref_aud = [torch.randn(4, 64, 1) for _ in range(4)]
    ref_aud_stack = torch.stack([a.clone() for a in ref_aud], dim=1)
    ref_spk = torch.tensor([[0, 1, 2, 3]] * 4, dtype=torch.long)

    good_aud_map = {
        "real_eeg": [a.clone() for a in ref_aud],
        "zero_eeg": [a.clone() for a in ref_aud],
        "mismatched_audio": [torch.roll(a.clone(), shifts=1, dims=0) for a in ref_aud],
    }
    good_spk_map = {k: ref_spk.clone() for k in good_aud_map}
    res = verify_intervention_invariance(ref_aud_stack, ref_spk, good_aud_map, good_spk_map)
    assert res["audio_max_abs_diff"] == 0.0
    assert res["spk_of_slot_max_abs_diff"] == 0.0
    assert res["mismatched_audio_max_abs_diff"] > 0.0

    # Mutate zero_eeg audio -> must fail
    bad_aud_map = {k: [t.clone() for t in v] for k, v in good_aud_map.items()}
    bad_aud_map["zero_eeg"][0][0, 0, 0] += 0.01
    with pytest.raises(AssertionError, match="Reference audio mutated"):
        verify_intervention_invariance(ref_aud_stack, ref_spk, bad_aud_map, good_spk_map)

    # Mutate spk_of_slot -> must fail
    bad_spk_map = {k: v.clone() for k, v in good_spk_map.items()}
    bad_spk_map["real_eeg"][0, 0] = 3
    with pytest.raises(AssertionError, match="spk_of_slot mutated"):
        verify_intervention_invariance(ref_aud_stack, ref_spk, good_aud_map, bad_spk_map)

    # Un-shifted mismatched_audio -> must fail
    unshifted_map = {k: [t.clone() for t in v] for k, v in good_aud_map.items()}
    unshifted_map["mismatched_audio"] = [a.clone() for a in ref_aud]
    with pytest.raises(AssertionError, match="Expected 'mismatched_audio' audio to differ"):
        verify_intervention_invariance(ref_aud_stack, ref_spk, unshifted_map, good_spk_map)

    # Also test CONF-002 _evaluate_paired_interventions hook catches deliberate audio mutation
    s21 = _load_script("21_run_conf002_forensic.py", "conf002_s21_mut")
    model = Wave1AADModel(n_eeg_ch=6)

    class TinySplit:
        N = 4
        K = 4
        device = torch.device("cpu")
        eeg = torch.randn(4, 64, 6)
        eval_cands = torch.randn(4, 4, 64, 1)

        def iter_eval_batches(self, _bs):
            yield (
                self.eeg,
                None,
                None,
                None,
                [self.eval_cands[:, k] for k in range(4)],
                torch.tensor([0, 1, 2, 3]),
                ref_spk.clone(),
                None,
                None,
            )

    def _mutate_zero_aud(aud_map, _spk_map):
        aud_map["zero_eeg"][1][0, 0, 0] += 0.5

    with pytest.raises(AssertionError, match="Reference audio mutated"):
        s21._evaluate_paired_interventions(model, TinySplit(), input_hook=_mutate_zero_aud)


# 13. The CPU smoke test creates every required output.
def test_conf003_end_to_end_cpu_smoke_creates_all_outputs(tmp_path, monkeypatch):
    s22 = _load_script("22_run_conf003_temporal_artifact.py", "conf003_s22_smoke")
    torch.manual_seed(42)

    base_dir = tmp_path / "ref_b"
    base_dir.mkdir()
    model = Wave1AADModel(n_eeg_ch=6)
    torch.save(model.state_dict(), base_dir / "fold_01.pt")

    n_tot, n_t, k_cands = 10, 128, 4
    eeg = torch.randn(n_tot, n_t, 6)
    cands = torch.randn(n_tot, k_cands, n_t, 1)
    labels = torch.randint(0, k_cands, (n_tot,))
    perms = torch.stack([torch.randperm(k_cands) for _ in range(n_tot)], dim=0)
    win_content = np.array([f"eval_{i // 2:03d}" for i in range(n_tot)], dtype=object)
    win_subjects = np.array([1, 1, 2, 2, 3, 3, 1, 2, 3, 4], dtype=np.int64)

    class FakeSplitGPU:
        def __init__(self, _data, _bank, idx, device, train=False):
            idx_t = torch.as_tensor(idx, dtype=torch.long)
            self.N = len(idx)
            self.K = k_cands
            self.T = n_t
            self.device = device
            self.eeg = eeg[idx_t]
            self.eval_cands = cands[idx_t]
            self._labels = labels[idx_t]
            self._perms = perms[idx_t]

        def iter_eval_batches(self, batch_size: int):
            for s0 in range(0, self.N, batch_size):
                s1 = min(self.N, s0 + batch_size)
                yield (
                    self.eeg[s0:s1],
                    None,
                    None,
                    None,
                    [self.eval_cands[s0:s1, k] for k in range(self.K)],
                    self._labels[s0:s1],
                    self._perms[s0:s1],
                    None,
                    None,
                )

    monkeypatch.setattr(s22, "get_default_cache_dir", lambda cache_dir=None: tmp_path)
    monkeypatch.setattr(s22, "resolve_montage_channels", lambda _m: [f"C{i}" for i in range(6)])
    monkeypatch.setattr(s22, "_load_h16", lambda: SimpleNamespace(MultiViewGPUSplitTensors=FakeSplitGPU))
    monkeypatch.setattr(s22, "build_eeg_subset_dataset", lambda **_kw: {"n": n_tot})
    monkeypatch.setattr(s22, "make_candidate_bank", lambda _d, **_kw: {"k": k_cands})
    monkeypatch.setattr(s22, "content_per_window", lambda _d: win_content)
    monkeypatch.setattr(s22, "subject_per_window", lambda _d: win_subjects)
    monkeypatch.setattr(s22, "audio_only_probe", lambda _b, _c, seed=42: {"accuracy": 0.25, "n": n_tot})
    monkeypatch.setattr(s22, "load_within_splits", lambda cache_dir=None: [{"fold": 1}])
    monkeypatch.setattr(
        s22,
        "get_official_split_windows",
        lambda _d, _f: (np.arange(0, 4), np.arange(4, 10)),
    )

    out_dir = tmp_path / "outputs"
    args = s22.parse_args(
        [
            "--base-dir",
            str(base_dir),
            "--out-dir",
            str(out_dir),
            "--folds",
            "1",
            "--n-boot",
            "20",
            "--cpu",
        ]
    )
    summary = s22.run_conf_003(args)
    run_dir = Path(summary["run_dir"])

    required_files = [
        "temporal_embedding_statistics.csv",
        "temporal_embedding_profiles.csv",
        "layerwise_zero_input_activations.csv",
        "temporal_ablation_metrics.csv",
        "correlation_region_contributions.csv",
        "extended_context_metrics.csv",
        "paired_fold_comparisons.csv",
        "subject_effects.csv",
        "experiment_metadata.json",
        "forensic_summary.json",
        "CONF_003_TEMPORAL_ARTIFACT_REPORT.md",
    ]
    required_figures = [
        "raw_vs_centered_embedding_profiles.png",
        "layerwise_eeg_zero_input_profiles.png",
        "layerwise_audio_boundary_profiles.png",
        "zero_eeg_temporal_ablation_accuracy.png",
        "correlation_edge_vs_centre_contributions.png",
        "original_vs_extended_context_profiles.png",
    ]
    for fname in required_files + required_figures:
        fpath = run_dir / fname
        assert fpath.exists(), f"Missing required output: {fname}"
        assert fpath.stat().st_size > 0, f"Empty required output: {fname}"


# 14. Undefined statistics are handled without crashing.
def test_undefined_statistics_handled_without_crashing():
    empty_st = compute_temporal_centering_stats(np.empty((0, 64, 8)), receptive_field=63)
    assert np.isnan(empty_st["raw_overall_rms"])
    assert empty_st["raw_rms_profile"].size == 0

    const_st = compute_temporal_centering_stats(np.ones((4, 64, 8)), receptive_field=15)
    assert const_st["centered_overall_rms"] == pytest.approx(0.0)
    assert const_st["centered_boundary_to_center_rms_ratio"] == pytest.approx(0.0)
    assert np.isnan(const_st["centered_edge_energy_fraction"])

    head = CouplingHead(d_common=8)
    empty_sc = score_coupling_condition(
        head,
        torch.empty((0, 64, 8)),
        [torch.empty((0, 64, 8)) for _ in range(4)],
        np.empty((0,), dtype=np.int64),
    )
    assert np.isnan(empty_sc["coupling_only_acc"])

    empty_boot = paired_delta_group_bootstrap(np.array([]), np.array([]), np.array([]), n_boot=10)
    assert np.isnan(empty_boot["delta"])
    assert empty_boot["n_groups"] == 0
