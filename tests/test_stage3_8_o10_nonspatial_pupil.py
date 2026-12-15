"""Automated contract, causality, and synthetic smoke tests for O10 & O11."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import torch

from src.models.o10_nonspatial_pupil import (
    O10_ALLOWED_RAW_CHANNELS,
    O10_DERIVED_CHANNELS,
    O10_FORBIDDEN_CHANNELS,
    O11_EVENT_FEATURE_ALLOWLIST,
    O11_FORBIDDEN_FEATURES,
    StrictNonSpatialPupilTCN,
    apply_o10_norm,
    audit_pupil_missingness,
    compute_o10_norm_stats,
    compute_pupil_eligibility,
    extract_o10_pupil_tensor,
    select_o11_event_features,
    verify_o10_contract,
)
from src.preprocessing.gaze_features import GAZE_FEATURE_NAMES, extract_trial_gaze_features
from src.preprocessing.gaze_preprocessing import CAUSAL_GAZE_CHANNELS

REPO_ROOT = Path(__file__).resolve().parent.parent


def _load_mod(name: str, rel: str):
    p = REPO_ROOT / rel
    spec = importlib.util.spec_from_file_location(name, p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_o10_and_o11_feature_contract_allowlists() -> None:
    contract = verify_o10_contract()
    assert contract["o10_allowed_raw_channels"] == ["L_pupil", "R_pupil"]
    assert contract["o10_derived_channels"] == ["L_pupil", "R_pupil", "dL_pupil_dt", "dR_pupil_dt"]
    assert contract["o10_input_dim"] == 4
    assert len(CAUSAL_GAZE_CHANNELS) == 16

    # Ensure zero spatial/quality/metadata leakage in O10
    for ch in ("gaze2d_x", "gaze2d_y", "gaze3d_x", "gaze3d_y", "gaze3d_z", "gaze2d_valid", "gap_sec", "L_pupil_valid"):
        assert ch in O10_FORBIDDEN_CHANNELS
        assert ch not in O10_ALLOWED_RAW_CHANNELS

    # Ensure zero spatial/centroid/direction/amplitude/quality leakage in O11
    for f in ("fix_x_mean", "fix_y_mean", "sacc_dir_asym", "sacc_net_dx", "sacc_amp_mean", "sacc_peak_speed", "g2x_mean", "speed_mean", "gaze2d_valid_frac"):
        assert f in O11_FORBIDDEN_FEATURES
        assert f not in O11_EVENT_FEATURE_ALLOWLIST


def test_o10_tensor_invariant_to_forbidden_channels() -> None:
    rng = np.random.default_rng(123)
    seq = np.zeros((4, 64, len(CAUSAL_GAZE_CHANNELS)), dtype=np.float32)
    ch = {name: i for i, name in enumerate(CAUSAL_GAZE_CHANNELS)}
    seq[:, :, ch["L_pupil"]] = rng.normal(3.5, 0.2, size=(4, 64))
    seq[:, :, ch["R_pupil"]] = rng.normal(3.5, 0.2, size=(4, 64))
    seq[:, :, ch["L_pupil_valid"]] = 1.0
    seq[:, :, ch["R_pupil_valid"]] = 1.0
    seq[:, :, ch["L_pupil_gap_sec"]] = 0.01
    seq[:, :, ch["R_pupil_gap_sec"]] = 0.01

    x1, m1 = extract_o10_pupil_tensor(seq)
    assert x1.shape == (4, 64, 4)

    # Perturb every forbidden spatial & gaze quality channel
    seq_pert = seq.copy()
    for name in ("gaze2d_x", "gaze2d_y", "gaze3d_x", "gaze3d_y", "gaze3d_z", "gaze2d_valid", "gaze3d_valid", "gap_sec", "gaze2d_gap_sec", "gaze3d_gap_sec"):
        seq_pert[:, :, ch[name]] = rng.uniform(-100.0, 100.0, size=(4, 64))

    x2, m2 = extract_o10_pupil_tensor(seq_pert)
    assert np.array_equal(x1, x2)
    assert np.array_equal(m1, m2)


def test_o10_strict_prefix_causality_and_no_crosstime_norm() -> None:
    torch.manual_seed(0)
    model = StrictNonSpatialPupilTCN(in_channels=4, hidden=16, dilations=(1, 2, 4), dropout=0.0)
    model.eval()

    x = torch.randn(2, 64, 4)
    x_fut = x.clone()
    x_fut[:, 32:, :] += 50.0  # Massive future perturbation after t=31

    with torch.no_grad():
        y1 = model.forward_sequence(x)
        y2 = model.forward_sequence(x_fut)

    # Every intermediate timestep <= 31 must be invariant to future samples >= 32
    max_diff = float(torch.max(torch.abs(y1[:, :32, :] - y2[:, :32, :])).item())
    assert max_diff < 1e-5, f"Future leakage detected in StrictNonSpatialPupilTCN: {max_diff}"


def test_o10_train_only_normalization_and_eligibility() -> None:
    rng = np.random.default_rng(7)
    seq = np.zeros((6, 64, len(CAUSAL_GAZE_CHANNELS)), dtype=np.float32)
    ch = {name: i for i, name in enumerate(CAUSAL_GAZE_CHANNELS)}
    seq[:, :, ch["L_pupil"]] = rng.normal(4.0, 0.3, size=(6, 64))
    seq[:, :, ch["R_pupil"]] = rng.normal(4.0, 0.3, size=(6, 64))
    seq[:, :, ch["L_pupil_valid"]] = 1.0
    seq[:, :, ch["R_pupil_valid"]] = 1.0
    seq[:, :, ch["L_pupil_gap_sec"]] = 0.01
    seq[:, :, ch["R_pupil_gap_sec"]] = 0.01
    # Make window 5 ineligible (only 20% fresh R_pupil)
    seq[5, 13:, ch["R_pupil_valid"]] = 0.0

    elig = compute_pupil_eligibility(seq)
    assert elig["has_pupil"].tolist() == [True, True, True, True, True, False]

    x_raw, v_mask = extract_o10_pupil_tensor(seq)
    tr_idx = np.array([0, 1, 2, 3])
    mu1, sd1 = compute_o10_norm_stats(x_raw[tr_idx], v_mask[tr_idx])

    # Modify held-out window 4 violently; train stats must not change
    x_raw_pert = x_raw.copy()
    x_raw_pert[4] += 999.0
    mu2, sd2 = compute_o10_norm_stats(x_raw_pert[tr_idx], v_mask[tr_idx])
    assert np.allclose(mu1, mu2)
    assert np.allclose(sd1, sd2)

    normed = apply_o10_norm(x_raw, v_mask, mu1, sd1)
    assert np.all(normed[~v_mask] == 0.0)

    # Verify O11 allowlist slicing matches expected feature dimension
    feats = extract_trial_gaze_features(seq)
    assert feats.shape == (6, len(GAZE_FEATURE_NAMES))
    x_o11, o11_names = select_o11_event_features(feats)
    assert x_o11.shape == (6, len(O11_EVENT_FEATURE_ALLOWLIST))
    assert o11_names == list(O11_EVENT_FEATURE_ALLOWLIST)

    rows, msum = audit_pupil_missingness(
        elig=elig,
        y_all=np.array([0, 1, 2, 3, 0, 1]),
        subjects=np.array([1, 1, 2, 2, 3, 3]),
        win_pos=np.array([0, 1, 2, 3, 4, 0]),
        folds=[{"fold": 0, "train_gidx": [0, 1, 2, 3], "inner_val_gidx": [4], "calibration_gidx": [4], "outer_test_gidx": [5]}],
    )
    assert msum["n_eligible"] == 5
    assert msum["n_ineligible"] == 1
    assert len(rows) > 0


def test_o10_synthetic_smoke_end_to_end(tmp_path: Path) -> None:
    m58 = _load_mod("m58_smoke", "scripts/58_stage3_8_ocular_baselines.py")
    m60 = _load_mod("m60_smoke", "scripts/60_stage3_8_ocular_fusion.py")
    m61 = _load_mod("m61_smoke", "scripts/61_stage3_8_o10_nonspatial_pupil.py")

    data = m58._build_synthetic_gaze_dataset(n_subjects=4, n_contents=20)
    s36, _, _ = m60._build_synthetic_fusion_inputs(n_subjects=4, n_contents=20)

    out_dir = tmp_path / "o10_smoke"
    summary = m61.run_o10_study(
        data,
        out_dir,
        stage3_6_oof=s36,
        tcn_epochs=2,
        n_perm=2,
        run_loso=True,
        seed=42,
    )

    required_files = [
        "stage3_8_o10_pupil_tcn_oof.npz",
        "stage3_8_o10_pupil_summary.json",
        "stage3_8_o10_per_subject.csv",
        "stage3_8_o10_fold_metrics.csv",
        "stage3_8_o10_missingness_audit.csv",
        "stage3_8_o10_control_results.json",
        "stage3_8_o10_feature_contract.json",
        "stage3_8_o10_fusion_summary.json",
    ]
    for fn in required_files:
        assert (out_dir / fn).exists(), f"Missing output artifact: {fn}"

    assert summary["causal_gaze_channels_count"] == 16
    assert summary["o10_input_channels"] == ["L_pupil", "R_pupil", "dL_pupil_dt", "dR_pupil_dt"]
    assert summary["loso_secondary"] is not None
    assert summary["fusion_o10_summary"] is not None

    ctrl = json.loads((out_dir / "stage3_8_o10_control_results.json").read_text(encoding="utf-8"))
    assert "C_whole_trial_label_permutation" in ctrl
    assert "D_metadata_only_controls" in ctrl
    assert "F_o10_spatial_decomposition" in ctrl
