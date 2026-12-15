"""Stage 1 tests: pure H1b couple_logits, axis-sign verification, fail-closed checkpoints, missingness."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("stage1_extract", ROOT / "scripts" / "64_extract_pure_h1b_couple_logits.py")
s1 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(s1)

T, C, K, F = 256, 6, 4, 2


def _model(seed: int = 0):
    torch.manual_seed(seed)
    m = s1.build_h1b_model(n_eeg_ch=C, n_segments=1, audio_n_bands=F)
    m.eval()
    return m


def _batch(n: int = 4, seed: int = 0):
    rng = np.random.default_rng(seed)
    eeg = torch.from_numpy(rng.normal(size=(n, T, C)).astype(np.float32))
    aud = [torch.from_numpy(np.abs(rng.normal(size=(n, T, F))).astype(np.float32)) for _ in range(K)]
    return eeg, aud


def test_zero_eeg_gives_zero_pure_coupling_and_spatial_head_is_inert():
    m = _model()
    eeg, aud = _batch()
    with torch.no_grad():
        z = m.forward_candidate_coupling(torch.zeros_like(eeg), aud)
        assert float(z.abs().max()) <= 1e-6
        base = m.forward_candidate_coupling(eeg, aud)
        # Randomising the speaker-position head must not change pure coupling at all.
        for p in m.spatial_heads["eeg"].parameters():
            p.add_(torch.randn_like(p))
        after = m.forward_candidate_coupling(eeg, aud)
        # and `logits` must equal couple_logits (no spatial term) with include_spatial_head=False
        out = m(eeg=eeg, audio=aud, include_spatial_head=False)
    assert torch.equal(base, after)
    assert "spk_logits" not in out
    assert torch.equal(out["logits"], out["couple_logits"])
    # Sanity: the spatial head WOULD have changed the full logits (contamination is real).
    with torch.no_grad():
        full = m(eeg=eeg, audio=aud, include_spatial_head=True)["logits"]
    assert float((full - base).abs().max()) > 1e-6


def test_slot_permutation_equivariance():
    m = _model(1)
    eeg, aud = _batch(5, 1)
    rng = np.random.default_rng(3)
    perm = rng.permutation(K)
    with torch.no_grad():
        ref = m.forward_candidate_coupling(eeg, aud)
        shuf = m.forward_candidate_coupling(eeg, [aud[j] for j in perm])
    # slot i of shuffled == canonical speaker perm[i]
    max_diff = float((shuf - ref[:, perm]).abs().max())
    assert max_diff < 1e-5, max_diff


def test_synthetic_turn_onset_sign_verification():
    d = s1.make_synthetic_turn_data(gyro_y_sign=1.0, seed=0)
    rep = s1.verify_axis_signs(d["omega"], d["gaze"], d["att_idx"], valid=d["valid"])
    assert rep["verdict"] == "current_convention_confirmed"
    assert rep["gyro_axis_sign"] == "+gy"
    assert rep["current_convention"]["attended_minus_nonattended"] > 0.1

    flipped = s1.make_synthetic_turn_data(gyro_y_sign=-1.0, seed=0)
    rep2 = s1.verify_axis_signs(flipped["omega"], flipped["gaze"], flipped["att_idx"], valid=flipped["valid"])
    assert rep2["verdict"] == "sign_fix_needed"
    assert rep2["gyro_axis_sign"] == "-gy"
    assert "@stage2-core" in rep2["handoff"]


def test_sign_verification_inconclusive_without_turns():
    rng = np.random.default_rng(0)
    om = rng.normal(0, 1e-3, size=(50, 32, 3))
    g = np.tile(np.array([0.0, 0.0, 1.0]), (50, 32, 1))
    rep = s1.verify_axis_signs(om, g, rng.integers(0, 4, 50))
    assert rep["verdict"] == "inconclusive"


def test_geometry_module_matches_positive_dot_for_rightward_turn():
    from src.preprocessing.candidate_relative_geometry import (
        azimuth_deg_to_head_unit_vec, compute_candidate_relative_features)
    t = 16
    g = torch.zeros(1, t, 3); g[..., 2] = 1.0
    omega = torch.zeros(1, t, 3); omega[..., 1] = 1.0  # rightward yaw (+gy)
    d = torch.from_numpy(azimuth_deg_to_head_unit_vec(np.array([-67.5, -22.5, 22.5, 67.5]))).unsqueeze(0)
    f = compute_candidate_relative_features(
        g, torch.ones(1, t), d, torch.ones(1, 4), imu_gyro_head=omega, imu_valid=torch.ones(1, t)
    )
    head_toward = f[0, :, 6].numpy()  # head_motion_toward_cand
    assert head_toward[2] > 0 and head_toward[3] > 0 and head_toward[0] < 0 and head_toward[1] < 0


def test_missing_checkpoints_fail_closed(tmp_path):
    rc = s1.main(["--ckpt-root", str(tmp_path / "nope"), "--out-dir", str(tmp_path / "out")])
    assert rc == s1.EXIT_MISSING_ARTIFACT != 0
    rep = json.loads((tmp_path / "out" / "stage1_missing_artifact_report.json").read_text())
    assert rep["status"] == "BLOCKED_MISSING_ARTIFACT"
    assert rep["n_missing"] == rep["n_expected"] == 15
    assert "te_real" in rep["fallback_policy"]
    assert not list((tmp_path / "out").glob("pure_couple_*.npz"))
    # no --ckpt-root at all is also blocked
    assert s1.main(["--out-dir", str(tmp_path / "out2")]) == s1.EXIT_MISSING_ARTIFACT


def test_partial_checkpoints_still_blocked(tmp_path):
    p = tmp_path / "ck" / "h1b_s42"
    p.mkdir(parents=True)
    (p / "fold_00.pt").write_bytes(b"x")
    rep = s1.check_checkpoints(tmp_path / "ck")
    assert not rep["ok"] and rep["n_missing"] == 14


def test_synthetic_smoke_runs_and_is_pure(tmp_path):
    assert s1.main(["--synthetic-smoke", "--out-dir", str(tmp_path)]) == 0
    z = np.load(tmp_path / "pure_couple_h1b_s42.npz")
    assert bool(z["synthetic"]) and not bool(z["include_spatial_head"])
    te = z["te_couple"]
    assert te.shape == (40, 4) and np.isfinite(te).all()  # outer-test folds tile all windows
    assert np.isfinite(z["cal_couple_f0"]).all()


def test_missingness_audit_schema():
    n = 40
    rng = np.random.default_rng(0)
    g = rng.random(n) > 0.2
    i = rng.random(n) > 0.4
    a = s1.missingness_audit(
        g, i, subject=np.arange(n) % 4, trial=np.arange(n) // 5, window_index=np.arange(n) % 5,
        attended_speaker=np.arange(n) % 4,
        split=np.where(np.arange(n) % 2 == 0, "calibration_16", "outer_test_20"),
    )
    assert set(a["dimensions"]) == set(s1.MISSINGNESS_DIMENSIONS)
    assert a["overall"]["n_windows"] == n
    for dim in s1.MISSINGNESS_DIMENSIONS:
        rows = a[f"by_{dim}"]
        assert sum(r["n_windows"] for r in rows) == n
        for r in rows:
            assert set(s1.MISSINGNESS_ROW_FIELDS) <= set(r)
            assert r["n_both"] + r["n_neither"] <= r["n_windows"]
            assert r["n_gaze"] <= r["n_windows"] and r["n_imu"] <= r["n_windows"]
    assert a["overall"]["n_gaze"] == int(g.sum()) and a["overall"]["n_imu"] == int(i.sum())
    json.dumps(a)  # JSON-serialisable
    with pytest.raises(ValueError):
        s1.missingness_audit(g, i[:-1], subject=np.zeros(n), trial=np.zeros(n), window_index=np.zeros(n),
                             attended_speaker=np.zeros(n))
