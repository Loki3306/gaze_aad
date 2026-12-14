"""End-to-end synthetic smoke tests for Stage 3.8 scripts (Phases A, C, D, E, F)."""

from __future__ import annotations

import importlib.util
from pathlib import Path
import sys

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent


def _load_script(name: str):
    p = REPO_ROOT / "scripts" / name
    spec = importlib.util.spec_from_file_location(name.replace(".py", ""), p)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_phase_a_gaze_audit_synthetic(tmp_path: Path) -> None:
    s57 = _load_script("57_stage3_8_gaze_data_audit.py")
    data_root = tmp_path / "raw"
    out_dir = tmp_path / "audit_out"
    subjs, trials = s57._make_synthetic_audit_root(data_root, n_subjects=2, n_trials=3)
    summary = s57.run_gaze_audit(out_dir, subjects=subjs, trials=trials, local_root=data_root)

    assert summary["n_trials_expected"] == 6
    assert summary["n_trials_present"] == 5
    assert summary["n_missing"] == 1
    assert summary["max_trim_formula_err_sec"] < 1e-9
    for fname in (
        "gaze_data_audit.json",
        "gaze_schema.json",
        "gaze_trial_quality.csv",
        "gaze_subject_quality.csv",
        "gaze_missing_trials.csv",
        "gaze_coverage_by_subject.png",
        "gaze_nan_and_dt_distributions.png",
    ):
        assert (out_dir / fname).exists()


def test_phase_c_and_e_ocular_baselines_synthetic(tmp_path: Path) -> None:
    s58 = _load_script("58_stage3_8_ocular_baselines.py")
    data = s58._build_synthetic_gaze_dataset(n_subjects=3, n_contents=15)
    out_dir = tmp_path / "baselines_out"
    summary = s58.run_ocular_baselines(data, out_dir, tcn_epochs=2, run_loso=True)

    assert (out_dir / "stage3_8_ocular_baselines_summary.json").exists()
    assert (out_dir / "stage3_8_ocular_oof_predictions.npz").exists()
    assert (out_dir / "stage3_8_ocular_per_subject.csv").exists()
    assert summary["loso_secondary"] is not None
    assert "speaker_class_distribution" in summary
    assert "missing_modality_coverage" in summary

    by_name = {r["model"]: r for r in summary["results"]}
    # Planted spatial signal should make O1/O6 well above 0.25 chance, while shuffled control stays near chance
    assert by_name["O6_causal_G1_G5__logreg"]["acc_10s_valid"] > 0.60
    assert by_name["E_ctrl_shuffled_windows__logreg"]["acc_10s_valid"] < 0.40


def test_phase_d_ocular_speech_tracking_synthetic() -> None:
    s59 = _load_script("59_stage3_8_ocular_speech_tracking.py")
    d = s59._build_synthetic_trf_data(n_win=60)
    res = s59.run_trf_analysis(
        d["seq_causal"],
        d["aud_4spk"],
        d["y_all"],
        d["has_gaze"],
        d["folds"],
        lag_mode="causal",
        n_perm=200,
        targets=("gaze2d_x", "L_pupil", "R_pupil"),
    )
    gx = res["targets"]["gaze2d_x"]
    lp = res["targets"]["L_pupil"]
    rp = res["targets"]["R_pupil"]
    assert gx["att_minus_unatt_r"] > 0.05
    assert gx["perm_p_value"] < 0.05
    assert "negative_controls_trf_r" in gx
    assert gx["win_r_attended"] > abs(gx["negative_controls_trf_r"]["circular_shift"]) + 0.05
    assert lp["att_minus_unatt_r"] > 0.05
    assert rp["att_minus_unatt_r"] < 0.05


def test_phase_f_ocular_fusion_synthetic(tmp_path: Path) -> None:
    s60 = _load_script("60_stage3_8_ocular_fusion.py")
    s36, oc, folds = s60._build_synthetic_fusion_inputs(n_subjects=3, n_contents=15)
    out_dir = tmp_path / "fusion_out"
    summary = s60.run_ocular_fusion(s36, oc, folds, out_dir)

    assert (out_dir / "stage3_8_fusion_summary.json").exists()
    assert (out_dir / "stage3_8_fusion_per_subject.csv").exists()
    by_m = {m["model"]: m for m in summary["metrics"]}
    assert by_m["M4_eeg_imu_plus_ocular"]["acc_10s_all"] >= by_m["M0_stage3_6_eeg_imu"]["acc_10s_all"]
