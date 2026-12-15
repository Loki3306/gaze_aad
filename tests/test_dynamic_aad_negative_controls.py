"""Tests for Stage 5 full 8-control negative-control suite (synthetic_smoke CI only)."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import sys

import pytest

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SCRIPT_PATH = _REPO_ROOT / "scripts" / "65_dynamic_aad_negative_controls.py"


def _load_script_module():
    spec = importlib.util.spec_from_file_location("stage5_neg_controls", _SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


nc = _load_script_module()


@pytest.fixture(scope="module")
def smoke_bundle():
    return nc.build_synthetic_smoke_bundle(seed=42, n_windows=48, n_subjects=4, k_cand=4)


def test_all_eight_controls_pass_a_conf(smoke_bundle):
    summary = nc.run_all_negative_controls(smoke_bundle, controller_mode="A_conf", seed=42)
    assert summary["all_passed"] is True, summary
    assert summary["n_passed"] == 8
    assert summary["n_controls"] == 8
    assert summary["mode"] == "synthetic_smoke"
    assert summary["is_real_audio"] is False
    assert summary["data_label"] == nc.SYNTHETIC_LABEL

    by_id = {c["control_id"]: c for c in summary["controls"]}
    assert tuple(by_id.keys()) == nc.EXPECTED_CONTROL_IDS

    # Control 1: Zero EEG
    c1 = by_id["zero_eeg"]["metrics"]
    assert c1["max_abs_couple_logits"] <= 1e-6
    assert c1["max_no_doa_uniform_err"] <= 1e-5
    assert c1["fallback_alpha_gaze_max"] > 0.0

    # Control 2 & 3: Shuffled EEG & Mismatched EEG-Audio
    c2 = by_id["shuffled_eeg"]["metrics"]
    c3 = by_id["mismatched_eeg_audio"]["metrics"]
    assert c2["acc_drop"] > 0.15
    assert c3["acc_drop"] > 0.25

    # Control 4: Wrong Source Association
    c4 = by_id["wrong_source_association"]["metrics"]
    assert c4["mean_si_sdr_gain_db"] < 0.0
    assert c4["mean_tir_gain_db"] < 0.0
    assert c4["dir_inversion_cos_sum_max_err"] <= 1e-5

    # Control 5: Random Candidate Ordering
    c5 = by_id["random_candidate_ordering"]["metrics"]
    assert c5["max_prob_diff"] < 1e-5
    assert c5["source_id_acc_diff"] < 1e-5
    assert c5["max_si_sdr_gain_diff_db"] < 1e-5
    assert c5["max_tir_gain_diff_db"] < 1e-5

    # Control 6: Source Arrival / Removal
    c6 = by_id["source_arrival_removal"]["metrics"]
    assert c6["k_schedule"] == [4, 3, 5, 2]
    assert c6["all_finite"] is True
    assert c6["max_model_prob_sum_err"] <= 1e-5
    assert c6["max_hmm_prob_sum_err"] <= 1e-5
    assert c6["max_inactive_prob"] <= 1e-6
    assert c6["max_heintz_delta_sum_err"] <= 1e-6
    assert c6["clipping_rate"] < 1e-3
    assert c6["max_output_peak"] <= 0.95

    # Control 7 & 8: Ordering wrong_assoc < random_gain < oracle
    c7 = by_id["random_gain"]["metrics"]
    c8 = by_id["oracle_selection"]["metrics"]
    assert abs(c7["mean_tir_gain_db"]) < 1.5
    assert c4["mean_tir_gain_db"] < c7["mean_tir_gain_db"] < c8["mean_tir_gain_db"]
    assert c8["mean_si_sdr_gain_db"] > 0.0


@pytest.mark.parametrize("controller_mode", ["B_heintz", "C_hybrid"])
def test_all_eight_controls_pass_heintz_and_hybrid(smoke_bundle, controller_mode):
    summary = nc.run_all_negative_controls(smoke_bundle, controller_mode=controller_mode, seed=42)
    assert summary["all_passed"] is True, summary
    assert summary["n_passed"] == 8
    assert summary["controller_mode"] == controller_mode


def test_summary_json_schema_and_roundtrip(smoke_bundle, tmp_path: Path):
    out_path = tmp_path / "stage5_controls_summary.json"
    rc = nc.main(["--synthetic-smoke", "--n-windows", "32", "--seed", "7", "--output-json", str(out_path)])
    assert rc == 0
    assert out_path.exists()

    loaded = json.loads(out_path.read_text(encoding="utf-8"))
    required_top = {
        "schema_version",
        "mode",
        "is_real_audio",
        "data_label",
        "split",
        "controller_mode",
        "seed",
        "n_windows",
        "all_passed",
        "n_passed",
        "n_controls",
        "controls",
        "timestamp_utc",
    }
    assert required_top.issubset(loaded.keys())
    assert loaded["mode"] == "synthetic_smoke"
    assert loaded["is_real_audio"] is False
    assert loaded["n_controls"] == 8
    assert loaded["all_passed"] is True

    required_ctrl = {"control_id", "name", "passed", "gate", "metrics", "notes"}
    ids = []
    for c in loaded["controls"]:
        assert required_ctrl.issubset(c.keys())
        assert isinstance(c["passed"], bool)
        assert isinstance(c["metrics"], dict)
        ids.append(c["control_id"])
    assert tuple(ids) == nc.EXPECTED_CONTROL_IDS


def test_cli_refuses_silent_synthetic_fallback_without_flag():
    rc = nc.main([])
    assert rc != 0
