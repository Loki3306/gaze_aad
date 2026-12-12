"""Unit and parity tests for the repaired forensic Mode B audit (`scripts/32_forensic_mode_b_audit.py`)."""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.deployment.h1b_runtime import H1bOfflineRuntime, build_frozen_h1b_model  # noqa: E402
from src.deployment.streaming_runtime import BoundedInferenceQueue, ModeBStreamingRuntime  # noqa: E402
from src.deployment.streaming_simulator import build_trial_packet_schedule  # noqa: E402
from src.synchronization.timing_parser import parse_timing_json  # noqa: E402


def _load_script(rel_path: str, mod_name: str):
    p = ROOT / rel_path
    spec = importlib.util.spec_from_file_location(mod_name, str(p))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_intermediate_pre_norm_helpers_and_full_norm_parity() -> None:
    m28 = _load_script("scripts/28_benchmark_h1b.py", "m28_fa_test")
    m32 = _load_script("scripts/32_forensic_mode_b_audit.py", "m32_fa_test")

    raw_trial = m28._make_synthetic_raw_trial(seed=31)
    tinfo = parse_timing_json({
        "align": {"anchor_unix": 1000.5, "end_unix": 1030.5, "overlap_sec": 30.0},
        "eeg": {"first_sample_unix": 1000.0, "t0_internal_sec": 0.0},
        "audio": {
            "t0_unix": 1000.0,
            "devices": [
                {"device_id_raw": 6, "playback_start_unix": 1000.0},
                {"device_id_raw": 5, "playback_start_unix": 1000.0},
                {"device_id_raw": 3, "playback_start_unix": 1000.0},
            ],
        },
    })
    rt = H1bOfflineRuntime(device=torch.device("cpu"))
    ref = rt.preprocess_raw_trial_timed(
        eeg_raw=raw_trial["eeg_raw"],
        ch_names=raw_trial["ch_names"],
        t_sec=raw_trial["t_sec"],
        audio_files=raw_trial["audio_files"],
        audio_layout=raw_trial["audio_layout"],
        timing=tinfo,
        attended_speaker=1,
    )

    e_norm = m32._extract_mode_a_eeg(raw_trial["eeg_raw"], raw_trial["ch_names"], raw_trial["t_sec"], tinfo, norm_full=True)
    e_raw = m32._extract_mode_a_eeg(raw_trial["eeg_raw"], raw_trial["ch_names"], raw_trial["t_sec"], tinfo, norm_full=False)
    np.testing.assert_allclose(e_norm, ref["eeg_64hz"][:1920], rtol=1e-5, atol=1e-5)
    assert not np.allclose(e_raw, e_norm)

    a_norm = m32._extract_mode_a_audio(raw_trial["audio_files"], raw_trial["audio_layout"], tinfo, norm_full=True)
    a_raw = m32._extract_mode_a_audio(raw_trial["audio_files"], raw_trial["audio_layout"], tinfo, norm_full=False)
    for k in range(4):
        np.testing.assert_allclose(a_norm[k], ref["envs_mb_64hz"][k][:1920], rtol=1e-5, atol=1e-5)
        assert not np.allclose(a_raw[k], a_norm[k])


def test_ablation_suite_a0_parity_gate_dc_and_a7(tmp_path: Path) -> None:
    m28 = _load_script("scripts/28_benchmark_h1b.py", "m28_fa_suite")
    m32 = _load_script("scripts/32_forensic_mode_b_audit.py", "m32_fa_suite")

    ckpt_dir = tmp_path / "ckpts"
    ckpt_dir.mkdir()
    for f in range(5):
        m = build_frozen_h1b_model(torch.device("cpu"))
        torch.save(m.state_dict(), ckpt_dir / f"fold_{f:02d}.pt")

    raw_trial = m28._make_synthetic_raw_trial(seed=41)
    fake_meta = {
        "trials": pd.DataFrame([
            {"trial_id": "eval_001", "kind": "main", "attended_speaker": 1},
            {"trial_id": "eval_002", "kind": "main", "attended_speaker": 2},
        ]),
        "audio_layout": raw_trial["audio_layout"],
    }
    fake_folds = [
        {"fold": 0, "setting": "within", "train_trials": ["eval_002"], "test_trials": ["eval_001"]},
        {"fold": 1, "setting": "within", "train_trials": ["eval_001"], "test_trials": ["eval_002"]},
        {"fold": 2, "setting": "within", "train_trials": ["eval_001"], "test_trials": []},
        {"fold": 3, "setting": "within", "train_trials": ["eval_001"], "test_trials": []},
        {"fold": 4, "setting": "within", "train_trials": ["eval_001"], "test_trials": []},
    ]
    fake_tjson = {
        "align": {"anchor_unix": 1000.5, "end_unix": 1030.5, "overlap_sec": 30.0},
        "eeg": {"first_sample_unix": 1000.0, "t0_internal_sec": 0.0},
        "audio": {
            "t0_unix": 1000.0,
            "devices": [
                {"device_id_raw": 6, "playback_start_unix": 1000.0},
                {"device_id_raw": 5, "playback_start_unix": 1000.0},
                {"device_id_raw": 3, "playback_start_unix": 1000.0},
            ],
        },
    }
    raw_eeg_ret = {
        "eeg_raw": raw_trial["eeg_raw"],
        "ch_names": raw_trial["ch_names"],
        "t_sec": raw_trial["t_sec"],
    }

    args = m32.parse_args([]) if hasattr(m32, "parse_args") else type("Args", (), {
        "ckpt_dir": str(ckpt_dir),
        "tier": "R0",
        "device": "cpu",
        "cache_dir": str(tmp_path / "cache"),
        "repo_id": "aspire-osu/maestro-eeg-dataset",
    })()

    with (
        patch.object(m32, "load_within_splits", return_value=fake_folds),
        patch.object(m32, "load_metadata_bundle", return_value=fake_meta),
        patch.object(m32, "fetch_json_file", return_value={"eval_001": {}, "eval_002": {}}),
        patch.object(m32, "load_timing_json", return_value=fake_tjson),
        patch.object(m32, "load_eeg_trial", return_value=raw_eeg_ret),
        patch.object(m32, "load_trial_audio_files", return_value=raw_trial["audio_files"]),
    ):
        res = m32.run_ablation_suite(args)

    assert res["a0_parity_gate"]["pred_agreement"] == 1.0
    assert res["a0_parity_gate"]["max_logit_abs_diff"] < 1e-4
    assert len(res["conditions"]) == 11
    assert "A7_legacy" in res["conditions"] and "A7_abs_time_pad" in res["conditions"]
    assert "A2_causal_audio_rms_eq" in res["conditions"] and "A2_causal_audio_no_rms" in res["conditions"]
    assert "A7_legacy_minus_A7_abs_time_pad" in res["paired_trial_bootstrap_comparisons"]
    assert len(res["alignment_audit_sample"]) > 0
    for cname, cdata in res["conditions"].items():
        assert cdata["n_windows"] == 15, f"Unexpected window count for {cname}"
        assert len(cdata["win_records"]) == 15
        assert "detected_bads" in cdata["win_records"][0]


    # Short-trial test: truncate one audio stream by 5 samples (1915 at 64 Hz) to verify A0 parity
    short_audio = {k: dict(v) for k, v in raw_trial["audio_files"].items()}
    sr = int(short_audio[3]["sample_rate"])
    short_audio[3]["waveform"] = short_audio[3]["waveform"][: len(short_audio[3]["waveform"]) - int(round(5 * sr / 64))]

    with (
        patch.object(m32, "load_within_splits", return_value=fake_folds),
        patch.object(m32, "load_metadata_bundle", return_value=fake_meta),
        patch.object(m32, "fetch_json_file", return_value={"eval_001": {}, "eval_002": {}}),
        patch.object(m32, "load_timing_json", return_value=fake_tjson),
        patch.object(m32, "load_eeg_trial", return_value=raw_eeg_ret),
        patch.object(m32, "load_trial_audio_files", return_value=short_audio),
    ):
        res_short = m32.run_ablation_suite(args)
    assert res_short["a0_parity_gate"]["pred_agreement"] == 1.0
    assert res_short["a0_parity_gate"]["max_logit_abs_diff"] < 1e-4


def test_dsp_forensic_audit_chirp_and_phase() -> None:
    m32 = _load_script("scripts/32_forensic_mode_b_audit.py", "m32_fa_dsp")
    out = m32.run_dsp_forensic_audit()
    assert out["resampler_audit"]["chunk_invariance_max_diff"] == 0.0
    assert len(out["eeg_filter_freq_audit"]) == 7
    assert len(out["broadband_chirp_differential_delay_ms"]["mode_b_audio_minus_eeg_by_band"]) == 8
