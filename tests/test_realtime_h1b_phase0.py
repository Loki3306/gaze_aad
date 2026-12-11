"""Unit and end-to-end parity tests for Phase 0 Frozen H1b Mode A replay & benchmark suite."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest
import torch

from src.deployment.h1b_runtime import (
    FROZEN_H1B_CHANNELS,
    H1bOfflineRuntime,
    STAGE_LATENCY_KEYS,
    build_frozen_h1b_model,
    validate_hardware_stream_spec,
)
from src.evaluation.realtime_metrics import (
    compute_probability_and_calibration_metrics,
    compute_scientific_performance,
    compute_statistical_significance,
    fit_temperature_scaling,
    summarize_stage_latencies,
)
from src.evaluation.resource_monitor import (
    ResourceAndPowerMonitor,
    estimate_dsp_ops_per_10s_window,
    estimate_ref_c_h1b_model_macs,
)
from src.preprocessing.montage import preprocess_subset_and_align_eeg
from src.preprocessing.multiband_audio import (
    extract_trial_multiband_envelopes,
    make_multiband_candidate_bank,
)
from src.preprocessing.windowing import window_trial_arrays
from src.synchronization.timing_parser import TrialTimingInfo

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_script(rel_path: str, mod_name: str):
    p = REPO_ROOT / rel_path
    spec = importlib.util.spec_from_file_location(mod_name, p)
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(mod)
    return mod


def test_hardware_compatibility_gate() -> None:
    ok = validate_hardware_stream_spec(FROZEN_H1B_CHANNELS, eeg_fs_hz=500, audio_fs_hz=16_000, n_audio_streams=4)
    assert ok["passed"] is True

    with pytest.raises(ValueError, match="Missing required H1b scalp channels"):
        validate_hardware_stream_spec(["Fp1", "Fp2", "Cz", "Pz", "O1", "O2"], 500, 16_000, 4, strict=True)

    with pytest.raises(ValueError, match="Expected raw EEG fs=500"):
        validate_hardware_stream_spec(FROZEN_H1B_CHANNELS, 250, 16_000, 4, strict=True)


def test_offline_runtime_exact_parity_with_reference_pipeline() -> None:
    torch.manual_seed(42)
    rng = np.random.default_rng(42)
    n_eeg = 31 * 500
    n_aud = 31 * 16_000
    ch_names = ["Fp1", *FROZEN_H1B_CHANNELS, "Oz"]
    t_sec = np.arange(n_eeg, dtype=np.float64) / 500.0
    eeg_raw = rng.normal(0.0, 2e-5, size=(n_eeg, len(ch_names))).astype(np.float32)
    audio_files = {
        k: {
            "waveform": rng.normal(0.0, 0.05 * k, size=(n_aud,)).astype(np.float32),
            "sample_rate": 16_000,
        }
        for k in range(1, 5)
    }
    audio_layout = {"speakers": [{"speaker": k, "device": k, "attendable": True} for k in range(1, 5)]}
    timing = TrialTimingInfo(
        anchor_unix=500.2,
        end_unix=530.2,
        overlap_sec=30.0,
        eeg_first_sample_unix=500.0,
        eeg_t0_internal_sec=0.0,
        audio_t0_unix=500.0,
        audio_device_t0_unix={1: 500.0, 2: 500.1, 3: 500.2, 4: 500.05},
        audio_device_raw_map={1: 6, 2: 5, 3: 3, 4: 1},
        tobii_recording_start_unix=None,
        gaze_t_first=None,
        imu_t_first=None,
        gaze_trim_sec=None,
        imu_trim_sec=None,
        video_trim_sec=None,
        raw_json={},
    )

    # 1. Reference training-time pipeline
    ref_eeg, _ = preprocess_subset_and_align_eeg(
        eeg_raw, ch_names, t_sec, timing, montage="temporal_6ch_fc_cp", ref_mode="good_subset_car", bad_ch_policy="keep"
    )
    ref_envs = extract_trial_multiband_envelopes(audio_files, audio_layout, timing, align_mode="legacy", n_groups=8)
    ref_win = window_trial_arrays(ref_eeg, ref_envs, attended_speaker=2, window_sec=10.0, hop_sec=5.0)
    assert ref_win is not None
    ref_bank = make_multiband_candidate_bank(
        {"audio": ref_win["audio"], "att_idxs": ref_win["att_idxs"]},
        construction="qmatch",
        equalize_mod_4_8=True,
    )

    device = torch.device("cpu")
    model = build_frozen_h1b_model(device)
    rt = H1bOfflineRuntime(device=device)

    # 2. Timed Mode A deployment runtime
    prep = rt.preprocess_raw_trial_timed(
        eeg_raw=eeg_raw,
        ch_names=ch_names,
        t_sec=t_sec,
        audio_files=audio_files,
        audio_layout=audio_layout,
        timing=timing,
        attended_speaker=2,
    )
    assert np.allclose(prep["eeg_64hz"], ref_eeg, atol=1e-6)
    for k in range(4):
        assert np.allclose(prep["envs_mb_64hz"][k], ref_envs[k], atol=1e-6)

    for w_pos in range(5):
        perm = np.random.default_rng(w_pos).permutation(4).astype(np.int64)
        ew = prep["windows"]["eeg"][w_pos]
        aw = np.stack([prep["windows"]["audio"][k][w_pos] for k in range(4)], axis=0)
        inf = rt.infer_single_window_timed(model, ew, aw, perm)

        assert np.allclose(inf["qmatch_cands"], ref_bank["A"][w_pos], atol=1e-5)
        with torch.inference_mode():
            e_t = torch.from_numpy(ref_win["eeg"][w_pos : w_pos + 1])
            a_perm = ref_bank["A"][w_pos : w_pos + 1, perm]
            a_t = [torch.from_numpy(a_perm[:, k]) for k in range(4)]
            p_t = torch.from_numpy(perm[np.newaxis, :])
            ref_out = model(eeg=e_t, audio=a_t, spk_of_slot=p_t)
        assert np.allclose(inf["logits"], ref_out["logits"].squeeze(0).numpy(), atol=1e-5)
        assert np.allclose(inf["couple_logits"], ref_out["couple_logits"].squeeze(0).numpy(), atol=1e-5)


def test_realtime_metrics_calibration_stats_and_energy_accounting() -> None:
    rng = np.random.default_rng(7)
    n_trials, win_per_trial = 20, 5
    n = n_trials * win_per_trial
    tids = np.repeat(np.arange(n_trials), win_per_trial)
    subjs = np.repeat(np.array([1 if i < 10 else 2 for i in range(n_trials)]), win_per_trial)
    ctids = np.repeat(np.array([f"eval_{i:03d}" for i in range(n_trials)]), win_per_trial)
    wpos = np.tile(np.arange(win_per_trial), n_trials)
    perms = np.stack([rng.permutation(4) for _ in range(n)], axis=0)
    true_spk_trial = np.arange(n_trials) % 4
    true_slot = np.array([int(np.where(perms[i] == true_spk_trial[tids[i]])[0][0]) for i in range(n)], dtype=np.int64)

    # Strong predictive logits
    logits = rng.normal(0.0, 0.5, size=(n, 4)).astype(np.float32)
    logits[np.arange(n), true_slot] += 2.5
    zero_preds = np.zeros(n, dtype=np.int64)

    sci = compute_scientific_performance(logits, true_slot, perms, subjs, tids, wpos, zero_eeg_preds=zero_preds)
    assert sci["window_10s_accuracy"] > 0.75
    assert sci["trial_30s_accuracy"] >= sci["cumulative_trial_accuracy"]["10s"]
    assert set(sci["cumulative_trial_accuracy"].keys()) == {"10s", "15s", "20s", "25s", "30s"}

    prob = compute_probability_and_calibration_metrics(logits * 3.0, true_slot)
    t_opt = fit_temperature_scaling(logits * 3.0, true_slot)
    prob_cal = compute_probability_and_calibration_metrics((logits * 3.0) / t_opt, true_slot)
    assert t_opt > 0.05
    assert prob_cal["nll_nats"] <= prob["nll_nats"] + 1e-6

    stats = compute_statistical_significance(
        logits, true_slot, perms, subjs, tids, ctids,
        control_preds={"zero_eeg": zero_preds}, n_perm=500, n_boot=200, seed=42,
    )
    assert stats["trial_blocked_perm_vs_chance"]["p_value"] < 0.01
    assert stats["paired_vs_controls"]["zero_eeg"]["delta_acc"] > 0.3

    rec = {k: 1.5 for k in STAGE_LATENCY_KEYS}
    rec["total_window_processing_ms"] = 42.0
    lat = summarize_stage_latencies([rec] * 10, STAGE_LATENCY_KEYS)
    assert lat["passes_p95_5s_gate"] is True
    assert abs(lat["first_decision_total_ms"] - 10042.0) < 1e-6

    model = build_frozen_h1b_model(torch.device("cpu"))
    mc = estimate_ref_c_h1b_model_macs(model)
    dc = estimate_dsp_ops_per_10s_window()
    assert mc["total_model_macs_per_window"] > 0 and dc["total_estimated_dsp_ops_per_10s"] > 0

    mon = ResourceAndPowerMonitor(
        poll_interval_sec=0.05,
        idle_power_watts=10.0,
        external_active_watts=25.0,
        electricity_rate_inr_per_kwh=8.0,
    )
    with mon:
        _ = np.linalg.svd(rng.normal(size=(80, 80)))
    rsum = mon.summarize(n_predictions=5, n_trials_30s=1.0)
    assert "external_wall_meter" in rsum["power_backends_used"]
    assert rsum["total_active_energy_joules"] > rsum["incremental_energy_joules"] > 0.0
    assert rsum["measured_run_cost_inr"] > 0.0


def test_scripts_27_and_28_end_to_end_deliverables(tmp_path: Path) -> None:
    m27 = _load_script("scripts/27_realtime_replay.py", "m27_replay_test")
    m28 = _load_script("scripts/28_benchmark_h1b.py", "m28_bench_test")

    ckpt_dir = tmp_path / "ckpts"
    ckpt_dir.mkdir()
    model = build_frozen_h1b_model(torch.device("cpu"))
    for f in range(5):
        torch.save(model.state_dict(), ckpt_dir / f"fold_{f:02d}.pt")

    # 1. Test script 28 benchmark runner
    b_out = tmp_path / "bench_out"
    b_res = m28.run_benchmark(m28.parse_args([
        "--backends", "cpu",
        "--ckpt", str(ckpt_dir / "fold_00.pt"),
        "--threads", "2",
        "--warmup", "1",
        "--n-model-iters", "3",
        "--n-trial-iters", "1",
        "--external-active-watts", "22.0",
        "--idle-watts", "10.0",
        "--electricity-rate-inr", "8.5",
        "--out-dir", str(b_out),
    ]))
    assert "cpu" in b_res
    assert (b_out / "cpu" / "run_manifest.json").exists()
    assert (b_out / "cpu" / "latency_by_stage.csv").exists()
    assert (b_out / "cpu" / "power_trace.csv").exists()
    assert (b_out / "cpu" / "resource_summary.json").exists()

    # 2. Test script 27 R0 raw replay runner with mocked HF loaders
    raw_trial = m28._make_synthetic_raw_trial(seed=19)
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
    r_out = tmp_path / "replay_out"
    with (
        patch.object(m27, "load_within_splits", return_value=fake_folds),
        patch.object(m27, "load_metadata_bundle", return_value=fake_meta),
        patch.object(m27, "fetch_json_file", return_value={"eval_001": {}, "eval_002": {}}),
        patch.object(m27, "load_timing_json", return_value=fake_tjson),
        patch.object(
            m27, "load_eeg_trial",
            return_value={"eeg_raw": raw_trial["eeg_raw"], "ch_names": raw_trial["ch_names"], "t_sec": raw_trial["t_sec"]},
        ),
        patch.object(m27, "load_trial_audio_files", return_value=raw_trial["audio_files"]),
    ):
        rep_res = m27.run_realtime_replay(m27.parse_args([
            "--ckpt-dir", str(ckpt_dir),
            "--tier", "R0",
            "--device", "cpu",
            "--folds", "0", "1",
            "--subjects", "S01", "S02", "S03",
            "--no-prefetch",
            "--n-perm", "100",
            "--n-boot", "50",
            "--out-dir", str(r_out),
        ]))

    for req_file in (
        "run_manifest.json",
        "predictions.csv",
        "accuracy_metrics.csv",
        "latency_by_stage.csv",
        "power_trace.csv",
        "resource_summary.json",
        "REALTIME_SYSTEM_REPORT.md",
    ):
        assert (r_out / req_file).exists(), f"Missing required artifact: {req_file}"
    manifest = json.loads((r_out / "run_manifest.json").read_text(encoding="utf-8"))
    assert len(manifest["checkpoint_sha256"]) == 2
    assert rep_res["scientific"]["n_windows"] == 15


def test_r1_selector_covers_all_classes_and_many_content_ids() -> None:
    m27 = _load_script("scripts/27_realtime_replay.py", "m27_selector_test")
    pairs = []
    g = 0
    for s in range(1, 17):
        for c in range(100):
            pairs.append({
                "sid": f"S{s:02d}", "subject_int": s, "tid": f"eval_{c + 1:03d}",
                "att_idx": c % 4, "att_spk": c % 4 + 1, "fold": c % 5, "global_trial_idx": g,
            })
            g += 1
    sel = m27._select_trials_for_tier(pairs, "R1")
    assert len(sel) == 20
    assert {it["att_idx"] for it in sel} == {0, 1, 2, 3}
    assert len({it["tid"] for it in sel}) == 20
    assert len({(it["sid"], it["tid"]) for it in sel}) == 20


def test_metrics_flag_missing_classes_degenerate_perm_and_consistent_weighting() -> None:
    rng = np.random.default_rng(3)
    n_trials, wpt = 8, 5
    n = n_trials * wpt
    tids = np.repeat(np.arange(n_trials), wpt)
    subjs = np.repeat(np.arange(n_trials), wpt)  # one trial per subject -> stratified perm degenerate
    ctids = np.repeat(np.array(["a", "b"] * (n_trials // 2)), wpt)
    perms = np.tile(np.arange(4), (n, 1))
    true_slot = np.repeat(np.array([0, 1] * (n_trials // 2)), wpt)  # only classes 0,1 present
    logits = rng.normal(size=(n, 4)).astype(np.float32)
    logits[np.arange(n), true_slot] += 2.0

    sci = compute_scientific_performance(logits, true_slot, perms, subjs, tids)
    assert sci["four_class_metrics_valid"] is False
    assert sci["classes_present"] == [0, 1]
    assert abs(sci["macro_recall"] - sci["balanced_accuracy"]) < 1e-9

    stats = compute_statistical_significance(
        logits, true_slot, perms, subjs, tids, ctids,
        control_preds={"zero_eeg": np.zeros(n, dtype=np.int64)}, n_perm=200, n_boot=100, seed=1,
    )
    assert stats["inference_reliable"] is False
    assert stats["trial_blocked_perm_vs_chance"]["scheme"] == "global_trial_fallback"
    pc = stats["paired_vs_controls"]["zero_eeg"]
    assert "delta_acc_window_weighted" in pc
    assert "observed_10s_acc_window_weighted" in stats


def test_equal_weight_content_group_accuracy_matches_bootstrap_estimand() -> None:
    # Unequal content-group sizes: group A has 10 windows (0% acc), group B has 2 windows (100% acc)
    # Window-weighted = 2/12 = 0.1667; group-weighted = (0.0 + 1.0)/2 = 0.5000
    n = 12
    tids = np.arange(n)
    subjs = np.zeros(n, dtype=np.int64)
    ctids = np.array(["A"] * 10 + ["B"] * 2)
    perms = np.tile(np.arange(4), (n, 1))
    true_slot = np.zeros(n, dtype=np.int64)
    logits = np.zeros((n, 4), dtype=np.float32)
    logits[:10, 1] = 5.0  # wrong on group A
    logits[10:, 0] = 5.0  # right on group B

    stats = compute_statistical_significance(
        logits, true_slot, perms, subjs, tids, ctids,
        control_preds={}, n_perm=50, n_boot=200, seed=7,
    )
    assert abs(stats["observed_10s_acc"] - 0.5) < 1e-9
    assert abs(stats["observed_10s_acc_window_weighted"] - (2.0 / 12.0)) < 1e-9
    assert stats["acc_ci_low"] <= stats["observed_10s_acc"] <= stats["acc_ci_high"]


def test_r1_exporter_parity_against_replay(tmp_path: Path) -> None:
    import src.data.maestro_builder as mb
    from src.evaluation.information_screen import load_fold_logits_npz

    m27 = _load_script("scripts/27_realtime_replay.py", "m27_par_test")
    m28 = _load_script("scripts/28_benchmark_h1b.py", "m28_par_test")
    m29 = _load_script("scripts/29_export_r1_reference_logits.py", "m29_par_test")

    ckpt_dir = tmp_path / "ckpts"
    ckpt_dir.mkdir()
    for f in (0, 1):
        model = build_frozen_h1b_model(torch.device("cpu"))
        torch.save(model.state_dict(), ckpt_dir / f"fold_{f:02d}.pt")

    raw_trial = m28._make_synthetic_raw_trial(seed=23)
    fake_meta = {
        "trials": pd.DataFrame([
            {"trial_id": "eval_002", "kind": "main", "attended_speaker": 2},
            {"trial_id": "eval_001", "kind": "main", "attended_speaker": 1},
            {"trial_id": "practice_001", "kind": "practice", "attended_speaker": 1},
        ]),
        "audio_layout": raw_trial["audio_layout"],
    }
    fake_folds = [
        {"fold": 1, "setting": "within", "train_trials": ["eval_001"], "test_trials": ["eval_002"]},
        {"fold": 0, "setting": "within", "train_trials": ["eval_002"], "test_trials": ["eval_001"]},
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

    cache_dir = tmp_path / "cache"
    exp_dir = tmp_path / "r1_logits"
    rep_dir = tmp_path / "replay_out"

    with (
        patch.object(m29, "load_within_splits", return_value=fake_folds),
        patch.object(m29, "load_metadata_bundle", return_value=fake_meta),
        patch.object(m29, "fetch_json_file", return_value={"eval_001": {}, "eval_002": {}}),
        patch.object(mb, "load_timing_json", return_value=fake_tjson),
        patch.object(mb, "load_eeg_trial", return_value=raw_eeg_ret),
        patch.object(mb, "load_trial_audio_files", return_value=raw_trial["audio_files"]),
    ):
        m29.export_r1_reference_logits(m29.parse_args([
            "--ckpt-dir", str(ckpt_dir),
            "--tier", "R2",
            "--folds", "0", "1",
            "--subjects", "S01", "S02", "S03",
            "--device", "cpu",
            "--cache-dir", str(cache_dir),
            "--out-dir", str(exp_dir),
        ]))

    # Verify exported NPZs load cleanly and have canonical window_index, true_slot, spk_of_slot
    f0 = load_fold_logits_npz(exp_dir / "h1b_fold_00_logits.npz", split_filter="outer_test")
    f1 = load_fold_logits_npz(exp_dir / "h1b_fold_01_logits.npz", split_filter="outer_test")
    assert f0["logits"].shape[1] == 4 and f1["logits"].shape[1] == 4
    for d in (f0, f1):
        for i in range(len(d["window_index"])):
            expected_perm = np.random.default_rng(int(d["window_index"][i])).permutation(4)
            assert np.array_equal(d["spk_of_slot"][i], expected_perm)
            assert 0 <= int(d["true_slot"][i]) < 4

    with (
        patch.object(m27, "load_within_splits", return_value=fake_folds),
        patch.object(m27, "load_metadata_bundle", return_value=fake_meta),
        patch.object(m27, "fetch_json_file", return_value={"eval_001": {}, "eval_002": {}}),
        patch.object(m27, "load_timing_json", return_value=fake_tjson),
        patch.object(m27, "load_eeg_trial", return_value=raw_eeg_ret),
        patch.object(m27, "load_trial_audio_files", return_value=raw_trial["audio_files"]),
    ):
        rep_res = m27.run_realtime_replay(m27.parse_args([
            "--ckpt-dir", str(ckpt_dir),
            "--h1b-logits-dir", str(exp_dir),
            "--require-parity",
            "--tier", "R2",
            "--device", "cpu",
            "--folds", "0", "1",
            "--subjects", "S01", "S02", "S03",
            "--no-prefetch",
            "--n-perm", "50",
            "--n-boot", "50",
            "--cache-dir", str(cache_dir),
            "--out-dir", str(rep_dir),
        ]))

    par = rep_res["parity"]
    assert par["n_windows_compared_against_exported_logits"] == par["n_windows_expected"]
    assert par["slot_order_mismatches_vs_export"] == 0
    assert par["max_logit_abs_diff_vs_export"] < 1e-4
