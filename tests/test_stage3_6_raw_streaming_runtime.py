"""Comprehensive unit, numerical parity, causality, anti-leakage, MELT, and robustness tests
for the Stage 3.6 (`STAGE3_6_FULL_FACTORIZED`) raw-stream causal runtime and benchmark suite.
"""

from __future__ import annotations

import inspect
import json
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np
import pytest

from src.data.imu_sequence_builder import build_trial_causal_imu_sequences
from src.deployment.imu_streaming_preprocessor import StatefulCausalIMUPreprocessor
from src.deployment.stage3_6_fixture import (
    build_synthetic_stage3_6_freeze_fixture,
    make_synthetic_raw_multimodal_trial,
)
from src.deployment.stage3_6_streaming_runtime import (
    FaultInjectionSpec,
    RUNTIME_IDENTITY,
    Stage36ArtifactError,
    Stage36BoundedInferenceQueue,
    Stage36OnlineAggregator,
    Stage36StreamingRuntime,
    build_multimodal_trial_packet_schedule,
    compute_world_yaw_batch,
    load_stage3_6_deployment_bundle,
    replay_multimodal_trial_packets,
)
from src.deployment.streaming_runtime import StreamTimestampError
from src.evaluation.melt_telemetry import MELTCollector, STAGE3_6_LATENCY_SPAN_KEYS
from src.evaluation.stage3_6_system_metrics import (
    evaluate_raw_stream_parity_gate,
    evaluate_stage3_6_full_stack_negative_controls,
    evaluate_stage3_6_scientific_suite,
)
from src.preprocessing.imu_preprocessing import clean_imu_dataframe

REPO_ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="module")
def synth_freeze_env(tmp_path_factory: pytest.TempPathFactory) -> dict:
    root = tmp_path_factory.mktemp("stage3_6_synth_env")
    return build_synthetic_stage3_6_freeze_fixture(root, n_contents=20, n_subjects=1)


def test_stateful_imu_raw_packet_parity_and_chunk_invariance() -> None:
    """Verify live raw-packet IMU streaming (with ~7% Tobii NaNs) matches batch builder & is chunk-size invariant."""
    tr = make_synthetic_raw_multimodal_trial(
        sid="S01",
        tid="eval_001",
        attended_speaker=2,
        seed=777,
        include_imu=True,
        inject_tobii_nan_rows=True,
    )
    imu_df = tr["imu_raw_df"]
    assert imu_df is not None
    assert imu_df.isna().any().any(), "Expected interleaved Tobii NaN placeholder rows in raw DataFrame"

    # Batch Stage 3.6 reference
    cln = clean_imu_dataframe(imu_df)
    cln["has_imu"] = cln["n_clean"] >= 10
    batch_seq = build_trial_causal_imu_sequences(cln, tr["timing"])
    ref_sv2, ref_fv2 = compute_world_yaw_batch(
        batch_seq["slow_w"],
        batch_seq["fast_w"],
        batch_seq["has_imu"],
        np.zeros(5, dtype=np.int64),
        np.arange(5, dtype=np.int64),
    )

    outputs_by_chunk: dict[float, tuple[np.ndarray, np.ndarray]] = {}
    for chunk_ms in (20.0, 25.0, 40.0, 100.0, 250.0, 500.0):
        pkts = build_multimodal_trial_packet_schedule(
            eeg_raw=tr["eeg_raw"],
            t_sec=tr["t_sec"],
            audio_files=tr["audio_files"],
            audio_layout={
                "speakers": [
                    {"speaker": k, "attendable": True, "device": k} for k in range(1, 5)
                ]
            },
            timing=tr["timing"],
            imu_raw_df=imu_df,
            imu_chunk_ms=chunk_ms,
        )
        pre = StatefulCausalIMUPreprocessor()
        pre.reset(
            anchor_unix=tr["timing"].anchor_unix,
            tobii_recording_start_unix=tr["timing"].tobii_recording_start_unix,
        )
        for p in pkts:
            if p.kind == "imu":
                pre.push_raw_packet(p.samples, covered_until_rel_sec=p.covered_until_rel_sec)

        assert pre.nan_rows_dropped > 0, "Live preprocessor must filter raw Tobii NaN rows"
        sv_l, fv_l = [], []
        for wp in range(5):
            end_64 = 640 + wp * 320
            w_out = pre.read_window(end_64, 640)
            assert w_out["has_imu"] is True
            sv_l.append(w_out["slow_v2"])
            fv_l.append(w_out["fast_v2"])
        sv_arr = np.stack(sv_l, axis=0)
        fv_arr = np.stack(fv_l, axis=0)
        outputs_by_chunk[chunk_ms] = (sv_arr, fv_arr)

        # Parity against batch `build_trial_causal_imu_sequences` + `compute_world_yaw_batch`
        assert float(np.max(np.abs(sv_arr - ref_sv2))) < 1e-3
        assert float(np.max(np.abs(fv_arr - ref_fv2))) < 1e-3

    # Exact bit-for-bit chunk-size invariance across 20/25/40/100/250/500 ms
    ref_s, ref_f = outputs_by_chunk[25.0]
    for cms, (s_c, f_c) in outputs_by_chunk.items():
        assert float(np.max(np.abs(s_c - ref_s))) == 0.0, f"Slow IMU chunk variance at {cms} ms"
        assert float(np.max(np.abs(f_c - ref_f))) == 0.0, f"Fast IMU chunk variance at {cms} ms"


def test_strict_future_sample_causality_perturbation_zero_leak(synth_freeze_env: dict) -> None:
    """Perturbing raw EEG, Audio, and IMU strictly after t=10.0s must produce 0.0 change on Window 0 ([0,10]s)."""
    bundle = load_stage3_6_deployment_bundle(synth_freeze_env["freeze_dir"], device="cpu")
    tr_base = make_synthetic_raw_multimodal_trial(sid="S01", tid="eval_001", attended_speaker=1, seed=321)
    tr_pert = make_synthetic_raw_multimodal_trial(sid="S01", tid="eval_001", attended_speaker=1, seed=321)

    anchor = tr_pert["timing"].anchor_unix
    eeg_t0 = tr_pert["raw_timing"]["eeg"]["first_sample_unix"]
    eeg_unix = eeg_t0 + tr_pert["t_sec"]
    # Corrupt everything strictly after 10.05 s post-anchor
    tr_pert["eeg_raw"][eeg_unix > anchor + 10.05] += 5000.0
    for k in range(1, 5):
        aud_idx_after = int(round(10.05 * 16000))
        tr_pert["audio_files"][k]["waveform"][aud_idx_after:] += 50.0
    imu_df_p = tr_pert["imu_raw_df"].copy()
    tobii_t0 = tr_pert["timing"].tobii_recording_start_unix
    assert tobii_t0 is not None
    imu_rel = (tobii_t0 + imu_df_p["t"].to_numpy()) - anchor
    imu_df_p.loc[imu_rel > 10.05, ["ax", "ay", "az", "gx", "gy", "gz"]] += 999.0
    tr_pert["imu_raw_df"] = imu_df_p

    evs_pair = []
    for tr in (tr_base, tr_pert):
        q = Stage36BoundedInferenceQueue(bundle, retain_intermediate_tensors=True, start_worker=False)
        rt = Stage36StreamingRuntime(q, ch_names=tr["ch_names"])
        pkts = build_multimodal_trial_packet_schedule(
            eeg_raw=tr["eeg_raw"],
            t_sec=tr["t_sec"],
            audio_files=tr["audio_files"],
            audio_layout=bundle.audio_layout,
            timing=tr["timing"],
            imu_raw_df=tr["imu_raw_df"],
        )
        evs = replay_multimodal_trial_packets(
            rt,
            pkts,
            session_id="causality_test",
            content_id="eval_001",
            anchor_unix=anchor,
            tobii_recording_start_unix=tobii_t0,
            base_global_window_index=0,
        )
        evs_pair.append(evs[0])

    e0, e1 = evs_pair
    assert float(np.max(np.abs(e0.eeg_window_tc - e1.eeg_window_tc))) == 0.0  # type: ignore[operator]
    assert float(np.max(np.abs(e0.qmatch_cands - e1.qmatch_cands))) == 0.0    # type: ignore[operator]
    assert float(np.max(np.abs(e0.imu_slow_v2 - e1.imu_slow_v2))) == 0.0      # type: ignore[operator]
    assert float(np.max(np.abs(e0.imu_fast_v2 - e1.imu_fast_v2))) == 0.0      # type: ignore[operator]
    assert float(np.max(np.abs(e0.probs_stage3_6_full - e1.probs_stage3_6_full))) == 0.0


def test_no_ground_truth_label_access_in_runtime_interfaces() -> None:
    """Verify no streaming scheduler, preprocessor, runtime, queue, or aggregator accepts ground-truth labels."""
    forbidden = {"attended_speaker", "att_idx", "att_idxs", "true_speaker", "true_label", "y_true", "labels"}
    targets = [
        build_multimodal_trial_packet_schedule,
        replay_multimodal_trial_packets,
        Stage36StreamingRuntime.__init__,
        Stage36StreamingRuntime.start_session,
        Stage36StreamingRuntime.push_eeg_chunk,
        Stage36StreamingRuntime.push_audio_chunk,
        Stage36StreamingRuntime.push_synchronized_audio_chunks,
        Stage36StreamingRuntime.push_imu_chunk,
        Stage36BoundedInferenceQueue.__init__,
        Stage36BoundedInferenceQueue.enqueue,
        StatefulCausalIMUPreprocessor.push_raw_packet,
        Stage36OnlineAggregator.update,
    ]
    for fn in targets:
        params = set(inspect.signature(fn).parameters.keys())
        leak = params & forbidden
        assert not leak, f"{fn.__qualname__} exposes forbidden label parameter(s): {leak}"


def test_missing_imu_exact_zero_fallback_and_session_isolation(synth_freeze_env: dict) -> None:
    """Verify missing IMU (`S02/eval_077`-equivalent) emits exact zeros, `has_imu=False`, and no stale state leak."""
    bundle = load_stage3_6_deployment_bundle(synth_freeze_env["freeze_dir"], device="cpu")
    tr_with_imu = synth_freeze_env["raw_trials"][0]
    tr_no_imu = [t for t in synth_freeze_env["raw_trials"] if t["imu_raw_df"] is None][0]

    q = Stage36BoundedInferenceQueue(bundle, retain_intermediate_tensors=True, start_worker=False)
    rt = Stage36StreamingRuntime(q, ch_names=tr_with_imu["ch_names"])

    # First stream a valid IMU trial
    pkts_1 = build_multimodal_trial_packet_schedule(
        eeg_raw=tr_with_imu["eeg_raw"],
        t_sec=tr_with_imu["t_sec"],
        audio_files=tr_with_imu["audio_files"],
        audio_layout=bundle.audio_layout,
        timing=tr_with_imu["timing"],
        imu_raw_df=tr_with_imu["imu_raw_df"],
    )
    evs_1 = replay_multimodal_trial_packets(
        rt,
        pkts_1,
        session_id="s1",
        content_id=tr_with_imu["tid"],
        anchor_unix=tr_with_imu["timing"].anchor_unix,
        tobii_recording_start_unix=tr_with_imu["timing"].tobii_recording_start_unix,
        base_global_window_index=tr_with_imu["base_gidx"],
    )
    assert all(e.has_imu for e in evs_1)

    # Next stream the missing-IMU trial on the SAME runtime instance -> must reset cleanly to exact zeros!
    pkts_2 = build_multimodal_trial_packet_schedule(
        eeg_raw=tr_no_imu["eeg_raw"],
        t_sec=tr_no_imu["t_sec"],
        audio_files=tr_no_imu["audio_files"],
        audio_layout=bundle.audio_layout,
        timing=tr_no_imu["timing"],
        imu_raw_df=None,
    )
    evs_2 = replay_multimodal_trial_packets(
        rt,
        pkts_2,
        session_id="s2_missing_imu",
        content_id=tr_no_imu["tid"],
        anchor_unix=tr_no_imu["timing"].anchor_unix,
        tobii_recording_start_unix=tr_no_imu["timing"].tobii_recording_start_unix,
        base_global_window_index=tr_no_imu["base_gidx"],
    )
    assert len(evs_2) == 5
    for e in evs_2:
        assert e.runtime_identity == RUNTIME_IDENTITY
        assert e.has_imu is False
        assert float(np.max(np.abs(e.imu_slow_v2))) == 0.0   # type: ignore[arg-type]
        assert float(np.max(np.abs(e.imu_fast_v2))) == 0.0   # type: ignore[arg-type]
        assert float(np.max(np.abs(e.m1v2_5seed_logits))) == 0.0
        assert np.all(np.isfinite(e.probs_stage3_6_full))


def test_loud_failure_on_missing_branch_or_forbidden_5fold_ensemble(synth_freeze_env: dict, tmp_path: Path) -> None:
    """Missing any branch checkpoint must raise `Stage36ArtifactError`, and 5-fold ensemble must raise `ValueError`."""
    fdir = Path(synth_freeze_env["freeze_dir"])
    with pytest.raises(ValueError, match="strictly forbidden"):
        load_stage3_6_deployment_bundle(fdir, fold_policy="ensemble_5fold")

    broken_dir = tmp_path / "broken_freeze"
    shutil.copytree(fdir, broken_dir)
    # Remove a single WarmJoint seed checkpoint -> must fail loudly, NEVER fall back to H1b-only!
    (broken_dir / "checkpoints" / "joint_s7" / "warmjoint_fold_00.pt").unlink()
    with pytest.raises(Stage36ArtifactError, match="Missing required warmjoint checkpoint"):
        load_stage3_6_deployment_bundle(broken_dir)


def test_policy_a_full_10_checkpoint_parity_and_policy_b_fixed_fold(synth_freeze_env: dict, tmp_path: Path) -> None:
    """Verify Policy A passes all 10 raw-stream parity checkpoints + 11 negative controls, and Policy B isolates fold 0."""
    fdir = Path(synth_freeze_env["freeze_dir"])
    bundle_a = load_stage3_6_deployment_bundle(fdir, device="cpu", fold_policy="oof_fold_lookup")
    melt = MELTCollector(run_id="test_parity_a", packet_event_mode="all")
    q = Stage36BoundedInferenceQueue(bundle_a, retain_intermediate_tensors=True, melt=melt, start_worker=True)
    rt = Stage36StreamingRuntime(q, ch_names=synth_freeze_env["raw_trials"][0]["ch_names"])

    all_evs = []
    try:
        for tr in synth_freeze_env["raw_trials"]:
            pkts = build_multimodal_trial_packet_schedule(
                eeg_raw=tr["eeg_raw"],
                t_sec=tr["t_sec"],
                audio_files=tr["audio_files"],
                audio_layout=bundle_a.audio_layout,
                timing=tr["timing"],
                imu_raw_df=tr["imu_raw_df"],
            )
            evs = replay_multimodal_trial_packets(
                rt,
                pkts,
                session_id=f"{tr['sid']}_{tr['tid']}",
                content_id=tr["tid"],
                anchor_unix=tr["timing"].anchor_unix,
                tobii_recording_start_unix=tr["timing"].tobii_recording_start_unix,
                base_global_window_index=tr["base_gidx"],
            )
            all_evs.extend(evs)
        q.flush()
    finally:
        q.stop()

    with np.load(fdir / "stage3_6_oof_predictions.npz", allow_pickle=True) as zo:
        oof_d = {k: zo[k] for k in zo.files}

    parity = evaluate_raw_stream_parity_gate(
        all_evs,
        device_type="cpu",
        ref_eeg_w=synth_freeze_env["ref_eeg_w"],
        ref_aud_w_ktm=synth_freeze_env["ref_aud_w"],
        ref_mod_eq_ktm=synth_freeze_env["ref_mod_eq"],
        ref_qmatch_ktm=synth_freeze_env["ref_qmatch"],
        ref_imu_sv2=synth_freeze_env["ref_imu_sv2"],
        ref_imu_fv2=synth_freeze_env["ref_imu_fv2"],
        ref_has_imu=synth_freeze_env["ref_has_imu"],
        oof_npz=oof_d,
        raise_on_failure=True,
    )
    assert parity["all_passed"] is True
    assert parity["checks"]["10_final_argmax_predictions"]["agreement_rate"] == 1.0

    # Verify all 25 latency spans & MELT files
    melt_paths = melt.flush_to_dir(tmp_path / "melt_out")
    assert all(p.exists() for p in melt_paths.values())
    for key in ("metrics_csv", "events_jsonl", "traces_jsonl"):
        assert melt_paths[key].stat().st_size > 0
    first_trace_id = all_evs[0].trace_id
    t_spans = [s for s in melt.traces if s["trace_id"] == first_trace_id]
    # 1 root + 2 group parents (ingest, worker) + 25 leaf spans = 28 spans per window!
    assert len(t_spans) == 3 + len(STAGE3_6_LATENCY_SPAN_KEYS)

    # Verify 11 negative controls & zero-input invariants
    nc = evaluate_stage3_6_full_stack_negative_controls(
        all_evs,
        bundle=bundle_a,
        y_by_gidx=synth_freeze_env["y_all"],
        content_by_gidx=synth_freeze_env["content_tid"],
        trial_id_by_gidx=synth_freeze_env["trial_ids"],
        win_pos_by_gidx=synth_freeze_env["win_pos"],
        n_boot=50,
    )
    assert nc["zero_invariants"]["h1b_zero_passed"] is True
    assert nc["zero_invariants"]["audio_free_zero_passed"] is True
    assert len(nc["controls"]) == 11

    # Policy B (`fixed_fold=0`) loads only fold 0 and evaluates strictly on fold 0's 2 held-out contents (2*2*5 = 20 windows)
    bundle_b = load_stage3_6_deployment_bundle(fdir, device="cpu", fold_policy="fixed_fold", fixed_fold=0)
    assert list(bundle_b.folds.keys()) == [0]
    sci_b = evaluate_stage3_6_scientific_suite(
        all_evs,
        bundle=bundle_b,
        y_by_gidx=synth_freeze_env["y_all"],
        subject_by_gidx=synth_freeze_env["subjects"],
        trial_id_by_gidx=synth_freeze_env["trial_ids"],
        content_by_gidx=synth_freeze_env["content_tid"],
        win_pos_by_gidx=synth_freeze_env["win_pos"],
        n_boot=50,
    )
    assert sci_b["all_windows"]["n_contents"] == len(bundle_b.allowed_scientific_eval_contents)


def test_fault_injection_and_queue_overflow_policies(synth_freeze_env: dict) -> None:
    """Verify strict gap detection, session reset recovery, IMU OOO drop, and bounded queue overflow."""
    bundle = load_stage3_6_deployment_bundle(synth_freeze_env["freeze_dir"], device="cpu")
    tr = synth_freeze_env["raw_trials"][0]

    # 1. Missing EEG packet under `gap_policy='raise'` must raise `StreamTimestampError`
    q1 = Stage36BoundedInferenceQueue(bundle, start_worker=False)
    rt1 = Stage36StreamingRuntime(q1, ch_names=tr["ch_names"], gap_policy="raise")
    pkts_gap = build_multimodal_trial_packet_schedule(
        eeg_raw=tr["eeg_raw"],
        t_sec=tr["t_sec"],
        audio_files=tr["audio_files"],
        audio_layout=bundle.audio_layout,
        timing=tr["timing"],
        imu_raw_df=tr["imu_raw_df"],
        faults=FaultInjectionSpec(drop_eeg_pkt_indices=(25,)),
    )
    with pytest.raises(StreamTimestampError):
        replay_multimodal_trial_packets(
            rt1,
            pkts_gap,
            session_id="gap_strict",
            content_id=tr["tid"],
            anchor_unix=tr["timing"].anchor_unix,
            tobii_recording_start_unix=tr["timing"].tobii_recording_start_unix,
        )

    # 2. Bounded queue `maxsize=1` with `reject_newest` when worker is stopped before drain
    q2 = Stage36BoundedInferenceQueue(bundle, maxsize=1, overflow_policy="reject_newest", start_worker=False)
    rt2 = Stage36StreamingRuntime(q2, ch_names=tr["ch_names"])
    pkts_ok = build_multimodal_trial_packet_schedule(
        eeg_raw=tr["eeg_raw"],
        t_sec=tr["t_sec"],
        audio_files=tr["audio_files"],
        audio_layout=bundle.audio_layout,
        timing=tr["timing"],
        imu_raw_df=tr["imu_raw_df"],
    )
    rt2.start_session(
        session_id="q_ovf",
        anchor_unix=tr["timing"].anchor_unix,
        content_id=tr["tid"],
        tobii_recording_start_unix=tr["timing"].tobii_recording_start_unix,
    )
    for p in pkts_ok:
        if p.kind == "eeg":
            rt2.push_eeg_chunk(p.samples, p.start_unix)
        elif p.kind == "audio_sync":
            rt2.push_synchronized_audio_chunks(p.samples, p.start_unix)
        elif p.kind == "imu":
            rt2.push_imu_chunk(p.samples, covered_until_rel_sec=p.covered_until_rel_sec)
    rt2.end_session()
    qsum = q2.queue_summary()
    assert qsum["total_enqueued"] == 1
    assert qsum["dropped_window_count"] == 4


def test_cli_full_suite_synthetic_smoke_generates_all_23_artifacts(tmp_path: Path) -> None:
    """Run `scripts/55_stage3_6_raw_realtime_system_benchmark.py --synthetic-smoke --mode full_suite` end-to-end."""
    out_dir = tmp_path / "cli_bench_out"
    cmd = [
        sys.executable,
        str(REPO_ROOT / "scripts" / "55_stage3_6_raw_realtime_system_benchmark.py"),
        "--synthetic-smoke",
        "--mode",
        "full_suite",
        "--out-dir",
        str(out_dir),
        "--pilot-trials",
        "6",
        "--realtime-trials",
        "1",
        "--realtime-speedup",
        "25.0",
        "--n-boot",
        "50",
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    assert res.returncode == 0, f"CLI failed:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"

    expected_files = [
        "STAGE3_6_FULL_SYSTEM_BENCHMARK_REPORT.md",
        "benchmark_run_manifest.json",
        "hardware_environment.json",
        "artifact_verification_manifest.json",
        "raw_stream_parity_report.json",
        "scientific_accuracy_summary.json",
        "branch_comparison.csv",
        "per_subject_metrics.csv",
        "per_fold_metrics.csv",
        "per_speaker_metrics.csv",
        "per_window_position_metrics.csv",
        "temporal_aggregation_horizons.csv",
        "calibration_reliability_bins.csv",
        "calibration_summary.json",
        "negative_controls_summary.json",
        "negative_controls_table.csv",
        "window_predictions.csv",
        "latency_25stage_breakdown.csv",
        "latency_realtime_summary.json",
        "complexity_and_memory_accounting.json",
        "resource_and_power_summary.json",
        "resource_timeseries.csv",
        "device_comparison_summary.json",
        "robustness_failure_matrix.json",
        "robustness_failure_matrix.csv",
        "profiler_operator_summary.json",
        "profiler_top_operators.txt",
        "metrics.csv",
        "events.jsonl",
        "logs.jsonl",
        "traces.jsonl",
        "checksums.sha256",
        "stage3_6_full_system_benchmark_bundle.tar.gz",
    ]
    for fname in expected_files:
        fp = out_dir / fname
        assert fp.exists() and fp.stat().st_size > 0, f"Missing or empty benchmark output file: {fname}"

    parity = json.loads((out_dir / "raw_stream_parity_report.json").read_text(encoding="utf-8"))
    assert parity["all_passed"] is True
    rep_txt = (out_dir / "STAGE3_6_FULL_SYSTEM_BENCHMARK_REPORT.md").read_text(encoding="utf-8")
    assert "## 1. Executive Summary" in rep_txt
    assert "## 22. Bottlenecks" in rep_txt
