"""Stage 6 tests: decoupled streaming runtime, MELT telemetry, and backward compatibility."""

from __future__ import annotations

import csv
import importlib.util
import json
from pathlib import Path
import threading
import time

import numpy as np
import pytest
import torch

from src.deployment.audio_controller import AudioControllerConfig, ConfidenceAwareAudioController
from src.deployment.audio_source_manager import SourceDetection
from src.deployment.stage3_6_streaming_runtime import (
    DynamicAADRuntimeConfig,
    DynamicAADStreamingRuntime,
    DynamicCandidateRollingAdapter,
    RUNTIME_IDENTITY,
)
from src.evaluation.melt_telemetry import (
    DYNAMIC_AAD_METRIC_KEYS,
    MELTCollector,
    STAGE3_6_LATENCY_SPAN_KEYS,
    VALID_MELT_EVENT_TYPES,
)
from src.models.dynamic_candidate_aad import DynamicCandidateAADNet


def _load_stage6_script():
    path = Path(__file__).resolve().parents[1] / "scripts" / "66_dynamic_aad_streaming_e2e.py"
    spec = importlib.util.spec_from_file_location("stage6_e2e_script", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class _SlowSelector(DynamicCandidateAADNet):
    """Test selector that sleeps during forward to verify audio callback decoupling."""

    def __init__(self, sleep_ms: float = 35.0) -> None:
        super().__init__(rel_dim=14, use_imu_encoder=False)
        self.sleep_ms = float(sleep_ms)

    def forward(self, **kwargs):
        time.sleep(self.sleep_ms / 1000.0)
        return super().forward(**kwargs)


def test_decoupled_audio_callback_latency_under_slow_inference() -> None:
    """Audio callback p99 latency stays < 5.0 ms even while neural forward blocks for 35 ms."""
    torch.manual_seed(0)
    selector = _SlowSelector(sleep_ms=35.0)
    melt = MELTCollector(run_id="test_decoupled")
    cfg = DynamicAADRuntimeConfig(
        k_max=6,
        hop_sec=0.5,
        filter_mode="hmm",
        controller_mode="A_conf",
        confirm_hits=1,
        audio_callback_budget_ms=5.0,
    )
    rt = DynamicAADStreamingRuntime(selector, cfg=cfg, melt=melt, device="cpu")
    rt.start_session("decoupled_s0")

    n_samples = 320  # 20 ms at 16 kHz
    rng = np.random.default_rng(7)
    streams = {f"src_{i}": 0.1 * rng.standard_normal(n_samples) for i in range(4)}

    stop = threading.Event()

    def _audio_cb() -> None:
        while not stop.is_set():
            out = rt.render_audio_frame(streams)
            assert out.shape == (n_samples,)
            assert np.all(np.isfinite(out))
            time.sleep(0.005)

    t_aud = threading.Thread(target=_audio_cb, daemon=True)
    t_aud.start()
    try:
        dets = [
            SourceDetection(
                direction=np.array([np.sin(ang), 0.0, np.cos(ang)]),
                stream_id=f"src_{i}",
                source_id=f"src_{i}",
                confidence=0.9,
            )
            for i, ang in enumerate(np.radians([-67.5, -22.5, 22.5, 67.5]))
        ]
        rf = torch.zeros((1, 6, 14), dtype=torch.float32)
        rf[0, :4, -3:] = 0.8
        ea = torch.tensor([[1.2, -0.4, -0.4, -0.4, 0.0, 0.0]], dtype=torch.float32)
        for h in range(4):
            res = rt.step_hop(t_rel_sec=float(h + 1) * 0.5, detections=dets, rel_feats=rf, ea_logits=ea)
            assert res["active_k"] == 4
            assert not res["deadline_missed"]
    finally:
        stop.set()
        t_aud.join(timeout=2.0)
        rt.end_session()

    cb = rt.get_audio_callback_stats()
    assert cb["count"] >= 10
    assert cb["p99_ms"] < 5.0, f"Expected audio callback p99 < 5.0 ms, got {cb['p99_ms']:.4f} ms"


@pytest.mark.parametrize("filter_mode", ["ema", "hmm"])
@pytest.mark.parametrize("controller_mode", ["A_conf", "B_heintz", "C_hybrid"])
def test_runtime_all_filter_and_controller_modes_dynamic_k(filter_mode: str, controller_mode: str) -> None:
    torch.manual_seed(1)
    selector = DynamicCandidateAADNet(rel_dim=14, use_imu_encoder=False)
    cfg = DynamicAADRuntimeConfig(
        k_max=6,
        hop_sec=0.5,
        filter_mode=filter_mode,
        controller_mode=controller_mode,
        confirm_hits=1,
    )
    rt = DynamicAADStreamingRuntime(selector, cfg=cfg, device="cpu")
    rt.start_session(f"dyn_{filter_mode}_{controller_mode}")

    k_sched = [4, 3, 5, 2]
    az = [-67.5, -22.5, 22.5, 67.5, -45.0, 45.0]
    for h, k_t in enumerate(k_sched):
        dets = [
            SourceDetection(
                direction=np.array([np.sin(np.radians(az[i])), 0.0, np.cos(np.radians(az[i]))]),
                stream_id=f"src_{i}",
                source_id=f"src_{i}",
                confidence=0.9,
            )
            for i in range(k_t)
        ]
        rf = torch.zeros((1, 6, 14), dtype=torch.float32)
        rf[0, :k_t, -3:] = 0.8
        ea = torch.zeros((1, 6), dtype=torch.float32)
        ea[0, 0] = 1.5
        res = rt.step_hop(t_rel_sec=float(h + 1) * 0.5, detections=dets, rel_feats=rf, ea_logits=ea)
        assert res["active_k"] >= 1
        assert np.isclose(np.sum(res["probs"]), 1.0, atol=1e-5)
        assert np.isclose(np.sum(res["posterior"]), 1.0, atol=1e-5)
        streams = {f"src_{i}": np.zeros(160, dtype=np.float64) for i in range(k_t)}
        out = rt.render_audio_frame(streams)
        assert np.all(np.isfinite(out))
    rt.end_session()


def test_stage6_script_synthetic_smoke_and_melt_files(tmp_path: Path) -> None:
    mod = _load_stage6_script()
    out_dir = tmp_path / "e2e_out"
    rc = mod.main([
        "--synthetic-smoke",
        "--duration-sec", "1.5",
        "--hop-sec", "0.5",
        "--audio-frame-ms", "20",
        "--speedup", "1.0",
        "--out-dir", str(out_dir),
    ])
    assert rc == 0

    summary_path = out_dir / "summary.json"
    assert summary_path.exists()
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    assert summary["data_label"] == "SYNTHETIC_CI_SMOKE_ONLY_NOT_REAL_PERFORMANCE"
    assert summary["deadline_missed"] == 0
    assert summary["audio_callback_stats"]["p99_ms"] < 5.0
    assert summary["n_hops"] == 3

    for fname in ("metrics.csv", "events.jsonl", "logs.jsonl", "traces.jsonl"):
        p = out_dir / fname
        assert p.exists(), f"Missing MELT file: {fname}"
        assert p.stat().st_size > 0, f"Empty MELT file: {fname}"

    with open(out_dir / "metrics.csv", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 3
    for col in ("active_k", "audio_callback_ms", "deadline_missed", "filter_type", "controller_mode"):
        assert col in rows[0], f"Missing MELT column: {col}"

    events = [json.loads(line) for line in (out_dir / "events.jsonl").read_text(encoding="utf-8").splitlines() if line]
    assert any(e["event_type"] == "session_start" for e in events)
    assert any(e["event_type"] == "prediction_emitted" for e in events)
    assert any(e["event_type"] == "session_end" for e in events)

    traces = [json.loads(line) for line in (out_dir / "traces.jsonl").read_text(encoding="utf-8").splitlines() if line]
    assert len(traces) > 0
    assert {"trace_id", "span_id", "parent_span_id", "duration_ms"} <= set(traces[0].keys())


def test_stage6_script_fails_closed_without_real_artifacts(tmp_path: Path) -> None:
    mod = _load_stage6_script()
    rc = mod.main([
        "--data-npz", str(tmp_path / "missing.npz"),
        "--selector-ckpt", str(tmp_path / "missing.pt"),
        "--out-dir", str(tmp_path / "out"),
    ])
    assert rc == 2


def test_melt_collector_mixed_rows_and_backward_compat(tmp_path: Path) -> None:
    assert RUNTIME_IDENTITY == "STAGE3_6_FULL_FACTORIZED"
    assert len(STAGE3_6_LATENCY_SPAN_KEYS) == 25
    assert "track_birth" in VALID_MELT_EVENT_TYPES
    assert "active_k" in DYNAMIC_AAD_METRIC_KEYS

    melt = MELTCollector(run_id="mixed_test")
    melt.record_event("session_start", session_id="s1")
    melt.record_log("INFO", "test", "hello", session_id="s1")
    melt.append_metric_row({"run_id": "mixed_test", "window_seq_id": 0, "eeg_filter_ms": 1.2})
    melt.record_dynamic_aad_hop_metrics(
        hop_seq_id=1,
        session_id="s1",
        t_rel_sec=0.5,
        device="cpu",
        active_k=4,
        audio_callback_ms=0.4,
    )
    paths = melt.flush_to_dir(tmp_path / "melt_mixed")
    for p in paths.values():
        assert p.exists() and p.stat().st_size > 0

    with open(paths["metrics_csv"], encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 2

    # Backward compatibility of DynamicCandidateRollingAdapter
    selector = DynamicCandidateAADNet(rel_dim=14, use_imu_encoder=False)
    ctrl = ConfidenceAwareAudioController(AudioControllerConfig(n_candidates=4))
    adapter = DynamicCandidateRollingAdapter(selector, ctrl, hop_sec=1.0, device=torch.device("cpu"))
    rf = torch.zeros((1, 4, 14), dtype=torch.float32)
    rf[0, :, -3:] = 0.8
    ea = torch.tensor([[1.0, 0.0, 0.0, 0.0]], dtype=torch.float32)
    out = adapter.step_selector(rel_feats=rf, ea_logits=ea, source_ids=["a", "b", "c", "d"])
    assert out["probs"].shape == (4,)
    assert np.isclose(np.sum(out["probs"]), 1.0, atol=1e-5)


def test_step1a_real_flac_live_sensors_and_fold_guard(tmp_path: Path) -> None:
    import importlib
    import soundfile as sf

    s66 = importlib.import_module("scripts.66_dynamic_aad_streaming_e2e")

    # 1. Anti-leakage fold guard
    manifest_p = tmp_path / "manifest.json"
    manifest_p.write_text(json.dumps({
        "folds": [{"fold": 0, "train_gidx": [0, 1], "outer_test_gidx": [10, 11, 12, 13]}]
    }), encoding="utf-8")
    s66.verify_fold_matched_indices(manifest_p, fold_id=0, eval_indices=[10, 11])
    with pytest.raises(ValueError, match="Fold-leakage guard"):
        s66.verify_fold_matched_indices(manifest_p, fold_id=0, eval_indices=[0, 10])

    # 2. Real .flac load + live sensor-to-feature loop + real SI-SDR
    sr = 16000
    t = np.arange(sr * 3, dtype=np.float32) / sr
    flac_dir = tmp_path / "flacs"
    flac_dir.mkdir()
    for k in range(4):
        sf.write(str(flac_dir / f"spk_{k}.flac"), (0.2 * np.sin(2 * np.pi * (180 + 60 * k) * t)).astype(np.float32), sr)

    streams = s66._load_real_flac_streams(flac_dir, k_max=4, sample_rate_hz=sr)
    assert set(streams.keys()) == {"src_0", "src_1", "src_2", "src_3"}

    n_hops, t_win = 4, 32
    g_dir = np.zeros((n_hops, t_win, 3), dtype=np.float32)
    g_dir[:, :, 0] = -0.92  # looking near speaker 0 (-67.5 deg)
    g_dir[:, :, 2] = 0.38
    g_val = np.ones((n_hops, t_win), dtype=np.float32)
    ig = np.zeros((n_hops, t_win, 3), dtype=np.float32)
    ia = np.zeros((n_hops, t_win, 3), dtype=np.float32)
    iv = np.ones((n_hops, t_win), dtype=np.float32)
    ea = np.tile(np.array([[2.5, -0.5, -0.5, -0.5]], dtype=np.float32), (n_hops, 1))

    selector = DynamicCandidateAADNet(rel_dim=14, use_imu_encoder=False)
    selector.eval()
    summary = s66.run_streaming_e2e(
        selector=selector,
        out_dir=tmp_path / "step1a_out",
        filter_mode="hmm",
        controller_mode="A_conf",
        hop_sec=0.25,
        duration_sec=1.0,
        k_max=4,
        speedup=4.0,
        data_label="TEST_REAL_FLAC_LIVE_SENSORS",
        ea_logits_seq=ea,
        gaze_dir_seq=g_dir,
        gaze_valid_seq=g_val,
        imu_gyro_seq=ig,
        imu_acc_seq=ia,
        imu_valid_seq=iv,
        target_idx=0,
        active_k_schedule=[4, 4, 4, 4],
        extra_audio_streams=streams,
    )
    assert summary["deadline_missed"] == 0
    assert summary["renderer_telemetry"]["clipping_rate"] == 0.0
    assert summary["renderer_telemetry"]["max_output_peak"] <= 0.95
    assert summary["real_audio_metrics"] is not None
    assert np.isfinite(summary["real_audio_metrics"]["si_sdr_gain_db"])
