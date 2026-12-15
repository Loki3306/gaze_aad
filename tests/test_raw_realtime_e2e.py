"""Tests for Step 1A-Full: true raw-to-output causal streaming pipeline & ms telemetry."""

from __future__ import annotations

import importlib
import json
from pathlib import Path

import numpy as np
import torch

from src.deployment.audio_source_manager import SourceDetection
from src.deployment.raw_realtime_pipeline import CausalZOHGazeTracker, RawDynamicAADPipeline
from src.deployment.stage3_6_streaming_runtime import DynamicAADRuntimeConfig, DynamicAADStreamingRuntime
from src.evaluation.melt_telemetry import MELTCollector
from src.models.dynamic_candidate_aad import DynamicCandidateAADNet
from src.models.ref_c_aad import RefCAADModel


def test_causal_zoh_gaze_tracker_strict_causality() -> None:
    t = np.arange(0.0, 12.0, 0.02, dtype=np.float64)
    g = np.tile(np.array([[0.0, 0.0, 1.0]], dtype=np.float32), (len(t), 1))
    v = np.ones(len(t), dtype=bool)

    tr1 = CausalZOHGazeTracker()
    tr1.push_samples(t, g, v)
    w1, m1 = tr1.read_window(640, 640)

    # Perturb all samples strictly after 10.0s (640/64Hz)
    g2 = g.copy()
    g2[t > 10.01] = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    tr2 = CausalZOHGazeTracker()
    tr2.push_samples(t, g2, v)
    w2, m2 = tr2.read_window(640, 640)

    assert np.array_equal(w1, w2)
    assert np.array_equal(m1, m2)


def test_raw_pipeline_warmup_to_active_and_cli_smoke(tmp_path: Path) -> None:
    s67 = importlib.import_module("scripts.67_dynamic_aad_raw_realtime_e2e")

    # Fail closed without --synthetic-smoke or real-data args
    assert s67.main([]) == 2

    # Warm-up -> active transition via direct API
    ref = RefCAADModel(n_eeg_ch=6, n_segments=1, audio_n_bands=8, direction="centred").eval()
    sel = DynamicCandidateAADNet(rel_dim=14, use_imu_encoder=True).eval()
    melt = MELTCollector(run_id="raw_unit")
    rt = DynamicAADStreamingRuntime(sel, cfg=DynamicAADRuntimeConfig(k_max=4, hop_sec=0.5, confirm_hits=1), melt=melt)
    pipe = RawDynamicAADPipeline(ref_model=ref, runtime=rt)
    pipe.reset()

    dets = [SourceDetection(direction=s67._az_to_dir(az), stream_id=f"src_{k}", source_id=f"src_{k}", confidence=0.95) for k, az in enumerate(s67._MAESTRO_AZ_DEG)]
    # 5 seconds -> still warming up
    pipe.push_eeg_chunk(np.random.randn(2500, 6).astype(np.float32))
    pipe.push_audio_chunk(0.1 * np.random.randn(4, 80000))
    res_warm = pipe.step_if_ready(t_ms=5000.0, detections=dets)
    assert res_warm["warmed_up"] is False

    # Full CLI --synthetic-smoke over 12s at 12x speedup
    out_dir = tmp_path / "raw_smoke"
    rc = s67.main([
        "--synthetic-smoke",
        "--duration-sec", "12.0",
        "--hop-sec", "0.5",
        "--speedup", "12.0",
        "--out-dir", str(out_dir),
    ])
    assert rc == 0
    summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    assert summary["n_active_hops"] >= 3
    assert summary["deadline_missed"] == 0
    assert summary["audio_callback_stats"]["p99_ms"] < 5.0
    assert summary["renderer_telemetry"]["clipping_rate"] == 0.0
    assert summary["renderer_telemetry"]["max_output_peak"] <= 0.95
    t_list = [r["t_ms"] for r in summary["timeline"]]
    assert t_list == sorted(t_list) and len(set(t_list)) == len(t_list)
    for k in ("metrics_csv", "events_jsonl", "logs_jsonl", "traces_jsonl"):
        assert Path(summary["melt_files"][k]).exists()
