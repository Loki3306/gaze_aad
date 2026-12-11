"""Controlled CPU vs GPU/Accelerator 3-Scenario Benchmark Runner for Frozen H1b.

Evaluates each backend independently at batch size 1 with warm-up and device synchronization:
1. `model_only`: Neural forward pass + host-to-device/device-to-host transfer + PyTorch Profiler operator table.
2. `full_window_pipeline`: Complete raw 500 Hz EEG + 4x 16 kHz audio DSP + modeq4_8 + qmatch + inference.
3. `continuous_cadence`: Paced window-update loop tracking 5s deadline misses, RAM stability, and energy.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.profiler import ProfilerActivity, profile

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.deployment.h1b_runtime import (
    FROZEN_H1B_CHANNELS,
    FROZEN_H1B_CONFIG,
    H1bOfflineRuntime,
    STAGE_LATENCY_KEYS,
    build_frozen_h1b_model,
    compute_file_sha256,
    sync_accelerator,
)
from src.evaluation.information_screen import write_csv_rows
from src.evaluation.realtime_metrics import summarize_stage_latencies
from src.evaluation.resource_monitor import (
    ResourceAndPowerMonitor,
    collect_hardware_manifest,
    estimate_dsp_ops_per_10s_window,
    estimate_ref_c_h1b_model_macs,
)
from src.synchronization.timing_parser import TrialTimingInfo
from src.utils.logging import get_logger
from src.utils.reproducibility import collect_environment_metadata, set_seed

logger = get_logger("benchmark_h1b_28")


def _resolve_device(dev_str: str) -> torch.device:
    if dev_str == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("Requested --device cuda, but torch.cuda.is_available() is False.")
        return torch.device("cuda:0")
    if dev_str == "dml":
        import torch_directml  # type: ignore

        return torch_directml.device()
    return torch.device("cpu")


def _make_synthetic_raw_trial(seed: int = 42) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    n_eeg = 31 * 500
    n_aud = 31 * 16_000
    t_sec = np.arange(n_eeg, dtype=np.float64) / 500.0
    eeg_raw = rng.normal(0.0, 1e-5, size=(n_eeg, len(FROZEN_H1B_CHANNELS))).astype(np.float32)
    audio_files = {
        k: {
            "waveform": rng.normal(0.0, 0.05, size=(n_aud,)).astype(np.float32),
            "sample_rate": 16_000,
        }
        for k in range(1, 5)
    }
    audio_layout = {"speakers": [{"speaker": k, "device": k, "attendable": True} for k in range(1, 5)]}
    timing = TrialTimingInfo(
        anchor_unix=1000.5,
        end_unix=1030.5,
        overlap_sec=30.0,
        eeg_first_sample_unix=1000.0,
        eeg_t0_internal_sec=0.0,
        audio_t0_unix=1000.0,
        audio_device_t0_unix={1: 1000.0, 2: 1000.0, 3: 1000.0, 4: 1000.0},
        audio_device_raw_map={1: 6, 2: 5, 3: 3, 4: 1},
        tobii_recording_start_unix=None,
        gaze_t_first=None,
        imu_t_first=None,
        gaze_trim_sec=None,
        imu_trim_sec=None,
        video_trim_sec=None,
        raw_json={},
    )
    return {
        "eeg_raw": eeg_raw,
        "ch_names": list(FROZEN_H1B_CHANNELS),
        "t_sec": t_sec,
        "audio_files": audio_files,
        "audio_layout": audio_layout,
        "timing": timing,
    }


@torch.inference_mode()
def _profile_model_operators(model: torch.nn.Module, device: torch.device) -> str:
    eeg = torch.randn(1, 640, 6, device=device)
    aud = [torch.randn(1, 640, 8, device=device) for _ in range(4)]
    perm = torch.tensor([[0, 1, 2, 3]], device=device, dtype=torch.long)
    acts = [ProfilerActivity.CPU]
    if device.type == "cuda" and torch.cuda.is_available():
        acts.append(ProfilerActivity.CUDA)
    with profile(activities=acts, record_shapes=True) as prof:
        for _ in range(5):
            _ = model(eeg=eeg, audio=aud, spk_of_slot=perm)
            sync_accelerator(device)
    sort_key = "cuda_time_total" if ProfilerActivity.CUDA in acts else "cpu_time_total"
    return prof.key_averages().table(sort_by=sort_key, row_limit=15)


def run_benchmark(args: argparse.Namespace) -> dict[str, Any]:
    set_seed(args.seed)
    if args.threads is not None and args.threads > 0:
        torch.set_num_threads(int(args.threads))

    results_by_backend: dict[str, Any] = {}
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_root = Path(args.out_dir) if args.out_dir else (REPO_ROOT / "outputs" / f"h1b_bench_{ts}")
    out_root.mkdir(parents=True, exist_ok=True)

    raw_trial = _make_synthetic_raw_trial(seed=args.seed)
    ckpt_sha = compute_file_sha256(args.ckpt) if args.ckpt else "uninitialized_random_weights"

    for dev_name in args.backends:
        device = _resolve_device(dev_name)
        b_dir = out_root / dev_name
        b_dir.mkdir(parents=True, exist_ok=True)

        model = build_frozen_h1b_model(device)
        if args.ckpt:
            model.load_state_dict(torch.load(args.ckpt, map_location=device), strict=True)
        model.eval()
        runtime = H1bOfflineRuntime(device=device, use_gpu_gammatone=(args.gpu_gammatone and device.type == "cuda"))

        eeg_w = np.random.default_rng(args.seed).normal(size=(640, 6)).astype(np.float32)
        aud_w = np.random.default_rng(args.seed + 1).normal(size=(4, 640, 8)).astype(np.float32)
        perm = np.array([0, 1, 2, 3], dtype=np.int64)

        # Warm-up
        for _ in range(args.warmup):
            _ = runtime.infer_single_window_timed(model, eeg_w, aud_w, perm)

        # Scenario 1: Model + Window Transform Only (B=1)
        s1_records: list[dict[str, float]] = []
        for _ in range(args.n_model_iters):
            inf = runtime.infer_single_window_timed(model, eeg_w, aud_w, perm)
            wt = inf["timings_ms"]
            rec = {k: 0.0 for k in STAGE_LATENCY_KEYS}
            rec.update(wt)
            rec["total_window_processing_ms"] = (
                wt["tensor_transfer_ms"] + wt["model_forward_ms"] + wt["candidate_scoring_ms"] + wt["final_decision_ms"]
            )
            s1_records.append(rec)
        s1_lat = summarize_stage_latencies(s1_records, STAGE_LATENCY_KEYS)

        # Scenario 2 & 3: Full Window Pipeline (DSP + Transform + Inference) under Resource Monitor
        s2_records: list[dict[str, float]] = []
        mon = ResourceAndPowerMonitor(
            poll_interval_sec=0.1,
            idle_power_watts=args.idle_watts,
            external_active_watts=args.external_active_watts,
            electricity_rate_inr_per_kwh=args.electricity_rate_inr,
        )
        with mon:
            for it in range(args.n_trial_iters):
                t_start = time.perf_counter()
                prep = runtime.preprocess_raw_trial_timed(
                    eeg_raw=raw_trial["eeg_raw"],
                    ch_names=raw_trial["ch_names"],
                    t_sec=raw_trial["t_sec"],
                    audio_files=raw_trial["audio_files"],
                    audio_layout=raw_trial["audio_layout"],
                    timing=raw_trial["timing"],
                    attended_speaker=1,
                )
                w_dict = prep["windows"]
                for w_pos in range(int(w_dict["n_windows"])):
                    ew = w_dict["eeg"][w_pos]
                    aw = np.stack([w_dict["audio"][k][w_pos] for k in range(4)], axis=0)
                    inf = runtime.infer_single_window_timed(model, ew, aw, perm)
                    amort = prep["per_window_amortized_ms"]
                    wt = inf["timings_ms"]
                    tot_ms = sum(amort.values()) + sum(wt.values())
                    s2_records.append({**amort, **wt, "total_window_processing_ms": tot_ms})
                if args.paced_cadence_sec > 0.0:
                    elapsed = time.perf_counter() - t_start
                    rem = args.paced_cadence_sec - elapsed
                    if rem > 0:
                        time.sleep(rem)

        s2_lat = summarize_stage_latencies(s2_records, STAGE_LATENCY_KEYS)
        op_table = _profile_model_operators(model, device) if device.type in ("cpu", "cuda") else "Profiler N/A"
        (b_dir / "pytorch_profiler_operators.txt").write_text(op_table, encoding="utf-8")

        res_sum = {
            **mon.summarize(n_predictions=len(s2_records), n_trials_30s=float(args.n_trial_iters)),
            "model_compute": estimate_ref_c_h1b_model_macs(model),
            "dsp_compute_per_10s_window": estimate_dsp_ops_per_10s_window(),
        }
        manifest = {
            "backend": dev_name,
            "device": str(device),
            "checkpoint": str(args.ckpt) if args.ckpt else None,
            "checkpoint_sha256": ckpt_sha,
            "frozen_h1b_config": FROZEN_H1B_CONFIG,
            "environment": collect_environment_metadata(str(REPO_ROOT)),
            "hardware": collect_hardware_manifest(),
        }
        (b_dir / "run_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        write_csv_rows(b_dir / "latency_by_stage.csv", s2_lat["rows"])
        write_csv_rows(b_dir / "power_trace.csv", mon.samples)
        (b_dir / "resource_summary.json").write_text(json.dumps(res_sum, indent=2), encoding="utf-8")

        results_by_backend[dev_name] = {
            "model_only_latency": {
                "mean_ms": s1_lat["mean_processing_ms"],
                "p95_ms": s1_lat["p95_processing_ms"],
            },
            "full_pipeline_latency": {
                "mean_ms": s2_lat["mean_processing_ms"],
                "p95_ms": s2_lat["p95_processing_ms"],
                "passes_p95_5s_gate": s2_lat["passes_p95_5s_gate"],
                "realtime_factor_p95": s2_lat["realtime_factor_p95"],
            },
            "resources": res_sum,
        }
        logger.info(
            "Backend=%s | model_only p95=%.2f ms | full_pipeline p95=%.2f ms (RTF_p95=%.4f, gate=%s)",
            dev_name,
            s1_lat["p95_processing_ms"],
            s2_lat["p95_processing_ms"],
            s2_lat["realtime_factor_p95"],
            s2_lat["passes_p95_5s_gate"],
        )

    (out_root / "backend_comparison_summary.json").write_text(
        json.dumps(results_by_backend, indent=2), encoding="utf-8"
    )
    return results_by_backend


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="CPU vs GPU/Accelerator 3-scenario benchmark for frozen H1b")
    p.add_argument("--backends", nargs="+", default=["cpu"], choices=["cpu", "cuda", "dml"])
    p.add_argument("--ckpt", default=None, help="Optional path to fold_00.pt frozen checkpoint")
    p.add_argument("--gpu-gammatone", action="store_true")
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--warmup", type=int, default=5)
    p.add_argument("--n-model-iters", type=int, default=30)
    p.add_argument("--n-trial-iters", type=int, default=3)
    p.add_argument("--paced-cadence-sec", type=float, default=0.0)
    p.add_argument("--idle-watts", type=float, default=None)
    p.add_argument("--external-active-watts", type=float, default=None)
    p.add_argument("--electricity-rate-inr", type=float, default=None)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out-dir", default=None)
    return p.parse_args(argv)


if __name__ == "__main__":
    run_benchmark(parse_args())
