"""Stage 6: End-to-end streaming validation with decoupled audio callback & MELT telemetry.

Supports:
  1. ``--synthetic-smoke``: local CI verification using synthetic sensor/audio streams,
     explicitly labelled ``SYNTHETIC_CI_SMOKE_ONLY_NOT_REAL_PERFORMANCE`` in outputs.
  2. Real-data mode (``--data-npz`` + ``--selector-ckpt`` [+ optional ``--flac-dir``]):
     fails closed (exit code 2) if required real-data artifacts are missing.

Measures:
  - Hop compute latency & ``deadline_missed`` count at 1.0x real-time pacing.
  - Decoupled audio callback thread latency (p50, p99, max ms; target p99 < 5.0 ms).
  - Full 4-pillar MELT telemetry: ``metrics.csv``, ``events.jsonl``, ``logs.jsonl``, ``traces.jsonl``.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
import threading
import time
from typing import Any

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.deployment.audio_source_manager import SourceDetection
from src.deployment.stage3_6_streaming_runtime import (
    DynamicAADRuntimeConfig,
    DynamicAADStreamingRuntime,
)
from src.evaluation.melt_telemetry import MELTCollector
from src.models.dynamic_candidate_aad import DynamicCandidateAADNet


_DEFAULT_AZIMUTHS_DEG = (-67.5, -22.5, 22.5, 67.5, -45.0, 45.0)


def _az_to_dir(az_deg: float) -> np.ndarray:
    rad = math.radians(float(az_deg))
    return np.array([math.sin(rad), 0.0, math.cos(rad)], dtype=np.float64)


def run_streaming_e2e(
    *,
    selector: DynamicCandidateAADNet,
    out_dir: Path,
    filter_mode: str = "hmm",
    controller_mode: str = "A_conf",
    hop_sec: float = 0.5,
    duration_sec: float = 4.0,
    audio_frame_ms: float = 20.0,
    sample_rate_hz: int = 16000,
    k_max: int = 6,
    speedup: float = 1.0,
    data_label: str = "SYNTHETIC_CI_SMOKE_ONLY_NOT_REAL_PERFORMANCE",
    ea_logits_seq: np.ndarray | None = None,
    rel_feats_seq: np.ndarray | None = None,
    active_k_schedule: list[int] | None = None,
    extra_audio_streams: dict[str, np.ndarray] | None = None,
    artificial_infer_sleep_ms: float = 0.0,
) -> dict[str, Any]:
    """Run paced streaming replay with a decoupled audio callback thread and flush MELT files."""
    if speedup <= 0:
        raise ValueError(f"speedup must be > 0, got {speedup}")

    melt = MELTCollector(run_id=f"stage6_e2e_{filter_mode}_{controller_mode}")
    cfg = DynamicAADRuntimeConfig(
        k_max=k_max,
        hop_sec=hop_sec,
        filter_mode=filter_mode,
        controller_mode=controller_mode,
        sample_rate_hz=sample_rate_hz,
        confirm_hits=1,
        audio_callback_budget_ms=5.0,
    )
    runtime = DynamicAADStreamingRuntime(selector, cfg=cfg, melt=melt, device="cpu")
    runtime.start_session(session_id="e2e_replay_0")

    frame_samples = max(1, int(round((audio_frame_ms / 1000.0) * sample_rate_hz)))
    rng = np.random.default_rng(42)

    # Pre-generate short synthetic tone/noise buffers when real audio is absent
    src_ids_all = [f"src_{i}" for i in range(k_max)]
    if extra_audio_streams is None:
        t_frame = np.arange(frame_samples, dtype=np.float64) / float(sample_rate_hz)
        stream_bank: dict[str, np.ndarray] = {
            sid: (0.15 * np.sin(2.0 * math.pi * (180.0 + 70.0 * i) * t_frame) + 0.02 * rng.standard_normal(frame_samples))
            for i, sid in enumerate(src_ids_all)
        }
    else:
        stream_bank = extra_audio_streams

    stop_audio = threading.Event()
    active_ids_lock = threading.Lock()
    current_active_ids: list[str] = src_ids_all[:4]
    audio_pos = 0

    def _audio_loop() -> None:
        nonlocal audio_pos
        period = (audio_frame_ms / 1000.0) / float(speedup)
        next_t = time.perf_counter()
        while not stop_audio.is_set():
            with active_ids_lock:
                ids = list(current_active_ids)
            if not ids:
                ids = [src_ids_all[0]]
            frame_streams: dict[str, np.ndarray] = {}
            for sid in ids:
                buf = stream_bank[sid]
                if len(buf) == frame_samples:
                    frame_streams[sid] = buf
                else:
                    idx0 = audio_pos % max(1, len(buf) - frame_samples)
                    frame_streams[sid] = buf[idx0 : idx0 + frame_samples]
            audio_pos += frame_samples
            runtime.render_audio_frame(frame_streams)
            next_t += period
            sleep_s = next_t - time.perf_counter()
            if sleep_s > 0:
                time.sleep(sleep_s)

    audio_thread = threading.Thread(target=_audio_loop, name="stage6-audio-cb", daemon=True)
    audio_thread.start()

    n_hops = max(1, int(round(duration_sec / hop_sec)))
    if active_k_schedule is None:
        # Exercise dynamic arrival/removal: 4 -> 3 -> 5 -> 4
        active_k_schedule = [4 if i < 2 else (3 if i < 4 else (5 if i < 6 else 4)) for i in range(n_hops)]
    hop_results: list[dict[str, Any]] = []
    deadline_misses = 0
    wall_t0 = time.perf_counter()
    hop_wall = hop_sec / float(speedup)

    try:
        for h in range(n_hops):
            target_t = wall_t0 + h * hop_wall
            now = time.perf_counter()
            if target_t > now:
                time.sleep(target_t - now)

            t_rel = float((h + 1) * hop_sec)
            k_t = max(1, min(k_max, int(active_k_schedule[h % len(active_k_schedule)])))
            ids_t = src_ids_all[:k_t]
            with active_ids_lock:
                current_active_ids = list(ids_t)

            detections = [
                SourceDetection(
                    direction=_az_to_dir(_DEFAULT_AZIMUTHS_DEG[i]),
                    stream_id=ids_t[i],
                    source_id=ids_t[i],
                    confidence=0.9,
                )
                for i in range(k_t)
            ]

            if rel_feats_seq is not None and h < len(rel_feats_seq):
                rf = torch.from_numpy(rel_feats_seq[h].astype(np.float32)).unsqueeze(0)
            else:
                rf = torch.zeros((1, k_max, 14), dtype=torch.float32)
                rf[0, :k_t, -3] = 0.8  # gaze_conf
                rf[0, :k_t, -2] = 0.9  # doa_conf
                rf[0, :k_t, -1] = 0.7  # imu_conf
                rf[0, 0, 0] = 0.8      # cos_align_mean for slot 0

            if ea_logits_seq is not None and h < len(ea_logits_seq):
                ea = torch.from_numpy(ea_logits_seq[h].astype(np.float32)).unsqueeze(0)
            else:
                ea = torch.zeros((1, k_max), dtype=torch.float32)
                ea[0, 0] = 1.5 if h < (n_hops // 2) else -0.5
                if k_t > 1:
                    ea[0, 1] = -0.5 if h < (n_hops // 2) else 1.5

            if artificial_infer_sleep_ms > 0:
                time.sleep(artificial_infer_sleep_ms / 1000.0)

            imu_raw = [(t_rel - 0.01 * j, np.array([0.0, 9.81, 0.0]), np.array([0.0, 0.5, 0.0])) for j in range(3)]
            res = runtime.step_hop(
                t_rel_sec=t_rel,
                detections=detections,
                rel_feats=rf,
                ea_logits=ea,
                imu_raw_samples=imu_raw,
                omega_head=np.array([0.0, 0.01, 0.0]),
                onset=1.0 if h == (n_hops // 2) else 0.0,
                has_doa=True,
                gaze_fresh_frac=0.8,
                imu_valid_frac=0.9,
                deadline_budget_ms=hop_sec * 1000.0,
            )
            if res["deadline_missed"]:
                deadline_misses += 1
            hop_results.append({
                "hop_id": res["hop_id"],
                "active_k": res["active_k"],
                "hop_compute_ms": round(res["hop_compute_ms"], 4),
                "deadline_missed": bool(res["deadline_missed"]),
            })
    finally:
        stop_audio.set()
        audio_thread.join(timeout=2.0)
        runtime.end_session()

    cb_stats = runtime.get_audio_callback_stats()
    ren_tel = runtime.renderer.get_telemetry()
    melt_paths = melt.flush_to_dir(out_dir)

    summary = {
        "data_label": data_label,
        "filter_mode": filter_mode,
        "controller_mode": controller_mode,
        "hop_sec": float(hop_sec),
        "duration_sec": float(duration_sec),
        "speedup": float(speedup),
        "n_hops": len(hop_results),
        "deadline_missed": int(deadline_misses),
        "hop_compute_p99_ms": float(np.percentile([r["hop_compute_ms"] for r in hop_results], 99)),
        "audio_callback_stats": cb_stats,
        "renderer_telemetry": ren_tel,
        "melt_files": {k: str(v) for k, v in melt_paths.items()},
        "hops": hop_results,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_path = out_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Stage 6 Dynamic AAD end-to-end streaming validation.")
    parser.add_argument("--synthetic-smoke", action="store_true", help="Run synthetic CI smoke replay (NOT real performance).")
    parser.add_argument("--data-npz", type=str, default=None, help="Real-data NPZ containing rel_feats and pure couple_logits.")
    parser.add_argument("--selector-ckpt", type=str, default=None, help="Trained DynamicCandidateAADNet checkpoint.")
    parser.add_argument("--flac-dir", type=str, default=None, help="Optional MAESTRO .flac directory for Topology-A playback.")
    parser.add_argument("--filter-mode", choices=("ema", "hmm"), default="hmm")
    parser.add_argument("--controller-mode", choices=("A_conf", "B_heintz", "C_hybrid"), default="A_conf")
    parser.add_argument("--hop-sec", type=float, default=0.5)
    parser.add_argument("--duration-sec", type=float, default=4.0)
    parser.add_argument("--audio-frame-ms", type=float, default=20.0)
    parser.add_argument("--k-max", type=int, default=6)
    parser.add_argument("--speedup", type=float, default=1.0, help="1.0 = real-time pacing.")
    parser.add_argument("--out-dir", type=str, default=str(ROOT / "outputs" / "stage6_streaming_e2e"))
    args = parser.parse_args(argv)

    out_dir = Path(args.out_dir)

    if args.synthetic_smoke:
        torch.manual_seed(42)
        selector = DynamicCandidateAADNet(rel_dim=14, use_imu_encoder=False)
        selector.eval()
        summary = run_streaming_e2e(
            selector=selector,
            out_dir=out_dir,
            filter_mode=args.filter_mode,
            controller_mode=args.controller_mode,
            hop_sec=args.hop_sec,
            duration_sec=args.duration_sec,
            audio_frame_ms=args.audio_frame_ms,
            k_max=args.k_max,
            speedup=args.speedup,
            data_label="SYNTHETIC_CI_SMOKE_ONLY_NOT_REAL_PERFORMANCE",
        )
        print(
            f"[SYNTHETIC_CI_SMOKE] hops={summary['n_hops']} deadline_missed={summary['deadline_missed']} "
            f"cb_p99_ms={summary['audio_callback_stats']['p99_ms']:.4f} "
            f"cb_max_ms={summary['audio_callback_stats']['max_ms']:.4f} out={out_dir}"
        )
        return 0

    # Real-data mode: fail closed if required inputs are missing
    missing: list[str] = []
    if not args.data_npz or not Path(args.data_npz).exists():
        missing.append(f"--data-npz ({args.data_npz})")
    if not args.selector_ckpt or not Path(args.selector_ckpt).exists():
        missing.append(f"--selector-ckpt ({args.selector_ckpt})")
    if missing:
        print(
            "ERROR: Missing required real-data artifacts for Stage 6 streaming replay:\n  - "
            + "\n  - ".join(missing)
            + "\nPass --synthetic-smoke for local CI verification.",
            file=sys.stderr,
        )
        return 2

    sd = torch.load(args.selector_ckpt, map_location="cpu", weights_only=True)
    if isinstance(sd, dict) and "state_dict" in sd:
        sd = sd["state_dict"]
    # Auto-detect whether checkpoint was trained with DualPathCausalIMUTCN encoder
    imu_w = sd.get("imu_scorer.0.weight") if isinstance(sd, dict) else None
    use_imu_encoder = bool(imu_w is not None and imu_w.shape[1] > 7)
    selector = DynamicCandidateAADNet(rel_dim=14, use_imu_encoder=use_imu_encoder)
    selector.load_state_dict(sd, strict=False)
    selector.eval()

    with np.load(args.data_npz, allow_pickle=False) as z:
        ea_seq = z["couple_logits"] if "couple_logits" in z else z.get("ea_logits")
        rf_seq = z["rel_feats"] if "rel_feats" in z else None

    summary = run_streaming_e2e(
        selector=selector,
        out_dir=out_dir,
        filter_mode=args.filter_mode,
        controller_mode=args.controller_mode,
        hop_sec=args.hop_sec,
        duration_sec=args.duration_sec,
        audio_frame_ms=args.audio_frame_ms,
        k_max=args.k_max,
        speedup=args.speedup,
        data_label="REAL_DATA_REPLAY",
        ea_logits_seq=ea_seq,
        rel_feats_seq=rf_seq,
    )
    print(
        f"[REAL_DATA_REPLAY] hops={summary['n_hops']} deadline_missed={summary['deadline_missed']} "
        f"cb_p99_ms={summary['audio_callback_stats']['p99_ms']:.4f} out={out_dir}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
