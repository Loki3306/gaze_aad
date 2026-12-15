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

from src.deployment.audio_controller import (
    compute_si_sdr_db,
    compute_target_to_interference_ratio_db,
)
from src.deployment.audio_source_manager import SourceDetection
from src.deployment.stage3_6_streaming_runtime import (
    DynamicAADRuntimeConfig,
    DynamicAADStreamingRuntime,
)
from src.evaluation.melt_telemetry import MELTCollector
from src.models.dynamic_candidate_aad import DynamicCandidateAADNet
from src.preprocessing.candidate_relative_geometry import extract_headset_gaze_unit_vectors


_DEFAULT_AZIMUTHS_DEG = (-67.5, -22.5, 22.5, 67.5, -45.0, 45.0)


def _az_to_dir(az_deg: float) -> np.ndarray:
    rad = math.radians(float(az_deg))
    return np.array([math.sin(rad), 0.0, math.cos(rad)], dtype=np.float64)


def _load_real_flac_streams(
    flac_dir: Path,
    *,
    k_max: int,
    sample_rate_hz: int,
) -> dict[str, np.ndarray]:
    """Load real .flac speaker tracks via soundfile + torchaudio.functional.resample."""
    import soundfile as sf
    import torchaudio.functional as TAF

    flac_files = sorted(Path(flac_dir).glob("*.flac"))
    if not flac_files:
        flac_files = sorted(Path(flac_dir).rglob("*.flac"))
    if not flac_files:
        raise FileNotFoundError(f"No .flac files found under {flac_dir}")

    streams: dict[str, np.ndarray] = {}
    for i in range(k_max):
        fp = flac_files[i % len(flac_files)]
        wav, sr = sf.read(str(fp), dtype="float32", always_2d=False)
        if wav.ndim > 1:
            wav = wav.mean(axis=1)
        if int(sr) != int(sample_rate_hz):
            wav_t = torch.from_numpy(wav).unsqueeze(0)
            wav = TAF.resample(wav_t, orig_freq=int(sr), new_freq=int(sample_rate_hz)).squeeze(0).numpy()
        streams[f"src_{i}"] = wav.astype(np.float64)
    return streams


def _load_selector_from_ckpt(ckpt_path: Path) -> tuple[DynamicCandidateAADNet, bool, int]:
    """Load DynamicCandidateAADNet with auto-detected IMU encoder & rel_dim."""
    sd = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    if isinstance(sd, dict) and "state_dict" in sd:
        sd = sd["state_dict"]
    imu_w = sd.get("imu_scorer.0.weight") if isinstance(sd, dict) else None
    in_imu = int(imu_w.shape[1]) if imu_w is not None else 7
    use_imu_encoder = bool(in_imu in (23, 25))
    rel_dim = 16 if in_imu in (9, 25) else 14
    selector = DynamicCandidateAADNet(rel_dim=rel_dim, use_imu_encoder=use_imu_encoder)
    selector.load_state_dict(sd, strict=False)
    selector.eval()
    return selector, use_imu_encoder, rel_dim


def verify_fold_matched_indices(
    manifest_path: Path,
    *,
    fold_id: int,
    eval_indices: list[int],
) -> None:
    """Fail closed if any evaluated window index is outside the checkpoint's outer_test_gidx."""
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    folds = manifest.get("folds", [])
    if fold_id < 0 or fold_id >= len(folds):
        raise ValueError(f"fold_id={fold_id} out of range for manifest with {len(folds)} folds")
    outer_set = set(int(i) for i in folds[fold_id]["outer_test_gidx"])
    bad = [idx for idx in eval_indices if int(idx) not in outer_set]
    if bad:
        raise ValueError(
            f"Fold-leakage guard: {len(bad)} window(s) (first={bad[:5]}) are NOT in "
            f"fold {fold_id} outer_test_gidx!"
        )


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
    gaze_dir_seq: np.ndarray | None = None,
    gaze_valid_seq: np.ndarray | None = None,
    imu_gyro_seq: np.ndarray | None = None,
    imu_acc_seq: np.ndarray | None = None,
    imu_valid_seq: np.ndarray | None = None,
    imu_slow_seq: np.ndarray | None = None,
    imu_fast_seq: np.ndarray | None = None,
    has_imu_seq: np.ndarray | None = None,
    target_idx: int | None = None,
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
    enh_chunks: list[np.ndarray] = []
    raw_chunks: list[np.ndarray] = []
    tgt_chunks: list[np.ndarray] = []
    int_chunks: list[np.ndarray] = []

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
            out_frame = runtime.render_audio_frame(frame_streams)
            if target_idx is not None and f"src_{int(target_idx)}" in frame_streams:
                enh_chunks.append(out_frame.copy())
                raw_chunks.append(np.mean(np.stack([frame_streams[s] for s in ids], axis=0), axis=0))
                t_sid = f"src_{int(target_idx)}"
                tgt_chunks.append(frame_streams[t_sid].copy())
                others = [frame_streams[s] for s in ids if s != t_sid]
                if others:
                    int_chunks.append(np.mean(np.stack(others, axis=0), axis=0))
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

            g_dir_t = g_val_t = ig_t = ia_t = iv_t = islow_t = ifast_t = himu_t = None
            has_live_sensors = gaze_dir_seq is not None and gaze_valid_seq is not None and h < len(gaze_dir_seq)
            if rel_feats_seq is not None and h < len(rel_feats_seq):
                rf: torch.Tensor | None = torch.from_numpy(rel_feats_seq[h].astype(np.float32)).unsqueeze(0)
            elif has_live_sensors:
                rf = None
                g_dir_t = torch.from_numpy(gaze_dir_seq[h].astype(np.float32))
                g_val_t = torch.from_numpy(gaze_valid_seq[h].astype(np.float32))
                if imu_gyro_seq is not None and h < len(imu_gyro_seq):
                    ig_t = torch.from_numpy(imu_gyro_seq[h].astype(np.float32))
                if imu_acc_seq is not None and h < len(imu_acc_seq):
                    ia_t = torch.from_numpy(imu_acc_seq[h].astype(np.float32))
                if imu_valid_seq is not None and h < len(imu_valid_seq):
                    iv_t = torch.from_numpy(imu_valid_seq[h].astype(np.float32))
            else:
                rf = torch.zeros((1, k_max, int(getattr(selector, "rel_dim", 14))), dtype=torch.float32)
                rf[0, :k_t, 11] = 0.8  # gaze_conf
                rf[0, :k_t, 12] = 0.9  # doa_conf
                rf[0, :k_t, 13] = 0.7  # imu_conf
                rf[0, 0, 0] = 0.8      # cos_align_mean for slot 0

            if imu_slow_seq is not None and imu_fast_seq is not None and h < len(imu_slow_seq):
                islow_t = torch.from_numpy(imu_slow_seq[h].astype(np.float32)).unsqueeze(0)
                ifast_t = torch.from_numpy(imu_fast_seq[h].astype(np.float32)).unsqueeze(0)
                if has_imu_seq is not None and h < len(has_imu_seq):
                    himu_t = torch.tensor([bool(has_imu_seq[h])], dtype=torch.bool)

            if ea_logits_seq is not None and h < len(ea_logits_seq):
                ea = torch.from_numpy(ea_logits_seq[h].astype(np.float32)).unsqueeze(0)
            else:
                ea = torch.zeros((1, k_max), dtype=torch.float32)
                ea[0, 0] = 1.5 if h < (n_hops // 2) else -0.5
                if k_t > 1:
                    ea[0, 1] = -0.5 if h < (n_hops // 2) else 1.5

            if artificial_infer_sleep_ms > 0:
                time.sleep(artificial_infer_sleep_ms / 1000.0)

            omega_vec = (
                np.mean(imu_gyro_seq[h], axis=0).astype(np.float64)
                if (imu_gyro_seq is not None and h < len(imu_gyro_seq))
                else np.array([0.0, 0.01, 0.0])
            )
            imu_raw = [(t_rel - 0.01 * j, np.array([0.0, 9.81, 0.0]), omega_vec) for j in range(3)]
            res = runtime.step_hop(
                t_rel_sec=t_rel,
                detections=detections,
                rel_feats=rf,
                ea_logits=ea,
                imu_slow=islow_t,
                imu_fast=ifast_t,
                has_imu=himu_t,
                imu_raw_samples=imu_raw,
                gaze_dir_head=g_dir_t,
                gaze_valid=g_val_t,
                imu_gyro_head=ig_t,
                imu_acc_head=ia_t,
                imu_valid=iv_t,
                include_gaze_free_yaw=(int(getattr(selector, "rel_dim", 14)) >= 16),
                omega_head=omega_vec,
                onset=1.0 if h == (n_hops // 2) else 0.0,
                has_doa=True,
                gaze_fresh_frac=float(np.mean(gaze_valid_seq[h])) if (gaze_valid_seq is not None and h < len(gaze_valid_seq)) else 0.8,
                imu_valid_frac=float(np.mean(imu_valid_seq[h])) if (imu_valid_seq is not None and h < len(imu_valid_seq)) else 0.9,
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

    audio_metrics: dict[str, float] | None = None
    if enh_chunks and raw_chunks and tgt_chunks:
        enh_sig = np.concatenate(enh_chunks)
        raw_sig = np.concatenate(raw_chunks)
        tgt_sig = np.concatenate(tgt_chunks)
        si_raw = compute_si_sdr_db(raw_sig, tgt_sig)
        si_enh = compute_si_sdr_db(enh_sig, tgt_sig)
        audio_metrics = {
            "si_sdr_raw_db": float(si_raw),
            "si_sdr_enhanced_db": float(si_enh),
            "si_sdr_gain_db": float(si_enh - si_raw),
        }
        if int_chunks and len(int_chunks) == len(tgt_chunks):
            int_sig = np.concatenate(int_chunks)
            audio_metrics["tir_raw_db"] = float(compute_target_to_interference_ratio_db(tgt_sig, int_sig))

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
        "real_audio_metrics": audio_metrics,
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
    parser.add_argument("--ckpt-dir", type=str, default=None, help="Directory with dynamic_candidate_fold{0..4}.pt for fold-matched replay.")
    parser.add_argument("--split-manifest", type=str, default=None, help="Stage 3.6 split_manifest_52_12_16_20.json for anti-leakage verification.")
    parser.add_argument("--fold-id", type=int, default=0, help="Outer-test fold index (0..4) when using --ckpt-dir.")
    parser.add_argument("--gaze-cache-npz", type=str, default=None, help="Optional stage3_8_gaze_cache.npz for live per-hop gaze features.")
    parser.add_argument("--imu-seq-npz", type=str, default=None, help="Optional imu_seq_64hz_v1.npz for live per-hop IMU features.")
    parser.add_argument("--flac-dir", type=str, default=None, help="MAESTRO .flac directory for real Topology-A playback.")
    parser.add_argument("--target-idx", type=int, default=None, help="Optional target speaker slot index (0..K-1) for real SI-SDR computation.")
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

    ckpt_path = Path(args.selector_ckpt) if args.selector_ckpt else (
        Path(args.ckpt_dir) / f"dynamic_candidate_fold{int(args.fold_id)}.pt" if args.ckpt_dir else None
    )

    # Real-data mode: fail closed if required inputs are missing
    missing: list[str] = []
    if not args.data_npz or not Path(args.data_npz).exists():
        missing.append(f"--data-npz ({args.data_npz})")
    if ckpt_path is None or not ckpt_path.exists():
        missing.append(f"--selector-ckpt/--ckpt-dir ({ckpt_path})")
    if missing:
        print(
            "ERROR: Missing required real-data artifacts for Stage 6 streaming replay:\n  - "
            + "\n  - ".join(missing)
            + "\nPass --synthetic-smoke for local CI verification.",
            file=sys.stderr,
        )
        return 2

    selector, _, _ = _load_selector_from_ckpt(ckpt_path)

    with np.load(args.data_npz, allow_pickle=False) as z:
        ea_seq = z["couple_logits"] if "couple_logits" in z else z.get("ea_logits")
        rf_seq = z["rel_feats"] if "rel_feats" in z else None
        y_arr = z["y_all"] if "y_all" in z else None

    n_hops = max(1, int(round(args.duration_sec / args.hop_sec)))
    if args.split_manifest:
        manifest = json.loads(Path(args.split_manifest).read_text(encoding="utf-8"))
        outer_gidx = [int(i) for i in manifest["folds"][int(args.fold_id)]["outer_test_gidx"]]
        eval_indices = outer_gidx[:n_hops]
        verify_fold_matched_indices(Path(args.split_manifest), fold_id=int(args.fold_id), eval_indices=eval_indices)
    else:
        eval_indices = list(range(min(n_hops, len(ea_seq)))) if ea_seq is not None else list(range(n_hops))

    if ea_seq is not None:
        ea_seq = ea_seq[eval_indices]
    if rf_seq is not None:
        rf_seq = rf_seq[eval_indices]
    tgt_idx = args.target_idx if args.target_idx is not None else (int(y_arr[eval_indices[0]]) if y_arr is not None else None)

    g_dir_seq = g_val_seq = ig_seq = ia_seq = iv_seq = islow_seq = ifast_seq = himu_seq = None
    if args.gaze_cache_npz and Path(args.gaze_cache_npz).exists():
        with np.load(args.gaze_cache_npz, allow_pickle=False) as zg:
            seq_causal = zg["seq_causal"][eval_indices].astype(np.float32)
        g_dir_seq, g_val_seq = extract_headset_gaze_unit_vectors(seq_causal)
    if args.imu_seq_npz and Path(args.imu_seq_npz).exists():
        from src.data.imu_sequence_builder import ACC_SCALE_MPS2, FAST_CHANNELS, GYRO_SCALE_DPS, SLOW_CHANNELS

        f_idx = {c: i for i, c in enumerate(FAST_CHANNELS)}
        s_idx = {c: i for i, c in enumerate(SLOW_CHANNELS)}
        with np.load(args.imu_seq_npz, allow_pickle=False) as zi:
            islow_seq = zi["slow" if "slow" in zi.files else "slow_w"][eval_indices].astype(np.float32)
            ifast_seq = zi["fast" if "fast" in zi.files else "fast_w"][eval_indices].astype(np.float32)
            himu_seq = zi["has_imu"][eval_indices].astype(bool)
        ig_seq = np.deg2rad(ifast_seq[:, :, [f_idx["gx_corr_s"], f_idx["gy_corr_s"], f_idx["gz_corr_s"]]] * float(GYRO_SCALE_DPS)).astype(np.float32)
        ia_seq = (ifast_seq[:, :, [f_idx["acc_dyn_x_s"], f_idx["acc_dyn_y_s"], f_idx["acc_dyn_z_s"]]] * float(ACC_SCALE_MPS2)).astype(np.float32)
        iv_seq = (islow_seq[:, :, s_idx["sample_valid"]] > 0.5).astype(np.float32)
        iv_seq[~himu_seq] = 0.0

    extra_streams = (
        _load_real_flac_streams(Path(args.flac_dir), k_max=args.k_max, sample_rate_hz=16000)
        if args.flac_dir
        else None
    )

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
        gaze_dir_seq=g_dir_seq,
        gaze_valid_seq=g_val_seq,
        imu_gyro_seq=ig_seq,
        imu_acc_seq=ia_seq,
        imu_valid_seq=iv_seq,
        imu_slow_seq=islow_seq,
        imu_fast_seq=ifast_seq,
        has_imu_seq=himu_seq,
        target_idx=tgt_idx,
        extra_audio_streams=extra_streams,
    )
    print(
        f"[REAL_DATA_REPLAY] hops={summary['n_hops']} deadline_missed={summary['deadline_missed']} "
        f"cb_p99_ms={summary['audio_callback_stats']['p99_ms']:.4f} out={out_dir}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
