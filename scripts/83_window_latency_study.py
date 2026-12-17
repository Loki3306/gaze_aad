"""Detailed Multi-Trial Study of Window Size & Fast-Lock Horizons (0.5s..10s).

Runs 2-Mic VirtualHeadsetArray + CausalGCCPhatDOA + SepFormer ONCE per trial
(parallelized across all available GPUs), caches separated streams and DOA
detections in memory, and replays Fixed-Window and Gaze+IMU Fast-Lock configs
with incremental JSONL checkpointing (--resume).
"""

from __future__ import annotations

import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import importlib
import json
import math
import os
from pathlib import Path
import queue
import sys
import threading
import time
from typing import Any

os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

s67 = importlib.import_module("scripts.67_dynamic_aad_raw_realtime_e2e")
s68 = importlib.import_module("scripts.68_batch_raw_realtime_eval")
s70 = importlib.import_module("scripts.70_step1b_2mic_beamformer_e2e")
s71 = importlib.import_module("scripts.71_realtime_neural_aad_e2e")
s78 = importlib.import_module("scripts.78_two_speaker_lr_benchmark")
from src.deployment.audio_renderer import RendererConfig, StreamMixerRenderer
from src.deployment.audio_source_manager import SourceDetection
from src.deployment.gcc_phat_doa import CausalGCCPhatDOA
from src.deployment.neural_separator import (
    CausalNeuralSeparatorConfig,
    CausalOverlapNeuralSeparator,
    make_speechbrain_sepformer_fn,
)
from src.deployment.raw_realtime_pipeline import RawDynamicAADPipeline
from src.deployment.stage3_6_streaming_runtime import (
    DynamicAADRuntimeConfig,
    DynamicAADStreamingRuntime,
)
from src.deployment.virtual_mic_array import VirtualArrayConfig, VirtualHeadsetArray
from src.evaluation.melt_telemetry import MELTCollector
from src.models.dynamic_candidate_aad import DynamicCandidateAADNet
from src.models.ref_c_aad import RefCAADModel

HORIZONS_SEC = [0.5, 1.0, 2.0, 5.0, 7.0, 10.0]


def _extract_sep_and_doa_cache(
    *,
    separator: CausalOverlapNeuralSeparator,
    trial_data: dict[str, Any],
    azimuths_deg: list[float],
    hop_sec: float = 0.5,
    frame_ms: float = 20.0,
) -> dict[str, Any]:
    """Run 2-mic array + SepFormer + GCC-PHAT DOA once and cache per-tick outputs."""
    separator.reset()
    aud_16k = np.asarray(trial_data["aud_16khz"], dtype=np.float64)[:2]
    rms = np.sqrt(np.mean(aud_16k ** 2, axis=1, keepdims=True) + 1e-12)
    aud_16k = aud_16k / rms * 0.08
    target_idx = int(trial_data.get("target_idx", 0))

    arr = VirtualHeadsetArray(2, VirtualArrayConfig(sample_rate_hz=16000))
    doa = CausalGCCPhatDOA()
    mic_ring = np.zeros((2, 16000), dtype=np.float64)
    sep_ring = np.zeros((2, 16000), dtype=np.float64)

    frame_aud = int(round((frame_ms / 1000.0) * 16000))
    frame_eeg = int(round((frame_ms / 1000.0) * 500))
    eeg_500 = np.asarray(trial_data["eeg_500hz"], dtype=np.float32)
    n_ticks = min(aud_16k.shape[1] // frame_aud, len(eeg_500) // frame_eeg)
    hops_every_ticks = max(1, int(round((hop_sec * 1000.0) / frame_ms)))
    delay_ticks = max(0, math.ceil(int(separator._step_in) / float(frame_aud)) - 1)

    dummy_dets = [
        SourceDetection(direction=np.array([0.0, 0.0, 1.0]), confidence=0.5, stream_id=f"sep_{k}", source_id=f"sep_{k}")
        for k in range(2)
    ]
    last_matched_azs: list[float] | None = None
    sep_phat_ema: np.ndarray | None = None

    sep_frames: list[np.ndarray] = []
    raw_frames: list[np.ndarray] = []
    tgt_frames: list[np.ndarray] = []
    hop_dets: dict[int, tuple[list[SourceDetection], bool]] = {}

    for tk in range(n_ticks):
        s0, s1 = tk * frame_aud, (tk + 1) * frame_aud
        mic_f = arr.mix_chunk(aud_16k[:, s0:s1], azimuths_deg[:2])
        doa.push_audio(mic_f)
        mic_ring = np.concatenate([mic_ring[:, frame_aud:], mic_f.astype(np.float64)], axis=1)
        mix_f = 0.5 * (mic_f[0] + mic_f[1]).astype(np.float64)

        streams = separator.process_frame(mix_f)
        sep_arr = np.stack([streams["sep_0"], streams["sep_1"]], axis=0)
        sep_ring = np.concatenate([sep_ring[:, frame_aud:], sep_arr], axis=1)

        sep_frames.append(sep_arr.astype(np.float32))
        raw_frames.append(mix_f.astype(np.float32))
        tgt_frames.append(aud_16k[target_idx, s0:s1].astype(np.float32))

        if tk < delay_ticks:
            continue
        tk_phys = tk - delay_ticks
        if (tk_phys + 1) % hops_every_ticks == 0:
            step_dets = dummy_dets
            step_has_doa = False
            gcc_dets = doa.detect_sources()
            gcc_azs = sorted(math.degrees(math.atan2(float(d.direction[0]), float(d.direction[2]))) for d in gcc_dets)
            if len(gcc_azs) >= 2:
                matched, sep_phat_ema = s71._match_sep_streams_to_doa(
                    sep_ring, mic_ring, gcc_azs,
                    sep_phat_ema=sep_phat_ema,
                    delay_hint_smp=int(delay_ticks * frame_aud),
                )
                if len(matched) == 2:
                    last_matched_azs = matched
            if last_matched_azs is not None:
                step_dets = [
                    SourceDetection(
                        direction=np.array([math.sin(math.radians(az)), 0.0, math.cos(math.radians(az))]),
                        confidence=0.85,
                        stream_id=f"sep_{k}",
                        source_id=f"sep_{k}",
                    )
                    for k, az in enumerate(last_matched_azs)
                ]
                step_has_doa = True
            hop_dets[tk] = (step_dets, step_has_doa)

    return {
        "n_ticks": n_ticks,
        "delay_ticks": delay_ticks,
        "frame_aud": frame_aud,
        "frame_eeg": frame_eeg,
        "sep_frames": sep_frames,
        "raw_frames": raw_frames,
        "tgt_frames": tgt_frames,
        "hop_dets": hop_dets,
        "sep_p50_ms": float(np.percentile(separator.step_ms_log, 50)) if separator.step_ms_log else 0.0,
        "sep_p99_ms": float(np.percentile(separator.step_ms_log, 99)) if separator.step_ms_log else 0.0,
    }


def _replay_cached_trial(
    *,
    ref_model: RefCAADModel,
    selector: DynamicCandidateAADNet,
    trial_data: dict[str, Any],
    cache: dict[str, Any],
    window_sec: float,
    fast_lock_min_sec: float | None,
    device: str,
    hop_sec: float = 0.5,
    frame_ms: float = 20.0,
) -> dict[str, Any]:
    ctrl_overrides = {
        "tau_sec": 0.9,
        "min_margin": 0.06,
        "min_norm_certainty": 0.015,
        "moderate_margin": 0.16,
        "high_margin": 0.32,
        "moderate_certainty": 0.06,
        "high_certainty": 0.18,
        "moderate_target_gain_db": 3.0,
        "moderate_competitor_gain_db": -9.0,
        "high_target_gain_db": 5.5,
        "high_competitor_gain_db": -16.0,
        "competitor_floor_db": -16.0,
    }
    cfg = DynamicAADRuntimeConfig(
        k_max=4,
        hop_sec=hop_sec,
        filter_mode="ema",
        controller_mode="A_conf",
        sample_rate_hz=16000,
        mix_reference_k=1.0,
        confirm_hits=1,
        ema_tau_sec=0.75,
        controller_cfg_overrides=ctrl_overrides,
    )
    runtime = DynamicAADStreamingRuntime(selector, cfg=cfg, melt=MELTCollector(run_id="win_study"), device="cpu")
    win_smp = max(32, int(round(float(window_sec) * 64.0)))
    pipe = RawDynamicAADPipeline(
        ref_model=ref_model,
        runtime=runtime,
        window_samples_64hz=win_smp,
        fast_lock_min_sec=fast_lock_min_sec,
        device=device,
    )
    pipe.reset(session_id="win_study_0")
    pipe.warmup()
    mixer = StreamMixerRenderer(RendererConfig(sample_rate_hz=16000, mix_reference_k=1.0))

    eeg_500 = np.asarray(trial_data["eeg_500hz"], dtype=np.float32)
    gaze_t = np.asarray(trial_data["gaze_t"], dtype=np.float64)
    gaze_xyz = np.asarray(trial_data["gaze_xyz"], dtype=np.float32)
    gaze_valid = np.asarray(trial_data["gaze_valid"], dtype=bool)
    imu_t = np.asarray(trial_data["imu_t"], dtype=np.float64)
    imu_acc = np.asarray(trial_data["imu_acc"], dtype=np.float32)
    imu_gyro = np.asarray(trial_data["imu_gyro"], dtype=np.float32)

    n_ticks = int(cache["n_ticks"])
    delay_ticks = int(cache["delay_ticks"])
    frame_eeg = int(cache["frame_eeg"])
    sep_frames = cache["sep_frames"]
    hop_dets = cache["hop_dets"]

    g_cur = 0
    i_cur = 0
    eeg_fifo: deque[np.ndarray] = deque()
    enh_chunks: list[np.ndarray] = []
    cur_gains = {"sep_0": 1.0, "sep_1": 1.0}
    hop_timeline: list[dict[str, Any]] = []
    gain_trace: list[dict[str, Any]] = []
    aad_ms_list: list[float] = []

    for tk in range(n_ticks):
        t_ms = (tk + 1) * frame_ms
        sep_arr = sep_frames[tk]
        out_f = mixer.render({"sep_0": sep_arr[0], "sep_1": sep_arr[1]}, cur_gains)
        enh_chunks.append(out_f)

        e0, e1 = tk * frame_eeg, (tk + 1) * frame_eeg
        eeg_fifo.append(eeg_500[e0:e1])
        if tk < delay_ticks:
            continue

        tk_phys = tk - delay_ticks
        t_phys_sec = (tk_phys + 1) * (frame_ms / 1000.0)
        sep_4 = np.zeros((4, sep_arr.shape[1]), dtype=sep_arr.dtype)
        sep_4[:2] = sep_arr
        pipe.push_audio_chunk(sep_4)
        pipe.push_eeg_chunk(eeg_fifo.popleft())

        g_next = int(np.searchsorted(gaze_t, t_phys_sec, side="right"))
        if g_next > g_cur:
            pipe.push_gaze_samples(gaze_t[g_cur:g_next], gaze_xyz[g_cur:g_next], gaze_valid[g_cur:g_next])
            g_cur = g_next
        i_next = int(np.searchsorted(imu_t, t_phys_sec, side="right"))
        if i_next > i_cur:
            pipe.push_imu_samples(imu_t[i_cur:i_next], imu_acc[i_cur:i_next], imu_gyro[i_cur:i_next], covered_until_rel_sec=t_phys_sec)
            i_cur = i_next
        else:
            pipe.imu_prep.advance_clock_to(t_phys_sec)

        if tk in hop_dets:
            step_dets, step_has_doa = hop_dets[tk]
            t_a0 = time.perf_counter()
            res = pipe.step_if_ready(t_ms=t_ms, detections=step_dets, has_doa=step_has_doa, deadline_budget_ms=hop_sec * 1000.0)
            if res.get("warmed_up"):
                aad_ms_list.append((time.perf_counter() - t_a0) * 1000.0)
                hop_timeline.append(res)
                tg = res.get("target_gains_lin") or {}
                cur_gains = {f"sep_{k}": float(tg.get(f"sep_{k}", 1.0)) for k in range(2)}
                gain_trace.append({
                    "t_ms": float(res["t_ms"]),
                    "top": int(np.argmax(np.asarray(res["probs"][:2]))),
                    "gains_db": {k: 20.0 * float(np.log10(max(v, 1e-6))) for k, v in cur_gains.items()},
                })

    runtime.end_session()
    act_tk = min(len(enh_chunks) - 1, max(0, int(round((hop_timeline[0]["t_ms"] / 1000.0) / (frame_ms / 1000.0))))) if hop_timeline else 0
    enh_act = np.concatenate(enh_chunks[act_tk:])
    raw_act = np.concatenate(cache["raw_frames"][act_tk:])
    tgt_act = np.concatenate(cache["tgt_frames"][act_tk:])
    sep_act = np.stack([np.concatenate([f[k] for f in sep_frames[act_tk:]]) for k in range(2)], axis=0)

    si_raw = s70._lag_aligned_si_sdr_db(raw_act, tgt_act)
    si_enh = s70._lag_aligned_si_sdr_db(enh_act, tgt_act)
    delay_smp = s70.estimate_output_delay_samples(enh_act, tgt_act)
    sep_sdrs = [s70._lag_aligned_si_sdr_db(sep_act[k], tgt_act) for k in range(2)]
    true_sep_idx = int(np.argmax(sep_sdrs))

    first_boost_ms = next((g["t_ms"] for g in gain_trace if max(g["gains_db"].values()) > 0.1), None)
    active_start_ms = float(hop_timeline[0]["t_ms"]) if hop_timeline else 10000.0
    seg_gain_db, post_boost_gain_db = s71._compute_segmental_and_post_boost_gains(
        enh_act=enh_act, raw_act=raw_act, tgt_act=tgt_act,
        enh_delay_smp=delay_smp, first_boost_t_ms=first_boost_ms, active_start_t_ms=active_start_ms,
    )
    return {
        "n_active_hops": len(hop_timeline),
        "hop_acc": float(np.mean([g["top"] == true_sep_idx for g in gain_trace])) if gain_trace else float("nan"),
        "first_boost_t_ms": first_boost_ms,
        "seg_1s_gain_db": float(seg_gain_db),
        "post_boost_gain_db": float(post_boost_gain_db),
        "global_gain_db": float(si_enh - si_raw),
        "aad_p50_ms": float(np.percentile(aad_ms_list, 50)) if aad_ms_list else 0.0,
        "aad_p99_ms": float(np.percentile(aad_ms_list, 99)) if aad_ms_list else 0.0,
    }


def _agg(rows: list[dict[str, Any]]) -> dict[str, Any]:
    fb = [r["first_boost_t_ms"] / 1000.0 for r in rows if r["first_boost_t_ms"] is not None]
    pb = [r["post_boost_gain_db"] for r in rows if np.isfinite(r["post_boost_gain_db"])]
    accs = [r["hop_acc"] for r in rows if np.isfinite(r["hop_acc"])]
    return {
        "n_trials": len(rows),
        "n_boosted": len(fb),
        "hops": float(np.mean([r["n_active_hops"] for r in rows])),
        "hop_acc": float(np.mean(accs)) if accs else float("nan"),
        "hop_acc_med": float(np.median(accs)) if accs else float("nan"),
        "first_boost_sec": float(np.mean(fb)) if fb else float("nan"),
        "seg_1s_db": float(np.nanmean([r["seg_1s_gain_db"] for r in rows])),
        "post_boost_db": float(np.mean(pb)) if pb else float("nan"),
        "global_db": float(np.nanmean([r["global_gain_db"] for r in rows])),
        "aad_p50_ms": float(np.mean([r["aad_p50_ms"] for r in rows])),
    }


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Multi-trial 0.5s..10s window & fast-lock causal RT multimodal study.")
    p.add_argument("--synthetic-smoke", action="store_true")
    p.add_argument("--hf-root", type=Path, default=None)
    p.add_argument("--h1b-dir", type=Path, default=None)
    p.add_argument("--selector-dir", type=Path, default=None)
    p.add_argument("--oof-npz", type=Path, default=None)
    p.add_argument("--split-manifest", type=Path, default=None)
    p.add_argument("--sep-dir", type=Path, default=ROOT / "outputs" / "sepformer_cache")
    p.add_argument("--n-trials", type=int, default=30)
    p.add_argument("--duration-sec", type=float, default=30.0)
    p.add_argument("--configs", type=str, default="", help="Optional comma-separated config names to run.")
    p.add_argument("--config-workers", type=int, default=4, help="Parallel CPU threads for replaying configs per trial.")
    p.add_argument("--resume", action="store_true", help="Resume from trial_results.jsonl in --out-dir.")
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--out-dir", type=Path, default=ROOT / "outputs" / "window_latency_study")
    args = p.parse_args(argv)

    t0_all = time.perf_counter()
    all_configs: list[tuple[str, float, float | None]] = (
        [(f"fixed_{w:g}s", w, None) for w in HORIZONS_SEC]
        + [(f"fastlock_{w:g}s", 10.0, w) for w in [0.5, 1.0, 2.0, 5.0, 7.0]]
    )
    if args.configs.strip():
        keep = {c.strip() for c in args.configs.split(",") if c.strip()}
        configs = [c for c in all_configs if c[0] in keep]
    else:
        configs = all_configs

    args.out_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = args.out_dir / "trial_results.jsonl"
    results_by_cfg: dict[str, list[dict[str, Any]]] = {name: [] for name, _, _ in configs}
    done_trials: set[str] = set()

    if args.resume and jsonl_path.exists():
        for line in jsonl_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            done_trials.add(rec["trial_id"])
            for name, row in rec["configs"].items():
                if name in results_by_cfg:
                    results_by_cfg[name].append(row)
        print(f"[RESUME] Loaded {len(done_trials)} completed trials from {jsonl_path}", flush=True)

    if args.synthetic_smoke:
        ref = RefCAADModel(n_eeg_ch=6, n_segments=1, audio_n_bands=8, direction="centred").eval()
        sel = DynamicCandidateAADNet(rel_dim=14, use_imu_encoder=True).eval()
        sep = CausalOverlapNeuralSeparator(
            lambda x: np.stack([x * 0.7, x * 0.3], axis=0),
            CausalNeuralSeparatorConfig(n_sources=2, input_sr_hz=16000, model_sr_hz=16000, context_sec=1.0, step_sec=0.25),
        )
        td = s67._make_synthetic_raw_trial(duration_sec=args.duration_sec, target_idx=0, seed=42)
        cache = _extract_sep_and_doa_cache(separator=sep, trial_data=td, azimuths_deg=[-22.5, 67.5])
        for name, w_sec, fl_sec in configs:
            results_by_cfg[name].append(_replay_cached_trial(
                ref_model=ref, selector=sel, trial_data=td, cache=cache,
                window_sec=w_sec, fast_lock_min_sec=fl_sec, device="cpu",
            ))
    else:
        if not (args.hf_root and args.h1b_dir and args.selector_dir and args.oof_npz):
            raise SystemExit("Provide --hf-root, --h1b-dir, --selector-dir, --oof-npz (or --synthetic-smoke).")
        manifest = args.split_manifest or (args.oof_npz.parent / "split_manifest_52_12_16_20.json")
        trials = s68.select_stratified_outer_trials(oof_npz=args.oof_npz, split_manifest=manifest, n_trials=args.n_trials)

        if args.device.startswith("cuda") and torch.cuda.is_available():
            devices = [f"cuda:{i}" for i in range(torch.cuda.device_count())]
        else:
            devices = [args.device]
        print(f"Using {len(devices)} worker device(s): {devices} | configs={len(configs)}", flush=True)

        # Build one SepFormer instance per GPU worker
        gpu_seps: dict[str, CausalOverlapNeuralSeparator] = {}
        for dev in devices:
            sep_fn = make_speechbrain_sepformer_fn(savedir=str(args.sep_dir), device=dev)
            gpu_seps[dev] = CausalOverlapNeuralSeparator(
                sep_fn,
                CausalNeuralSeparatorConfig(n_sources=2, input_sr_hz=16000, model_sr_hz=8000, context_sec=1.6, step_sec=0.25),
            )

        # Filter trials with available raw files and not yet done
        todo: list[tuple[dict[str, Any], dict[str, Any]]] = []
        all_az = [-67.5, -22.5, 22.5, 67.5]
        for tr in trials:
            if len(todo) + len(done_trials) >= args.n_trials:
                break
            tid = f"{tr['subject_str']}/{tr['trial_str']}"
            if tid in done_trials:
                continue
            try:
                base_td = s68._extract_raw_trial_from_hf(
                    hf_root=args.hf_root, subj_str=tr["subject_str"], trial_str=tr["trial_str"],
                    target_idx=tr["target_idx"], duration_sec=args.duration_sec,
                )
            except FileNotFoundError:
                continue
            todo.append((tr, base_td))

        q: queue.Queue[tuple[dict[str, Any], dict[str, Any]]] = queue.Queue()
        for item in todo:
            q.put(item)
        write_lock = threading.Lock()
        model_lock = threading.Lock()
        fold_models_cache: dict[tuple[int, str], tuple[Any, Any]] = {}
        done_count = {"n": len(done_trials)}

        def _get_models(fold: int, dev: str) -> tuple[Any, Any]:
            key = (fold, dev)
            with model_lock:
                if key not in fold_models_cache:
                    ref_m, sel_m = s68._load_fold_models(fold=fold, h1b_ckpt_dir=args.h1b_dir, selector_ckpt_dir=args.selector_dir)
                    ref_m = ref_m.to(dev).eval()
                    fold_models_cache[key] = (ref_m, sel_m)
                return fold_models_cache[key]

        def _worker(dev: str) -> None:
            sep = gpu_seps[dev]
            while True:
                try:
                    tr, base_td = q.get_nowait()
                except queue.Empty:
                    return
                tid = f"{tr['subject_str']}/{tr['trial_str']}"
                t_tr0 = time.perf_counter()
                ref_m, sel_m = _get_models(int(tr["fold"]), dev)
                td = s78.prepare_2spk_lr_trial(base_td, drop_gaze=False)
                tgt = int(base_td.get("target_idx", 0))
                comp = next(i for i in range(base_td["aud_16khz"].shape[0]) if i != tgt)
                azs = [all_az[i] for i in sorted([tgt, comp])]

                cache = _extract_sep_and_doa_cache(separator=sep, trial_data=td, azimuths_deg=azs)

                def _run_one_cfg(cfg_item: tuple[str, float, float | None]) -> tuple[str, dict[str, Any]]:
                    name, w_sec, fl_sec = cfg_item
                    return name, _replay_cached_trial(
                        ref_model=ref_m, selector=sel_m, trial_data=td, cache=cache,
                        window_sec=w_sec, fast_lock_min_sec=fl_sec, device=dev,
                    )

                cfg_workers = max(1, min(int(args.config_workers), len(configs)))
                with ThreadPoolExecutor(max_workers=cfg_workers) as cfg_ex:
                    cfg_rows = dict(cfg_ex.map(_run_one_cfg, configs))
                with write_lock:
                    for name, row in cfg_rows.items():
                        results_by_cfg[name].append(row)
                    with jsonl_path.open("a", encoding="utf-8") as f:
                        f.write(json.dumps({"trial_id": tid, "az": azs, "configs": cfg_rows}) + "\n")
                    done_count["n"] += 1
                    print(
                        f"[+{time.perf_counter()-t0_all:6.1f}s] {done_count['n']}/{args.n_trials} {tid} ({dev}) "
                        f"az={azs} sep_p50={cache['sep_p50_ms']:.1f}ms (trial {time.perf_counter()-t_tr0:.1f}s)",
                        flush=True,
                    )
                q.task_done()

        with ThreadPoolExecutor(max_workers=len(devices)) as ex:
            futs = [ex.submit(_worker, d) for d in devices]
            for f in futs:
                f.result()

    summary = {name: _agg(rows) for name, rows in results_by_cfg.items() if rows}
    (args.out_dir / "window_study_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\n=== CAUSAL REAL-TIME MULTIMODAL WINDOW & FAST-LOCK STUDY ===", flush=True)
    print(f"{'config':>14s} | {'boosted':>7s} | {'hops':>5s} | {'hop_acc':>7s} | {'med_acc':>7s} | {'first_boost':>11s} | {'seg_1s':>8s} | {'post_boost':>10s} | {'global':>8s} | {'aad_p50':>7s}", flush=True)
    print("-" * 112, flush=True)
    for name, _, _ in configs:
        if name not in summary:
            continue
        s = summary[name]
        fb = f"{s['first_boost_sec']:5.2f}s" if np.isfinite(s["first_boost_sec"]) else "   n/a"
        pb = f"{s['post_boost_db']:+7.2f}dB" if np.isfinite(s["post_boost_db"]) else "      n/a"
        print(
            f"{name:>14s} | {s['n_boosted']:2d}/{s['n_trials']:<4d} | {s['hops']:5.1f} | {s['hop_acc']:7.3f} | {s['hop_acc_med']:7.3f} | {fb:>11s} | "
            f"{s['seg_1s_db']:+6.2f}dB | {pb:>10s} | {s['global_db']:+6.2f}dB | {s['aad_p50_ms']:5.1f}ms",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
