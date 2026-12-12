"""Mode B Causal Real-Time Streaming Replay, Scientific Evaluator, and Mode A vs B Comparator.

Executes genuine stateful causal preprocessing, continuous timestamped packet ingestion,
rolling 10s/5s ring-buffer windowing, and a real bounded inference queue against the
frozen H1b checkpoints — strictly separated from Mode A (`scripts/27_realtime_replay.py`).
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
import importlib.util
import json
import logging
from pathlib import Path
import subprocess
import sys
import time
from typing import Any

import numpy as np
import pandas as pd
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data.audio_loader import load_trial_audio_files  # noqa: E402
from src.data.dataset_access import fetch_json_file  # noqa: E402
from src.data.hf_streaming import DEFAULT_REPO_ID, PINNED_REVISION, get_default_cache_dir  # noqa: E402
from src.data.trial_loader import load_eeg_trial, load_metadata_bundle, load_timing_json  # noqa: E402
from src.deployment.causal_dsp import VALID_CAUSAL_NORM_MODES  # noqa: E402
from src.deployment.h1b_runtime import FROZEN_H1B_CONFIG, lock_and_load_h1b_checkpoints  # noqa: E402
from src.deployment.streaming_runtime import (  # noqa: E402
    BoundedInferenceQueue,
    ModeBStreamingRuntime,
    QueuedWindowWorkItem,
    StreamingDecisionEvent,
)
from src.deployment.streaming_simulator import (  # noqa: E402
    build_trial_packet_schedule,
    replay_trial_packets,
)
from src.evaluation.information_screen import write_csv_rows  # noqa: E402
from src.evaluation.realtime_metrics import (  # noqa: E402
    compute_probability_and_calibration_metrics,
    compute_scientific_performance,
    compute_statistical_significance,
    summarize_stage_latencies,
)
from src.evaluation.resource_monitor import (  # noqa: E402
    ResourceAndPowerMonitor,
    collect_hardware_manifest,
    estimate_dsp_ops_per_10s_window,
    estimate_ref_c_h1b_model_macs,
)
from src.preprocessing.multiband_audio import audio_only_probe_multiband  # noqa: E402
from src.splits.official_split_loader import load_within_splits  # noqa: E402
from src.synchronization.timing_parser import parse_timing_json  # noqa: E402

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("mode_b_streaming_30")

MODE_B_STAGE_KEYS: tuple[str, ...] = (
    "eeg_packet_rx_ms",
    "audio_packet_rx_ms",
    "sync_align_ms",
    "eeg_preproc_ms",
    "gammatone_extract_ms",
    "audio_resample_norm_ms",
    "queue_wait_ms",
    "mod_eq_ms",
    "qmatch_ms",
    "tensor_transfer_ms",
    "model_forward_ms",
    "candidate_scoring_ms",
    "final_decision_ms",
    "total_window_processing_ms",
    "end_to_end_window_latency_ms",
)


def _load_m27_helpers():
    p = REPO_ROOT / "scripts" / "27_realtime_replay.py"
    spec = importlib.util.spec_from_file_location("m27_helpers_for_30", str(p))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to load {p}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["m27_helpers_for_30"] = mod
    spec.loader.exec_module(mod)
    return mod


def _get_git_commit() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=str(REPO_ROOT), text=True, timeout=3.0
        ).strip()
    except Exception:
        return "unknown"


class _CollectorQueueAdapter:
    """Lightweight queue adapter used ONLY by parallel fast-replay CPU workers to capture `QueuedWindowWorkItem`s."""

    def __init__(self) -> None:
        self.device = torch.device("cpu")
        self.items: list[QueuedWindowWorkItem] = []

    def reset_session_aggregator(self, session_id: str) -> None:
        _ = session_id

    def enqueue(self, item: QueuedWindowWorkItem) -> bool:
        self.items.append(item)
        return True


_MODE_B_WORKER_CACHE: dict[tuple[tuple[str, ...], str], tuple[ModeBStreamingRuntime, _CollectorQueueAdapter]] = {}


def _parallel_mode_b_trial_dsp_worker(task: tuple[Any, ...]) -> list[QueuedWindowWorkItem]:
    """Run exact packet-by-packet Mode B causal ingestion & DSP for one trial in a fast-replay worker."""
    torch.set_num_threads(1)
    (
        item,
        audio_layout,
        audio_manifest,
        repo_id,
        cdir,
        eeg_chunk_ms,
        audio_chunk_ms,
        warmup_sec,
        async_audio,
        jitter_ms,
        align_mode,
        norm_mode,
        seed,
    ) = task
    sid, tid = item["sid"], item["tid"]
    tinfo = parse_timing_json(load_timing_json(sid, tid, repo_id=repo_id, cache_dir=cdir))
    eeg_d = load_eeg_trial(sid, tid, repo_id=repo_id, cache_dir=cdir)
    afiles = load_trial_audio_files(tid, audio_manifest, repo_id=repo_id, cache_dir=cdir)

    cache_key = (tuple(str(c) for c in eeg_d["ch_names"]), str(norm_mode))
    cached = _MODE_B_WORKER_CACHE.get(cache_key)
    if cached is None:
        collector = _CollectorQueueAdapter()
        rt = ModeBStreamingRuntime(
            collector,  # type: ignore[arg-type]
            ch_names=eeg_d["ch_names"],
            norm_mode=norm_mode,
            gammatone_backend="cpu",
        )
        _MODE_B_WORKER_CACHE[cache_key] = (rt, collector)
    else:
        rt, collector = cached
        collector.items.clear()
    pkts = build_trial_packet_schedule(
        eeg_raw=eeg_d["eeg_raw"],
        t_sec=eeg_d["t_sec"],
        audio_files=afiles,
        audio_layout=audio_layout,
        timing=tinfo,
        eeg_chunk_ms=eeg_chunk_ms,
        audio_chunk_ms=audio_chunk_ms,
        pre_anchor_warmup_sec=warmup_sec,
        asynchronous_audio_streams=async_audio,
        arrival_jitter_ms=jitter_ms,
        align_mode=align_mode,
        seed=seed + int(item["global_trial_idx"]),
    )
    rt.start_session(
        session_id=f"{sid}_{tid}",
        anchor_unix=tinfo.anchor_unix,
        fold=int(item["fold"]),
        base_global_window_index=int(item["global_trial_idx"]) * 5,
        metadata={
            "sid": sid,
            "subject_int": int(item["subject_int"]),
            "tid": tid,
            "global_trial_idx": int(item["global_trial_idx"]),
        },
    )
    for pkt in pkts:
        if pkt.kind == "eeg":
            rt.push_eeg_chunk(pkt.samples, pkt.start_unix)
        elif pkt.kind == "audio_sync":
            rt.push_synchronized_audio_chunks(pkt.samples, pkt.start_unix)
        else:
            rt.push_audio_chunk(pkt.stream_idx, pkt.samples, pkt.start_unix)
    return collector.items


def _compute_alternative_aggregation_accuracies(
    events: list[StreamingDecisionEvent],
    true_spk_by_g_trial: dict[int, int],
) -> dict[str, Any]:
    """Evaluate R2-comparable cumulative sum vs overlap-free disjoint sum vs EWMA at 10..30s horizons."""
    by_trial: dict[int, list[StreamingDecisionEvent]] = {}
    for ev in events:
        gt = int(ev.metadata["global_trial_idx"])
        by_trial.setdefault(gt, []).append(ev)
    for gt in by_trial:
        by_trial[gt].sort(key=lambda e: e.session_window_pos)

    horizons = [(0, "10s"), (1, "15s"), (2, "20s"), (3, "25s"), (4, "30s")]
    out: dict[str, dict[str, float]] = {
        "r2_comparable_cumulative_sum": {},
        "non_overlapping_disjoint_sum": {},
        "ewma_recency_weighted": {},
    }
    for max_pos, h_label in horizons:
        c_sum, c_no, c_ew, tot = 0, 0, 0, 0
        for gt, evs in by_trial.items():
            sub = [e for e in evs if e.session_window_pos <= max_pos]
            if not sub:
                continue
            last_ev = sub[-1]
            y_true = true_spk_by_g_trial[gt]
            if last_ev.cumulative_pred_speaker == y_true:
                c_sum += 1
            if last_ev.non_overlapping_pred_speaker == y_true:
                c_no += 1
            if last_ev.ewma_pred_speaker == y_true:
                c_ew += 1
            tot += 1
        denom = max(1, tot)
        out["r2_comparable_cumulative_sum"][h_label] = float(c_sum / denom)
        out["non_overlapping_disjoint_sum"][h_label] = float(c_no / denom)
        out["ewma_recency_weighted"][h_label] = float(c_ew / denom)
    return out


def _compute_warmup_by_window_position(
    events: list[StreamingDecisionEvent],
    true_spk_by_g_trial: dict[int, int],
) -> list[dict[str, Any]]:
    """Measure per-window-position accuracy (`pos 0 [0,10s]` .. `pos 4 [20,30s]`) to diagnose causal warm-up."""
    rows: list[dict[str, Any]] = []
    for pos in range(5):
        sub = [e for e in events if e.session_window_pos == pos]
        if not sub:
            continue
        acc = float(np.mean([int(e.pred_speaker == true_spk_by_g_trial[int(e.metadata["global_trial_idx"])]) for e in sub]))
        rows.append({
            "win_pos_in_trial": pos,
            "window_span_sec": f"[{pos * 5}, {pos * 5 + 10}]",
            "n_windows": len(sub),
            "accuracy_10s": round(acc, 6),
        })
    return rows


def _compare_against_mode_a(
    mode_b_events: list[StreamingDecisionEvent],
    true_spk_by_g_trial: dict[int, int],
    mode_a_dir: Path,
    *,
    n_boot: int = 2000,
    seed: int = 42,
) -> dict[str, Any]:
    """Compute paired window-aligned Mode B vs Mode A comparison on shared `window_index` rows."""
    pred_csv = mode_a_dir / "predictions.csv"
    if not pred_csv.exists():
        raise FileNotFoundError(f"Mode A predictions.csv not found in {mode_a_dir}")
    df_a = pd.read_csv(pred_csv)
    a_by_widx = {int(r["window_index"]): r for _, r in df_a.iterrows()}

    shared_b_ok: list[float] = []
    shared_a_ok: list[float] = []
    shared_agree: list[float] = []
    shared_logit_l1: list[float] = []
    shared_ctid: list[str] = []

    for ev in mode_b_events:
        widx = int(ev.global_window_index)
        if widx not in a_by_widx:
            continue
        ra = a_by_widx[widx]
        y_true = true_spk_by_g_trial[int(ev.metadata["global_trial_idx"])]
        b_ok = float(ev.pred_speaker == y_true)
        a_ok = float(int(ra["correct"]) == 1)
        shared_b_ok.append(b_ok)
        shared_a_ok.append(a_ok)
        shared_agree.append(float(ev.pred_speaker == int(ra["pred_speaker"])))
        lg_a = np.array([float(ra[f"logit_{i}"]) for i in range(4)], dtype=np.float64)
        shared_logit_l1.append(float(np.mean(np.abs(ev.slot_logits.astype(np.float64) - lg_a))))
        shared_ctid.append(str(ev.metadata["tid"]))

    if not shared_b_ok:
        return {"n_shared_windows": 0}

    b_arr = np.asarray(shared_b_ok, dtype=np.float64)
    a_arr = np.asarray(shared_a_ok, dtype=np.float64)
    ct_arr = np.asarray(shared_ctid)
    uniq_c = np.unique(ct_arr)
    n_g = len(uniq_c)
    g_diff = np.array([b_arr[ct_arr == u].mean() - a_arr[ct_arr == u].mean() for u in uniq_c], dtype=np.float64)
    rng = np.random.default_rng(seed)
    picks = rng.integers(0, n_g, size=(n_boot, n_g))
    boot_d = g_diff[picks].mean(axis=1)

    return {
        "mode_a_dir": str(mode_a_dir),
        "n_shared_windows": len(shared_b_ok),
        "n_content_groups": int(n_g),
        "mode_a_10s_acc": float(a_arr.mean()),
        "mode_b_10s_acc": float(b_arr.mean()),
        "delta_mode_b_minus_mode_a": float(b_arr.mean() - a_arr.mean()),
        "delta_group_weighted": float(g_diff.mean()),
        "delta_95ci_low": float(np.percentile(boot_d, 2.5)),
        "delta_95ci_high": float(np.percentile(boot_d, 97.5)),
        "prediction_agreement_rate": float(np.mean(shared_agree)),
        "mean_slot_logit_abs_diff": float(np.mean(shared_logit_l1)),
    }


def run_mode_b_streaming(args: argparse.Namespace) -> dict[str, Any]:
    if args.threads is not None and args.threads > 0:
        torch.set_num_threads(int(args.threads))

    m27 = _load_m27_helpers()
    device = torch.device(args.device if (args.device != "cuda" or torch.cuda.is_available()) else "cpu")
    cdir = get_default_cache_dir(args.cache_dir)
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_dir = (
        Path(args.out_dir)
        if args.out_dir
        else (REPO_ROOT / "outputs" / f"h1b_mode_b_{args.tier}_{args.pace_mode}_{device.type}_{ts}")
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    folds_meta = load_within_splits(cache_dir=cdir)
    test_tid_to_fold: dict[str, int] = {}
    for fm in folds_meta:
        f_num = int(fm["fold"])
        for t_str in fm["test_trials"]:
            test_tid_to_fold[str(t_str)] = f_num

    needed_folds = sorted(set(args.folds)) if args.folds else [0, 1, 2, 3, 4]
    models, ckpt_hashes = lock_and_load_h1b_checkpoints(args.ckpt_dir, device=device, folds=needed_folds)

    meta = load_metadata_bundle(repo_id=args.repo_id, cache_dir=cdir)
    audio_manifest = fetch_json_file("metadata/audio_manifest.json", repo_id=args.repo_id, cache_dir=cdir)
    trials_df = meta["trials"]
    trials_df = trials_df[trials_df["kind"] == "main"].copy()
    subj_list = args.subjects if args.subjects else [f"S{i:02d}" for i in range(1, 17)]
    subj_filter = set(subj_list)
    fold_filter = set(needed_folds)

    all_pairs: list[dict[str, Any]] = []
    true_spk_by_g_trial: dict[int, int] = {}
    g_trial_idx = 0
    for sid in [f"S{i:02d}" for i in range(1, 17)]:
        s_int = int(sid.lstrip("S"))
        for _, row in trials_df.iterrows():
            tid = str(row["trial_id"])
            att_spk = int(row["attended_speaker"])
            f_num = test_tid_to_fold[tid]
            true_spk_by_g_trial[g_trial_idx] = att_spk - 1
            if sid in subj_filter and f_num in fold_filter:
                all_pairs.append({
                    "sid": sid,
                    "subject_int": s_int,
                    "tid": tid,
                    "att_spk": att_spk,
                    "att_idx": att_spk - 1,
                    "fold": f_num,
                    "global_trial_idx": g_trial_idx,
                })
            g_trial_idx += 1

    selected = m27._select_trials_for_tier(all_pairs, tier=args.tier, max_paced_minutes=args.max_paced_minutes)
    if not selected:
        raise ValueError("No trials matched selection criteria.")

    if not args.no_prefetch:
        m27._prefetch_raw_hf_assets(selected, audio_manifest, args.repo_id, cdir)

    hw_manifest = collect_hardware_manifest()
    sample_model = models[needed_folds[0]]
    macs_info = estimate_ref_c_h1b_model_macs(sample_model)
    dsp_ops_info = estimate_dsp_ops_per_10s_window()

    inf_queue = BoundedInferenceQueue(
        models_by_fold=models,
        device=device,
        maxsize=args.queue_maxsize,
        overflow_policy=args.overflow_policy,
        deadline_budget_ms=args.deadline_ms,
        ewma_alpha=args.ewma_alpha,
        checkpoint_policy=args.checkpoint_policy,
        live_fold=args.live_fold,
        start_worker=True,
    )

    monitor = ResourceAndPowerMonitor(
        poll_interval_sec=args.power_poll_sec,
        idle_power_watts=args.idle_watts,
        external_active_watts=args.external_active_watts,
        electricity_rate_inr_per_kwh=args.electricity_rate_inr,
    )

    use_par_fast = (
        args.pace_mode == "fast"
        and int(args.num_workers) > 1
        and args.gammatone_backend == "cpu"
    )
    logger.info(
        "Starting H1b Mode B causal streaming | tier=%s | trials=%d | pace=%s | norm=%s | align=%s | device=%s | workers=%d",
        args.tier,
        len(selected),
        args.pace_mode,
        args.norm_mode,
        args.align_mode,
        device,
        int(args.num_workers) if use_par_fast else 1,
    )

    first_eeg_d = load_eeg_trial(selected[0]["sid"], selected[0]["tid"], repo_id=args.repo_id, cache_dir=cdir)
    runtime = ModeBStreamingRuntime(
        inf_queue,
        ch_names=first_eeg_d["ch_names"],
        norm_mode=args.norm_mode,
        gammatone_backend=args.gammatone_backend,
    )

    try:
        with monitor:
            if use_par_fast:
                chunk_sz = max(16, int(args.num_workers) * 8)
                with ProcessPoolExecutor(max_workers=int(args.num_workers)) as pool:
                    for c0 in range(0, len(selected), chunk_sz):
                        sub_items = selected[c0 : c0 + chunk_sz]
                        futs = [
                            pool.submit(
                                _parallel_mode_b_trial_dsp_worker,
                                (
                                    it,
                                    meta["audio_layout"],
                                    audio_manifest,
                                    args.repo_id,
                                    cdir,
                                    args.eeg_chunk_ms,
                                    args.audio_chunk_ms,
                                    args.pre_anchor_warmup_sec,
                                    args.async_audio,
                                    args.arrival_jitter_ms,
                                    args.align_mode,
                                    args.norm_mode,
                                    args.seed,
                                ),
                            )
                            for it in sub_items
                        ]
                        for local_i, fut in enumerate(futs):
                            t_idx = c0 + local_i
                            work_items = fut.result()
                            for wi in work_items:
                                now_w = time.perf_counter()
                                wi.window_arrival_wall_ts = now_w - (sum(wi.ingest_dsp_timings_ms.values()) / 1000.0)
                                wi.window_ready_wall_ts = now_w
                                inf_queue.enqueue(wi)
                            if (t_idx + 1) % 50 == 0 or (t_idx + 1) == len(selected):
                                inf_queue.flush()
                                em = inf_queue.get_emitted_decisions()
                                acc_now = float(
                                    np.mean([
                                        int(e.pred_speaker == true_spk_by_g_trial[int(e.metadata["global_trial_idx"])])
                                        for e in em
                                    ])
                                ) if em else 0.0
                                logger.info(
                                    "Mode B processed %d/%d trials (%d windows) | running_10s_acc=%.4f",
                                    t_idx + 1, len(selected), len(em), acc_now,
                                )
                inf_queue.flush()
            else:
                for t_idx, item in enumerate(selected):
                    sid, tid = item["sid"], item["tid"]
                    t0_rx = time.perf_counter()
                    tinfo = parse_timing_json(load_timing_json(sid, tid, repo_id=args.repo_id, cache_dir=cdir))
                    eeg_d = load_eeg_trial(sid, tid, repo_id=args.repo_id, cache_dir=cdir)
                    afiles = load_trial_audio_files(tid, audio_manifest, repo_id=args.repo_id, cache_dir=cdir)
                    _ = t0_rx

                    pkts = build_trial_packet_schedule(
                        eeg_raw=eeg_d["eeg_raw"],
                        t_sec=eeg_d["t_sec"],
                        audio_files=afiles,
                        audio_layout=meta["audio_layout"],
                        timing=tinfo,
                        eeg_chunk_ms=args.eeg_chunk_ms,
                        audio_chunk_ms=args.audio_chunk_ms,
                        pre_anchor_warmup_sec=args.pre_anchor_warmup_sec,
                        asynchronous_audio_streams=args.async_audio,
                        arrival_jitter_ms=args.arrival_jitter_ms,
                        align_mode=args.align_mode,
                        seed=args.seed + int(item["global_trial_idx"]),
                    )
                    # Notice: attended_speaker is NEVER passed into replay_trial_packets or runtime!
                    replay_trial_packets(
                        runtime,
                        pkts,
                        session_id=f"{sid}_{tid}",
                        anchor_unix=tinfo.anchor_unix,
                        fold=int(item["fold"]),
                        base_global_window_index=int(item["global_trial_idx"]) * 5,
                        metadata={
                            "sid": sid,
                            "subject_int": int(item["subject_int"]),
                            "tid": tid,
                            "global_trial_idx": int(item["global_trial_idx"]),
                        },
                        pace_mode=args.pace_mode,
                        pace_speedup=args.pace_speedup,
                        reset_session=True,
                        flush_on_complete=True,
                    )
                    if (t_idx + 1) % 20 == 0 or (t_idx + 1) == len(selected):
                        em = inf_queue.get_emitted_decisions()
                        acc_now = float(
                            np.mean([
                                int(e.pred_speaker == true_spk_by_g_trial[int(e.metadata["global_trial_idx"])])
                                for e in em
                            ])
                        ) if em else 0.0
                        logger.info(
                            "Mode B processed %d/%d trials (%d windows) | running_10s_acc=%.4f",
                            t_idx + 1, len(selected), len(em), acc_now,
                        )
    finally:
        inf_queue.stop()

    events = inf_queue.get_emitted_decisions()
    if not events:
        raise RuntimeError("Mode B emitted 0 decision events.")

    q_summary = inf_queue.queue_summary()

    # Offline evaluation layer ONLY joins ground-truth labels AFTER inference has completely finished
    logits_arr = np.stack([e.slot_logits for e in events], axis=0)
    perms_arr = np.stack([e.perm_slot_to_spk for e in events], axis=0)
    g_trials_arr = np.array([int(e.metadata["global_trial_idx"]) for e in events], dtype=np.int64)
    true_spk_arr = np.array([true_spk_by_g_trial[int(gt)] for gt in g_trials_arr], dtype=np.int64)
    y_slot_arr = np.array(
        [int(np.where(perms_arr[i] == true_spk_arr[i])[0][0]) for i in range(len(events))],
        dtype=np.int64,
    )
    subj_arr = np.array([int(e.metadata["subject_int"]) for e in events], dtype=np.int64)
    ctid_arr = np.array([str(e.metadata["tid"]) for e in events], dtype=object)
    wpos_arr = np.array([int(e.session_window_pos) for e in events], dtype=np.int64)
    fold_arr = np.array([int(e.fold) for e in events], dtype=np.int64)
    eeg_arr = np.stack([e.eeg_window_tc for e in events], axis=0)
    qm_arr = np.stack([e.qmatch_cands for e in events], axis=0)

    ctrl_preds, zero_couple_max = m27._run_negative_controls_on_replayed_windows(
        models=models,
        win_folds=fold_arr,
        win_eeg=eeg_arr,
        win_qmatch_cands=qm_arr,
        win_perms=perms_arr,
        win_subjects=subj_arr,
        win_trials=g_trials_arr,
        device=device,
        seed=args.seed,
    )
    assert zero_couple_max <= 1e-6, f"Zero-EEG coupling invariant violated: {zero_couple_max}"

    probe_res: dict[str, Any] | None = None
    if len(np.unique(ctid_arr)) >= 5:
        probe_res = audio_only_probe_multiband(
            {"construction": "mode_b_causal_qmatch_modeq4_8_mb8", "A": qm_arr, "pos": true_spk_arr},
            groups=ctid_arr,
            n_splits=5,
            seed=args.seed,
        )

    sci = compute_scientific_performance(
        logits=logits_arr,
        true_slot=y_slot_arr,
        spk_of_slot=perms_arr,
        subjects=subj_arr,
        trial_ids=g_trials_arr,
        win_pos_in_trial=wpos_arr,
        zero_eeg_preds=ctrl_preds["zero_eeg"],
    )
    prob = compute_probability_and_calibration_metrics(logits_arr, y_slot_arr)
    stats = compute_statistical_significance(
        logits=logits_arr,
        true_slot=y_slot_arr,
        spk_of_slot=perms_arr,
        subjects=subj_arr,
        trial_ids=g_trials_arr,
        content_tids=ctid_arr,
        control_preds=ctrl_preds,
        n_perm=args.n_perm,
        n_boot=args.n_boot,
        seed=args.seed,
    )
    agg_comp = _compute_alternative_aggregation_accuracies(events, true_spk_by_g_trial)
    warmup_pos = _compute_warmup_by_window_position(events, true_spk_by_g_trial)

    stage_records = [e.stage_timings_ms for e in events]
    lat_summary = summarize_stage_latencies(
        stage_records, stage_keys=MODE_B_STAGE_KEYS, cadence_budget_ms=args.deadline_ms
    )
    e2e_vals = np.array([e.end_to_end_window_latency_ms for e in events], dtype=np.float64)
    qwait_vals = np.array([e.queue_wait_ms for e in events], dtype=np.float64)
    lat_summary["e2e_p95_ms"] = round(float(np.percentile(e2e_vals, 95)), 4)
    lat_summary["e2e_mean_ms"] = round(float(np.mean(e2e_vals)), 4)
    lat_summary["queue_wait_p95_ms"] = round(float(np.percentile(qwait_vals, 95)), 4)
    lat_summary["real_queue_deadline_misses"] = int(q_summary["deadline_miss_count"])
    lat_summary["real_queue_dropped_windows"] = int(q_summary["dropped_window_count"])
    lat_summary["passes_real_queue_5s_deadline"] = bool(
        q_summary["deadline_miss_count"] == 0
        and q_summary["dropped_window_count"] == 0
        and float(np.percentile(e2e_vals, 95)) < float(args.deadline_ms)
    )
    res_summary = monitor.summarize(n_predictions=len(events), n_trials_30s=len(selected))

    mode_a_comp: dict[str, Any] | None = None
    if args.mode_a_dir:
        mode_a_comp = _compare_against_mode_a(
            events, true_spk_by_g_trial, Path(args.mode_a_dir), n_boot=args.n_boot, seed=args.seed
        )

    # Save CSV/JSON deliverables
    pred_rows: list[dict[str, Any]] = []
    for i, e in enumerate(events):
        y_spk = int(true_spk_arr[i])
        pred_rows.append({
            "window_seq_id": e.window_seq_id,
            "window_index": e.global_window_index,
            "fold": e.fold,
            "subject": int(e.metadata["subject_int"]),
            "subject_id": str(e.metadata["sid"]),
            "content_tid": str(e.metadata["tid"]),
            "trial_id": int(e.metadata["global_trial_idx"]),
            "win_pos_in_trial": e.session_window_pos,
            "window_start_sec": round(e.window_start_sec, 4),
            "window_end_sec": round(e.window_end_sec, 4),
            "true_slot": int(y_slot_arr[i]),
            "pred_slot": e.pred_slot,
            "true_speaker": y_spk,
            "pred_speaker": e.pred_speaker,
            "correct": int(e.pred_speaker == y_spk),
            "cumulative_pred_speaker": e.cumulative_pred_speaker,
            "non_overlapping_pred_speaker": e.non_overlapping_pred_speaker,
            "ewma_pred_speaker": e.ewma_pred_speaker,
            "window_arrival_wall_ts": round(e.window_arrival_wall_ts, 6),
            "window_ready_wall_ts": round(e.window_ready_wall_ts, 6),
            "processing_start_wall_ts": round(e.processing_start_wall_ts, 6),
            "processing_end_wall_ts": round(e.processing_end_wall_ts, 6),
            "decision_emission_wall_ts": round(e.decision_emission_wall_ts, 6),
            "queue_wait_ms": round(e.queue_wait_ms, 4),
            "processing_duration_ms": round(e.processing_duration_ms, 4),
            "end_to_end_window_latency_ms": round(e.end_to_end_window_latency_ms, 4),
            "queue_depth_at_enqueue": e.queue_depth_at_enqueue,
            "deadline_missed": int(e.deadline_missed),
        })
    write_csv_rows(out_dir / "predictions_mode_b.csv", pred_rows)
    write_csv_rows(out_dir / "latency_and_queue_by_stage.csv", lat_summary["rows"])
    write_csv_rows(out_dir / "power_trace.csv", monitor.samples)
    write_csv_rows(out_dir / "warmup_by_window_position.csv", warmup_pos)

    acc_rows = [
        {"metric": "mode_b_window_10s_accuracy", "value": sci["window_10s_accuracy"]},
        {"metric": "mode_b_balanced_accuracy", "value": sci["balanced_accuracy"]},
        {"metric": "mode_b_macro_f1", "value": sci["macro_f1"]},
        {"metric": "mode_b_trial_30s_cum_sum_accuracy", "value": sci["trial_30s_accuracy"]},
        {"metric": "mode_b_trial_30s_non_overlapping_accuracy", "value": agg_comp["non_overlapping_disjoint_sum"]["30s"]},
        {"metric": "mode_b_trial_30s_ewma_accuracy", "value": agg_comp["ewma_recency_weighted"]["30s"]},
        {"metric": "nll_nats", "value": prob["nll_nats"]},
        {"metric": "ce_bits", "value": prob["ce_bits"]},
        {"metric": "brier_score", "value": prob["brier_score"]},
        {"metric": "ece_10bin", "value": prob["ece_10bin"]},
    ]
    write_csv_rows(out_dir / "accuracy_metrics_mode_b.csv", acc_rows)

    (out_dir / "queue_summary.json").write_text(json.dumps(q_summary, indent=2), encoding="utf-8")
    (out_dir / "resource_summary.json").write_text(
        json.dumps({"resource_telemetry": res_summary, "model_macs": macs_info, "dsp_ops": dsp_ops_info}, indent=2),
        encoding="utf-8",
    )
    if mode_a_comp is not None:
        (out_dir / "mode_a_vs_mode_b_comparison.json").write_text(
            json.dumps(mode_a_comp, indent=2), encoding="utf-8"
        )

    manifest = {
        "mode": "Mode_B_Causal_Realtime_Streaming",
        "replay_clock_mode": (
            f"wall_clock_paced_{args.pace_speedup}x" if args.pace_mode == "realtime" else "accelerated_fast_replay"
        ),
        "timestamp_utc": ts,
        "git_commit": _get_git_commit(),
        "dataset_revision": PINNED_REVISION,
        "tier": args.tier,
        "device": str(device),
        "norm_mode": args.norm_mode,
        "align_mode": args.align_mode,
        "eeg_chunk_ms": args.eeg_chunk_ms,
        "audio_chunk_ms": args.audio_chunk_ms,
        "pre_anchor_warmup_sec": args.pre_anchor_warmup_sec,
        "async_audio": bool(args.async_audio),
        "arrival_jitter_ms": args.arrival_jitter_ms,
        "gammatone_backend": args.gammatone_backend,
        "num_workers_fast_replay": int(args.num_workers) if use_par_fast else 1,
        "checkpoint_sha256": ckpt_hashes,
        "frozen_h1b_architecture_config": {
            k: v
            for k, v in FROZEN_H1B_CONFIG.items()
            if k not in ("align_mode", "ref_mode", "frozen_10s_reference_acc")
        },
        "mode_b_actual_preprocessing": {
            "dsp_mode": "causal_mode_b",
            "align_mode": args.align_mode,
            "norm_mode": args.norm_mode,
            "pre_anchor_warmup_sec": args.pre_anchor_warmup_sec,
            "eeg_chunk_ms": args.eeg_chunk_ms,
            "audio_chunk_ms": args.audio_chunk_ms,
            "gammatone_backend": args.gammatone_backend,
        },
        "frozen_h1b_config": FROZEN_H1B_CONFIG,
        "hardware": hw_manifest,
    }
    (out_dir / "run_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    _write_mode_b_markdown_report(
        out_path=out_dir / "MODE_B_REALTIME_BENCHMARK_REPORT.md",
        manifest=manifest,
        sci=sci,
        prob=prob,
        stats=stats,
        probe_res=probe_res,
        agg_comp=agg_comp,
        warmup_pos=warmup_pos,
        lat_summary=lat_summary,
        q_summary=q_summary,
        res_summary=res_summary,
        macs_info=macs_info,
        dsp_ops_info=dsp_ops_info,
        mode_a_comp=mode_a_comp,
    )

    logger.info(
        "DONE Mode B (%s, %s) | 10s_acc=%.4f | 30s_trial_acc=%.4f | e2e_p95_ms=%.2f (misses=%d, drops=%d) -> %s",
        args.tier,
        args.pace_mode,
        sci["window_10s_accuracy"],
        sci["trial_30s_accuracy"],
        lat_summary["e2e_p95_ms"],
        q_summary["deadline_miss_count"],
        q_summary["dropped_window_count"],
        out_dir,
    )
    return {
        "out_dir": str(out_dir),
        "manifest": manifest,
        "scientific": sci,
        "probabilistic": prob,
        "statistics": stats,
        "aggregation_comparison": agg_comp,
        "warmup_by_position": warmup_pos,
        "latency": lat_summary,
        "queue": q_summary,
        "resources": res_summary,
        "mode_a_comparison": mode_a_comp,
    }


def _write_mode_b_markdown_report(
    *,
    out_path: Path,
    manifest: dict[str, Any],
    sci: dict[str, Any],
    prob: dict[str, Any],
    stats: dict[str, Any],
    probe_res: dict[str, Any] | None,
    agg_comp: dict[str, Any],
    warmup_pos: list[dict[str, Any]],
    lat_summary: dict[str, Any],
    q_summary: dict[str, Any],
    res_summary: dict[str, Any],
    macs_info: dict[str, Any],
    dsp_ops_info: dict[str, Any],
    mode_a_comp: dict[str, Any] | None,
) -> None:
    is_rt = manifest["replay_clock_mode"].startswith("wall_clock_paced")
    clock_banner = (
        f"**Wall-Clock Real-Time Paced (`{manifest['replay_clock_mode']}`)**: Packets were released at physical wall-clock cadence."
        if is_rt
        else "**Accelerated Fast Replay (`accelerated_fast_replay`)**: Executed without inter-packet `sleep` for dataset-scale scientific validation. Queue depth and wall-clock deadline metrics below reflect back-to-back stress throughput, NOT 5-second paced wall-clock slack."
    )
    lines = [
        f"# Frozen H1b Mode B Causal Streaming Benchmark Report (`{manifest['tier']}`, `{manifest['device']}`)",
        "",
        f"> **Mode B (Genuine Stateful Causal Streaming)** — NOT Mode A parity.",
        f"> {clock_banner}",
        f"> Causal norm: `{manifest['norm_mode']}` | Alignment: `{manifest['align_mode']}` | Pre-anchor warmup: `{manifest['pre_anchor_warmup_sec']}s` | Chunks: EEG `{manifest['eeg_chunk_ms']}ms`, Audio `{manifest['audio_chunk_ms']}ms`.",
        "",
        "## 1. Scientific Performance (Causal Mode B on Frozen H1b Checkpoints)",
        f"- **Git commit**: `{manifest['git_commit']}` | **Checkpoints (`strict=True`)**: `{len(manifest['checkpoint_sha256'])}` folds",
        f"- **10-second window accuracy (`n={sci['n_windows']}`)**: **`{sci['window_10s_accuracy']:.4f}`** "
        f"(group-weighted=`{stats['observed_10s_acc']:.4f}`, 95% cluster CI `[{stats['acc_ci_low']:.4f}, {stats['acc_ci_high']:.4f}]`, "
        f"trial-blocked perm `p = {stats['trial_blocked_perm_vs_chance']['p_value']:.4f}`)",
        f"- **Balanced accuracy / Macro-F1**: `{sci['balanced_accuracy']:.4f}` / `{sci['macro_f1']:.4f}` "
        f"(precision=`{sci['macro_precision']:.4f}`, recall=`{sci['macro_recall']:.4f}`)",
        f"- **30-second trial accuracy (R2-comparable cumulative sum, `n={sci['n_trials']}`)**: **`{sci['trial_30s_accuracy']:.4f}`**",
        f"- **Listeners above 25% chance**: `{sci['n_subjects_above_chance']}/{sci['n_subjects_total']}` "
        f"(above `zero_eeg`: `{sci['n_subjects_above_zero_eeg']}/{sci['n_subjects_total']}`)",
        "",
        "### Cumulative Horizon & Overlap-Aware Aggregation Comparison",
        "| Aggregation Strategy | 10s | 15s | 20s | 25s | 30s |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for k_agg, label_agg in (
        ("r2_comparable_cumulative_sum", "R2-Comparable Cumulative Sum (Baseline)"),
        ("non_overlapping_disjoint_sum", "Disjoint Non-Overlapping Windows (`[0,10]+[10,20]+[20,30]`)"),
        ("ewma_recency_weighted", "Recency-Weighted EWMA (`alpha=0.5`)"),
    ):
        d_a = agg_comp[k_agg]
        lines.append(
            f"| {label_agg} | `{d_a['10s']:.4f}` | `{d_a['15s']:.4f}` | `{d_a['20s']:.4f}` | `{d_a['25s']:.4f}` | `{d_a['30s']:.4f}` |"
        )

    lines += [
        "",
        "### Causal Warm-Up & Window-Position Profile",
        "| Window Pos | Span (s) | Windows | 10s Accuracy |",
        "|---:|---|---:|---:|",
    ]
    for wp in warmup_pos:
        lines.append(f"| `{wp['win_pos_in_trial']}` | `{wp['window_span_sec']}` | `{wp['n_windows']}` | `{wp['accuracy_10s']:.4f}` |")

    if mode_a_comp and mode_a_comp.get("n_shared_windows", 0) > 0:
        lines += [
            "",
            "## 2. Side-by-Side Mode A (Offline Full-Trial) vs Mode B (Causal Streaming)",
            f"- **Shared evaluated windows**: `{mode_a_comp['n_shared_windows']}` (`{mode_a_comp['n_content_groups']}` content groups)",
            f"- **Mode A 10s accuracy**: `{mode_a_comp['mode_a_10s_acc']:.4f}`",
            f"- **Mode B 10s accuracy**: `{mode_a_comp['mode_b_10s_acc']:.4f}`",
            f"- **Paired difference (`Mode B - Mode A`)**: **`{mode_a_comp['delta_mode_b_minus_mode_a']:+.4f}`** "
            f"(95% content-cluster CI `[{mode_a_comp['delta_95ci_low']:+.4f}, {mode_a_comp['delta_95ci_high']:+.4f}]`)",
            f"- **Top-1 speaker prediction agreement**: `{mode_a_comp['prediction_agreement_rate']:.4f}` "
            f"(mean abs slot-logit shift = `{mode_a_comp['mean_slot_logit_abs_diff']:.4f}`)",
        ]
    else:
        lines += [
            "",
            "## 2. Reference Mode A R2 Baseline (Full-Dataset Historical Reference)",
            "- **Mode A R2 (`n=8000` windows, offline full-trial preprocessing)**: 10s = `0.4244`, 30s = `0.5556`.",
            "- *(Pass `--mode-a-dir <path>` to compute paired window-by-window Mode B minus Mode A CIs on identical windows.)*",
        ]

    lines += [
        "",
        "## 3. Probabilistic Calibration & Negative Controls",
        f"- **NLL (nats)**: `{prob['nll_nats']:.4f}` | **CE (bits)**: `{prob['ce_bits']:.4f}` | **Skill (`2 - CE_bits`)**: `{prob['skill_bits_vs_uniform']:+.4f}` bits",
        f"- **Multiclass Brier**: `{prob['brier_score']:.4f}` | **10-bin ECE**: `{prob['ece_10bin']:.4f}` | **Mean entropy**: `{prob['mean_prediction_entropy_bits']:.4f}` bits",
        "",
        "| Negative Control | Accuracy | Paired Delta (`Real - Ctrl`) | 95% Cluster CI | Paired Perm `p` |",
        "|---|---:|---:|---|---:|",
    ]
    for cname, cd in stats["paired_vs_controls"].items():
        lines.append(
            f"| `{cname}` | `{cd['control_acc']:.4f}` | `{cd['delta_acc']:+.4f}` | "
            f"`[{cd['ci_low']:+.4f}, {cd['ci_high']:+.4f}]` | `{cd['p_value_paired_cluster_perm']:.4f}` |"
        )
    if probe_res is not None:
        lines.append(f"- **Audio-only probe (Mode B causal windows)**: `{probe_res['accuracy']:.4f}` (gate `<= 0.2800`)")

    lines += [
        "",
        "## 4. Bounded Inference Queue & Stage Latency Telemetry",
        f"- **Queue configuration**: `maxsize={q_summary['maxsize']}`, `overflow_policy={q_summary['overflow_policy']}`, `deadline={q_summary['deadline_budget_ms']:.1f} ms`",
        f"- **Enqueued / Processed / Dropped**: `{q_summary['total_enqueued']}` / `{q_summary['total_processed']}` / **`{q_summary['dropped_window_count']}`**",
        f"- **Max observed queue depth**: `{q_summary['max_observed_queue_depth']}` | **Deadline misses (`> {q_summary['deadline_budget_ms']:.0f} ms`)**: **`{q_summary['deadline_miss_count']}`**",
        f"- **End-to-end window latency (mean / P95)**: `{lat_summary['e2e_mean_ms']:.2f} ms` / **`{lat_summary['e2e_p95_ms']:.2f} ms`** (queue wait P95 = `{lat_summary['queue_wait_p95_ms']:.2f} ms`)",
        "",
        "| Stage | Mean (ms) | Median (ms) | P90 (ms) | P95 (ms) | P99 (ms) | Max (ms) |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in lat_summary["rows"]:
        lines.append(
            f"| `{r['stage']}` | `{r['mean_ms']:.3f}` | `{r['median_ms']:.3f}` | `{r['p90_ms']:.3f}` | "
            f"`{r['p95_ms']:.3f}` | `{r['p99_ms']:.3f}` | `{r['max_ms']:.3f}` |"
        )

    lines += [
        "",
        "## 5. Complete-System Compute, Memory & Energy Accounting",
        f"- **Neural Model (`RefCAADModel`)**: `{macs_info['n_total_params']:,}` params | `{macs_info['total_model_macs_per_window']:,}` MACs per 10s window",
        f"- **DSP Operations (reported separately)**: `{dsp_ops_info['total_estimated_dsp_ops_per_10s']:,}` ops per 10s window",
        f"- **Process Tree CPU & RAM (including child workers)**: wall=`{res_summary['wall_time_sec']}s`, CPU time=`{res_summary['process_cpu_time_sec']}s`, "
        f"tree CPU avg/peak=`{res_summary['tree_cpu_pct_avg']}% / {res_summary['tree_cpu_pct_peak']}%`, "
        f"tree RAM avg/peak=`{res_summary['tree_ram_mb_avg']} / {res_summary['tree_ram_mb_peak']} MB`",
        f"- **GPU**: util avg/peak=`{res_summary['gpu_util_pct_avg']} / {res_summary['gpu_util_pct_peak']}%`, torch peak VRAM=`{res_summary['torch_cuda_peak_allocated_mb']} MB`",
        f"- **Power telemetry backends**: `{res_summary['power_backends_used']}` | **scope: `{res_summary['power_scope']}`** (avg power=`{res_summary['avg_measured_power_watts']} W`)",
        f"- **Measured energy**: total active=`{res_summary['total_active_energy_joules']} J`, per prediction=`{res_summary['energy_per_prediction_joules']} J`",
        "",
        "## 6. Limitations and Known Gaps",
        "1. **Domain mismatch between training (zero-phase) and streaming (causal IIR)**: Frozen H1b weights were trained on zero-phase `filtfilt`/`sosfiltfilt` and full-30s trial z-scoring. Mode B replaces these with strictly causal single-pass `sosfilt` and causal rolling/window normalization without retraining; phase response differences near the 1 Hz EEG highpass cutoff can shift waveform morphology slightly relative to training.",
        "2. **Hardware proxy caveat**: Frozen H1b requires the exact 6 scalp sites `FC5, T7, CP5, FC6, T8, CP6` at 500 Hz and 4 pre-separated 16 kHz candidate speaker streams. Applying H1b to behind-the-ear cEEGrid sites or unseparated binaural mixtures without source separation constitutes out-of-domain transfer, not direct reproduction.",
        "3. **Power telemetry scope**: Unless an external wall-power meter (`--external-active-watts`) or Linux CPU RAPL counter is present, NVML/SMI measures **GPU device power only**, not whole-system CPU+DRAM+headset power.",
        "4. **Accelerated vs paced replay**: Fast replay (`--pace-mode fast`) validates exact causal sample dependencies and dataset-scale accuracy quickly, whereas wall-clock queue slack and idle energy must only be claimed from `--pace-mode realtime --pace-speedup 1.0` runs.",
        "",
    ]
    out_path.write_text("\n".join(lines), encoding="utf-8")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Frozen H1b Mode B causal real-time streaming replay & benchmark runner")
    p.add_argument("--ckpt-dir", required=True, help="Directory containing frozen H1b fold_00.pt .. fold_04.pt")
    p.add_argument("--mode-a-dir", default=None, help="Optional Mode A output dir containing predictions.csv for paired comparison")
    p.add_argument("--tier", default="R1", choices=["R0", "R1", "R2", "R3"])
    p.add_argument("--pace-mode", default="fast", choices=["fast", "realtime"])
    p.add_argument("--pace-speedup", type=float, default=1.0, help="1.0 = exact real-time wall-clock pacing when --pace-mode realtime")
    p.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    p.add_argument("--gammatone-backend", default="cpu", choices=["cpu", "cuda"])
    p.add_argument("--norm-mode", default="rolling_30s", choices=list(VALID_CAUSAL_NORM_MODES))
    p.add_argument("--align-mode", default="abs_time_pad", choices=["abs_time_pad", "legacy"])
    p.add_argument("--eeg-chunk-ms", type=float, default=100.0)
    p.add_argument("--audio-chunk-ms", type=float, default=100.0)
    p.add_argument("--pre-anchor-warmup-sec", type=float, default=0.5)
    p.add_argument("--async-audio", action="store_true", help="Ingest 4 audio streams as independent asynchronous single-speaker packets")
    p.add_argument("--arrival-jitter-ms", type=float, default=0.0, help="Simulated deterministic packet transport jitter (ms)")
    p.add_argument("--queue-maxsize", type=int, default=8)
    p.add_argument("--overflow-policy", default="drop_oldest", choices=["drop_oldest", "reject_newest", "block"])
    p.add_argument("--deadline-ms", type=float, default=5000.0)
    p.add_argument("--ewma-alpha", type=float, default=0.5)
    p.add_argument(
        "--checkpoint-policy",
        default="fold_lookup",
        choices=["fold_lookup", "single_fold", "ensemble_mean_logits", "ensemble_mean_probs"],
        help="fold_lookup (CV evaluation using trial fold metadata) vs live deployment policies (single_fold / ensemble).",
    )
    p.add_argument("--live-fold", type=int, default=0, help="Fixed fold checkpoint for --checkpoint-policy single_fold.")
    p.add_argument("--threads", type=int, default=None)
    p.add_argument("--num-workers", type=int, default=1, help="Parallel trial workers for --pace-mode fast")
    p.add_argument("--folds", type=int, nargs="+", default=None)
    p.add_argument("--subjects", nargs="+", default=None)
    p.add_argument("--max-paced-minutes", type=float, default=30.0)
    p.add_argument("--no-prefetch", action="store_true")
    p.add_argument("--power-poll-sec", type=float, default=0.2)
    p.add_argument("--idle-watts", type=float, default=None)
    p.add_argument("--external-active-watts", type=float, default=None)
    p.add_argument("--electricity-rate-inr", type=float, default=None)
    p.add_argument("--n-perm", type=int, default=5000)
    p.add_argument("--n-boot", type=int, default=2000)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--repo-id", default=DEFAULT_REPO_ID)
    p.add_argument("--cache-dir", default=None)
    p.add_argument("--out-dir", default=None)
    return p.parse_args(argv)


if __name__ == "__main__":
    run_mode_b_streaming(parse_args())
