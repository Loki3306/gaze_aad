"""Deployment-matched causal Mode B dataset builder for H1b-Causal training.

Generates training and evaluation windows using the EXACT `ModeBStreamingRuntime`
and `build_trial_packet_schedule` causal DSP pipeline (`StatefulCausalEEGPreprocessor`,
`StatefulCausalGammatonePreprocessor`, `StatefulPolyphaseResampler`, `CausalOnlineNormalizer`,
and physical `abs_time_pad` timestamps) so training features and live streaming inference
features have zero distribution or phase-response skew.
"""
from __future__ import annotations

import json
import os
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import torch

from src.data.audio_loader import load_trial_audio_files
from src.data.dataset_access import fetch_json_file
from src.data.hf_streaming import DEFAULT_REPO_ID, download_hf_file, get_default_cache_dir
from src.data.trial_loader import load_eeg_trial, load_metadata_bundle, load_timing_json
from src.deployment.h1b_runtime import FROZEN_H1B_CHANNELS
from src.deployment.streaming_runtime import ModeBStreamingRuntime, QueuedWindowWorkItem
from src.deployment.streaming_simulator import build_trial_packet_schedule
from src.synchronization.timing_parser import parse_timing_json
from src.utils.logging import get_logger

logger = get_logger("causal_dataset_builder")

CAUSAL_CACHE_VERSION = "causal_mode_b_v2"
N_SPEAKERS = 4


class _WindowWorkItemCollector:
    """Minimal queue stub capturing `QueuedWindowWorkItem`s directly from `ModeBStreamingRuntime`."""

    def __init__(self) -> None:
        self.device = torch.device("cpu")
        self.live_fold = 0
        self.items: list[QueuedWindowWorkItem] = []

    def reset_session_aggregator(self, session_id: str) -> None:
        _ = session_id

    def enqueue(self, item: QueuedWindowWorkItem) -> bool:
        self.items.append(item)
        return True


_CAUSAL_WORKER_CACHE: dict[tuple[Any, ...], tuple[ModeBStreamingRuntime, _WindowWorkItemCollector]] = {}


def _causal_cache_dir_name(
    montage_key: str,
    ref_mode: str,
    align_mode: str,
    causal_norm_mode: str,
    warmup_sec: float,
    chunk_ms: float,
    include_audio: bool = True,
) -> str:
    w_tag = f"{float(warmup_sec):.2f}".rstrip("0").rstrip(".")
    c_tag = f"{float(chunk_ms):.0f}ms"
    suffix = "" if include_audio else "_eeg_only"
    return f"preprocessed_64hz_causal_b2_{montage_key}_{ref_mode}_{align_mode}_{causal_norm_mode}_w{w_tag}_{c_tag}{suffix}"


def _validate_causal_npz(
    z: Any,
    *,
    sid: str,
    tid: str,
    montage_key: str,
    ref_mode: str,
    align_mode: str,
    causal_norm_mode: str,
    warmup_sec: float,
    include_audio: bool = True,
) -> bool:
    req = ("version", "sid", "tid", "montage", "ref_mode", "align_mode", "causal_norm_mode", "warmup_sec", "eeg_w")
    if any(k not in z for k in req):
        return False
    if include_audio and any(f"aud_w_{k}" not in z for k in range(N_SPEAKERS)):
        return False
    return (
        str(z["version"].item()) == CAUSAL_CACHE_VERSION
        and str(z["sid"].item()) == sid
        and str(z["tid"].item()) == tid
        and str(z["montage"].item()) == montage_key
        and str(z["ref_mode"].item()) == ref_mode
        and str(z["align_mode"].item()) == align_mode
        and str(z["causal_norm_mode"].item()) == causal_norm_mode
        and abs(float(z["warmup_sec"].item()) - float(warmup_sec)) < 1e-6
    )


def compute_single_trial_causal_windows(
    *,
    eeg_raw: np.ndarray,
    ch_names: list[str],
    t_sec: np.ndarray,
    audio_files: dict[int, dict[str, Any]] | None,
    audio_layout: dict[str, Any] | None,
    timing: Any,
    align_mode: str = "abs_time_pad",
    causal_norm_mode: str = "rolling_30s",
    ref_mode: str = "good_subset_car",
    warmup_sec: float = 0.5,
    chunk_ms: float = 500.0,
    include_audio: bool = True,
    runtime_cache: dict[tuple[Any, ...], tuple[ModeBStreamingRuntime, _WindowWorkItemCollector]] | None = None,
) -> dict[str, Any]:
    """Run one trial through `ModeBStreamingRuntime` and return `(5, 640, 6)` EEG and (optionally) `4 x (5, 640, 8)` audio."""
    ckey = (tuple(ch_names), causal_norm_mode, ref_mode, bool(include_audio))
    rcache = _CAUSAL_WORKER_CACHE if runtime_cache is None else runtime_cache
    cached = rcache.get(ckey)
    if cached is None:
        collector = _WindowWorkItemCollector()
        rt = ModeBStreamingRuntime(
            collector,  # type: ignore[arg-type]
            ch_names=ch_names,
            norm_mode=causal_norm_mode,
            ref_mode=ref_mode,
            gammatone_backend="cpu",
            include_audio=bool(include_audio),
        )
        rcache[ckey] = (rt, collector)
    else:
        rt, collector = cached
        collector.items.clear()

    pkts = build_trial_packet_schedule(
        eeg_raw=eeg_raw,
        t_sec=t_sec,
        audio_files=audio_files,
        audio_layout=audio_layout,
        timing=timing,
        eeg_chunk_ms=float(chunk_ms),
        audio_chunk_ms=float(chunk_ms),
        pre_anchor_warmup_sec=float(warmup_sec),
        asynchronous_audio_streams=False,
        arrival_jitter_ms=0.0,
        align_mode=align_mode,
        seed=42,
        include_audio=bool(include_audio),
    )
    rt.start_session(
        session_id="train_build",
        anchor_unix=timing.anchor_unix,
        fold=0,
        base_global_window_index=0,
        reset_dsp_state=True,
    )
    for pkt in pkts:
        if pkt.kind == "eeg":
            rt.push_eeg_chunk(pkt.samples, pkt.start_unix)
        elif pkt.kind == "audio_sync":
            rt.push_synchronized_audio_chunks(pkt.samples, pkt.start_unix)
        else:
            rt.push_audio_chunk(pkt.stream_idx, pkt.samples, pkt.start_unix)

    items = list(collector.items)
    collector.items.clear()
    if not items:
        return {"n_windows": 0}

    eeg_w = np.stack([it.eeg_window_tc for it in items], axis=0).astype(np.float32)  # (N_w, 640, 6)
    aud_w = (
        [
            np.stack([it.audio_windows_ktm[k] for it in items], axis=0).astype(np.float32)  # (N_w, 640, 8)
            for k in range(N_SPEAKERS)
        ]
        if include_audio
        else []
    )
    bads_union: set[str] = set()
    for it in items:
        bads_union.update(it.eeg_info.get("detected_bads", []))
    sel_ch = list(FROZEN_H1B_CHANNELS)
    bads_sorted = [ch for ch in sel_ch if ch in bads_union]
    bad_mask = np.array([1 if ch in bads_union else 0 for ch in sel_ch], dtype=np.int64)
    return {
        "n_windows": len(items),
        "eeg_w": eeg_w,
        "aud_w": aud_w,
        "detected_bads": bads_sorted,
        "bad_mask": bad_mask,
    }


def _load_or_compute_causal_trial_npz(
    *,
    sid: str,
    tid: str,
    montage_key: str,
    ref_mode: str,
    align_mode: str,
    causal_norm_mode: str,
    warmup_sec: float,
    chunk_ms: float,
    audio_layout: dict[str, Any],
    audio_manifest: dict[str, dict[str, str]],
    repo_id: str,
    cache_dir: Path,
    rebuild_cache: bool = False,
    include_audio: bool = True,
) -> dict[str, Any]:
    proc_dir = cache_dir / _causal_cache_dir_name(
        montage_key, ref_mode, align_mode, causal_norm_mode, warmup_sec, chunk_ms, include_audio=include_audio
    )
    proc_dir.mkdir(parents=True, exist_ok=True)
    npz_path = proc_dir / f"{sid}_{tid}.npz"

    if npz_path.exists() and not rebuild_cache:
        with np.load(npz_path, allow_pickle=False) as z:
            if _validate_causal_npz(
                z,
                sid=sid,
                tid=tid,
                montage_key=montage_key,
                ref_mode=ref_mode,
                align_mode=align_mode,
                causal_norm_mode=causal_norm_mode,
                warmup_sec=warmup_sec,
                include_audio=include_audio,
            ):
                bads = json.loads(str(z["detected_bads_json"].item()))
                return {
                    "n_windows": int(z["eeg_w"].shape[0]),
                    "eeg_w": z["eeg_w"].astype(np.float32),
                    "aud_w": [z[f"aud_w_{k}"].astype(np.float32) for k in range(N_SPEAKERS)] if include_audio else [],
                    "detected_bads": bads,
                    "bad_mask": z["bad_mask"].astype(np.int64),
                }

    tinfo = parse_timing_json(load_timing_json(sid, tid, repo_id=repo_id, cache_dir=cache_dir))
    eeg_d = load_eeg_trial(sid, tid, repo_id=repo_id, cache_dir=cache_dir)
    afiles = load_trial_audio_files(tid, audio_manifest, repo_id=repo_id, cache_dir=cache_dir) if include_audio else None

    res = compute_single_trial_causal_windows(
        eeg_raw=eeg_d["eeg_raw"],
        ch_names=eeg_d["ch_names"],
        t_sec=eeg_d["t_sec"],
        audio_files=afiles,
        audio_layout=audio_layout if include_audio else None,
        timing=tinfo,
        align_mode=align_mode,
        causal_norm_mode=causal_norm_mode,
        ref_mode=ref_mode,
        warmup_sec=warmup_sec,
        chunk_ms=chunk_ms,
        include_audio=include_audio,
    )
    if res["n_windows"] > 0:
        tmp_path = proc_dir / f".tmp_{os.getpid()}_{sid}_{tid}.npz"
        save_d: dict[str, Any] = {
            "version": np.array(CAUSAL_CACHE_VERSION),
            "sid": np.array(sid),
            "tid": np.array(tid),
            "montage": np.array(montage_key),
            "ref_mode": np.array(ref_mode),
            "align_mode": np.array(align_mode),
            "causal_norm_mode": np.array(causal_norm_mode),
            "warmup_sec": np.array(float(warmup_sec), dtype=np.float64),
            "eeg_w": res["eeg_w"],
            "detected_bads_json": np.array(json.dumps(res["detected_bads"])),
            "bad_mask": res["bad_mask"],
        }
        if include_audio:
            for k in range(N_SPEAKERS):
                save_d[f"aud_w_{k}"] = res["aud_w"][k]
        np.savez_compressed(tmp_path, **save_d)
        os.replace(tmp_path, npz_path)
    return res


def _prewarm_causal_trial_worker(task: tuple[Any, ...]) -> None:
    torch.set_num_threads(1)
    (
        sid,
        tid,
        montage_key,
        ref_mode,
        align_mode,
        causal_norm_mode,
        warmup_sec,
        chunk_ms,
        audio_layout,
        audio_manifest,
        repo_id,
        cdir,
        rebuild_cache,
        include_audio,
    ) = task
    _load_or_compute_causal_trial_npz(
        sid=sid,
        tid=tid,
        montage_key=montage_key,
        ref_mode=ref_mode,
        align_mode=align_mode,
        causal_norm_mode=causal_norm_mode,
        warmup_sec=warmup_sec,
        chunk_ms=chunk_ms,
        audio_layout=audio_layout,
        audio_manifest=audio_manifest,
        repo_id=repo_id,
        cache_dir=cdir,
        rebuild_cache=rebuild_cache,
        include_audio=include_audio,
    )


def _prefetch_raw_hf_for_uncached(
    pairs: list[tuple[str, str]],
    audio_manifest: dict[str, dict[str, str]],
    repo_id: str,
    cache_dir: Path,
    max_workers: int = 16,
    include_audio: bool = True,
) -> None:
    rel_paths: set[str] = set()
    for sid, tid in pairs:
        rel_paths.add(f"data/eeg/subject={sid}/trial={tid}.parquet")
        rel_paths.add(f"media/timing/subject={sid}/trial={tid}.json")
        if include_audio:
            for fname in audio_manifest.get(tid, {}).values():
                rel_paths.add(f"media/audio/{tid}/{fname}")
    if not rel_paths:
        return
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futs = [pool.submit(download_hf_file, rp, repo_id=repo_id, cache_dir=cache_dir) for rp in sorted(rel_paths)]
        for f in futs:
            f.result()


def build_causal_mode_b_dataset(
    montage: str = "temporal_6ch_fc_cp",
    *,
    subjects: list[str] | None = None,
    trial_ids: list[str] | None = None,
    ref_mode: str = "good_subset_car",
    align_mode: str = "abs_time_pad",
    causal_norm_mode: str = "rolling_30s",
    warmup_sec: float = 0.5,
    chunk_ms: float = 500.0,
    bad_ch_policy: str = "keep",
    max_bad_channels: int = 3,
    repo_id: str = DEFAULT_REPO_ID,
    cache_dir: str | Path | None = None,
    rebuild_cache: bool = False,
    num_workers: int = 1,
    include_audio: bool = True,
) -> dict[str, Any]:
    """Build 8,000-window MAESTRO dataset using exact Mode B stateful causal DSP."""
    if montage != "temporal_6ch_fc_cp":
        raise ValueError(f"Mode B causal H1b currently supports montage='temporal_6ch_fc_cp', got '{montage}'")
    if ref_mode not in ("good_subset_car", "subset_car"):
        raise ValueError(f"Unsupported causal ref_mode '{ref_mode}'")
    if align_mode not in ("abs_time_pad", "legacy"):
        raise ValueError(f"Unsupported causal align_mode '{align_mode}'")
    if bad_ch_policy == "mask_zero":
        raise ValueError(
            "bad_ch_policy='mask_zero' is not supported in strict causal_mode_b dataset building "
            "because trial-union bad-channel masking is retrospective (future-window leakage). "
            "Use bad_ch_policy='keep' (default)."
        )
    if bad_ch_policy not in ("keep", "exclude_trial"):
        raise ValueError(f"Unknown bad_ch_policy '{bad_ch_policy}'")

    cdir = get_default_cache_dir(cache_dir)
    meta = load_metadata_bundle(repo_id=repo_id, cache_dir=cdir)
    audio_manifest = fetch_json_file("metadata/audio_manifest.json", repo_id=repo_id, cache_dir=cdir)

    trials_df = meta["trials"]
    trials_df = trials_df[trials_df["kind"] == "main"].copy()
    if trial_ids is not None:
        tset = set(trial_ids)
        trials_df = trials_df[trials_df["trial_id"].isin(tset)].copy()

    subj_list = subjects if subjects is not None else [f"S{i:02d}" for i in range(1, 17)]
    selected_channels = list(FROZEN_H1B_CHANNELS)
    proc_dir = cdir / _causal_cache_dir_name(
        montage, ref_mode, align_mode, causal_norm_mode, warmup_sec, chunk_ms, include_audio=include_audio
    )
    proc_dir.mkdir(parents=True, exist_ok=True)

    uncached_pairs = [
        (sid, str(row["trial_id"]))
        for sid in subj_list
        for _, row in trials_df.iterrows()
        if rebuild_cache or not (proc_dir / f"{sid}_{row['trial_id']}.npz").exists()
    ]
    if len(uncached_pairs) >= 10:
        logger.info("Prefetching raw HF files for %d uncached causal trials...", len(uncached_pairs))
        _prefetch_raw_hf_for_uncached(
            uncached_pairs, audio_manifest, repo_id=repo_id, cache_dir=cdir, include_audio=include_audio
        )

    if num_workers > 1 and uncached_pairs:
        logger.info("Building %d uncached causal Mode B trials across %d workers...", len(uncached_pairs), num_workers)
        tasks = [
            (
                sid,
                tid,
                montage,
                ref_mode,
                align_mode,
                causal_norm_mode,
                float(warmup_sec),
                float(chunk_ms),
                meta["audio_layout"],
                audio_manifest,
                repo_id,
                cdir,
                rebuild_cache,
                include_audio,
            )
            for sid, tid in uncached_pairs
        ]
        with ProcessPoolExecutor(max_workers=int(num_workers)) as pool:
            futs = [pool.submit(_prewarm_causal_trial_worker, t) for t in tasks]
            for idx_f, fut in enumerate(futs, 1):
                fut.result()
                if idx_f % 200 == 0 or idx_f == len(futs):
                    logger.info("Prewarmed %d/%d causal trials", idx_f, len(futs))

    all_eeg: list[np.ndarray] = []
    all_audio: list[list[np.ndarray]] = [[] for _ in range(N_SPEAKERS)]
    all_att_idxs: list[np.ndarray] = []
    all_trial_ids: list[np.ndarray] = []
    trial_meta: list[dict[str, Any]] = []
    trial_bad_masks: list[np.ndarray] = []
    n_excluded_bad_trials = 0
    tid_ctr = 0

    for sid in subj_list:
        s_int = int(sid.lstrip("S"))
        for _, row in trials_df.iterrows():
            tid = str(row["trial_id"])
            att_spk = int(row["attended_speaker"])
            res = _load_or_compute_causal_trial_npz(
                sid=sid,
                tid=tid,
                montage_key=montage,
                ref_mode=ref_mode,
                align_mode=align_mode,
                causal_norm_mode=causal_norm_mode,
                warmup_sec=float(warmup_sec),
                chunk_ms=float(chunk_ms),
                audio_layout=meta["audio_layout"],
                audio_manifest=audio_manifest,
                repo_id=repo_id,
                cache_dir=cdir,
                rebuild_cache=rebuild_cache,
                include_audio=include_audio,
            )
            if res["n_windows"] == 0:
                continue
            bads = res["detected_bads"]
            if bad_ch_policy == "exclude_trial" and len(bads) >= max_bad_channels:
                n_excluded_bad_trials += 1
                continue

            eeg_w = res["eeg_w"]

            n_win = int(res["n_windows"])
            all_eeg.append(eeg_w)
            if include_audio:
                for k in range(N_SPEAKERS):
                    all_audio[k].append(res["aud_w"][k])
            all_att_idxs.append(np.full(n_win, att_spk - 1, dtype=np.int64))
            all_trial_ids.append(np.full(n_win, tid_ctr, dtype=np.int64))
            trial_bad_masks.append(res["bad_mask"])
            trial_meta.append({
                "trial_id": tid_ctr,
                "att_idx": att_spk - 1,
                "subject": s_int,
                "tid": tid,
                "detected_bads": list(bads),
            })
            tid_ctr += 1
        logger.info("Loaded %s [causal_mode_b:%s] (%d trials cumulative)", sid, montage, tid_ctr)

    dataset = {
        "eeg": np.concatenate(all_eeg, axis=0),
        "video": None,
        "gaze": None,
        "imu": None,
        "audio": [np.concatenate(all_audio[k], axis=0) for k in range(N_SPEAKERS)] if include_audio else [],
        "att_idxs": np.concatenate(all_att_idxs, axis=0),
        "trial_ids": np.concatenate(all_trial_ids, axis=0),
        "trial_meta_ids": np.array([m["trial_id"] for m in trial_meta], dtype=np.int64),
        "trial_meta_att_idx": np.array([m["att_idx"] for m in trial_meta], dtype=np.int64),
        "trial_meta_subject": np.array([m["subject"] for m in trial_meta], dtype=np.int64),
        "trial_meta_tid": np.array([m["tid"] for m in trial_meta], dtype=object),
        "trial_meta_bad_channels": [m["detected_bads"] for m in trial_meta],
        "bad_channels_mask": (
            np.stack(trial_bad_masks, axis=0)
            if trial_bad_masks
            else np.zeros((0, len(selected_channels)), dtype=np.int64)
        ),
        "bad_ch_policy": bad_ch_policy,
        "n_excluded_bad_trials": int(n_excluded_bad_trials),
        "cache_version": CAUSAL_CACHE_VERSION,
        "dsp_mode": "causal_mode_b",
        "causal_norm_mode": causal_norm_mode,
        "causal_warmup_sec": float(warmup_sec),
        "causal_chunk_ms": float(chunk_ms),
        "align_mode": align_mode,
        "selected_channels": selected_channels,
        "montage": montage,
    }
    dist = dict(sorted(Counter(dataset["trial_meta_att_idx"].tolist()).items()))
    logger.info(
        "Built causal Mode B dataset (%s, %s, %s): %d trials, %d windows, att_dist=%s",
        montage,
        align_mode,
        causal_norm_mode,
        len(trial_meta),
        len(dataset["att_idxs"]),
        dist,
    )
    return dataset
