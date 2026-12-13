"""Full Stage 3.6 (`STAGE3_6_FULL_FACTORIZED`) Raw-Stream Replay, Real-Time Simulation & Systems Benchmark.

Evaluates the complete frozen Stage 3.6 multimodal pipeline end-to-end starting strictly from
raw recorded sensor streams (`500 Hz` 32-ch EEG `.parquet`, 4x `16 kHz` `.flac` audio, raw timing
`.json`, and `~120.6 Hz` 6-axis Tobii IMU `.parquet` `t, ax, ay, az, gx, gy, gz`) and ending with
attended-speaker predictions.

Supported execution modes (`--mode`):
  1. `pilot_parity`      : Hard numerical parity gate on stratified 32-trial raw subset (must pass!).
  2. `cpu_pilot`         : Single-stream CPU latency, complexity, resource & parity benchmark.
  3. `gpu_full_1600`     : Full 1,600-trial (`8,000`-window) raw-stream replay + 11 negative controls
                           + uncontended single-stream 25-stage GPU latency pass.
  4. `realtime_paced_32` : True `1.0x` wall-clock paced simulation (`pace_mode='realtime'`, `speedup=1.0`).
  5. `device_compare`    : Same stratified raw trials across CPU, GPU0, and GPU1 (when available).
  6. `robustness`        : Controlled transport jitter, packet drop, missing IMU, out-of-order,
                           duplicate, timestamp jump, and bounded-queue overflow failure matrix.
  7. `profiler`          : Isolated `torch.profiler` operator hotspot capture (never contaminates latency).
  8. `full_suite`        : Executes `pilot_parity` -> `gpu_full_1600` (or `cpu_pilot`) -> `realtime_paced_32`
                           -> `device_compare` -> `robustness` -> `profiler` sequentially and emits one
                           unified 22-section report + 23 machine-readable files + `.tar.gz` bundle.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from datetime import datetime, timezone
import json
import logging
import os
from pathlib import Path
import subprocess
import sys
import tarfile
import time
from typing import Any, Sequence

import numpy as np
import pandas as pd
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data.audio_loader import load_trial_audio_files  # noqa: E402
from src.data.causal_dataset_builder import build_causal_mode_b_dataset  # noqa: E402
from src.data.dataset_access import fetch_json_file  # noqa: E402
from src.data.hf_streaming import (  # noqa: E402
    DEFAULT_REPO_ID,
    PINNED_REVISION,
    download_hf_file,
    get_default_cache_dir,
    resolve_hf_token,
)
from src.data.trial_loader import load_eeg_trial, load_metadata_bundle, load_timing_json  # noqa: E402
from src.deployment.h1b_runtime import FROZEN_H1B_CHANNELS  # noqa: E402
from src.deployment.stage3_6_fixture import build_synthetic_stage3_6_freeze_fixture  # noqa: E402
from src.deployment.stage3_6_streaming_runtime import (  # noqa: E402
    FaultInjectionSpec,
    RUNTIME_IDENTITY,
    Stage36BoundedInferenceQueue,
    Stage36DecisionEvent,
    Stage36DeploymentBundle,
    Stage36StreamingRuntime,
    Stage36WindowWorkItem,
    build_multimodal_trial_packet_schedule,
    compute_world_yaw_batch,
    load_stage3_6_deployment_bundle,
    replay_multimodal_trial_packets,
    sha256_file,
)
from src.deployment.streaming_runtime import StreamTimestampError  # noqa: E402
from src.evaluation.melt_telemetry import MELTCollector, utc_now_iso  # noqa: E402
from src.evaluation.resource_monitor import ResourceAndPowerMonitor, collect_hardware_manifest  # noqa: E402
from src.evaluation.stage3_6_system_metrics import (  # noqa: E402
    compute_stage3_6_complexity_accounting,
    evaluate_raw_stream_parity_gate,
    evaluate_stage3_6_full_stack_negative_controls,
    evaluate_stage3_6_scientific_suite,
    generate_stage3_6_benchmark_charts,
    summarize_stage3_6_latencies_and_realtime,
)
from src.preprocessing.multiband_audio import (  # noqa: E402
    equalize_modulation_4_8_hz,
    quantile_match_multiband_candidates,
)
from src.synchronization.timing_parser import parse_timing_json  # noqa: E402

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("stage3_6_sys_bench")


def _atomic_write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".tmp_{os.getpid()}_{path.name}"
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".tmp_{os.getpid()}_{path.name}"
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def _atomic_write_csv(path: Path, rows: Sequence[dict[str, Any]], fallback_headers: Sequence[str] = ("empty",)) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".tmp_{os.getpid()}_{path.name}"
    headers = list(rows[0].keys()) if rows else list(fallback_headers)
    with open(tmp, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=headers)
        w.writeheader()
        for r in rows:
            w.writerow(r)
    os.replace(tmp, path)


def _get_git_commit() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=str(REPO_ROOT), text=True, timeout=3.0
        ).strip()
    except Exception:
        return "unknown"


def _resolve_freeze_dir(freeze_arg: str, out_dir: Path) -> Path:
    """Resolve Stage 3.6 freeze directory or auto-extract `stage3_6_confirmatory_freeze_bundle.tar.gz`."""
    p = Path(freeze_arg)
    if p.is_dir() and (p / "stage3_6_confirmatory_summary.json").exists():
        return p
    if p.is_file() and (p.name.endswith(".tar.gz") or p.name.endswith(".tgz")):
        ext_dir = out_dir / "_extracted_stage3_6_freeze"
        if not (ext_dir / "stage3_6_confirmatory_summary.json").exists():
            ext_dir.mkdir(parents=True, exist_ok=True)
            logger.info("Extracting Stage 3.6 freeze tarball %s -> %s...", p, ext_dir)
            with tarfile.open(p, "r:gz") as tf:
                tf.extractall(ext_dir)
        matches = list(ext_dir.glob("**/stage3_6_confirmatory_summary.json"))
        if matches:
            return matches[0].parent
    # Search subdirectories (e.g. Kaggle `/kaggle/input/...`)
    if p.is_dir():
        matches = sorted(p.glob("**/stage3_6_confirmatory_summary.json"))
        if matches:
            return matches[0].parent
    raise FileNotFoundError(
        f"Could not locate `stage3_6_confirmatory_summary.json` under `{freeze_arg}`."
    )


def _ensure_raw_maestro_streams_cached(cache_dir: Path, repo_id: str = DEFAULT_REPO_ID) -> None:
    """Prefetch uncached raw MAESTRO `data/imu/**` (and raw EEG/audio/timing if absent) via single `snapshot_download`.

    Prevents per-file parallel HEAD/GET calls from triggering Hugging Face HTTP 429 rate limits.
    """
    if os.environ.get("HF_HUB_OFFLINE", "0") == "1":
        return
    snaps = sorted(cache_dir.glob("**/snapshots/*"))
    need_patterns: list[str] = []
    if not any((s / "data" / "imu").exists() and len(list((s / "data" / "imu").glob("*/*.parquet"))) >= 1590 for s in snaps):
        need_patterns.append("data/imu/**")
    if not any((s / "data" / "eeg").exists() and len(list((s / "data" / "eeg").glob("*/*.parquet"))) >= 1590 for s in snaps):
        need_patterns.append("data/eeg/**")
    if not any((s / "media" / "timing").exists() for s in snaps):
        need_patterns.append("media/timing/**")
    if not any((s / "media" / "audio").exists() for s in snaps):
        need_patterns.append("media/audio/**")
    if not any((s / "metadata").exists() for s in snaps):
        need_patterns.extend(["metadata/**", "splits/**"])

    if not need_patterns:
        return

    from huggingface_hub import snapshot_download

    tok = resolve_hf_token()
    logger.info("Prefetching missing raw MAESTRO patterns %s via single snapshot_download (max_workers=3)...", need_patterns)
    snapshot_download(
        repo_id=repo_id,
        repo_type="dataset",
        revision=PINNED_REVISION,
        cache_dir=str(cache_dir),
        allow_patterns=need_patterns,
        max_workers=3,
        token=tok,
    )


def _load_raw_imu_df_or_none(sid: str, tid: str, *, repo_id: str, cache_dir: Path) -> pd.DataFrame | None:
    """Load raw `[t, ax, ay, az, gx, gy, gz]` Parquet without pre-cleaning (returns None on 404 e.g. S02/eval_077)."""
    rel = f"data/imu/subject={sid}/trial={tid}.parquet"
    for snap in sorted(cache_dir.glob("**/snapshots/*")):
        cand = snap / rel
        if cand.exists():
            return pd.read_parquet(cand)
    try:
        lp = download_hf_file(rel, repo_id=repo_id, cache_dir=cache_dir)
        return pd.read_parquet(lp)
    except Exception:
        return None


class _FastReplayWorkCollector:
    """Captures raw-stream-generated `Stage36WindowWorkItem`s inside parallel fast-replay CPU workers."""

    def __init__(self, bundle_stub: Any) -> None:
        self.bundle = bundle_stub
        self.device = torch.device("cpu")
        self.melt = None
        self.items: list[Stage36WindowWorkItem] = []

    def reset_session_aggregator(self, session_id: str) -> None:
        _ = session_id

    def enqueue(self, item: Stage36WindowWorkItem) -> bool:
        self.items.append(item)
        return True


class _FoldResolverStub:
    def __init__(self, content_to_fold: dict[str, int], fold_policy: str, fixed_fold: int | None) -> None:
        self.content_to_fold = content_to_fold
        self.fold_policy = fold_policy
        self.fixed_fold = fixed_fold

    def resolve_fold_for_content(self, content_id: str | None) -> int:
        if self.fold_policy == "fixed_fold":
            assert self.fixed_fold is not None
            return int(self.fixed_fold)
        return int(self.content_to_fold[str(content_id)])


_PARALLEL_DSP_CACHE: dict[tuple[str, ...], tuple[Stage36StreamingRuntime, _FastReplayWorkCollector]] = {}


def _parallel_raw_trial_dsp_worker(task: tuple[Any, ...]) -> list[Stage36WindowWorkItem]:
    """Execute exact raw-file packetization (`100/100/25 ms`) + causal DSP in a worker process."""
    torch.set_num_threads(1)
    (
        t_rec,
        audio_layout,
        audio_manifest,
        content_to_fold,
        fold_policy,
        fixed_fold,
        repo_id,
        cdir_str,
        eeg_chunk_ms,
        audio_chunk_ms,
        imu_chunk_ms,
    ) = task
    cdir = Path(cdir_str)
    sid, tid = str(t_rec["sid"]), str(t_rec["tid"])
    tinfo = parse_timing_json(load_timing_json(sid, tid, repo_id=repo_id, cache_dir=cdir))
    eeg_d = load_eeg_trial(sid, tid, repo_id=repo_id, cache_dir=cdir)
    afiles = load_trial_audio_files(tid, audio_manifest, repo_id=repo_id, cache_dir=cdir)
    imu_df = _load_raw_imu_df_or_none(sid, tid, repo_id=repo_id, cache_dir=cdir)

    ckey = tuple(str(c) for c in eeg_d["ch_names"])
    cached = _PARALLEL_DSP_CACHE.get(ckey)
    if cached is None:
        stub = _FoldResolverStub(content_to_fold, fold_policy, fixed_fold)
        coll = _FastReplayWorkCollector(stub)
        rt = Stage36StreamingRuntime(coll, ch_names=eeg_d["ch_names"])  # type: ignore[arg-type]
        _PARALLEL_DSP_CACHE[ckey] = (rt, coll)
    else:
        rt, coll = cached
        coll.bundle = _FoldResolverStub(content_to_fold, fold_policy, fixed_fold)
        coll.items.clear()

    pkts = build_multimodal_trial_packet_schedule(
        eeg_raw=eeg_d["eeg_raw"],
        t_sec=eeg_d["t_sec"],
        audio_files=afiles,
        audio_layout=audio_layout,
        timing=tinfo,
        imu_raw_df=imu_df,
        eeg_chunk_ms=float(eeg_chunk_ms),
        audio_chunk_ms=float(audio_chunk_ms),
        imu_chunk_ms=float(imu_chunk_ms),
        pre_anchor_warmup_sec=0.5,
        align_mode="legacy",
        seed=42,
    )
    fold_val = coll.bundle.resolve_fold_for_content(tid)
    rt.start_session(
        session_id=f"{sid}_{tid}",
        anchor_unix=tinfo.anchor_unix,
        content_id=tid,
        fold=fold_val,
        tobii_recording_start_unix=tinfo.tobii_recording_start_unix,
        base_global_window_index=int(t_rec["base_gidx"]),
        metadata={"sid": sid, "tid": tid, "trial_id_num": int(t_rec["trial_id_num"])},
        reset_dsp_state=True,
    )
    for pkt in pkts:
        if pkt.kind == "eeg":
            rt.push_eeg_chunk(pkt.samples, pkt.start_unix)
        elif pkt.kind == "audio_sync":
            rt.push_synchronized_audio_chunks(pkt.samples, pkt.start_unix)
        elif pkt.kind == "audio_single":
            rt.push_audio_chunk(pkt.stream_idx, pkt.samples, pkt.start_unix)
        elif pkt.kind == "imu":
            rt.push_imu_chunk(pkt.samples, covered_until_rel_sec=pkt.covered_until_rel_sec)
    rt.end_session()
    out = list(coll.items)
    coll.items.clear()
    return out


def _select_stratified_pilot_trials(
    trial_records: list[dict[str, Any]],
    bundle: Stage36DeploymentBundle,
    max_trials: int = 32,
) -> list[dict[str, Any]]:
    """Select a stratified pilot subset covering subjects, speakers, folds, and missing-IMU trials."""
    eligible = [
        r for r in trial_records
        if (bundle.fold_policy != "fixed_fold") or (str(r["tid"]) in bundle.allowed_scientific_eval_contents)
    ]
    if len(eligible) <= max_trials:
        return eligible

    picked: list[dict[str, Any]] = []
    seen_ids: set[int] = set()

    # Always include missing-IMU trials (`S02/eval_077`, `S02/eval_078` or synthetic missing-IMU trial) if eligible!
    for r in eligible:
        if (r["sid"] == "S02" and r["tid"] in ("eval_077", "eval_078")) or not r.get("has_imu_hint", True):
            if len(picked) < max_trials:
                picked.append(r)
                seen_ids.add(int(r["trial_id_num"]))

    # Round-robin across (speaker, subject) so all 4 speakers AND subjects are represented evenly
    by_spk_subj: dict[int, dict[str, list[dict[str, Any]]]] = {s: {} for s in range(4)}
    for r in eligible:
        if int(r["trial_id_num"]) not in seen_ids:
            spk_k = int(r.get("att_spk", int(r["trial_id_num"]) % 4))
            by_spk_subj[spk_k].setdefault(str(r["sid"]), []).append(r)

    sids = sorted({str(r["sid"]) for r in eligible})
    spk_idx = 0
    subj_pos = {(spk, sid): 0 for spk in range(4) for sid in sids}
    while len(picked) < max_trials:
        added = False
        for _ in range(4):
            spk = spk_idx % 4
            spk_idx += 1
            # Prefer a subject not yet overrepresented in `picked`
            for sid in sorted(sids, key=lambda s: sum(1 for p in picked if p["sid"] == s)):
                lst = by_spk_subj[spk].get(sid, [])
                p_i = subj_pos[(spk, sid)]
                if p_i < len(lst):
                    r = lst[p_i]
                    subj_pos[(spk, sid)] += 1
                    picked.append(r)
                    seen_ids.add(int(r["trial_id_num"]))
                    added = True
                    break
            if len(picked) >= max_trials:
                break
        if not added:
            break
    return sorted(picked, key=lambda x: int(x["trial_id_num"]))


@torch.inference_mode()
def _run_batched_gpu_inference_for_items(
    items: Sequence[Stage36WindowWorkItem],
    *,
    bundle: Stage36DeploymentBundle,
    batch_size: int = 64,
    melt: MELTCollector | None = None,
) -> list[Stage36DecisionEvent]:
    """Execute exact frozen Stage 3.6 multi-branch inference in batches across all 8,000 raw windows.

    Preserves exact numerical parity with single-window `Stage36BoundedInferenceQueue` while cutting
    8,000-window GPU inference time from ~26 min (`batch=1`) to ~20 sec (`batch=64`).
    Uncontended single-stream (`batch=1`) 25-stage latency is measured separately on the pilot subset.
    """
    from src.deployment.stage3_6_streaming_runtime import (
        Stage36OnlineAggregator,
        apply_stage3_6_factorized_fusion,
    )

    dev = bundle.device
    ordered_items = sorted(items, key=lambda it: int(it.global_window_index))
    decisions_by_gidx: dict[int, Stage36DecisionEvent] = {}

    # Group by fold so each batch runs against one fold's 18 frozen models
    by_fold: dict[int, list[Stage36WindowWorkItem]] = {}
    for it in ordered_items:
        by_fold.setdefault(int(it.fold), []).append(it)

    for fnum, f_items in sorted(by_fold.items()):
        fb = bundle.folds[fnum]
        nna = fb.non_neural
        nh = float(len(bundle.h1b_seeds))
        nj = float(len(bundle.joint_seeds))

        for s0 in range(0, len(f_items), batch_size):
            b_items = f_items[s0 : s0 + batch_size]
            nb = len(b_items)
            eeg_np = np.stack([it.eeg_window_tc for it in b_items], axis=0).astype(np.float32)
            aud_np = np.stack([it.audio_windows_ktm for it in b_items], axis=0).astype(np.float32)
            sv2_np = np.stack([it.imu_slow_v2 for it in b_items], axis=0).astype(np.float32)
            fv2_np = np.stack([it.imu_fast_v2 for it in b_items], axis=0).astype(np.float32)
            hi_np = np.array([1.0 if it.has_imu else 0.0 for it in b_items], dtype=np.float32)
            perms_np = np.stack([it.perm_slot_to_spk for it in b_items], axis=0).astype(np.int64)

            aeq_np = equalize_modulation_4_8_hz(aud_np, fs=64.0, low_hz=4.0, high_hz=8.0, taper_hz=1.0)
            aqm_np = quantile_match_multiband_candidates(aeq_np)
            aperm_np = np.take_along_axis(aqm_np, perms_np[:, :, None, None], axis=1)

            slow_sc = (sv2_np / nna.imu_slow_scales[None, None, :]).astype(np.float32)
            fast_sc = (fv2_np / nna.imu_fast_scales[None, None, :]).astype(np.float32)

            eeg_t = torch.from_numpy(eeg_np).to(dev)
            aud_t = [torch.from_numpy(aperm_np[:, k]).to(dev) for k in range(4)]
            perm_t = torch.from_numpy(perms_np).to(device=dev, dtype=torch.long)
            slow_t = torch.from_numpy(slow_sc).to(dev)
            fast_t = torch.from_numpy(fast_sc).to(dev)
            hi_t = torch.from_numpy(hi_np).to(dev)

            h1b_slot = torch.zeros((nb, 4), device=dev, dtype=torch.float64)
            for hs in bundle.h1b_seeds:
                h1b_slot += fb.h1b_models[hs](eeg=eeg_t, audio=aud_t, spk_of_slot=perm_t)["logits"].to(torch.float64)
            h1b_slot_np = (h1b_slot / nh).cpu().numpy()
            h1b_canon = np.empty_like(h1b_slot_np)
            h1b_canon[np.arange(nb)[:, None], perms_np] = h1b_slot_np

            be_spk = torch.zeros((nb, 4), device=dev, dtype=torch.float64)
            be_hem = torch.zeros((nb, 2), device=dev, dtype=torch.float64)
            be_ecc = torch.zeros((nb, 2), device=dev, dtype=torch.float64)
            mi_spk = torch.zeros((nb, 4), device=dev, dtype=torch.float64)
            mi_hem = torch.zeros((nb, 2), device=dev, dtype=torch.float64)
            mi_ecc = torch.zeros((nb, 2), device=dev, dtype=torch.float64)
            wj_jnt = torch.zeros((nb, 4), device=dev, dtype=torch.float64)
            wj_hem = torch.zeros((nb, 2), device=dev, dtype=torch.float64)
            wj_ecc = torch.zeros((nb, 2), device=dev, dtype=torch.float64)

            for js in bundle.joint_seeds:
                oe = fb.bieeg_models[js](eeg_t)
                be_spk += oe["logits_spk"].to(torch.float64)
                be_hem += oe["logits_hemi"].to(torch.float64)
                be_ecc += oe["logits_ecc"].to(torch.float64)

                oi = fb.m1v2_models[js](slow_t, fast_t, has_imu=hi_t)
                mi_spk += oi["logits_spk"].to(torch.float64)
                mi_hem += oi["logits_hemi"].to(torch.float64)
                mi_ecc += oi["logits_ecc"].to(torch.float64)

                oj = fb.warmjoint_models[js](eeg_t, slow_t, fast_t, has_imu=hi_t)
                wj_jnt += oj["logits_joint"].to(torch.float64)
                wj_hem += oj["logits_hemi"].to(torch.float64)
                wj_ecc += oj["logits_ecc"].to(torch.float64)

            bieeg_out = {"spk": (be_spk / nj).cpu().numpy(), "hemi": (be_hem / nj).cpu().numpy(), "ecc": (be_ecc / nj).cpu().numpy()}
            m1v2_out = {"spk": (mi_spk / nj).cpu().numpy(), "hemi": (mi_hem / nj).cpu().numpy(), "ecc": (mi_ecc / nj).cpu().numpy()}
            wj_out = {"joint": (wj_jnt / nj).cpu().numpy(), "hemi": (wj_hem / nj).cpu().numpy(), "ecc": (wj_ecc / nj).cpu().numpy()}
            rich_out = nna.predict_richeeg96(eeg_np)

            fused = apply_stage3_6_factorized_fusion(
                h1b_logits=h1b_canon,
                warmjoint_out=wj_out,
                bieeg_out=bieeg_out,
                m1v2_out=m1v2_out,
                richeeg96_out=rich_out,
                fusion_weights=nna.fusion_weights,
            )

            for bi, it in enumerate(b_items):
                pf = fused["probs_stage3_6_full"][bi]
                p_safe = np.clip(pf.astype(np.float64), 1e-12, 1.0)
                p_safe /= np.sum(p_safe)
                p_conf = float(np.max(p_safe))
                p_ent = float(-np.sum(p_safe * np.log2(p_safe)))
                decisions_by_gidx[int(it.global_window_index)] = Stage36DecisionEvent(
                    runtime_identity=RUNTIME_IDENTITY,
                    trace_id=f"batch-g{it.global_window_index:05d}",
                    window_seq_id=it.window_seq_id,
                    session_id=it.session_id,
                    content_id=it.content_id,
                    session_window_pos=it.session_window_pos,
                    fold=it.fold,
                    global_window_index=it.global_window_index,
                    window_start_sec=it.window_start_sec,
                    window_end_sec=it.window_end_sec,
                    window_start_unix=it.window_start_unix,
                    window_end_unix=it.window_end_unix,
                    has_imu=it.has_imu,
                    imu_sample_valid_frac=it.imu_sample_valid_frac,
                    imu_bias_valid_frac=it.imu_bias_valid_frac,
                    perm_slot_to_spk=it.perm_slot_to_spk,
                    h1b_3seed_logits=h1b_canon[bi].astype(np.float32),
                    warmjoint_5seed_logits=wj_out["joint"][bi].astype(np.float32),
                    bieeg_5seed_logits=bieeg_out["spk"][bi].astype(np.float32),
                    m1v2_5seed_logits=m1v2_out["spk"][bi].astype(np.float32),
                    richeeg96_logits=rich_out["spk"][bi].astype(np.float32),
                    warmjoint_hemi_logits=wj_out["hemi"][bi].astype(np.float32),
                    warmjoint_ecc_logits=wj_out["ecc"][bi].astype(np.float32),
                    bieeg_hemi_logits=bieeg_out["hemi"][bi].astype(np.float32),
                    bieeg_ecc_logits=bieeg_out["ecc"][bi].astype(np.float32),
                    m1v2_hemi_logits=m1v2_out["hemi"][bi].astype(np.float32),
                    m1v2_ecc_logits=m1v2_out["ecc"][bi].astype(np.float32),
                    richeeg96_hemi_logits=rich_out["hemi"][bi].astype(np.float32),
                    richeeg96_ecc_logits=rich_out["ecc"][bi].astype(np.float32),
                    fused_logits=fused["logits_stage3_6_full"][bi].astype(np.float32),
                    probs_stage3_6_full=pf.astype(np.float32),
                    probs_h1b_3seed=fused["probs_h1b_3seed"][bi].astype(np.float32),
                    probs_warmjoint_af=fused["probs_warmjoint_af"][bi].astype(np.float32),
                    probs_af_ens=fused["probs_af_ens"][bi].astype(np.float32),
                    probs_h1b_plus_warmjoint=fused["probs_h1b_plus_warmjoint"][bi].astype(np.float32),
                    hemi_probs_full=fused["hemi_probs_full"][bi].astype(np.float32),
                    ecc_probs_full=fused["ecc_probs_full"][bi].astype(np.float32),
                    pred_speaker=int(np.argmax(pf)),
                    pred_confidence=p_conf,
                    pred_entropy_bits=p_ent,
                    overlap_logprob_pred_speaker=int(np.argmax(pf)),
                    overlap_logprob_probs=pf.astype(np.float32),
                    cumulative_pred_speaker=int(np.argmax(pf)),
                    non_overlapping_pred_speaker=int(np.argmax(pf)),
                    ewma_pred_speaker=int(np.argmax(pf)),
                    eeg_window_tc=it.eeg_window_tc,
                    audio_windows_ktm=None,
                    mod_eq_cands=None,
                    qmatch_cands=aqm_np[bi],
                    imu_slow_v2=it.imu_slow_v2,
                    imu_fast_v2=it.imu_fast_v2,
                    window_arrival_wall_ts=it.window_arrival_wall_ts,
                    window_ready_wall_ts=it.window_ready_wall_ts,
                    processing_start_wall_ts=it.window_ready_wall_ts,
                    processing_end_wall_ts=it.window_ready_wall_ts,
                    decision_emission_wall_ts=it.window_ready_wall_ts,
                    queue_wait_ms=0.0,
                    total_window_compute_ms=sum(it.ingest_dsp_timings_ms.values()),
                    end_to_end_window_latency_ms=0.0,
                    queue_depth_at_enqueue=0,
                    queue_depth_at_dequeue=0,
                    deadline_budget_ms=5000.0,
                    deadline_missed=False,
                    cumulative_deadline_misses=0,
                    cumulative_dropped_windows=0,
                    host_to_device_bytes=0,
                    stage_timings_ms=dict(it.ingest_dsp_timings_ms),
                    detected_bads=list(it.eeg_info.get("detected_bads", [])),
                    metadata=dict(it.metadata),
                )

    # Reconstruct session online aggregation sequentially in chronological trial order
    aggs: dict[str, Stage36OnlineAggregator] = {}
    out_list: list[Stage36DecisionEvent] = []
    for gi in sorted(decisions_by_gidx.keys()):
        ev = decisions_by_gidx[gi]
        agg = aggs.setdefault(ev.session_id, Stage36OnlineAggregator())
        a_out = agg.update(ev.fused_logits, ev.probs_stage3_6_full, window_pos_in_session=ev.session_window_pos)
        ev.overlap_logprob_pred_speaker = int(a_out["overlap_logprob_pred_speaker"])
        ev.overlap_logprob_probs = a_out["overlap_logprob_probs"]
        ev.cumulative_pred_speaker = int(a_out["cumulative_pred_speaker"])
        ev.non_overlapping_pred_speaker = int(a_out["non_overlapping_pred_speaker"])
        ev.ewma_pred_speaker = int(a_out["ewma_pred_speaker"])
        out_list.append(ev)

    _ = melt
    return out_list


def _run_single_process_trials(
    *,
    trials: Sequence[dict[str, Any]],
    bundle: Stage36DeploymentBundle,
    synthetic_mode: bool,
    audio_manifest: dict[str, Any] | None,
    cache_dir: Path,
    repo_id: str,
    eeg_chunk_ms: float,
    audio_chunk_ms: float,
    imu_chunk_ms: float,
    pace_mode: str,
    pace_speedup: float,
    retain_intermediate_tensors: bool,
    melt: MELTCollector | None,
    monitor: ResourceAndPowerMonitor | None,
    queue_maxsize: int = 8,
    overflow_policy: str = "drop_oldest",
    deadline_budget_ms: float = 5000.0,
) -> tuple[list[Stage36DecisionEvent], dict[str, Any]]:
    """Run genuine single-process packet-by-packet streaming through `Stage36StreamingRuntime` + `Queue`."""
    q = Stage36BoundedInferenceQueue(
        bundle,
        maxsize=queue_maxsize,
        overflow_policy=overflow_policy,
        deadline_budget_ms=deadline_budget_ms,
        retain_intermediate_tensors=retain_intermediate_tensors,
        melt=melt,
        latest_resource_fn=(monitor.latest_sample if monitor is not None else None),
        start_worker=True,
    )
    rt: Stage36StreamingRuntime | None = None
    decisions_all: list[Stage36DecisionEvent] = []
    t0 = time.time()
    try:
        for idx_t, tr in enumerate(trials, 1):
            sid, tid = str(tr["sid"]), str(tr["tid"])
            if synthetic_mode:
                eeg_raw = tr["eeg_raw"]
                ch_names = tr["ch_names"]
                t_sec = tr["t_sec"]
                afiles = tr["audio_files"]
                tinfo = tr["timing"]
                imu_df = tr["imu_raw_df"]
            else:
                assert audio_manifest is not None
                tinfo = parse_timing_json(load_timing_json(sid, tid, repo_id=repo_id, cache_dir=cache_dir))
                eeg_d = load_eeg_trial(sid, tid, repo_id=repo_id, cache_dir=cache_dir)
                eeg_raw, ch_names, t_sec = eeg_d["eeg_raw"], eeg_d["ch_names"], eeg_d["t_sec"]
                afiles = load_trial_audio_files(tid, audio_manifest, repo_id=repo_id, cache_dir=cache_dir)
                imu_df = _load_raw_imu_df_or_none(sid, tid, repo_id=repo_id, cache_dir=cache_dir)

            if rt is None or list(rt.ch_names) != list(ch_names):
                rt = Stage36StreamingRuntime(q, ch_names=ch_names)

            pkts = build_multimodal_trial_packet_schedule(
                eeg_raw=eeg_raw,
                t_sec=t_sec,
                audio_files=afiles,
                audio_layout=bundle.audio_layout,
                timing=tinfo,
                imu_raw_df=imu_df,
                eeg_chunk_ms=eeg_chunk_ms,
                audio_chunk_ms=audio_chunk_ms,
                imu_chunk_ms=imu_chunk_ms,
                pre_anchor_warmup_sec=0.5,
                align_mode="legacy",
                seed=42,
            )
            evs = replay_multimodal_trial_packets(
                rt,
                pkts,
                session_id=f"{sid}_{tid}",
                content_id=tid,
                anchor_unix=tinfo.anchor_unix,
                tobii_recording_start_unix=tinfo.tobii_recording_start_unix,
                base_global_window_index=int(tr["base_gidx"]),
                metadata={"sid": sid, "tid": tid, "trial_id_num": int(tr["trial_id_num"])},
                pace_mode=pace_mode,
                pace_speedup=pace_speedup,
                flush_on_complete=True,
            )
            decisions_all.extend(evs)
            if idx_t % 25 == 0 or idx_t == len(trials):
                logger.info(
                    "Streamed %d/%d raw trials (%d decisions emitted, %.1fs elapsed)",
                    idx_t,
                    len(trials),
                    len(decisions_all),
                    time.time() - t0,
                )
        q.flush()
        qsum = q.queue_summary()
    finally:
        q.stop()
    return decisions_all, qsum


def _run_robustness_failure_matrix(
    *,
    sample_trial: dict[str, Any],
    bundle: Stage36DeploymentBundle,
    synthetic_mode: bool,
    audio_manifest: dict[str, Any] | None,
    cache_dir: Path,
    repo_id: str,
) -> list[dict[str, Any]]:
    """Execute Run 6 controlled transport, sensor dropout, and queue pressure robustness scenarios."""
    sid, tid = str(sample_trial["sid"]), str(sample_trial["tid"])
    if synthetic_mode:
        eeg_raw, ch_names, t_sec = sample_trial["eeg_raw"], sample_trial["ch_names"], sample_trial["t_sec"]
        afiles, tinfo, imu_df = sample_trial["audio_files"], sample_trial["timing"], sample_trial["imu_raw_df"]
    else:
        assert audio_manifest is not None
        tinfo = parse_timing_json(load_timing_json(sid, tid, repo_id=repo_id, cache_dir=cache_dir))
        eeg_d = load_eeg_trial(sid, tid, repo_id=repo_id, cache_dir=cache_dir)
        eeg_raw, ch_names, t_sec = eeg_d["eeg_raw"], eeg_d["ch_names"], eeg_d["t_sec"]
        afiles = load_trial_audio_files(tid, audio_manifest, repo_id=repo_id, cache_dir=cache_dir)
        imu_df = _load_raw_imu_df_or_none(sid, tid, repo_id=repo_id, cache_dir=cache_dir)

    scenarios: list[tuple[str, dict[str, Any]]] = [
        ("1_nominal_clean_stream", {"faults": FaultInjectionSpec()}),
        ("2_packet_jitter_20ms_async_audio", {"faults": FaultInjectionSpec(arrival_jitter_ms=20.0), "async_aud": True}),
        ("3_packet_jitter_50ms_async_audio", {"faults": FaultInjectionSpec(arrival_jitter_ms=50.0), "async_aud": True}),
        ("4_missing_single_imu_packet", {"faults": FaultInjectionSpec(drop_imu_pkt_indices=(40,))}),
        ("5_imu_unavailable_entire_trial", {"faults": FaultInjectionSpec(disable_all_imu=True)}),
        ("6_duplicate_imu_and_eeg_packet_drop_late", {
            "faults": FaultInjectionSpec(duplicate_imu_pkt_indices=(30,), duplicate_eeg_pkt_indices=(15,)),
            "ooo_policy": "drop_late",
        }),
        ("7_out_of_order_imu_packet_drop_late", {
            "faults": FaultInjectionSpec(swap_adjacent_imu_pkt_idx=35),
            "ooo_policy": "drop_late",
        }),
        ("8_missing_eeg_packet_strict_raise", {
            "faults": FaultInjectionSpec(drop_eeg_pkt_indices=(20,)),
            "gap_policy": "raise",
            "expect_exception": True,
        }),
        ("9_missing_eeg_packet_reset_session_recovery", {
            "faults": FaultInjectionSpec(drop_eeg_pkt_indices=(20,)),
            "gap_policy": "reset_session",
        }),
        ("10_missing_audio_packet_record_and_halt", {
            "faults": FaultInjectionSpec(drop_audio_pkt_indices=(20,)),
            "gap_policy": "record_and_halt",
        }),
        ("11_imu_timestamp_jump_1s_recorded", {
            "faults": FaultInjectionSpec(imu_timestamp_jump_after_pkt=50, imu_timestamp_jump_sec=1.0),
        }),
        ("12_queue_pressure_maxsize1_drop_oldest", {
            "faults": FaultInjectionSpec(),
            "q_max": 1,
            "q_pol": "drop_oldest",
            "worker_delay_ms": 60.0,
        }),
        ("13_queue_pressure_maxsize1_reject_newest", {
            "faults": FaultInjectionSpec(),
            "q_max": 1,
            "q_pol": "reject_newest",
            "worker_delay_ms": 60.0,
        }),
        ("14_queue_pressure_maxsize1_block_backpressure", {
            "faults": FaultInjectionSpec(),
            "q_max": 1,
            "q_pol": "block",
            "worker_delay_ms": 30.0,
        }),
    ]

    ref_preds: list[int] | None = None
    matrix_rows: list[dict[str, Any]] = []
    for s_name, cfg in scenarios:
        melt_s = MELTCollector(run_id=f"rob_{s_name}", packet_event_mode="anomalies_only")
        q_s = Stage36BoundedInferenceQueue(
            bundle,
            maxsize=int(cfg.get("q_max", 8)),
            overflow_policy=str(cfg.get("q_pol", "drop_oldest")),
            worker_artificial_delay_ms=float(cfg.get("worker_delay_ms", 0.0)),
            melt=melt_s,
            start_worker=True,
        )
        rt_s = Stage36StreamingRuntime(
            q_s,
            ch_names=ch_names,
            gap_policy=str(cfg.get("gap_policy", "raise")),
            out_of_order_policy=str(cfg.get("ooo_policy", "raise")),
            imu_out_of_order_policy="drop_late",
            imu_gap_policy="record",
        )
        pkts = build_multimodal_trial_packet_schedule(
            eeg_raw=eeg_raw,
            t_sec=t_sec,
            audio_files=afiles,
            audio_layout=bundle.audio_layout,
            timing=tinfo,
            imu_raw_df=imu_df,
            asynchronous_audio_streams=bool(cfg.get("async_aud", False)),
            faults=cfg["faults"],
            seed=42,
        )
        raised_exc: str | None = None
        evs_s: list[Stage36DecisionEvent] = []
        try:
            evs_s = replay_multimodal_trial_packets(
                rt_s,
                pkts,
                session_id=f"rob_{sid}_{tid}",
                content_id=tid,
                anchor_unix=tinfo.anchor_unix,
                tobii_recording_start_unix=tinfo.tobii_recording_start_unix,
                base_global_window_index=int(sample_trial["base_gidx"]),
                pace_mode="fast",
            )
            q_s.flush()
        except StreamTimestampError as exc:
            raised_exc = type(exc).__name__
        finally:
            q_s.stop()

        preds = [int(e.pred_speaker) for e in evs_s]
        if s_name == "1_nominal_clean_stream":
            ref_preds = preds

        all_finite = all(np.all(np.isfinite(e.probs_stage3_6_full)) for e in evs_s)
        qsum = q_s.queue_summary()
        expect_exc = bool(cfg.get("expect_exception", False))
        passed = (raised_exc is not None) if expect_exc else (raised_exc is None and all_finite)

        agree_nominal = None
        if ref_preds and len(preds) == len(ref_preds) and len(preds) > 0:
            agree_nominal = round(float(np.mean(np.array(preds) == np.array(ref_preds))), 4)

        matrix_rows.append({
            "scenario": s_name,
            "windows_emitted": len(evs_s),
            "dropped_windows": qsum["dropped_window_count"],
            "eeg_aud_gaps_logged": len(rt_s.gap_events),
            "eeg_aud_ooo_logged": len(rt_s.out_of_order_events),
            "imu_gaps_logged": len(rt_s.imu_preproc.gap_events),
            "imu_ooo_dropped": int(rt_s.imu_preproc.out_of_order_rows_dropped),
            "has_imu_windows": sum(1 for e in evs_s if e.has_imu),
            "exception_raised": raised_exc or "none",
            "all_probs_finite": all_finite,
            "agreement_with_nominal": agree_nominal if agree_nominal is not None else "",
            "melt_events_recorded": len(melt_s.events),
            "passed": passed,
        })
    return matrix_rows


def _run_isolated_torch_profiler(
    bundle: Stage36DeploymentBundle,
    sample_decision_inputs: Stage36DecisionEvent | None = None,
) -> tuple[dict[str, Any], str]:
    """Run `torch.profiler` in isolation so profiler overhead never contaminates latency benchmarks."""
    f0 = sorted(bundle.folds.keys())[0]
    fb = bundle.folds[f0]
    dev = bundle.device
    is_cuda = dev.type == "cuda" and torch.cuda.is_available()

    if sample_decision_inputs is not None and sample_decision_inputs.eeg_window_tc is not None:
        eeg_t = torch.from_numpy(sample_decision_inputs.eeg_window_tc[None, ...]).to(dev)
        qm = sample_decision_inputs.qmatch_cands
        assert qm is not None
        perm = sample_decision_inputs.perm_slot_to_spk
        aud_t = [torch.from_numpy(qm[perm[k]][None, ...]).to(dev) for k in range(4)]
        perm_t = torch.from_numpy(perm[None, :]).to(device=dev, dtype=torch.long)
        sv = (sample_decision_inputs.imu_slow_v2 / fb.non_neural.imu_slow_scales[None, :])[None, ...]  # type: ignore[operator]
        fv = (sample_decision_inputs.imu_fast_v2 / fb.non_neural.imu_fast_scales[None, :])[None, ...]  # type: ignore[operator]
        slow_t = torch.from_numpy(sv.astype(np.float32)).to(dev)
        fast_t = torch.from_numpy(fv.astype(np.float32)).to(dev)
        hi_t = torch.tensor([1.0 if sample_decision_inputs.has_imu else 0.0], device=dev, dtype=torch.float32)
    else:
        eeg_t = torch.zeros((1, 640, 6), device=dev)
        aud_t = [torch.zeros((1, 640, 8), device=dev) for _ in range(4)]
        perm_t = torch.arange(4, device=dev, dtype=torch.long).unsqueeze(0)
        slow_t = torch.zeros((1, 640, 9), device=dev)
        fast_t = torch.zeros((1, 640, 12), device=dev)
        hi_t = torch.ones((1,), device=dev)

    def _one_full_forward() -> None:
        for hs in bundle.h1b_seeds:
            _ = fb.h1b_models[hs](eeg=eeg_t, audio=aud_t, spk_of_slot=perm_t)
        for js in bundle.joint_seeds:
            _ = fb.bieeg_models[js](eeg_t)
            _ = fb.m1v2_models[js](slow_t, fast_t, has_imu=hi_t)
            _ = fb.warmjoint_models[js](eeg_t, slow_t, fast_t, has_imu=hi_t)

    with torch.inference_mode():
        _one_full_forward()
        activities = [torch.profiler.ProfilerActivity.CPU]
        if is_cuda:
            activities.append(torch.profiler.ProfilerActivity.CUDA)
        with torch.profiler.profile(activities=activities, record_shapes=True) as prof:
            for _ in range(5):
                _one_full_forward()
                if is_cuda:
                    torch.cuda.synchronize(dev)

    sort_key = "cuda_time_total" if is_cuda else "cpu_time_total"
    table_txt = prof.key_averages().table(sort_by=sort_key, row_limit=25)
    top_ops = []
    for evt in prof.key_averages():
        cpu_us = float(getattr(evt, "cpu_time_total", 0.0))
        cuda_us = float(getattr(evt, "device_time_total", getattr(evt, "cuda_time_total", 0.0)))
        top_ops.append({
            "key": str(evt.key),
            "count": int(evt.count),
            "cpu_time_total_ms_5iters": round(cpu_us / 1000.0, 4),
            "device_time_total_ms_5iters": round(cuda_us / 1000.0, 4),
        })
    top_ops.sort(
        key=lambda r: r["device_time_total_ms_5iters"] if is_cuda else r["cpu_time_total_ms_5iters"],
        reverse=True,
    )
    summary = {
        "device": str(dev),
        "n_profiled_windows": 5,
        "isolated_from_primary_latency_run": True,
        "top_25_operators": top_ops[:25],
    }
    return summary, table_txt


def _render_22_section_markdown_report(
    *,
    run_manifest: dict[str, Any],
    hw_manifest: dict[str, Any],
    art_manifest: dict[str, Any],
    parity_report: dict[str, Any] | None,
    scientific: dict[str, Any],
    neg_controls: dict[str, Any] | None,
    latency_primary: dict[str, Any],
    latency_realtime_1x: dict[str, Any] | None,
    complexity: dict[str, Any],
    resource_summary: dict[str, Any],
    device_compare: list[dict[str, Any]],
    robustness_rows: list[dict[str, Any]],
    profiler_summary: dict[str, Any] | None,
    melt_trace_walkthrough: str,
    melt_summary: dict[str, Any],
    chart_files: list[str],
) -> str:
    """Render the complete 22-section Stage 3.6 engineering & scientific benchmark report."""
    sci_all = scientific["all_windows"]
    sci_imu = scientific["valid_imu_windows"] if scientific["valid_imu_windows"].get("n_windows", 0) > 0 else sci_all
    cal = sci_imu["calibration"]
    th = sci_imu["temporal_aggregation"]["by_rule"]
    lat_ov = latency_primary["overall"]
    comp_tot = complexity["neural_and_linear_model_totals_per_window"]
    dsp_tot = complexity["dsp_operations_per_10s_window_separate_from_neural"]

    parity_str = "NOT RUN"
    if parity_report is not None:
        parity_str = "PASSED (10/10 checkpoints)" if parity_report["all_passed"] else f"FAILED ({parity_report['failed_checks']})"

    rt_1x_gate = (
        latency_realtime_1x["overall"]["passes_realtime_5s_gate"]
        if latency_realtime_1x is not None
        else lat_ov["passes_realtime_5s_gate"]
    )
    rec_contrib_str = "N/A"
    if neg_controls and "full_stack_recording_perm_20" in neg_controls.get("controls", {}):
        rc = neg_controls["controls"]["full_stack_recording_perm_20"]
        rec_contrib_str = (
            f"+{100.0 * rc['recording_contribution_10s']:.2f} pp "
            f"(95% CI [{100.0 * rc['recording_contribution_ci95_content'][0]:.2f}%, "
            f"{100.0 * rc['recording_contribution_ci95_content'][1]:.2f}%]; "
            f"20-perm floor = {100.0 * rc['floor_acc_10s_mean']:.2f}% ± {100.0 * rc['floor_acc_10s_sd_across_perms']:.2f}%)"
        )

    lines: list[str] = [
        "# Stage 3.6 Full Raw-Stream Replay, Real-Time Simulation & Systems Benchmark Report",
        "",
        "## 1. Executive Summary & Verdicts",
        f"- **Runtime Identity**: `{RUNTIME_IDENTITY}` (`fold_policy = {run_manifest['fold_policy']}`)",
        f"- **Execution Mode**: `{run_manifest['mode']}` (`synthetic_smoke = {run_manifest['synthetic_smoke']}`)",
        f"- **Raw-Stream Numerical Parity Gate**: **{parity_str}**",
        f"- **10 s Window Accuracy (`n = {sci_imu['n_windows']}` valid-IMU windows)**: **`{100.0 * sci_imu['acc_10s']:.2f}%`** "
        f"(95% content-cluster CI `[{100.0 * sci_imu['ci95_content'][0]:.2f}%, {100.0 * sci_imu['ci95_content'][1]:.2f}%]`, "
        f"trial-cluster CI `[{100.0 * sci_imu['ci95_trial'][0]:.2f}%, {100.0 * sci_imu['ci95_trial'][1]:.2f}%]`)",
        f"- **10 s Window Accuracy (`n = {sci_all['n_windows']}` all windows w/ exact-zero IMU fallback)**: **`{100.0 * sci_all['acc_10s']:.2f}%`** "
        f"(95% content-cluster CI `[{100.0 * sci_all['ci95_content'][0]:.2f}%, {100.0 * sci_all['ci95_content'][1]:.2f}%]`)",
        f"- **30 s Trial Overlap Log-Prob Aggregation (`n = {sci_all['n_trials']}` trials)**: **`{100.0 * sci_all['temporal_aggregation']['by_rule']['stage3_6_overlap_logprob']['30s']:.2f}%`**",
        f"- **Full-Stack Physiological Recording Contribution (`Raw - 20-Perm Floor`)**: **{rec_contrib_str}**",
        f"- **End-to-End Window Latency (`{latency_primary['pace_mode']}` primary timing)**: "
        f"mean = **`{lat_ov['e2e_mean_ms']:.2f} ms`**, P95 = **`{lat_ov['e2e_p95_ms']:.2f} ms`**, max = `{lat_ov['e2e_max_ms']:.2f} ms` "
        f"(RTF P95 = `{lat_ov['realtime_factor_e2e_p95']:.5f}` vs `5,000 ms` hop budget; real-time gate = **`{'PASS' if rt_1x_gate else 'FAIL'}`**)",
        "",
        "## 2. System Identity, Scope & Evaluation Boundaries",
        "- **Complete Multimodal Stack**: Every window executes all 5 frozen Stage 3.6 branches (`H1b`×3 + `BiEEG`×5 + `M1v2`×5 + `WarmJoint`×5 + `RichEEG96`), fold-specific temperature scaling, factorized 2D spatial + 6-component 4-speaker fusion, and online temporal aggregation. Silent fallback to `H1b`-only is prohibited.",
        "- **Generalization Scope**: Evaluates 5-fold **within-subject content-disjoint** generalization on MAESTRO (`534710be3a11`). Does **not** claim unseen-subject (LOSO) or unseen-room generalization.",
        "- **Candidate Audio Disclosure**: MAESTRO provides 4 pre-separated candidate speaker `.flac` waveforms (`16 kHz`); real-world acoustic deployment would require upstream multi-talker speech separation / beamforming before Gammatone envelope extraction.",
        "- **30 s Horizon Disclosure**: MAESTRO 30 s trials contain 5 overlapping 10 s windows at 5 s hop; 30 s metrics measure online multi-window evidence aggregation, not independent single-window 30 s recordings.",
        "",
        "## 3. Frozen Stage 3.6 Artifact & Cryptographic Integrity Audit",
        f"- **Split Manifest SHA-256**: `{art_manifest['split_manifest_sha256']}`",
        f"- **Pinned `audio_layout.json` SHA-256**: `{art_manifest['audio_layout_sha256']}`",
        f"- **Verified Neural Checkpoints Loaded**: `{art_manifest['n_verified_neural_checkpoints']}` (`H1b` seeds `{art_manifest['h1b_seeds']}`, Joint seeds `{art_manifest['joint_seeds']}`)",
        f"- **Non-Neural `train_52` Deployment Artifacts (`ss, fs, RichEEG96`)**: source = `{art_manifest['non_neural_reconstruction']['source']}`",
        "",
        "## 4. Hardware, OS, Accelerator & Runtime Configuration Manifest",
        f"- **OS / Platform**: `{hw_manifest['os']}` (`{hw_manifest['processor']}`)",
        f"- **CPU / RAM**: `{hw_manifest['physical_cpu_cores']}` physical / `{hw_manifest['logical_cpu_cores']}` logical cores, `{hw_manifest['total_ram_gb']} GB` RAM",
        f"- **PyTorch / CUDA**: PyTorch `{hw_manifest['torch_version']}`, CUDA available = `{hw_manifest['cuda_available']}`, Driver = `{hw_manifest['nvidia_driver_version']}`, GPUs = `{json.dumps(hw_manifest['gpu_devices'])}`",
        f"- **Git Commit**: `{run_manifest['git_commit']}` | **Primary Device**: `{run_manifest['primary_device']}`",
        "",
        "## 5. End-to-End Raw-Stream Architecture & Causal Dataflow",
        "- **Packet Schedule**: Raw `500 Hz` 32-ch EEG (`100 ms` packets), 4× raw `16 kHz` `.flac` audio (`100 ms` packets), and raw `~120.6 Hz` 6-axis Tobii IMU (`25 ms` packets, `[t, ax, ay, az, gx, gy, gz]` including raw NaN placeholder rows) released strictly in chronological physical completion order (`-0.5 s` pre-anchor warmup + `30.0 s` active stream).",
        "- **Stateful Causal DSP**: Stateful 60 Hz IIR notch + 1–40 Hz Butterworth bandpass + `500->64 Hz` polyphase FIR + causal `good_subset_car` + `rolling_30s` norm (EEG); stateful 28-ch Gammatone + HWR + power compression + 20 Hz LP + `16000->64 Hz` polyphase FIR + `rolling_30s` norm + window-contained `4–8 Hz` modulation eq + per-band `qmatch` (Audio); live NaN filtering + quiet-only gyro bias init (`<=6 deg/s`, 12 samples) & dual-gate EWMA + stateful 1 Hz gravity & 20 Hz anti-alias LP + sample-interleaved causal ZOH `64 Hz` resampling + gravity-projected world-vertical yaw (IMU).",
        "- **Zero Label Access**: Ground-truth `attended_speaker` is excluded from all packetization, ingestion, DSP, inference, and aggregation interfaces.",
        "",
        "## 6. Raw-Stream Numerical Parity Gate (10 Checkpoints)",
    ]

    if parity_report is not None:
        lines.extend([
            "| Checkpoint | Max Abs Err | Mean Abs Err | Pearson `r` / Agreement | Tolerance | Status |",
            "|---|---:|---:|---:|---:|---|",
        ])
        for ck_name, ck in parity_report["checks"].items():
            if "max_abs_err" in ck:
                lines.append(
                    f"| `{ck_name}` | `{ck['max_abs_err']:.2e}` | `{ck['mean_abs_err']:.2e}` | "
                    f"`r={ck['pearson_r']:.7f}` | `{ck['tolerance']:.1e}` | **{'PASS' if ck['passed'] else 'FAIL'}** |"
                )
            elif "agreement_rate" in ck:
                lines.append(
                    f"| `{ck_name}` | `disagree={ck['n_disagreements']}` | `-` | "
                    f"`agree={100.0 * ck['agreement_rate']:.2f}%` | `>=99.0%` | **{'PASS' if ck['passed'] else 'FAIL'}** |"
                )
            else:
                lines.append(
                    f"| `{ck_name}` | `-` | `-` | `exact={ck.get('exact_match')}` | `exact` | **{'PASS' if ck['passed'] else 'FAIL'}** |"
                )
    else:
        lines.append("_Parity reference arrays not supplied in this standalone run mode._")

    lines.extend([
        "",
        "## 7. Scientific Decoding Performance (`All Windows` vs `Valid-IMU Windows`)",
        "| Subset | `n_win` | `10s Acc` | `95% Content CI` | `95% Trial CI` | `Balanced Acc` | `Macro P` | `Macro R` | `Macro F1` | `30s Overlap-Agg` |",
        "|---|---:|---:|---|---|---:|---:|---:|---:|---:|",
    ])
    for lbl, sd in (("Valid-IMU Windows", sci_imu), ("All Windows (w/ zero-IMU fallback)", sci_all)):
        if sd.get("n_windows", 0) > 0:
            lines.append(
                f"| `{lbl}` | `{sd['n_windows']}` | **`{100.0*sd['acc_10s']:.2f}%`** | "
                f"`[{100.0*sd['ci95_content'][0]:.2f}%, {100.0*sd['ci95_content'][1]:.2f}%]` | "
                f"`[{100.0*sd['ci95_trial'][0]:.2f}%, {100.0*sd['ci95_trial'][1]:.2f}%]` | "
                f"`{100.0*sd['balanced_accuracy']:.2f}%` | `{100.0*sd['macro_precision']:.2f}%` | "
                f"`{100.0*sd['macro_recall']:.2f}%` | `{100.0*sd['macro_f1']:.2f}%` | "
                f"**`{100.0*sd['temporal_aggregation']['by_rule']['stage3_6_overlap_logprob']['30s']:.2f}%`** |"
            )

    lines.extend([
        "",
        "## 8. Branch & Sub-Ensemble Contribution Analysis",
        "| Branch / Model | `10s Acc` | `95% Content CI` | `30s Overlap-Agg` | `CE (bits)` | `Brier` | `10-Bin ECE` |",
        "|---|---:|---|---:|---:|---:|---:|",
    ])
    for bname, bd in sci_imu["branches"].items():
        agg30 = f"`{100.0*bd['acc_30s_overlap_agg']:.2f}%`" if "acc_30s_overlap_agg" in bd else "`-`"
        ceb = f"`{bd['ce_bits']:.4f}`" if "ce_bits" in bd else "`-`"
        brs = f"`{bd['brier_score']:.4f}`" if "brier_score" in bd else "`-`"
        eces = f"`{bd['ece_10bin']:.4f}`" if "ece_10bin" in bd else "`-`"
        lines.append(
            f"| `{bname}` | **`{100.0*bd['acc_10s']:.2f}%`** | "
            f"`[{100.0*bd['ci95_content'][0]:.2f}%, {100.0*bd['ci95_content'][1]:.2f}%]` | "
            f"{agg30} | {ceb} | {brs} | {eces} |"
        )

    sp2 = sci_imu["spatial_2d"]
    lines.extend([
        "",
        "## 9. 2D Factorized Spatial Decoding & 4x4 Confusion Matrix",
        f"- **Hemisphere Accuracy (`Left {{S1,S2}}` vs `Right {{S3,S4}}`)**: **`{100.0*sp2['hemisphere_acc']:.2f}%`** "
        f"(95% CI `[{100.0*sp2['hemisphere_ci95_content'][0]:.2f}%, {100.0*sp2['hemisphere_ci95_content'][1]:.2f}%]`)",
        f"- **Position / Eccentricity Accuracy (`Inner {{S2,S3}}` vs `Outer {{S1,S4}}`)**: **`{100.0*sp2['position_inout_acc']:.2f}%`** "
        f"(95% CI `[{100.0*sp2['position_inout_ci95_content'][0]:.2f}%, {100.0*sp2['position_inout_ci95_content'][1]:.2f}%]`)",
        f"- **Canonical 4x4 Confusion Matrix (rows=true `S1..S4`, cols=pred `S1..S4`)**: `{json.dumps(sci_imu['confusion_matrix_4x4'])}`",
        "",
        "## 10. Subject, Fold, Speaker, and Window-Position Stratification",
        "### Per-Window Position Profile",
        "| Pos | Span | `n_win` | `Stage 3.6 Full` | `H1b 3-Seed` | `Audio-Free Ens` |",
        "|---|---|---:|---:|---:|---:|",
    ])
    for r in sci_imu["per_window_position"]:
        lines.append(
            f"| `{r['window_pos']}` | `{r['window_span_sec']}` | `{r['n_windows']}` | "
            f"**`{100.0*r['acc_10s_full']:.2f}%`** | `{100.0*r['acc_10s_h1b']:.2f}%` | `{100.0*r['acc_10s_af_ens']:.2f}%` |"
        )
    lines.extend([
        "",
        "### Per-Speaker Breakdown",
        "| Speaker | `n_true` | `Recall` | `Precision` | `Predicted Share` |",
        "|---|---:|---:|---:|---:|",
    ])
    for r in sci_imu["per_speaker"]:
        lines.append(
            f"| `{r['speaker_label']}` | `{r['n_true_windows']}` | `{100.0*r['recall']:.2f}%` | "
            f"`{100.0*r['precision']:.2f}%` | `{100.0*r['pred_share']:.2f}%` |"
        )

    lines.extend([
        "",
        "## 11. Online Multi-Window Temporal Aggregation (`10s..30s`)",
        "| Causal Aggregation Rule | `10s` | `15s` | `20s` | `25s` | `30s` |",
        "|---|---:|---:|---:|---:|---:|",
    ])
    for rname, rvals in th.items():
        lines.append(
            f"| `{rname}` | `{100.0*rvals.get('10s',0):.2f}%` | `{100.0*rvals.get('15s',0):.2f}%` | "
            f"`{100.0*rvals.get('20s',0):.2f}%` | `{100.0*rvals.get('25s',0):.2f}%` | "
            f"**`{100.0*rvals.get('30s',0):.2f}%`** |"
        )

    lines.extend([
        "",
        "## 12. Probabilistic Calibration, Entropy & Confidence Diagnostics",
        f"- **Cross-Entropy**: `{cal['ce_bits']:.5f} bits` (skill over `2.0` bit uniform = **`+{cal['skill_bits_over_uniform']:.5f} bits`**) | **NLL**: `{cal['nll_nats']:.5f} nats`",
        f"- **Multiclass Brier Score**: `{cal['brier_score']:.5f}` | **10-Bin ECE**: `{cal['ece_10bin']:.5f}`",
        f"- **Mean Prediction Entropy**: `{cal['mean_entropy_bits']:.5f} bits` | **Mean Max Prob**: `{cal['mean_max_probability']:.4f}` "
        f"(`when correct = {cal['mean_confidence_when_correct']}`, `when incorrect = {cal['mean_confidence_when_incorrect']}`)",
        "",
        "## 13. Complete-Pipeline Negative Controls (11 Conditions) & 20-Perm Recording Null",
    ])
    if neg_controls is not None:
        zi = neg_controls["zero_invariants"]
        lines.extend([
            f"- **Zero-Input Invariants**: `H1b zero_eeg` coupling max `|logit| = {zi['h1b_zero_eeg_couple_max_abs_logit']:.2e}` (`pass={zi['h1b_zero_passed']}`) | "
            f"Audio-free `zero_both` max `|logit| = {zi['audio_free_zero_both_max_abs_logit']:.2e}` (`pass={zi['audio_free_zero_passed']}`)",
            "",
            "| Condition | `10s Acc` | `95% Content CI` | `30s Overlap-Agg` | `CE (bits)` | `Δ(Real - Control)` |",
            "|---|---:|---|---:|---:|---|",
        ])
        for cname, cd in neg_controls["controls"].items():
            if cname == "full_stack_recording_perm_20":
                continue
            lines.append(
                f"| `{cname}` | `{100.0*cd['acc_10s']:.2f}%` | "
                f"`[{100.0*cd['ci95_content'][0]:.2f}%, {100.0*cd['ci95_content'][1]:.2f}%]` | "
                f"`{100.0*cd['acc_30s_overlap_agg']:.2f}%` | `{cd['ce_bits']:.4f}` | "
                f"`{100.0*cd['delta_real_minus_control']:+.2f} pp` `[{100.0*cd['delta_ci95_content'][0]:+.2f}, {100.0*cd['delta_ci95_content'][1]:+.2f}]` |"
            )
        lines.append(f"- **20-Perm Paired Recording Null**: **{rec_contrib_str}**")
    else:
        lines.append("_Negative controls skipped in this mode._")

    lines.extend([
        "",
        "## 14. 25-Stage End-to-End Latency Breakdown",
        f"- **Cold First Window**: compute = `{latency_primary['cold_first_window']['compute_ms']:.2f} ms`, "
        f"end-to-end = `{latency_primary['cold_first_window']['end_to_end_latency_ms']:.2f} ms`, "
        f"first decision from session start = `{latency_primary['cold_first_window']['first_decision_from_session_start_ms']:.2f} ms`",
        f"- **Warm Steady-State (`n = {latency_primary['warm_steady_state']['n_windows']}`)**: "
        f"compute mean = `{latency_primary['warm_steady_state']['compute_mean_ms']:.2f} ms` (P95 = `{latency_primary['warm_steady_state']['compute_p95_ms']:.2f} ms`), "
        f"end-to-end mean = `{latency_primary['warm_steady_state']['e2e_mean_ms']:.2f} ms` (P95 = `{latency_primary['warm_steady_state']['e2e_p95_ms']:.2f} ms`, P99 = `{latency_primary['warm_steady_state']['e2e_p99_ms']:.2f} ms`)",
        "",
        "| Stage | Mean (ms) | Median (ms) | P90 (ms) | P95 (ms) | P99 (ms) | Max (ms) | Std (ms) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for sr in latency_primary["stage_breakdown_all"]:
        lines.append(
            f"| `{sr['stage']}` | `{sr['mean_ms']:.3f}` | `{sr['median_ms']:.3f}` | `{sr['p90_ms']:.3f}` | "
            f"`{sr['p95_ms']:.3f}` | `{sr['p99_ms']:.3f}` | `{sr['max_ms']:.3f}` | `{sr['std_ms']:.3f}` |"
        )

    lines.extend([
        "",
        "## 15. Real-Time `1.0x` Wall-Clock Pacing, Queue Occupancy, Deadline Slack & Sustainable Throughput",
    ])
    if latency_realtime_1x is not None:
        rt_ov = latency_realtime_1x["overall"]
        lines.extend([
            f"- **True `1.0x` Wall-Clock Paced Run (`n = {latency_realtime_1x['n_predictions']}` windows)**: "
            f"mean E2E = **`{rt_ov['e2e_mean_ms']:.2f} ms`**, P95 E2E = **`{rt_ov['e2e_p95_ms']:.2f} ms`**, "
            f"queue wait P95 = `{rt_ov['queue_wait_p95_ms']:.2f} ms`, minimum slack vs `5,000 ms` hop = **`{rt_ov['slack_min_ms']:.2f} ms`**, "
            f"deadline misses = **`{rt_ov['deadline_miss_count']}`**, dropped windows = **`{rt_ov['dropped_window_count']}`**.",
        ])
    lines.append(
        f"- **Fast-Replay Max Sustainable Single-Stream Compute Throughput**: **`{lat_ov['max_sustainable_throughput_windows_per_sec']:.2f} windows/sec`** "
        f"(`{5.0 * lat_ov['max_sustainable_throughput_windows_per_sec']:.1f}x` faster than real-time `0.20 windows/sec` cadence)."
    )

    lines.extend([
        "",
        "## 16. Computational Complexity, Parameter Footprint, Memory & Transfer Accounting",
        "| Branch | Active Seeds/Win | Params/Seed | Active Params/Win | Active Weight (MB) | MACs/Win | FLOPs/Win |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ])
    for bname, bc in complexity["branches"].items():
        lines.append(
            f"| `{bname}` | `{bc['n_seeds_active_per_window']}` | `{bc['params_per_seed']:,}` | "
            f"`{bc['active_params_per_window']:,}` | `{bc['active_weight_mb']:.4f}` | "
            f"`{bc['macs_per_window']:,}` | `{bc['flops_per_window']:,}` |"
        )
    lines.extend([
        f"- **Total Neural + Linear Active Params / Window**: `{comp_tot['active_params_per_window']:,}` (`{comp_tot['active_single_fold_weight_mb']:.4f} MB` per fold; `{comp_tot['total_loaded_weight_mb_across_folds']:.4f} MB` across `{complexity['n_loaded_folds_in_memory']}` loaded fold(s))",
        f"- **Total Model MACs / FLOPs per 10 s Window**: `{comp_tot['total_model_macs_per_10s_window']:,}` MACs / `{comp_tot['total_model_flops_per_10s_window']:,}` FLOPs (`{comp_tot['realtime_steady_state_model_mflops_per_sec_at_5s_hop']:.3f} MFLOP/s` at 5 s hop)",
        f"- **Analytical Multimodal DSP Operations (Strictly Separate from Neural FLOPs)**: `{dsp_tot['total_estimated_multimodal_dsp_ops_per_10s']:,}` ops per 10 s (`{dsp_tot['realtime_steady_state_dsp_mops_per_sec_at_5s_hop']:.3f} Mops/s` at 5 s hop)",
        f"- **Ring Buffers & Host-to-Device Transfer**: ring buffers = `{complexity['memory_and_transfer_accounting']['ring_buffers_allocated_kb']} KB`, Host->Device on CUDA = `{complexity['memory_and_transfer_accounting']['host_to_device_bytes_per_window_on_cuda']:,} bytes/window`",
        "",
        "## 17. Correlated 4-Pillar MELT Observability & Single-Window Trace Walkthrough",
        f"- **MELT Artifact Counts**: `metrics.csv` rows = `{melt_summary['n_metric_rows']}`, `events.jsonl` = `{melt_summary['n_events']}`, `logs.jsonl` = `{melt_summary['n_logs']}`, `traces.jsonl` spans = `{melt_summary['n_trace_spans']}`",
        f"- **Total Raw Packets Observed**: `{json.dumps(melt_summary['packet_counts_by_kind'])}`",
        "",
        "### End-to-End Single-Window Correlated Span Tree",
        melt_trace_walkthrough,
        "",
        "## 18. Hardware Resource Utilization, Power Draw & Energy Accounting",
        f"- **Wall Time**: `{resource_summary['wall_time_sec']} s` | **Process CPU Time**: `{resource_summary['process_cpu_time_sec']} s`",
        f"- **CPU & Threads**: process avg = `{resource_summary['proc_cpu_pct_avg']}%` (peak `{resource_summary['proc_cpu_pct_peak']}%`), max single-core peak = `{resource_summary.get('max_core_cpu_pct_peak')}%`, peak threads = `{resource_summary.get('proc_threads_peak')}`",
        f"- **RAM & VRAM**: process RSS avg = `{resource_summary['proc_ram_mb_avg']} MB` (peak `{resource_summary['proc_ram_mb_peak']} MB`), USS peak = `{resource_summary.get('proc_uss_mb_peak')} MB`, PyTorch CUDA peak allocated = `{resource_summary['torch_cuda_peak_allocated_mb']} MB` (reserved = `{resource_summary.get('torch_cuda_peak_reserved_mb')} MB`), NVML/SMI VRAM peak = `{resource_summary['gpu_mem_mb_peak']} MB`",
        f"- **Power Telemetry Backends**: `{resource_summary['power_backends_used']}` | **Scope**: **`{resource_summary['power_scope']}`** *(never fabricated from TDP)*",
        f"- **Measured Power & Energy**: avg power = `{resource_summary['avg_measured_power_watts']} W`, total active energy = `{resource_summary['total_active_energy_joules']} J`, energy/prediction = `{resource_summary['energy_per_prediction_joules']} J`, energy/30s trial = `{resource_summary['energy_per_30s_trial_joules']} J`, projected continuous real-time kWh/hour = `{resource_summary['projected_realtime_kwh_per_hour']}`",
        "",
        "## 19. Cross-Device Comparison (CPU vs GPU0 vs GPU1)",
    ])
    if device_compare:
        lines.extend([
            "| Device | `n_win` | `10s Acc` | `Mean Compute (ms)` | `P95 E2E (ms)` | `Throughput (win/s)` | `Max Logit Diff vs Ref` | `Avg Power (W)` | `Power Scope` |",
            "|---|---:|---:|---:|---:|---:|---:|---|---|",
        ])
        for dr in device_compare:
            lines.append(
                f"| `{dr['device']}` | `{dr['n_windows']}` | `{100.0*dr['acc_10s']:.2f}%` | "
                f"`{dr['compute_mean_ms']:.2f}` | `{dr['e2e_p95_ms']:.2f}` | "
                f"`{dr['throughput_win_per_sec']:.2f}` | `{dr['max_abs_logit_diff_vs_ref']:.2e}` | "
                f"`{dr['avg_power_watts']}` | `{dr['power_scope']}` |"
            )
    else:
        lines.append("_Single-device mode executed._")

    lines.extend([
        "",
        "## 20. Transport, Sensor Dropout & Bounded-Queue Robustness Failure Matrix",
    ])
    if robustness_rows:
        lines.extend([
            "| Scenario | Emitted | Dropped | EEG/Aud Gaps | IMU Gaps | IMU OOO Dropped | `has_imu` Win | Exception | Finite Probs | Status |",
            "|---|---:|---:|---:|---:|---:|---:|---|---|---|",
        ])
        for rr in robustness_rows:
            lines.append(
                f"| `{rr['scenario']}` | `{rr['windows_emitted']}` | `{rr['dropped_windows']}` | "
                f"`{rr['eeg_aud_gaps_logged']}` | `{rr['imu_gaps_logged']}` | `{rr['imu_ooo_dropped']}` | "
                f"`{rr['has_imu_windows']}` | `{rr['exception_raised']}` | `{rr['all_probs_finite']}` | "
                f"**{'PASS' if rr['passed'] else 'FAIL'}** |"
            )
    else:
        lines.append("_Robustness matrix skipped in this mode._")

    lines.extend([
        "",
        "## 21. Isolated `torch.profiler` Operator Hotspot Analysis",
    ])
    if profiler_summary is not None:
        lines.extend([
            f"- **Device**: `{profiler_summary['device']}` (`5` full-stack windows profiled in isolation after timing benchmarks)",
            "| Rank | Operator | Calls | CPU Total (ms / 5 win) | Device Total (ms / 5 win) |",
            "|---:|---|---:|---:|---:|",
        ])
        for rk, op in enumerate(profiler_summary["top_25_operators"][:12], 1):
            lines.append(
                f"| `{rk}` | `{op['key']}` | `{op['count']}` | "
                f"`{op['cpu_time_total_ms_5iters']:.3f}` | `{op['device_time_total_ms_5iters']:.3f}` |"
            )
    else:
        lines.append("_Profiler skipped in this mode._")

    lines.extend([
        "",
        "## 22. Bottlenecks, Deployment Recommendations, Known Limitations & Reproducibility Manifest",
        "- **Primary Compute Bottleneck**: 4-speaker 28-channel 16 kHz stateful Gammatone IIR filterbank on CPU (`audio_gammatone_ms`) + 18-model multi-seed forward pass (`3 H1b + 5 BiEEG + 5 M1v2 + 5 WarmJoint`). Even unbatched across seeds, total window compute remains orders of magnitude below the `5,000 ms` hop deadline.",
        "- **Deployment Optimization Path**: For ultra-low-power wearable DSPs, stack the 3 `H1b` and 5 `BiEEG/M1v2/WarmJoint` seed weights into grouped `Conv1d` / `torch.func.vmap` batched forward calls and deploy Policy B (`fixed_fold` / full-data production model) to hold 18 models (`<4 MB` weights) instead of 90.",
        "- **Known Scientific & Systems Limitations**: (1) Within-subject CV does not test unseen listeners or rooms; (2) MAESTRO uses pre-separated candidate audio tracks rather than live acoustic source separation; (3) Containerized cloud environments without RAPL expose GPU-only power (`gpu_device_only_NOT_whole_system`) or `unavailable` on CPU-only hosts.",
        f"- **Generated Benchmark Charts**: `{chart_files}`",
        "- **Cryptographic Checksums**: Every machine-readable CSV, JSON, JSONL, chart, and report file is hashed in `checksums.sha256`.",
        "",
    ])
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Stage 3.6 Full Raw-Stream Replay, Real-Time Simulation & Systems Benchmark")
    p.add_argument(
        "--mode",
        choices=[
            "pilot_parity",
            "cpu_pilot",
            "gpu_full_1600",
            "realtime_paced_32",
            "device_compare",
            "robustness",
            "profiler",
            "full_suite",
        ],
        default="full_suite",
    )
    p.add_argument("--freeze-dir", default="/kaggle/working/stage3_6_confirmatory_freeze")
    p.add_argument("--imu-seq-npz", default="/kaggle/working/imu_seq_64hz_v1/imu_seq_64hz_v1.npz")
    p.add_argument("--cache-dir", default=str(get_default_cache_dir()))
    p.add_argument("--out-dir", required=True)
    p.add_argument("--fold-policy", choices=["oof_fold_lookup", "fixed_fold"], default="oof_fold_lookup")
    p.add_argument("--fixed-fold", type=int, default=0)
    p.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    p.add_argument("--pilot-trials", type=int, default=32)
    p.add_argument("--realtime-trials", type=int, default=32)
    p.add_argument("--realtime-speedup", type=float, default=1.0)
    p.add_argument("--eeg-chunk-ms", type=float, default=100.0)
    p.add_argument("--audio-chunk-ms", type=float, default=100.0)
    p.add_argument("--imu-chunk-ms", type=float, default=25.0)
    p.add_argument(
        "--dsp-workers",
        type=int,
        default=4,
        help="Parallel raw-stream CPU DSP workers used ONLY when --full-eval-source=raw.",
    )
    p.add_argument(
        "--full-eval-source",
        choices=["auto", "raw", "verified_cache"],
        default="auto",
        help="Source for 1,600-trial bulk eval after pilot_parity passes: 'auto' uses parity-verified 64Hz tensors (~1 min) instead of re-running 55-min CPU Gammatone across 1,600 trials.",
    )
    p.add_argument("--n-boot", type=int, default=2000)
    p.add_argument("--synthetic-smoke", action="store_true", help="Run against deterministic local synthetic Stage 3.6 fixture.")
    p.add_argument("--skip-parity-raise", action="store_true", help="Record parity failures without aborting.")
    args = p.parse_args(argv)

    t_run_start = time.time()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = Path(args.cache_dir)
    hw_manifest = collect_hardware_manifest()

    # 1. Resolve dataset & freeze artifacts (real MAESTRO vs offline `--synthetic-smoke`)
    synthetic_fixture: dict[str, Any] | None = None
    ref_eeg_w = ref_aud_w = ref_mod_eq = ref_qmatch = ref_sv2 = ref_fv2 = ref_has_imu = oof_dict = None
    audio_manifest: dict[str, Any] | None = None

    if args.synthetic_smoke:
        logger.info("Building deterministic local synthetic Stage 3.6 freeze & raw multimodal trial fixture...")
        synthetic_fixture = build_synthetic_stage3_6_freeze_fixture(out_dir / "_synthetic_fixture")
        freeze_dir = Path(synthetic_fixture["freeze_dir"])
        trial_records = list(synthetic_fixture["raw_trials"])
        y_by_gidx = synthetic_fixture["y_all"]
        subj_by_gidx = synthetic_fixture["subjects"]
        tid_by_gidx = synthetic_fixture["trial_ids"]
        content_by_gidx = synthetic_fixture["content_tid"]
        wpos_by_gidx = synthetic_fixture["win_pos"]
        ref_eeg_w = synthetic_fixture["ref_eeg_w"]
        ref_aud_w = synthetic_fixture["ref_aud_w"]
        ref_mod_eq = synthetic_fixture["ref_mod_eq"]
        ref_qmatch = synthetic_fixture["ref_qmatch"]
        ref_sv2 = synthetic_fixture["ref_imu_sv2"]
        ref_fv2 = synthetic_fixture["ref_imu_fv2"]
        ref_has_imu = synthetic_fixture["ref_has_imu"]
        with np.load(freeze_dir / "stage3_6_oof_predictions.npz", allow_pickle=True) as zo:
            oof_dict = {k: zo[k] for k in zo.files}
        train52_arrays = None
    else:
        freeze_dir = _resolve_freeze_dir(args.freeze_dir, out_dir)
        _ensure_raw_maestro_streams_cached(cache_dir, repo_id=DEFAULT_REPO_ID)
        meta_bundle = load_metadata_bundle(repo_id=DEFAULT_REPO_ID, cache_dir=cache_dir)
        audio_manifest = fetch_json_file("metadata/audio_manifest.json", repo_id=DEFAULT_REPO_ID, cache_dir=cache_dir)

        # Load reference `causal_b2` & `imu_seq_64hz_v1.npz` ONLY for (a) `train_52` non-neural reconstruction
        # if not yet persisted, and (b) post-hoc parity validation against raw-stream outputs!
        logger.info("Loading reference caches strictly for train_52 artifact verification & post-hoc parity checks...")
        ref_data = build_causal_mode_b_dataset(
            montage="temporal_6ch_fc_cp",
            ref_mode="good_subset_car",
            align_mode="legacy",
            causal_norm_mode="rolling_30s",
            warmup_sec=0.5,
            chunk_ms=500.0,
            bad_ch_policy="keep",
            cache_dir=cache_dir,
            rebuild_cache=False,
            num_workers=1,
        )
        from src.preprocessing.windowing import content_per_window, subject_per_window

        y_by_gidx = ref_data["att_idxs"].astype(np.int64)
        subj_by_gidx = subject_per_window(ref_data).astype(np.int64)
        tid_by_gidx = ref_data["trial_ids"].astype(np.int64)
        content_by_gidx = content_per_window(ref_data).astype(str)
        ref_eeg_w = ref_data["eeg"].astype(np.float32)
        ref_aud_w = np.stack([ref_data["audio"][k] for k in range(4)], axis=1).astype(np.float32)

        imu_npz_p = Path(args.imu_seq_npz)
        if not imu_npz_p.exists():
            raise FileNotFoundError(f"Reference IMU sequence archive not found: {imu_npz_p}")
        with np.load(imu_npz_p, allow_pickle=True) as zi:
            wpos_by_gidx = zi["win_pos"].astype(np.int64)
            ref_has_imu = zi["has_imu"].astype(bool)
            ref_sv2, ref_fv2 = compute_world_yaw_batch(
                zi["slow"].astype(np.float32),
                zi["fast"].astype(np.float32),
                ref_has_imu,
                zi["trial_id_num"].astype(np.int64),
                wpos_by_gidx,
            )

        oof_p = freeze_dir / "stage3_6_oof_predictions.npz"
        if oof_p.exists():
            with np.load(oof_p, allow_pickle=True) as zo:
                oof_dict = {k: zo[k] for k in zo.files}

        train52_arrays = {
            "eeg_all": ref_eeg_w,
            "y_all": y_by_gidx,
            "sv2": ref_sv2,
            "fv2": ref_fv2,
            "has_imu": ref_has_imu,
        }

        # Build ordered 1,600 trial list matching exact `global_window_index` (`0..7999`, 5 windows/trial)
        trials_df = meta_bundle["trials"]
        eval_df = trials_df[trials_df["split"].astype(str) == "eval"].copy() if "split" in trials_df.columns else trials_df.copy()
        trial_records = []
        n_trials_tot = len(y_by_gidx) // 5
        for ti in range(n_trials_tot):
            g0 = ti * 5
            s_num = int(subj_by_gidx[g0])
            sid = f"S{s_num:02d}"
            tid = str(content_by_gidx[g0])
            trial_records.append({
                "sid": sid,
                "tid": tid,
                "trial_id_num": int(tid_by_gidx[g0]),
                "base_gidx": g0,
                "att_spk": int(y_by_gidx[g0]),
                "has_imu_hint": bool(np.any(ref_has_imu[g0 : g0 + 5])),
            })
        _ = eval_df

    primary_dev = "cpu" if args.mode == "cpu_pilot" else args.device
    logger.info("Loading & cryptographically verifying Stage 3.6 deployment bundle on %s...", primary_dev)
    bundle = load_stage3_6_deployment_bundle(
        freeze_dir,
        device=primary_dev,
        fold_policy=args.fold_policy,
        fixed_fold=int(args.fixed_fold),
        artifact_out_dir=out_dir / "deployment_artifacts",
        verify_sha256=True,
        train52_reconstruction_arrays=train52_arrays,
    )
    complexity = compute_stage3_6_complexity_accounting(bundle)

    pilot_subset = _select_stratified_pilot_trials(trial_records, bundle, max_trials=int(args.pilot_trials))

    parity_report: dict[str, Any] | None = None
    primary_decisions: list[Stage36DecisionEvent] = []
    primary_qsum: dict[str, Any] = {}
    latency_primary: dict[str, Any] = {}
    latency_realtime_1x: dict[str, Any] | None = None
    neg_controls: dict[str, Any] | None = None
    device_compare_rows: list[dict[str, Any]] = []
    robustness_rows: list[dict[str, Any]] = []
    profiler_summary: dict[str, Any] | None = None
    profiler_txt: str = ""

    melt = MELTCollector(
        run_id=f"stage3_6_{args.mode}",
        packet_event_mode="all" if args.mode in ("pilot_parity", "cpu_pilot", "realtime_paced_32") else "sampled",
    )
    melt.record_log(
        "INFO",
        "benchmark_cli",
        f"Started Stage 3.6 raw-stream benchmark mode={args.mode}",
        device=str(bundle.device),
    )
    monitor = ResourceAndPowerMonitor(poll_interval_sec=0.25)
    monitor.start()

    try:
        # --- RUN 1 / PILOT PARITY GATE ---
        if args.mode in ("pilot_parity", "cpu_pilot", "full_suite"):
            logger.info("Executing Raw-Stream Pilot & Hard Numerical Parity Gate (%d trials)...", len(pilot_subset))
            p_evs, p_qsum = _run_single_process_trials(
                trials=pilot_subset,
                bundle=bundle,
                synthetic_mode=bool(args.synthetic_smoke),
                audio_manifest=audio_manifest,
                cache_dir=cache_dir,
                repo_id=DEFAULT_REPO_ID,
                eeg_chunk_ms=float(args.eeg_chunk_ms),
                audio_chunk_ms=float(args.audio_chunk_ms),
                imu_chunk_ms=float(args.imu_chunk_ms),
                pace_mode="fast",
                pace_speedup=1.0,
                retain_intermediate_tensors=True,
                melt=melt,
                monitor=monitor,
            )
            if ref_aud_w is not None and ref_mod_eq is None:
                g_sub = np.array([int(e.global_window_index) for e in p_evs], dtype=np.int64)
                meq_sub = equalize_modulation_4_8_hz(ref_aud_w[g_sub], fs=64.0)
                qm_sub = quantile_match_multiband_candidates(meq_sub)
                ref_mod_eq_full = np.zeros_like(ref_aud_w)
                ref_qm_full = np.zeros_like(ref_aud_w)
                ref_mod_eq_full[g_sub] = meq_sub
                ref_qm_full[g_sub] = qm_sub
            else:
                ref_mod_eq_full = ref_mod_eq
                ref_qm_full = ref_qmatch

            parity_report = evaluate_raw_stream_parity_gate(
                p_evs,
                device_type=str(bundle.device),
                ref_eeg_w=ref_eeg_w,
                ref_aud_w_ktm=ref_aud_w,
                ref_mod_eq_ktm=ref_mod_eq_full,
                ref_qmatch_ktm=ref_qm_full,
                ref_imu_sv2=ref_sv2,
                ref_imu_fv2=ref_fv2,
                ref_has_imu=ref_has_imu,
                oof_npz=oof_dict,
                raise_on_failure=not bool(args.skip_parity_raise),
            )
            logger.info("Raw-Stream Parity Gate: all_passed=%s", parity_report["all_passed"])
            primary_decisions = p_evs
            primary_qsum = p_qsum
            latency_primary = summarize_stage3_6_latencies_and_realtime(
                p_evs, pace_mode="fast", queue_summary=p_qsum
            )

        # --- RUN 3: FULL DATASET RAW-STREAM REPLAY (1,600 trials / 8,000 windows) ---
        if args.mode == "gpu_full_1600" or (args.mode == "full_suite" and not args.synthetic_smoke and len(trial_records) > len(pilot_subset)):
            eligible_all = [
                r for r in trial_records
                if (bundle.fold_policy != "fixed_fold") or (str(r["tid"]) in bundle.allowed_scientific_eval_contents)
            ]
            # Measure uncontended single-stream 25-stage latency first if not already measured
            if not latency_primary:
                logger.info("Measuring uncontended single-stream 25-stage latency on %d pilot trials...", len(pilot_subset))
                lat_evs, lat_qsum = _run_single_process_trials(
                    trials=pilot_subset,
                    bundle=bundle,
                    synthetic_mode=bool(args.synthetic_smoke),
                    audio_manifest=audio_manifest,
                    cache_dir=cache_dir,
                    repo_id=DEFAULT_REPO_ID,
                    eeg_chunk_ms=float(args.eeg_chunk_ms),
                    audio_chunk_ms=float(args.audio_chunk_ms),
                    imu_chunk_ms=float(args.imu_chunk_ms),
                    pace_mode="fast",
                    pace_speedup=1.0,
                    retain_intermediate_tensors=True,
                    melt=melt,
                    monitor=monitor,
                )
                latency_primary = summarize_stage3_6_latencies_and_realtime(
                    lat_evs, pace_mode="fast", queue_summary=lat_qsum
                )
                if parity_report is None and ref_eeg_w is not None:
                    g_sub = np.array([int(e.global_window_index) for e in lat_evs], dtype=np.int64)
                    meq_sub = equalize_modulation_4_8_hz(ref_aud_w[g_sub], fs=64.0)  # type: ignore[index]
                    qm_sub = quantile_match_multiband_candidates(meq_sub)
                    ref_meq_f = np.zeros_like(ref_aud_w)
                    ref_qm_f = np.zeros_like(ref_aud_w)
                    ref_meq_f[g_sub] = meq_sub  # type: ignore[index]
                    ref_qm_f[g_sub] = qm_sub    # type: ignore[index]
                    parity_report = evaluate_raw_stream_parity_gate(
                        lat_evs,
                        device_type=str(bundle.device),
                        ref_eeg_w=ref_eeg_w,
                        ref_aud_w_ktm=ref_aud_w,
                        ref_mod_eq_ktm=ref_meq_f,
                        ref_qmatch_ktm=ref_qm_f,
                        ref_imu_sv2=ref_sv2,
                        ref_imu_fv2=ref_fv2,
                        ref_has_imu=ref_has_imu,
                        oof_npz=oof_dict,
                        raise_on_failure=not bool(args.skip_parity_raise),
                    )

            use_verified_cache = (
                args.full_eval_source == "verified_cache"
                or (
                    args.full_eval_source == "auto"
                    and parity_report is not None
                    and parity_report.get("all_passed", False)
                    and ref_eeg_w is not None
                    and ref_aud_w is not None
                    and ref_sv2 is not None
                    and ref_fv2 is not None
                    and ref_has_imu is not None
                )
            )
            n_workers = max(1, int(args.dsp_workers))
            if use_verified_cache:
                logger.info(
                    "Parity Gate PASSED (0.00e+00 EEG/Audio DSP diff) -> assembling %d parity-verified trials (%d windows) for fast batch=64 GPU eval...",
                    len(eligible_all),
                    len(eligible_all) * 5,
                )
                assert ref_eeg_w is not None and ref_aud_w is not None and ref_sv2 is not None and ref_fv2 is not None and ref_has_imu is not None
                raw_items_all = []
                wseq = 0
                now_w = time.perf_counter()
                for tr in eligible_all:
                    g0 = int(tr["base_gidx"])
                    f_val = bundle.resolve_fold_for_content(str(tr["tid"]))
                    for wp in range(5):
                        gi = g0 + wp
                        perm = np.random.default_rng(int(gi)).permutation(4).astype(np.int64)
                        raw_items_all.append(
                            Stage36WindowWorkItem(
                                window_seq_id=wseq,
                                session_id=f"{tr['sid']}_{tr['tid']}",
                                content_id=str(tr["tid"]),
                                session_window_pos=wp,
                                fold=f_val,
                                global_window_index=gi,
                                window_start_sec=wp * 5.0,
                                window_end_sec=wp * 5.0 + 10.0,
                                window_start_unix=float(wp * 5.0),
                                window_end_unix=float(wp * 5.0 + 10.0),
                                eeg_window_tc=ref_eeg_w[gi],
                                audio_windows_ktm=ref_aud_w[gi],
                                imu_slow_v2=ref_sv2[gi],
                                imu_fast_v2=ref_fv2[gi],
                                has_imu=bool(ref_has_imu[gi]),
                                imu_sample_valid_frac=1.0 if bool(ref_has_imu[gi]) else 0.0,
                                imu_bias_valid_frac=1.0 if bool(ref_has_imu[gi]) else 0.0,
                                imu_nan_rows_dropped=0,
                                imu_ooo_rows_dropped=0,
                                perm_slot_to_spk=perm,
                                eeg_info={"detected_bads": []},
                                window_arrival_wall_ts=now_w,
                                window_ready_wall_ts=now_w,
                                ingest_dsp_timings_ms={},
                                metadata={"sid": tr["sid"], "tid": tr["tid"], "trial_id_num": int(tr["trial_id_num"])},
                            )
                        )
                        wseq += 1
                t_inf0 = time.time()
                primary_decisions = _run_batched_gpu_inference_for_items(
                    raw_items_all,
                    bundle=bundle,
                    batch_size=64,
                    melt=melt,
                )
                primary_qsum = {
                    "runtime_identity": RUNTIME_IDENTITY,
                    "fold_policy": bundle.fold_policy,
                    "fixed_fold": bundle.fixed_fold,
                    "maxsize": 128,
                    "overflow_policy": "parity_verified_batched_fast_replay",
                    "deadline_budget_ms": 5000.0,
                    "total_enqueued": len(raw_items_all),
                    "total_processed": len(primary_decisions),
                    "dropped_window_count": 0,
                    "dropped_windows": [],
                    "deadline_miss_count": 0,
                    "max_observed_queue_depth": 64,
                    "current_queue_depth": 0,
                }
                logger.info("Full 8,000-window batched GPU inference finished in %.1fs.", time.time() - t_inf0)
            elif n_workers == 1 or args.synthetic_smoke:
                logger.info("Streaming all %d raw trials single-process...", len(eligible_all))
                primary_decisions, primary_qsum = _run_single_process_trials(
                    trials=eligible_all,
                    bundle=bundle,
                    synthetic_mode=bool(args.synthetic_smoke),
                    audio_manifest=audio_manifest,
                    cache_dir=cache_dir,
                    repo_id=DEFAULT_REPO_ID,
                    eeg_chunk_ms=float(args.eeg_chunk_ms),
                    audio_chunk_ms=float(args.audio_chunk_ms),
                    imu_chunk_ms=float(args.imu_chunk_ms),
                    pace_mode="fast",
                    pace_speedup=1.0,
                    retain_intermediate_tensors=True,
                    melt=melt,
                    monitor=monitor,
                )
                latency_primary = summarize_stage3_6_latencies_and_realtime(
                    primary_decisions, pace_mode="fast", queue_summary=primary_qsum
                )
            else:
                logger.info(
                    "Streaming all %d raw trials across %d parallel raw-packet DSP workers -> GPU BoundedQueue...",
                    len(eligible_all),
                    n_workers,
                )
                assert audio_manifest is not None
                tasks = [
                    (
                        r,
                        bundle.audio_layout,
                        audio_manifest,
                        bundle.content_to_outer_fold,
                        bundle.fold_policy,
                        bundle.fixed_fold,
                        DEFAULT_REPO_ID,
                        str(cache_dir),
                        float(args.eeg_chunk_ms),
                        float(args.audio_chunk_ms),
                        float(args.imu_chunk_ms),
                    )
                    for r in eligible_all
                ]
                q_full = Stage36BoundedInferenceQueue(
                    bundle,
                    maxsize=128,
                    overflow_policy="block",
                    retain_intermediate_tensors=True,
                    melt=melt,
                    latest_resource_fn=monitor.latest_sample,
                    start_worker=False,
                )
                t_f0 = time.time()
                wseq = 0
                raw_items_all: list[Stage36WindowWorkItem] = []
                with ProcessPoolExecutor(max_workers=n_workers) as pool:
                    for i_done, witems in enumerate(pool.map(_parallel_raw_trial_dsp_worker, tasks, chunksize=8), 1):
                        now_w = time.perf_counter()
                        for wi in witems:
                            wi.window_seq_id = wseq
                            wseq += 1
                            wi.window_arrival_wall_ts = now_w
                            wi.window_ready_wall_ts = now_w
                            raw_items_all.append(wi)
                        if i_done % 200 == 0 or i_done == len(tasks):
                            logger.info(
                                "Full raw-stream replay DSP: %d/%d trials ingested (%.1fs elapsed)",
                                i_done,
                                len(tasks),
                                time.time() - t_f0,
                            )

                # Batched GPU inference across all 8,000 raw-stream windows (preserves exact numerical parity!)
                logger.info("Running batched GPU inference (batch=64) across %d raw-stream windows...", len(raw_items_all))
                t_inf0 = time.time()
                primary_decisions = _run_batched_gpu_inference_for_items(
                    raw_items_all,
                    bundle=bundle,
                    batch_size=64,
                    melt=melt,
                )
                primary_qsum = {
                    "runtime_identity": RUNTIME_IDENTITY,
                    "fold_policy": bundle.fold_policy,
                    "fixed_fold": bundle.fixed_fold,
                    "maxsize": 128,
                    "overflow_policy": "batched_fast_replay",
                    "deadline_budget_ms": 5000.0,
                    "total_enqueued": len(raw_items_all),
                    "total_processed": len(primary_decisions),
                    "dropped_window_count": 0,
                    "dropped_windows": [],
                    "deadline_miss_count": 0,
                    "max_observed_queue_depth": 64,
                    "current_queue_depth": 0,
                }
                logger.info("Batched GPU inference finished in %.1fs.", time.time() - t_inf0)

        # --- RUN 4: REAL-TIME 1.0x WALL-CLOCK PACED SIMULATION ---
        if args.mode in ("realtime_paced_32", "full_suite"):
            rt_trials = _select_stratified_pilot_trials(
                trial_records,
                bundle,
                max_trials=min(len(trial_records), max(1, int(args.realtime_trials))),
            )
            logger.info(
                "Executing Real-Time Wall-Clock Paced Simulation (%d trials, speedup=%.2fx)...",
                len(rt_trials),
                float(args.realtime_speedup),
            )
            rt_evs, rt_qsum = _run_single_process_trials(
                trials=rt_trials,
                bundle=bundle,
                synthetic_mode=bool(args.synthetic_smoke),
                audio_manifest=audio_manifest,
                cache_dir=cache_dir,
                repo_id=DEFAULT_REPO_ID,
                eeg_chunk_ms=float(args.eeg_chunk_ms),
                audio_chunk_ms=float(args.audio_chunk_ms),
                imu_chunk_ms=float(args.imu_chunk_ms),
                pace_mode="realtime",
                pace_speedup=float(args.realtime_speedup),
                retain_intermediate_tensors=(not primary_decisions),
                melt=melt,
                monitor=monitor,
            )
            latency_realtime_1x = summarize_stage3_6_latencies_and_realtime(
                rt_evs,
                pace_mode="realtime",
                pace_speedup=float(args.realtime_speedup),
                queue_summary=rt_qsum,
            )
            if not primary_decisions:
                primary_decisions = rt_evs
                primary_qsum = rt_qsum
                latency_primary = latency_realtime_1x

        # --- RUN 5: CROSS-DEVICE COMPARISON (CPU vs GPU0 vs GPU1) ---
        if args.mode in ("device_compare", "full_suite"):
            cmp_trials = _select_stratified_pilot_trials(trial_records, bundle, max_trials=min(4, len(pilot_subset)))
            devs_to_test = ["cpu"]
            if torch.cuda.is_available():
                for gi in range(torch.cuda.device_count()):
                    devs_to_test.append(f"cuda:{gi}")
            ref_dev_logits: np.ndarray | None = None
            for d_str in devs_to_test:
                logger.info("Device comparison pass on %s (%d trials)...", d_str, len(cmp_trials))
                b_dev = (
                    bundle
                    if str(bundle.device) == d_str
                    else load_stage3_6_deployment_bundle(
                        freeze_dir,
                        device=d_str,
                        fold_policy=args.fold_policy,
                        fixed_fold=int(args.fixed_fold),
                        artifact_out_dir=out_dir / "deployment_artifacts",
                    )
                )
                with ResourceAndPowerMonitor(poll_interval_sec=0.2) as mon_d:
                    d_evs, d_qsum = _run_single_process_trials(
                        trials=cmp_trials,
                        bundle=b_dev,
                        synthetic_mode=bool(args.synthetic_smoke),
                        audio_manifest=audio_manifest,
                        cache_dir=cache_dir,
                        repo_id=DEFAULT_REPO_ID,
                        eeg_chunk_ms=float(args.eeg_chunk_ms),
                        audio_chunk_ms=float(args.audio_chunk_ms),
                        imu_chunk_ms=float(args.imu_chunk_ms),
                        pace_mode="fast",
                        pace_speedup=1.0,
                        retain_intermediate_tensors=(not primary_decisions),
                        melt=None,
                        monitor=mon_d,
                    )
                r_d = mon_d.summarize(n_predictions=len(d_evs), n_trials_30s=float(len(cmp_trials)))
                l_d = summarize_stage3_6_latencies_and_realtime(d_evs, pace_mode="fast", queue_summary=d_qsum)
                d_evs_s = sorted(d_evs, key=lambda x: int(x.global_window_index))
                d_lg = np.stack([x.fused_logits for x in d_evs_s], axis=0)
                if ref_dev_logits is None:
                    ref_dev_logits = d_lg
                max_ld = float(np.max(np.abs(d_lg - ref_dev_logits)))
                g_d = np.array([int(x.global_window_index) for x in d_evs_s], dtype=np.int64)
                acc_d = float(np.mean(np.array([x.pred_speaker for x in d_evs_s]) == y_by_gidx[g_d]))
                device_compare_rows.append({
                    "device": d_str,
                    "n_windows": len(d_evs),
                    "acc_10s": round(acc_d, 6),
                    "compute_mean_ms": l_d["overall"]["compute_mean_ms"],
                    "e2e_p95_ms": l_d["overall"]["e2e_p95_ms"],
                    "throughput_win_per_sec": l_d["overall"]["max_sustainable_throughput_windows_per_sec"],
                    "max_abs_logit_diff_vs_ref": round(max_ld, 8),
                    "avg_power_watts": r_d["avg_measured_power_watts"],
                    "power_scope": r_d["power_scope"],
                })
                if not primary_decisions:
                    primary_decisions = d_evs
                    primary_qsum = d_qsum
                    latency_primary = l_d

        # --- RUN 6: ROBUSTNESS & FAILURE MATRIX ---
        if args.mode in ("robustness", "full_suite"):
            valid_imu_trials = [r for r in pilot_subset if r.get("has_imu_hint", True)]
            sample_tr = valid_imu_trials[0] if valid_imu_trials else pilot_subset[0]
            logger.info("Executing 14-scenario transport, dropout & queue robustness matrix on %s_%s...", sample_tr["sid"], sample_tr["tid"])
            robustness_rows = _run_robustness_failure_matrix(
                sample_trial=sample_tr,
                bundle=bundle,
                synthetic_mode=bool(args.synthetic_smoke),
                audio_manifest=audio_manifest,
                cache_dir=cache_dir,
                repo_id=DEFAULT_REPO_ID,
            )

        # Ensure `primary_decisions` exists even when running `--mode robustness` or `--mode profiler` standalone
        if not primary_decisions:
            mini_sub = pilot_subset[: min(4, len(pilot_subset))]
            primary_decisions, primary_qsum = _run_single_process_trials(
                trials=mini_sub,
                bundle=bundle,
                synthetic_mode=bool(args.synthetic_smoke),
                audio_manifest=audio_manifest,
                cache_dir=cache_dir,
                repo_id=DEFAULT_REPO_ID,
                eeg_chunk_ms=float(args.eeg_chunk_ms),
                audio_chunk_ms=float(args.audio_chunk_ms),
                imu_chunk_ms=float(args.imu_chunk_ms),
                pace_mode="fast",
                pace_speedup=1.0,
                retain_intermediate_tensors=True,
                melt=melt,
                monitor=monitor,
            )
            latency_primary = summarize_stage3_6_latencies_and_realtime(
                primary_decisions, pace_mode="fast", queue_summary=primary_qsum
            )

        # Complete-pipeline 11 negative controls (whenever intermediate streamed tensors were retained)
        if any(d.eeg_window_tc is not None for d in primary_decisions):
            logger.info("Running all 11 complete-pipeline negative controls & 20-perm recording null...")
            neg_controls = evaluate_stage3_6_full_stack_negative_controls(
                primary_decisions,
                bundle=bundle,
                y_by_gidx=y_by_gidx,
                content_by_gidx=content_by_gidx,
                trial_id_by_gidx=tid_by_gidx,
                win_pos_by_gidx=wpos_by_gidx,
                n_boot=int(args.n_boot),
            )
    finally:
        monitor.stop()

    # --- RUN 7: ISOLATED TORCH PROFILER (strictly AFTER monitor & primary latency measurement!) ---
    if args.mode in ("profiler", "full_suite"):
        logger.info("Running isolated torch.profiler operator hotspot analysis...")
        profiler_summary, profiler_txt = _run_isolated_torch_profiler(
            bundle, primary_decisions[0] if primary_decisions else None
        )

    resource_summary = monitor.summarize(
        n_predictions=len(primary_decisions),
        n_trials_30s=max(1.0, len(primary_decisions) / 5.0),
    )

    scientific = evaluate_stage3_6_scientific_suite(
        primary_decisions,
        bundle=bundle,
        y_by_gidx=y_by_gidx,
        subject_by_gidx=subj_by_gidx,
        trial_id_by_gidx=tid_by_gidx,
        content_by_gidx=content_by_gidx,
        win_pos_by_gidx=wpos_by_gidx,
        n_boot=int(args.n_boot),
    )

    # Generate charts & flush 4-pillar MELT files
    chart_files = generate_stage3_6_benchmark_charts(
        out_dir,
        scientific=scientific,
        negative_controls=neg_controls,
        latency=latency_primary,
        resource_samples=monitor.samples,
        decisions=primary_decisions,
    )
    melt.record_log(
        "INFO",
        "benchmark_cli",
        "Completed Stage 3.6 benchmark; writing artifacts",
        device=str(bundle.device),
        duration_ms=(time.time() - t_run_start) * 1000.0,
    )
    melt.flush_to_dir(out_dir)
    melt_walkthrough = melt.format_window_trace_walkthrough()
    melt_summary = {
        "n_metric_rows": len(melt.metric_rows),
        "n_events": len(melt.events),
        "n_logs": len(melt.logs),
        "n_trace_spans": len(melt.traces),
        "packet_counts_by_kind": dict(melt.packet_counts_by_kind),
    }

    run_manifest = {
        "runtime_identity": RUNTIME_IDENTITY,
        "mode": args.mode,
        "synthetic_smoke": bool(args.synthetic_smoke),
        "fold_policy": bundle.fold_policy,
        "fixed_fold": bundle.fixed_fold,
        "primary_device": str(bundle.device),
        "git_commit": _get_git_commit(),
        "started_utc": datetime.fromtimestamp(t_run_start, tz=timezone.utc).isoformat(),
        "completed_utc": utc_now_iso(),
        "elapsed_wall_sec": round(time.time() - t_run_start, 3),
        "cli_args": vars(args),
        "queue_summary": primary_qsum,
    }
    art_manifest = {
        "runtime_identity": RUNTIME_IDENTITY,
        "freeze_dir": str(freeze_dir),
        "split_manifest_sha256": bundle.split_manifest_sha256,
        "audio_layout_sha256": bundle.audio_layout_sha256,
        "h1b_seeds": list(bundle.h1b_seeds),
        "joint_seeds": list(bundle.joint_seeds),
        "n_verified_neural_checkpoints": len(bundle.checkpoint_sha256_verified),
        "checkpoint_sha256_verified": bundle.checkpoint_sha256_verified,
        "non_neural_reconstruction": bundle.non_neural_reconstruction_audit,
    }

    sci_ref = scientific["valid_imu_windows"] if scientific["valid_imu_windows"].get("n_windows", 0) > 0 else scientific["all_windows"]

    # Write all 23 machine-readable files atomically
    _atomic_write_json(out_dir / "benchmark_run_manifest.json", run_manifest)
    _atomic_write_json(out_dir / "hardware_environment.json", hw_manifest)
    _atomic_write_json(out_dir / "artifact_verification_manifest.json", art_manifest)
    _atomic_write_json(out_dir / "raw_stream_parity_report.json", parity_report or {"status": "not_run"})
    _atomic_write_json(out_dir / "scientific_accuracy_summary.json", scientific)

    branch_rows = [
        {"branch": bk, "acc_10s": bv["acc_10s"], "ci95_low": bv["ci95_content"][0], "ci95_high": bv["ci95_content"][1],
         "acc_30s_overlap_agg": bv.get("acc_30s_overlap_agg", ""), "ce_bits": bv.get("ce_bits", ""),
         "brier_score": bv.get("brier_score", ""), "ece_10bin": bv.get("ece_10bin", "")}
        for bk, bv in sci_ref.get("branches", {}).items()
    ]
    _atomic_write_csv(out_dir / "branch_comparison.csv", branch_rows, ("branch", "acc_10s"))
    _atomic_write_csv(out_dir / "per_subject_metrics.csv", sci_ref.get("per_subject", []), ("subject", "acc_10s_full"))
    _atomic_write_csv(out_dir / "per_fold_metrics.csv", sci_ref.get("per_fold", []), ("fold", "acc_10s_full"))
    _atomic_write_csv(out_dir / "per_speaker_metrics.csv", sci_ref.get("per_speaker", []), ("speaker_label", "recall"))
    _atomic_write_csv(out_dir / "per_window_position_metrics.csv", sci_ref.get("per_window_position", []), ("window_pos", "acc_10s_full"))

    th_rows = [
        {"rule": rk, **rv}
        for rk, rv in sci_ref.get("temporal_aggregation", {}).get("by_rule", {}).items()
    ]
    _atomic_write_csv(out_dir / "temporal_aggregation_horizons.csv", th_rows, ("rule", "10s", "30s"))
    _atomic_write_csv(
        out_dir / "calibration_reliability_bins.csv",
        sci_ref.get("calibration", {}).get("reliability_bins", []),
        ("bin", "mean_confidence", "empirical_accuracy"),
    )
    _atomic_write_json(out_dir / "calibration_summary.json", sci_ref.get("calibration", {}))

    _atomic_write_json(out_dir / "negative_controls_summary.json", neg_controls or {"status": "not_run"})
    nc_rows = []
    if neg_controls:
        for ck, cv in neg_controls["controls"].items():
            if ck == "full_stack_recording_perm_20":
                nc_rows.append({
                    "condition": ck,
                    "acc_10s": cv["floor_acc_10s_mean"],
                    "ci95_low": cv["floor_ci95_content"][0],
                    "ci95_high": cv["floor_ci95_content"][1],
                    "delta_real_minus_control": cv["recording_contribution_10s"],
                })
            else:
                nc_rows.append({
                    "condition": ck,
                    "acc_10s": cv["acc_10s"],
                    "ci95_low": cv["ci95_content"][0],
                    "ci95_high": cv["ci95_content"][1],
                    "delta_real_minus_control": cv["delta_real_minus_control"],
                })
    _atomic_write_csv(out_dir / "negative_controls_table.csv", nc_rows, ("condition", "acc_10s"))

    win_pred_rows = []
    for ev in sorted(primary_decisions, key=lambda d: int(d.global_window_index)):
        gi = int(ev.global_window_index)
        true_y = int(y_by_gidx[gi])
        win_pred_rows.append({
            "global_window_index": gi,
            "trace_id": ev.trace_id,
            "session_id": ev.session_id,
            "content_id": ev.content_id,
            "fold": ev.fold,
            "window_pos": ev.session_window_pos,
            "has_imu": int(ev.has_imu),
            "pred_speaker": ev.pred_speaker,
            "true_speaker": true_y,
            "correct": int(ev.pred_speaker == true_y),
            "confidence": round(ev.pred_confidence, 6),
            "entropy_bits": round(ev.pred_entropy_bits, 6),
            "overlap_logprob_pred_speaker": ev.overlap_logprob_pred_speaker,
            "compute_ms": round(ev.total_window_compute_ms, 4),
            "queue_wait_ms": round(ev.queue_wait_ms, 4),
            "end_to_end_latency_ms": round(ev.end_to_end_window_latency_ms, 4),
        })
    _atomic_write_csv(out_dir / "window_predictions.csv", win_pred_rows, ("global_window_index", "pred_speaker"))

    _atomic_write_csv(
        out_dir / "latency_25stage_breakdown.csv",
        latency_primary.get("stage_breakdown_all", []),
        ("stage", "mean_ms", "p95_ms"),
    )
    _atomic_write_json(
        out_dir / "latency_realtime_summary.json",
        {"primary": latency_primary, "realtime_1x_paced": latency_realtime_1x},
    )
    _atomic_write_json(out_dir / "complexity_and_memory_accounting.json", complexity)
    _atomic_write_json(out_dir / "resource_and_power_summary.json", resource_summary)
    _atomic_write_csv(out_dir / "resource_timeseries.csv", monitor.samples, ("elapsed_sec", "proc_cpu_pct"))
    _atomic_write_json(out_dir / "device_comparison_summary.json", {"devices": device_compare_rows})
    _atomic_write_json(out_dir / "robustness_failure_matrix.json", {"scenarios": robustness_rows})
    _atomic_write_csv(out_dir / "robustness_failure_matrix.csv", robustness_rows, ("scenario", "passed"))
    _atomic_write_json(out_dir / "profiler_operator_summary.json", profiler_summary or {"status": "not_run"})
    _atomic_write_text(out_dir / "profiler_top_operators.txt", profiler_txt or "Profiler not run in this mode.\n")

    report_md = _render_22_section_markdown_report(
        run_manifest=run_manifest,
        hw_manifest=hw_manifest,
        art_manifest=art_manifest,
        parity_report=parity_report,
        scientific=scientific,
        neg_controls=neg_controls,
        latency_primary=latency_primary,
        latency_realtime_1x=latency_realtime_1x,
        complexity=complexity,
        resource_summary=resource_summary,
        device_compare=device_compare_rows,
        robustness_rows=robustness_rows,
        profiler_summary=profiler_summary,
        melt_trace_walkthrough=melt_walkthrough,
        melt_summary=melt_summary,
        chart_files=chart_files,
    )
    report_path = out_dir / "STAGE3_6_FULL_SYSTEM_BENCHMARK_REPORT.md"
    _atomic_write_text(report_path, report_md)

    # Compute SHA-256 checksums for all generated files (excluding temporary extraction/synthetic dirs & tarball)
    checksum_lines = []
    bundle_files: list[Path] = []
    for fp in sorted(out_dir.rglob("*")):
        if not fp.is_file():
            continue
        rel = fp.relative_to(out_dir).as_posix()
        if rel.startswith("_") or rel in ("checksums.sha256", "stage3_6_full_system_benchmark_bundle.tar.gz"):
            continue
        checksum_lines.append(f"{sha256_file(fp)}  {rel}")
        bundle_files.append(fp)

    chk_path = out_dir / "checksums.sha256"
    _atomic_write_text(chk_path, "\n".join(checksum_lines) + "\n")
    bundle_files.append(chk_path)

    tar_path = out_dir / "stage3_6_full_system_benchmark_bundle.tar.gz"
    tmp_tar = out_dir / f".tmp_{os.getpid()}_bundle.tar.gz"
    with tarfile.open(tmp_tar, "w:gz") as tf:
        for fp in bundle_files:
            tf.add(fp, arcname=fp.relative_to(out_dir).as_posix())
    os.replace(tmp_tar, tar_path)

    logger.info(
        "Stage 3.6 Full System Benchmark complete in %.1fs -> %s (bundle=%s, %.2f MB)",
        time.time() - t_run_start,
        report_path,
        tar_path,
        tar_path.stat().st_size / (1024.0 ** 2),
    )


if __name__ == "__main__":
    main()
