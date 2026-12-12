"""Audit MAESTRO audio-device timestamp metadata and fallback usage across all trials.

Downloads/reads ONLY the tiny `metadata/` and `media/timing/` JSON files (no EEG parquet
or audio wav downloads required) to validate whether `abs_time_pad` uses explicit, consistent
physical device start timestamps before committing to full 5-fold H1b-Causal training.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import logging
from pathlib import Path
import sys
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data.dataset_access import fetch_json_file  # noqa: E402
from src.data.hf_streaming import DEFAULT_REPO_ID, get_default_cache_dir  # noqa: E402
from src.data.trial_loader import load_metadata_bundle, load_timing_json  # noqa: E402
from src.synchronization.clock_alignment import get_audio_device_start_unix  # noqa: E402
from src.synchronization.timing_parser import parse_timing_json  # noqa: E402

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("audit_audio_timestamps")


def _summarize_ms(vals: list[float]) -> dict[str, float | int]:
    if not vals:
        return {"count": 0}
    arr = np.asarray(vals, dtype=np.float64) * 1000.0
    return {
        "count": int(arr.size),
        "min_ms": round(float(np.min(arr)), 3),
        "p05_ms": round(float(np.percentile(arr, 5)), 3),
        "median_ms": round(float(np.median(arr)), 3),
        "mean_ms": round(float(np.mean(arr)), 3),
        "p95_ms": round(float(np.percentile(arr, 95)), 3),
        "max_ms": round(float(np.max(arr)), 3),
        "std_ms": round(float(np.std(arr)), 3),
        "frac_abs_gt_10ms": round(float(np.mean(np.abs(arr) > 10.0)), 4),
        "frac_abs_gt_50ms": round(float(np.mean(np.abs(arr) > 50.0)), 4),
    }


def _load_one_timing(args_t: tuple[str, str, str, Path]) -> tuple[str, str, dict[str, Any]]:
    sid, tid, repo_id, cdir = args_t
    return sid, tid, load_timing_json(sid, tid, repo_id=repo_id, cache_dir=cdir)


def audit_audio_timestamps(
    *,
    subjects: list[str] | None = None,
    repo_id: str = DEFAULT_REPO_ID,
    cache_dir: str | Path | None = None,
    num_workers: int = 8,
) -> dict[str, Any]:
    cdir = get_default_cache_dir(cache_dir)
    meta = load_metadata_bundle(repo_id=repo_id, cache_dir=cdir)
    trials_df = meta["trials"]
    if "kind" in trials_df.columns:
        trials_df = trials_df[trials_df["kind"] == "main"].reset_index(drop=True)
    audio_layout = meta.get("audio_layout") or fetch_json_file(
        "metadata/audio_layout.json", repo_id=repo_id, cache_dir=cdir
    )
    attendable = sorted(
        [spk for spk in audio_layout["speakers"] if spk.get("attendable", True)],
        key=lambda x: int(x["speaker"]),
    )

    subj_list = list(subjects) if subjects else [f"S{i:02d}" for i in range(1, 17)]
    pairs = [(sid, str(row["trial_id"]), repo_id, cdir) for sid in subj_list for _, row in trials_df.iterrows()]
    logger.info("Auditing audio-device timestamps across %d (subject, trial) pairs...", len(pairs))

    results: list[tuple[str, str, dict[str, Any]]] = []
    if num_workers > 1:
        with ThreadPoolExecutor(max_workers=int(num_workers)) as pool:
            results = list(pool.map(_load_one_timing, pairs))
    else:
        results = [_load_one_timing(p) for p in pairs]

    fallback_counts_by_spk: dict[str, int] = {str(int(s["speaker"])): 0 for s in attendable}
    explicit_counts_by_spk: dict[str, int] = {str(int(s["speaker"])): 0 for s in attendable}
    offsets_anchor_by_spk: dict[str, list[float]] = {str(int(s["speaker"])): [] for s in attendable}
    offsets_audio_t0_by_spk: dict[str, list[float]] = {str(int(s["speaker"])): [] for s in attendable}
    overlap_secs: list[float] = []
    dev_ids_seen_by_spk: dict[str, set[str]] = {str(int(s["speaker"])): set() for s in attendable}

    # Track per-trial relative spread between speaker start timestamps (max - min)
    inter_device_spread_sec: list[float] = []
    n_trials_with_any_fallback = 0
    n_trials_with_overlap_lt_30s = 0
    example_rows: list[dict[str, Any]] = []

    for idx, (sid, tid, raw_tj) in enumerate(results):
        tinfo = parse_timing_json(raw_tj)
        overlap_secs.append(float(tinfo.overlap_sec))
        if tinfo.overlap_sec < 30.0 - 1e-6:
            n_trials_with_overlap_lt_30s += 1

        trial_starts: list[float] = []
        any_fb = False
        ex_spks: dict[str, Any] = {}
        for spk in attendable:
            spk_n = int(spk["speaker"])
            spk_k = str(spk_n)
            dev_id = spk.get("device")
            dev_ids_seen_by_spk[spk_k].add(str(dev_id))
            audio_t0, used_fb = get_audio_device_start_unix(dev_id, tinfo)
            if used_fb:
                fallback_counts_by_spk[spk_k] += 1
                any_fb = True
            else:
                explicit_counts_by_spk[spk_k] += 1
            off_anchor = float(audio_t0 - tinfo.anchor_unix)
            off_t0 = float(audio_t0 - tinfo.audio_t0_unix)
            offsets_anchor_by_spk[spk_k].append(off_anchor)
            offsets_audio_t0_by_spk[spk_k].append(off_t0)
            trial_starts.append(audio_t0)
            if idx < 5:
                ex_spks[spk_k] = {
                    "dev_id": dev_id,
                    "used_fallback": used_fb,
                    "offset_vs_anchor_ms": round(off_anchor * 1000.0, 3),
                    "offset_vs_audio_t0_ms": round(off_t0 * 1000.0, 3),
                }
        if any_fb:
            n_trials_with_any_fallback += 1
        if trial_starts:
            inter_device_spread_sec.append(float(max(trial_starts) - min(trial_starts)))
        if idx < 5:
            example_rows.append({
                "sid": sid,
                "tid": tid,
                "anchor_unix": tinfo.anchor_unix,
                "overlap_sec": round(float(tinfo.overlap_sec), 4),
                "speakers": ex_spks,
            })

    summary = {
        "n_subjects": len(subj_list),
        "n_trials_audited": len(results),
        "n_trials_with_any_fallback": n_trials_with_any_fallback,
        "n_trials_with_overlap_lt_30s": n_trials_with_overlap_lt_30s,
        "overlap_sec_min": round(float(min(overlap_secs)), 4) if overlap_secs else None,
        "overlap_sec_max": round(float(max(overlap_secs)), 4) if overlap_secs else None,
        "device_ids_by_speaker": {k: sorted(v) for k, v in dev_ids_seen_by_spk.items()},
        "explicit_counts_by_speaker": explicit_counts_by_spk,
        "fallback_counts_by_speaker": fallback_counts_by_spk,
        "offset_vs_anchor_ms_by_speaker": {k: _summarize_ms(v) for k, v in offsets_anchor_by_spk.items()},
        "offset_vs_audio_t0_ms_by_speaker": {k: _summarize_ms(v) for k, v in offsets_audio_t0_by_spk.items()},
        "inter_device_spread_ms": _summarize_ms(inter_device_spread_sec),
        "examples": example_rows,
    }
    return summary


def main() -> None:
    p = argparse.ArgumentParser(description="Audit MAESTRO audio-device timestamp metadata across trials.")
    p.add_argument("--subjects", nargs="+", default=None)
    p.add_argument("--repo-id", default=DEFAULT_REPO_ID)
    p.add_argument("--cache-dir", default=None)
    p.add_argument("--num-workers", type=int, default=8)
    p.add_argument("--out-json", default=None)
    args = p.parse_args()

    res = audit_audio_timestamps(
        subjects=args.subjects,
        repo_id=args.repo_id,
        cache_dir=args.cache_dir,
        num_workers=args.num_workers,
    )
    txt = json.dumps(res, indent=2)
    if args.out_json:
        out_p = Path(args.out_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(txt, encoding="utf-8")
        logger.info("Saved timestamp audit JSON -> %s", out_p)
    print(txt)


if __name__ == "__main__":
    main()
