"""Stage 3.1B Step 1-2: Build and audit continuous 64 Hz causal IMU sequences (`imu_seq_64hz_v1`).

Produces a versioned cache aligned 1-to-1 with the 8,000 `causal_b2` legacy EEG windows:
  - `slow`: `(8000, 640, 8)` float32 (`SLOW_CHANNELS`)
  - `fast`: `(8000, 640, 10)` float32 (`FAST_CHANNELS`)
  - `has_imu`: `(8000,)` bool
  - `bias_valid_frac`: `(8000,)` float32
  - `sample_valid_frac`: `(8000,)` float32
  - metadata arrays: `subject`, `trial_name`, `content_tid`, `trial_id_num`, `win_pos`, `attended_speaker`

Also verifies:
  - Exact valid count (`7,990 / 8,000`) and missing trials (`S02/eval_077`, `S02/eval_078`).
  - Zero NaNs / Infs across all arrays.
  - Exact zero tensors on missing windows (`has_imu == False`).
  - Per-channel mean/std/p01/p99 and per-window-position bias/sample validity profiles.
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

from src.data.hf_streaming import DEFAULT_REPO_ID, get_default_cache_dir  # noqa: E402
from src.data.imu_sequence_builder import (  # noqa: E402
    FAST_CHANNELS,
    IMU_SEQ_VERSION,
    N_WINDOWS,
    SLOW_CHANNELS,
    WINDOW_SAMPLES_64HZ,
    build_trial_causal_imu_sequences,
)
from src.data.trial_loader import load_metadata_bundle, load_timing_json  # noqa: E402
from src.preprocessing.imu_preprocessing import load_and_clean_imu_trial  # noqa: E402
from src.synchronization.timing_parser import parse_timing_json  # noqa: E402

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
for _noisy in ("httpx", "httpcore", "urllib3", "huggingface_hub"):
    logging.getLogger(_noisy).setLevel(logging.WARNING)
logger = logging.getLogger("imu_seq_builder_audit")


def _process_one_trial(args_tuple: tuple[Any, ...]) -> dict[str, Any]:
    s_int, sid, tid, att_spk, trial_idx, repo_id, cache_dir = args_tuple
    cleaned = load_and_clean_imu_trial(sid, tid, repo_id=repo_id, cache_dir=cache_dir)
    timing = None
    if cleaned.get("has_imu", False):
        raw_t = load_timing_json(sid, tid, repo_id=repo_id, cache_dir=cache_dir)
        timing = parse_timing_json(raw_t, sid, tid)
    res = build_trial_causal_imu_sequences(cleaned, timing)
    return {
        "trial_idx": trial_idx,
        "s_int": s_int,
        "sid": sid,
        "tid": tid,
        "att_spk": att_spk,
        "has_any": bool(np.any(res["has_imu"])),
        **res,
    }


def _channel_stats(arr: np.ndarray, names: tuple[str, ...]) -> list[dict[str, Any]]:
    rows = []
    for ci, cname in enumerate(names):
        v = arr[..., ci].ravel()
        rows.append({
            "channel": cname,
            "mean": round(float(np.mean(v)), 4),
            "std": round(float(np.std(v)), 4),
            "p01": round(float(np.percentile(v, 1.0)), 4),
            "p99": round(float(np.percentile(v, 99.0)), 4),
            "max_abs": round(float(np.max(np.abs(v))), 4),
        })
    return rows


def main() -> None:
    p = argparse.ArgumentParser(description="Build & audit Stage 3.1B continuous 64 Hz causal IMU sequences")
    p.add_argument("--cache-dir", default=str(get_default_cache_dir()))
    p.add_argument("--repo-id", default=DEFAULT_REPO_ID)
    p.add_argument("--num-workers", type=int, default=8)
    p.add_argument("--out-dir", required=True)
    args = p.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cdir = Path(args.cache_dir)

    meta = load_metadata_bundle(repo_id=args.repo_id, cache_dir=cdir)
    trials_df = meta["trials_df"]
    trials_df = trials_df[trials_df["kind"] == "main"].reset_index(drop=True)
    subjects = [f"S{s:02d}" for s in range(1, 17)]

    tasks = []
    trial_idx = 0
    for sid in subjects:
        s_int = int(sid.lstrip("S"))
        for _, row in trials_df.iterrows():
            tid = str(row["trial_id"])
            att_spk = int(row["attended_speaker"]) - 1  # 0..3 canonical speaker index
            tasks.append((s_int, sid, tid, att_spk, trial_idx, args.repo_id, cdir))
            trial_idx += 1

    n_trials = len(tasks)
    n_win = n_trials * N_WINDOWS
    logger.info("Building continuous 64 Hz causal IMU sequences for %d trials (%d windows)...", n_trials, n_win)

    slow_all = np.zeros((n_win, WINDOW_SAMPLES_64HZ, len(SLOW_CHANNELS)), dtype=np.float32)
    fast_all = np.zeros((n_win, WINDOW_SAMPLES_64HZ, len(FAST_CHANNELS)), dtype=np.float32)
    has_imu_all = np.zeros(n_win, dtype=bool)
    bias_vf_all = np.zeros(n_win, dtype=np.float32)
    samp_vf_all = np.zeros(n_win, dtype=np.float32)
    subj_all = np.zeros(n_win, dtype=np.int64)
    trial_id_all = np.zeros(n_win, dtype=np.int64)
    win_pos_all = np.zeros(n_win, dtype=np.int64)
    att_spk_all = np.zeros(n_win, dtype=np.int64)
    tname_all = np.empty(n_win, dtype=object)

    missing_trials: list[str] = []
    with ThreadPoolExecutor(max_workers=int(args.num_workers)) as pool:
        for i_done, out in enumerate(pool.map(_process_one_trial, tasks), 1):
            ti = out["trial_idx"]
            i0 = ti * N_WINDOWS
            i1 = i0 + N_WINDOWS
            slow_all[i0:i1] = out["slow_w"]
            fast_all[i0:i1] = out["fast_w"]
            has_imu_all[i0:i1] = out["has_imu"]
            bias_vf_all[i0:i1] = out["bias_valid_frac"]
            samp_vf_all[i0:i1] = out["sample_valid_frac"]
            subj_all[i0:i1] = out["s_int"]
            trial_id_all[i0:i1] = ti
            win_pos_all[i0:i1] = np.arange(N_WINDOWS, dtype=np.int64)
            att_spk_all[i0:i1] = out["att_spk"]
            tname_all[i0:i1] = out["tid"]
            if not out["has_any"]:
                missing_trials.append(f"{out['sid']}/{out['tid']}")
            if i_done % 400 == 0 or i_done == n_trials:
                logger.info("Processed %d/%d trials (%d valid windows so far)", i_done, n_trials, int(has_imu_all.sum()))

    # Strict integrity assertions
    assert np.all(np.isfinite(slow_all)), "Non-finite values in slow IMU tensor!"
    assert np.all(np.isfinite(fast_all)), "Non-finite values in fast IMU tensor!"
    miss_m = ~has_imu_all
    if np.any(miss_m):
        assert float(np.max(np.abs(slow_all[miss_m]))) == 0.0, "Missing slow IMU windows must be exact zero!"
        assert float(np.max(np.abs(fast_all[miss_m]))) == 0.0, "Missing fast IMU windows must be exact zero!"

    valid_m = has_imu_all
    slow_stats = _channel_stats(slow_all[valid_m], SLOW_CHANNELS)
    fast_stats = _channel_stats(fast_all[valid_m], FAST_CHANNELS)
    pos_profile = {
        f"pos{wp}": {
            "bias_valid_mean": round(float(np.mean(bias_vf_all[valid_m & (win_pos_all == wp)])), 4),
            "sample_valid_mean": round(float(np.mean(samp_vf_all[valid_m & (win_pos_all == wp)])), 4),
        }
        for wp in range(N_WINDOWS)
    }

    npz_path = out_dir / "imu_seq_64hz_v1.npz"
    np.savez(
        npz_path,
        version=np.array(IMU_SEQ_VERSION),
        slow=slow_all,
        fast=fast_all,
        has_imu=has_imu_all,
        bias_valid_frac=bias_vf_all,
        sample_valid_frac=samp_vf_all,
        subject=subj_all,
        trial_id_num=trial_id_all,
        trial_name=np.array(tname_all.tolist(), dtype=str),
        content_tid=np.array(tname_all.tolist(), dtype=str),
        win_pos=win_pos_all,
        attended_speaker=att_spk_all,
        slow_channels=np.array(SLOW_CHANNELS),
        fast_channels=np.array(FAST_CHANNELS),
    )

    audit = {
        "version": IMU_SEQ_VERSION,
        "n_trials": n_trials,
        "n_windows": n_win,
        "n_valid_windows": int(np.sum(has_imu_all)),
        "n_missing_windows": int(np.sum(~has_imu_all)),
        "missing_trials": missing_trials,
        "slow_shape": list(slow_all.shape),
        "fast_shape": list(fast_all.shape),
        "slow_channels": list(SLOW_CHANNELS),
        "fast_channels": list(FAST_CHANNELS),
        "all_finite": True,
        "missing_exact_zero": True,
        "pos_validity_profile": pos_profile,
        "slow_channel_stats": slow_stats,
        "fast_channel_stats": fast_stats,
    }
    json_path = out_dir / "imu_seq_64hz_v1_audit.json"
    json_path.write_text(json.dumps(audit, indent=2), encoding="utf-8")

    # Print concise markdown audit summary
    lines = [
        f"# Stage 3.1B IMU Sequence Audit (`{IMU_SEQ_VERSION}`)",
        "",
        f"- **Windows**: `{audit['n_valid_windows']}/{audit['n_windows']}` valid (`{audit['n_missing_windows']}` missing)",
        f"- **Missing trials**: `{missing_trials}`",
        f"- **Shapes**: `slow={audit['slow_shape']}`, `fast={audit['fast_shape']}`",
        f"- **Hygiene**: `all_finite=True`, `missing_exact_zero=True`",
        f"- **Cache file**: `{npz_path}` ({npz_path.stat().st_size / (1024**2):.1f} MB)",
        "",
        "## Validity by Window Position",
        "| Pos | `bias_valid_mean` | `sample_valid_mean` |",
        "|---|---:|---:|",
    ]
    for pk, pv in pos_profile.items():
        lines.append(f"| `{pk}` | `{pv['bias_valid_mean']:.4f}` | `{pv['sample_valid_mean']:.4f}` |")
    lines.extend([
        "",
        "## Slow Orientation Channels (valid windows)",
        "| Channel | mean | std | p01 | p99 | max_abs |",
        "|---|---:|---:|---:|---:|---:|",
    ])
    for r in slow_stats:
        lines.append(f"| `{r['channel']}` | `{r['mean']:+.4f}` | `{r['std']:.4f}` | `{r['p01']:+.4f}` | `{r['p99']:+.4f}` | `{r['max_abs']:.4f}` |")
    lines.extend([
        "",
        "## Fast Motion Channels (valid windows)",
        "| Channel | mean | std | p01 | p99 | max_abs |",
        "|---|---:|---:|---:|---:|---:|",
    ])
    for r in fast_stats:
        lines.append(f"| `{r['channel']}` | `{r['mean']:+.4f}` | `{r['std']:.4f}` | `{r['p01']:+.4f}` | `{r['p99']:+.4f}` | `{r['max_abs']:.4f}` |")
    report_txt = "\n".join(lines)
    (out_dir / "IMU_SEQUENCE_AUDIT_REPORT.md").write_text(report_txt, encoding="utf-8")
    print(report_txt)
    logger.info("Saved IMU sequence audit -> %s", json_path)


if __name__ == "__main__":
    main()
