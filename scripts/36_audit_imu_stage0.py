"""Stage 0 Forensic Audit for MAESTRO Head-Mounted IMU Stream.

Downloads/reads ONLY `metadata/`, `media/timing/` JSONs, and `data/imu/` Parquet files
(no heavy EEG parquet or audio FLAC downloads) to audit:
1. Exact corpus coverage across all 16 x 100 = 1,600 main trials (explicitly listing missing files).
2. Parquet schema, column names, sampling rate, timestamp monotonicity, NaNs/Infs, and gaps.
3. Alignment to `anchor_unix` via `imu_trim_sec` / `tobii_recording_start_unix` (`[-0.5, 0)` warmup
   and `[0, 30]` trial coverage).
4. Diagnostic speaker-azimuth (`S1=-67.5, S2=-22.5, S3=+22.5, S4=+67.5 deg`) and window-position
   (`0..4`) summaries to detect room-layout shortcuts vs. dynamic head-motion evidence before any
   model training.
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
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data.hf_streaming import DEFAULT_REPO_ID, download_hf_file, get_default_cache_dir  # noqa: E402
from src.data.trial_loader import load_metadata_bundle, load_timing_json  # noqa: E402
from src.synchronization.timing_parser import parse_timing_json  # noqa: E402

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("audit_imu_stage0")

SPEAKER_AZIMUTH_DEG: dict[int, float] = {1: -67.5, 2: -22.5, 3: 22.5, 4: 67.5}


def _detect_imu_columns(cols: list[str]) -> dict[str, Any]:
    low = {c: c.lower() for c in cols}
    time_col = next((c for c, l in low.items() if l in ("t_sec", "timestamp", "time", "time_s", "t")), None)
    if time_col is None:
        time_col = next((c for c, l in low.items() if "time" in l or l.startswith("t_")), None)

    def _axis_cols(prefixes: tuple[str, ...]) -> list[str]:
        found = []
        for ax in ("x", "y", "z"):
            hit = next(
                (c for c, l in low.items() if any(l == f"{p}{ax}" or l == f"{p}_{ax}" or l.endswith(f"_{p}_{ax}") for p in prefixes)),
                None,
            )
            if hit is not None:
                found.append(hit)
        return found

    acc_cols = _axis_cols(("acc", "accel", "accelerometer", "a"))
    gyro_cols = _axis_cols(("gyro", "gyr", "gyroscope", "g"))
    mag_cols = _axis_cols(("mag", "magnetometer", "m"))
    return {"time_col": time_col, "acc_cols": acc_cols, "gyro_cols": gyro_cols, "mag_cols": mag_cols}


def _fetch_one(args_t: tuple[str, str, str, Path]) -> dict[str, Any]:
    sid, tid, repo_id, cdir = args_t
    rel_imu = f"data/imu/subject={sid}/trial={tid}.parquet"
    out: dict[str, Any] = {"sid": sid, "tid": tid, "rel_imu": rel_imu, "ok": False, "error": None}
    try:
        tj = load_timing_json(sid, tid, repo_id=repo_id, cache_dir=cdir)
        out["timing"] = tj
    except Exception as exc:
        out["error"] = f"timing_error: {exc}"
        return out
    try:
        lp = download_hf_file(rel_imu, repo_id=repo_id, cache_dir=cdir)
        out["local_path"] = str(lp)
        out["ok"] = True
    except Exception as exc:
        out["error"] = f"imu_missing_or_error: {exc}"
    return out


def _summarize_array(vals: list[float], nd: int = 4) -> dict[str, float | int] | None:
    if not vals:
        return None
    arr = np.asarray(vals, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return None
    return {
        "n": int(arr.size),
        "min": round(float(np.min(arr)), nd),
        "p05": round(float(np.percentile(arr, 5)), nd),
        "median": round(float(np.median(arr)), nd),
        "mean": round(float(np.mean(arr)), nd),
        "p95": round(float(np.percentile(arr, 95)), nd),
        "max": round(float(np.max(arr)), nd),
        "std": round(float(np.std(arr)), nd),
    }


def audit_imu_stage0(
    *,
    subjects: list[str] | None = None,
    repo_id: str = DEFAULT_REPO_ID,
    cache_dir: str | Path | None = None,
    num_workers: int = 16,
) -> dict[str, Any]:
    cdir = get_default_cache_dir(cache_dir)
    meta = load_metadata_bundle(repo_id=repo_id, cache_dir=cdir)
    trials_df = meta["trials"]
    if "kind" in trials_df.columns:
        trials_df = trials_df[trials_df["kind"] == "main"].reset_index(drop=True)
    att_map = {str(r["trial_id"]): int(r["attended_speaker"]) for _, r in trials_df.iterrows()}

    subj_list = list(subjects) if subjects else [f"S{i:02d}" for i in range(1, 17)]
    tasks = [(sid, str(r["trial_id"]), repo_id, cdir) for sid in subj_list for _, r in trials_df.iterrows()]
    logger.info("Fetching timing + IMU metadata for %d (subject, trial) pairs (%d threads)...", len(tasks), num_workers)

    with ThreadPoolExecutor(max_workers=int(num_workers)) as pool:
        fetched = list(pool.map(_fetch_one, tasks))

    missing_trials: list[dict[str, str]] = []
    ok_items: list[dict[str, Any]] = []
    for item in fetched:
        if item["ok"]:
            ok_items.append(item)
        else:
            missing_trials.append({"sid": item["sid"], "tid": item["tid"], "error": str(item["error"])})

    logger.info("Found %d/%d valid IMU files (%d missing)", len(ok_items), len(tasks), len(missing_trials))

    schema_info: dict[str, Any] = {}
    detected_cols: dict[str, Any] = {}
    fs_hz_list: list[float] = []
    dt_p95_ms: list[float] = []
    dt_max_ms: list[float] = []
    non_monotonic_trials = 0
    nan_trials = 0
    total_nan_cells = 0
    total_cells = 0
    gap_gt_100ms_trials = 0

    pre_anchor_sec_list: list[float] = []
    post_anchor_sec_list: list[float] = []
    covers_full_30s = 0
    covers_warmup_05s = 0

    # Simple per-speaker kinematics (using detected gyro/acc columns)
    spk_stats: dict[str, dict[str, list[float]]] = {
        str(k): {
            "gyro_mag_mean": [],
            "gyro_mag_p95": [],
            "gx_mean": [],
            "gy_mean": [],
            "gz_mean": [],
            "acc_mag_mean": [],
            "acc_mag_std": [],
            "rel_yaw_int_gx_end": [],
            "rel_yaw_int_gy_end": [],
            "rel_yaw_int_gz_end": [],
            "rel_yaw_early_5s_gz": [],
        }
        for k in (1, 2, 3, 4)
    }
    pos_gyro_mag: dict[str, list[float]] = {str(p): [] for p in range(5)}
    subj_gyro_mag: dict[str, list[float]] = {}

    # Sample raw column stats from first valid file
    for idx, item in enumerate(ok_items):
        df = pd.read_parquet(item["local_path"])
        tinfo = parse_timing_json(item["timing"])
        sid, tid = item["sid"], item["tid"]
        att_spk = att_map.get(tid, -1)

        if idx == 0:
            schema_info = {
                "columns": list(df.columns),
                "dtypes": {c: str(dt) for c, dt in df.dtypes.items()},
                "n_rows_example": int(len(df)),
                "head_row_0": {c: (float(df.iloc[0][c]) if np.issubdtype(df[c].dtype, np.number) else str(df.iloc[0][c])) for c in df.columns},
            }
            detected_cols = _detect_imu_columns(list(df.columns))

        tcol = detected_cols.get("time_col")
        gcols = detected_cols.get("gyro_cols", [])
        acols = detected_cols.get("acc_cols", [])

        # NaN/Inf check across numeric columns
        num_cols = [c for c in df.columns if np.issubdtype(df[c].dtype, np.number)]
        vals_num = df[num_cols].to_numpy(dtype=np.float64)
        n_bad = int(np.sum(~np.isfinite(vals_num)))
        total_nan_cells += n_bad
        total_cells += int(vals_num.size)
        if n_bad > 0:
            nan_trials += 1

        if tcol is None or len(df) < 2:
            continue

        t = df[tcol].to_numpy(dtype=np.float64)
        dt = np.diff(t)
        if np.any(dt <= 0):
            non_monotonic_trials += 1
        dt_pos = dt[dt > 0]
        if dt_pos.size > 0:
            med_dt = float(np.median(dt_pos))
            fs_hz_list.append(1.0 / med_dt)
            dt_p95_ms.append(float(np.percentile(dt_pos, 95)) * 1000.0)
            max_dt_ms = float(np.max(dt_pos)) * 1000.0
            dt_max_ms.append(max_dt_ms)
            if max_dt_ms > 100.0:
                gap_gt_100ms_trials += 1

        # Alignment to anchor_unix using Tobii recording_start_unix
        if tinfo.tobii_recording_start_unix is not None:
            t_unix = tinfo.tobii_recording_start_unix + t
            t_rel = t_unix - tinfo.anchor_unix
            pre_sec = float(-t_rel[0]) if t_rel[0] < 0 else 0.0
            post_sec = float(t_rel[-1])
            pre_anchor_sec_list.append(pre_sec)
            post_anchor_sec_list.append(post_sec)
            if t_rel[0] <= 0.05 and t_rel[-1] >= 29.95:
                covers_full_30s += 1
            if t_rel[0] <= -0.5:
                covers_warmup_05s += 1
        else:
            t_rel = t - t[0]

        # Extract [0, 30]s trial slice for speaker/motion diagnostics
        m_act = (t_rel >= 0.0) & (t_rel <= 30.0)
        if int(m_act.sum()) < 10 or len(gcols) != 3:
            continue

        ta = t_rel[m_act]
        G = df.loc[m_act, gcols].to_numpy(dtype=np.float64)
        G_fin = np.nan_to_num(G, nan=0.0, posinf=0.0, neginf=0.0)
        g_mag = np.linalg.norm(G_fin, axis=1)

        # Window-position motion profile [0,10], [5,15], [10,20], [15,25], [20,30]
        for wp in range(5):
            w0, w1 = wp * 5.0, wp * 5.0 + 10.0
            mw = (ta >= w0) & (ta < w1)
            if np.any(mw):
                pos_gyro_mag[str(wp)].append(float(np.mean(g_mag[mw])))
        subj_gyro_mag.setdefault(sid, []).append(float(np.mean(g_mag)))

        if att_spk in (1, 2, 3, 4):
            d_t = np.diff(ta, prepend=ta[0])
            d_t = np.clip(d_t, 0.0, 0.5)
            int_g = np.sum(G_fin * d_t[:, None], axis=0)
            m5 = ta <= 5.0
            int_g5_z = float(np.sum(G_fin[m5, 2] * d_t[m5])) if np.any(m5) else 0.0

            st = spk_stats[str(att_spk)]
            st["gyro_mag_mean"].append(float(np.mean(g_mag)))
            st["gyro_mag_p95"].append(float(np.percentile(g_mag, 95)))
            st["gx_mean"].append(float(np.mean(G_fin[:, 0])))
            st["gy_mean"].append(float(np.mean(G_fin[:, 1])))
            st["gz_mean"].append(float(np.mean(G_fin[:, 2])))
            st["rel_yaw_int_gx_end"].append(float(int_g[0]))
            st["rel_yaw_int_gy_end"].append(float(int_g[1]))
            st["rel_yaw_int_gz_end"].append(float(int_g[2]))
            st["rel_yaw_early_5s_gz"].append(int_g5_z)

            if len(acols) == 3:
                A = np.nan_to_num(df.loc[m_act, acols].to_numpy(dtype=np.float64), nan=0.0)
                a_mag = np.linalg.norm(A, axis=1)
                st["acc_mag_mean"].append(float(np.mean(a_mag)))
                st["acc_mag_std"].append(float(np.std(a_mag)))

    # Axis-azimuth correlation check (which gyro axis tracks S1..S4 azimuth?)
    axis_az_corr: dict[str, float | None] = {}
    for key in ("rel_yaw_int_gx_end", "rel_yaw_int_gy_end", "rel_yaw_int_gz_end", "gx_mean", "gy_mean", "gz_mean"):
        xs, ys = [], []
        for k in (1, 2, 3, 4):
            az = SPEAKER_AZIMUTH_DEG[k]
            for v in spk_stats[str(k)][key]:
                xs.append(az)
                ys.append(v)
        if len(xs) >= 8 and np.std(ys) > 1e-12:
            axis_az_corr[key] = round(float(np.corrcoef(xs, ys)[0, 1]), 4)
        else:
            axis_az_corr[key] = None

    summary = {
        "n_subjects": len(subj_list),
        "n_expected_main_trials": len(tasks),
        "n_valid_imu_files": len(ok_items),
        "n_missing_imu_files": len(missing_trials),
        "missing_trials": missing_trials,
        "schema": schema_info,
        "detected_columns": detected_cols,
        "sampling_rate_hz": _summarize_array(fs_hz_list, nd=2),
        "dt_p95_ms": _summarize_array(dt_p95_ms, nd=3),
        "dt_max_ms": _summarize_array(dt_max_ms, nd=3),
        "non_monotonic_trials": non_monotonic_trials,
        "nan_or_inf_trials": nan_trials,
        "nan_or_inf_cell_frac": round(total_nan_cells / max(total_cells, 1), 8),
        "trials_with_gap_gt_100ms": gap_gt_100ms_trials,
        "alignment": {
            "pre_anchor_sec": _summarize_array(pre_anchor_sec_list, nd=3),
            "post_anchor_sec": _summarize_array(post_anchor_sec_list, nd=3),
            "trials_covering_full_30s": covers_full_30s,
            "trials_covering_05s_warmup": covers_warmup_05s,
        },
        "azimuth_deg_correlation": axis_az_corr,
        "by_attended_speaker": {
            k: {m: _summarize_array(vals, nd=4) for m, vals in spk_stats[k].items()}
            for k in ("1", "2", "3", "4")
        },
        "by_window_pos_gyro_mag_mean": {wp: _summarize_array(v, nd=4) for wp, v in pos_gyro_mag.items()},
        "by_subject_gyro_mag_mean": {s: _summarize_array(v, nd=4) for s, v in sorted(subj_gyro_mag.items())},
    }
    return summary


def main() -> None:
    p = argparse.ArgumentParser(description="Stage 0 Forensic Audit for MAESTRO IMU stream.")
    p.add_argument("--subjects", nargs="+", default=None)
    p.add_argument("--repo-id", default=DEFAULT_REPO_ID)
    p.add_argument("--cache-dir", default=None)
    p.add_argument("--num-workers", type=int, default=16)
    p.add_argument("--out-json", default="/kaggle/working/imu_stage0_audit.json")
    args = p.parse_args()

    res = audit_imu_stage0(
        subjects=args.subjects,
        repo_id=args.repo_id,
        cache_dir=args.cache_dir,
        num_workers=args.num_workers,
    )
    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    txt = json.dumps(res, indent=2)
    out_p.write_text(txt, encoding="utf-8")
    logger.info("Saved Stage 0 IMU audit -> %s", out_p)

    # Print compact executive summary (avoid dumping huge JSON if not needed)
    print("\n=== STAGE 0 IMU AUDIT SUMMARY ===")
    print(f"Files: {res['n_valid_imu_files']}/{res['n_expected_main_trials']} valid | Missing: {res['n_missing_imu_files']}")
    if res["missing_trials"]:
        print("Missing trials:", res["missing_trials"])
    print("Detected cols:", res["detected_columns"])
    print("Schema cols:", res["schema"].get("columns"))
    print("Example row 0:", res["schema"].get("head_row_0"))
    print("Sampling rate (Hz):", res["sampling_rate_hz"])
    print("dt_p95 (ms):", res["dt_p95_ms"])
    print("dt_max (ms):", res["dt_max_ms"])
    print(f"Non-monotonic trials: {res['non_monotonic_trials']} | NaN/Inf trials: {res['nan_or_inf_trials']} (frac={res['nan_or_inf_cell_frac']}) | Gaps>100ms: {res['trials_with_gap_gt_100ms']}")
    print("Alignment:", json.dumps(res["alignment"], indent=2))
    print("Azimuth correlation (gyro axes vs S1..S4 deg):", json.dumps(res["azimuth_deg_correlation"], indent=2))
    print("\nGyro mag mean by window pos:")
    for wp in range(5):
        print(f"  pos {wp}: {res['by_window_pos_gyro_mag_mean'][str(wp)]}")
    print("\nIntegrated gyro by speaker (mean / median / std):")
    for k in ("1", "2", "3", "4"):
        az = SPEAKER_AZIMUTH_DEG[int(k)]
        gm = res["by_attended_speaker"][k]["gyro_mag_mean"]
        gx = res["by_attended_speaker"][k]["rel_yaw_int_gx_end"]
        gy = res["by_attended_speaker"][k]["rel_yaw_int_gy_end"]
        gz = res["by_attended_speaker"][k]["rel_yaw_int_gz_end"]
        print(
            f"  S{k} ({az:+5.1f}°): g_mag={gm['mean'] if gm else None} | "
            f"int_gx={gx['mean'] if gx else None} int_gy={gy['mean'] if gy else None} int_gz={gz['mean'] if gz else None}"
        )


if __name__ == "__main__":
    main()
