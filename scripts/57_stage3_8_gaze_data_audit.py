"""Phase A: Raw Ocular Dataset Forensic Audit (Stage 3.8).

Audits file coverage, raw Parquet schema, Tobii synchronization (`gaze_trim_sec`,
`gaze_t_first`, `tobii_recording_start_unix`, `anchor_unix`), timestamp
monotonicity, sampling rate, NaN/dropout rates, and left/right pupil coherence
across all 16 subjects x 105 MAESTRO trials (1,600 eval + 80 training).

Outputs:
  - gaze_data_audit.json
  - gaze_schema.json
  - gaze_trial_quality.csv
  - gaze_subject_quality.csv
  - gaze_missing_trials.csv
  - gaze_coverage_by_subject.png
  - gaze_nan_and_dt_distributions.png
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
from pathlib import Path
import sys
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data.gaze_loader import STANDARD_GAZE_COLS, load_gaze_trial
from src.data.hf_streaming import DEFAULT_REPO_ID, PINNED_REVISION
from src.data.trial_loader import load_metadata_bundle
from src.synchronization.timing_parser import parse_timing_json

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("stage3_8_gaze_audit")

SUBJECTS_16: tuple[str, ...] = tuple(f"S{i:02d}" for i in range(1, 17))


def _default_trial_list() -> list[tuple[str, str]]:
    trials = [f"training_{i:03d}" for i in range(1, 6)] + [f"eval_{i:03d}" for i in range(1, 101)]
    return [(t, "training" if t.startswith("training") else "main") for t in trials]


def _make_synthetic_audit_root(root: Path, n_subjects: int = 3, n_trials: int = 4) -> tuple[list[str], list[tuple[str, str]]]:
    import pandas as pd

    rng = np.random.default_rng(3801)
    subjects = [f"S{i:02d}" for i in range(1, n_subjects + 1)]
    trial_ids = [f"eval_{i:03d}" for i in range(1, n_trials + 1)]
    for sid in subjects:
        for tid in trial_ids:
            t_dir = root / f"media/timing/subject={sid}"
            t_dir.mkdir(parents=True, exist_ok=True)
            rec_start = 1700000000.0
            anchor = rec_start + 2.5
            g_first = 0.02
            timing = {
                "align": {"anchor_unix": anchor, "end_unix": anchor + 30.0, "overlap_sec": 30.0},
                "eeg": {"first_sample_unix": anchor - 1.0, "t0_internal_sec": 1.0},
                "audio": {"t0_unix": anchor, "devices": []},
                "tobii": {
                    "recording_start_unix": rec_start,
                    "gaze_t_first": g_first,
                    "imu_t_first": 0.01,
                },
            }
            (t_dir / f"trial={tid}.json").write_text(json.dumps(timing), encoding="utf-8")

            if sid == "S02" and tid == "eval_002":
                continue  # intentional missing trial

            g_dir = root / f"data/gaze/subject={sid}"
            g_dir.mkdir(parents=True, exist_ok=True)
            t = np.arange(g_first, 34.0, 0.02)  # 50 Hz
            n = len(t)
            df = pd.DataFrame({
                "t": t,
                "gaze2d_x": np.clip(0.5 + 0.1 * np.sin(0.5 * t) + rng.normal(0, 0.01, n), 0.0, 1.0),
                "gaze2d_y": np.clip(0.5 + 0.05 * np.cos(0.4 * t) + rng.normal(0, 0.01, n), 0.0, 1.0),
                "gaze3d_x": 0.1 * np.sin(0.5 * t),
                "gaze3d_y": 0.05 * np.cos(0.4 * t),
                "gaze3d_z": np.full(n, 1.0),
                "L_pupil": 3.5 + 0.2 * np.sin(0.2 * t) + rng.normal(0, 0.02, n),
                "R_pupil": 3.55 + 0.2 * np.sin(0.2 * t) + rng.normal(0, 0.02, n),
            })
            df.loc[100:105, ["gaze2d_x", "gaze2d_y", "L_pupil", "R_pupil"]] = np.nan
            df.to_parquet(g_dir / f"trial={tid}.parquet", index=False)

    return subjects, [(t, "main") for t in trial_ids]


def run_gaze_audit(
    out_dir: Path,
    *,
    subjects: list[str] | None = None,
    trials: list[tuple[str, str]] | None = None,
    local_root: Path | None = None,
    repo_id: str = DEFAULT_REPO_ID,
    cache_dir: str | Path | None = None,
    token: str | None = None,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    subj_list = subjects or list(SUBJECTS_16)

    if trials is None:
        if local_root is None:
            try:
                meta = load_metadata_bundle(repo_id=repo_id, cache_dir=cache_dir)
                tdf = meta["trials"]
                trials = [(str(r["trial_id"]), str(r["kind"])) for _, r in tdf.iterrows()]
            except Exception as exc:
                logger.warning("Could not load metadata/trials.csv (%s); using default 105-trial list.", exc)
                trials = _default_trial_list()
        else:
            trials = _default_trial_list()

    trial_rows: list[dict[str, Any]] = []
    missing_rows: list[dict[str, Any]] = []
    col_presence_counts: dict[str, int] = {}
    n_present_files = 0

    for sid in subj_list:
        for tid, kind in trials:
            g = load_gaze_trial(
                sid,
                tid,
                local_root=local_root,
                repo_id=repo_id,
                cache_dir=cache_dir,
                token=token,
                revision=PINNED_REVISION,
            )
            tinfo = g.get("timing")
            trim_err = np.nan
            if (
                tinfo is not None
                and tinfo.tobii_recording_start_unix is not None
                and tinfo.gaze_trim_sec is not None
            ):
                expected_trim = (tinfo.anchor_unix - tinfo.tobii_recording_start_unix) + float(tinfo.gaze_t_first or 0.0)
                trim_err = abs(float(tinfo.gaze_trim_sec) - expected_trim)

            if not g["has_gaze"]:
                missing_rows.append({
                    "subject_id": sid,
                    "trial_id": tid,
                    "kind": kind,
                    "error": g.get("error") or "missing",
                })
                trial_rows.append({
                    "subject_id": sid,
                    "trial_id": tid,
                    "kind": kind,
                    "has_gaze": False,
                    "n_samples": 0,
                    "monotonic_t": False,
                    "native_fs_est": np.nan,
                    "dt_median_ms": np.nan,
                    "dt_p99_ms": np.nan,
                    "max_gap_sec": np.nan,
                    "t_rel_min": np.nan,
                    "t_rel_max": np.nan,
                    "covers_30s": False,
                    "trim_formula_err_sec": trim_err,
                    "gaze2d_x_nan_frac": 1.0,
                    "gaze2d_y_nan_frac": 1.0,
                    "gaze3d_x_nan_frac": 1.0,
                    "L_pupil_nan_frac": 1.0,
                    "R_pupil_nan_frac": 1.0,
                    "LR_pupil_corr": np.nan,
                })
                continue

            n_present_files += 1
            for c in g["columns_present"]:
                col_presence_counts[c] = col_presence_counts.get(c, 0) + 1

            t_raw = g["t"]
            t_rel = g["t_rel"]
            dt = np.diff(t_raw)
            pos_dt = dt[np.isfinite(dt) & (dt > 0)]
            monotonic = bool(len(dt) == 0 or np.all(dt >= 0))
            dt_med = float(np.median(pos_dt)) if len(pos_dt) > 0 else np.nan
            dt_p99 = float(np.percentile(pos_dt, 99.0)) if len(pos_dt) > 0 else np.nan
            max_gap = float(np.max(pos_dt)) if len(pos_dt) > 0 else np.nan
            fs_est = float(1.0 / dt_med) if np.isfinite(dt_med) and dt_med > 0 else np.nan

            t_min = float(np.nanmin(t_rel))
            t_max = float(np.nanmax(t_rel))
            covers_30 = bool(t_min <= 0.5 and t_max >= 29.5)

            g2 = g["gaze2d"]
            g3 = g["gaze3d"]
            lp = g["L_pupil"]
            rp = g["R_pupil"]
            both_p = np.isfinite(lp) & np.isfinite(rp)
            if np.sum(both_p) >= 10 and np.std(lp[both_p]) > 1e-8 and np.std(rp[both_p]) > 1e-8:
                lr_corr = float(np.corrcoef(lp[both_p], rp[both_p])[0, 1])
            else:
                lr_corr = np.nan

            trial_rows.append({
                "subject_id": sid,
                "trial_id": tid,
                "kind": kind,
                "has_gaze": True,
                "n_samples": len(t_raw),
                "monotonic_t": monotonic,
                "native_fs_est": fs_est,
                "dt_median_ms": dt_med * 1000.0 if np.isfinite(dt_med) else np.nan,
                "dt_p99_ms": dt_p99 * 1000.0 if np.isfinite(dt_p99) else np.nan,
                "max_gap_sec": max_gap,
                "t_rel_min": t_min,
                "t_rel_max": t_max,
                "covers_30s": covers_30,
                "trim_formula_err_sec": trim_err,
                "gaze2d_x_nan_frac": float(np.mean(~np.isfinite(g2[:, 0]))),
                "gaze2d_y_nan_frac": float(np.mean(~np.isfinite(g2[:, 1]))),
                "gaze3d_x_nan_frac": float(np.mean(~np.isfinite(g3[:, 0]))),
                "L_pupil_nan_frac": float(np.mean(~np.isfinite(lp))),
                "R_pupil_nan_frac": float(np.mean(~np.isfinite(rp))),
                "LR_pupil_corr": lr_corr,
            })

    # Write CSVs
    trial_csv = out_dir / "gaze_trial_quality.csv"
    if trial_rows:
        with trial_csv.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(trial_rows[0].keys()))
            w.writeheader()
            w.writerows(trial_rows)

    missing_csv = out_dir / "gaze_missing_trials.csv"
    with missing_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["subject_id", "trial_id", "kind", "error"])
        w.writeheader()
        w.writerows(missing_rows)

    # Subject summary
    subj_rows: list[dict[str, Any]] = []
    for sid in subj_list:
        s_all = [r for r in trial_rows if r["subject_id"] == sid]
        s_main = [r for r in s_all if r["kind"] == "main"]
        s_pres = [r for r in s_all if r["has_gaze"]]
        subj_rows.append({
            "subject_id": sid,
            "total_trials": len(s_all),
            "present_trials": len(s_pres),
            "main_trials": len(s_main),
            "main_present": sum(1 for r in s_main if r["has_gaze"]),
            "native_fs_median": float(np.nanmedian([r["native_fs_est"] for r in s_pres])) if s_pres else np.nan,
            "gaze2d_nan_mean": float(np.nanmean([r["gaze2d_x_nan_frac"] for r in s_pres])) if s_pres else 1.0,
            "L_pupil_nan_mean": float(np.nanmean([r["L_pupil_nan_frac"] for r in s_pres])) if s_pres else 1.0,
            "R_pupil_nan_mean": float(np.nanmean([r["R_pupil_nan_frac"] for r in s_pres])) if s_pres else 1.0,
            "LR_pupil_corr_median": float(np.nanmedian([r["LR_pupil_corr"] for r in s_pres])) if s_pres else np.nan,
        })

    subj_csv = out_dir / "gaze_subject_quality.csv"
    with subj_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(subj_rows[0].keys()))
        w.writeheader()
        w.writerows(subj_rows)

    schema = {
        "n_files_inspected": n_present_files,
        "standard_columns": list(STANDARD_GAZE_COLS),
        "column_presence_counts": col_presence_counts,
        "always_present_columns": [c for c, cnt in col_presence_counts.items() if cnt == n_present_files],
        "sometimes_missing_columns": [c for c, cnt in col_presence_counts.items() if cnt < n_present_files],
    }
    (out_dir / "gaze_schema.json").write_text(json.dumps(schema, indent=2), encoding="utf-8")

    pres_rows = [r for r in trial_rows if r["has_gaze"]]
    main_pres = [r for r in pres_rows if r["kind"] == "main"]
    audit_summary = {
        "pinned_revision": PINNED_REVISION,
        "n_subjects": len(subj_list),
        "n_trials_expected": len(trial_rows),
        "n_trials_present": len(pres_rows),
        "n_main_expected": sum(1 for r in trial_rows if r["kind"] == "main"),
        "n_main_present": len(main_pres),
        "n_missing": len(missing_rows),
        "missing_trials": missing_rows,
        "all_monotonic_t": all(bool(r["monotonic_t"]) for r in pres_rows),
        "max_trim_formula_err_sec": float(np.nanmax([r["trim_formula_err_sec"] for r in pres_rows])) if pres_rows else np.nan,
        "native_fs_median": float(np.nanmedian([r["native_fs_est"] for r in pres_rows])) if pres_rows else np.nan,
        "gaze2d_nan_mean": float(np.nanmean([r["gaze2d_x_nan_frac"] for r in pres_rows])) if pres_rows else np.nan,
        "L_pupil_nan_mean": float(np.nanmean([r["L_pupil_nan_frac"] for r in pres_rows])) if pres_rows else np.nan,
        "R_pupil_nan_mean": float(np.nanmean([r["R_pupil_nan_frac"] for r in pres_rows])) if pres_rows else np.nan,
        "LR_pupil_corr_median": float(np.nanmedian([r["LR_pupil_corr"] for r in pres_rows])) if pres_rows else np.nan,
    }
    (out_dir / "gaze_data_audit.json").write_text(json.dumps(audit_summary, indent=2), encoding="utf-8")

    # Plots
    fig, ax = plt.subplots(figsize=(10, 4))
    sids = [r["subject_id"] for r in subj_rows]
    cov = [r["present_trials"] / max(r["total_trials"], 1) * 100.0 for r in subj_rows]
    ax.bar(sids, cov, color="#2b6cb0")
    ax.set_ylabel("Trial Coverage (%)")
    ax.set_title("Stage 3.8 Gaze File Coverage by Subject")
    ax.set_ylim(0, 105)
    fig.tight_layout()
    fig.savefig(out_dir / "gaze_coverage_by_subject.png", dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    g2_nans = [r["gaze2d_x_nan_frac"] for r in pres_rows]
    lp_nans = [r["L_pupil_nan_frac"] for r in pres_rows]
    rp_nans = [r["R_pupil_nan_frac"] for r in pres_rows]
    axes[0].boxplot([g2_nans, lp_nans, rp_nans], tick_labels=["gaze2d_x", "L_pupil", "R_pupil"])
    axes[0].set_ylabel("NaN Fraction")
    axes[0].set_title("Per-Trial Missingness")
    dts = [r["dt_median_ms"] for r in pres_rows if np.isfinite(r["dt_median_ms"])]
    axes[1].hist(dts, bins=25, color="#38a169", edgecolor="black", alpha=0.8)
    axes[1].set_xlabel("Median dt (ms)")
    axes[1].set_title("Sampling Interval Distribution")
    fig.tight_layout()
    fig.savefig(out_dir / "gaze_nan_and_dt_distributions.png", dpi=150)
    plt.close(fig)

    logger.info(
        "Gaze audit complete: %d/%d trials present (%d/%d main). Saved to %s",
        audit_summary["n_trials_present"],
        audit_summary["n_trials_expected"],
        audit_summary["n_main_present"],
        audit_summary["n_main_expected"],
        out_dir,
    )
    return audit_summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 3.8 Raw Ocular Dataset Forensic Audit")
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "outputs" / "stage3_8_audit")
    parser.add_argument("--local-root", type=Path, default=None)
    parser.add_argument("--cache-dir", type=Path, default=None)
    parser.add_argument("--repo-id", type=str, default=DEFAULT_REPO_ID)
    parser.add_argument("--synthetic-smoke", action="store_true")
    args = parser.parse_args()

    if args.synthetic_smoke:
        import tempfile

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            subjs, trials = _make_synthetic_audit_root(root)
            run_gaze_audit(args.out_dir, subjects=subjs, trials=trials, local_root=root)
        return

    run_gaze_audit(
        args.out_dir,
        local_root=args.local_root,
        repo_id=args.repo_id,
        cache_dir=args.cache_dir,
    )


if __name__ == "__main__":
    main()
