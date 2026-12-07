"""Stage 1 / Iteration 3: Expanded multi-subject EEG quality audit for MAESTRO."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data.hf_streaming import DEFAULT_REPO_ID, get_default_cache_dir
from src.data.trial_loader import load_eeg_trial, load_metadata_bundle
from src.utils.logging import get_logger

logger = get_logger("audit_eeg")

ADC_CLIP = 0.0839
ALL_SUBJECTS = [f"S{i:02d}" for i in range(1, 17)]


def audit_single_eeg(
    eeg_data: dict[str, Any],
    expected_channels: list[str],
    meta_bads: list[str],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    raw = eeg_data["eeg_raw"]  # (T, C)
    t_sec = eeg_data["t_sec"]
    sidx = eeg_data["sample_idx"]
    ch_names = eeg_data["ch_names"]

    dt = np.diff(t_sec)
    med_dt = float(np.median(dt)) if len(dt) > 0 else float("nan")
    fs_meas = float(1.0 / med_dt) if med_dt > 0 else float("nan")

    monotonic = bool(np.all(dt > 0))
    dup_ts = int(np.sum(dt == 0))
    max_gap_ms = float(np.max(dt) * 1000.0) if len(dt) > 0 else 0.0

    sidx_contiguous = None
    sidx_gaps = None
    if sidx is not None:
        ds = np.diff(sidx)
        sidx_contiguous = bool(np.all(ds == 1))
        sidx_gaps = int(np.sum(ds != 1))

    n_nan = int(np.isnan(raw).sum())
    n_inf = int(np.isinf(raw).sum())

    stds = np.std(raw, axis=0)
    vars_ = np.var(raw, axis=0)
    ptp = np.ptp(raw, axis=0)
    sat_fracs = np.mean(np.abs(raw) >= ADC_CLIP, axis=0)
    flat_diff_fracs = np.mean(np.abs(np.diff(raw, axis=0)) < 1e-12, axis=0)

    flat_chs = [ch_names[i] for i, s in enumerate(stds) if s < 1e-9]
    sat_chs = [ch_names[i] for i, f in enumerate(sat_fracs) if f >= 0.1]

    # Dynamic outlier first-difference variance (matching MAESTRO _detect_bad_channels)
    rem = [i for i, ch in enumerate(ch_names) if ch not in set(flat_chs) | set(sat_chs)]
    mad_outliers: list[str] = []
    if len(rem) >= 3:
        v = np.var(np.diff(raw[:, rem], axis=0), axis=0)
        med = np.median(v)
        mad = np.median(np.abs(v - med)) or 1e-30
        for j, i in enumerate(rem):
            if abs((v[j] - med) / (1.4826 * mad)) > 6.0:
                mad_outliers.append(ch_names[i])

    detected_bads = sorted(set(flat_chs) | set(sat_chs) | set(mad_outliers))
    meta_set = set(meta_bads)
    det_set = set(detected_bads)

    ch_rows = []
    for i, ch in enumerate(ch_names):
        ch_rows.append({
            "subject_id": eeg_data["subject_id"],
            "trial_id": eeg_data["trial_id"],
            "channel": ch,
            "variance": float(vars_[i]),
            "std": float(stds[i]),
            "ptp": float(ptp[i]),
            "clip_pct": float(sat_fracs[i] * 100.0),
            "flat_diff_pct": float(flat_diff_fracs[i] * 100.0),
            "in_metadata_bad": ch in meta_set,
            "detected_bad": ch in det_set,
        })

    trial_row = {
        "subject_id": eeg_data["subject_id"],
        "trial_id": eeg_data["trial_id"],
        "n_samples": int(raw.shape[0]),
        "n_channels": int(raw.shape[1]),
        "channels_match_expected": ch_names == expected_channels,
        "duration_sec": float(t_sec[-1] - t_sec[0]),
        "measured_fs_hz": fs_meas,
        "timestamps_monotonic": monotonic,
        "duplicate_timestamps": dup_ts,
        "max_dt_ms": max_gap_ms,
        "sample_idx_contiguous": sidx_contiguous,
        "sample_idx_gaps": sidx_gaps,
        "n_nan": n_nan,
        "n_inf": n_inf,
        "flat_channels": ";".join(flat_chs),
        "saturated_channels": ";".join(sat_chs),
        "mad_outlier_channels": ";".join(sorted(mad_outliers)),
        "detected_bad_channels": ";".join(detected_bads),
        "metadata_bad_channels": ";".join(sorted(meta_bads)),
        "bad_ch_exact_match": det_set == meta_set,
        "max_clip_pct": float(np.max(sat_fracs) * 100.0),
        "max_flat_diff_pct": float(np.max(flat_diff_fracs) * 100.0),
        "min_ch_std": float(np.min(stds)),
        "max_ch_std": float(np.max(stds)),
        "max_ptp": float(np.max(ptp)),
        "max_abs_amplitude": float(np.max(np.abs(raw))),
    }
    return trial_row, ch_rows


def run_eeg_audit(
    subjects: list[str],
    trials: list[str],
    repo_id: str = DEFAULT_REPO_ID,
    cache_dir: str | None = None,
    output_csv: Path | None = None,
    output_json: Path | None = None,
) -> pd.DataFrame:
    cdir = get_default_cache_dir(cache_dir)
    meta = load_metadata_bundle(repo_id=repo_id, cache_dir=cdir)
    expected_chs = meta["eeg_channels"]["channels"]
    bad_df = meta["bad_channels"]

    trial_rows: list[dict[str, Any]] = []
    all_ch_rows: list[dict[str, Any]] = []
    for sid in subjects:
        brow = bad_df[bad_df["subject_id"] == sid]
        meta_bads = (
            [c for c in str(brow.iloc[0]["bad_channels"]).split(";") if c]
            if len(brow) > 0 and str(brow.iloc[0]["bad_channels"]) != "nan"
            else []
        )
        for tid in trials:
            logger.info("Auditing EEG %s / %s", sid, tid)
            try:
                eeg_data = load_eeg_trial(sid, tid, repo_id=repo_id, cache_dir=cdir)
                trow, crows = audit_single_eeg(eeg_data, expected_chs, meta_bads)
                trial_rows.append(trow)
                all_ch_rows.extend(crows)
            except Exception as exc:
                trial_rows.append({"subject_id": sid, "trial_id": tid, "error": str(exc)})

    df = pd.DataFrame(trial_rows)
    ch_df = pd.DataFrame(all_ch_rows)

    if output_csv is not None:
        output_csv.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(output_csv, index=False)
        logger.info("Wrote EEG audit CSV to %s", output_csv)

        if not ch_df.empty:
            subj_csv = output_csv.parent / "eeg_subject_quality.csv"
            subj_agg = (
                df.groupby("subject_id", as_index=False)
                .agg(
                    n_trials=("trial_id", "count"),
                    mean_fs_hz=("measured_fs_hz", "mean"),
                    max_clip_pct=("max_clip_pct", "max"),
                    max_ptp=("max_ptp", "max"),
                    metadata_bads=("metadata_bad_channels", "first"),
                    bad_match_rate=("bad_ch_exact_match", "mean"),
                )
            )
            subj_agg.to_csv(subj_csv, index=False)

            ch_csv = output_csv.parent / "eeg_channel_quality.csv"
            ch_agg = (
                ch_df.groupby("channel", as_index=False)
                .agg(
                    mean_std=("std", "mean"),
                    mean_ptp=("ptp", "mean"),
                    max_clip_pct=("clip_pct", "max"),
                    mean_flat_pct=("flat_diff_pct", "mean"),
                    frac_in_metadata_bad=("in_metadata_bad", "mean"),
                    frac_detected_bad=("detected_bad", "mean"),
                )
            )
            ch_agg.to_csv(ch_csv, index=False)
            logger.info("Wrote subject/channel quality CSVs to %s", output_csv.parent)

    if output_json is not None:
        summary = {
            "n_subjects": len(subjects),
            "n_trials_per_subject": len(trials),
            "n_audited": int(len(df)),
            "n_errors": int(df["error"].notna().sum()) if "error" in df.columns else 0,
            "all_32_channels_match": bool(df["channels_match_expected"].all()) if "channels_match_expected" in df else False,
            "all_monotonic": bool(df["timestamps_monotonic"].all()) if "timestamps_monotonic" in df else False,
            "total_nans": int(df["n_nan"].sum()) if "n_nan" in df else -1,
            "total_infs": int(df["n_inf"].sum()) if "n_inf" in df else -1,
            "measured_fs_min": float(df["measured_fs_hz"].min()) if "measured_fs_hz" in df else None,
            "measured_fs_max": float(df["measured_fs_hz"].max()) if "measured_fs_hz" in df else None,
            "trials_with_any_saturation_ge_10pct": int((df["saturated_channels"].fillna("") != "").sum()) if "saturated_channels" in df else 0,
            "trials_with_any_flat_channel": int((df["flat_channels"].fillna("") != "").sum()) if "flat_channels" in df else 0,
            "bad_channel_exact_match_rate": float(df["bad_ch_exact_match"].mean()) if "bad_ch_exact_match" in df else 0.0,
        }
        output_json.parent.mkdir(parents=True, exist_ok=True)
        with open(output_json, "w", encoding="utf-8") as fh:
            json.dump(summary, fh, indent=2)
        logger.info("Wrote EEG audit summary JSON to %s", output_json)

    return df


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit EEG quality across all 16 MAESTRO subjects.")
    parser.add_argument("--subjects", nargs="+", default=ALL_SUBJECTS)
    parser.add_argument("--trials", nargs="+", default=["eval_001", "eval_025", "eval_050", "eval_075", "eval_100"])
    parser.add_argument("--repo-id", default=DEFAULT_REPO_ID)
    parser.add_argument("--cache-dir", default=None)
    parser.add_argument("--output-csv", type=Path, default=REPO_ROOT / "outputs" / "eeg_audit.csv")
    parser.add_argument("--output-json", type=Path, default=REPO_ROOT / "outputs" / "eeg_audit_summary.json")
    args = parser.parse_args()
    run_eeg_audit(
        subjects=args.subjects,
        trials=args.trials,
        repo_id=args.repo_id,
        cache_dir=args.cache_dir,
        output_csv=args.output_csv,
        output_json=args.output_json,
    )


if __name__ == "__main__":
    main()
