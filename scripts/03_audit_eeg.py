"""Stage 1 / Iteration 2: Multi-subject EEG quality audit for MAESTRO."""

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


def audit_single_eeg(eeg_data: dict[str, Any], expected_channels: list[str], meta_bads: list[str]) -> dict[str, Any]:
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
    flat_chs = [ch_names[i] for i, s in enumerate(stds) if s < 1e-9]
    sat_fracs = np.mean(np.abs(raw) >= ADC_CLIP, axis=0)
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

    return {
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
        "metadata_bad_channels": ";".join(meta_bads),
        "min_ch_std": float(np.min(stds)),
        "max_ch_std": float(np.max(stds)),
        "max_abs_amplitude": float(np.max(np.abs(raw))),
    }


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

    rows: list[dict[str, Any]] = []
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
                rows.append(audit_single_eeg(eeg_data, expected_chs, meta_bads))
            except Exception as exc:
                rows.append({"subject_id": sid, "trial_id": tid, "error": str(exc)})

    df = pd.DataFrame(rows)
    if output_csv is not None:
        output_csv.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(output_csv, index=False)
        logger.info("Wrote EEG audit CSV to %s", output_csv)

    if output_json is not None:
        summary = {
            "n_audited": int(len(df)),
            "n_errors": int(df["error"].notna().sum()) if "error" in df.columns else 0,
            "all_32_channels_match": bool(df["channels_match_expected"].all()) if "channels_match_expected" in df else False,
            "all_monotonic": bool(df["timestamps_monotonic"].all()) if "timestamps_monotonic" in df else False,
            "total_nans": int(df["n_nan"].sum()) if "n_nan" in df else -1,
            "total_infs": int(df["n_inf"].sum()) if "n_inf" in df else -1,
            "measured_fs_min": float(df["measured_fs_hz"].min()) if "measured_fs_hz" in df else None,
            "measured_fs_max": float(df["measured_fs_hz"].max()) if "measured_fs_hz" in df else None,
        }
        output_json.parent.mkdir(parents=True, exist_ok=True)
        with open(output_json, "w", encoding="utf-8") as fh:
            json.dump(summary, fh, indent=2)
        logger.info("Wrote EEG audit summary JSON to %s", output_json)

    return df


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit EEG quality across representative MAESTRO trials.")
    parser.add_argument("--subjects", nargs="+", default=["S01", "S02", "S05", "S10", "S16"])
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
