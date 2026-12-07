"""Stage 1 / Iteration 2: EEG-to-audio synchronization audit across representative trials."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data.audio_loader import load_trial_audio_files
from src.data.dataset_access import fetch_json_file
from src.data.hf_streaming import DEFAULT_REPO_ID, get_default_cache_dir
from src.data.trial_loader import load_eeg_trial, load_metadata_bundle, load_timing_json
from src.synchronization.synchronization_audit import audit_trial_synchronization
from src.utils.logging import get_logger

logger = get_logger("audit_sync")


def run_sync_audit(
    subjects: list[str],
    trials: list[str],
    repo_id: str = DEFAULT_REPO_ID,
    cache_dir: str | None = None,
    output_csv: Path | None = None,
    output_json: Path | None = None,
) -> pd.DataFrame:
    cdir = get_default_cache_dir(cache_dir)
    meta = load_metadata_bundle(repo_id=repo_id, cache_dir=cdir)
    audio_manifest = fetch_json_file("metadata/audio_manifest.json", repo_id=repo_id, cache_dir=cdir)

    audio_cache: dict[str, dict[int, dict[str, Any]]] = {}
    rows: list[dict[str, Any]] = []
    detailed: list[dict[str, Any]] = []

    for tid in trials:
        audio_cache[tid] = load_trial_audio_files(tid, audio_manifest, repo_id=repo_id, cache_dir=cdir)

    for sid in subjects:
        for tid in trials:
            logger.info("Auditing synchronization %s / %s", sid, tid)
            eeg_data = load_eeg_trial(sid, tid, repo_id=repo_id, cache_dir=cdir)
            timing_json = load_timing_json(sid, tid, repo_id=repo_id, cache_dir=cdir)
            rep = audit_trial_synchronization(
                subject_id=sid,
                trial_id=tid,
                eeg_t_sec=eeg_data["t_sec"],
                audio_files=audio_cache[tid],
                audio_layout=meta["audio_layout"],
                timing_json=timing_json,
            )
            detailed.append(rep)

            eeg_r = rep["eeg"]
            spk1 = rep["audio"][1]
            spk3 = rep["audio"][3]
            rows.append({
                "subject_id": sid,
                "trial_id": tid,
                "overlap_sec": rep["align"]["overlap_sec"],
                "common_samples_64hz": rep["align"]["common_samples_64hz"],
                "eeg_covers_anchor": eeg_r["covers_anchor"],
                "eeg_covers_end": eeg_r["covers_end"],
                "eeg_pre_anchor_sec": eeg_r["eeg_pre_anchor_sec"],
                "eeg_post_end_sec": eeg_r["eeg_post_end_sec"],
                "eeg_measured_fs_hz": eeg_r["measured_fs_hz"],
                "eeg_drift_ppm": eeg_r["clock_drift_ppm_vs_nominal"],
                "dev1_pre_anchor_sec": spk1["pre_anchor_sec"],
                "dev2_pre_anchor_sec": spk3["pre_anchor_sec"],
                "dev1_start_offset_ms": spk1["start_offset_from_anchor_ms"],
                "dev2_start_offset_ms": spk3["start_offset_from_anchor_ms"],
                "tobii_gaze_trim_sec": rep["tobii_clock_documentation"]["gaze_trim_sec"],
            })

    df = pd.DataFrame(rows)
    if output_csv is not None:
        output_csv.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(output_csv, index=False)
        logger.info("Wrote synchronization CSV to %s", output_csv)

    if output_json is not None:
        output_json.parent.mkdir(parents=True, exist_ok=True)
        with open(output_json, "w", encoding="utf-8") as fh:
            json.dump({"n_audited": len(detailed), "trials": detailed}, fh, indent=2)
        logger.info("Wrote synchronization JSON to %s", output_json)

    return df


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit EEG-to-audio synchronization across MAESTRO trials.")
    parser.add_argument("--subjects", nargs="+", default=["S01", "S02", "S05", "S10", "S16"])
    parser.add_argument("--trials", nargs="+", default=["eval_001", "eval_025", "eval_050", "eval_075", "eval_100"])
    parser.add_argument("--repo-id", default=DEFAULT_REPO_ID)
    parser.add_argument("--cache-dir", default=None)
    parser.add_argument("--output-csv", type=Path, default=REPO_ROOT / "outputs" / "synchronization_audit.csv")
    parser.add_argument("--output-json", type=Path, default=REPO_ROOT / "outputs" / "synchronization_audit.json")
    args = parser.parse_args()
    run_sync_audit(
        subjects=args.subjects,
        trials=args.trials,
        repo_id=args.repo_id,
        cache_dir=args.cache_dir,
        output_csv=args.output_csv,
        output_json=args.output_json,
    )


if __name__ == "__main__":
    main()
