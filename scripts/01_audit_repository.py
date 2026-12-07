"""Stage 1 / Iteration 1: Audit the remote MAESTRO Hugging Face repository structure.

Lists all files in `aspire-osu/maestro-eeg-dataset` without downloading large media
or parquet files, selectively inspects small metadata and split JSON files, and
writes `outputs/dataset_structure_report.json`.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

# Allow running as `python scripts/01_audit_repository.py` from repo root
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data.dataset_access import fetch_csv_file, fetch_json_file
from src.data.hf_streaming import (
    DEFAULT_REPO_ID,
    categorize_hf_files,
    get_default_cache_dir,
    list_repo_files,
)
from src.utils.logging import get_logger
from src.utils.reproducibility import collect_environment_metadata

logger = get_logger("audit_repository")

_SUBJ_RE = re.compile(r"subject=(S\d+)")
_TRIAL_RE = re.compile(r"trial=([^/.]+)")


def _extract_subject_trial_stats(paths: list[str]) -> dict[str, Any]:
    subjects: set[str] = set()
    trials_per_subj: dict[str, int] = defaultdict(int)
    trial_kinds: dict[str, int] = defaultdict(int)

    for p in paths:
        sm = _SUBJ_RE.search(p)
        tm = _TRIAL_RE.search(p)
        if sm:
            sid = sm.group(1)
            subjects.add(sid)
            trials_per_subj[sid] += 1
        if tm:
            tid = tm.group(1)
            prefix = tid.split("_")[0] if "_" in tid else "unknown"
            trial_kinds[prefix] += 1

    counts = list(trials_per_subj.values())
    return {
        "file_count": len(paths),
        "unique_subjects": sorted(subjects),
        "n_subjects": len(subjects),
        "trials_per_subject_min": min(counts) if counts else 0,
        "trials_per_subject_max": max(counts) if counts else 0,
        "trial_id_prefixes": dict(sorted(trial_kinds.items())),
        "sample_paths": paths[:5],
    }


def _extract_audio_stats(paths: list[str]) -> dict[str, Any]:
    trial_dirs: set[str] = set()
    speaker_counts: dict[str, int] = defaultdict(int)
    for p in paths:
        parts = Path(p).parts
        # Expected: media/audio/<trial_id>/<filename>.flac
        if len(parts) >= 4:
            trial_dirs.add(parts[2])
        fname = Path(p).name
        m = re.match(r"(speaker\d+)_", fname)
        if m:
            speaker_counts[m.group(1)] += 1
    return {
        "file_count": len(paths),
        "unique_trial_dirs": len(trial_dirs),
        "sample_trial_dirs": sorted(trial_dirs)[:5],
        "speaker_file_counts": dict(sorted(speaker_counts.items())),
        "sample_paths": paths[:8],
    }


def run_audit(
    repo_id: str = DEFAULT_REPO_ID,
    output_path: Path | None = None,
    cache_dir: str | None = None,
) -> dict[str, Any]:
    logger.info("Listing repository files for %s ...", repo_id)
    files, revision = list_repo_files(repo_id=repo_id)
    cat_info = categorize_hf_files(files)
    cats = cat_info["categories"]

    logger.info(
        "Found %d total files (revision=%s). Categories: %s",
        cat_info["total_files"],
        revision,
        cat_info["category_counts"],
    )

    cdir = get_default_cache_dir(cache_dir)

    # Inspect small metadata files
    metadata_summary: dict[str, Any] = {"files": cats.get("metadata", [])}
    for mpath in cats.get("metadata", []):
        fname = Path(mpath).name
        try:
            if fname.endswith(".csv"):
                df = fetch_csv_file(mpath, repo_id=repo_id, cache_dir=cdir)
                info: dict[str, Any] = {
                    "rows": int(len(df)),
                    "columns": list(df.columns),
                    "head": df.head(5).to_dict(orient="records"),
                }
                if "kind" in df.columns:
                    info["kind_counts"] = df["kind"].value_counts(dropna=False).to_dict()
                if "attended_speaker" in df.columns:
                    info["attended_speaker_counts"] = (
                        df["attended_speaker"].value_counts(dropna=False).sort_index().to_dict()
                    )
                metadata_summary[fname] = info
            elif fname.endswith(".json"):
                obj = fetch_json_file(mpath, repo_id=repo_id, cache_dir=cdir)
                metadata_summary[fname] = obj
        except Exception as exc:
            metadata_summary[fname] = {"error": str(exc)}

    # Inspect split files (schema + counts only in Iteration 1)
    split_files = cats.get("splits", [])
    loso_files = [p for p in split_files if "/loso/" in p]
    within_files = [p for p in split_files if "/within/" in p]
    splits_summary: dict[str, Any] = {
        "total_split_files": len(split_files),
        "loso_files": loso_files,
        "within_files": within_files,
        "samples": {},
    }
    for label, sample_list in [("loso_first", loso_files[:1]), ("within_first", within_files[:1])]:
        if sample_list:
            try:
                sample_obj = fetch_json_file(sample_list[0], repo_id=repo_id, cache_dir=cdir)
                splits_summary["samples"][label] = {
                    "path": sample_list[0],
                    "keys": sorted(sample_obj.keys()),
                    "setting": sample_obj.get("setting"),
                    "fold": sample_obj.get("fold"),
                    "preview": {
                        k: (v[:5] if isinstance(v, list) else v)
                        for k, v in sample_obj.items()
                    },
                }
            except Exception as exc:
                splits_summary["samples"][label] = {"path": sample_list[0], "error": str(exc)}

    report: dict[str, Any] = {
        "environment": collect_environment_metadata(str(REPO_ROOT)),
        "dataset": {
            "repo_id": repo_id,
            "hf_revision_sha": revision,
            "total_files": cat_info["total_files"],
            "category_counts": cat_info["category_counts"],
            "extension_counts": cat_info["extension_counts"],
        },
        "conventions": {
            "eeg": _extract_subject_trial_stats(cats.get("eeg", [])),
            "gaze": _extract_subject_trial_stats(cats.get("gaze", [])),
            "imu": _extract_subject_trial_stats(cats.get("imu", [])),
            "timing": _extract_subject_trial_stats(cats.get("timing", [])),
            "audio": _extract_audio_stats(cats.get("audio", [])),
            "video": {
                "file_count": len(cats.get("video", [])),
                "sample_paths": cats.get("video", [])[:5],
            },
            "other": cats.get("other", []),
        },
        "eeg_only_file_requirements": {
            "required": ["data/eeg/", "media/audio/", "media/timing/", "metadata/", "splits/"],
            "excluded": ["data/gaze/", "data/imu/", "media/video/"],
        },
        "metadata_summary": metadata_summary,
        "splits_summary": splits_summary,
    }

    out = output_path or (REPO_ROOT / "outputs" / "dataset_structure_report.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2, default=str)
    logger.info("Wrote dataset structure report to %s", out)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit MAESTRO HF dataset structure.")
    parser.add_argument("--repo-id", default=DEFAULT_REPO_ID, help="HF dataset repo ID")
    parser.add_argument(
        "--output",
        type=Path,
        default=REPO_ROOT / "outputs" / "dataset_structure_report.json",
        help="Output JSON report path",
    )
    parser.add_argument(
        "--cache-dir",
        default=None,
        help="Cache directory for small metadata/split downloads (outside git repo)",
    )
    args = parser.parse_args()
    run_audit(repo_id=args.repo_id, output_path=args.output, cache_dir=args.cache_dir)


if __name__ == "__main__":
    main()
