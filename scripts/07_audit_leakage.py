"""Stage 1 / Iteration 3: Run automated data-leakage audit across official MAESTRO splits."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data.dataset_access import fetch_csv_file, fetch_json_file
from src.data.hf_streaming import DEFAULT_REPO_ID, get_default_cache_dir
from src.splits.leakage_audit import run_leakage_audit
from src.splits.official_split_loader import load_loso_splits, load_within_splits
from src.utils.logging import get_logger

logger = get_logger("audit_leakage")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run MAESTRO Stage 1 data-leakage audit.")
    parser.add_argument("--repo-id", default=DEFAULT_REPO_ID)
    parser.add_argument("--cache-dir", default=None)
    parser.add_argument("--output", type=Path, default=REPO_ROOT / "outputs" / "leakage_audit.json")
    args = parser.parse_args()

    cdir = get_default_cache_dir(args.cache_dir)
    loso_folds = load_loso_splits(repo_id=args.repo_id, cache_dir=cdir)
    within_folds = load_within_splits(repo_id=args.repo_id, cache_dir=cdir)
    trials_df = fetch_csv_file("metadata/trials.csv", repo_id=args.repo_id, cache_dir=cdir)
    audio_manifest = fetch_json_file("metadata/audio_manifest.json", repo_id=args.repo_id, cache_dir=cdir)

    report: dict[str, Any] = run_leakage_audit(
        loso_folds=loso_folds,
        within_folds=within_folds,
        trials_df=trials_df,
        audio_manifest=audio_manifest,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2)
    logger.info("Wrote leakage audit to %s", args.output)


if __name__ == "__main__":
    main()
