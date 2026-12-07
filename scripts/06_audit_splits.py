"""Stage 1 / Iteration 3: Validate all 16 LOSO and 5 within-subject official splits."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data.dataset_access import fetch_csv_file
from src.data.hf_streaming import DEFAULT_REPO_ID, get_default_cache_dir
from src.splits.official_split_loader import load_loso_splits, load_within_splits
from src.splits.split_validator import validate_loso_folds, validate_within_folds
from src.utils.logging import get_logger

logger = get_logger("audit_splits")


def run_split_audit(
    repo_id: str = DEFAULT_REPO_ID,
    cache_dir: str | None = None,
    output_path: Path | None = None,
) -> dict[str, Any]:
    cdir = get_default_cache_dir(cache_dir)
    logger.info("Fetching official LOSO (16) and within-subject (5) split files...")
    loso_folds = load_loso_splits(repo_id=repo_id, cache_dir=cdir)
    within_folds = load_within_splits(repo_id=repo_id, cache_dir=cdir)
    trials_df = fetch_csv_file("metadata/trials.csv", repo_id=repo_id, cache_dir=cdir)

    loso_report = validate_loso_folds(loso_folds)
    within_report = validate_within_folds(within_folds, trials_df)

    report = {
        "loso": loso_report,
        "within": within_report,
        "stimulus_sharing_note": (
            "MAESTRO reuses the same 100 main audio trials across all 16 subjects. "
            "LOSO is subject-disjoint but NOT stimulus-disjoint; within-subject is trial/stimulus-disjoint."
        ),
    }

    out = output_path or (REPO_ROOT / "outputs" / "split_audit.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2)
    logger.info("Wrote split audit to %s", out)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit all official MAESTRO LOSO and within-subject splits.")
    parser.add_argument("--repo-id", default=DEFAULT_REPO_ID)
    parser.add_argument("--cache-dir", default=None)
    parser.add_argument("--output", type=Path, default=REPO_ROOT / "outputs" / "split_audit.json")
    args = parser.parse_args()
    run_split_audit(repo_id=args.repo_id, cache_dir=args.cache_dir, output_path=args.output)


if __name__ == "__main__":
    main()
