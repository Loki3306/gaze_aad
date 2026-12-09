"""Forensic audit script for subject-specific MAESTRO audio timing and cache reuse."""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data.alignment_audit import (
    audit_legacy_npz_cache_reuse,
    audit_subject_timing_offsets,
    write_alignment_audit_outputs,
)
from src.data.hf_streaming import get_default_cache_dir


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Audit MAESTRO per-subject audio timing offsets and legacy cache reuse")
    p.add_argument("--cache-dir", default=None)
    p.add_argument("--out-dir", default=None)
    p.add_argument("--reference-subject", default="S01")
    p.add_argument("--subjects", nargs="+", default=None)
    p.add_argument("--trial-ids", nargs="+", default=None)
    p.add_argument(
        "--check-cache-subdir",
        default="preprocessed_64hz_temporal_6ch_fc_cp_good_subset_car",
    )
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> dict:
    args = parse_args(argv)
    cdir = get_default_cache_dir(args.cache_dir)
    audit = audit_subject_timing_offsets(
        subjects=args.subjects,
        trial_ids=args.trial_ids,
        cache_dir=cdir,
        reference_subject=args.reference_subject,
    )
    cache_check = audit_legacy_npz_cache_reuse(
        cdir,
        proc_subdir=args.check_cache_subdir,
        reference_subject=args.reference_subject,
    )
    audit["summary"]["legacy_cache_check"] = cache_check

    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_dir = Path(args.out_dir) if args.out_dir else (REPO_ROOT / "outputs" / f"alignment_audit_{ts}")
    write_alignment_audit_outputs(audit, out_dir)
    print(json.dumps(audit["summary"], indent=2))
    return audit


if __name__ == "__main__":
    main()
