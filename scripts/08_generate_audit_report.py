"""Stage 1 / Iteration 3: Generate consolidated Stage 1 audit report (JSON + Markdown)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.utils.logging import get_logger
from src.utils.reproducibility import collect_environment_metadata

logger = get_logger("consolidated_report")


def _load_if_exists(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def generate_consolidated_report(output_dir: Path) -> dict[str, Any]:
    struct = _load_if_exists(output_dir / "dataset_structure_report.json")
    eeg = _load_if_exists(output_dir / "eeg_audit_summary.json")
    audio = _load_if_exists(output_dir / "audio_audit_summary.json")
    sync = _load_if_exists(output_dir / "synchronization_audit.json")
    splits = _load_if_exists(output_dir / "split_audit.json")
    leakage = _load_if_exists(output_dir / "leakage_audit.json")

    passed: list[str] = []
    flagged: list[str] = []
    inconclusive: list[str] = []

    if struct:
        passed.append(
            f"Dataset structure indexed ({struct['dataset']['total_files']} files, "
            f"rev={struct['dataset']['hf_revision_sha']})"
        )
    else:
        inconclusive.append("dataset_structure_report.json missing")

    if eeg and eeg.get("n_errors", 1) == 0:
        passed.append(
            f"EEG numerical integrity passed on {eeg['n_audited']} audited trials "
            f"({eeg.get('n_subjects', '?')} subjects, 0 NaNs/Infs, fs={eeg.get('measured_fs_min'):.4f}..{eeg.get('measured_fs_max'):.4f} Hz)"
        )
        if eeg["n_audited"] < 1600:
            inconclusive.append(f"EEG audit covered {eeg['n_audited']}/1600 main trials (representative sample)")
    else:
        inconclusive.append("EEG audit incomplete or had errors")

    if audio and audio.get("all_16khz") and audio.get("all_mono"):
        passed.append(f"Audio properties verified ({audio['n_audio_files_audited']} files, 16 kHz mono)")
        flagged.append(
            f"Acoustic confound confirmed: attended RMS={audio['attended_mean_rms']:.4f} vs "
            f"competitor RMS={audio['competitor_mean_rms']:.4f}; mitigated by qmatch"
        )
    else:
        inconclusive.append("Audio audit incomplete")

    if sync:
        n_clamped = sum(
            1
            for t in sync.get("trials", [])
            for spk in t.get("audio", {}).values()
            if spk.get("attendable") and spk.get("starts_after_anchor_clamped_i0")
        )
        passed.append(f"Synchronization parsed & audited on {sync['n_audited']} subject-trial pairs")
        if n_clamped > 0:
            flagged.append(
                f"{n_clamped} attendable audio stream-trials start after anchor_unix "
                "(official dataloader.py clamps i0=max(0,...) which shifts that device's start by ~80-160 ms; "
                "must be preserved for exact reproduction and documented as a potential alignment refinement)"
            )
    else:
        inconclusive.append("Synchronization audit missing")

    if splits:
        if splits["loso"]["all_folds_passed"] and splits["within"]["all_folds_passed"]:
            passed.append("All 16 LOSO folds and 5 within-subject folds passed disjointness & coverage checks")
        else:
            flagged.append("One or more official split folds failed validation")
    else:
        inconclusive.append("Split audit missing")

    if leakage:
        for chk in leakage.get("checks", []):
            st = chk["status"]
            if st == "FAIL":
                flagged.append(f"{chk['id']}: {chk['evidence']}")
            elif st in ("UNKNOWN", "PENDING_STAGE2_DATASET_TEST", "PASS_BY_DESIGN_TO_VERIFY_AT_STAGE2"):
                inconclusive.append(f"{chk['id']} ({st}): {chk['evidence']}")
            elif st == "KNOWN_LIMITATION":
                flagged.append(f"{chk['id']} ({st}): {chk['evidence']}")
    else:
        inconclusive.append("Leakage audit missing")

    consolidated = {
        "environment": collect_environment_metadata(str(REPO_ROOT)),
        "passed_checks": passed,
        "flagged_or_limitations": flagged,
        "inconclusive_or_pending": inconclusive,
        "remaining_blockers_before_training": [
            "Execute Stage 1 scripts 03, 05, 06, 07, 08 on Kaggle and review outputs.",
            "Decide whether Stage 2 baseline reproduces official i0=max(0,...) clamping verbatim before testing aligned start.",
            "Run Stage 2 audio_only_probe() and AADDataset leakage tests before starting GPU training.",
        ],
    }

    json_out = output_dir / "consolidated_audit_report.json"
    with open(json_out, "w", encoding="utf-8") as fh:
        json.dump(consolidated, fh, indent=2)

    md_lines = [
        "# MAESTRO Stage 1 Consolidated Audit Report",
        "",
        "## Passed Checks",
        *[f"- {x}" for x in passed],
        "",
        "## Flagged Findings & Known Limitations",
        *[f"- {x}" for x in flagged],
        "",
        "## Inconclusive / Pending Stage 2 Checks",
        *[f"- {x}" for x in inconclusive],
        "",
        "## Remaining Blockers Before Training",
        *[f"- {x}" for x in consolidated["remaining_blockers_before_training"]],
        "",
    ]
    md_out = output_dir / "consolidated_audit_report.md"
    md_out.write_text("\n".join(md_lines), encoding="utf-8")
    logger.info("Wrote consolidated audit report to %s and %s", json_out, md_out)
    return consolidated


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate consolidated Stage 1 audit report.")
    parser.add_argument("--output-dir", type=Path, default=REPO_ROOT / "outputs")
    args = parser.parse_args()
    generate_consolidated_report(args.output_dir)


if __name__ == "__main__":
    main()
