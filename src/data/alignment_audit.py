"""Forensic audit of subject-specific MAESTRO audio timing and cache reuse."""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

from src.data.hf_streaming import DEFAULT_REPO_ID, get_default_cache_dir
from src.data.trial_loader import load_metadata_bundle, load_timing_json
from src.preprocessing.eeg_preprocessing import TARGET_FS
from src.synchronization.clock_alignment import get_audio_device_start_unix
from src.synchronization.timing_parser import parse_timing_json


def compute_timing_fingerprint(tinfo_or_raw: Any) -> str:
    """Deterministic SHA-256 fingerprint of subject-trial synchronization parameters."""
    if hasattr(tinfo_or_raw, "anchor_unix"):
        payload = {
            "anchor_unix": round(float(tinfo_or_raw.anchor_unix), 6),
            "overlap_sec": round(float(tinfo_or_raw.overlap_sec), 6),
            "audio_t0_unix": round(float(tinfo_or_raw.audio_t0_unix), 6),
            "audio_device_t0_unix": {
                str(k): round(float(v), 6)
                for k, v in sorted(tinfo_or_raw.audio_device_t0_unix.items())
            },
            "eeg_first_sample_unix": round(float(tinfo_or_raw.eeg_first_sample_unix), 6),
        }
    else:
        payload = tinfo_or_raw
    raw = json.dumps(payload, sort_keys=True).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:16]


def summarize_alignment_audit_rows(
    rows: list[dict[str, Any]],
    reference_subject: str = "S01",
) -> dict[str, Any]:
    """Compute per-speaker/subject offset divergence summary statistics vs reference_subject."""
    if not rows:
        return {
            "n_rows": 0,
            "reference_subject": reference_subject,
            "mean_abs_diff_ms": 0.0,
            "median_abs_diff_ms": 0.0,
            "p95_abs_diff_ms": 0.0,
            "max_abs_diff_ms": 0.0,
            "mean_abs_diff_samples_64hz": 0.0,
            "max_abs_diff_samples_64hz": 0.0,
            "n_listeners_affected": 0,
            "n_trials_affected": 0,
        }

    non_ref = [r for r in rows if r["subject_id"] != reference_subject]
    diffs_ms = np.abs(np.array([float(r["alignment_difference_ms"]) for r in non_ref], dtype=np.float64))
    diffs_samp = np.abs(np.array([float(r["alignment_difference_samples"]) for r in non_ref], dtype=np.float64))
    affected_subjs = sorted({r["subject_id"] for r in non_ref if abs(float(r["alignment_difference_samples"])) >= 0.5})
    affected_trials = sorted({r["trial_id"] for r in non_ref if abs(float(r["alignment_difference_samples"])) >= 0.5})

    if len(diffs_ms) == 0:
        return {
            "n_rows": len(rows),
            "reference_subject": reference_subject,
            "mean_abs_diff_ms": 0.0,
            "median_abs_diff_ms": 0.0,
            "p95_abs_diff_ms": 0.0,
            "max_abs_diff_ms": 0.0,
            "mean_abs_diff_samples_64hz": 0.0,
            "max_abs_diff_samples_64hz": 0.0,
            "n_listeners_affected": 0,
            "n_trials_affected": 0,
        }

    return {
        "n_rows": len(rows),
        "reference_subject": reference_subject,
        "mean_abs_diff_ms": float(np.mean(diffs_ms)),
        "median_abs_diff_ms": float(np.median(diffs_ms)),
        "p95_abs_diff_ms": float(np.percentile(diffs_ms, 95)),
        "max_abs_diff_ms": float(np.max(diffs_ms)),
        "mean_abs_diff_samples_64hz": float(np.mean(diffs_samp)),
        "max_abs_diff_samples_64hz": float(np.max(diffs_samp)),
        "n_listeners_affected": len(affected_subjs),
        "n_trials_affected": len(affected_trials),
        "affected_subjects": affected_subjs,
    }


def audit_subject_timing_offsets(
    subjects: list[str] | None = None,
    trial_ids: list[str] | None = None,
    repo_id: str = DEFAULT_REPO_ID,
    cache_dir: str | Path | None = None,
    reference_subject: str = "S01",
) -> dict[str, Any]:
    """Load timing JSONs across listeners and quantify speaker alignment differences."""
    cdir = get_default_cache_dir(str(cache_dir) if cache_dir else None)
    meta = load_metadata_bundle(repo_id=repo_id, cache_dir=cdir)
    trials_df = meta["trials"]
    trials_df = trials_df[trials_df["kind"] == "main"].copy()
    if trial_ids is not None:
        tset = set(trial_ids)
        trials_df = trials_df[trials_df["trial_id"].isin(tset)].copy()

    subj_list = subjects or [f"S{i:02d}" for i in range(1, 17)]
    attendable = sorted(
        [spk for spk in meta["audio_layout"]["speakers"] if spk.get("attendable", True)],
        key=lambda x: int(x["speaker"]),
    )

    raw_rows: list[dict[str, Any]] = []
    ref_offsets: dict[tuple[str, int], float] = {}

    # Ensure reference_subject is processed first for offset comparison
    ordered_subjs = [reference_subject] + [s for s in subj_list if s != reference_subject]
    for sid in ordered_subjs:
        if sid not in subj_list and sid != reference_subject:
            continue
        for _, row in trials_df.iterrows():
            tid = str(row["trial_id"])
            tinfo = parse_timing_json(load_timing_json(sid, tid, repo_id=repo_id, cache_dir=cdir))
            for spk in attendable:
                spk_id = int(spk["speaker"])
                dev_id = spk.get("device")
                dev_t0, _ = get_audio_device_start_unix(dev_id, tinfo)
                offset_ms = (dev_t0 - tinfo.anchor_unix) * 1000.0
                offset_samp = (dev_t0 - tinfo.anchor_unix) * TARGET_FS
                if sid == reference_subject:
                    ref_offsets[(tid, spk_id)] = offset_ms
                ref_ms = ref_offsets.get((tid, spk_id), offset_ms)
                diff_ms = offset_ms - ref_ms
                diff_samp = diff_ms * TARGET_FS / 1000.0
                raw_rows.append({
                    "trial_id": tid,
                    "subject_id": sid,
                    "speaker_id": spk_id,
                    "anchor_unix": tinfo.anchor_unix,
                    "audio_device_start_unix": dev_t0,
                    "offset_ms": round(offset_ms, 4),
                    "offset_samples_64hz": round(offset_samp, 4),
                    "reference_subject": reference_subject,
                    "alignment_difference_ms": round(diff_ms, 4),
                    "alignment_difference_samples": round(diff_samp, 4),
                })

    summary = summarize_alignment_audit_rows(raw_rows, reference_subject=reference_subject)
    return {"summary": summary, "rows": raw_rows}


def audit_legacy_npz_cache_reuse(
    cache_dir: str | Path,
    proc_subdir: str = "preprocessed_64hz_temporal_6ch_fc_cp_good_subset_car",
    reference_subject: str = "S01",
) -> dict[str, Any]:
    """Check whether historical `.npz` caches contain identical `aud_0..3` arrays across listeners."""
    proc_dir = Path(cache_dir) / proc_subdir
    if not proc_dir.exists():
        return {"exists": False, "proc_dir": str(proc_dir), "n_files": 0, "n_identical_to_ref": 0}

    files = sorted(proc_dir.glob("*.npz"))
    by_tid: dict[str, dict[str, Path]] = {}
    for p in files:
        stem = p.stem
        if "_" not in stem:
            continue
        sid, tid = stem.split("_", 1)
        by_tid.setdefault(tid, {})[sid] = p

    n_identical = 0
    n_checked_pairs = 0
    n_versioned = 0
    for tid, smap in sorted(by_tid.items()):
        if reference_subject not in smap:
            continue
        ref_z = np.load(smap[reference_subject], allow_pickle=False)
        if "preproc_version" in ref_z:
            n_versioned += 1
        ref_aud = [ref_z[f"aud_{k}"] for k in range(4)]
        for sid, p in sorted(smap.items()):
            if sid == reference_subject:
                continue
            z = np.load(p, allow_pickle=False)
            if "preproc_version" in z:
                n_versioned += 1
            n_checked_pairs += 1
            same_shape = all(z[f"aud_{k}"].shape == ref_aud[k].shape for k in range(4))
            if same_shape and all(np.allclose(z[f"aud_{k}"], ref_aud[k], atol=1e-6) for k in range(4)):
                n_identical += 1

    return {
        "exists": True,
        "proc_dir": str(proc_dir),
        "n_files": len(files),
        "n_checked_pairs": n_checked_pairs,
        "n_identical_to_ref": n_identical,
        "n_versioned_files": n_versioned,
    }


def write_alignment_audit_outputs(
    audit_res: dict[str, Any],
    out_dir: str | Path,
) -> Path:
    out_p = Path(out_dir)
    out_p.mkdir(parents=True, exist_ok=True)
    rows = audit_res["rows"]
    if rows:
        with open(out_p / "subject_alignment_offsets.csv", "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
    (out_p / "subject_alignment_summary.json").write_text(
        json.dumps(audit_res["summary"], indent=2),
        encoding="utf-8",
    )
    return out_p
