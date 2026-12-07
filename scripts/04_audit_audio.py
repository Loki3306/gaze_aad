"""Stage 1 / Iteration 2: Audio and candidate-construction audit for MAESTRO."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import kurtosis, skew

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data.audio_loader import extract_official_envelope, load_trial_audio_files
from src.data.dataset_access import fetch_json_file
from src.data.hf_streaming import DEFAULT_REPO_ID, get_default_cache_dir
from src.data.trial_loader import load_metadata_bundle
from src.utils.logging import get_logger

logger = get_logger("audit_audio")


def quantile_match_4ch(A: np.ndarray) -> np.ndarray:
    """Apply official MAESTRO `quantile_match_candidates` on `(K, T)` array."""
    K, T = A.shape
    order = np.argsort(A, axis=1, kind="stable")
    ranks = np.empty_like(order)
    np.put_along_axis(ranks, order, np.broadcast_to(np.arange(T), (K, T)), axis=1)
    ref = np.sort(A, axis=1).mean(axis=0, keepdims=True)
    matched = np.take_along_axis(np.broadcast_to(ref, (K, T)), ranks, axis=1)
    mu = matched.mean(axis=1, keepdims=True)
    sd = matched.std(axis=1, keepdims=True) + 1e-8
    return ((matched - mu) / sd).astype(np.float32)


def run_audio_audit(
    trials: list[str],
    repo_id: str = DEFAULT_REPO_ID,
    cache_dir: str | None = None,
    output_csv: Path | None = None,
    output_json: Path | None = None,
) -> pd.DataFrame:
    cdir = get_default_cache_dir(cache_dir)
    meta = load_metadata_bundle(repo_id=repo_id, cache_dir=cdir)
    audio_manifest = fetch_json_file("metadata/audio_manifest.json", repo_id=repo_id, cache_dir=cdir)
    trials_df = meta["trials"].set_index("trial_id")
    spk_meta = {int(s["speaker"]): s for s in meta["audio_layout"]["speakers"]}

    rows: list[dict[str, Any]] = []
    qmatch_checks: list[dict[str, Any]] = []

    for tid in trials:
        logger.info("Auditing audio for %s", tid)
        att_spk = int(trials_df.loc[tid, "attended_speaker"])
        afiles = load_trial_audio_files(tid, audio_manifest, repo_id=repo_id, cache_dir=cdir)

        att_envs = []
        for spk_num, ainfo in sorted(afiles.items()):
            smeta = spk_meta.get(spk_num, {})
            attendable = bool(smeta.get("attendable", spk_num <= 4))
            env = extract_official_envelope(ainfo["waveform"], ainfo["sample_rate"], 64)
            if attendable:
                att_envs.append(env)

            rows.append({
                "trial_id": tid,
                "speaker": spk_num,
                "device": smeta.get("device"),
                "channel_lr": smeta.get("channel"),
                "azimuth_deg": smeta.get("azimuth_deg"),
                "attendable": attendable,
                "is_attended": spk_num == att_spk,
                "sample_rate_hz": ainfo["sample_rate"],
                "n_samples": ainfo["n_samples"],
                "n_channels": ainfo["n_channels"],
                "duration_sec": ainfo["duration_sec"],
                "rms": ainfo["rms"],
                "peak": ainfo["peak"],
                "env_kurtosis_raw": float(kurtosis(env)),
                "env_skew_raw": float(skew(env)),
            })

        # Verify qmatch equalization across the 4 attendable envelopes
        min_t = min(len(e) for e in att_envs)
        A = np.stack([e[:min_t] for e in att_envs], axis=0)
        A_qm = quantile_match_4ch(A)
        kurt_raw = [float(kurtosis(A[k])) for k in range(4)]
        kurt_qm = [float(kurtosis(A_qm[k])) for k in range(4)]
        qmatch_checks.append({
            "trial_id": tid,
            "attended_speaker": att_spk,
            "raw_kurtosis_range": float(max(kurt_raw) - min(kurt_raw)),
            "qmatch_kurtosis_range": float(max(kurt_qm) - min(kurt_qm)),
        })

    df = pd.DataFrame(rows)
    if output_csv is not None:
        output_csv.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(output_csv, index=False)
        logger.info("Wrote audio audit CSV to %s", output_csv)

    if output_json is not None:
        summary = {
            "n_trials_audited": len(trials),
            "n_audio_files_audited": len(df),
            "all_16khz": bool((df["sample_rate_hz"] == 16000).all()),
            "all_mono": bool((df["n_channels"] == 1).all()),
            "attended_mean_rms": float(df[df["is_attended"]]["rms"].mean()),
            "competitor_mean_rms": float(df[(df["attendable"]) & (~df["is_attended"])]["rms"].mean()),
            "distractor_mean_rms": float(df[~df["attendable"]]["rms"].mean()),
            "qmatch_checks": qmatch_checks,
        }
        output_json.parent.mkdir(parents=True, exist_ok=True)
        with open(output_json, "w", encoding="utf-8") as fh:
            json.dump(summary, fh, indent=2)
        logger.info("Wrote audio audit summary JSON to %s", output_json)

    return df


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit MAESTRO audio files and candidate construction.")
    parser.add_argument("--trials", nargs="+", default=["eval_001", "eval_025", "eval_050", "eval_075", "eval_100"])
    parser.add_argument("--repo-id", default=DEFAULT_REPO_ID)
    parser.add_argument("--cache-dir", default=None)
    parser.add_argument("--output-csv", type=Path, default=REPO_ROOT / "outputs" / "audio_audit.csv")
    parser.add_argument("--output-json", type=Path, default=REPO_ROOT / "outputs" / "audio_audit_summary.json")
    args = parser.parse_args()
    run_audio_audit(
        trials=args.trials,
        repo_id=args.repo_id,
        cache_dir=args.cache_dir,
        output_csv=args.output_csv,
        output_json=args.output_json,
    )


if __name__ == "__main__":
    main()
