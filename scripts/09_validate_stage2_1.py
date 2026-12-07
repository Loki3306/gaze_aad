"""Stage 2.1 Validation: Audio-only probe (raw vs qmatch), AADDataset parity, and isolation checks.

Selectively retrieves ONLY required metadata, splits, audio (100 main trials),
timing, and a small EEG subset (never gaze, IMU, or video; never full dataset).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data.audio_loader import load_trial_audio_files
from src.data.dataset_access import fetch_json_file
from src.data.hf_streaming import DEFAULT_REPO_ID, PINNED_REVISION, get_default_cache_dir
from src.data.trial_loader import load_eeg_trial, load_metadata_bundle, load_timing_json
from src.preprocessing.audio_preprocessing import (
    N_SPEAKERS,
    audio_only_probe,
    extract_trial_attendable_envelopes,
    make_candidate_bank,
)
from src.preprocessing.eeg_preprocessing import preprocess_and_align_eeg
from src.preprocessing.windowing import (
    AADDataset,
    carve_inner_val,
    carve_inner_val_content,
    window_trial_arrays,
)
from src.synchronization.timing_parser import parse_timing_json
from src.utils.logging import get_logger
from src.utils.reproducibility import collect_environment_metadata, set_seed

logger = get_logger("validate_stage2_1")


def run_stage2_1_validation(
    repo_id: str = DEFAULT_REPO_ID,
    cache_dir: str | None = None,
    output_dir: Path | None = None,
    window_secs: list[float] | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    set_seed(seed)
    cdir = get_default_cache_dir(cache_dir)
    out_dir = output_dir or (REPO_ROOT / "outputs")
    out_dir.mkdir(parents=True, exist_ok=True)
    win_list = window_secs or [30.0, 10.0, 5.0]

    meta = load_metadata_bundle(repo_id=repo_id, cache_dir=cdir)
    audio_manifest = fetch_json_file("metadata/audio_manifest.json", repo_id=repo_id, cache_dir=cdir)
    trials_df = meta["trials"]
    main_df = trials_df[trials_df["kind"] == "main"].copy()

    # 1. Build 100-trial audio envelope bank (using S01 timing anchors for slicing)
    logger.info("Extracting attendable audio envelopes for %d main trials...", len(main_df))
    trial_envs: list[tuple[str, int, list[np.ndarray]]] = []
    for _, row in main_df.iterrows():
        tid = str(row["trial_id"])
        att_spk = int(row["attended_speaker"])
        afiles = load_trial_audio_files(tid, audio_manifest, repo_id=repo_id, cache_dir=cdir)
        tjson = load_timing_json("S01", tid, repo_id=repo_id, cache_dir=cdir)
        tinfo = parse_timing_json(tjson)
        envs = extract_trial_attendable_envelopes(afiles, meta["audio_layout"], tinfo)
        trial_envs.append((tid, att_spk, envs))

    probe_results: dict[str, Any] = {}
    for wsec in win_list:
        hop = wsec / 2.0 if wsec < 30.0 else wsec
        all_audio = [[] for _ in range(N_SPEAKERS)]
        all_att, all_tids, all_groups = [], [], []
        for idx, (tid, att_spk, envs) in enumerate(trial_envs):
            w = window_trial_arrays(None, envs, att_spk, window_sec=wsec, hop_sec=hop)
            if w is None:
                continue
            for k in range(N_SPEAKERS):
                all_audio[k].append(w["audio"][k])
            all_att.append(w["att_idxs"])
            all_tids.append(np.full(w["n_windows"], idx, dtype=np.int64))
            all_groups.append(np.full(w["n_windows"], idx, dtype=np.int64))

        data_audio = {
            "audio": [np.concatenate(all_audio[k], axis=0) for k in range(N_SPEAKERS)],
            "att_idxs": np.concatenate(all_att, axis=0),
            "trial_ids": np.concatenate(all_tids, axis=0),
        }
        groups = np.concatenate(all_groups, axis=0)

        raw_bank = make_candidate_bank(data_audio, construction="raw", window_sec=wsec, hop_sec=hop, seed=seed)
        qm_bank = make_candidate_bank(data_audio, construction="qmatch", window_sec=wsec, hop_sec=hop, seed=seed)

        probe_results[f"w{wsec:g}_h{hop:g}"] = {
            "raw": audio_only_probe(raw_bank, groups=groups, n_splits=5, seed=seed),
            "qmatch": audio_only_probe(qm_bank, groups=groups, n_splits=5, seed=seed),
        }
        logger.info(
            "Probe w=%gs: raw=%.4f, qmatch=%.4f (chance=0.25)",
            wsec,
            probe_results[f"w{wsec:g}_h{hop:g}"]["raw"]["accuracy"],
            probe_results[f"w{wsec:g}_h{hop:g}"]["qmatch"]["accuracy"],
        )

    # 2. Mini EEG + Audio AADDataset parity check (S01, S02 x eval_001..eval_005)
    logger.info("Running EEG + Audio AADDataset parity check on S01, S02 x eval_001..eval_005...")
    sample_tids = [f"eval_{i:03d}" for i in range(1, 6)]
    env_lookup = {tid: (att, envs) for tid, att, envs in trial_envs if tid in sample_tids}

    eeg_list, audio_lists, att_list, tid_list, meta_rows = [], [[] for _ in range(N_SPEAKERS)], [], [], []
    ctr = 0
    for s_int, sid in [(1, "S01"), (2, "S02")]:
        for tid in sample_tids:
            eeg_raw_d = load_eeg_trial(sid, tid, repo_id=repo_id, cache_dir=cdir)
            tinfo = parse_timing_json(load_timing_json(sid, tid, repo_id=repo_id, cache_dir=cdir))
            eeg_proc, _ = preprocess_and_align_eeg(
                eeg_raw_d["eeg_raw"], eeg_raw_d["ch_names"], eeg_raw_d["t_sec"], tinfo
            )
            att_spk, envs = env_lookup[tid]
            w = window_trial_arrays(eeg_proc, envs, att_spk, window_sec=10.0, hop_sec=5.0)
            assert w is not None
            eeg_list.append(w["eeg"])
            for k in range(N_SPEAKERS):
                audio_lists[k].append(w["audio"][k])
            att_list.append(w["att_idxs"])
            tid_list.append(np.full(w["n_windows"], ctr, dtype=np.int64))
            meta_rows.append({"trial_id": ctr, "subject": s_int, "tid": tid})
            ctr += 1

    mini_data = {
        "eeg": np.concatenate(eeg_list, axis=0),
        "audio": [np.concatenate(audio_lists[k], axis=0) for k in range(N_SPEAKERS)],
        "att_idxs": np.concatenate(att_list, axis=0),
        "trial_ids": np.concatenate(tid_list, axis=0),
        "trial_meta_ids": np.array([m["trial_id"] for m in meta_rows], dtype=np.int64),
        "trial_meta_subject": np.array([m["subject"] for m in meta_rows], dtype=np.int64),
        "trial_meta_tid": np.array([m["tid"] for m in meta_rows], dtype=object),
    }
    mini_bank = make_candidate_bank(mini_data, construction="qmatch", window_sec=10.0, hop_sec=5.0, seed=seed)
    all_idx = np.arange(len(mini_data["trial_ids"]))
    tr_c, va_c = carve_inner_val_content(mini_data, all_idx, val_frac=0.2, seed=seed)
    tr_s, va_s = carve_inner_val(mini_data, all_idx, val_frac=0.5, seed=seed)

    ds_eval = AADDataset(mini_data, all_idx, mini_bank, train=False)
    sample_item = ds_eval[0]

    report = {
        "environment": collect_environment_metadata(str(REPO_ROOT)),
        "hf_revision_pinned": PINNED_REVISION,
        "seed": seed,
        "audio_only_probe": probe_results,
        "mini_aad_dataset_parity": {
            "n_windows": len(ds_eval),
            "eeg_shape": list(sample_item[0].shape),
            "n_candidates": len(sample_item[4]),
            "gaze_is_none": sample_item[2] is None,
            "imu_is_none": sample_item[3] is None,
            "video_is_none": sample_item[1] is None,
            "inner_val_content_disjoint": len(set(mini_data["trial_meta_tid"][mini_data["trial_ids"][tr_c]]) & set(mini_data["trial_meta_tid"][mini_data["trial_ids"][va_c]])) == 0,
            "inner_val_subject_disjoint": len(set(mini_data["trial_meta_subject"][mini_data["trial_ids"][tr_s]]) & set(mini_data["trial_meta_subject"][mini_data["trial_ids"][va_s]])) == 0,
        },
    }

    jpath = out_dir / "stage2_1_validation_report.json"
    with open(jpath, "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2)

    md_lines = [
        "# Stage 2.1 Validation Report",
        "",
        f"- **Pinned HF Revision:** `{PINNED_REVISION}`",
        f"- **Seed:** `{seed}`",
        "",
        "## Audio-Only Probe (100 Main Trials, 5-Fold GroupKFold by Trial)",
        "| Window | Raw Accuracy | QMatch Accuracy | Chance | N Windows |",
        "|---|---:|---:|---:|---:|",
    ]
    for wk, res in probe_results.items():
        md_lines.append(
            f"| {wk} | {res['raw']['accuracy']:.4f} | {res['qmatch']['accuracy']:.4f} | "
            f"{res['qmatch']['chance_level']:.2f} | {res['qmatch']['n_windows']} |"
        )
    md_lines.extend([
        "",
        "## Mini EEG + Audio `AADDataset` Parity",
        f"- Windows: `{report['mini_aad_dataset_parity']['n_windows']}`",
        f"- EEG tensor shape: `{report['mini_aad_dataset_parity']['eeg_shape']}`",
        f"- Video/Gaze/IMU excluded (`None`): `{report['mini_aad_dataset_parity']['video_is_none'] and report['mini_aad_dataset_parity']['gaze_is_none'] and report['mini_aad_dataset_parity']['imu_is_none']}`",
        f"- Inner val content-disjoint: `{report['mini_aad_dataset_parity']['inner_val_content_disjoint']}`",
        f"- Inner val subject-disjoint: `{report['mini_aad_dataset_parity']['inner_val_subject_disjoint']}`",
    ])
    mpath = out_dir / "stage2_1_validation_report.md"
    mpath.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    logger.info("Wrote Stage 2.1 validation report to %s and %s", jpath, mpath)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Stage 2.1 audio-only probe and AADDataset parity validation.")
    parser.add_argument("--repo-id", default=DEFAULT_REPO_ID)
    parser.add_argument("--cache-dir", default=None)
    parser.add_argument("--output-dir", type=Path, default=REPO_ROOT / "outputs")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    run_stage2_1_validation(
        repo_id=args.repo_id,
        cache_dir=args.cache_dir,
        output_dir=args.output_dir,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
