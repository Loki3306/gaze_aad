"""Selective HF dataset builder for MAESTRO EEG-only experiments.

Downloads ONLY metadata, splits, EEG parquet, timing JSON, and audio FLACs
at the pinned HF revision, caching preprocessed 64 Hz arrays as compact `.npz`
files outside the Git repository. Never downloads gaze, IMU, or video.
"""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

from src.data.audio_loader import load_trial_audio_files
from src.data.dataset_access import fetch_json_file
from src.data.hf_streaming import DEFAULT_REPO_ID, get_default_cache_dir
from src.data.trial_loader import load_eeg_trial, load_metadata_bundle, load_timing_json
from src.preprocessing.audio_preprocessing import (
    N_SPEAKERS,
    extract_trial_attendable_envelopes,
)
from src.preprocessing.eeg_preprocessing import preprocess_and_align_eeg
from src.preprocessing.montage import preprocess_subset_and_align_eeg, resolve_montage_channels
from src.preprocessing.windowing import WINDOW_SEC, window_trial_arrays
from src.synchronization.timing_parser import parse_timing_json
from src.utils.logging import get_logger

logger = get_logger("maestro_builder")


def _load_or_compute_trial_64hz(
    sid: str,
    tid: str,
    audio_layout: dict[str, Any],
    audio_manifest: dict[str, dict[str, str]],
    repo_id: str,
    cache_dir: Path,
    audio_env_mem: dict[str, list[np.ndarray]],
) -> tuple[np.ndarray, list[np.ndarray]]:
    """Return `(eeg_64hz (T, 32), envs_64hz [4 x (T, 1)])` using compact `.npz` cache."""
    proc_dir = cache_dir / "preprocessed_64hz"
    proc_dir.mkdir(parents=True, exist_ok=True)
    npz_path = proc_dir / f"{sid}_{tid}.npz"

    if npz_path.exists():
        z = np.load(npz_path, allow_pickle=False)
        return z["eeg"], [z[f"aud_{k}"] for k in range(N_SPEAKERS)]

    tinfo = parse_timing_json(load_timing_json(sid, tid, repo_id=repo_id, cache_dir=cache_dir))
    eeg_raw_d = load_eeg_trial(sid, tid, repo_id=repo_id, cache_dir=cache_dir)
    eeg_proc, _ = preprocess_and_align_eeg(
        eeg_raw_d["eeg_raw"], eeg_raw_d["ch_names"], eeg_raw_d["t_sec"], tinfo
    )

    if tid not in audio_env_mem:
        afiles = load_trial_audio_files(tid, audio_manifest, repo_id=repo_id, cache_dir=cache_dir)
        audio_env_mem[tid] = extract_trial_attendable_envelopes(afiles, audio_layout, tinfo)
    envs = audio_env_mem[tid]

    save_dict = {"eeg": eeg_proc.astype(np.float32)}
    for k in range(N_SPEAKERS):
        save_dict[f"aud_{k}"] = envs[k].astype(np.float32)
    np.savez_compressed(npz_path, **save_dict)
    return eeg_proc, envs


def build_eeg_only_dataset(
    subjects: list[str] | None = None,
    trial_ids: list[str] | None = None,
    window_sec: float = WINDOW_SEC,
    hop_sec: float | None = None,
    repo_id: str = DEFAULT_REPO_ID,
    cache_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Build windowed EEG-only dataset dict matching official `dataloader.build_dataset()`."""
    cdir = get_default_cache_dir(str(cache_dir) if cache_dir else None)
    meta = load_metadata_bundle(repo_id=repo_id, cache_dir=cdir)
    audio_manifest = fetch_json_file("metadata/audio_manifest.json", repo_id=repo_id, cache_dir=cdir)

    trials_df = meta["trials"]
    trials_df = trials_df[trials_df["kind"] == "main"].copy()
    if trial_ids is not None:
        tset = set(trial_ids)
        trials_df = trials_df[trials_df["trial_id"].isin(tset)].copy()

    subj_list = subjects or [f"S{i:02d}" for i in range(1, 17)]
    audio_env_mem: dict[str, list[np.ndarray]] = {}

    all_eeg: list[np.ndarray] = []
    all_audio: list[list[np.ndarray]] = [[] for _ in range(N_SPEAKERS)]
    all_att_idxs: list[np.ndarray] = []
    all_trial_ids: list[np.ndarray] = []
    trial_meta: list[dict[str, Any]] = []
    tid_ctr = 0

    for sid in subj_list:
        s_int = int(sid.lstrip("S"))
        for _, row in trials_df.iterrows():
            tid = str(row["trial_id"])
            att_spk = int(row["attended_speaker"])
            eeg_proc, envs = _load_or_compute_trial_64hz(
                sid=sid,
                tid=tid,
                audio_layout=meta["audio_layout"],
                audio_manifest=audio_manifest,
                repo_id=repo_id,
                cache_dir=cdir,
                audio_env_mem=audio_env_mem,
                align_mode=align_mode,
            )
            w = window_trial_arrays(
                eeg_proc, envs, att_spk, window_sec=window_sec, hop_sec=hop_sec
            )
            if w is None:
                continue

            n_win = w["n_windows"]
            all_eeg.append(w["eeg"])
            for k in range(N_SPEAKERS):
                all_audio[k].append(w["audio"][k])
            all_att_idxs.append(w["att_idxs"])
            all_trial_ids.append(np.full(n_win, tid_ctr, dtype=np.int64))
            trial_meta.append({
                "trial_id": tid_ctr,
                "att_idx": att_spk - 1,
                "subject": s_int,
                "tid": tid,
            })
            tid_ctr += 1
        logger.info("Loaded %s (%d trials cumulative)", sid, tid_ctr)

    dataset = {
        "eeg": np.concatenate(all_eeg, axis=0),
        "video": None,
        "gaze": None,
        "imu": None,
        "audio": [np.concatenate(all_audio[k], axis=0) for k in range(N_SPEAKERS)],
        "att_idxs": np.concatenate(all_att_idxs, axis=0),
        "trial_ids": np.concatenate(all_trial_ids, axis=0),
        "trial_meta_ids": np.array([m["trial_id"] for m in trial_meta], dtype=np.int64),
        "trial_meta_att_idx": np.array([m["att_idx"] for m in trial_meta], dtype=np.int64),
        "trial_meta_subject": np.array([m["subject"] for m in trial_meta], dtype=np.int64),
        "trial_meta_tid": np.array([m["tid"] for m in trial_meta], dtype=object),
    }
    dist = dict(sorted(Counter(dataset["trial_meta_att_idx"].tolist()).items()))
    logger.info("Built dataset: %d trials, %d windows, att_dist=%s", len(trial_meta), len(dataset["att_idxs"]), dist)
    return dataset


def _load_or_compute_subset_trial_64hz(
    sid: str,
    tid: str,
    montage_key: str,
    montage: str | list[str],
    ref_mode: str,
    audio_layout: dict[str, Any],
    audio_manifest: dict[str, dict[str, str]],
    repo_id: str,
    cache_dir: Path,
    audio_env_mem: dict[str, list[np.ndarray]],
    align_mode: str = "legacy",
) -> tuple[np.ndarray, list[np.ndarray]]:
    """Return `(eeg_subset_64hz (T, C), envs_64hz [4 x (T, 1)])` with zero excluded-channel leakage."""
    if align_mode not in ("legacy", "anchor_pad"):
        raise ValueError(f"Unknown align_mode '{align_mode}'")
    align_tag = "" if align_mode == "legacy" else f"_{align_mode}"
    cache_suffix = (montage_key if ref_mode == "subset_car" else f"{montage_key}_{ref_mode}") + align_tag
    proc_dir = cache_dir / f"preprocessed_64hz_{cache_suffix}"
    proc_dir.mkdir(parents=True, exist_ok=True)
    npz_path = proc_dir / f"{sid}_{tid}.npz"

    if npz_path.exists():
        z = np.load(npz_path, allow_pickle=False)
        return z["eeg"], [z[f"aud_{k}"] for k in range(N_SPEAKERS)]

    tinfo = parse_timing_json(load_timing_json(sid, tid, repo_id=repo_id, cache_dir=cache_dir))
    eeg_raw_d = load_eeg_trial(sid, tid, repo_id=repo_id, cache_dir=cache_dir)
    eeg_proc, _ = preprocess_subset_and_align_eeg(
        eeg_raw_d["eeg_raw"],
        eeg_raw_d["ch_names"],
        eeg_raw_d["t_sec"],
        tinfo,
        montage=montage,
        ref_mode=ref_mode,
    )

    if tid not in audio_env_mem:
        if align_mode == "legacy":
            base_npz = cache_dir / "preprocessed_64hz" / f"{sid}_{tid}.npz"
            if base_npz.exists():
                zb = np.load(base_npz, allow_pickle=False)
                audio_env_mem[tid] = [zb[f"aud_{k}"].astype(np.float32) for k in range(N_SPEAKERS)]
        if tid not in audio_env_mem:
            afiles = load_trial_audio_files(tid, audio_manifest, repo_id=repo_id, cache_dir=cache_dir)
            audio_env_mem[tid] = extract_trial_attendable_envelopes(
                afiles, audio_layout, tinfo, align_mode=align_mode
            )
    envs = audio_env_mem[tid]

    save_dict = {"eeg": eeg_proc.astype(np.float32)}
    for k in range(N_SPEAKERS):
        save_dict[f"aud_{k}"] = envs[k].astype(np.float32)
    np.savez_compressed(npz_path, **save_dict)
    return eeg_proc, envs


def build_eeg_subset_dataset(
    montage: str | list[str],
    subjects: list[str] | None = None,
    trial_ids: list[str] | None = None,
    window_sec: float = WINDOW_SEC,
    hop_sec: float | None = None,
    repo_id: str = DEFAULT_REPO_ID,
    cache_dir: str | Path | None = None,
    ref_mode: str = "subset_car",
    align_mode: str = "legacy",
) -> dict[str, Any]:
    """Build leakage-free subset EEG dataset; delegates `full_32ch` to `build_eeg_only_dataset`."""
    if montage == "full_32ch":
        return build_eeg_only_dataset(
            subjects=subjects,
            trial_ids=trial_ids,
            window_sec=window_sec,
            hop_sec=hop_sec,
            repo_id=repo_id,
            cache_dir=cache_dir,
        )

    selected_channels = resolve_montage_channels(montage)
    montage_key = montage if isinstance(montage, str) else "_".join(selected_channels)
    cdir = get_default_cache_dir(str(cache_dir) if cache_dir else None)
    meta = load_metadata_bundle(repo_id=repo_id, cache_dir=cdir)
    audio_manifest = fetch_json_file("metadata/audio_manifest.json", repo_id=repo_id, cache_dir=cdir)

    trials_df = meta["trials"]
    trials_df = trials_df[trials_df["kind"] == "main"].copy()
    if trial_ids is not None:
        tset = set(trial_ids)
        trials_df = trials_df[trials_df["trial_id"].isin(tset)].copy()

    subj_list = subjects or [f"S{i:02d}" for i in range(1, 17)]
    audio_env_mem: dict[str, list[np.ndarray]] = {}

    all_eeg: list[np.ndarray] = []
    all_audio: list[list[np.ndarray]] = [[] for _ in range(N_SPEAKERS)]
    all_att_idxs: list[np.ndarray] = []
    all_trial_ids: list[np.ndarray] = []
    trial_meta: list[dict[str, Any]] = []
    tid_ctr = 0

    for sid in subj_list:
        s_int = int(sid.lstrip("S"))
        for _, row in trials_df.iterrows():
            tid = str(row["trial_id"])
            att_spk = int(row["attended_speaker"])
            eeg_proc, envs = _load_or_compute_subset_trial_64hz(
                sid=sid,
                tid=tid,
                montage_key=montage_key,
                montage=selected_channels,
                ref_mode=ref_mode,
                audio_layout=meta["audio_layout"],
                audio_manifest=audio_manifest,
                repo_id=repo_id,
                cache_dir=cdir,
                audio_env_mem=audio_env_mem,
                align_mode=align_mode,
            )
            w = window_trial_arrays(
                eeg_proc, envs, att_spk, window_sec=window_sec, hop_sec=hop_sec
            )
            if w is None:
                continue

            n_win = w["n_windows"]
            all_eeg.append(w["eeg"])
            for k in range(N_SPEAKERS):
                all_audio[k].append(w["audio"][k])
            all_att_idxs.append(w["att_idxs"])
            all_trial_ids.append(np.full(n_win, tid_ctr, dtype=np.int64))
            trial_meta.append({
                "trial_id": tid_ctr,
                "att_idx": att_spk - 1,
                "subject": s_int,
                "tid": tid,
            })
            tid_ctr += 1
        logger.info("Loaded %s [%s] (%d trials cumulative)", sid, montage_key, tid_ctr)

    dataset = {
        "eeg": np.concatenate(all_eeg, axis=0),
        "video": None,
        "gaze": None,
        "imu": None,
        "audio": [np.concatenate(all_audio[k], axis=0) for k in range(N_SPEAKERS)],
        "att_idxs": np.concatenate(all_att_idxs, axis=0),
        "trial_ids": np.concatenate(all_trial_ids, axis=0),
        "trial_meta_ids": np.array([m["trial_id"] for m in trial_meta], dtype=np.int64),
        "trial_meta_att_idx": np.array([m["att_idx"] for m in trial_meta], dtype=np.int64),
        "trial_meta_subject": np.array([m["subject"] for m in trial_meta], dtype=np.int64),
        "trial_meta_tid": np.array([m["tid"] for m in trial_meta], dtype=object),
        "selected_channels": selected_channels,
        "montage": montage_key,
    }
    dist = dict(sorted(Counter(dataset["trial_meta_att_idx"].tolist()).items()))
    logger.info(
        "Built subset dataset (%s, %dch): %d trials, %d windows, att_dist=%s",
        montage_key, len(selected_channels), len(trial_meta), len(dataset["att_idxs"]), dist,
    )
    return dataset
