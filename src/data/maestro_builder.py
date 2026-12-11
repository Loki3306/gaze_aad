"""Selective HF dataset builder for MAESTRO EEG-only experiments.

Downloads ONLY metadata, splits, EEG parquet, timing JSON, and audio FLACs
at the pinned HF revision, caching preprocessed 64 Hz arrays as compact `.npz`
files outside the Git repository. Never downloads gaze, IMU, or video.
"""

from __future__ import annotations

import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

from src.data.alignment_audit import compute_timing_fingerprint
from src.data.audio_loader import load_trial_audio_files
from src.data.dataset_access import fetch_json_file
from src.data.hf_streaming import DEFAULT_REPO_ID, PINNED_REVISION, download_hf_file, get_default_cache_dir
from src.data.trial_loader import load_eeg_trial, load_metadata_bundle, load_timing_json
from src.preprocessing.audio_preprocessing import (
    N_SPEAKERS,
    extract_trial_attendable_envelopes,
)
from src.preprocessing.multiband_audio import (
    DEFAULT_GAMMATONE_CHANNELS,
    extract_trial_multiband_envelopes,
    gammatone_group_metadata,
)
from src.preprocessing.eeg_preprocessing import preprocess_and_align_eeg
from src.preprocessing.montage import preprocess_subset_and_align_eeg, resolve_montage_channels
from src.preprocessing.windowing import WINDOW_SEC, window_trial_arrays
from src.synchronization.timing_parser import parse_timing_json
from src.utils.logging import get_logger

logger = get_logger("maestro_builder")

PREPROC_CACHE_VERSION = "v2"


def _validate_v2_npz_metadata(
    z: Any,
    *,
    sid: str,
    tid: str,
    montage_key: str,
    ref_mode: str,
    align_mode: str,
    bad_ch_policy: str,
    expected_revision: str = PINNED_REVISION,
) -> bool:
    """Return True iff `.npz` contains matching v2 provenance metadata."""
    required_keys = (
        "preproc_version",
        "subject_id",
        "trial_id",
        "montage",
        "ref_mode",
        "align_mode",
        "bad_ch_policy",
        "timing_fingerprint",
        "hf_revision",
    )
    for k in required_keys:
        if k not in z:
            return False
    return (
        str(z["preproc_version"].item()) == PREPROC_CACHE_VERSION
        and str(z["subject_id"].item()) == sid
        and str(z["trial_id"].item()) == tid
        and str(z["montage"].item()) == montage_key
        and str(z["ref_mode"].item()) == ref_mode
        and str(z["align_mode"].item()) == align_mode
        and str(z["bad_ch_policy"].item()) == bad_ch_policy
        and str(z["hf_revision"].item()) == expected_revision
    )


def _load_or_compute_trial_64hz(
    sid: str,
    tid: str,
    audio_layout: dict[str, Any],
    audio_manifest: dict[str, dict[str, str]],
    repo_id: str,
    cache_dir: Path,
    audio_env_mem: dict[tuple[str, str, str], list[np.ndarray]],
    align_mode: str = "legacy",
    cache_version: str = "v1_legacy",
    rebuild_cache: bool = False,
) -> tuple[np.ndarray, list[np.ndarray], dict[str, Any]]:
    """Return `(eeg_64hz (T, 32), envs_64hz [4 x (T, 1)], info)` using compact `.npz` cache."""
    if cache_version not in ("v1_legacy", "v2_repaired"):
        raise ValueError(f"Unknown cache_version '{cache_version}'")
    is_v2 = cache_version == "v2_repaired"
    align_tag = "" if align_mode == "legacy" else f"_{align_mode}"
    proc_dir = cache_dir / (f"preprocessed_64hz_v2{align_tag}" if is_v2 else "preprocessed_64hz")
    proc_dir.mkdir(parents=True, exist_ok=True)
    npz_path = proc_dir / f"{sid}_{tid}.npz"

    if npz_path.exists() and not rebuild_cache:
        z = np.load(npz_path, allow_pickle=False)
        if not is_v2 or _validate_v2_npz_metadata(
            z,
            sid=sid,
            tid=tid,
            montage_key="full_32ch",
            ref_mode="official",
            align_mode=align_mode,
            bad_ch_policy="keep",
        ):
            bads = json.loads(str(z["detected_bads_json"].item())) if "detected_bads_json" in z else []
            return z["eeg"], [z[f"aud_{k}"] for k in range(N_SPEAKERS)], {"detected_bads": bads}

    tinfo = parse_timing_json(load_timing_json(sid, tid, repo_id=repo_id, cache_dir=cache_dir))
    eeg_raw_d = load_eeg_trial(sid, tid, repo_id=repo_id, cache_dir=cache_dir)
    eeg_proc, info = preprocess_and_align_eeg(
        eeg_raw_d["eeg_raw"], eeg_raw_d["ch_names"], eeg_raw_d["t_sec"], tinfo
    )

    # Key MUST include sid (subject_id) because tinfo has subject-specific anchor_unix & audio_device_t0_unix
    env_key = (sid, tid, align_mode)
    if env_key not in audio_env_mem:
        afiles = load_trial_audio_files(tid, audio_manifest, repo_id=repo_id, cache_dir=cache_dir)
        audio_env_mem[env_key] = extract_trial_attendable_envelopes(
            afiles, audio_layout, tinfo, align_mode=align_mode
        )
    envs = audio_env_mem[env_key]

    save_dict: dict[str, Any] = {"eeg": eeg_proc.astype(np.float32)}
    for k in range(N_SPEAKERS):
        save_dict[f"aud_{k}"] = envs[k].astype(np.float32)
    if is_v2:
        save_dict.update({
            "preproc_version": np.array(PREPROC_CACHE_VERSION),
            "subject_id": np.array(sid),
            "trial_id": np.array(tid),
            "montage": np.array("full_32ch"),
            "ref_mode": np.array("official"),
            "align_mode": np.array(align_mode),
            "bad_ch_policy": np.array("keep"),
            "timing_fingerprint": np.array(compute_timing_fingerprint(tinfo)),
            "hf_revision": np.array(PINNED_REVISION),
            "detected_bads_json": np.array(json.dumps(info.get("detected_bads", []))),
        })
    np.savez_compressed(npz_path, **save_dict)
    return eeg_proc, envs, info


def build_eeg_only_dataset(
    subjects: list[str] | None = None,
    trial_ids: list[str] | None = None,
    window_sec: float = WINDOW_SEC,
    hop_sec: float | None = None,
    repo_id: str = DEFAULT_REPO_ID,
    cache_dir: str | Path | None = None,
    align_mode: str = "legacy",
    cache_version: str = "v1_legacy",
    rebuild_cache: bool = False,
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
    audio_env_mem: dict[tuple[str, str, str], list[np.ndarray]] = {}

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
            eeg_proc, envs, _ = _load_or_compute_trial_64hz(
                sid=sid,
                tid=tid,
                audio_layout=meta["audio_layout"],
                audio_manifest=audio_manifest,
                repo_id=repo_id,
                cache_dir=cdir,
                audio_env_mem=audio_env_mem,
                align_mode=align_mode,
                cache_version=cache_version,
                rebuild_cache=rebuild_cache,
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
    audio_env_mem: dict[tuple[str, str, str], list[np.ndarray]],
    align_mode: str = "legacy",
    cache_version: str = "v1_legacy",
    rebuild_cache: bool = False,
    bad_ch_policy: str = "keep",
    include_broadband: bool = True,
) -> tuple[np.ndarray, list[np.ndarray], dict[str, Any]]:
    """Return `(eeg_subset_64hz (T, C), envs_64hz [4 x (T, 1)], info)` with zero excluded-channel leakage."""
    if align_mode not in ("legacy", "anchor_pad", "abs_time_pad"):
        raise ValueError(f"Unknown align_mode '{align_mode}'")
    if cache_version not in ("v1_legacy", "v2_repaired"):
        raise ValueError(f"Unknown cache_version '{cache_version}'")
    is_v2 = cache_version == "v2_repaired"
    align_tag = "" if align_mode == "legacy" else f"_{align_mode}"
    bpol_tag = "" if bad_ch_policy == "keep" else f"_{bad_ch_policy}"
    cache_suffix = (montage_key if ref_mode == "subset_car" else f"{montage_key}_{ref_mode}") + align_tag + bpol_tag
    prefix = "preprocessed_64hz_v2_" if is_v2 else "preprocessed_64hz_"
    proc_dir = cache_dir / f"{prefix}{cache_suffix}"
    proc_dir.mkdir(parents=True, exist_ok=True)
    npz_path = proc_dir / f"{sid}_{tid}.npz"

    if npz_path.exists() and not rebuild_cache:
        z = np.load(npz_path, allow_pickle=False)
        if not is_v2 or _validate_v2_npz_metadata(
            z,
            sid=sid,
            tid=tid,
            montage_key=montage_key,
            ref_mode=ref_mode,
            align_mode=align_mode,
            bad_ch_policy=bad_ch_policy,
        ):
            bads = json.loads(str(z["detected_bads_json"].item())) if "detected_bads_json" in z else []
            bmask = z["bad_mask"] if "bad_mask" in z else np.zeros(z["eeg"].shape[1], dtype=np.int64)
            envs_out = [z[f"aud_{k}"] for k in range(N_SPEAKERS)] if include_broadband else []
            return z["eeg"], envs_out, {
                "detected_bads": bads,
                "bad_mask": bmask,
            }

    tinfo = parse_timing_json(load_timing_json(sid, tid, repo_id=repo_id, cache_dir=cache_dir))
    eeg_raw_d = load_eeg_trial(sid, tid, repo_id=repo_id, cache_dir=cache_dir)
    eeg_proc, info = preprocess_subset_and_align_eeg(
        eeg_raw_d["eeg_raw"],
        eeg_raw_d["ch_names"],
        eeg_raw_d["t_sec"],
        tinfo,
        montage=montage,
        ref_mode=ref_mode,
        bad_ch_policy="mask_zero" if bad_ch_policy == "mask_zero" else "keep",
    )
    if not include_broadband:
        return eeg_proc.astype(np.float32), [], info

    # Key MUST include sid (subject_id) so each listener gets their own timing-aligned envelopes
    env_key = (sid, tid, align_mode)
    if env_key not in audio_env_mem:
        if not is_v2 and align_mode == "legacy":
            base_npz = cache_dir / "preprocessed_64hz" / f"{sid}_{tid}.npz"
            if base_npz.exists():
                zb = np.load(base_npz, allow_pickle=False)
                audio_env_mem[env_key] = [zb[f"aud_{k}"].astype(np.float32) for k in range(N_SPEAKERS)]
        if env_key not in audio_env_mem:
            afiles = load_trial_audio_files(tid, audio_manifest, repo_id=repo_id, cache_dir=cache_dir)
            audio_env_mem[env_key] = extract_trial_attendable_envelopes(
                afiles, audio_layout, tinfo, align_mode=align_mode
            )
    envs = audio_env_mem[env_key]

    save_dict: dict[str, Any] = {"eeg": eeg_proc.astype(np.float32)}
    for k in range(N_SPEAKERS):
        save_dict[f"aud_{k}"] = envs[k].astype(np.float32)
    if is_v2:
        save_dict.update({
            "preproc_version": np.array(PREPROC_CACHE_VERSION),
            "subject_id": np.array(sid),
            "trial_id": np.array(tid),
            "montage": np.array(montage_key),
            "ref_mode": np.array(ref_mode),
            "align_mode": np.array(align_mode),
            "bad_ch_policy": np.array(bad_ch_policy),
            "timing_fingerprint": np.array(compute_timing_fingerprint(tinfo)),
            "hf_revision": np.array(PINNED_REVISION),
            "detected_bads_json": np.array(json.dumps(info.get("detected_bads", []))),
            "bad_mask": np.asarray(info["bad_mask"], dtype=np.int64),
        })
    np.savez_compressed(npz_path, **save_dict)
    return eeg_proc, envs, info


def _validate_multiband_audio_npz(
    z: Any,
    *,
    sid: str,
    tid: str,
    align_mode: str,
    audio_feature_type: str,
    n_audio_bands: int,
    expected_revision: str = PINNED_REVISION,
) -> bool:
    """Return True iff multi-band audio `.npz` matches exact provenance & feature config."""
    required_keys = (
        "preproc_version",
        "audio_feature_type",
        "n_audio_bands",
        "gammatone_channels",
        "subject_id",
        "trial_id",
        "align_mode",
        "timing_fingerprint",
        "hf_revision",
    )
    for k in required_keys:
        if k not in z:
            return False
    return (
        str(z["preproc_version"].item()) == PREPROC_CACHE_VERSION
        and str(z["audio_feature_type"].item()) == audio_feature_type
        and int(z["n_audio_bands"].item()) == int(n_audio_bands)
        and int(z["gammatone_channels"].item()) == DEFAULT_GAMMATONE_CHANNELS
        and str(z["subject_id"].item()) == sid
        and str(z["trial_id"].item()) == tid
        and str(z["align_mode"].item()) == align_mode
        and str(z["hf_revision"].item()) == expected_revision
    )


def _load_or_compute_multiband_audio_64hz(
    sid: str,
    tid: str,
    audio_layout: dict[str, Any],
    audio_manifest: dict[str, dict[str, str]],
    repo_id: str,
    cache_dir: Path,
    audio_mb_mem: dict[tuple[str, str, str, str, int], list[np.ndarray]],
    align_mode: str = "legacy",
    audio_feature_type: str = "gammatone8",
    n_audio_bands: int = 8,
    rebuild_cache: bool = False,
) -> list[np.ndarray]:
    """Load or compute `(T, n_audio_bands)` audio envelopes in a separate cache directory."""
    align_tag = "" if align_mode == "legacy" else f"_{align_mode}"
    mb_dir = cache_dir / f"preprocessed_64hz_mb_{audio_feature_type}{align_tag}"
    mb_dir.mkdir(parents=True, exist_ok=True)
    npz_path = mb_dir / f"{sid}_{tid}.npz"

    if npz_path.exists() and not rebuild_cache:
        z = np.load(npz_path, allow_pickle=False)
        if _validate_multiband_audio_npz(
            z,
            sid=sid,
            tid=tid,
            align_mode=align_mode,
            audio_feature_type=audio_feature_type,
            n_audio_bands=n_audio_bands,
        ):
            return [z[f"aud_{k}"].astype(np.float32) for k in range(N_SPEAKERS)]

    mem_key = (sid, tid, align_mode, audio_feature_type, int(n_audio_bands))
    tinfo = parse_timing_json(load_timing_json(sid, tid, repo_id=repo_id, cache_dir=cache_dir))
    if mem_key not in audio_mb_mem:
        afiles = load_trial_audio_files(tid, audio_manifest, repo_id=repo_id, cache_dir=cache_dir)
        audio_mb_mem[mem_key] = extract_trial_multiband_envelopes(
            afiles,
            audio_layout,
            tinfo,
            align_mode=align_mode,
            n_channels=DEFAULT_GAMMATONE_CHANNELS,
            n_groups=int(n_audio_bands),
        )
    envs_mb = audio_mb_mem[mem_key]

    save_dict: dict[str, Any] = {
        f"aud_{k}": envs_mb[k].astype(np.float32) for k in range(N_SPEAKERS)
    }
    save_dict.update({
        "preproc_version": np.array(PREPROC_CACHE_VERSION),
        "audio_feature_type": np.array(audio_feature_type),
        "n_audio_bands": np.array(int(n_audio_bands), dtype=np.int64),
        "gammatone_channels": np.array(DEFAULT_GAMMATONE_CHANNELS, dtype=np.int64),
        "band_metadata_json": np.array(
            json.dumps(gammatone_group_metadata(DEFAULT_GAMMATONE_CHANNELS, int(n_audio_bands)))
        ),
        "subject_id": np.array(sid),
        "trial_id": np.array(tid),
        "align_mode": np.array(align_mode),
        "timing_fingerprint": np.array(compute_timing_fingerprint(tinfo)),
        "hf_revision": np.array(PINNED_REVISION),
    })
    np.savez_compressed(npz_path, **save_dict)
    return envs_mb


def _prefetch_subject_hf_files(
    sid: str,
    tids: list[str],
    *,
    proc_dir: Path,
    mb_dir: Path | None,
    audio_manifest: dict[str, dict[str, str]],
    repo_id: str,
    cache_dir: Path,
    rebuild_cache: bool,
    max_workers: int = 8,
) -> None:
    """Download missing EEG parquets, timing JSONs, and audio FLACs for `sid` in parallel."""
    rel_paths: list[str] = []
    seen: set[str] = set()
    for tid in tids:
        need_eeg = rebuild_cache or not (proc_dir / f"{sid}_{tid}.npz").exists()
        need_mb = mb_dir is not None and (rebuild_cache or not (mb_dir / f"{sid}_{tid}.npz").exists())
        if not need_eeg and not need_mb:
            continue
        if need_eeg:
            p_eeg = f"data/eeg/subject={sid}/trial={tid}.parquet"
            if p_eeg not in seen:
                seen.add(p_eeg)
                rel_paths.append(p_eeg)
        p_tim = f"media/timing/subject={sid}/trial={tid}.json"
        if p_tim not in seen:
            seen.add(p_tim)
            rel_paths.append(p_tim)
        if tid in audio_manifest:
            for fname in audio_manifest[tid].values():
                p_aud = f"media/audio/{tid}/{fname}"
                if p_aud not in seen:
                    seen.add(p_aud)
                    rel_paths.append(p_aud)

    if not rel_paths:
        return
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futs = [
            pool.submit(download_hf_file, rp, repo_id=repo_id, cache_dir=cache_dir)
            for rp in rel_paths
        ]
        for f in futs:
            f.result()


def _prewarm_subset_trial_worker(task: tuple[Any, ...]) -> None:
    (
        sid, tid, montage_key, selected_channels, ref_mode, audio_layout,
        audio_manifest, repo_id, cdir, align_mode, cache_version, rebuild_cache,
        bad_ch_policy, cache_audio_type, n_audio_bands,
    ) = task
    audio_env_mem: dict[tuple[str, str, str], list[np.ndarray]] = {}
    audio_mb_mem: dict[tuple[str, str, str, str, int], list[np.ndarray]] = {}
    _load_or_compute_subset_trial_64hz(
        sid=sid, tid=tid, montage_key=montage_key, montage=selected_channels,
        ref_mode=ref_mode, audio_layout=audio_layout, audio_manifest=audio_manifest,
        repo_id=repo_id, cache_dir=cdir, audio_env_mem=audio_env_mem,
        align_mode=align_mode, cache_version=cache_version,
        rebuild_cache=rebuild_cache, bad_ch_policy=bad_ch_policy,
    )
    if cache_audio_type != "broadband":
        _load_or_compute_multiband_audio_64hz(
            sid=sid, tid=tid, audio_layout=audio_layout, audio_manifest=audio_manifest,
            repo_id=repo_id, cache_dir=cdir, audio_mb_mem=audio_mb_mem,
            align_mode=align_mode, audio_feature_type=cache_audio_type,
            n_audio_bands=n_audio_bands, rebuild_cache=rebuild_cache,
        )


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
    cache_version: str = "v1_legacy",
    rebuild_cache: bool = False,
    bad_ch_policy: str = "keep",
    max_bad_channels: int = 3,
    audio_feature_type: str = "broadband",
    n_audio_bands: int = 8,
    num_workers: int = 1,
) -> dict[str, Any]:
    """Build leakage-free subset EEG dataset; delegates `full_32ch` to `build_eeg_only_dataset`."""
    if bad_ch_policy not in ("keep", "mask_zero", "exclude_trial"):
        raise ValueError(f"Unknown bad_ch_policy '{bad_ch_policy}'")
    if audio_feature_type not in ("broadband", "gammatone8", "gammatone8_modeq4_8_qmatch"):
        raise ValueError(f"Unknown audio_feature_type '{audio_feature_type}'")
    cache_audio_type = "gammatone8" if audio_feature_type == "gammatone8_modeq4_8_qmatch" else audio_feature_type
    if montage == "full_32ch":
        return build_eeg_only_dataset(
            subjects=subjects,
            trial_ids=trial_ids,
            window_sec=window_sec,
            hop_sec=hop_sec,
            repo_id=repo_id,
            cache_dir=cache_dir,
            align_mode=align_mode,
            cache_version=cache_version,
            rebuild_cache=rebuild_cache,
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
    audio_env_mem: dict[tuple[str, str, str], list[np.ndarray]] = {}
    audio_mb_mem: dict[tuple[str, str, str, str, int], list[np.ndarray]] = {}

    is_v2 = cache_version == "v2_repaired"
    align_tag = "" if align_mode == "legacy" else f"_{align_mode}"
    bpol_tag = "" if bad_ch_policy == "keep" else f"_{bad_ch_policy}"
    cache_suffix = (montage_key if ref_mode == "subset_car" else f"{montage_key}_{ref_mode}") + align_tag + bpol_tag
    proc_dir = cdir / f"{'preprocessed_64hz_v2_' if is_v2 else 'preprocessed_64hz_'}{cache_suffix}"
    mb_dir = (
        cdir / f"preprocessed_64hz_mb_{cache_audio_type}{align_tag}"
        if cache_audio_type != "broadband"
        else None
    )
    tids_list = [str(t) for t in trials_df["trial_id"].tolist()]

    all_eeg: list[np.ndarray] = []
    all_audio: list[list[np.ndarray]] = [[] for _ in range(N_SPEAKERS)]
    all_att_idxs: list[np.ndarray] = []
    all_trial_ids: list[np.ndarray] = []
    trial_meta: list[dict[str, Any]] = []
    trial_bad_masks: list[np.ndarray] = []
    n_excluded_bad_trials = 0
    tid_ctr = 0

    if num_workers > 1:
        from concurrent.futures import ProcessPoolExecutor

        uncached_tasks: list[tuple[Any, ...]] = []
        for sid in subj_list:
            sid_tasks = [
                (
                    sid,
                    str(row["trial_id"]),
                    montage_key,
                    selected_channels,
                    ref_mode,
                    meta["audio_layout"],
                    audio_manifest,
                    repo_id,
                    cdir,
                    align_mode,
                    cache_version,
                    rebuild_cache,
                    bad_ch_policy,
                    cache_audio_type,
                    int(n_audio_bands),
                )
                for _, row in trials_df.iterrows()
                if rebuild_cache
                or not (proc_dir / f"{sid}_{row['trial_id']}.npz").exists()
                or (mb_dir is not None and not (mb_dir / f"{sid}_{row['trial_id']}.npz").exists())
            ]
            if sid_tasks:
                if len(tids_list) >= 10:
                    _prefetch_subject_hf_files(
                        sid,
                        [t[1] for t in sid_tasks],
                        proc_dir=proc_dir,
                        mb_dir=mb_dir,
                        audio_manifest=audio_manifest,
                        repo_id=repo_id,
                        cache_dir=cdir,
                        rebuild_cache=rebuild_cache,
                    )
                uncached_tasks.extend(sid_tasks)
        if uncached_tasks:
            with ProcessPoolExecutor(max_workers=int(num_workers)) as pool:
                for fut in [pool.submit(_prewarm_subset_trial_worker, t) for t in uncached_tasks]:
                    fut.result()

    for sid in subj_list:
        s_int = int(sid.lstrip("S"))
        if len(tids_list) >= 10 and num_workers <= 1:
            _prefetch_subject_hf_files(
                sid,
                tids_list,
                proc_dir=proc_dir,
                mb_dir=mb_dir,
                audio_manifest=audio_manifest,
                repo_id=repo_id,
                cache_dir=cdir,
                rebuild_cache=rebuild_cache,
            )
        for _, row in trials_df.iterrows():
            tid = str(row["trial_id"])
            att_spk = int(row["attended_speaker"])
            eeg_proc, envs, info = _load_or_compute_subset_trial_64hz(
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
                cache_version=cache_version,
                rebuild_cache=rebuild_cache,
                bad_ch_policy=bad_ch_policy,
            )
            detected_bads = info.get("detected_bads", [])
            if bad_ch_policy == "exclude_trial" and len(detected_bads) >= max_bad_channels:
                n_excluded_bad_trials += 1
                continue

            if cache_audio_type != "broadband":
                envs = _load_or_compute_multiband_audio_64hz(
                    sid=sid,
                    tid=tid,
                    audio_layout=meta["audio_layout"],
                    audio_manifest=audio_manifest,
                    repo_id=repo_id,
                    cache_dir=cdir,
                    audio_mb_mem=audio_mb_mem,
                    align_mode=align_mode,
                    audio_feature_type=cache_audio_type,
                    n_audio_bands=int(n_audio_bands),
                    rebuild_cache=rebuild_cache,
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
            bmask = np.asarray(info.get("bad_mask", np.zeros(len(selected_channels), dtype=np.int64)), dtype=np.int64)
            trial_bad_masks.append(bmask)
            trial_meta.append({
                "trial_id": tid_ctr,
                "att_idx": att_spk - 1,
                "subject": s_int,
                "tid": tid,
                "detected_bads": list(detected_bads),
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
        "trial_meta_bad_channels": [m["detected_bads"] for m in trial_meta],
        "bad_channels_mask": np.stack(trial_bad_masks, axis=0) if trial_bad_masks else np.zeros((0, len(selected_channels)), dtype=np.int64),
        "bad_ch_policy": bad_ch_policy,
        "n_excluded_bad_trials": int(n_excluded_bad_trials),
        "cache_version": cache_version,
        "align_mode": align_mode,
        "selected_channels": selected_channels,
        "montage": montage_key,
    }
    dist = dict(sorted(Counter(dataset["trial_meta_att_idx"].tolist()).items()))
    logger.info(
        "Built subset dataset (%s, %dch): %d trials, %d windows, att_dist=%s",
        montage_key, len(selected_channels), len(trial_meta), len(dataset["att_idxs"]), dist,
    )
    return dataset
