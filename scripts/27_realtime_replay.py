"""Mode A (Offline-Equivalent Raw-to-Prediction) Replay & Full System Benchmark Runner for Frozen H1b.

Processes raw 500 Hz EEG + 4x 16 kHz audio streams + timing JSON through the frozen H1b pipeline,
verifies numerical parity against cached features and exported H1b logits, and emits:
- `run_manifest.json`
- `predictions.csv`
- `accuracy_metrics.csv`
- `latency_by_stage.csv`
- `power_trace.csv`
- `resource_summary.json`
- `REALTIME_SYSTEM_REPORT.md`
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data.audio_loader import load_trial_audio_files
from src.data.dataset_access import fetch_json_file
from src.data.hf_streaming import DEFAULT_REPO_ID, PINNED_REVISION, download_hf_file, get_default_cache_dir
from src.data.trial_loader import load_eeg_trial, load_metadata_bundle, load_timing_json
from src.deployment.h1b_runtime import (
    FROZEN_H1B_CONFIG,
    H1bOfflineRuntime,
    STAGE_LATENCY_KEYS,
    lock_and_load_h1b_checkpoints,
    sync_accelerator,
)
from src.evaluation.information_screen import load_fold_logits_npz, write_csv_rows
from src.evaluation.realtime_metrics import (
    compute_probability_and_calibration_metrics,
    compute_scientific_performance,
    compute_statistical_significance,
    fit_temperature_scaling,
    summarize_stage_latencies,
)
from src.evaluation.resource_monitor import (
    ResourceAndPowerMonitor,
    collect_hardware_manifest,
    estimate_dsp_ops_per_10s_window,
    estimate_ref_c_h1b_model_macs,
)
from src.models.ref_c_aad import RefCAADModel
from src.preprocessing.multiband_audio import audio_only_probe_multiband
from src.splits.official_split_loader import load_within_splits
from src.synchronization.timing_parser import parse_timing_json
from src.utils.logging import get_logger
from src.utils.reproducibility import collect_environment_metadata, set_seed

logger = get_logger("realtime_replay_27")


_WORKER_RUNTIME: H1bOfflineRuntime | None = None


def _preprocess_replay_trial_worker(task: tuple[Any, ...]) -> dict[str, Any]:
    global _WORKER_RUNTIME
    if _WORKER_RUNTIME is None:
        torch.set_num_threads(1)
        _WORKER_RUNTIME = H1bOfflineRuntime(device=torch.device("cpu"), use_gpu_gammatone=False)
    sid, tid, att_spk, audio_layout, audio_manifest, repo_id, cdir = task
    t0 = time.perf_counter()
    t_json = load_timing_json(sid, tid, repo_id=repo_id, cache_dir=cdir)
    tinfo = parse_timing_json(t_json)
    eeg_raw_d = load_eeg_trial(sid, tid, repo_id=repo_id, cache_dir=cdir)
    eeg_rx_ms = (time.perf_counter() - t0) * 1000.0

    t0 = time.perf_counter()
    afiles = load_trial_audio_files(tid, audio_manifest, repo_id=repo_id, cache_dir=cdir)
    aud_rx_ms = (time.perf_counter() - t0) * 1000.0

    return _WORKER_RUNTIME.preprocess_raw_trial_timed(
        eeg_raw=eeg_raw_d["eeg_raw"],
        ch_names=eeg_raw_d["ch_names"],
        t_sec=eeg_raw_d["t_sec"],
        audio_files=afiles,
        audio_layout=audio_layout,
        timing=tinfo,
        attended_speaker=att_spk,
        eeg_packet_rx_ms=eeg_rx_ms,
        audio_packet_rx_ms=aud_rx_ms,
    )


def _iter_preprocessed_trials(
    selected: list[dict[str, Any]],
    runtime: H1bOfflineRuntime,
    audio_layout: dict[str, Any],
    audio_manifest: dict[str, dict[str, str]],
    repo_id: str,
    cdir: Path,
    num_workers: int,
    allow_parallel: bool,
):
    use_par = int(num_workers) > 1 and allow_parallel
    if not use_par:
        for t_idx, item in enumerate(selected):
            sid, tid, att_spk = item["sid"], item["tid"], item["att_spk"]
            t0 = time.perf_counter()
            t_json = load_timing_json(sid, tid, repo_id=repo_id, cache_dir=cdir)
            tinfo = parse_timing_json(t_json)
            eeg_raw_d = load_eeg_trial(sid, tid, repo_id=repo_id, cache_dir=cdir)
            eeg_rx_ms = (time.perf_counter() - t0) * 1000.0

            t0 = time.perf_counter()
            afiles = load_trial_audio_files(tid, audio_manifest, repo_id=repo_id, cache_dir=cdir)
            aud_rx_ms = (time.perf_counter() - t0) * 1000.0

            prep = runtime.preprocess_raw_trial_timed(
                eeg_raw=eeg_raw_d["eeg_raw"],
                ch_names=eeg_raw_d["ch_names"],
                t_sec=eeg_raw_d["t_sec"],
                audio_files=afiles,
                audio_layout=audio_layout,
                timing=tinfo,
                attended_speaker=att_spk,
                eeg_packet_rx_ms=eeg_rx_ms,
                audio_packet_rx_ms=aud_rx_ms,
            )
            yield t_idx, item, prep
        return

    from concurrent.futures import ProcessPoolExecutor

    chunk_size = max(16, int(num_workers) * 8)
    with ProcessPoolExecutor(max_workers=int(num_workers)) as pool:
        for c_start in range(0, len(selected), chunk_size):
            chunk = selected[c_start : c_start + chunk_size]
            futs = [
                pool.submit(
                    _preprocess_replay_trial_worker,
                    (it["sid"], it["tid"], it["att_spk"], audio_layout, audio_manifest, repo_id, cdir),
                )
                for it in chunk
            ]
            for local_i, fut in enumerate(futs):
                yield c_start + local_i, chunk[local_i], fut.result()


def _select_balanced_trials(all_pairs: list[dict[str, Any]], n_trials: int = 20) -> list[dict[str, Any]]:
    """Pick trials covering all attended classes, maximizing distinct content IDs and subject spread.

    Cycles attended classes 0..3; within a class prefers an unseen content_tid and the least-used subject.
    """
    by_cls: dict[int, list[dict[str, Any]]] = {}
    for it in all_pairs:
        by_cls.setdefault(int(it["att_idx"]), []).append(it)
    classes = sorted(by_cls.keys())
    picked: list[dict[str, Any]] = []
    used_ids: set[tuple[str, str]] = set()
    seen_tids: set[str] = set()
    subj_use: dict[str, int] = {}
    target = min(n_trials, len(all_pairs))
    ci = 0
    while len(picked) < target and classes:
        cls = classes[ci % len(classes)]
        ci += 1
        pool = [x for x in by_cls[cls] if (x["sid"], x["tid"]) not in used_ids]
        if not pool:
            classes = [c for c in classes if c != cls]
            continue
        pool.sort(key=lambda x: (x["tid"] in seen_tids, subj_use.get(x["sid"], 0), x["global_trial_idx"]))
        it = pool[0]
        picked.append(it)
        used_ids.add((it["sid"], it["tid"]))
        seen_tids.add(it["tid"])
        subj_use[it["sid"]] = subj_use.get(it["sid"], 0) + 1
    return picked


def _select_trials_for_tier(
    all_pairs: list[dict[str, Any]],
    tier: str,
    max_paced_minutes: float = 30.0,
) -> list[dict[str, Any]]:
    """Select ordered `(sid, tid, att_spk, outer_fold, global_trial_idx)` items for R0/R1/R2/R3."""
    if tier == "R0":
        # 3 trials across distinct subjects/folds
        picked: list[dict[str, Any]] = []
        seen_s: set[str] = set()
        for item in all_pairs:
            if item["sid"] not in seen_s:
                picked.append(item)
                seen_s.add(item["sid"])
            if len(picked) >= 3:
                break
        return picked
    if tier == "R1":
        return _select_balanced_trials(all_pairs, n_trials=20)
    if tier == "R3":
        # Each trial is 30s (0.5 min)
        n_tr = max(1, int(round(max_paced_minutes * 2.0)))
        return all_pairs[: min(n_tr, len(all_pairs))]
    # R2: full 1,600 trials (8,000 windows)
    return all_pairs


def _prefetch_raw_hf_assets(
    selected_items: list[dict[str, Any]],
    audio_manifest: dict[str, dict[str, str]],
    repo_id: str,
    cdir: Path,
) -> None:
    """Ensure raw parquet/JSON/FLAC files are cached on local disk before starting latency/energy timers."""
    paths: set[str] = set()
    for it in selected_items:
        sid, tid = it["sid"], it["tid"]
        paths.add(f"data/eeg/subject={sid}/trial={tid}.parquet")
        paths.add(f"media/timing/subject={sid}/trial={tid}.json")
        for fname in audio_manifest[tid].values():
            paths.add(f"media/audio/{tid}/{fname}")
    todo = sorted(paths)
    if not todo:
        return
    logger.info("Pre-fetching %d raw HF files to local disk before timed benchmark...", len(todo))
    with ThreadPoolExecutor(max_workers=16) as ex:
        list(ex.map(lambda rel: download_hf_file(rel, repo_id=repo_id, cache_dir=cdir), todo))


@torch.inference_mode()
def _run_negative_controls_on_replayed_windows(
    models: dict[int, RefCAADModel],
    win_folds: np.ndarray,
    win_eeg: np.ndarray,
    win_qmatch_cands: np.ndarray,
    win_perms: np.ndarray,
    win_subjects: np.ndarray,
    win_trials: np.ndarray,
    device: torch.device,
    seed: int = 42,
) -> tuple[dict[str, np.ndarray], float]:
    """Run zero_eeg, shuffled_eeg, ssdt, time_shift, and mismatched_audio across replayed outer-test windows."""
    n = len(win_folds)
    preds_map = {
        k: np.zeros(n, dtype=np.int64)
        for k in ("zero_eeg", "shuffled_eeg", "same_subj_diff_trial", "time_shift", "mismatched_audio")
    }
    zero_couple_max = 0.0
    rng = np.random.default_rng(seed)

    for f_num in sorted(np.unique(win_folds).tolist()):
        idx_f = np.where(win_folds == f_num)[0]
        if len(idx_f) == 0:
            continue
        model = models[int(f_num)]
        model.eval()
        nf = len(idx_f)
        eeg_f = win_eeg[idx_f]  # (Nf, 640, 6)
        qm_f = win_qmatch_cands[idx_f]  # (Nf, 4, 640, 8)
        perm_f = win_perms[idx_f]  # (Nf, 4)
        subj_f = win_subjects[idx_f]
        tid_f = win_trials[idx_f]

        # Permute candidate slots once per window
        cands_perm = np.take_along_axis(qm_f, perm_f[:, :, None, None], axis=1)

        shuf_idx = rng.permutation(nf)
        mis_idx = rng.permutation(nf)
        # Same-subject different-trial index
        ssdt_idx = np.arange(nf, dtype=np.int64)
        for i in range(nf):
            pool = np.where((subj_f == subj_f[i]) & (tid_f != tid_f[i]))[0]
            if len(pool) == 0:
                pool = np.where(tid_f != tid_f[i])[0]
            if len(pool) > 0:
                ssdt_idx[i] = int(rng.choice(pool))

        shift = eeg_f.shape[1] // 2
        interventions = {
            "zero_eeg": (np.zeros_like(eeg_f), cands_perm),
            "shuffled_eeg": (eeg_f[shuf_idx], cands_perm),
            "same_subj_diff_trial": (eeg_f[ssdt_idx], cands_perm),
            "time_shift": (np.roll(eeg_f, shift=shift, axis=1), cands_perm),
            "mismatched_audio": (eeg_f, cands_perm[mis_idx]),
        }

        for cname, (e_arr, a_arr) in interventions.items():
            p_out: list[np.ndarray] = []
            for s0 in range(0, nf, 128):
                s1 = min(nf, s0 + 128)
                e_t = torch.from_numpy(np.ascontiguousarray(e_arr[s0:s1], dtype=np.float32)).to(device)
                a_t = [
                    torch.from_numpy(np.ascontiguousarray(a_arr[s0:s1, k], dtype=np.float32)).to(device)
                    for k in range(4)
                ]
                p_t = torch.from_numpy(np.ascontiguousarray(perm_f[s0:s1])).to(device=device, dtype=torch.long)
                out = model(eeg=e_t, audio=a_t, spk_of_slot=p_t)
                if cname == "zero_eeg":
                    zero_couple_max = max(zero_couple_max, float(out["couple_logits"].abs().max().item()))
                p_out.append(out["logits"].argmax(dim=-1).cpu().numpy().astype(np.int64))
            preds_map[cname][idx_f] = np.concatenate(p_out, axis=0)

    return preds_map, zero_couple_max


def run_realtime_replay(args: argparse.Namespace) -> dict[str, Any]:
    set_seed(args.seed)
    if args.threads is not None and args.threads > 0:
        torch.set_num_threads(int(args.threads))

    device = torch.device(args.device if (args.device != "cuda" or torch.cuda.is_available()) else "cpu")
    cdir = get_default_cache_dir(args.cache_dir)
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_dir = Path(args.out_dir) if args.out_dir else (REPO_ROOT / "outputs" / f"h1b_replay_{args.tier}_{device.type}_{ts}")
    out_dir.mkdir(parents=True, exist_ok=True)

    folds_meta = load_within_splits(cache_dir=cdir)
    test_tid_to_fold: dict[str, int] = {}
    for fm in folds_meta:
        f_num = int(fm["fold"])
        for t_str in fm["test_trials"]:
            test_tid_to_fold[str(t_str)] = f_num

    needed_folds = sorted(set(args.folds)) if args.folds else [0, 1, 2, 3, 4]
    models, ckpt_hashes = lock_and_load_h1b_checkpoints(args.ckpt_dir, device=device, folds=needed_folds)

    meta = load_metadata_bundle(repo_id=args.repo_id, cache_dir=cdir)
    audio_manifest = fetch_json_file("metadata/audio_manifest.json", repo_id=args.repo_id, cache_dir=cdir)
    trials_df = meta["trials"]
    trials_df = trials_df[trials_df["kind"] == "main"].copy()
    subj_list = args.subjects if args.subjects else [f"S{i:02d}" for i in range(1, 17)]

    # Build canonical global ordering matching maestro_builder.py (window_index = global_trial_idx * 5 + w_pos)
    all_pairs: list[dict[str, Any]] = []
    g_trial_idx = 0
    full_subj_list = [f"S{i:02d}" for i in range(1, 17)]
    subj_filter = set(subj_list)
    fold_filter = set(needed_folds)
    for sid in full_subj_list:
        s_int = int(sid.lstrip("S"))
        for _, row in trials_df.iterrows():
            tid = str(row["trial_id"])
            att_spk = int(row["attended_speaker"])
            f_num = test_tid_to_fold[tid]
            if sid in subj_filter and f_num in fold_filter:
                all_pairs.append({
                    "sid": sid,
                    "subject_int": s_int,
                    "tid": tid,
                    "att_spk": att_spk,
                    "att_idx": att_spk - 1,
                    "fold": f_num,
                    "global_trial_idx": g_trial_idx,
                })
            g_trial_idx += 1

    selected = _select_trials_for_tier(all_pairs, tier=args.tier, max_paced_minutes=args.max_paced_minutes)
    if not selected:
        raise RuntimeError("No trials selected for replay.")

    if not args.no_prefetch:
        _prefetch_raw_hf_assets(selected, audio_manifest=audio_manifest, repo_id=args.repo_id, cdir=cdir)

    runtime = H1bOfflineRuntime(device=device, use_gpu_gammatone=args.gpu_gammatone)

    # Warm-up model once before timed measurement
    dummy_m = next(iter(models.values()))
    _ = runtime.infer_single_window_timed(
        dummy_m,
        np.zeros((640, 6), dtype=np.float32),
        np.zeros((4, 640, 8), dtype=np.float32),
        np.array([0, 1, 2, 3], dtype=np.int64),
    )

    # Optional exported H1b reference lookup for parity check & calibration temperature
    exported_ref_by_gidx: dict[int, dict[str, Any]] = {}
    cal_logits_list: list[np.ndarray] = []
    cal_y_list: list[np.ndarray] = []
    if args.h1b_logits_dir:
        hdir = Path(args.h1b_logits_dir)
        for f_num in needed_folds:
            p_npz = hdir / f"h1b_fold_{f_num:02d}_logits.npz"
            if p_npz.exists():
                te_ref = load_fold_logits_npz(p_npz, split_filter="outer_test")
                for i_w, g_w in enumerate(te_ref["window_index"].tolist()):
                    g_w_int = int(g_w)
                    if g_w_int in exported_ref_by_gidx:
                        raise ValueError(
                            f"Duplicate window_index={g_w_int} in exported H1b logits (fold {f_num})."
                        )
                    exported_ref_by_gidx[g_w_int] = {
                        "logits": te_ref["logits"][i_w],
                        "spk_of_slot": te_ref["spk_of_slot"][i_w],
                        "true_slot": int(te_ref["true_slot"][i_w]),
                    }
                cal_ref = load_fold_logits_npz(p_npz, split_filter="calibration")
                cal_logits_list.append(cal_ref["logits"])
                cal_y_list.append(cal_ref["true_slot"])

    eeg_cache_dir = cdir / "preprocessed_64hz_v2_temporal_6ch_fc_cp_good_subset_car"
    mb_cache_dir = cdir / "preprocessed_64hz_mb_gammatone8"
    max_eeg_cache_diff = 0.0
    max_mb_cache_diff = 0.0
    n_cache_compared = 0
    max_export_logit_diff = 0.0
    n_export_compared = 0
    export_compared_by_fold: dict[int, int] = {}
    slot_order_mismatches = 0

    pred_rows: list[dict[str, Any]] = []
    stage_records: list[dict[str, float]] = []
    all_logits: list[np.ndarray] = []
    all_true_slots: list[int] = []
    all_perms: list[np.ndarray] = []
    all_subjects: list[int] = []
    all_trials: list[int] = []
    all_ctids: list[str] = []
    all_win_pos: list[int] = []
    all_folds: list[int] = []
    all_eeg_wins: list[np.ndarray] = []
    all_qm_wins: list[np.ndarray] = []
    all_raw_mb_wins: list[np.ndarray] = []
    dropped_windows = 0
    max_queue_depth = 0

    monitor = ResourceAndPowerMonitor(
        poll_interval_sec=args.power_poll_sec,
        idle_power_watts=args.idle_watts,
        external_active_watts=args.external_active_watts,
        electricity_rate_inr_per_kwh=args.electricity_rate_inr,
    )

    logger.info(
        "Starting H1b Mode A replay | tier=%s | trials=%d | device=%s | threads=%d",
        args.tier, len(selected), device, torch.get_num_threads(),
    )

    with monitor:
        for t_idx, item, prep in _iter_preprocessed_trials(
            selected=selected,
            runtime=runtime,
            audio_layout=meta["audio_layout"],
            audio_manifest=audio_manifest,
            repo_id=args.repo_id,
            cdir=cdir,
            num_workers=int(getattr(args, "num_workers", 1)),
            allow_parallel=(args.tier != "R3" and not args.gpu_gammatone),
        ):
            sid, tid = item["sid"], item["tid"]
            att_spk, f_num = item["att_spk"], item["fold"]
            g_tid = item["global_trial_idx"]
            model = models[f_num]

            # Optional numerical parity verification against stored caches
            eeg_npz = eeg_cache_dir / f"{sid}_{tid}.npz"
            mb_npz = mb_cache_dir / f"{sid}_{tid}.npz"
            if eeg_npz.exists() and mb_npz.exists():
                ze = np.load(eeg_npz, allow_pickle=False)
                zm = np.load(mb_npz, allow_pickle=False)
                max_eeg_cache_diff = max(max_eeg_cache_diff, float(np.max(np.abs(prep["eeg_64hz"] - ze["eeg"]))))
                for k in range(4):
                    max_mb_cache_diff = max(
                        max_mb_cache_diff,
                        float(np.max(np.abs(prep["envs_mb_64hz"][k] - zm[f"aud_{k}"]))),
                    )
                n_cache_compared += 1

            w_dict = prep["windows"]
            n_win = int(w_dict["n_windows"])
            trial_start_wall = time.perf_counter()

            for w_pos in range(n_win):
                g_win_idx = g_tid * 5 + w_pos
                # Paced wall-clock waiting for R3 (first window at +10s, subsequent every +5s; scaled by --pace-speedup)
                if args.tier == "R3":
                    release_sec = (10.0 + 5.0 * w_pos) / max(1e-3, float(args.pace_speedup))
                    now_elapsed = time.perf_counter() - trial_start_wall
                    if release_sec > now_elapsed:
                        time.sleep(release_sec - now_elapsed)
                    else:
                        lag_windows = int((now_elapsed - release_sec) // (5.0 / max(1e-3, float(args.pace_speedup))))
                        max_queue_depth = max(max_queue_depth, lag_windows)

                perm = np.random.default_rng(int(g_win_idx)).permutation(4).astype(np.int64)
                true_slot = int(np.where(perm == (att_spk - 1))[0][0])

                eeg_w = w_dict["eeg"][w_pos]  # (640, 6)
                aud_w = np.stack([w_dict["audio"][k][w_pos] for k in range(4)], axis=0)  # (4, 640, 8)
                inf = runtime.infer_single_window_timed(model, eeg_w, aud_w, perm)

                if g_win_idx in exported_ref_by_gidx:
                    ref_e = exported_ref_by_gidx[g_win_idx]
                    if not np.array_equal(perm, ref_e["spk_of_slot"]) or true_slot != ref_e["true_slot"]:
                        slot_order_mismatches += 1
                    max_export_logit_diff = max(
                        max_export_logit_diff, float(np.max(np.abs(inf["logits"] - ref_e["logits"])))
                    )
                    n_export_compared += 1
                    export_compared_by_fold[f_num] = export_compared_by_fold.get(f_num, 0) + 1

                amort = prep["per_window_amortized_ms"]
                wt = inf["timings_ms"]
                tot_ms = sum(amort.values()) + sum(wt.values())
                rec_ms = {**amort, **wt, "total_window_processing_ms": tot_ms}
                stage_records.append(rec_ms)

                p_clip = np.clip(inf["probs"], 1e-12, 1.0)
                ent_bits = float(-np.sum(inf["probs"] * np.log2(p_clip)))
                pred_rows.append({
                    "window_index": g_win_idx,
                    "fold": f_num,
                    "subject": item["subject_int"],
                    "subject_id": sid,
                    "content_tid": tid,
                    "trial_id": g_tid,
                    "win_pos_in_trial": w_pos,
                    "true_slot": true_slot,
                    "pred_slot": inf["pred_slot"],
                    "true_speaker": att_spk - 1,
                    "pred_speaker": inf["pred_speaker"],
                    "correct": int(inf["pred_slot"] == true_slot),
                    "max_prob": round(float(np.max(inf["probs"])), 6),
                    "entropy_bits": round(ent_bits, 6),
                    "logit_0": round(float(inf["logits"][0]), 6),
                    "logit_1": round(float(inf["logits"][1]), 6),
                    "logit_2": round(float(inf["logits"][2]), 6),
                    "logit_3": round(float(inf["logits"][3]), 6),
                    **{k: round(float(rec_ms[k]), 4) for k in STAGE_LATENCY_KEYS},
                })

                all_logits.append(inf["logits"])
                all_true_slots.append(true_slot)
                all_perms.append(perm)
                all_subjects.append(item["subject_int"])
                all_trials.append(g_tid)
                all_ctids.append(tid)
                all_win_pos.append(w_pos)
                all_folds.append(f_num)
                all_eeg_wins.append(eeg_w)
                all_qm_wins.append(inf["qmatch_cands"])
                all_raw_mb_wins.append(aud_w)

            if (t_idx + 1) % 50 == 0 or (t_idx + 1) == len(selected):
                cur_acc = float(np.mean([r["correct"] for r in pred_rows]))
                logger.info("Processed %d/%d trials (%d windows) | running_10s_acc=%.4f", t_idx + 1, len(selected), len(pred_rows), cur_acc)

    # Consolidate arrays
    logits_arr = np.stack(all_logits, axis=0)
    y_arr = np.array(all_true_slots, dtype=np.int64)
    perms_arr = np.stack(all_perms, axis=0)
    subj_arr = np.array(all_subjects, dtype=np.int64)
    trial_arr = np.array(all_trials, dtype=np.int64)
    ctid_arr = np.array(all_ctids, dtype=object)
    wpos_arr = np.array(all_win_pos, dtype=np.int64)
    fold_arr = np.array(all_folds, dtype=np.int64)
    eeg_arr = np.stack(all_eeg_wins, axis=0)
    qm_arr = np.stack(all_qm_wins, axis=0)

    # Negative controls & audio-only probe
    ctrl_preds, zero_couple_max = _run_negative_controls_on_replayed_windows(
        models=models,
        win_folds=fold_arr,
        win_eeg=eeg_arr,
        win_qmatch_cands=qm_arr,
        win_perms=perms_arr,
        win_subjects=subj_arr,
        win_trials=trial_arr,
        device=device,
        seed=args.seed,
    )
    assert zero_couple_max <= 1e-6, f"Zero-EEG coupling invariant violated: {zero_couple_max}"

    probe_res: dict[str, Any] | None = None
    if len(np.unique(ctid_arr)) >= 5:
        probe_res = audio_only_probe_multiband(
            {"construction": "qmatch_modeq4_8_mb8", "A": qm_arr, "pos": np.array([it["att_idx"] for it in selected for _ in range(5)][: len(qm_arr)], dtype=np.int64)},
            groups=ctid_arr,
            n_splits=5,
            seed=args.seed,
        )

    sci = compute_scientific_performance(
        logits=logits_arr,
        true_slot=y_arr,
        spk_of_slot=perms_arr,
        subjects=subj_arr,
        trial_ids=trial_arr,
        win_pos_in_trial=wpos_arr,
        zero_eeg_preds=ctrl_preds["zero_eeg"],
    )
    prob_uncal = compute_probability_and_calibration_metrics(logits_arr, y_arr)

    temp_cal_info: dict[str, Any] = {"applied": False}
    if cal_logits_list:
        t_opt = fit_temperature_scaling(np.concatenate(cal_logits_list, axis=0), np.concatenate(cal_y_list, axis=0))
        prob_cal = compute_probability_and_calibration_metrics(logits_arr / t_opt, y_arr)
        temp_cal_info = {
            "applied": True,
            "temperature": round(t_opt, 6),
            "note": "Fitted on inner_vl calibration logits (also used for checkpoint early stopping; exploratory calibration).",
            "calibrated_metrics": prob_cal,
        }

    stats = compute_statistical_significance(
        logits=logits_arr,
        true_slot=y_arr,
        spk_of_slot=perms_arr,
        subjects=subj_arr,
        trial_ids=trial_arr,
        content_tids=ctid_arr,
        control_preds=ctrl_preds,
        n_perm=args.n_perm,
        n_boot=args.n_boot,
        seed=args.seed,
    )
    lat_summary = summarize_stage_latencies(stage_records, stage_keys=STAGE_LATENCY_KEYS)
    lat_summary["max_queue_depth_windows"] = int(max_queue_depth)
    lat_summary["dropped_windows"] = int(dropped_windows)

    model_compute = estimate_ref_c_h1b_model_macs(dummy_m)
    dsp_compute = estimate_dsp_ops_per_10s_window()
    res_summary = {
        **monitor.summarize(n_predictions=len(pred_rows), n_trials_30s=float(len(selected))),
        "model_compute": model_compute,
        "dsp_compute_per_10s_window": dsp_compute,
    }

    parity_summary = {
        "n_trials_compared_against_cache": n_cache_compared,
        "max_eeg_64hz_abs_diff_vs_cache": max_eeg_cache_diff if n_cache_compared > 0 else None,
        "max_gammatone8_abs_diff_vs_cache": max_mb_cache_diff if n_cache_compared > 0 else None,
        "n_windows_compared_against_exported_logits": n_export_compared,
        "n_windows_expected": len(pred_rows),
        "export_compared_by_fold": {str(k): int(v) for k, v in sorted(export_compared_by_fold.items())},
        "slot_order_mismatches_vs_export": slot_order_mismatches,
        "max_logit_abs_diff_vs_export": max_export_logit_diff if n_export_compared > 0 else None,
        "frozen_reference_10s_acc": FROZEN_H1B_CONFIG["frozen_10s_reference_acc"],
        "observed_10s_acc": sci["window_10s_accuracy"],
        "abs_acc_diff_vs_frozen_reference": abs(
            sci["window_10s_accuracy"] - FROZEN_H1B_CONFIG["frozen_10s_reference_acc"]
        ) if args.tier == "R2" else None,
    }

    if args.require_parity:
        if n_export_compared == 0:
            raise RuntimeError(
                "--require-parity set but 0 windows were compared against exported H1b logits. "
                "Provide --h1b-logits-dir containing h1b_fold_XX_logits.npz for the selected folds."
            )
        if n_export_compared != len(pred_rows):
            raise RuntimeError(
                f"Incomplete parity coverage: {n_export_compared}/{len(pred_rows)} windows compared"
            )
        if slot_order_mismatches > 0 or max_export_logit_diff > args.parity_atol:
            raise RuntimeError(
                f"Parity failed: slot mismatches={slot_order_mismatches}, "
                f"max logit diff={max_export_logit_diff:.3e} > atol={args.parity_atol:.1e}"
            )
    if n_export_compared == 0:
        logger.warning("PARITY NOT VERIFIED: 0 windows compared against exported logits (no --h1b-logits-dir match).")

    manifest = {
        "benchmark_mode": "Mode_A_Offline_Equivalent_Raw_Replay",
        "tier": args.tier,
        "device": str(device),
        "gpu_gammatone": bool(runtime.use_gpu_gammatone),
        "hf_repo_id": args.repo_id,
        "hf_revision": PINNED_REVISION,
        "frozen_h1b_config": FROZEN_H1B_CONFIG,
        "checkpoint_dir": str(args.ckpt_dir),
        "checkpoint_sha256": ckpt_hashes,
        "environment": collect_environment_metadata(str(REPO_ROOT)),
        "hardware": collect_hardware_manifest(),
        "parity_verification": parity_summary,
    }

    # Write all 7 required deliverables
    (out_dir / "run_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    write_csv_rows(out_dir / "predictions.csv", pred_rows)
    write_csv_rows(out_dir / "latency_by_stage.csv", lat_summary["rows"])
    write_csv_rows(out_dir / "power_trace.csv", monitor.samples)
    (out_dir / "resource_summary.json").write_text(json.dumps(res_summary, indent=2), encoding="utf-8")

    acc_row = {
        "mode": "Mode_A_Offline_Equivalent",
        "tier": args.tier,
        "n_trials": sci["n_trials"],
        "n_windows": sci["n_windows"],
        "window_10s_acc": round(sci["window_10s_accuracy"], 6),
        "window_10s_ci_low": round(stats["acc_ci_low"], 6),
        "window_10s_ci_high": round(stats["acc_ci_high"], 6),
        "perm_p_vs_chance": round(stats["trial_blocked_perm_vs_chance"]["p_value"], 6),
        "balanced_acc": round(sci["balanced_accuracy"], 6),
        "macro_precision": round(sci["macro_precision"], 6),
        "macro_recall": round(sci["macro_recall"], 6),
        "macro_f1": round(sci["macro_f1"], 6),
        "cum_10s_acc": round(sci["cumulative_trial_accuracy"].get("10s", 0.0), 6),
        "cum_15s_acc": round(sci["cumulative_trial_accuracy"].get("15s", 0.0), 6),
        "cum_20s_acc": round(sci["cumulative_trial_accuracy"].get("20s", 0.0), 6),
        "cum_25s_acc": round(sci["cumulative_trial_accuracy"].get("25s", 0.0), 6),
        "trial_30s_acc": round(sci["trial_30s_accuracy"], 6),
        "nll_nats": round(prob_uncal["nll_nats"], 6),
        "ce_bits": round(prob_uncal["ce_bits"], 6),
        "skill_bits": round(prob_uncal["skill_bits_vs_uniform"], 6),
        "brier_score": round(prob_uncal["brier_score"], 6),
        "ece_10bin": round(prob_uncal["ece_10bin"], 6),
        "zero_eeg_acc": round(stats["paired_vs_controls"]["zero_eeg"]["control_acc"], 6),
        "shuffled_eeg_acc": round(stats["paired_vs_controls"]["shuffled_eeg"]["control_acc"], 6),
        "ssdt_acc": round(stats["paired_vs_controls"]["same_subj_diff_trial"]["control_acc"], 6),
        "time_shift_acc": round(stats["paired_vs_controls"]["time_shift"]["control_acc"], 6),
        "mismatched_audio_acc": round(stats["paired_vs_controls"]["mismatched_audio"]["control_acc"], 6),
        "audio_only_probe_acc": round(probe_res["accuracy"], 6) if probe_res else "",
    }
    write_csv_rows(out_dir / "accuracy_metrics.csv", [acc_row])

    full_json = {
        "scientific": sci,
        "probabilistic_uncalibrated": prob_uncal,
        "temperature_calibration": temp_cal_info,
        "statistics": stats,
        "audio_only_probe": probe_res,
        "latency": lat_summary,
        "resources": res_summary,
        "parity": parity_summary,
    }
    (out_dir / "full_metrics_bundle.json").write_text(json.dumps(full_json, indent=2), encoding="utf-8")
    _write_markdown_report(out_dir / "REALTIME_SYSTEM_REPORT.md", manifest, full_json)

    logger.info(
        "DONE H1b Replay (%s) | 10s_acc=%.4f | 30s_trial_acc=%.4f | p95_ms=%.2f (gate<5000=%s) -> %s",
        args.tier,
        sci["window_10s_accuracy"],
        sci["trial_30s_accuracy"],
        lat_summary["p95_processing_ms"],
        lat_summary["passes_p95_5s_gate"],
        out_dir,
    )
    return full_json


def _write_markdown_report(path: Path, manifest: dict[str, Any], bundle: dict[str, Any]) -> None:
    sci = bundle["scientific"]
    prob = bundle["probabilistic_uncalibrated"]
    stats = bundle["statistics"]
    lat = bundle["latency"]
    res = bundle["resources"]
    par = bundle["parity"]
    mc = res["model_compute"]
    dc = res["dsp_compute_per_10s_window"]

    lines = [
        f"# Frozen H1b Real-Time System & Benchmark Report (`{manifest['tier']}`, `{manifest['device']}`)",
        "",
        "> **Mode A (Offline-Equivalent Raw Replay)**: Processes raw 500 Hz 6ch EEG and 4x 16 kHz audio streams",
        "> through the exact frozen H1b preprocessing and checkpoints. Causal streaming accuracy must be",
        "> evaluated separately in Mode B.",
        "",
        "## 1. Parity & Checkpoint Verification",
        (
            "> **PARITY NOT VERIFIED**: 0 windows were compared against exported H1b logits. "
            "Strict checkpoint loading alone does not prove raw-to-logit equivalence."
            if par["n_windows_compared_against_exported_logits"] == 0
            else "> Parity checked against exported H1b logits."
        ),
        f"- **Git commit**: `{manifest['environment']['git_commit']}`",
        f"- **Checkpoints verified (`strict=True`)**: `{len(manifest['checkpoint_sha256'])}` folds",
        f"- **Cache parity (`n={par['n_trials_compared_against_cache']}` trials)**: "
        f"max EEG diff = `{par['max_eeg_64hz_abs_diff_vs_cache']}`, max Gammatone8 diff = `{par['max_gammatone8_abs_diff_vs_cache']}`",
        f"- **Exported H1b logit parity (`n={par['n_windows_compared_against_exported_logits']}` windows)**: "
        f"slot mismatches = `{par['slot_order_mismatches_vs_export']}`, max logit diff = `{par['max_logit_abs_diff_vs_export']}`",
        "",
        "## 2. Scientific Performance (Separate 10s Window vs 30s Trial Metrics)",
        (
            f"> **WARNING**: only classes {sci['classes_present']} are present in this sample; macro/balanced metrics are NOT four-class results."
            if not sci.get("four_class_metrics_valid", True)
            else f"> All four attended classes present ({sci['classes_present']})."
        ),
        (
            f"> **WARNING**: {stats['inference_note']}"
            if not stats.get("inference_reliable", True)
            else f"> Inference groups OK ({stats['n_content_groups']} content groups)."
        ),
        f"- **10-second window accuracy (`n={sci['n_windows']}`)**: **`{sci['window_10s_accuracy']:.4f}`** "
        f"(95% content-cluster CI `[{stats['acc_ci_low']:.4f}, {stats['acc_ci_high']:.4f}]`, "
        f"trial-blocked perm `p = {stats['trial_blocked_perm_vs_chance']['p_value']:.4f}`)",
        f"- **Balanced accuracy / Macro-F1**: `{sci['balanced_accuracy']:.4f}` / `{sci['macro_f1']:.4f}` "
        f"(precision=`{sci['macro_precision']:.4f}`, recall=`{sci['macro_recall']:.4f}`)",
        f"- **Cumulative trial accuracy (`n={sci['n_trials']}` trials)**: "
        + ", ".join(f"`{k}`=`{v:.4f}`" for k, v in sci["cumulative_trial_accuracy"].items()),
        f"- **30-second trial-aggregated accuracy**: **`{sci['trial_30s_accuracy']:.4f}`**",
        f"- **Listeners above 25% chance**: `{sci['n_subjects_above_chance']}/{sci['n_subjects_total']}` "
        f"(above `zero_eeg`: `{sci['n_subjects_above_zero_eeg']}/{sci['n_subjects_total']}`)",
        "",
        "## 3. Probabilistic, Information & Negative-Control Audit",
        f"- **NLL (nats)**: `{prob['nll_nats']:.4f}` | **CE (bits)**: `{prob['ce_bits']:.4f}` | "
        f"**Skill (`2 - CE_bits`)**: `{prob['skill_bits_vs_uniform']:+.4f}` bits",
        f"- **Multiclass Brier**: `{prob['brier_score']:.4f}` | **10-bin ECE**: `{prob['ece_10bin']:.4f}` | "
        f"**Mean entropy**: `{prob['mean_prediction_entropy_bits']:.4f}` bits | **Mean max-prob**: `{prob['mean_max_probability']:.4f}`",
    ]
    if bundle["temperature_calibration"].get("applied"):
        tc = bundle["temperature_calibration"]
        cm = tc["calibrated_metrics"]
        lines.append(
            f"- **Post-hoc Temperature Scaling (`T={tc['temperature']}`)**: "
            f"CE=`{cm['ce_bits']:.4f}` bits, Brier=`{cm['brier_score']:.4f}`, ECE=`{cm['ece_10bin']:.4f}` *({tc['note']})*"
        )
    lines.extend([
        "",
        "| Negative Control | Accuracy | Paired Delta (`Real - Ctrl`) | 95% Cluster CI | Paired Perm `p` |",
        "|---|---:|---:|---|---:|",
    ])
    for cname, cd in stats["paired_vs_controls"].items():
        lines.append(
            f"| `{cname}` | `{cd['control_acc']:.4f}` | `{cd['delta_acc']:+.4f}` | "
            f"`[{cd['ci_low']:+.4f}, {cd['ci_high']:+.4f}]` | `{cd['p_value_paired_cluster_perm']:.4f}` |"
        )
    if bundle["audio_only_probe"]:
        lines.append(f"- **Audio-only probe**: `{bundle['audio_only_probe']['accuracy']:.4f}` (gate `<= 0.2800`)")

    lines.extend([
        "",
        "## 4. Latency & Real-Time Deadline Performance",
        f"- **First-decision latency**: `10000.0 ms` acquisition + `{lat['first_window_computation_ms']:.2f} ms` compute = **`{lat['first_decision_total_ms']:.2f} ms`**",
        f"- **Steady-state P95 processing latency**: **`{lat['p95_processing_ms']:.2f} ms`** (5,000 ms budget -> **PASS = `{lat['passes_p95_5s_gate']}`**)",
        f"- **Real-time factor (mean / P95)**: `{lat['realtime_factor_mean']:.6f}` / `{lat['realtime_factor_p95']:.6f}`",
        f"- **Deadline misses (`> 5000 ms`)**: `{lat['deadline_miss_count']}` (`{lat['deadline_miss_pct']:.4f}%`) | "
        f"**Max queue depth**: `{lat['max_queue_depth_windows']}` | **Dropped windows**: `{lat['dropped_windows']}`",
        "",
        "| Stage | Mean (ms) | Median (ms) | P90 (ms) | P95 (ms) | P99 (ms) | Max (ms) |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ])
    for r in lat["rows"]:
        lines.append(
            f"| `{r['stage']}` | `{r['mean_ms']:.3f}` | `{r['median_ms']:.3f}` | `{r['p90_ms']:.3f}` | "
            f"`{r['p95_ms']:.3f}` | `{r['p99_ms']:.3f}` | `{r['max_ms']:.3f}` |"
        )

    lines.extend([
        "",
        "## 5. Compute, Memory & Energy Accounting",
        f"- **Neural Model (`RefCAADModel`)**: `{mc['n_total_params']:,}` params | "
        f"`{mc['total_model_macs_per_window']:,}` MACs (`{mc['total_model_flops_per_window']:,}` FLOPs) per 10s window",
        f"- **DSP Operations (reported separately)**: `{dc['total_estimated_dsp_ops_per_10s']:,}` ops per 10s window "
        f"(Gammatone bandpass=`{dc['gammatone_bandpass_macs']:,}`, EEG filter/resamp=`{dc['eeg_filter_macs'] + dc['eeg_resample_macs']:,}`)",
        f"- **CPU & RAM**: wall=`{res['wall_time_sec']}s`, CPU time=`{res['process_cpu_time_sec']}s`, "
        f"proc CPU avg/peak=`{res['proc_cpu_pct_avg']}% / {res['proc_cpu_pct_peak']}%`, "
        f"RAM avg/peak=`{res['proc_ram_mb_avg']} / {res['proc_ram_mb_peak']} MB`",
        f"- **GPU**: util avg/peak=`{res['gpu_util_pct_avg']} / {res['gpu_util_pct_peak']}%`, "
        f"torch peak VRAM=`{res['torch_cuda_peak_allocated_mb']} MB`",
        f"- **Power telemetry backends**: `{res['power_backends_used']}` | **scope: `{res['power_scope']}`** "
        f"(avg power=`{res['avg_measured_power_watts']} W`, idle=`{res['idle_power_watts']} W`)",
        f"- **Energy**: total active=`{res['total_active_energy_joules']} J` (`{res['total_active_energy_kwh']} kWh`), "
        f"incremental=`{res['incremental_energy_joules']} J`, per prediction=`{res['energy_per_prediction_joules']} J`, "
        f"per 30s trial=`{res['energy_per_30s_trial_joules']} J`",
        f"- **Electricity cost (INR)**: tariff=`{res['electricity_rate_inr_per_kwh']} INR/kWh`, "
        f"run cost=`{res['measured_run_cost_inr']} INR`, projected 24h continuous=`{res['projected_realtime_cost_inr_per_day']} INR/day`",
    ])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Frozen H1b Mode A raw-to-prediction replay & benchmark runner")
    p.add_argument("--ckpt-dir", required=True, help="Directory containing frozen H1b fold_00.pt .. fold_04.pt")
    p.add_argument("--h1b-logits-dir", default=None, help="Optional directory with exported h1b_fold_XX_logits.npz")
    p.add_argument("--tier", default="R1", choices=["R0", "R1", "R2", "R3"])
    p.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    p.add_argument("--gpu-gammatone", action="store_true", help="Accelerate 28-ch Gammatone IIR on CUDA")
    p.add_argument("--threads", type=int, default=None, help="Fixed PyTorch CPU thread count")
    p.add_argument("--num-workers", type=int, default=1, help="Parallel CPU workers for trial preprocessing (R2)")
    p.add_argument("--folds", type=int, nargs="+", default=None)
    p.add_argument("--subjects", nargs="+", default=None)
    p.add_argument("--max-paced-minutes", type=float, default=30.0)
    p.add_argument("--pace-speedup", type=float, default=1.0, help="1.0 = real wall-clock 5s cadence for R3")
    p.add_argument("--no-prefetch", action="store_true")
    p.add_argument(
        "--require-parity",
        action="store_true",
        help="Fail if no windows were compared against exported H1b logits (requires --h1b-logits-dir) or if parity exceeds tolerance.",
    )
    p.add_argument("--parity-atol", type=float, default=1e-3)
    p.add_argument("--power-poll-sec", type=float, default=0.2)
    p.add_argument("--idle-watts", type=float, default=None)
    p.add_argument("--external-active-watts", type=float, default=None)
    p.add_argument("--electricity-rate-inr", type=float, default=None)
    p.add_argument("--n-perm", type=int, default=5000)
    p.add_argument("--n-boot", type=int, default=2000)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--repo-id", default=DEFAULT_REPO_ID)
    p.add_argument("--cache-dir", default=None)
    p.add_argument("--out-dir", default=None)
    return p.parse_args(argv)


if __name__ == "__main__":
    run_realtime_replay(parse_args())
