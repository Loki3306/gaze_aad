"""Fast R1/subset reference logit exporter for frozen H1b checkpoints.

Instead of building all 1,600 trials (8,000 windows), this script selects only
the 20 R1 trials (100 windows) using the exact same deterministic selector as
`scripts/27_realtime_replay.py`, loads/caches only those 20 trials, runs the
frozen H1b fold checkpoints, and exports `h1b_fold_XX_logits.npz` with the
original canonical `window_index = global_trial_idx * 5 + w_pos`.
"""
from __future__ import annotations

import argparse
import importlib.util
import logging
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.maestro_builder import (  # noqa: E402
    DEFAULT_REPO_ID,
    _load_or_compute_multiband_audio_64hz,
    _load_or_compute_subset_trial_64hz,
    load_metadata_bundle,
    window_trial_arrays,
)
from src.splits.official_split_loader import load_within_splits  # noqa: E402
from src.deployment.h1b_runtime import FROZEN_H1B_CONFIG, lock_and_load_h1b_checkpoints  # noqa: E402
from src.preprocessing.multiband_audio import make_multiband_candidate_bank  # noqa: E402

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("export_r1_ref_logits")


def _load_replay_selector():
    p = ROOT / "scripts" / "27_realtime_replay.py"
    spec = importlib.util.spec_from_file_location("m27_replay_sel", str(p))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load {p}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["m27_replay_sel"] = mod
    spec.loader.exec_module(mod)
    return mod._select_trials_for_tier


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Export frozen H1b reference logits for R1 (20 trials / 100 windows).")
    p.add_argument("--ckpt-dir", type=str, required=True, help="Directory with fold_00.pt .. fold_04.pt")
    p.add_argument("--out-dir", type=str, required=True, help="Output directory for h1b_fold_XX_logits.npz")
    p.add_argument("--tier", type=str, default="R1", choices=["R0", "R1", "R2", "R3"])
    p.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--cache-dir", type=str, default=None)
    p.add_argument("--repo-id", type=str, default=DEFAULT_REPO_ID)
    p.add_argument("--rebuild-cache", action="store_true")
    return p.parse_args(argv)


def export_r1_reference_logits(args: argparse.Namespace) -> dict[str, Any]:
    cdir = Path(args.cache_dir) if args.cache_dir else None
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = Path(args.ckpt_dir)
    device = torch.device(args.device)

    meta = load_metadata_bundle(repo_id=args.repo_id, cache_dir=cdir)
    trials_df = meta["trials"].sort_values("trial_id").reset_index(drop=True)
    within_folds = load_within_splits(repo_id=args.repo_id, cache_dir=cdir)
    tid_to_fold: dict[str, int] = {}
    for f_idx, f_dict in enumerate(within_folds):
        for tid in f_dict["test_trials"]:
            tid_to_fold[str(tid)] = f_idx

    all_subjects = [f"S{s:02d}" for s in range(1, 17)]
    all_pairs: list[dict[str, Any]] = []
    g_trial_idx = 0
    for sid in all_subjects:
        s_int = int(sid.lstrip("S"))
        for _, row in trials_df.iterrows():
            tid = str(row["trial_id"])
            att_spk = int(row["attended_speaker"])
            all_pairs.append({
                "sid": sid,
                "subject_int": s_int,
                "tid": tid,
                "att_idx": att_spk - 1,
                "att_spk": att_spk,
                "fold": tid_to_fold[tid],
                "global_trial_idx": g_trial_idx,
            })
            g_trial_idx += 1

    select_fn = _load_replay_selector()
    selected = select_fn(all_pairs, args.tier)
    logger.info("Selected %d trials for tier=%s", len(selected), args.tier)

    montage_key = FROZEN_H1B_CONFIG["montage"]
    selected_channels = list(FROZEN_H1B_CONFIG["channels"])
    audio_env_mem: dict[tuple[str, str, str], list[np.ndarray]] = {}
    audio_mb_mem: dict[tuple[str, str, str, str, int], list[np.ndarray]] = {}

    by_fold: dict[int, list[dict[str, Any]]] = {f: [] for f in args.folds}
    for item in selected:
        if item["fold"] in by_fold:
            by_fold[item["fold"]].append(item)

    runtimes = lock_and_load_h1b_checkpoints(ckpt_dir, folds=list(args.folds), device=device)
    summary: dict[str, Any] = {"tier": args.tier, "n_trials": len(selected), "folds": {}}
    for f_num in args.folds:
        items = by_fold.get(f_num, [])
        if not items:
            continue
        model = runtimes[f_num].model
        model.eval()

        fold_logits: list[np.ndarray] = []
        fold_true_slot: list[int] = []
        fold_spk_of_slot: list[np.ndarray] = []
        fold_subj: list[int] = []
        fold_ctid: list[str] = []
        fold_tid: list[int] = []
        fold_widx: list[int] = []
        fold_split: list[str] = []

        for item in items:
            eeg_proc, _, _ = _load_or_compute_subset_trial_64hz(
                sid=item["sid"],
                tid=item["tid"],
                montage_key=montage_key,
                montage=selected_channels,
                ref_mode=FROZEN_H1B_CONFIG["ref_mode"],
                audio_layout=meta["audio_layout"],
                audio_manifest=meta["audio_manifest"],
                repo_id=args.repo_id,
                cache_dir=cdir,
                audio_env_mem=audio_env_mem,
                align_mode=FROZEN_H1B_CONFIG["align_mode"],
                cache_version=FROZEN_H1B_CONFIG["cache_version"],
                rebuild_cache=args.rebuild_cache,
                bad_ch_policy=FROZEN_H1B_CONFIG["bad_ch_policy"],
            )
            envs = _load_or_compute_multiband_audio_64hz(
                sid=item["sid"],
                tid=item["tid"],
                audio_layout=meta["audio_layout"],
                audio_manifest=meta["audio_manifest"],
                repo_id=args.repo_id,
                cache_dir=cdir,
                audio_mb_mem=audio_mb_mem,
                align_mode=FROZEN_H1B_CONFIG["align_mode"],
                audio_feature_type="gammatone8",
                n_audio_bands=8,
                rebuild_cache=args.rebuild_cache,
            )
            w = window_trial_arrays(
                eeg_proc,
                envs,
                item["att_spk"],
                window_sec=FROZEN_H1B_CONFIG["window_sec"],
                hop_sec=FROZEN_H1B_CONFIG["hop_sec"],
            )
            if w is None:
                raise RuntimeError(f"Windowing returned None for {item['sid']} {item['tid']}")

            eeg_w = w["eeg"].astype(np.float32)  # (N_w, C, T)
            n_w = int(w["n_windows"])
            cand_w = make_multiband_candidate_bank(
                [w["audio"][k] for k in range(4)],
                audio_feature_type="gammatone8_modeq4_8_qmatch",
            ).astype(np.float32)

            with torch.no_grad():
                eeg_t = torch.from_numpy(eeg_w).to(device)
                aud_t = torch.from_numpy(cand_w).to(device)
                out = model(eeg_t, aud_t)
                logits_np = out["logits"].detach().cpu().numpy().astype(np.float32)

            for wi in range(n_w):
                fold_logits.append(logits_np[wi])
                fold_true_slot.append(int(item["att_idx"]))
                fold_spk_of_slot.append(np.arange(4, dtype=np.int64))
                fold_subj.append(int(item["subject_int"]))
                fold_ctid.append(str(item["tid"]))
                fold_tid.append(int(item["global_trial_idx"]))
                fold_widx.append(int(item["global_trial_idx"]) * 5 + wi)
                fold_split.append("outer_test")

        out_npz = out_dir / f"h1b_fold_{f_num:02d}_logits.npz"
        np.savez_compressed(
            out_npz,
            logits=np.stack(fold_logits, axis=0),
            true_slot=np.asarray(fold_true_slot, dtype=np.int64),
            spk_of_slot=np.stack(fold_spk_of_slot, axis=0),
            subject=np.asarray(fold_subj, dtype=np.int64),
            content_tid=np.asarray(fold_ctid),
            trial_id=np.asarray(fold_tid, dtype=np.int64),
            window_index=np.asarray(fold_widx, dtype=np.int64),
            split=np.asarray(fold_split),
        )
        summary["folds"][str(f_num)] = {"n_windows": len(fold_widx), "path": str(out_npz)}
        logger.info("Exported fold %02d: %d windows -> %s", f_num, len(fold_widx), out_npz)

    return summary


def main() -> None:
    export_r1_reference_logits(parse_args())


if __name__ == "__main__":
    main()
