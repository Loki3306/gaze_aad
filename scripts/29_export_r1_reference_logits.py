"""Fast R1/subset reference logit exporter for frozen H1b checkpoints.

Instead of building all 1,600 trials (8,000 windows), this script selects only
the 20 R1 trials (100 windows) using the exact same deterministic selector as
`scripts/27_realtime_replay.py`, loads/caches only those 20 trials, runs the
frozen H1b fold checkpoints, and exports `h1b_fold_XX_logits.npz` with the
original canonical `window_index = global_trial_idx * 5 + w_pos` and exact
per-window candidate permutations.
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

from src.data.dataset_access import fetch_json_file  # noqa: E402
from src.data.hf_streaming import DEFAULT_REPO_ID, get_default_cache_dir  # noqa: E402
from src.data.maestro_builder import (  # noqa: E402
    _load_or_compute_multiband_audio_64hz,
    _load_or_compute_subset_trial_64hz,
    window_trial_arrays,
)
from src.data.trial_loader import load_metadata_bundle  # noqa: E402
from src.deployment.h1b_runtime import FROZEN_H1B_CONFIG, lock_and_load_h1b_checkpoints  # noqa: E402
from src.preprocessing.multiband_audio import make_multiband_candidate_bank  # noqa: E402
from src.splits.official_split_loader import load_within_splits  # noqa: E402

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
    p.add_argument("--subjects", type=str, nargs="*", default=None)
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--cache-dir", type=str, default=None)
    p.add_argument("--repo-id", type=str, default=DEFAULT_REPO_ID)
    p.add_argument("--rebuild-cache", action="store_true")
    return p.parse_args(argv)


def export_r1_reference_logits(args: argparse.Namespace) -> dict[str, Any]:
    cdir = get_default_cache_dir(args.cache_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = Path(args.ckpt_dir)
    device = torch.device(args.device if (args.device != "cuda" or torch.cuda.is_available()) else "cpu")

    folds_meta = load_within_splits(cache_dir=cdir)
    tid_to_fold: dict[str, int] = {}
    for fm in folds_meta:
        f_num = int(fm["fold"])
        for t_str in fm["test_trials"]:
            tid_to_fold[str(t_str)] = f_num

    meta = load_metadata_bundle(repo_id=args.repo_id, cache_dir=cdir)
    audio_manifest = fetch_json_file("metadata/audio_manifest.json", repo_id=args.repo_id, cache_dir=cdir)
    trials_df = meta["trials"]
    trials_df = trials_df[trials_df["kind"] == "main"].copy()

    subj_list = args.subjects if args.subjects else [f"S{s:02d}" for s in range(1, 17)]
    subj_filter = set(subj_list)
    needed_folds = sorted(set(args.folds)) if args.folds else [0, 1, 2, 3, 4]
    fold_filter = set(needed_folds)

    # Canonical global ordering matching maestro_builder.py and 27_realtime_replay.py
    all_pairs: list[dict[str, Any]] = []
    g_trial_idx = 0
    for sid in [f"S{s:02d}" for s in range(1, 17)]:
        s_int = int(sid.lstrip("S"))
        for _, row in trials_df.iterrows():
            tid = str(row["trial_id"])
            att_spk = int(row["attended_speaker"])
            f_num = tid_to_fold[tid]
            if sid in subj_filter and f_num in fold_filter:
                all_pairs.append({
                    "sid": sid,
                    "subject_int": s_int,
                    "tid": tid,
                    "att_idx": att_spk - 1,
                    "att_spk": att_spk,
                    "fold": f_num,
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

    by_fold: dict[int, list[dict[str, Any]]] = {f: [] for f in needed_folds}
    for item in selected:
        if item["fold"] in by_fold:
            by_fold[item["fold"]].append(item)

    models, _ = lock_and_load_h1b_checkpoints(ckpt_dir, folds=needed_folds, device=device)
    summary: dict[str, Any] = {"tier": args.tier, "n_trials": len(selected), "folds": {}}

    for f_num in needed_folds:
        items = by_fold.get(f_num, [])
        if not items:
            continue
        model = models[f_num]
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
                audio_manifest=audio_manifest,
                repo_id=args.repo_id,
                cache_dir=cdir,
                audio_env_mem=audio_env_mem,
                align_mode=FROZEN_H1B_CONFIG["align_mode"],
                cache_version="v2_repaired",
                rebuild_cache=args.rebuild_cache,
                bad_ch_policy=FROZEN_H1B_CONFIG["bad_ch_policy"],
                include_broadband=False,
            )
            envs = _load_or_compute_multiband_audio_64hz(
                sid=item["sid"],
                tid=item["tid"],
                audio_layout=meta["audio_layout"],
                audio_manifest=audio_manifest,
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

            eeg_w = w["eeg"].astype(np.float32)  # (N_w, 640, 6)
            n_w = int(w["n_windows"])
            bank = make_multiband_candidate_bank(
                {"audio": [w["audio"][k] for k in range(4)], "att_idxs": w["att_idxs"]},
                construction="qmatch",
                equalize_mod_4_8=True,
            )
            A_qm = bank["A"]  # (N_w, 4, 640, 8)

            for wi in range(n_w):
                g_win_idx = int(item["global_trial_idx"]) * 5 + wi
                perm = np.random.default_rng(g_win_idx).permutation(4).astype(np.int64)
                true_slot = int(np.where(perm == int(item["att_idx"]))[0][0])

                eeg_t = torch.from_numpy(eeg_w[wi : wi + 1]).to(device)
                aud_perm = A_qm[wi, perm, :, :]  # (4, 640, 8)
                audio_list = [torch.from_numpy(aud_perm[k : k + 1]).to(device) for k in range(4)]
                perm_t = torch.from_numpy(perm).unsqueeze(0).to(device)

                with torch.no_grad():
                    out = model(eeg=eeg_t, audio=audio_list, spk_of_slot=perm_t)
                    logits_np = out["logits"].squeeze(0).detach().cpu().numpy().astype(np.float32)

                fold_logits.append(logits_np)
                fold_true_slot.append(true_slot)
                fold_spk_of_slot.append(perm)
                fold_subj.append(int(item["subject_int"]))
                fold_ctid.append(str(item["tid"]))
                fold_tid.append(int(item["global_trial_idx"]))
                fold_widx.append(g_win_idx)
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
