"""Stage 1 (C1) Screening: CPU-based 4x8 E7 multiband EEG x Gammatone8 rCCA compatibility."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data.hf_streaming import DEFAULT_REPO_ID, get_default_cache_dir
from src.data.maestro_builder import (
    _load_or_compute_multiband_audio_64hz,
    _load_or_compute_subset_trial_64hz,
)
from src.data.trial_loader import load_metadata_bundle
from src.data.dataset_access import fetch_json_file
from src.evaluation.information_screen import (
    compare_against_reference,
    compute_prob_metrics,
    load_fold_logits_npz,
    write_csv_rows,
)
from src.models.e7_gammatone_cca import E7GammatoneCCACompatibility, pair_feature_names
from src.models.multiband_eeg_residual import E7_BAND_NAMES, decompose_trial_multiband_sos
from src.preprocessing.montage import resolve_montage_channels
from src.preprocessing.multiband_audio import make_multiband_candidate_bank
from src.preprocessing.windowing import (
    carve_inner_val_content,
    content_per_window,
    get_official_split_windows,
    window_trial_arrays,
)
from src.splits.official_split_loader import load_within_splits
from src.utils.logging import get_logger
from src.utils.reproducibility import set_seed

logger = get_logger("screen_e7_gt_cca")


def build_e7_and_gammatone8_dataset(
    cache_dir: str | Path | None = None,
    montage: str = "temporal_6ch_fc_cp",
    ref_mode: str = "good_subset_car",
    window_sec: float = 10.0,
    hop_sec: float = 5.0,
) -> dict[str, Any]:
    """Load v2_repaired 6ch EEG, apply trial-level E7 SOS filterbank, and load gammatone8 audio."""
    cdir = get_default_cache_dir(str(cache_dir) if cache_dir else None)
    meta = load_metadata_bundle(repo_id=DEFAULT_REPO_ID, cache_dir=cdir)
    audio_manifest = fetch_json_file("metadata/audio_manifest.json", repo_id=DEFAULT_REPO_ID, cache_dir=cdir)
    trials_df = meta["trials"]
    trials_df = trials_df[trials_df["kind"] == "main"].copy()
    selected = resolve_montage_channels(montage)
    n_ch = len(selected)
    subj_list = [f"S{i:02d}" for i in range(1, 17)]

    eeg_mem: dict[tuple[str, str, str], list[np.ndarray]] = {}
    mb_mem: dict[tuple[str, str, str, str, int], list[np.ndarray]] = {}
    all_eeg_bands: list[np.ndarray] = []
    all_audio: list[list[np.ndarray]] = [[] for _ in range(4)]
    all_att: list[np.ndarray] = []
    all_tids: list[np.ndarray] = []
    trial_meta: list[dict[str, Any]] = []
    tid_ctr = 0

    for sid in subj_list:
        s_int = int(sid.lstrip("S"))
        for _, row in trials_df.iterrows():
            tid = str(row["trial_id"])
            att_spk = int(row["attended_speaker"])
            eeg_proc, _, _ = _load_or_compute_subset_trial_64hz(
                sid=sid, tid=tid, montage_key=montage, montage=selected, ref_mode=ref_mode,
                audio_layout=meta["audio_layout"], audio_manifest=audio_manifest,
                repo_id=DEFAULT_REPO_ID, cache_dir=cdir, audio_env_mem=eeg_mem,
                align_mode="legacy", cache_version="v2_repaired", bad_ch_policy="keep",
            )
            envs_mb = _load_or_compute_multiband_audio_64hz(
                sid=sid, tid=tid, audio_layout=meta["audio_layout"], audio_manifest=audio_manifest,
                repo_id=DEFAULT_REPO_ID, cache_dir=cdir, audio_mb_mem=mb_mem,
                align_mode="legacy", audio_feature_type="gammatone8", n_audio_bands=8,
            )
            eeg_4b = decompose_trial_multiband_sos(eeg_proc)  # (T, C, 4)
            eeg_flat = eeg_4b.reshape(eeg_4b.shape[0], n_ch * 4)
            w = window_trial_arrays(eeg_flat, envs_mb, att_spk, window_sec=window_sec, hop_sec=hop_sec)
            if w is None:
                continue
            n_win = w["n_windows"]
            all_eeg_bands.append(w["eeg"].reshape(n_win, w["eeg"].shape[1], n_ch, 4))
            for k in range(4):
                all_audio[k].append(w["audio"][k])
            all_att.append(w["att_idxs"])
            all_tids.append(np.full(n_win, tid_ctr, dtype=np.int64))
            trial_meta.append({"trial_id": tid_ctr, "att_idx": att_spk - 1, "subject": s_int, "tid": tid})
            tid_ctr += 1

    return {
        "eeg_bands": np.concatenate(all_eeg_bands, axis=0),
        "audio": [np.concatenate(all_audio[k], axis=0) for k in range(4)],
        "att_idxs": np.concatenate(all_att, axis=0),
        "trial_ids": np.concatenate(all_tids, axis=0),
        "trial_meta_ids": np.array([m["trial_id"] for m in trial_meta], dtype=np.int64),
        "trial_meta_att_idx": np.array([m["att_idx"] for m in trial_meta], dtype=np.int64),
        "trial_meta_subject": np.array([m["subject"] for m in trial_meta], dtype=np.int64),
        "trial_meta_tid": np.array([m["tid"] for m in trial_meta], dtype=object),
    }


def _gather_slots(arr_nkd: np.ndarray, spk_of_slot: np.ndarray) -> np.ndarray:
    idx = spk_of_slot[:, :, None]
    return np.take_along_axis(arr_nkd, idx, axis=1)


def run_screening(args: argparse.Namespace) -> dict[str, Any]:
    set_seed(args.seed)
    cdir = get_default_cache_dir(args.cache_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    h1b_dir = Path(args.h1b_logits_dir) if args.h1b_logits_dir else None

    data = build_e7_and_gammatone8_dataset(cache_dir=cdir)
    bank = make_multiband_candidate_bank(data, construction="qmatch", equalize_mod_4_8=True)
    A_mb = bank["A"]  # (N, 4, T, 8)
    eeg_bands = data["eeg_bands"]  # (N, T, C, 4)
    att_idxs = data["att_idxs"]
    win_content = content_per_window(data)
    folds = load_within_splits(cache_dir=cdir)
    if args.folds is not None:
        fset = set(args.folds)
        folds = [f for f in folds if int(f["fold"]) in fset]

    p_names = pair_feature_names(8)
    ablation_defs: dict[str, list[int]] = {"all_32": list(range(32))}
    for b_i, b_name in enumerate(E7_BAND_NAMES):
        ablation_defs[f"eeg_{b_name}"] = [b_i * 8 + m for m in range(8)]
    for m in range(8):
        ablation_defs[f"gt_band_{m}"] = [b_i * 8 + m for b_i in range(4)]

    # Accumulators across folds for calibration and outer_test
    cal_logits_acc: dict[str, list[np.ndarray]] = {k: [] for k in ablation_defs}
    cal_y_acc: list[np.ndarray] = []
    cal_ctid_acc: list[np.ndarray] = []
    cal_ref_acc: list[np.ndarray] = []

    te_logits_acc: dict[str, list[np.ndarray]] = {k: [] for k in ablation_defs}
    te_y_acc: list[np.ndarray] = []
    te_ctid_acc: list[np.ndarray] = []
    te_ref_acc: list[np.ndarray] = []

    pair_cal_logits: list[list[np.ndarray]] = [[] for _ in range(32)]
    neg_ctrl_acc: dict[str, list[np.ndarray]] = {"zero_eeg": [], "shuffled_eeg": [], "mismatched_audio": []}
    neg_ctrl_max_abs_zero = 0.0

    for f_info in folds:
        f_num = int(f_info["fold"])
        tr_idx, te_idx = get_official_split_windows(data, f_info)
        inner_tr, inner_vl = carve_inner_val_content(data, tr_idx, val_frac=0.2, seed=args.seed + f_num)

        att_gt_tr = A_mb[inner_tr, att_idxs[inner_tr]]
        cca = E7GammatoneCCACompatibility(n_components=args.n_components, cca_reg=args.cca_reg)
        cca.fit_cca_projections(eeg_bands[inner_tr], att_gt_tr)

        phi_tr = cca.extract_compatibility_features(eeg_bands[inner_tr], A_mb[inner_tr])
        phi_cal_canon = cca.extract_compatibility_features(eeg_bands[inner_vl], A_mb[inner_vl])
        phi_te_canon = cca.extract_compatibility_features(eeg_bands[te_idx], A_mb[te_idx])

        # Load H1b reference logits & exact deterministic slot permutations if provided
        if h1b_dir is not None:
            h1b_cal = load_fold_logits_npz(h1b_dir / f"h1b_fold_{f_num:02d}_logits.npz", split_filter="calibration")
            h1b_te = load_fold_logits_npz(h1b_dir / f"h1b_fold_{f_num:02d}_logits.npz", split_filter="outer_test")
            assert np.array_equal(h1b_cal["window_index"], inner_vl), f"Fold {f_num} cal window mismatch"
            assert np.array_equal(h1b_te["window_index"], te_idx), f"Fold {f_num} te window mismatch"
            perm_cal, y_cal = h1b_cal["spk_of_slot"], h1b_cal["true_slot"]
            perm_te, y_te = h1b_te["spk_of_slot"], h1b_te["true_slot"]
            cal_ref_acc.append(h1b_cal["logits"])
            te_ref_acc.append(h1b_te["logits"])
        else:
            perm_cal = np.stack([np.random.default_rng(int(g)).permutation(4) for g in inner_vl], axis=0)
            y_cal = (perm_cal == att_idxs[inner_vl, None]).nonzero()[1]
            perm_te = np.stack([np.random.default_rng(int(g)).permutation(4) for g in te_idx], axis=0)
            y_te = (perm_te == att_idxs[te_idx, None]).nonzero()[1]

        phi_cal = _gather_slots(phi_cal_canon, perm_cal)
        phi_te = _gather_slots(phi_te_canon, perm_te)
        cal_y_acc.append(y_cal)
        cal_ctid_acc.append(win_content[inner_vl])
        te_y_acc.append(y_te)
        te_ctid_acc.append(win_content[te_idx])

        for ab_name, f_idx in ablation_defs.items():
            scale, theta, _ = cca.fit_shared_head(
                phi_tr, att_idxs[inner_tr], win_content[inner_tr], feature_idx=f_idx, seed=args.seed + f_num
            )
            lg_cal = cca.score_shared_head(phi_cal, scale, theta, feature_idx=f_idx)
            lg_te = cca.score_shared_head(phi_te, scale, theta, feature_idx=f_idx)
            cal_logits_acc[ab_name].append(lg_cal)
            te_logits_acc[ab_name].append(lg_te)

            if ab_name == "all_32":
                np.savez_compressed(
                    out_dir / f"cca_fold_{f_num:02d}_logits.npz",
                    logits=np.concatenate([lg_cal, lg_te], axis=0),
                    true_slot=np.concatenate([y_cal, y_te], axis=0),
                    spk_of_slot=np.concatenate([perm_cal, perm_te], axis=0),
                    content_tid=np.concatenate([win_content[inner_vl], win_content[te_idx]], axis=0),
                    window_index=np.concatenate([inner_vl, te_idx], axis=0),
                    split=np.array(["calibration"] * len(y_cal) + ["outer_test"] * len(y_te)),
                )
                # Negative controls on outer_test
                phi_z = cca.extract_compatibility_features(np.zeros_like(eeg_bands[te_idx]), A_mb[te_idx])
                lg_z = cca.score_shared_head(_gather_slots(phi_z, perm_te), scale, theta, feature_idx=f_idx)
                neg_ctrl_max_abs_zero = max(neg_ctrl_max_abs_zero, float(np.max(np.abs(lg_z))))
                neg_ctrl_acc["zero_eeg"].append(lg_z)

                rng_nc = np.random.default_rng(args.seed + f_num)
                p_shuf = rng_nc.permutation(len(te_idx))
                phi_sh = cca.extract_compatibility_features(eeg_bands[te_idx][p_shuf], A_mb[te_idx])
                neg_ctrl_acc["shuffled_eeg"].append(
                    cca.score_shared_head(_gather_slots(phi_sh, perm_te), scale, theta, feature_idx=f_idx)
                )
                p_mis = rng_nc.permutation(len(te_idx))
                phi_mis = cca.extract_compatibility_features(eeg_bands[te_idx], A_mb[te_idx][p_mis])
                neg_ctrl_acc["mismatched_audio"].append(
                    cca.score_shared_head(_gather_slots(phi_mis, perm_te), scale, theta, feature_idx=f_idx)
                )

        # 32 individual (EEG band x Gammatone band) compatibility scores on calibration split
        for p_i in range(32):
            sc_p, th_p, _ = cca.fit_shared_head(
                phi_tr, att_idxs[inner_tr], win_content[inner_tr], feature_idx=[p_i], seed=args.seed + f_num
            )
            pair_cal_logits[p_i].append(cca.score_shared_head(phi_cal, sc_p, th_p, feature_idx=[p_i]))

        logger.info("Fold %02d CCA screening complete", f_num)

    cal_y = np.concatenate(cal_y_acc, axis=0)
    cal_ctid = np.concatenate(cal_ctid_acc, axis=0)
    te_y = np.concatenate(te_y_acc, axis=0)
    te_ctid = np.concatenate(te_ctid_acc, axis=0)
    has_ref = bool(cal_ref_acc)
    cal_ref = np.concatenate(cal_ref_acc, axis=0) if has_ref else None
    te_ref = np.concatenate(te_ref_acc, axis=0) if has_ref else None

    ablation_rows: list[dict[str, Any]] = []
    screen_rows: list[dict[str, Any]] = []
    for ab_name in ablation_defs:
        c_lg = np.concatenate(cal_logits_acc[ab_name], axis=0)
        t_lg = np.concatenate(te_logits_acc[ab_name], axis=0)
        if has_ref and cal_ref is not None and te_ref is not None:
            c_cmp = compare_against_reference(c_lg, cal_ref, cal_y, cal_ctid, seed=args.seed)
            t_cmp = compare_against_reference(t_lg, te_ref, te_y, te_ctid, seed=args.seed)
            ablation_rows.append({"feature_group": ab_name, "split": "calibration", **c_cmp})
            ablation_rows.append({"feature_group": ab_name, "split": "outer_test", **t_cmp})
            if ab_name == "all_32":
                screen_rows.append({"candidate": "C1_e7_gammatone_cca", "split": "calibration", **c_cmp})
                screen_rows.append({"candidate": "C1_e7_gammatone_cca", "split": "outer_test", **t_cmp})
        else:
            ablation_rows.append({"feature_group": ab_name, "split": "calibration", **compute_prob_metrics(c_lg, cal_y)})
            ablation_rows.append({"feature_group": ab_name, "split": "outer_test", **compute_prob_metrics(t_lg, te_y)})

    compat_rows: list[dict[str, Any]] = []
    for p_i, pname in enumerate(p_names):
        p_lg = np.concatenate(pair_cal_logits[p_i], axis=0)
        m_dict = compute_prob_metrics(p_lg, cal_y)
        compat_rows.append({"pair": pname, "eeg_band": pname.split("_x_")[0], "gt_band": int(pname.split("gt")[1]), **m_dict})

    write_csv_rows(out_dir / "representation_ablation.csv", ablation_rows)
    write_csv_rows(out_dir / "e7_gammatone_compatibility.csv", compat_rows)
    if screen_rows:
        write_csv_rows(out_dir / "information_screen.csv", screen_rows)

    neg_summary = {
        k: compute_prob_metrics(np.concatenate(v, axis=0), te_y)["accuracy"]
        for k, v in neg_ctrl_acc.items()
    }
    neg_summary["zero_eeg_max_abs_logit"] = neg_ctrl_max_abs_zero
    logger.info("CCA Negative Controls (outer_test): %s", neg_summary)
    return {"ablation_rows": ablation_rows, "compat_rows": compat_rows, "negative_controls": neg_summary}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Stage 1 C1 screening: 4x8 E7 EEG x Gammatone8 CCA")
    p.add_argument("--cache-dir", default=None)
    p.add_argument("--h1b-logits-dir", default=None)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--n-components", type=int, default=3)
    p.add_argument("--cca-reg", type=float, default=1.0)
    p.add_argument("--folds", type=int, nargs="+", default=None)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args(argv)


if __name__ == "__main__":
    run_screening(parse_args())
