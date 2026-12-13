"""Merge multiple `H1b-Causal v2` seed logit-export directories into a single ensemble export.

Preserves exact `fold_{f:02d}_logits.npz` schema (`logits`, `true_slot`, `spk_of_slot`,
`window_index`, `split`, `content_tid`, etc.) in canonical speaker order averaged across
seeds and mapped back onto the primary seed's exact slot ordering so every downstream
script (`52_stage3_5_warm_joint_and_stack.py`, `49_stage3_3_spatial_factorized_fusion.py`, etc.)
works directly with zero changes.

Also prints standalone per-seed and ensemble 10 s / 30 s (overlap-agg) accuracy + CE (bits).
"""
from __future__ import annotations

import argparse
import logging
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import minimize

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("merge_h1b_seeds")


def _softmax(x: np.ndarray) -> np.ndarray:
    z = x - np.max(x, axis=-1, keepdims=True)
    ez = np.exp(z)
    return ez / np.sum(ez, axis=-1, keepdims=True)


def _slots_to_canon(slot_lg: np.ndarray, spk_of_slot: np.ndarray) -> np.ndarray:
    canon = np.empty_like(slot_lg, dtype=np.float64)
    canon[np.arange(slot_lg.shape[0])[:, None], spk_of_slot] = slot_lg
    return canon


def _canon_to_slots(canon_lg: np.ndarray, spk_of_slot: np.ndarray) -> np.ndarray:
    return canon_lg[np.arange(canon_lg.shape[0])[:, None], spk_of_slot]


def _fit_temp(lg: np.ndarray, y: np.ndarray) -> float:
    def _nll(u: np.ndarray) -> float:
        z = float(np.exp(np.clip(u[0], -5.0, 5.0))) * lg
        z = z - np.max(z, axis=1, keepdims=True)
        return float(-np.mean((z - np.log(np.sum(np.exp(z), axis=1, keepdims=True)))[np.arange(len(y)), y]))

    res = minimize(_nll, np.array([0.0], dtype=np.float64), method="L-BFGS-B")
    return float(np.exp(np.clip(res.x[0], -5.0, 5.0)))


def merge_seed_dirs(
    seed_dirs: list[Path],
    out_dir: Path,
    prefix: str = "h1b_3seed",
    allow_mismatched_cal: bool = False,
) -> dict[str, float]:
    if len(seed_dirs) < 2:
        raise ValueError("Provide at least 2 seed directories to merge.")
    out_dir.mkdir(parents=True, exist_ok=True)

    n_seeds = len(seed_dirs)
    ens_te_lg_list, seed_te_lg_lists = [], [[] for _ in range(n_seeds)]
    ens_te_y_list, ens_te_gidx_list = [], []
    ens_te_probs_list = []

    for fnum in range(5):
        ref_p = sorted(seed_dirs[0].glob(f"*fold_{fnum:02d}_logits.npz"))
        if not ref_p:
            raise FileNotFoundError(f"Missing fold_{fnum:02d}_logits.npz in {seed_dirs[0]}")
        ref_z = np.load(ref_p[0], allow_pickle=True)
        ref_data = {k: ref_z[k] for k in ref_z.files}
        ref_sp = ref_data["split"].astype(str)
        merged_slot_logits = np.zeros_like(ref_data["logits"], dtype=np.float64)

        cal_canon_sum = None
        te_canon_sum = None
        cal_y = None
        te_y = None

        for si, sdir in enumerate(seed_dirs):
            sp_p = sorted(sdir.glob(f"*fold_{fnum:02d}_logits.npz"))
            if not sp_p:
                raise FileNotFoundError(f"Missing fold_{fnum:02d}_logits.npz in {sdir}")
            zs = np.load(sp_p[0], allow_pickle=True)
            cur_sp = zs["split"].astype(str)
            assert np.array_equal(cur_sp, ref_sp), f"Fold {fnum} split mismatch in {sdir}"

            for split_name in ("calibration", "outer_test"):
                mr = ref_sp == split_name
                ms = cur_sp == split_name
                ref_gi = ref_data["window_index"][mr].astype(np.int64)
                cur_gi = zs["window_index"][ms].astype(np.int64)
                # Sort by global window index to guarantee exact alignment across seeds
                or_r = np.argsort(ref_gi)
                or_s = np.argsort(cur_gi)

                if split_name == "calibration" and not np.array_equal(ref_gi[or_r], cur_gi[or_s]):
                    if not allow_mismatched_cal:
                        raise ValueError(
                            f"Fold {fnum} calibration window_index mismatch between {seed_dirs[0]} and {sdir}. "
                            "Strict confirmatory protocol requires identical untouched calibration contents across all seeds "
                            "(use scripts/54_stage3_6_confirmatory_audit_and_run.py, or pass --allow-mismatched-cal for exploratory runs only)."
                        )
                    # Exploratory fallback: keep primary seed's calibration split/logits so zero outer_test leakage occurs.
                    if si == 0:
                        ref_perm = ref_data["spk_of_slot"][mr][or_r].astype(np.int64)
                        ref_ts = ref_data["true_slot"][mr][or_r].astype(np.int64)
                        y_ref = ref_perm[np.arange(len(ref_ts)), ref_ts]
                        canon = _slots_to_canon(zs["logits"][ms][or_s].astype(np.float64), ref_perm)
                        slot_on_ref = _canon_to_slots(canon, ref_perm)
                        inv_r = np.empty_like(or_r); inv_r[or_r] = np.arange(len(or_r))
                        merged_slot_logits[mr] = slot_on_ref[inv_r]
                        cal_canon_sum = canon
                        cal_y = y_ref
                    else:
                        if fnum == 0:
                            logger.info("Note: %s uses a different inner calibration split; keeping primary seed cal logits & averaging all %d seeds on outer_test.", sdir.name, n_seeds)
                        # On fold fnum, overwrite primary seed cal only once (si == 0 sets it cleanly above)
                        if si == 1:
                            merged_slot_logits[mr] = ref_data["logits"][mr].astype(np.float64)
                            ref_perm = ref_data["spk_of_slot"][mr][or_r].astype(np.int64)
                            ref_ts = ref_data["true_slot"][mr][or_r].astype(np.int64)
                            cal_y = ref_perm[np.arange(len(ref_ts)), ref_ts]
                            cal_canon_sum = _slots_to_canon(ref_data["logits"][mr][or_r].astype(np.float64), ref_perm)
                    continue

                assert np.array_equal(ref_gi[or_r], cur_gi[or_s]), f"Fold {fnum} {split_name} window_index mismatch in {sdir}"

                ref_perm = ref_data["spk_of_slot"][mr][or_r].astype(np.int64)
                cur_perm = zs["spk_of_slot"][ms][or_s].astype(np.int64)
                ref_ts = ref_data["true_slot"][mr][or_r].astype(np.int64)
                cur_ts = zs["true_slot"][ms][or_s].astype(np.int64)
                y_ref = ref_perm[np.arange(len(ref_ts)), ref_ts]
                y_cur = cur_perm[np.arange(len(cur_ts)), cur_ts]
                assert np.array_equal(y_ref, y_cur), f"Fold {fnum} {split_name} label mismatch in {sdir}"

                canon = _slots_to_canon(zs["logits"][ms][or_s].astype(np.float64), cur_perm)
                slot_on_ref = _canon_to_slots(canon, ref_perm)

                inv_r = np.empty_like(or_r)
                inv_r[or_r] = np.arange(len(or_r))
                merged_slot_logits[mr] += slot_on_ref[inv_r] / float(n_seeds)

                if split_name == "calibration":
                    cal_canon_sum = canon / float(n_seeds) if cal_canon_sum is None else cal_canon_sum + canon / float(n_seeds)
                    cal_y = y_ref
                else:
                    te_canon_sum = canon / float(n_seeds) if te_canon_sum is None else te_canon_sum + canon / float(n_seeds)
                    te_y = y_ref
                    seed_te_lg_lists[si].append(canon)
                    if si == 0:
                        ens_te_gidx_list.append(ref_gi[or_r])

        assert cal_canon_sum is not None and te_canon_sum is not None and cal_y is not None and te_y is not None
        tau = _fit_temp(cal_canon_sum, cal_y)
        ens_te_lg_list.append(te_canon_sum)
        ens_te_y_list.append(te_y)
        ens_te_probs_list.append(_softmax(tau * te_canon_sum))

        out_dict = dict(ref_data)
        out_dict["logits"] = merged_slot_logits.astype(np.float32)
        np.savez_compressed(out_dir / f"{prefix}_fold_{fnum:02d}_logits.npz", **out_dict)

    all_y = np.concatenate(ens_te_y_list)
    all_lg = np.concatenate(ens_te_lg_list, axis=0)
    all_p = np.concatenate(ens_te_probs_list, axis=0)
    all_gi = np.concatenate(ens_te_gidx_list)

    # Overlap-agg 30 s accuracy assuming 5 consecutive windows per trial
    order = np.argsort(all_gi)
    n_tr = len(order) // 5
    lp5 = np.log(np.clip(all_p[order], 1e-12, 1.0)).reshape(n_tr, 5, 4)
    y5 = all_y[order].reshape(n_tr, 5)[:, 0]
    acc_30 = float(np.mean(np.argmax(np.sum(lp5, axis=1), axis=1) == y5))
    acc_10 = float(np.mean(np.argmax(all_lg, axis=1) == all_y))
    ce_10 = float(np.mean(-np.log2(np.clip(all_p, 1e-12, 1.0)[np.arange(len(all_y)), all_y])))

    logger.info("=== H1b-Causal v2 %d-Seed Ensemble ===", n_seeds)
    for si, sdir in enumerate(seed_dirs):
        slg = np.concatenate(seed_te_lg_lists[si], axis=0)
        logger.info("  seed[%d] (%s): 10s_acc = %.4f", si, sdir.name, float(np.mean(np.argmax(slg, axis=1) == all_y)))
    logger.info("  ENSEMBLE 10s_acc = %.4f | 30s_overlap_agg = %.4f | CE = %.5f bits", acc_10, acc_30, ce_10)
    return {"ens_10s": acc_10, "ens_30s": acc_30, "ens_ce_bits": ce_10}


def main() -> None:
    p = argparse.ArgumentParser(description="Merge multiple H1b-Causal v2 seed logit exports")
    p.add_argument("--seed-dirs", nargs="+", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--prefix", default="h1b_3seed")
    p.add_argument("--allow-mismatched-cal", action="store_true", help="Exploratory fallback when seeds used different inner_val splits")
    args = p.parse_args()
    merge_seed_dirs(
        [Path(d) for d in args.seed_dirs],
        Path(args.out_dir),
        prefix=args.prefix,
        allow_mismatched_cal=bool(args.allow_mismatched_cal),
    )


if __name__ == "__main__":
    main()
