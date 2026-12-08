"""CONF-004: Validate Boundary-Free Centre-Cropped Coupling on Frozen Ref-B.

Reproduces Ref-B uncropped coupling, validates centre-cropped ([:, bw:-bw, :])
coupling and negative controls without modifying weights or training, and resolves
CONF-003 pooled-vs-fold prediction consistency.
"""
from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data.hf_streaming import PINNED_REVISION, get_default_cache_dir
from src.data.maestro_builder import build_eeg_subset_dataset
from src.evaluation.boundary_free_coupling import (
    compute_confusion_matrix_rows,
    compute_file_sha256,
    evaluate_boundary_free_conditions,
    verify_pooled_fold_consistency,
)
from src.evaluation.temporal_artifact_analysis import (
    assert_model_parameters_unchanged,
    compute_temporal_centering_stats,
    paired_delta_group_bootstrap,
    resolve_boundary_width,
    snapshot_model_parameters,
    verify_intervention_invariance,
)
from src.models.e7_e8_residual_model import extract_e0_state_dict
from src.models.wave1_aad import Wave1AADModel
from src.preprocessing.audio_preprocessing import audio_only_probe, make_candidate_bank
from src.preprocessing.montage import resolve_montage_channels
from src.preprocessing.windowing import (
    content_per_window,
    get_official_split_windows,
    subject_per_window,
)
from src.splits.official_split_loader import load_within_splits
from src.utils.logging import get_logger
from src.utils.reproducibility import collect_environment_metadata, set_seed

logger = get_logger("conf_004")

CONF004_CONDITIONS: tuple[str, ...] = (
    "real_eeg_uncropped",
    "zero_eeg_uncropped",
    "real_eeg_cropped",
    "zero_eeg_cropped",
    "shuffled_eeg_cropped",
    "mismatched_audio_cropped",
    "constant_eeg_cropped",
)


def _load_h16():
    p = REPO_ROOT / "scripts" / "16_run_wave1_experiments.py"
    spec = importlib.util.spec_from_file_location("wave1_experiments_16_c4", p)
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(mod)
    return mod


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


@torch.no_grad()
def _encode_conf004_split(
    model: Wave1AADModel,
    sp_gpu: Any,
    seed: int = 42,
    batch_size: int = 256,
) -> dict[str, Any]:
    """Encode paired real/zero/shuffled EEG and original/mismatched audio with strict invariance checks."""
    model.eval()
    rng = np.random.default_rng(seed)
    n_tot = sp_gpu.N
    k_cands = sp_gpu.K
    perm_win = torch.from_numpy(rng.permutation(n_tot)).to(sp_gpu.device)
    shuf_eeg_full = sp_gpu.eeg[perm_win]
    roll_shift = max(1, n_tot // 3)
    roll_idx = torch.roll(torch.arange(n_tot, device=sp_gpu.device), shifts=roll_shift)

    z_real_list, z_zero_list, z_shuf_list = [], [], []
    a_orig_lists: list[list[torch.Tensor]] = [[] for _ in range(k_cands)]
    a_mis_lists: list[list[torch.Tensor]] = [[] for _ in range(k_cands)]
    labels_all, perms_all = [], []

    audio_max_diff = 0.0
    spk_max_diff = 0.0
    mismatch_max_diff = 0.0

    offset = 0
    for eeg, _, _, _, audio, label, spk_of_slot, _, _ in sp_gpu.iter_eval_batches(batch_size):
        bsz = label.numel()
        sl = slice(offset, offset + bsz)
        offset += bsz

        ref_audio_stack = torch.stack([a.detach().clone() for a in audio], dim=1)
        ref_spk_of_slot = spk_of_slot.detach().clone()

        eeg_zero = torch.zeros_like(eeg)
        eeg_shuf = shuf_eeg_full[sl]
        aud_mis = [sp_gpu.eval_cands[roll_idx[sl], k].clone() for k in range(k_cands)]

        cond_audio_map = {
            "real_eeg": [a.clone() for a in audio],
            "zero_eeg": [a.clone() for a in audio],
            "shuffled_eeg": [a.clone() for a in audio],
            "mismatched_audio": aud_mis,
        }
        cond_spk_map = {k: spk_of_slot.clone() for k in cond_audio_map}

        inv = verify_intervention_invariance(
            ref_audio_stack,
            ref_spk_of_slot,
            cond_audio_map,
            cond_spk_map,
            expect_mismatch_audio=("mismatched_audio",),
        )
        audio_max_diff = max(audio_max_diff, inv["audio_max_abs_diff"])
        spk_max_diff = max(spk_max_diff, inv["spk_of_slot_max_abs_diff"])
        mismatch_max_diff = max(mismatch_max_diff, inv["mismatched_audio_max_abs_diff"])

        z_real_list.append(model.encode({"eeg": eeg})["eeg"])
        z_zero_list.append(model.encode({"eeg": eeg_zero})["eeg"])
        z_shuf_list.append(model.encode({"eeg": eeg_shuf})["eeg"])
        for k in range(k_cands):
            a_orig_lists[k].append(model.e0_base.audio_encoder(cond_audio_map["real_eeg"][k]))
            a_mis_lists[k].append(model.e0_base.audio_encoder(cond_audio_map["mismatched_audio"][k]))

        labels_all.append(label.cpu().numpy())
        perms_all.append(ref_spk_of_slot.cpu().numpy())

    return {
        "z_real": torch.cat(z_real_list, dim=0),
        "z_zero": torch.cat(z_zero_list, dim=0),
        "z_shuf": torch.cat(z_shuf_list, dim=0),
        "a_orig": [torch.cat(a_orig_lists[k], dim=0) for k in range(k_cands)],
        "a_mis": [torch.cat(a_mis_lists[k], dim=0) for k in range(k_cands)],
        "labels": np.concatenate(labels_all, axis=0),
        "spk_of_slot": np.concatenate(perms_all, axis=0),
        "audio_max_abs_diff": audio_max_diff,
        "spk_of_slot_max_abs_diff": spk_max_diff,
        "mismatched_audio_max_abs_diff": mismatch_max_diff,
    }


def run_conf_004(args: argparse.Namespace) -> dict[str, Any]:
    t_start = time.time()
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    cdir = get_default_cache_dir(args.cache_dir)
    h16 = _load_h16()
    selected_channels = resolve_montage_channels(args.montage)
    base_dir = Path(args.base_dir)

    data = build_eeg_subset_dataset(
        montage=args.montage,
        ref_mode=args.ref_mode,
        window_sec=args.window_sec,
        hop_sec=args.hop_sec,
        cache_dir=cdir,
    )
    bank = make_candidate_bank(
        data,
        construction="qmatch",
        window_sec=args.window_sec,
        hop_sec=args.hop_sec,
        seed=args.seed,
    )
    win_content = content_per_window(data)
    win_subjects = subject_per_window(data)
    probe = audio_only_probe(bank, win_content, seed=args.seed)

    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_id = (
        f"conf004_boundary_free_{args.montage}_{args.ref_mode}_"
        f"{args.split_mode}_w{args.window_sec:g}_h{args.hop_sec:g}_s{args.seed}_{ts}"
    )
    out_root = Path(args.out_dir) if args.out_dir else (REPO_ROOT / "outputs")
    run_dir = out_root / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    logger.info("Starting %s | base_dir=%s | probe=%.4f | device=%s", run_id, base_dir, probe["accuracy"], device)

    folds = load_within_splits(cache_dir=cdir)
    if args.folds is not None:
        fset = set(args.folds)
        folds = [f for f in folds if int(f["fold"]) in fset]

    fold_rows: list[dict[str, Any]] = []
    cm_rows: list[dict[str, Any]] = []
    win_pred_rows: list[dict[str, Any]] = []
    ckpt_hashes: dict[str, str] = {}

    fold_weights: list[int] = []
    pooled_labels: list[np.ndarray] = []
    pooled_groups: list[np.ndarray] = []
    pooled_subjects: list[np.ndarray] = []

    pooled_store: dict[str, dict[str, list[Any]]] = {
        c: {
            "raw_preds": [],
            "raw_logits": [],
            "raw_fold_accs": [],
            "stable_preds": [],
            "stable_logits": [],
            "stable_fold_accs": [],
        }
        for c in CONF004_CONDITIONS
    }

    receptive_field_val = 0
    bw_val = 0
    orig_len_val = 0
    cropped_len_val = 0
    max_param_drift = 0.0
    max_audio_inv_diff = 0.0
    max_spk_inv_diff = 0.0
    zero_center_max_std = 0.0

    for fold_info in folds:
        fold_num = int(fold_info["fold"])
        _, te_idx = get_official_split_windows(data, fold_info)

        ckpt_path = base_dir / f"fold_{fold_num:02d}.pt"
        if not ckpt_path.exists():
            raise FileNotFoundError(f"Missing Ref-B checkpoint: {ckpt_path}")
        ckpt_hashes[f"fold_{fold_num:02d}"] = compute_file_sha256(ckpt_path)

        model = Wave1AADModel(n_eeg_ch=len(selected_channels)).to(device)
        model.e0_base.load_state_dict(
            extract_e0_state_dict(torch.load(ckpt_path, map_location=device)),
            strict=True,
        )
        model.eval()
        param_snap = snapshot_model_parameters(model)

        receptive_field_val = int(model.e0_base.encoders["eeg"].receptive_field)
        aud_rf = int(model.e0_base.audio_encoder.receptive_field)
        assert receptive_field_val == aud_rf, f"EEG RF ({receptive_field_val}) != Audio RF ({aud_rf})"

        te_gpu = h16.MultiViewGPUSplitTensors(data, bank, te_idx, device, train=False)
        orig_len_val = int(te_gpu.T)
        bw_val = resolve_boundary_width(orig_len_val, receptive_field_val)
        cropped_len_val = orig_len_val - 2 * bw_val
        if orig_len_val == 640 and receptive_field_val == 63:
            assert bw_val == 31 and cropped_len_val == 578

        enc = _encode_conf004_split(model, te_gpu, seed=args.seed + fold_num)
        max_audio_inv_diff = max(max_audio_inv_diff, enc["audio_max_abs_diff"])
        max_spk_inv_diff = max(max_spk_inv_diff, enc["spk_of_slot_max_abs_diff"])

        y_te = enc["labels"]
        g_te = win_content[te_idx]
        s_te = win_subjects[te_idx]
        perms_te = enc["spk_of_slot"]
        n_fold = len(y_te)

        # Measure central embedding constancy on zero_eeg
        z0_center = enc["z_zero"][:, bw_val : orig_len_val - bw_val, :].detach().cpu().numpy()
        z0_center_stats = compute_temporal_centering_stats(z0_center, receptive_field=1)
        zero_center_max_std = max(zero_center_max_std, float(z0_center_stats["centered_temporal_std"]))

        cond_res = evaluate_boundary_free_conditions(
            head=model.e0_base.head,
            z_real=enc["z_real"],
            z_zero=enc["z_zero"],
            z_shuf=enc["z_shuf"],
            a_orig=enc["a_orig"],
            a_mis=enc["a_mis"],
            labels=y_te,
            receptive_field=receptive_field_val,
        )

        fold_weights.append(n_fold)
        pooled_labels.append(y_te)
        pooled_groups.append(g_te)
        pooled_subjects.append(s_te)

        for cname in CONF004_CONDITIONS:
            cr = cond_res[cname]
            raw_r = cr["raw"]
            stb_r = cr["stable"]

            pooled_store[cname]["raw_preds"].append(raw_r["preds"])
            pooled_store[cname]["raw_logits"].append(raw_r["couple_logits"])
            pooled_store[cname]["raw_fold_accs"].append(raw_r["coupling_only_acc"])
            pooled_store[cname]["stable_preds"].append(stb_r["preds"])
            pooled_store[cname]["stable_logits"].append(stb_r["couple_logits"])
            pooled_store[cname]["stable_fold_accs"].append(stb_r["coupling_only_acc"])

            fold_rows.append({
                "fold": fold_num,
                "n_windows": n_fold,
                "condition": cname,
                "seq_len": cr["seq_len"],
                "boundary_width": cr["boundary_width"],
                "raw_head_acc": raw_r["coupling_only_acc"],
                "raw_head_logit_rms": raw_r["coupling_logit_rms"],
                "stable_pearson_acc": stb_r["coupling_only_acc"],
                "stable_pearson_logit_rms": stb_r["coupling_logit_rms"],
                "raw_pred_slot_0": raw_r["pred_dist"][0],
                "raw_pred_slot_1": raw_r["pred_dist"][1],
                "raw_pred_slot_2": raw_r["pred_dist"][2],
                "raw_pred_slot_3": raw_r["pred_dist"][3],
                "stable_pred_slot_0": stb_r["pred_dist"][0],
                "stable_pred_slot_1": stb_r["pred_dist"][1],
                "stable_pred_slot_2": stb_r["pred_dist"][2],
                "stable_pred_slot_3": stb_r["pred_dist"][3],
            })
            cm_rows.extend(compute_confusion_matrix_rows(y_te, stb_r["preds"], f"{cname}_stable", f"fold_{fold_num:02d}"))

        # Per-window prediction record (preserving window IDs, subject IDs, content IDs, labels, permutations)
        for wi in range(n_fold):
            win_pred_rows.append({
                "fold": fold_num,
                "window_idx": int(te_idx[wi]),
                "subject": int(s_te[wi]),
                "content_tid": str(g_te[wi]),
                "label": int(y_te[wi]),
                "spk_slot_0": int(perms_te[wi, 0]),
                "spk_slot_1": int(perms_te[wi, 1]),
                "spk_slot_2": int(perms_te[wi, 2]),
                "spk_slot_3": int(perms_te[wi, 3]),
                "pred_real_uncropped": int(cond_res["real_eeg_uncropped"]["stable"]["preds"][wi]),
                "pred_real_cropped": int(cond_res["real_eeg_cropped"]["stable"]["preds"][wi]),
                "pred_zero_cropped_raw": int(cond_res["zero_eeg_cropped"]["raw"]["preds"][wi]),
                "pred_zero_cropped_stable": int(cond_res["zero_eeg_cropped"]["stable"]["preds"][wi]),
                "pred_shuffled_cropped": int(cond_res["shuffled_eeg_cropped"]["stable"]["preds"][wi]),
                "pred_mismatch_cropped": int(cond_res["mismatched_audio_cropped"]["stable"]["preds"][wi]),
                "pred_constant_cropped": int(cond_res["constant_eeg_cropped"]["stable"]["preds"][wi]),
            })

        drift = assert_model_parameters_unchanged(model, param_snap, atol=0.0)
        max_param_drift = max(max_param_drift, drift)
        logger.info(
            "Fold %02d | real_uncrop=%.4f real_crop=%.4f | zero_crop(raw=%.4f, stable=%.4f) | shuf_crop=%.4f mis_crop=%.4f",
            fold_num,
            cond_res["real_eeg_uncropped"]["stable"]["coupling_only_acc"],
            cond_res["real_eeg_cropped"]["stable"]["coupling_only_acc"],
            cond_res["zero_eeg_cropped"]["raw"]["coupling_only_acc"],
            cond_res["zero_eeg_cropped"]["stable"]["coupling_only_acc"],
            cond_res["shuffled_eeg_cropped"]["stable"]["coupling_only_acc"],
            cond_res["mismatched_audio_cropped"]["stable"]["coupling_only_acc"],
        )

    # Pooled aggregation directly from concatenated per-fold predictions + strict consistency assertions
    all_y = np.concatenate(pooled_labels, axis=0)
    all_g = np.concatenate(pooled_groups, axis=0)
    all_s = np.concatenate(pooled_subjects, axis=0)
    assert len(win_pred_rows) == len(all_y)

    pooled_rows: list[dict[str, Any]] = []
    pooled_summary_map: dict[str, dict[str, Any]] = {}
    for cname in CONF004_CONDITIONS:
        st = pooled_store[cname]
        raw_preds = np.concatenate(st["raw_preds"], axis=0)
        raw_logits = np.concatenate(st["raw_logits"], axis=0)
        stb_preds = np.concatenate(st["stable_preds"], axis=0)
        stb_logits = np.concatenate(st["stable_logits"], axis=0)

        # Verify prediction ordering matches concatenated labels
        assert len(raw_preds) == len(all_y) and len(stb_preds) == len(all_y)

        raw_pooled_acc = verify_pooled_fold_consistency(
            st["raw_fold_accs"], fold_weights, raw_preds, all_y, f"{cname}_raw"
        )
        stb_pooled_acc = verify_pooled_fold_consistency(
            st["stable_fold_accs"], fold_weights, stb_preds, all_y, f"{cname}_stable"
        )

        k_cands = raw_logits.shape[1]
        row = {
            "condition": cname,
            "n_windows": int(len(all_y)),
            "raw_head_pooled_acc": raw_pooled_acc,
            "raw_head_weighted_fold_acc": float(np.average(st["raw_fold_accs"], weights=fold_weights)),
            "raw_head_logit_rms": float(np.sqrt(np.mean(raw_logits ** 2))),
            "stable_pearson_pooled_acc": stb_pooled_acc,
            "stable_pearson_weighted_fold_acc": float(np.average(st["stable_fold_accs"], weights=fold_weights)),
            "stable_pearson_logit_rms": float(np.sqrt(np.mean(stb_logits ** 2))),
            "raw_pred_slot_0": float(np.mean(raw_preds == 0)),
            "raw_pred_slot_1": float(np.mean(raw_preds == 1)),
            "raw_pred_slot_2": float(np.mean(raw_preds == 2)),
            "raw_pred_slot_3": float(np.mean(raw_preds == 3)),
            "stable_pred_slot_0": float(np.mean(stb_preds == 0)),
            "stable_pred_slot_1": float(np.mean(stb_preds == 1)),
            "stable_pred_slot_2": float(np.mean(stb_preds == 2)),
            "stable_pred_slot_3": float(np.mean(stb_preds == 3)),
        }
        pooled_rows.append(row)
        pooled_summary_map[cname] = {**row, "stable_preds": stb_preds, "raw_preds": raw_preds}
        cm_rows.extend(compute_confusion_matrix_rows(all_y, stb_preds, f"{cname}_stable", "pooled", n_classes=k_cands))
        cm_rows.extend(compute_confusion_matrix_rows(all_y, raw_preds, f"{cname}_raw", "pooled", n_classes=k_cands))

    # Exploratory paired real-vs-zero comparison (content-group bootstrap, shared listeners noted)
    real_crop_corr = (pooled_summary_map["real_eeg_cropped"]["stable_preds"] == all_y).astype(np.float64)
    zero_crop_corr = (pooled_summary_map["zero_eeg_cropped"]["stable_preds"] == all_y).astype(np.float64)
    shuf_crop_corr = (pooled_summary_map["shuffled_eeg_cropped"]["stable_preds"] == all_y).astype(np.float64)
    paired_real_vs_zero = paired_delta_group_bootstrap(real_crop_corr, zero_crop_corr, all_g, n_boot=args.n_boot, seed=args.seed)
    paired_real_vs_shuf = paired_delta_group_bootstrap(real_crop_corr, shuf_crop_corr, all_g, n_boot=args.n_boot, seed=args.seed + 11)

    # Subject-level metrics across the 16 listeners
    subject_rows: list[dict[str, Any]] = []
    for sid in sorted(np.unique(all_s).tolist()):
        mask = all_s == sid
        n_sw = int(np.sum(mask))
        r_uncrop = float(np.mean(pooled_summary_map["real_eeg_uncropped"]["stable_preds"][mask] == all_y[mask]))
        r_crop = float(np.mean(pooled_summary_map["real_eeg_cropped"]["stable_preds"][mask] == all_y[mask]))
        z_crop_stb = float(np.mean(pooled_summary_map["zero_eeg_cropped"]["stable_preds"][mask] == all_y[mask]))
        z_crop_raw = float(np.mean(pooled_summary_map["zero_eeg_cropped"]["raw_preds"][mask] == all_y[mask]))
        sh_crop = float(np.mean(pooled_summary_map["shuffled_eeg_cropped"]["stable_preds"][mask] == all_y[mask]))
        subject_rows.append({
            "subject": int(sid),
            "n_windows": n_sw,
            "real_uncropped_acc": r_uncrop,
            "real_cropped_acc": r_crop,
            "zero_cropped_stable_acc": z_crop_stb,
            "zero_cropped_raw_acc": z_crop_raw,
            "shuffled_cropped_acc": sh_crop,
            "delta_real_vs_zero_cropped": r_crop - z_crop_stb,
            "delta_real_vs_shuffled_cropped": r_crop - sh_crop,
        })

    _write_csv(run_dir / "conf004_fold_metrics.csv", fold_rows)
    _write_csv(run_dir / "conf004_pooled_metrics.csv", pooled_rows)
    _write_csv(run_dir / "conf004_per_window_predictions.csv", win_pred_rows)
    _write_csv(run_dir / "conf004_confusion_matrices.csv", cm_rows)
    _write_csv(run_dir / "conf004_subject_metrics.csv", subject_rows)

    meta_out = {
        "run_id": run_id,
        "experiment": "CONF-004",
        "montage": args.montage,
        "ref_mode": args.ref_mode,
        "split_mode": args.split_mode,
        "window_sec": args.window_sec,
        "hop_sec": args.hop_sec,
        "seed": args.seed,
        "n_boot": args.n_boot,
        "base_dir": str(base_dir),
        "checkpoint_sha256": ckpt_hashes,
        "receptive_field": receptive_field_val,
        "boundary_width": bw_val,
        "orig_seq_len": orig_len_val,
        "cropped_seq_len": cropped_len_val,
        "zero_eeg_center_max_temporal_std": zero_center_max_std,
        "frozen_param_max_abs_drift": max_param_drift,
        "audio_invariance_max_abs_diff": max_audio_inv_diff,
        "spk_of_slot_invariance_max_abs_diff": max_spk_inv_diff,
        "hf_revision_pinned": PINNED_REVISION,
        "audio_only_probe": probe,
        "elapsed_sec": round(time.time() - t_start, 2),
        "env": collect_environment_metadata(str(REPO_ROOT)),
    }
    (run_dir / "conf004_experiment_metadata.json").write_text(json.dumps(meta_out, indent=2), encoding="utf-8")

    n_subj_beat_zero = sum(1 for sr in subject_rows if sr["delta_real_vs_zero_cropped"] > 0.0)
    report_lines = [
        "# CONF-004: Boundary-Free Centre-Cropped Coupling Validation Report",
        "",
        "## 1. Resolution of CONF-003 `28.43%` vs `24.51%` Discrepancy",
        "- **Root cause identified in CONF-003 (`760440d`..`99e5326`):** `score_coupling_condition()` checked `(brain_enc - brain_enc[:, :1, :]).abs().max() == 0.0`, which evaluated `True` for `zero_center_only_cropped` and triggered deterministic tie-breaking (`0.2451` per-fold mean). However, `pooled_cond_summary` only checked `cname.endswith('_constant_eeg')` and otherwise relied on a `<= 1e-4` logit threshold; because `CouplingHead.corr` in `float32` (`eps=1e-6`) amplifies 1-ULP centering noise on near-constant tensors to `logit RMS = 1.4e-3 > 1e-4`, pooled aggregation ran `argmax` on `float32` ULP noise (`0.2843`).",
        "- **Fix implemented:** Pooled accuracy is now computed directly by concatenating per-fold predictions (`preds`) with an explicit consistency assertion (`|pooled_acc - sample_weighted_fold_acc| <= 1e-12`). Both raw `CouplingHead` logits and numerically stable `float64` Pearson correlation (`stable_pearson_corr`, exact `0.0` on constant tensors) are reported side-by-side.",
        "",
        "## 2. Pooled Coupling Results (Frozen Ref-B, All Evaluated Folds)",
        f"- Encoder receptive field: `{receptive_field_val}` (`bw = {bw_val}`), uncropped `T = {orig_len_val}`, centre-cropped `T = {cropped_len_val}`.",
        f"- Central `zero_eeg` max temporal std: `{zero_center_max_std:.3e}`; frozen parameter drift: `{max_param_drift:.2e}`.",
        "",
        "| Condition | Raw `CouplingHead` Acc | Raw Logit RMS | Stable Pearson Acc | Stable Logit RMS |",
        "|---|---:|---:|---:|---:|",
    ]
    for r in pooled_rows:
        report_lines.append(
            f"| `{r['condition']}` | `{r['raw_head_pooled_acc']:.4f}` | `{r['raw_head_logit_rms']:.4f}` | "
            f"`{r['stable_pearson_pooled_acc']:.4f}` | `{r['stable_pearson_logit_rms']:.4f}` |"
        )

    report_lines += [
        "",
        "## 3. Exploratory Paired Comparisons (Content-Group Bootstrap, Shared Listeners)",
        f"- `real_eeg_cropped` vs `zero_eeg_cropped`: delta = `{paired_real_vs_zero['delta']:+.4f}` (95% exploratory CI `[{paired_real_vs_zero['ci_low']:+.4f}, {paired_real_vs_zero['ci_high']:+.4f}]`, `n_groups = {paired_real_vs_zero['n_groups']}`).",
        f"- `real_eeg_cropped` vs `shuffled_eeg_cropped`: delta = `{paired_real_vs_shuf['delta']:+.4f}` (95% exploratory CI `[{paired_real_vs_shuf['ci_low']:+.4f}, {paired_real_vs_shuf['ci_high']:+.4f}]`).",
        f"- Subject-level consistency: `{n_subj_beat_zero}/{len(subject_rows)}` listeners had `real_cropped_acc > zero_cropped_stable_acc` (note: all 16 listeners are shared across the 5 within-subject folds).",
        "",
        "## 4. Methodological Boundaries & Caveats",
        "- Original `48.98%` coupling (`48.80%` fused) `Ref-B` accuracy is inflated by the boundary-padding artifact and is not valid EEG-only decoding accuracy.",
        "- Centre-cropped frozen `Ref-B` accuracy (`real_eeg_cropped`) is a diagnostic baseline on weights trained with boundary coupling; it is not the final validated `Ref-C` accuracy.",
        "- `GroupNorm` in `DilatedEncoder` still aggregates statistics across the full uncropped temporal dimension (`T=640`); per-time-step normalization is deferred to the separate `Ref-C` architectural ablation.",
    ]
    (run_dir / "CONF_004_BOUNDARY_FREE_COUPLING_REPORT.md").write_text("\n".join(report_lines), encoding="utf-8")

    logger.info("DONE CONF-004 | out=%s", run_dir)
    return {
        "run_dir": str(run_dir),
        "metadata": meta_out,
        "pooled_metrics": pooled_rows,
        "paired_real_vs_zero": paired_real_vs_zero,
        "paired_real_vs_shuf": paired_real_vs_shuf,
        "subject_metrics": subject_rows,
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="CONF-004: Validate boundary-free centre-cropped coupling on frozen Ref-B"
    )
    p.add_argument("--base-dir", required=True, help="Directory with frozen Ref-B fold_XX.pt checkpoints")
    p.add_argument("--montage", default="temporal_6ch_fc_cp")
    p.add_argument("--ref-mode", default="good_subset_car")
    p.add_argument("--split-mode", default="within", choices=["within"])
    p.add_argument("--window-sec", type=float, default=10.0)
    p.add_argument("--hop-sec", type=float, default=5.0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--n-boot", type=int, default=500)
    p.add_argument("--folds", type=int, nargs="+", default=None)
    p.add_argument("--cache-dir", default=None)
    p.add_argument("--out-dir", default=None)
    p.add_argument("--cpu", action="store_true")
    return p.parse_args(argv)


if __name__ == "__main__":
    run_conf_004(parse_args())
