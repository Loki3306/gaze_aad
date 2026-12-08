"""CONF-002: EEG-Only Zero-Input and Confidence Forensic Investigation.

Diagnoses the 44.60% zero-EEG accuracy and confidence non-separation on frozen
Ref-B checkpoints without training or modifying any model weights.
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

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data.hf_streaming import PINNED_REVISION, get_default_cache_dir
from src.data.maestro_builder import build_eeg_subset_dataset
from src.evaluation.confidence_aware import (
    calibrate_confidence_threshold,
    score_margin,
    score_msp,
    score_neg_entropy,
)
from src.evaluation.confidence_forensics import (
    compute_binary_auroc,
    compute_correct_vs_incorrect_auroc,
    compute_embedding_boundary_stats,
    compute_pathway_metrics,
    evaluate_fold_threshold_acceptance,
    paired_auroc_group_bootstrap,
)
from src.evaluation.temporal_artifact_analysis import verify_intervention_invariance
from src.models.e7_e8_residual_model import extract_e0_state_dict
from src.models.wave1_aad import Wave1AADModel
from src.preprocessing.audio_preprocessing import audio_only_probe, make_candidate_bank
from src.preprocessing.montage import resolve_montage_channels
from src.preprocessing.windowing import (
    carve_inner_val_content,
    content_per_window,
    get_official_split_windows,
    subject_per_window,
)
from src.splits.official_split_loader import load_within_splits
from src.utils.logging import get_logger
from src.utils.reproducibility import collect_environment_metadata, set_seed

logger = get_logger("conf_002")

INTERVENTIONS = ("real_eeg", "zero_eeg", "shuffled_eeg", "mismatched_audio")
CONF_METHODS = {
    "msp": score_msp,
    "margin": score_margin,
    "neg_entropy": score_neg_entropy,
}


def _load_h16():
    p = REPO_ROOT / "scripts" / "16_run_wave1_experiments.py"
    spec = importlib.util.spec_from_file_location("wave1_experiments_16_f", p)
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(mod)
    return mod


@torch.no_grad()
def _evaluate_paired_interventions(
    model: Wave1AADModel,
    sp_gpu: Any,
    seed: int = 42,
    batch_size: int = 256,
    input_hook: Any | None = None,
) -> dict[str, Any]:
    """Run real, zero, shuffled, mismatched-audio, and explicit brain_enc=0 on identical windows."""
    model.eval()
    rng = np.random.default_rng(seed)
    n_tot = sp_gpu.N
    perm_win = torch.from_numpy(rng.permutation(n_tot)).to(sp_gpu.device)
    shuf_eeg_full = sp_gpu.eeg[perm_win]
    roll_shift = max(1, n_tot // 3)
    roll_idx = torch.roll(torch.arange(n_tot, device=sp_gpu.device), shifts=roll_shift)

    store: dict[str, dict[str, list[np.ndarray]]] = {
        k: {"couple": [], "spatial_slot": [], "fused": [], "brain_enc": []}
        for k in (*INTERVENTIONS, "zero_brain_emb")
    }
    labels_all, perms_all = [], []
    audio_max_diff = 0.0
    perm_max_diff = 0.0
    mismatch_audio_max_diff = 0.0

    offset = 0
    for eeg, _, _, _, audio, label, spk_of_slot, _, _ in sp_gpu.iter_eval_batches(batch_size):
        bsz = label.numel()
        sl = slice(offset, offset + bsz)
        offset += bsz

        # Immutable cloned references for non-tautological invariance checks
        ref_audio_stack = torch.stack([a.detach().clone() for a in audio], dim=1)
        ref_spk_of_slot = spk_of_slot.detach().clone()

        eeg_zero = torch.zeros_like(eeg)
        eeg_shuf = shuf_eeg_full[sl]
        aud_mis = [sp_gpu.eval_cands[roll_idx[sl], k].clone() for k in range(sp_gpu.K)]

        cond_audio_map: dict[str, list[torch.Tensor]] = {
            "real_eeg": [a.clone() for a in audio],
            "zero_eeg": [a.clone() for a in audio],
            "shuffled_eeg": [a.clone() for a in audio],
            "mismatched_audio": aud_mis,
            "zero_brain_emb": [a.clone() for a in audio],
        }
        cond_spk_map: dict[str, torch.Tensor] = {
            cname: spk_of_slot.clone() for cname in (*INTERVENTIONS, "zero_brain_emb")
        }
        if input_hook is not None:
            input_hook(cond_audio_map, cond_spk_map)

        inv_pre = verify_intervention_invariance(
            ref_audio_stack,
            ref_spk_of_slot,
            cond_audio_map,
            cond_spk_map,
            expect_mismatch_audio=("mismatched_audio",),
        )

        cond_inputs = {
            "real_eeg": (eeg, cond_audio_map["real_eeg"], cond_spk_map["real_eeg"], None),
            "zero_eeg": (eeg_zero, cond_audio_map["zero_eeg"], cond_spk_map["zero_eeg"], None),
            "shuffled_eeg": (eeg_shuf, cond_audio_map["shuffled_eeg"], cond_spk_map["shuffled_eeg"], None),
            "mismatched_audio": (eeg, cond_audio_map["mismatched_audio"], cond_spk_map["mismatched_audio"], None),
        }
        for cname, (eeg_in, aud_in, spk_in, b_ov) in cond_inputs.items():
            out = model(eeg=eeg_in, audio=aud_in, spk_of_slot=spk_in, brain_override=b_ov)
            sp = out["spk_logits"]["eeg"]
            slot_sp = torch.gather(sp, 1, spk_in)
            store[cname]["couple"].append(out["couple_logits"].cpu().numpy())
            store[cname]["spatial_slot"].append(slot_sp.cpu().numpy())
            store[cname]["fused"].append(out["logits"].cpu().numpy())
            store[cname]["brain_enc"].append(out["brain_enc"].cpu().numpy())

        # Explicit brain_override = torch.zeros_like(brain_enc)
        real_b = model.encode({"eeg": eeg})["eeg"]
        zero_b = torch.zeros_like(real_b)
        spk_zb = cond_spk_map["zero_brain_emb"]
        out_zb = model(eeg=eeg, audio=cond_audio_map["zero_brain_emb"], spk_of_slot=spk_zb, brain_override=zero_b)
        sp_zb = out_zb["spk_logits"]["eeg"]
        slot_sp_zb = torch.gather(sp_zb, 1, spk_zb)
        store["zero_brain_emb"]["couple"].append(out_zb["couple_logits"].cpu().numpy())
        store["zero_brain_emb"]["spatial_slot"].append(slot_sp_zb.cpu().numpy())
        store["zero_brain_emb"]["fused"].append(out_zb["logits"].cpu().numpy())
        store["zero_brain_emb"]["brain_enc"].append(zero_b.cpu().numpy())

        inv_post = verify_intervention_invariance(
            ref_audio_stack,
            ref_spk_of_slot,
            cond_audio_map,
            cond_spk_map,
            expect_mismatch_audio=("mismatched_audio",),
        )
        audio_max_diff = max(audio_max_diff, inv_pre["audio_max_abs_diff"], inv_post["audio_max_abs_diff"])
        perm_max_diff = max(perm_max_diff, inv_pre["spk_of_slot_max_abs_diff"], inv_post["spk_of_slot_max_abs_diff"])
        mismatch_audio_max_diff = max(
            mismatch_audio_max_diff,
            inv_pre["mismatched_audio_max_abs_diff"],
            inv_post["mismatched_audio_max_abs_diff"],
        )

        labels_all.append(label.cpu().numpy())
        perms_all.append(ref_spk_of_slot.cpu().numpy())

    result: dict[str, Any] = {
        "labels": np.concatenate(labels_all, axis=0),
        "spk_of_slot": np.concatenate(perms_all, axis=0),
        "audio_max_abs_diff": audio_max_diff,
        "spk_of_slot_max_abs_diff": perm_max_diff,
        "mismatched_audio_max_abs_diff": mismatch_audio_max_diff,
        "mismatch_roll_shift": int(roll_shift),
    }
    for k, d in store.items():
        result[k] = {sub_k: np.concatenate(v, axis=0) for sub_k, v in d.items()}
    return result


def _generate_forensic_figures(
    run_dir: Path,
    pathway_summary: dict[str, dict[str, float]],
    real_profile: np.ndarray,
    zero_profile: np.ndarray,
    receptive_field: int,
    pooled_scores: dict[str, dict[str, np.ndarray]],
    roc_curves: dict[str, dict[str, Any]],
    fold_accept_rows: list[dict[str, Any]],
) -> None:
    """Save the 5 required CONF-002 PNG figures."""
    # 1. pathway_accuracy_by_intervention.png
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    conds = list(INTERVENTIONS)
    x = np.arange(len(conds))
    ax.bar(x - 0.25, [pathway_summary[c]["coupling_only_acc"] for c in conds], width=0.25, label="Coupling-only")
    ax.bar(x, [pathway_summary[c]["spatial_only_acc"] for c in conds], width=0.25, label="Spatial-only")
    ax.bar(x + 0.25, [pathway_summary[c]["fused_acc"] for c in conds], width=0.25, label="Fused")
    ax.axhline(0.25, color="gray", ls="--", lw=1, label="Chance (0.25)")
    ax.set_xticks(x)
    ax.set_xticklabels(conds, fontsize=9)
    ax.set_ylabel("4-Class Accuracy")
    ax.set_title("CONF-002: Pathway Accuracy by Intervention")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig(run_dir / "pathway_accuracy_by_intervention.png", dpi=150)
    plt.close(fig)

    # 2. zero_input_embedding_profile.png
    fig, ax = plt.subplots(figsize=(8, 4))
    t_ax = np.arange(len(real_profile))
    ax.plot(t_ax, real_profile, label="Real EEG brain_enc RMS", lw=1.2)
    ax.plot(t_ax, zero_profile, label="Zero EEG brain_enc RMS", lw=1.4)
    bw = max(1, (receptive_field - 1) // 2)
    ax.axvspan(0, bw, color="orange", alpha=0.15, label=f"Boundary (bw={bw}, RF={receptive_field})")
    ax.axvspan(max(0, len(t_ax) - bw), len(t_ax) - 1, color="orange", alpha=0.15)
    ax.set_xlabel("Time Step (64 Hz)")
    ax.set_ylabel("RMS Across Windows & Channels")
    ax.set_title("CONF-002: Temporal Profile of Real vs Zero-EEG Embeddings")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(run_dir / "zero_input_embedding_profile.png", dpi=150)
    plt.close(fig)

    # 3. confidence_distribution_comparison.png
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for cond in INTERVENTIONS:
        ax.hist(pooled_scores[cond]["msp"], bins=25, density=True, alpha=0.45, label=cond)
    ax.set_xlabel("Fused MSP Confidence")
    ax.set_ylabel("Density")
    ax.set_title("CONF-002: Paired MSP Distributions Across Interventions")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(run_dir / "confidence_distribution_comparison.png", dpi=150)
    plt.close(fig)

    # 4. real_vs_corrupted_roc.png
    fig, ax = plt.subplots(figsize=(5.5, 5))
    ax.plot([0, 1], [0, 1], "k--", lw=1)
    for k_roc, info in roc_curves.items():
        if len(info["fpr"]) > 0:
            ax.plot(info["fpr"], info["tpr"], label=f"{k_roc} (AUROC={info['auroc']:.3f})")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("CONF-002: Real vs Corrupted EEG ROC (MSP)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(run_dir / "real_vs_corrupted_roc.png", dpi=150)
    plt.close(fig)

    # 5. fold_threshold_acceptance.png
    msp_rows = [r for r in fold_accept_rows if r["method"] == "msp"]
    if msp_rows:
        fig, ax = plt.subplots(figsize=(7.5, 4.5))
        fx = np.arange(len(msp_rows))
        ax.bar(fx - 0.3, [r["real_acceptance"] for r in msp_rows], width=0.2, label="Real EEG")
        ax.bar(fx - 0.1, [r["zero_acceptance"] for r in msp_rows], width=0.2, label="Zero EEG")
        ax.bar(fx + 0.1, [r["shuffled_acceptance"] for r in msp_rows], width=0.2, label="Shuffled EEG")
        ax.bar(fx + 0.3, [r["mismatched_audio_acceptance"] for r in msp_rows], width=0.2, label="Mismatched Audio")
        ax.set_xticks(fx)
        ax.set_xticklabels([f"F{r['fold']:02d}" for r in msp_rows])
        ax.set_ylabel("Acceptance Rate (Fold-Specific Tau@80)")
        ax.set_title("CONF-002: Fold-Specific Threshold Acceptance")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3, axis="y")
        fig.tight_layout()
        fig.savefig(run_dir / "fold_threshold_acceptance.png", dpi=150)
        plt.close(fig)


def run_conf_002(args: argparse.Namespace) -> dict[str, Any]:
    t_start = time.time()
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    cdir = get_default_cache_dir(args.cache_dir)
    h16 = _load_h16()
    selected_channels = resolve_montage_channels(args.montage)
    base_dir = Path(args.base_dir)

    conf001_thresholds = None
    if args.conf001_dir is not None:
        tp = Path(args.conf001_dir) / "method_thresholds.json"
        if tp.exists():
            conf001_thresholds = json.loads(tp.read_text(encoding="utf-8"))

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
        f"conf002_forensic_{args.montage}_{args.ref_mode}_"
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

    pathway_rows: list[dict[str, Any]] = []
    boundary_rows: list[dict[str, Any]] = []
    paired_win_rows: list[dict[str, Any]] = []
    accept_rows: list[dict[str, Any]] = []
    auroc_rows: list[dict[str, Any]] = []
    boot_rows: list[dict[str, Any]] = []
    dist_rows: list[dict[str, Any]] = []

    pooled_conds: dict[str, dict[str, list[np.ndarray]]] = {
        k: {"couple": [], "spatial_slot": [], "fused": [], "brain_enc": []}
        for k in (*INTERVENTIONS, "zero_brain_emb")
    }
    pooled_labels: list[np.ndarray] = []
    pooled_groups: list[np.ndarray] = []
    receptive_field_val = 0

    for fold_info in folds:
        fold_num = int(fold_info["fold"])
        tr_idx, te_idx = get_official_split_windows(data, fold_info)
        _, val_idx = carve_inner_val_content(data, tr_idx, val_frac=0.2, seed=args.seed + fold_num)

        ckpt_path = base_dir / f"fold_{fold_num:02d}.pt"
        if not ckpt_path.exists():
            raise FileNotFoundError(f"Missing Ref-B checkpoint: {ckpt_path}")
        model = Wave1AADModel(n_eeg_ch=len(selected_channels)).to(device)
        model.e0_base.load_state_dict(
            extract_e0_state_dict(torch.load(ckpt_path, map_location=device)),
            strict=True,
        )
        receptive_field_val = int(model.e0_base.encoders["eeg"].receptive_field)

        val_gpu = h16.MultiViewGPUSplitTensors(data, bank, val_idx, device, train=False)
        te_gpu = h16.MultiViewGPUSplitTensors(data, bank, te_idx, device, train=False)

        # Derive or load exact fold-specific thresholds (never averaged across folds)
        if conf001_thresholds and f"fold_{fold_num:02d}" in conf001_thresholds:
            ft = conf001_thresholds[f"fold_{fold_num:02d}"]
            fold_taus = {m: float(ft[m]["0.80"]) for m in CONF_METHODS}
        else:
            val_res = _evaluate_paired_interventions(model, val_gpu, seed=args.seed + fold_num)
            val_fused = val_res["real_eeg"]["fused"]
            fold_taus = {
                m: calibrate_confidence_threshold(fn(val_fused), 0.80)
                for m, fn in CONF_METHODS.items()
            }

        te_res = _evaluate_paired_interventions(model, te_gpu, seed=args.seed + fold_num)
        y_te = te_res["labels"]
        g_te = win_content[te_idx]
        s_te = win_subjects[te_idx]
        assert te_res["audio_max_abs_diff"] == 0.0
        assert te_res["spk_of_slot_max_abs_diff"] == 0.0

        # Phase 1: Pathway metrics
        for cond in (*INTERVENTIONS, "zero_brain_emb"):
            pm = compute_pathway_metrics(
                te_res[cond]["couple"],
                te_res[cond]["spatial_slot"],
                te_res[cond]["fused"],
                y_te,
                atol=1e-6,
            )
            pathway_rows.append({
                "fold": fold_num,
                "intervention": cond,
                "coupling_only_acc": pm["coupling_only_acc"],
                "spatial_only_acc": pm["spatial_only_acc"],
                "fused_acc": pm["fused_acc"],
                "fused_identity_max_diff": pm["fused_identity_max_diff"],
            })
            for sk in ("couple", "spatial_slot", "fused", "brain_enc"):
                pooled_conds[cond][sk].append(te_res[cond][sk])

        # Phase 2: Boundary stats
        for cond in ("real_eeg", "zero_eeg", "shuffled_eeg"):
            bs = compute_embedding_boundary_stats(te_res[cond]["brain_enc"], receptive_field_val)
            boundary_rows.append({
                "fold": fold_num,
                "intervention": cond,
                **{k: v for k, v in bs.items() if k != "temporal_rms_profile"},
            })

        # Phase 3 & 4: Fold-specific AUROC and threshold acceptance
        for m_name, m_fn in CONF_METHODS.items():
            s_real = m_fn(te_res["real_eeg"]["fused"])
            s_zero = m_fn(te_res["zero_eeg"]["fused"])
            s_shuf = m_fn(te_res["shuffled_eeg"]["fused"])
            s_mis = m_fn(te_res["mismatched_audio"]["fused"])

            acc_tbl = evaluate_fold_threshold_acceptance(s_real, s_zero, s_shuf, s_mis, fold_taus[m_name])
            accept_rows.append({"fold": fold_num, "method": m_name, **acc_tbl})

            real_preds = np.argmax(te_res["real_eeg"]["fused"], axis=-1)
            auroc_corr_err = compute_correct_vs_incorrect_auroc(s_real, real_preds, y_te)
            for cname, s_neg in [("zero_eeg", s_zero), ("shuffled_eeg", s_shuf), ("mismatched_audio", s_mis)]:
                au = compute_binary_auroc(s_real, s_neg)["auroc"]
                auroc_rows.append({
                    "fold": fold_num,
                    "method": m_name,
                    "comparison": f"real_vs_{cname}",
                    "auroc": au,
                    "real_correct_vs_incorrect_auroc": auroc_corr_err,
                })

        # Window predictions sample
        msp_r = score_msp(te_res["real_eeg"]["fused"])
        msp_z = score_msp(te_res["zero_eeg"]["fused"])
        msp_s = score_msp(te_res["shuffled_eeg"]["fused"])
        msp_m = score_msp(te_res["mismatched_audio"]["fused"])
        for wi in range(len(y_te)):
            paired_win_rows.append({
                "fold": fold_num,
                "window_idx": int(te_idx[wi]),
                "subject": int(s_te[wi]),
                "content_tid": str(g_te[wi]),
                "label": int(y_te[wi]),
                "pred_real": int(np.argmax(te_res["real_eeg"]["fused"][wi])),
                "pred_zero": int(np.argmax(te_res["zero_eeg"]["fused"][wi])),
                "msp_real": float(msp_r[wi]),
                "msp_zero": float(msp_z[wi]),
                "msp_shuffled": float(msp_s[wi]),
                "msp_mismatched": float(msp_m[wi]),
            })

        pooled_labels.append(y_te)
        pooled_groups.append(g_te)
        logger.info(
            "Fold %02d | zero_coupled=%.4f zero_spatial=%.4f zero_fused=%.4f | real_fused=%.4f",
            fold_num,
            [r["coupling_only_acc"] for r in pathway_rows if r["fold"] == fold_num and r["intervention"] == "zero_eeg"][0],
            [r["spatial_only_acc"] for r in pathway_rows if r["fold"] == fold_num and r["intervention"] == "zero_eeg"][0],
            [r["fused_acc"] for r in pathway_rows if r["fold"] == fold_num and r["intervention"] == "zero_eeg"][0],
            [r["fused_acc"] for r in pathway_rows if r["fold"] == fold_num and r["intervention"] == "real_eeg"][0],
        )

    all_y = np.concatenate(pooled_labels, axis=0)
    all_g = np.concatenate(pooled_groups, axis=0)

    # Pooled pathway table (exploratory)
    pathway_summary: dict[str, dict[str, float]] = {}
    for cond in (*INTERVENTIONS, "zero_brain_emb"):
        pm = compute_pathway_metrics(
            np.concatenate(pooled_conds[cond]["couple"], axis=0),
            np.concatenate(pooled_conds[cond]["spatial_slot"], axis=0),
            np.concatenate(pooled_conds[cond]["fused"], axis=0),
            all_y,
            atol=1e-6,
        )
        pathway_summary[cond] = pm

    # Pooled boundary profiles
    real_bs = compute_embedding_boundary_stats(np.concatenate(pooled_conds["real_eeg"]["brain_enc"], axis=0), receptive_field_val)
    zero_bs = compute_embedding_boundary_stats(np.concatenate(pooled_conds["zero_eeg"]["brain_enc"], axis=0), receptive_field_val)

    # Pooled confidence distributions + AUROC + content-group bootstrap
    pooled_scores: dict[str, dict[str, np.ndarray]] = {c: {} for c in INTERVENTIONS}
    for cond in INTERVENTIONS:
        lg = np.concatenate(pooled_conds[cond]["fused"], axis=0)
        for m_name, m_fn in CONF_METHODS.items():
            sc = m_fn(lg)
            pooled_scores[cond][m_name] = sc
            dist_rows.append({
                "intervention": cond,
                "method": m_name,
                "mean": float(np.mean(sc)),
                "std": float(np.std(sc)),
                "p10": float(np.percentile(sc, 10)),
                "p50": float(np.percentile(sc, 50)),
                "p90": float(np.percentile(sc, 90)),
            })

    roc_curves: dict[str, dict[str, Any]] = {}
    for m_name in CONF_METHODS:
        sr = pooled_scores["real_eeg"][m_name]
        for cname in ("zero_eeg", "shuffled_eeg", "mismatched_audio"):
            sn = pooled_scores[cname][m_name]
            roc = compute_binary_auroc(sr, sn)
            boot = paired_auroc_group_bootstrap(sr, sn, all_g, n_boot=args.n_boot, seed=args.seed)
            boot_rows.append({"method": m_name, "comparison": f"real_vs_{cname}", **boot})
            if m_name == "msp":
                roc_curves[f"real_vs_{cname}"] = roc

    # Write all 10 required outputs
    for fname, rows in [
        ("fold_pathway_metrics.csv", pathway_rows),
        ("paired_window_predictions.csv", paired_win_rows),
        ("embedding_boundary_metrics.csv", boundary_rows),
        ("confidence_distributions.csv", dist_rows),
        ("real_vs_corrupted_auroc.csv", auroc_rows),
        ("fold_threshold_acceptance.csv", accept_rows),
        ("group_bootstrap_intervals.csv", boot_rows),
    ]:
        if rows:
            with open(run_dir / fname, "w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
                w.writeheader()
                w.writerows(rows)

    meta_out = {
        "run_id": run_id,
        "montage": args.montage,
        "ref_mode": args.ref_mode,
        "split_mode": args.split_mode,
        "window_sec": args.window_sec,
        "hop_sec": args.hop_sec,
        "seed": args.seed,
        "base_dir": str(base_dir),
        "receptive_field": receptive_field_val,
        "hf_revision_pinned": PINNED_REVISION,
        "audio_only_probe": probe,
        "elapsed_sec": round(time.time() - t_start, 2),
        "env": collect_environment_metadata(str(REPO_ROOT)),
    }
    (run_dir / "experiment_metadata.json").write_text(json.dumps(meta_out, indent=2), encoding="utf-8")

    summary = {
        "metadata": meta_out,
        "pooled_pathway_summary_exploratory": pathway_summary,
        "boundary_summary": {
            "real_eeg": {k: v for k, v in real_bs.items() if k != "temporal_rms_profile"},
            "zero_eeg": {k: v for k, v in zero_bs.items() if k != "temporal_rms_profile"},
        },
        "group_bootstrap_aurocs": boot_rows,
        "fold_pathway_metrics": pathway_rows,
        "fold_threshold_acceptance": accept_rows,
    }
    (run_dir / "forensic_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    _generate_forensic_figures(
        run_dir,
        pathway_summary,
        real_bs["temporal_rms_profile"],
        zero_bs["temporal_rms_profile"],
        receptive_field_val,
        pooled_scores,
        roc_curves,
        accept_rows,
    )

    md = [
        "# CONF-002: EEG Zero-Input and Confidence Forensic Report",
        "",
        "## Observed Pathway Measurements (Exploratory Pooled Across 5 Within-Subject Folds)",
        "| Intervention | Coupling-only Acc | Spatial-only Acc | Fused Acc |",
        "|---|---|---|---|",
    ]
    for cond in (*INTERVENTIONS, "zero_brain_emb"):
        pm = pathway_summary[cond]
        md.append(f"| `{cond}` | {pm['coupling_only_acc']:.4f} | {pm['spatial_only_acc']:.4f} | {pm['fused_acc']:.4f} |")
    md += [
        "",
        "## Temporal Boundary-Transient Measurements",
        f"- Verified encoder receptive field: `{receptive_field_val}` (boundary width `{zero_bs['boundary_width']}`).",
        f"- Zero-EEG embedding overall RMS=`{zero_bs['overall_rms']:.4f}`, center RMS=`{zero_bs['center_rms']:.4f}`, boundary/center ratio=`{zero_bs['boundary_to_center_rms_ratio']:.4f}`.",
        "",
        "## Real-vs-Corrupted AUROC (Group Bootstrap 95% CI)",
    ]
    for br in boot_rows:
        md.append(f"- `{br['method']}` `{br['comparison']}`: AUROC=`{br['auroc']:.4f}` [{br['ci_low']:.4f}, {br['ci_high']:.4f}]")
    md += [
        "",
        "## Methodological Boundaries",
        "- Observed measurements reflect the frozen `Ref-B` checkpoints on within-subject folds (shared listeners across folds).",
        "- Do not attribute causality to boundary transients or audio coupling beyond what the branch ablations directly establish.",
    ]
    (run_dir / "CONF_002_FORENSIC_REPORT.md").write_text("\n".join(md), encoding="utf-8")

    logger.info("DONE CONF-002 | out=%s", run_dir)
    return summary


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="CONF-002: EEG-only zero-input and confidence forensic investigation")
    p.add_argument("--base-dir", required=True, help="Directory with Ref-B fold_XX.pt checkpoints")
    p.add_argument("--conf001-dir", default=None, help="Optional CONF-001 output dir for method_thresholds.json")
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
    run_conf_002(parse_args())
