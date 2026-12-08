"""CONF-001: EEG-Only Confidence-Aware AAD and Comparative Study.

Supports two mandatory protocols:
  - Protocol A (--protocol exploratory): Evaluates frozen Ref-B checkpoints with
    inner-val tuning/calibration (`formal_conformal_guarantee = false`).
  - Protocol B (--protocol independent): Retrains Ref-B on 56 content groups,
    selects model/hyperparams on 8 groups, and calibrates grouped conformal
    thresholds on 16 strictly independent content groups (`formal_conformal_guarantee = true`).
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
    apply_temperature,
    calibrate_confidence_threshold,
    calibrate_grouped_conformal,
    compute_calibration_metrics,
    compute_risk_coverage_curve,
    compute_selective_metrics,
    coverage_at_target_risk,
    evaluate_conformal_sets,
    fit_temperature,
    full_coverage_summary,
    group_bootstrap_ci,
    nonconformity_aps,
    nonconformity_raps,
    nonconformity_thr,
    paired_group_bootstrap,
    predict_sets_raps,
    predict_sets_thr,
    score_margin,
    score_maxlogit_pnorm,
    score_msp,
    score_neg_entropy,
    softmax_stable,
)
from src.evaluation.maestro_evaluator import Evaluator
from src.models.e7_e8_residual_model import extract_e0_state_dict
from src.models.wave1_aad import Wave1AADModel
from src.preprocessing.audio_preprocessing import audio_only_probe, make_candidate_bank
from src.preprocessing.montage import resolve_montage_channels
from src.preprocessing.windowing import (
    SubjectBatchSampler,
    carve_inner_val_content,
    content_per_window,
    get_official_split_windows,
    subject_per_window,
)
from src.splits.official_split_loader import load_within_splits
from src.training.wave1_losses import wave1_total_loss
from src.utils.logging import get_logger
from src.utils.reproducibility import collect_environment_metadata, set_seed

logger = get_logger("conf_001")

PNORM_PS = (1.0, 2.0, 4.0, 8.0)
ALPHAS = (0.10, 0.15, 0.20, 0.25, 0.30)
RAPS_LAMBDAS = (0.01, 0.05)
TARGET_COVERAGES = (0.50, 0.60, 0.70, 0.80, 0.90)


def _load_h12():
    p = REPO_ROOT / "scripts" / "12_run_official_benchmark.py"
    spec = importlib.util.spec_from_file_location("official_benchmark_12_c", p)
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(mod)
    return mod


def _load_h16():
    p = REPO_ROOT / "scripts" / "16_run_wave1_experiments.py"
    spec = importlib.util.spec_from_file_location("wave1_experiments_16_c", p)
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(mod)
    return mod


@torch.no_grad()
def _extract_split_logits(
    model: Wave1AADModel,
    sp_gpu: Any,
    batch_size: int = 256,
) -> dict[str, np.ndarray]:
    """Extract fused, coupling-only, and spatial-slot logits + labels in exact slot order."""
    model.eval()
    fused_all, couple_all, spatial_all, labels_all = [], [], [], []
    for eeg, _, _, _, audio, label, spk_of_slot, _, _ in sp_gpu.iter_eval_batches(batch_size):
        out = model(eeg=eeg, audio=audio, spk_of_slot=spk_of_slot)
        fused_all.append(out["logits"].cpu().numpy())
        couple_all.append(out["couple_logits"].cpu().numpy())
        sp = out["spk_logits"]["eeg"]
        slot_sp = torch.gather(sp, 1, spk_of_slot)
        spatial_all.append(slot_sp.cpu().numpy())
        labels_all.append(label.cpu().numpy())
    return {
        "fused_logits": np.concatenate(fused_all, axis=0),
        "couple_logits": np.concatenate(couple_all, axis=0),
        "spatial_slot_logits": np.concatenate(spatial_all, axis=0),
        "labels": np.concatenate(labels_all, axis=0),
    }


@torch.no_grad()
def _extract_negative_control_logits(
    model: Wave1AADModel,
    sp_gpu: Any,
    seed: int = 42,
    batch_size: int = 256,
) -> dict[str, np.ndarray]:
    """Evaluate logits under zero EEG, shuffled EEG, and mismatched EEG/audio."""
    model.eval()
    zero_all, shuf_all, mismatch_all, labels_all = [], [], [], []
    rng = np.random.default_rng(seed)
    n_tot = sp_gpu.N
    perm_win = torch.from_numpy(rng.permutation(n_tot)).to(sp_gpu.device)
    shuf_eeg_full = sp_gpu.eeg[perm_win]

    # Audio mismatch: roll audio candidates across windows
    roll_idx = torch.roll(torch.arange(n_tot, device=sp_gpu.device), shifts=max(1, n_tot // 3))

    offset = 0
    for eeg, _, _, _, audio, label, spk_of_slot, _, _ in sp_gpu.iter_eval_batches(batch_size):
        bsz = label.numel()
        sl = slice(offset, offset + bsz)
        offset += bsz

        out_zero = model(eeg=torch.zeros_like(eeg), audio=audio, spk_of_slot=spk_of_slot)
        out_shuf = model(eeg=shuf_eeg_full[sl], audio=audio, spk_of_slot=spk_of_slot)

        # Mismatch: pair current EEG with another window's audio candidates
        aud_mis = [sp_gpu.eval_cands[roll_idx[sl], k] for k in range(sp_gpu.K)]
        out_mis = model(eeg=eeg, audio=aud_mis, spk_of_slot=spk_of_slot)

        zero_all.append(out_zero["logits"].cpu().numpy())
        shuf_all.append(out_shuf["logits"].cpu().numpy())
        mismatch_all.append(out_mis["logits"].cpu().numpy())
        labels_all.append(label.cpu().numpy())

    return {
        "zero_eeg": np.concatenate(zero_all, axis=0),
        "shuffled_eeg": np.concatenate(shuf_all, axis=0),
        "mismatched_audio": np.concatenate(mismatch_all, axis=0),
        "labels": np.concatenate(labels_all, axis=0),
    }


def _partition_independent_content_groups(
    data: dict[str, Any],
    tr_idx: np.ndarray,
    n_fit: int = 56,
    n_sel: int = 8,
    n_cal: int = 16,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Partition non-test content groups into disjoint fit / selection / calibration sets."""
    win_content = content_per_window(data)[tr_idx]
    unique_c = np.unique(win_content)
    rng = np.random.default_rng(seed)
    perm_c = rng.permutation(unique_c)
    n_tot = len(perm_c)
    if n_tot >= (n_fit + n_sel + n_cal):
        fit_c = set(perm_c[:n_fit].tolist())
        sel_c = set(perm_c[n_fit : n_fit + n_sel].tolist())
        cal_c = set(perm_c[n_fit + n_sel : n_fit + n_sel + n_cal].tolist())
    else:
        # Proportional fallback for tiny synthetic unit tests
        n1 = max(1, int(round(0.70 * n_tot)))
        n2 = max(1, int(round(0.10 * n_tot)))
        if n1 + n2 >= n_tot:
            n1 = max(1, n_tot - 2)
            n2 = 1
        fit_c = set(perm_c[:n1].tolist())
        sel_c = set(perm_c[n1 : n1 + n2].tolist())
        cal_c = set(perm_c[n1 + n2 :].tolist())

    assert fit_c.isdisjoint(sel_c) and fit_c.isdisjoint(cal_c) and sel_c.isdisjoint(cal_c)
    fit_idx = tr_idx[np.isin(win_content, list(fit_c))]
    sel_idx = tr_idx[np.isin(win_content, list(sel_c))]
    cal_idx = tr_idx[np.isin(win_content, list(cal_c))]
    return fit_idx, sel_idx, cal_idx


def _train_ref_b_for_protocol_b(
    data: dict[str, Any],
    bank: dict[str, Any],
    fit_idx: np.ndarray,
    sel_idx: np.ndarray,
    n_eeg_ch: int,
    fold_num: int,
    args: argparse.Namespace,
    device: torch.device,
    h12: Any,
    h16: Any,
) -> Wave1AADModel:
    """Train exact Ref-B (Wave1AADModel) on fit_idx, selecting checkpoint on sel_idx."""
    win_subjects = subject_per_window(data)
    fit_gpu = h16.MultiViewGPUSplitTensors(data, bank, fit_idx, device, train=True)
    sel_gpu = h16.MultiViewGPUSplitTensors(data, bank, sel_idx, device, train=False)
    sampler = SubjectBatchSampler(win_subjects[fit_idx], args.batch_size, seed=args.seed + fold_num)

    set_seed(h12._mode_seed(args.seed + fold_num, "eeg"))
    model = Wave1AADModel(n_eeg_ch=n_eeg_ch).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.retrain_lr, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", factor=0.5, patience=5, min_lr=1e-6)

    best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    best_contrib, bad = -9e9, 0
    for _ in range(1, args.retrain_epochs + 1):
        model.train(True)
        for idx_list in sampler:
            b = torch.tensor(idx_list, dtype=torch.long, device=device)
            bsz = b.numel()
            perm = torch.argsort(torch.rand(bsz, fit_gpu.K, device=device), dim=1)
            idx_exp = perm.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, fit_gpu.T, fit_gpu.F)
            cands = torch.gather(fit_gpu.A[b], 1, idx_exp)
            label = (perm == fit_gpu.pos[b].unsqueeze(1)).nonzero(as_tuple=False)[:, 1]
            out = model(eeg=fit_gpu.eeg[b], audio=[cands[:, k] for k in range(fit_gpu.K)], spk_of_slot=perm)
            loss, _ = wave1_total_loss(out, label, fit_gpu.subj[b], model.head, spk_label=fit_gpu.att[b])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

        val_contrib = h12._fast_val_contribution(model, sel_gpu, n_shuffle=3, seed=7)
        sch.step(val_contrib)
        if val_contrib > best_contrib:
            best_contrib = val_contrib
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            bad = 0
        else:
            bad += 1
        if bad >= args.retrain_patience:
            break

    model.load_state_dict(best_state, strict=True)
    return model


def _compute_all_score_methods(
    logits: np.ndarray,
    temperature: float,
) -> dict[str, np.ndarray]:
    """Compute all confidence scoring methods on identical logits."""
    z_t = apply_temperature(logits, temperature)
    scores: dict[str, np.ndarray] = {
        "msp": score_msp(logits),
        "margin": score_margin(logits),
        "neg_entropy": score_neg_entropy(logits),
        "temp_msp": score_msp(z_t),
        "temp_margin": score_margin(z_t),
        "temp_neg_entropy": score_neg_entropy(z_t),
    }
    for p in PNORM_PS:
        scores[f"pnorm_p{int(p)}"] = score_maxlogit_pnorm(logits, p=p)
    return scores


def _generate_figures(
    run_dir: Path,
    pooled_scores: dict[str, np.ndarray],
    pooled_preds: np.ndarray,
    pooled_labels: np.ndarray,
    pooled_subjects: np.ndarray,
    pooled_probs_raw: np.ndarray,
    pooled_probs_cal: np.ndarray,
    conformal_rows: list[dict[str, Any]],
    neg_ctrl_scores: dict[str, np.ndarray],
) -> None:
    """Save the 8 required CONF-001 PNG figures using Matplotlib Agg."""
    key_methods = ["msp", "margin", "neg_entropy", "pnorm_p2", "temp_msp"]
    rc_by_method = {
        m: compute_risk_coverage_curve(pooled_scores[m], pooled_preds, pooled_labels)
        for m in key_methods
    }

    # 1. risk_coverage_comparison.png
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for m, rc in rc_by_method.items():
        covs = [r["actual_coverage"] for r in rc["curve"]]
        risks = [r["risk"] for r in rc["curve"]]
        ax.plot(covs, risks, marker="o", ms=3, label=f"{m} (AURC={rc['aurc']:.3f})")
    ax.set_xlabel("Coverage")
    ax.set_ylabel("Selective Risk (1 - Acc)")
    ax.set_title("CONF-001: Risk-Coverage Comparison")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(run_dir / "risk_coverage_comparison.png", dpi=150)
    plt.close(fig)

    # 2. accuracy_vs_coverage.png
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for m, rc in rc_by_method.items():
        covs = [r["actual_coverage"] for r in rc["curve"]]
        accs = [r["accuracy"] for r in rc["curve"]]
        ax.plot(covs, accs, marker="o", ms=3, label=m)
    ax.axhline(0.25, color="gray", ls="--", lw=1, label="chance (0.25)")
    ax.set_xlabel("Coverage")
    ax.set_ylabel("Accepted Accuracy")
    ax.set_title("CONF-001: Accuracy vs Coverage")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(run_dir / "accuracy_vs_coverage.png", dpi=150)
    plt.close(fig)

    # 3. selective_error_vs_coverage.png
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for m, rc in rc_by_method.items():
        covs = [r["actual_coverage"] for r in rc["curve"]]
        wrong_dec = [r["risk"] * r["actual_coverage"] for r in rc["curve"]]
        ax.plot(covs, wrong_dec, marker="s", ms=3, label=m)
    ax.set_xlabel("Coverage")
    ax.set_ylabel("Wrong-Decisive Rate (All Windows)")
    ax.set_title("CONF-001: Wrong-Decisive Rate vs Coverage")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(run_dir / "selective_error_vs_coverage.png", dpi=150)
    plt.close(fig)

    # 4. reliability_diagram.png
    cal_raw = compute_calibration_metrics(pooled_probs_raw, pooled_labels)
    cal_ts = compute_calibration_metrics(pooled_probs_cal, pooled_labels)
    fig, ax = plt.subplots(figsize=(5.5, 5))
    ax.plot([0, 1], [0, 1], "k--", lw=1, label="Perfect")
    for lbl, cal in [(f"Raw (ECE={cal_raw['top_label_ece']:.3f})", cal_raw), (f"TempScaled (ECE={cal_ts['top_label_ece']:.3f})", cal_ts)]:
        xs = [b["confidence"] for b in cal["bins"] if b["count"] > 0]
        ys = [b["accuracy"] for b in cal["bins"] if b["count"] > 0]
        ax.plot(xs, ys, marker="o", label=lbl)
    ax.set_xlabel("Mean Confidence")
    ax.set_ylabel("Empirical Accuracy")
    ax.set_title("CONF-001: Reliability Diagram")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(run_dir / "reliability_diagram.png", dpi=150)
    plt.close(fig)

    # 5. confidence_score_distributions.png
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.hist(pooled_scores["msp"], bins=25, alpha=0.5, density=True, label="Real EEG (MSP)")
    for ctrl_name, ctrl_s in neg_ctrl_scores.items():
        ax.hist(ctrl_s, bins=25, alpha=0.4, density=True, label=ctrl_name)
    ax.set_xlabel("MSP Confidence")
    ax.set_ylabel("Density")
    ax.set_title("CONF-001: Confidence Distributions (Real vs Negative Controls)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(run_dir / "confidence_score_distributions.png", dpi=150)
    plt.close(fig)

    # 6. conformal_set_size_distribution.png
    fig, ax = plt.subplots(figsize=(7, 4.5))
    sub_rows = [r for r in conformal_rows if abs(r["alpha"] - 0.20) < 1e-6]
    if sub_rows:
        methods_c = [r["method"] for r in sub_rows]
        x = np.arange(len(methods_c))
        ax.bar(x - 0.2, [r["singleton_rate"] for r in sub_rows], width=0.2, label="Singleton")
        ax.bar(x, [r["multi_class_set_rate"] for r in sub_rows], width=0.2, label="Multi-class")
        ax.bar(x + 0.2, [r["empty_set_rate"] for r in sub_rows], width=0.2, label="Empty")
        ax.set_xticks(x)
        ax.set_xticklabels(methods_c, rotation=20, fontsize=8)
    ax.set_ylabel("Fraction of Windows")
    ax.set_title("CONF-001: Conformal Set Size Distribution (alpha=0.20)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(run_dir / "conformal_set_size_distribution.png", dpi=150)
    plt.close(fig)

    # 7. coverage_by_class.png (at 80% target MSP coverage)
    tau_80 = calibrate_confidence_threshold(pooled_scores["msp"], 0.80)
    sel_80 = compute_selective_metrics(pooled_scores["msp"], pooled_preds, pooled_labels, tau_80, subjects=pooled_subjects)
    fig, ax = plt.subplots(figsize=(6, 4))
    cls_keys = sorted(sel_80["per_class_acceptance"].keys())
    ax.bar(cls_keys, [sel_80["per_class_acceptance"][k] for k in cls_keys])
    ax.set_xlabel("Candidate Slot Class")
    ax.set_ylabel("Acceptance Rate")
    ax.set_title("CONF-001: Acceptance Rate by Class (MSP @ 80% Target)")
    ax.set_ylim(0, 1.0)
    fig.tight_layout()
    fig.savefig(run_dir / "coverage_by_class.png", dpi=150)
    plt.close(fig)

    # 8. coverage_by_subject.png
    fig, ax = plt.subplots(figsize=(8, 4))
    subj_keys = sorted(sel_80["per_subject_acceptance"].keys(), key=lambda z: int(z))
    ax.bar(subj_keys, [sel_80["per_subject_acceptance"][k] for k in subj_keys])
    ax.set_xlabel("Subject ID")
    ax.set_ylabel("Acceptance Rate")
    ax.set_title("CONF-001: Acceptance Rate by Subject (MSP @ 80% Target)")
    ax.set_ylim(0, 1.0)
    fig.tight_layout()
    fig.savefig(run_dir / "coverage_by_subject.png", dpi=150)
    plt.close(fig)


def run_conf_001(args: argparse.Namespace) -> dict[str, Any]:
    t_start = time.time()
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    cdir = get_default_cache_dir(args.cache_dir)
    h12 = _load_h12()
    h16 = _load_h16()
    selected_channels = resolve_montage_channels(args.montage)

    if args.protocol == "exploratory" and args.base_dir is None:
        raise ValueError("--base-dir is required for --protocol exploratory")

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
    if probe["accuracy"] > 0.28:
        logger.warning("Audio-only probe exceeded 0.28: %.4f", probe["accuracy"])

    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_id = (
        f"conf001_{args.protocol}_{args.montage}_{args.ref_mode}_"
        f"{args.split_mode}_w{args.window_sec:g}_h{args.hop_sec:g}_s{args.seed}_{ts}"
    )
    out_root = Path(args.out_dir) if args.out_dir else (REPO_ROOT / "outputs")
    run_dir = out_root / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    formal_guarantee = args.protocol == "independent"
    logger.info(
        "Starting %s | protocol=%s | formal_conformal_guarantee=%s | probe=%.4f | device=%s",
        run_id, args.protocol, formal_guarantee, probe["accuracy"], device,
    )

    folds = load_within_splits(cache_dir=cdir)
    if args.folds is not None:
        fset = set(args.folds)
        folds = [f for f in folds if int(f["fold"]) in fset]

    base_dir = Path(args.base_dir) if args.base_dir else None
    fold_rows: list[dict[str, Any]] = []
    window_pred_rows: list[dict[str, Any]] = []
    group_cal_rows: list[dict[str, Any]] = []
    thresholds_log: dict[str, Any] = {}

    pooled_test_logits: list[np.ndarray] = []
    pooled_test_couple: list[np.ndarray] = []
    pooled_test_spatial: list[np.ndarray] = []
    pooled_test_labels: list[np.ndarray] = []
    pooled_test_groups: list[np.ndarray] = []
    pooled_test_subjects: list[np.ndarray] = []
    pooled_test_probs_cal: list[np.ndarray] = []
    pooled_neg_ctrl: dict[str, list[np.ndarray]] = {
        "zero_eeg": [],
        "shuffled_eeg": [],
        "mismatched_audio": [],
    }
    fold_eval_batteries: list[dict[str, Any]] = []

    conformal_specs = [
        ("thr", "thr", 0.0),
        ("aps", "aps", 0.0),
        ("raps_lam0.01", "raps", 0.01),
        ("raps_lam0.05", "raps", 0.05),
    ]
    pooled_conformal_preds: dict[tuple[str, float], list[np.ndarray]] = {
        (cname, a): [] for cname, _, _ in conformal_specs for a in ALPHAS
    }

    for fold_info in folds:
        fold_num = int(fold_info["fold"])
        tr_idx, te_idx = get_official_split_windows(data, fold_info)

        if args.protocol == "exploratory":
            _, sel_idx = carve_inner_val_content(data, tr_idx, val_frac=0.2, seed=args.seed + fold_num)
            cal_idx = sel_idx
            ckpt_path = base_dir / f"fold_{fold_num:02d}.pt"
            if not ckpt_path.exists():
                raise FileNotFoundError(f"Missing Ref-B checkpoint: {ckpt_path}")
            model = Wave1AADModel(n_eeg_ch=len(selected_channels)).to(device)
            model.e0_base.load_state_dict(
                extract_e0_state_dict(torch.load(ckpt_path, map_location=device)),
                strict=True,
            )
        else:
            fit_idx, sel_idx, cal_idx = _partition_independent_content_groups(
                data, tr_idx, n_fit=56, n_sel=8, n_cal=16, seed=args.seed + fold_num
            )
            model = _train_ref_b_for_protocol_b(
                data, bank, fit_idx, sel_idx, len(selected_channels), fold_num, args, device, h12, h16
            )

        # Verify strict content disjointness between calibration/selection and outer test
        te_c = set(win_content[te_idx].tolist())
        sel_c = set(win_content[sel_idx].tolist())
        cal_c = set(win_content[cal_idx].tolist())
        assert te_c.isdisjoint(sel_c) and te_c.isdisjoint(cal_c)

        sel_gpu = h16.MultiViewGPUSplitTensors(data, bank, sel_idx, device, train=False)
        cal_gpu = h16.MultiViewGPUSplitTensors(data, bank, cal_idx, device, train=False)
        te_gpu = h16.MultiViewGPUSplitTensors(data, bank, te_idx, device, train=False)

        sel_ext = _extract_split_logits(model, sel_gpu)
        cal_ext = _extract_split_logits(model, cal_gpu)
        te_ext = _extract_split_logits(model, te_gpu)
        neg_ext = _extract_negative_control_logits(model, te_gpu, seed=args.seed + fold_num)

        ev = Evaluator(
            model,
            list(te_gpu.iter_eval_batches(256)),
            device,
            strata={"trial": data["trial_ids"][te_idx]},
        )
        bat = ev.battery(n_shuffle=20, include_metrics=True)
        fold_eval_batteries.append({"fold": fold_num, **bat})

        # Fit temperature T strictly on sel_ext (never outer test!)
        temp_t = fit_temperature(sel_ext["fused_logits"], sel_ext["labels"])
        cal_probs_raw = softmax_stable(cal_ext["fused_logits"])
        cal_probs_ts = softmax_stable(apply_temperature(cal_ext["fused_logits"], temp_t))
        te_probs_raw = softmax_stable(te_ext["fused_logits"])
        te_probs_ts = softmax_stable(apply_temperature(te_ext["fused_logits"], temp_t))

        # Select best pNorm p on sel_ext AURC (MSP fallback)
        sel_preds = np.argmax(sel_ext["fused_logits"], axis=-1)
        msp_sel_aurc = compute_risk_coverage_curve(score_msp(sel_ext["fused_logits"]), sel_preds, sel_ext["labels"])["aurc"]
        best_p, best_p_aurc = None, msp_sel_aurc
        for p in PNORM_PS:
            p_aurc = compute_risk_coverage_curve(score_maxlogit_pnorm(sel_ext["fused_logits"], p=p), sel_preds, sel_ext["labels"])["aurc"]
            if p_aurc < best_p_aurc:
                best_p_aurc = p_aurc
                best_p = p

        # Heuristic score thresholds calibrated on cal_ext
        cal_scores_all = _compute_all_score_methods(cal_ext["fused_logits"], temp_t)
        fold_thresh: dict[str, Any] = {"temperature": temp_t, "selected_pnorm_p": best_p}
        for m_name, m_scores in cal_scores_all.items():
            fold_thresh[m_name] = {
                f"{cov:.2f}": calibrate_confidence_threshold(m_scores, cov)
                for cov in TARGET_COVERAGES
            }

        # Grouped conformal calibration by stimulus content ID (tid)
        cal_groups = win_content[cal_idx]
        fold_conformal_thresh: dict[str, Any] = {}
        for cname, ctype, lam in conformal_specs:
            if ctype == "thr":
                win_s = nonconformity_thr(cal_probs_ts, cal_ext["labels"])
            elif ctype == "aps":
                win_s = nonconformity_aps(cal_probs_ts, cal_ext["labels"])
            else:
                win_s = nonconformity_raps(cal_probs_ts, cal_ext["labels"], lam=lam, k_reg=1)

            fold_conformal_thresh[cname] = {}
            for a in ALPHAS:
                calib = calibrate_grouped_conformal(win_s, cal_groups, a)
                fold_conformal_thresh[cname][f"{a:.2f}"] = {
                    "q": calib["q"],
                    "n_groups": calib["n_groups"],
                    "rank": calib["rank"],
                }
                if ctype == "thr":
                    mask = predict_sets_thr(te_probs_ts, calib["q"])
                else:
                    mask = predict_sets_raps(te_probs_ts, calib["q"], lam=lam, k_reg=1)
                pooled_conformal_preds[(cname, a)].append(mask)

                if abs(a - 0.20) < 1e-6:
                    for g_id, g_score in zip(calib["unique_groups"], calib["group_scores"]):
                        group_cal_rows.append({
                            "fold": fold_num,
                            "method": cname,
                            "alpha": a,
                            "content_tid": str(g_id),
                            "group_max_score": float(g_score),
                            "q_threshold": calib["q"],
                            "n_groups": calib["n_groups"],
                            "rank": calib["rank"],
                        })
        fold_thresh["conformal"] = fold_conformal_thresh
        thresholds_log[f"fold_{fold_num:02d}"] = fold_thresh

        te_full = full_coverage_summary(te_ext["fused_logits"], te_ext["labels"])
        te_scores = _compute_all_score_methods(te_ext["fused_logits"], temp_t)
        te_preds = np.argmax(te_ext["fused_logits"], axis=-1)
        rc_msp = compute_risk_coverage_curve(te_scores["msp"], te_preds, te_ext["labels"])
        tau_80 = fold_thresh["msp"]["0.80"]
        sel_80 = compute_selective_metrics(te_scores["msp"], te_preds, te_ext["labels"], tau_80, subjects=win_subjects[te_idx])
        cal_raw_m = compute_calibration_metrics(te_probs_raw, te_ext["labels"])
        cal_ts_m = compute_calibration_metrics(te_probs_ts, te_ext["labels"])

        fold_rows.append({
            "fold": fold_num,
            "full_accuracy": te_full["accuracy"],
            "full_macro_f1": te_full["macro_f1"],
            "full_balanced_accuracy": te_full["balanced_accuracy"],
            "null_mean": bat["null_mean"],
            "zeros_accuracy": bat["zeros_accuracy"],
            "contribution": bat["contribution"],
            "temperature": temp_t,
            "raw_nll": cal_raw_m["nll"],
            "ts_nll": cal_ts_m["nll"],
            "raw_ece": cal_raw_m["top_label_ece"],
            "ts_ece": cal_ts_m["top_label_ece"],
            "msp_aurc": rc_msp["aurc"],
            "msp_cov80_actual": sel_80["coverage"],
            "msp_cov80_acc": sel_80["accepted_accuracy"],
            "msp_cov80_wrong_dec": sel_80["wrong_decisive_rate"],
            "n_cal_groups": len(cal_c),
            "n_test_groups": len(te_c),
        })

        for w_i in range(len(te_idx)):
            window_pred_rows.append({
                "fold": fold_num,
                "window_idx": int(te_idx[w_i]),
                "subject": int(win_subjects[te_idx[w_i]]),
                "content_tid": str(win_content[te_idx[w_i]]),
                "label": int(te_ext["labels"][w_i]),
                "pred": int(te_preds[w_i]),
                "msp": float(te_scores["msp"][w_i]),
                "margin": float(te_scores["margin"][w_i]),
                "neg_entropy": float(te_scores["neg_entropy"][w_i]),
                "pnorm_p2": float(te_scores["pnorm_p2"][w_i]),
                "temp_msp": float(te_scores["temp_msp"][w_i]),
            })

        pooled_test_logits.append(te_ext["fused_logits"])
        pooled_test_couple.append(te_ext["couple_logits"])
        pooled_test_spatial.append(te_ext["spatial_slot_logits"])
        pooled_test_labels.append(te_ext["labels"])
        pooled_test_groups.append(win_content[te_idx])
        pooled_test_subjects.append(win_subjects[te_idx])
        pooled_test_probs_cal.append(te_probs_ts)
        for k_neg in ("zero_eeg", "shuffled_eeg", "mismatched_audio"):
            pooled_neg_ctrl[k_neg].append(neg_ext[k_neg])

        logger.info(
            "Fold %02d | full_acc=%.4f | T=%.3f | raw_ECE=%.4f->ts_ECE=%.4f | "
            "MSP_AURC=%.4f | MSP@80 acc=%.4f (cov=%.3f)",
            fold_num, te_full["accuracy"], temp_t, cal_raw_m["top_label_ece"],
            cal_ts_m["top_label_ece"], rc_msp["aurc"], sel_80["accepted_accuracy"], sel_80["coverage"],
        )

    # Pooled outer-test arrays
    all_logits = np.concatenate(pooled_test_logits, axis=0)
    all_couple = np.concatenate(pooled_test_couple, axis=0)
    all_spatial = np.concatenate(pooled_test_spatial, axis=0)
    all_labels = np.concatenate(pooled_test_labels, axis=0)
    all_groups = np.concatenate(pooled_test_groups, axis=0)
    all_subjects = np.concatenate(pooled_test_subjects, axis=0)
    all_probs_raw = softmax_stable(all_logits)
    all_probs_cal = np.concatenate(pooled_test_probs_cal, axis=0)
    all_preds = np.argmax(all_logits, axis=-1)

    mean_temp = float(np.mean([r["temperature"] for r in fold_rows]))
    pooled_scores = {
        "msp": score_msp(all_logits),
        "margin": score_margin(all_logits),
        "neg_entropy": score_neg_entropy(all_logits),
        "temp_msp": np.max(all_probs_cal, axis=-1),
        "temp_margin": np.sort(all_probs_cal, axis=-1)[:, -1] - np.sort(all_probs_cal, axis=-1)[:, -2],
        "temp_neg_entropy": -np.sum(-all_probs_cal * np.log(all_probs_cal + 1e-12), axis=-1),
    }
    for p in PNORM_PS:
        pooled_scores[f"pnorm_p{int(p)}"] = score_maxlogit_pnorm(all_logits, p=p)

    # Risk-coverage curves CSV
    rc_rows: list[dict[str, Any]] = []
    method_aurc: dict[str, Any] = {}
    for m_name, m_scores in pooled_scores.items():
        rc = compute_risk_coverage_curve(m_scores, all_preds, all_labels, coverages=TARGET_COVERAGES)
        aurc_boot = group_bootstrap_ci(
            lambda idx, ms=m_scores: compute_risk_coverage_curve(ms[idx], all_preds[idx], all_labels[idx])["aurc"],
            all_groups,
            n_boot=args.n_boot,
            seed=args.seed,
        )
        cov_at_r40 = coverage_at_target_risk(rc, m_scores, all_preds, all_labels, target_risk=0.40)
        method_aurc[m_name] = {
            "aurc": rc["aurc"],
            "excess_aurc": rc["excess_aurc"],
            "aurc_ci95": [aurc_boot["ci_low"], aurc_boot["ci_high"]],
            "cov_at_risk_40": cov_at_r40,
            "curve": rc["curve"],
        }
        for row in rc["curve"]:
            rc_rows.append({"method": m_name, "aurc": rc["aurc"], "excess_aurc": rc["excess_aurc"], **row})

    # Calibration metrics CSV
    cal_raw_pool = compute_calibration_metrics(all_probs_raw, all_labels)
    cal_ts_pool = compute_calibration_metrics(all_probs_cal, all_labels)
    cal_csv_rows = [
        {"variant": "raw", "nll": cal_raw_pool["nll"], "brier": cal_raw_pool["brier"], "top_label_ece": cal_raw_pool["top_label_ece"], "classwise_ece": cal_raw_pool["classwise_ece"]},
        {"variant": "temp_scaled", "nll": cal_ts_pool["nll"], "brier": cal_ts_pool["brier"], "top_label_ece": cal_ts_pool["top_label_ece"], "classwise_ece": cal_ts_pool["classwise_ece"]},
    ]

    # Conformal set metrics CSV
    conformal_rows: list[dict[str, Any]] = []
    for cname, _, _ in conformal_specs:
        for a in ALPHAS:
            mask = np.concatenate(pooled_conformal_preds[(cname, a)], axis=0)
            cm = evaluate_conformal_sets(mask, all_labels, groups=all_groups)
            conformal_rows.append({
                "method": cname,
                "alpha": a,
                "formal_conformal_guarantee": formal_guarantee,
                **{k: v for k, v in cm.items() if k != "classwise_set_coverage"},
                "classwise_set_coverage": json.dumps(cm["classwise_set_coverage"]),
            })

    # Paired group-bootstrap comparisons vs MSP
    paired_rows: list[dict[str, Any]] = []
    msp_s = pooled_scores["msp"]
    for m_name, m_scores in pooled_scores.items():
        if m_name == "msp":
            continue
        pb = paired_group_bootstrap(
            lambda idx, ms=m_scores: compute_risk_coverage_curve(ms[idx], all_preds[idx], all_labels[idx])["aurc"],
            lambda idx: compute_risk_coverage_curve(msp_s[idx], all_preds[idx], all_labels[idx])["aurc"],
            all_groups,
            n_boot=args.n_boot,
            seed=args.seed,
        )
        paired_rows.append({"comparison": f"{m_name}_minus_msp_aurc", **pb})

    # Negative-control confidence analysis
    neg_ctrl_msp: dict[str, np.ndarray] = {}
    neg_ctrl_summary: dict[str, Any] = {}
    tau_msp_80 = float(np.mean([thresholds_log[f"fold_{r['fold']:02d}"]["msp"]["0.80"] for r in fold_rows]))
    for k_neg, lst in pooled_neg_ctrl.items():
        lg_neg = np.concatenate(lst, axis=0)
        msp_neg = score_msp(lg_neg)
        neg_ctrl_msp[k_neg] = msp_neg
        acc_neg = float((np.argmax(lg_neg, axis=-1) == all_labels).mean())
        accept_neg = float((msp_neg >= tau_msp_80).mean())
        neg_ctrl_summary[k_neg] = {
            "accuracy": acc_neg,
            "msp_mean": float(msp_neg.mean()),
            "msp_p90": float(np.percentile(msp_neg, 90)),
            "accept_rate_at_tau80": accept_neg,
        }

    # Diagnostic path attribution (fused vs coupling-only vs spatial-only)
    diag_paths = {
        "fused": full_coverage_summary(all_logits, all_labels),
        "coupling_only": full_coverage_summary(all_couple, all_labels),
        "spatial_only": full_coverage_summary(all_spatial, all_labels),
    }

    # Write all 10 required CSV/JSON files
    for fname, rows in [
        ("fold_metrics.csv", fold_rows),
        ("window_predictions.csv", window_pred_rows),
        ("group_calibration_scores.csv", group_cal_rows),
        ("risk_coverage_curves.csv", rc_rows),
        ("calibration_metrics.csv", cal_csv_rows),
        ("conformal_set_metrics.csv", conformal_rows),
        ("paired_method_comparisons.csv", paired_rows),
    ]:
        if rows:
            with open(run_dir / fname, "w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
                w.writeheader()
                w.writerows(rows)

    (run_dir / "method_thresholds.json").write_text(json.dumps(thresholds_log, indent=2), encoding="utf-8")
    meta_out = {
        "run_id": run_id,
        "protocol": args.protocol,
        "formal_conformal_guarantee": formal_guarantee,
        "montage": args.montage,
        "ref_mode": args.ref_mode,
        "split_mode": args.split_mode,
        "window_sec": args.window_sec,
        "hop_sec": args.hop_sec,
        "seed": args.seed,
        "base_dir": str(base_dir) if base_dir else None,
        "hf_revision_pinned": PINNED_REVISION,
        "audio_only_probe": probe,
        "elapsed_sec": round(time.time() - t_start, 2),
        "env": collect_environment_metadata(str(REPO_ROOT)),
    }
    (run_dir / "experiment_metadata.json").write_text(json.dumps(meta_out, indent=2), encoding="utf-8")

    summary = {
        "metadata": meta_out,
        "full_coverage_baseline": diag_paths["fused"],
        "diagnostic_path_attribution": diag_paths,
        "method_aurc": method_aurc,
        "calibration_metrics": {"raw": cal_raw_pool, "temp_scaled": cal_ts_pool, "mean_temperature": mean_temp},
        "negative_controls": neg_ctrl_summary,
        "folds": fold_rows,
    }
    (run_dir / "confidence_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    _generate_figures(
        run_dir, pooled_scores, all_preds, all_labels, all_subjects,
        all_probs_raw, all_probs_cal, conformal_rows, neg_ctrl_msp,
    )

    # Generate CONF_001_COMPARATIVE_STUDY.md
    ranked_aurc = sorted(method_aurc.items(), key=lambda kv: kv[1]["aurc"])
    md_lines = [
        f"# CONF-001: Confidence-Aware AAD Comparative Study ({args.protocol})",
        "",
        f"- **Run ID**: `{run_id}`",
        f"- **Protocol**: `{args.protocol}` (`formal_conformal_guarantee = {formal_guarantee}`)",
        f"- **Full-Coverage Baseline Accuracy**: `{diag_paths['fused']['accuracy']:.4f}` (Macro-F1 `{diag_paths['fused']['macro_f1']:.4f}`)",
        f"- **Diagnostic Path Attribution**: Fused=`{diag_paths['fused']['accuracy']:.4f}`, Coupling-only=`{diag_paths['coupling_only']['accuracy']:.4f}`, Spatial-only=`{diag_paths['spatial_only']['accuracy']:.4f}`",
        f"- **Audio-Only Probe (`qmatch`)**: `{probe['accuracy']:.4f}` (gate `<= 0.28`)",
        "",
        "## Ranking by AURC (Lower is Better)",
        "| Rank | Method | AURC | Excess AURC | 95% Group-Bootstrap CI |",
        "|---|---|---|---|---|",
    ]
    for rk, (m_name, info) in enumerate(ranked_aurc, 1):
        ci = info["aurc_ci95"]
        md_lines.append(f"| {rk} | `{m_name}` | {info['aurc']:.4f} | {info['excess_aurc']:.4f} | [{ci[0]:.4f}, {ci[1]:.4f}] |")

    md_lines += [
        "",
        "## Probability Calibration",
        f"- Raw: NLL=`{cal_raw_pool['nll']:.4f}`, Brier=`{cal_raw_pool['brier']:.4f}`, ECE=`{cal_raw_pool['top_label_ece']:.4f}`",
        f"- Temp-Scaled (mean T=`{mean_temp:.3f}`): NLL=`{cal_ts_pool['nll']:.4f}`, Brier=`{cal_ts_pool['brier']:.4f}`, ECE=`{cal_ts_pool['top_label_ece']:.4f}`",
        "",
        "## Negative-Control Confidence Behaviour",
    ]
    for k_neg, info in neg_ctrl_summary.items():
        md_lines.append(f"- `{k_neg}`: acc=`{info['accuracy']:.4f}`, mean_MSP=`{info['msp_mean']:.4f}`, accept@tau80=`{info['accept_rate_at_tau80']:.4f}`")

    md_lines += [
        "",
        "## Statistical Limitations",
        "- Windows overlap by 50% (10s window, 5s hop), so conformal calibration aggregates `S_g = max_{w in g} s(x_{g,w}, y_{g,w})` per stimulus content ID (`tid`).",
        "- In `exploratory` mode, `Ref-B` checkpoints were originally selected on validation data, so `formal_conformal_guarantee = false`.",
        "- Within-subject 5-fold CV shares subjects across folds; bootstrap intervals are exploratory content-group resamples.",
    ]
    (run_dir / "CONF_001_COMPARATIVE_STUDY.md").write_text("\n".join(md_lines), encoding="utf-8")

    logger.info(
        "DONE CONF-001 (%s) | full_acc=%.4f | best_AURC=%s (%.4f) | out=%s",
        args.protocol, diag_paths["fused"]["accuracy"], ranked_aurc[0][0], ranked_aurc[0][1]["aurc"], run_dir,
    )
    return summary


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="CONF-001: EEG-Only Confidence-Aware AAD Study")
    p.add_argument("--protocol", required=True, choices=["exploratory", "independent"])
    p.add_argument("--base-dir", default=None, help="Ref-B checkpoint dir (required for exploratory)")
    p.add_argument("--montage", default="temporal_6ch_fc_cp")
    p.add_argument("--ref-mode", default="good_subset_car")
    p.add_argument("--split-mode", default="within", choices=["within"])
    p.add_argument("--window-sec", type=float, default=10.0)
    p.add_argument("--hop-sec", type=float, default=5.0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--retrain-epochs", type=int, default=50)
    p.add_argument("--retrain-patience", type=int, default=12)
    p.add_argument("--retrain-lr", type=float, default=1e-3)
    p.add_argument("--n-boot", type=int, default=500)
    p.add_argument("--folds", type=int, nargs="+", default=None)
    p.add_argument("--cache-dir", default=None)
    p.add_argument("--out-dir", default=None)
    p.add_argument("--cpu", action="store_true")
    return p.parse_args(argv)


if __name__ == "__main__":
    run_conf_001(parse_args())
