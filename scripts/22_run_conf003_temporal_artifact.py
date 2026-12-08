"""CONF-003: EEG Zero-Input Temporal Artifact Attribution and Coupling Analysis.

Investigates which temporal structures in the frozen Ref-B EEG and audio encoders
produce the 44.80% zero-EEG coupling signal, without modifying or training any weights.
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
from src.evaluation.temporal_artifact_analysis import (
    assert_model_parameters_unchanged,
    compute_temporal_centering_stats,
    crop_extended_output,
    crop_to_center,
    decompose_coupling_correlations,
    extend_input_context,
    inspect_dilated_encoder_layers,
    keep_edges_only_constant_center,
    make_temporally_constant,
    paired_delta_group_bootstrap,
    resolve_boundary_width,
    score_coupling_condition,
    snapshot_model_parameters,
    suppress_edges_with_center_mean,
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

logger = get_logger("conf_003")

ZERO_ABLATION_CONDS: tuple[str, ...] = (
    "zero_original",
    "zero_constant_eeg",
    "zero_eeg_edge_suppressed",
    "zero_center_only_cropped",
    "zero_eeg_edge_only",
    "zero_audio_edge_suppressed",
    "zero_both_edge_suppressed",
)

REAL_ABLATION_CONDS: tuple[str, ...] = (
    "real_original",
    "real_constant_eeg",
    "real_eeg_edge_suppressed",
    "real_center_only_cropped",
    "real_eeg_edge_only",
    "real_audio_edge_suppressed",
    "real_both_edge_suppressed",
)

EXT_CONTEXT_CONDS: tuple[str, ...] = (
    "ext_zero_eeg_orig_audio",
    "orig_zero_eeg_ext_reflect_audio",
    "ext_zero_eeg_ext_zeropad_audio",
    "ext_zero_eeg_ext_reflect_audio",
    "ext_real_eeg_ext_reflect_audio",
)

PHASE_F_COMPARE_CONDS: tuple[str, ...] = (
    "zero_original",
    "zero_constant_eeg",
    "zero_eeg_edge_suppressed",
    "zero_center_only_cropped",
    "zero_eeg_edge_only",
    "zero_audio_edge_suppressed",
    "zero_both_edge_suppressed",
    "ext_zero_eeg_ext_reflect_audio",
    "ext_zero_eeg_ext_zeropad_audio",
    "orig_zero_eeg_ext_reflect_audio",
)


def _load_h16():
    p = REPO_ROOT / "scripts" / "16_run_wave1_experiments.py"
    spec = importlib.util.spec_from_file_location("wave1_experiments_16_c3", p)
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
def _encode_split_modalities(
    model: Wave1AADModel,
    sp_gpu: Any,
    bw_ext: int,
    seed: int = 42,
    batch_size: int = 256,
) -> dict[str, Any]:
    """Encode real/zero/shuffled EEG, candidate audio, and extended-context variants on identical windows."""
    model.eval()
    rng = np.random.default_rng(seed)
    n_tot = sp_gpu.N
    k_cands = sp_gpu.K
    perm_win = torch.from_numpy(rng.permutation(n_tot)).to(sp_gpu.device)
    shuf_eeg_full = sp_gpu.eeg[perm_win]

    z_real_list, z_zero_list, z_shuf_list = [], [], []
    z_zero_ext_list, z_real_ext_list = [], []
    a_orig_lists: list[list[torch.Tensor]] = [[] for _ in range(k_cands)]
    a_ext_zp_lists: list[list[torch.Tensor]] = [[] for _ in range(k_cands)]
    a_ext_rf_lists: list[list[torch.Tensor]] = [[] for _ in range(k_cands)]

    labels_all, perms_all = [], []
    audio_max_diff = 0.0
    spk_max_diff = 0.0

    sample_eeg_real: torch.Tensor | None = None
    sample_aud_real: torch.Tensor | None = None

    offset = 0
    for eeg, _, _, _, audio, label, spk_of_slot, _, _ in sp_gpu.iter_eval_batches(batch_size):
        bsz = label.numel()
        sl = slice(offset, offset + bsz)
        offset += bsz
        orig_t = int(eeg.shape[1])

        ref_audio_stack = torch.stack([a.detach().clone() for a in audio], dim=1)
        ref_spk_of_slot = spk_of_slot.detach().clone()

        eeg_zero = torch.zeros_like(eeg)
        eeg_shuf = shuf_eeg_full[sl]

        cond_audio_map = {
            "real_eeg": [a.clone() for a in audio],
            "zero_eeg": [a.clone() for a in audio],
            "shuffled_eeg": [a.clone() for a in audio],
            "ext_zero_eeg_zp": [extend_input_context(a.clone(), bw_ext, mode="zeros") for a in audio],
            "ext_zero_eeg_rf": [extend_input_context(a.clone(), bw_ext, mode="reflect") for a in audio],
        }
        cond_spk_map = {k: spk_of_slot.clone() for k in ("real_eeg", "zero_eeg", "shuffled_eeg")}

        inv = verify_intervention_invariance(
            ref_audio_stack,
            ref_spk_of_slot,
            {k: cond_audio_map[k] for k in ("real_eeg", "zero_eeg", "shuffled_eeg")},
            cond_spk_map,
            expect_mismatch_audio=(),
        )
        audio_max_diff = max(audio_max_diff, inv["audio_max_abs_diff"])
        spk_max_diff = max(spk_max_diff, inv["spk_of_slot_max_abs_diff"])

        if sample_eeg_real is None:
            sample_eeg_real = eeg.detach().clone()
            sample_aud_real = cond_audio_map["real_eeg"][0].detach().clone()

        z_real_list.append(model.encode({"eeg": eeg})["eeg"])
        z_zero_list.append(model.encode({"eeg": eeg_zero})["eeg"])
        z_shuf_list.append(model.encode({"eeg": eeg_shuf})["eeg"])

        eeg_zero_ext = extend_input_context(eeg_zero, bw_ext, mode="zeros")
        eeg_real_ext = extend_input_context(eeg, bw_ext, mode="reflect")
        z_zero_ext_full = model.encode({"eeg": eeg_zero_ext})["eeg"]
        z_real_ext_full = model.encode({"eeg": eeg_real_ext})["eeg"]
        z_zero_ext_list.append(crop_extended_output(z_zero_ext_full, bw_ext, orig_t))
        z_real_ext_list.append(crop_extended_output(z_real_ext_full, bw_ext, orig_t))

        for k in range(k_cands):
            ak_orig = model.e0_base.audio_encoder(cond_audio_map["real_eeg"][k])
            ak_ext_zp = crop_extended_output(
                model.e0_base.audio_encoder(cond_audio_map["ext_zero_eeg_zp"][k]),
                bw_ext,
                orig_t,
            )
            ak_ext_rf = crop_extended_output(
                model.e0_base.audio_encoder(cond_audio_map["ext_zero_eeg_rf"][k]),
                bw_ext,
                orig_t,
            )
            a_orig_lists[k].append(ak_orig)
            a_ext_zp_lists[k].append(ak_ext_zp)
            a_ext_rf_lists[k].append(ak_ext_rf)

        labels_all.append(label.cpu().numpy())
        perms_all.append(ref_spk_of_slot.cpu().numpy())

    assert sample_eeg_real is not None and sample_aud_real is not None
    return {
        "z_real": torch.cat(z_real_list, dim=0),
        "z_zero": torch.cat(z_zero_list, dim=0),
        "z_shuf": torch.cat(z_shuf_list, dim=0),
        "z_zero_ext": torch.cat(z_zero_ext_list, dim=0),
        "z_real_ext": torch.cat(z_real_ext_list, dim=0),
        "a_orig": [torch.cat(a_orig_lists[k], dim=0) for k in range(k_cands)],
        "a_ext_zp": [torch.cat(a_ext_zp_lists[k], dim=0) for k in range(k_cands)],
        "a_ext_rf": [torch.cat(a_ext_rf_lists[k], dim=0) for k in range(k_cands)],
        "labels": np.concatenate(labels_all, axis=0),
        "spk_of_slot": np.concatenate(perms_all, axis=0),
        "audio_max_abs_diff": audio_max_diff,
        "spk_of_slot_max_abs_diff": spk_max_diff,
        "sample_eeg_real": sample_eeg_real,
        "sample_aud_real": sample_aud_real,
    }


@torch.no_grad()
def _measure_last_gn_std(encoder: torch.nn.Module, x: torch.Tensor) -> float:
    """Measure final GroupNorm group-wise standard deviation on input x of shape (B, T, C)."""
    h = x.transpose(1, 2)
    if getattr(encoder, "spatial", False):
        h = encoder.spatial_conv(h)
    last_std = float("nan")
    for i, (conv, norm) in enumerate(zip(encoder.convs, encoder.norms)):
        h = conv(h)
        trim = int(encoder.trims[i])
        if trim > 0:
            h = h[:, :, :-trim] if encoder.direction == "past" else h[:, :, trim:]
        bsz, n_ch, cur_t = h.shape
        n_grp = int(norm.num_groups)
        g_var = h.view(bsz, n_grp, n_ch // n_grp, cur_t).var(dim=(2, 3), unbiased=False)
        last_std = float(torch.sqrt(g_var + norm.eps).mean().item())
        h = norm(h)
        if i < int(encoder.n_layers) - 1:
            h = torch.relu(h)
    return last_std


def _generate_conf003_figures(
    run_dir: Path,
    bw: int,
    receptive_field: int,
    pooled_profiles: dict[str, dict[str, np.ndarray]],
    eeg_layer_profiles: dict[str, dict[str, np.ndarray]],
    aud_layer_profiles: dict[str, dict[str, np.ndarray]],
    pooled_ablation: dict[str, dict[str, Any]],
    pooled_corr_decomp: dict[str, dict[str, Any]],
    ext_profiles: dict[str, np.ndarray],
) -> None:
    """Generate all 6 required CONF-003 figures (plus Section 3 alias)."""
    n_t = len(pooled_profiles["zero_eeg"]["raw"])
    t_ax = np.arange(n_t)

    def _shade_bw(ax: Any, label: bool = False) -> None:
        if bw > 0 and 2 * bw < n_t:
            lbl = f"Boundary (bw={bw}, RF={receptive_field})" if label else None
            ax.axvspan(0, bw, color="orange", alpha=0.16, label=lbl)
            ax.axvspan(n_t - bw, n_t - 1, color="orange", alpha=0.16)

    # 1. raw_vs_centered_embedding_profiles.png (also saved as temporal_embedding_profiles.png)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4), sharex=True)
    for key, lbl in [("real_eeg", "Real EEG"), ("zero_eeg", "Zero EEG"), ("candidate_audio", "Candidate Audio")]:
        axes[0].plot(t_ax, pooled_profiles[key]["raw"], lw=1.3, label=lbl)
        axes[1].plot(t_ax, pooled_profiles[key]["centered"], lw=1.3, label=lbl)
    _shade_bw(axes[0], label=True)
    _shade_bw(axes[1], label=False)
    axes[0].set_title("Raw Embedding Temporal RMS")
    axes[1].set_title("Temporally Mean-Centred RMS (Coupling Input)")
    for ax in axes:
        ax.set_xlabel("Time Step (64 Hz)")
        ax.set_ylabel("RMS")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    fig.suptitle("CONF-003 Phase A: Raw vs Temporally Centred Embedding Profiles", fontsize=11)
    fig.tight_layout()
    fig.savefig(run_dir / "raw_vs_centered_embedding_profiles.png", dpi=150)
    fig.savefig(run_dir / "temporal_embedding_profiles.png", dpi=150)
    plt.close(fig)

    # 2. layerwise_eeg_zero_input_profiles.png
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4), sharex=True)
    for lname, pdict in eeg_layer_profiles.items():
        axes[0].plot(t_ax, pdict["zero_centered"], lw=1.2, label=lname)
        axes[1].plot(t_ax, pdict["real_centered"], lw=1.2, label=lname)
    _shade_bw(axes[0], label=True)
    _shade_bw(axes[1], label=False)
    axes[0].set_title("EEG Encoder Zero-Input Centred RMS")
    axes[1].set_title("EEG Encoder Real-Input Centred RMS")
    for ax in axes:
        ax.set_xlabel("Time Step (64 Hz)")
        ax.set_ylabel("Centred RMS")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7)
    fig.suptitle("CONF-003 Phase B: Layerwise EEG Encoder Profiles", fontsize=11)
    fig.tight_layout()
    fig.savefig(run_dir / "layerwise_eeg_zero_input_profiles.png", dpi=150)
    plt.close(fig)

    # 3. layerwise_audio_boundary_profiles.png
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4), sharex=True)
    for lname, pdict in aud_layer_profiles.items():
        axes[0].plot(t_ax, pdict["zero_centered"], lw=1.2, label=lname)
        axes[1].plot(t_ax, pdict["real_centered"], lw=1.2, label=lname)
    _shade_bw(axes[0], label=True)
    _shade_bw(axes[1], label=False)
    axes[0].set_title("Audio Encoder Zero-Input Centred RMS")
    axes[1].set_title("Audio Encoder Candidate-Audio Centred RMS")
    for ax in axes:
        ax.set_xlabel("Time Step (64 Hz)")
        ax.set_ylabel("Centred RMS")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7)
    fig.suptitle("CONF-003 Phase B: Layerwise Audio Encoder Profiles", fontsize=11)
    fig.tight_layout()
    fig.savefig(run_dir / "layerwise_audio_boundary_profiles.png", dpi=150)
    plt.close(fig)

    # 4. zero_eeg_temporal_ablation_accuracy.png
    fig, ax = plt.subplots(figsize=(9.5, 4.8))
    short_labels = [
        "Original",
        "Constant\nEEG",
        "EEG Edge\nSuppressed",
        "Centre-Only\nCropped",
        "EEG Edge\nOnly",
        "Audio Edge\nSuppressed",
        "Both Edges\nSuppressed",
    ]
    x = np.arange(len(short_labels))
    z_accs = [pooled_ablation[c]["coupling_only_acc"] for c in ZERO_ABLATION_CONDS]
    r_accs = [pooled_ablation[c]["coupling_only_acc"] for c in REAL_ABLATION_CONDS]
    ax.bar(x - 0.18, z_accs, width=0.36, label="Zero EEG")
    ax.bar(x + 0.18, r_accs, width=0.36, label="Real EEG")
    ax.axhline(0.25, color="gray", ls="--", lw=1.1, label="Chance (0.25)")
    ax.set_xticks(x)
    ax.set_xticklabels(short_labels, fontsize=8)
    ax.set_ylabel("Coupling-Only 4-Class Accuracy")
    ax.set_title("CONF-003 Phase C: Controlled Temporal-Region Coupling Ablations")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig(run_dir / "zero_eeg_temporal_ablation_accuracy.png", dpi=150)
    plt.close(fig)

    # 5. correlation_edge_vs_centre_contributions.png
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.4))
    cats = ["zero_eeg", "real_eeg"]
    cx = np.arange(len(cats))
    axes[0].bar(cx - 0.18, [pooled_corr_decomp[c]["mean_abs_N_edge"] for c in cats], width=0.36, label="|N_edge|")
    axes[0].bar(cx + 0.18, [pooled_corr_decomp[c]["mean_abs_N_center"] for c in cats], width=0.36, label="|N_center|")
    axes[0].set_xticks(cx)
    axes[0].set_xticklabels(["Zero EEG", "Real EEG"])
    axes[0].set_ylabel("Mean Absolute Correlation Numerator")
    axes[0].set_title("Unnormalized Numerator Magnitude")
    axes[0].legend(fontsize=8)
    axes[0].grid(alpha=0.3, axis="y")

    axes[1].bar(cx - 0.22, [pooled_corr_decomp[c]["full_attended_margin"] for c in cats], width=0.22, label="Full Margin")
    axes[1].bar(cx, [pooled_corr_decomp[c]["edge_part_attended_margin"] for c in cats], width=0.22, label="Edge Part")
    axes[1].bar(cx + 0.22, [pooled_corr_decomp[c]["center_part_attended_margin"] for c in cats], width=0.22, label="Centre Part")
    axes[1].set_xticks(cx)
    axes[1].set_xticklabels(["Zero EEG", "Real EEG"])
    axes[1].set_ylabel("Attended - Distractor Logit Margin")
    axes[1].set_title("Projected Coupling Margin Decomposition")
    axes[1].legend(fontsize=8)
    axes[1].grid(alpha=0.3, axis="y")
    fig.suptitle("CONF-003 Phase D: Edge vs Centre Correlation Contributions", fontsize=11)
    fig.tight_layout()
    fig.savefig(run_dir / "correlation_edge_vs_centre_contributions.png", dpi=150)
    plt.close(fig)

    # 6. original_vs_extended_context_profiles.png
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4), sharex=True)
    axes[0].plot(t_ax, ext_profiles["z0_orig_centered"], lw=1.4, label="Orig 640 Zero-EEG")
    axes[0].plot(t_ax, ext_profiles["z0_ext_centered"], lw=1.4, ls="--", label="Extended->Cropped 640 Zero-EEG")
    _shade_bw(axes[0], label=True)
    axes[0].set_title("Zero-EEG Centred RMS: Original vs Extended Context")
    axes[0].set_xlabel("Time Step (64 Hz)")
    axes[0].set_ylabel("Centred RMS")
    axes[0].legend(fontsize=8)
    axes[0].grid(alpha=0.3)

    axes[1].plot(t_ax, ext_profiles["aud_orig_centered"], lw=1.4, label="Orig 640 Audio")
    axes[1].plot(t_ax, ext_profiles["aud_ext_rf_centered"], lw=1.4, ls="--", label="Extended(Reflect)->Cropped 640 Audio")
    _shade_bw(axes[1], label=False)
    axes[1].set_title("Audio Centred RMS: Original vs Extended Context")
    axes[1].set_xlabel("Time Step (64 Hz)")
    axes[1].set_ylabel("Centred RMS")
    axes[1].legend(fontsize=8)
    axes[1].grid(alpha=0.3)
    fig.suptitle("CONF-003 Phase E: Extended-Context Boundary Diagnostic", fontsize=11)
    fig.tight_layout()
    fig.savefig(run_dir / "original_vs_extended_context_profiles.png", dpi=150)
    plt.close(fig)


def run_conf_003(args: argparse.Namespace) -> dict[str, Any]:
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
        f"conf003_temporal_artifact_{args.montage}_{args.ref_mode}_"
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

    temp_stat_rows: list[dict[str, Any]] = []
    layer_rows: list[dict[str, Any]] = []
    ablation_rows: list[dict[str, Any]] = []
    corr_rows: list[dict[str, Any]] = []
    ext_rows: list[dict[str, Any]] = []
    paired_fold_rows: list[dict[str, Any]] = []

    all_cond_names = (*ZERO_ABLATION_CONDS, *REAL_ABLATION_CONDS, *EXT_CONTEXT_CONDS)
    pooled_logits: dict[str, list[np.ndarray]] = {c: [] for c in all_cond_names}
    pooled_preds: dict[str, list[np.ndarray]] = {c: [] for c in all_cond_names}
    pooled_fold_accs: dict[str, list[float]] = {c: [] for c in all_cond_names}
    pooled_raw_scores_abs: dict[str, list[float]] = {c: [] for c in all_cond_names}
    pooled_labels: list[np.ndarray] = []
    pooled_groups: list[np.ndarray] = []
    pooled_subjects: list[np.ndarray] = []
    fold_weights: list[int] = []

    # Accumulators for exact pooled profiles & Phase A/D summaries
    phase_a_accum: dict[str, list[tuple[int, dict[str, Any]]]] = {
        k: [] for k in ("real_eeg", "zero_eeg", "shuffled_eeg", "candidate_audio")
    }
    phase_d_accum: dict[str, list[tuple[int, dict[str, Any]]]] = {"zero_eeg": [], "real_eeg": []}
    ext_prof_accum: dict[str, list[tuple[int, np.ndarray]]] = {
        k: [] for k in ("z0_orig_centered", "z0_ext_centered", "aud_orig_centered", "aud_ext_rf_centered")
    }
    first_eeg_layer_profiles: dict[str, dict[str, np.ndarray]] = {}
    first_aud_layer_profiles: dict[str, dict[str, np.ndarray]] = {}

    receptive_field_val = 0
    bw_val = 0
    n_time_val = 0
    ckpt_paths_used: list[str] = []
    max_param_drift = 0.0
    max_audio_inv_diff = 0.0
    max_spk_inv_diff = 0.0
    max_gn_verify_diff = 0.0

    for fold_info in folds:
        fold_num = int(fold_info["fold"])
        _, te_idx = get_official_split_windows(data, fold_info)

        ckpt_path = base_dir / f"fold_{fold_num:02d}.pt"
        if not ckpt_path.exists():
            raise FileNotFoundError(f"Missing Ref-B checkpoint: {ckpt_path}")
        ckpt_paths_used.append(str(ckpt_path))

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
        n_time_val = int(te_gpu.T)
        bw_val = resolve_boundary_width(n_time_val, receptive_field_val)

        enc = _encode_split_modalities(model, te_gpu, bw_ext=bw_val, seed=args.seed + fold_num)
        max_audio_inv_diff = max(max_audio_inv_diff, enc["audio_max_abs_diff"])
        max_spk_inv_diff = max(max_spk_inv_diff, enc["spk_of_slot_max_abs_diff"])

        z_real = enc["z_real"]
        z_zero = enc["z_zero"]
        z_shuf = enc["z_shuf"]
        z_zero_ext = enc["z_zero_ext"]
        z_real_ext = enc["z_real_ext"]
        a_orig = enc["a_orig"]
        a_ext_zp = enc["a_ext_zp"]
        a_ext_rf = enc["a_ext_rf"]
        y_te = enc["labels"]
        n_fold = len(y_te)

        fold_weights.append(n_fold)
        pooled_labels.append(y_te)
        pooled_groups.append(win_content[te_idx])
        pooled_subjects.append(win_subjects[te_idx])

        # Phase A: Temporal mean-centering analysis
        aud_stacked_np = torch.cat(a_orig, dim=0).detach().cpu().numpy()
        for m_key, arr_np in [
            ("real_eeg", z_real.detach().cpu().numpy()),
            ("zero_eeg", z_zero.detach().cpu().numpy()),
            ("shuffled_eeg", z_shuf.detach().cpu().numpy()),
            ("candidate_audio", aud_stacked_np),
        ]:
            st = compute_temporal_centering_stats(arr_np, receptive_field_val)
            phase_a_accum[m_key].append((arr_np.shape[0], st))
            temp_stat_rows.append({
                "fold": str(fold_num),
                "condition": m_key,
                **{k: v for k, v in st.items() if not k.endswith("_profile")},
            })

        # Phase B: Layer-by-layer zero-input investigation (EEG & Audio encoders)
        samp_eeg_r = enc["sample_eeg_real"]
        samp_eeg_z = torch.zeros_like(samp_eeg_r)
        eeg_lrows, eeg_lprofs = inspect_dilated_encoder_layers(
            model.e0_base.encoders["eeg"],
            samp_eeg_r,
            samp_eeg_z,
            proj=model.e0_base.projs["eeg"],
            modality_name="eeg",
        )
        samp_aud_r = enc["sample_aud_real"]
        samp_aud_z = torch.zeros_like(samp_aud_r)
        aud_lrows, aud_lprofs = inspect_dilated_encoder_layers(
            model.e0_base.audio_encoder,
            samp_aud_r,
            samp_aud_z,
            proj=None,
            modality_name="audio",
        )
        for lr in eeg_lrows + aud_lrows:
            if np.isfinite(lr["gn_manual_verify_max_diff"]):
                max_gn_verify_diff = max(max_gn_verify_diff, float(lr["gn_manual_verify_max_diff"]))
            layer_rows.append({"fold": fold_num, **lr})
        if not first_eeg_layer_profiles:
            first_eeg_layer_profiles = eeg_lprofs
            first_aud_layer_profiles = aud_lprofs

        # Phase C: Controlled temporal-region ablations (Zero EEG & Real EEG reference)
        head = model.e0_base.head
        a_edge_sup = [suppress_edges_with_center_mean(ak, bw_val) for ak in a_orig]
        a_cropped = [crop_to_center(ak, bw_val) for ak in a_orig]

        cond_specs: dict[str, tuple[torch.Tensor, list[torch.Tensor]]] = {
            "zero_original": (z_zero, a_orig),
            "zero_constant_eeg": (make_temporally_constant(z_zero), a_orig),
            "zero_eeg_edge_suppressed": (suppress_edges_with_center_mean(z_zero, bw_val), a_orig),
            "zero_center_only_cropped": (crop_to_center(z_zero, bw_val), a_cropped),
            "zero_eeg_edge_only": (keep_edges_only_constant_center(z_zero, bw_val), a_orig),
            "zero_audio_edge_suppressed": (z_zero, a_edge_sup),
            "zero_both_edge_suppressed": (suppress_edges_with_center_mean(z_zero, bw_val), a_edge_sup),
            "real_original": (z_real, a_orig),
            "real_constant_eeg": (make_temporally_constant(z_real), a_orig),
            "real_eeg_edge_suppressed": (suppress_edges_with_center_mean(z_real, bw_val), a_orig),
            "real_center_only_cropped": (crop_to_center(z_real, bw_val), a_cropped),
            "real_eeg_edge_only": (keep_edges_only_constant_center(z_real, bw_val), a_orig),
            "real_audio_edge_suppressed": (z_real, a_edge_sup),
            "real_both_edge_suppressed": (suppress_edges_with_center_mean(z_real, bw_val), a_edge_sup),
            "ext_zero_eeg_orig_audio": (z_zero_ext, a_orig),
            "orig_zero_eeg_ext_reflect_audio": (z_zero, a_ext_rf),
            "ext_zero_eeg_ext_zeropad_audio": (z_zero_ext, a_ext_zp),
            "ext_zero_eeg_ext_reflect_audio": (z_zero_ext, a_ext_rf),
            "ext_real_eeg_ext_reflect_audio": (z_real_ext, a_ext_rf),
        }

        fold_scores: dict[str, dict[str, Any]] = {}
        for cname, (b_in, a_in) in cond_specs.items():
            sc = score_coupling_condition(head, b_in, a_in, y_te)
            fold_scores[cname] = sc
            pooled_logits[cname].append(sc["couple_logits"])
            pooled_preds[cname].append(sc["preds"])
            pooled_fold_accs[cname].append(sc["coupling_only_acc"])
            pooled_raw_scores_abs[cname].append(sc["mean_abs_coupling_score"])

        # Verify Condition 2: exact mathematical zero in float64 (float32 CouplingHead.corr has ULP amplification when eps=1e-6)
        z_c64 = cond_specs["zero_constant_eeg"][0].double()
        w64 = head.w.weight.detach().double().view(1, -1)
        scale64 = float(head.log_tau.detach().double().exp().item())
        zc_c64 = z_c64 - z_c64.mean(dim=1, keepdim=True)
        dz64 = zc_c64.norm(dim=1, keepdim=True) + 1e-6
        s64 = torch.stack([
            (((zc_c64 / dz64) * ((ak.double() - ak.double().mean(dim=1, keepdim=True)) / ((ak.double() - ak.double().mean(dim=1, keepdim=True)).norm(dim=1, keepdim=True) + 1e-6))).sum(dim=1) * w64).sum(dim=1) * scale64
            for ak in a_orig
        ], dim=1)
        lg64 = s64 - s64.mean(dim=1, keepdim=True)
        max_const_lg_f64 = float(lg64.abs().max().item())
        assert max_const_lg_f64 <= 1e-8, f"zero_constant_eeg float64 couple_logits non-zero: {max_const_lg_f64:.3e}"
        max_const_lg_f32 = float(np.max(np.abs(fold_scores["zero_constant_eeg"]["couple_logits"])))
        logger.info("Fold %02d | zero_constant_eeg max|logit| f64=%.2e f32_ulp=%.2e", fold_num, max_const_lg_f64, max_const_lg_f32)

        z0_acc_f = fold_scores["zero_original"]["coupling_only_acc"]
        r0_acc_f = fold_scores["real_original"]["coupling_only_acc"]
        for cname in (*ZERO_ABLATION_CONDS, *REAL_ABLATION_CONDS):
            sc = fold_scores[cname]
            ablation_rows.append({
                "fold": str(fold_num),
                "condition": cname,
                "coupling_only_acc": sc["coupling_only_acc"],
                "coupling_logit_std": sc["coupling_logit_std"],
                "per_window_logit_std": sc["per_window_logit_std"],
                "coupling_logit_rms": sc["coupling_logit_rms"],
                "mean_abs_coupling_score": sc["mean_abs_coupling_score"],
                "mean_abs_coupling_logit": sc["mean_abs_coupling_logit"],
                "pred_slot_0": sc["pred_dist"][0],
                "pred_slot_1": sc["pred_dist"][1],
                "pred_slot_2": sc["pred_dist"][2],
                "pred_slot_3": sc["pred_dist"][3],
                "acc_diff_vs_zero_original": sc["coupling_only_acc"] - z0_acc_f,
                "acc_diff_vs_real_original": sc["coupling_only_acc"] - r0_acc_f,
            })

        # Phase D: Correlation numerator & margin contribution analysis
        for d_key, b_tensor in [("zero_eeg", z_zero), ("real_eeg", z_real)]:
            dc = decompose_coupling_correlations(head, b_tensor, a_orig, y_te, bw=bw_val)
            phase_d_accum[d_key].append((n_fold, dc))
            corr_rows.append({"fold": str(fold_num), "condition": d_key, **dc})

        # Phase E: Extended-context boundary test & GroupNorm central shift diagnostic
        z0_cent_diff = float(
            torch.sqrt(torch.mean((z_zero[:, bw_val : n_time_val - bw_val, :] - z_zero_ext[:, bw_val : n_time_val - bw_val, :]).double() ** 2)).item()
        ) if bw_val > 0 else 0.0
        aud_cent_diff = float(
            torch.sqrt(torch.mean((a_orig[0][:, bw_val : n_time_val - bw_val, :] - a_ext_rf[0][:, bw_val : n_time_val - bw_val, :]).double() ** 2)).item()
        ) if bw_val > 0 else 0.0
        st_z0_orig = compute_temporal_centering_stats(z_zero.detach().cpu().numpy(), receptive_field_val)
        st_z0_ext = compute_temporal_centering_stats(z_zero_ext.detach().cpu().numpy(), receptive_field_val)
        st_aud_orig = compute_temporal_centering_stats(a_orig[0].detach().cpu().numpy(), receptive_field_val)
        st_aud_ext = compute_temporal_centering_stats(a_ext_rf[0].detach().cpu().numpy(), receptive_field_val)

        ext_prof_accum["z0_orig_centered"].append((n_fold, st_z0_orig["centered_rms_profile"]))
        ext_prof_accum["z0_ext_centered"].append((n_fold, st_z0_ext["centered_rms_profile"]))
        ext_prof_accum["aud_orig_centered"].append((n_fold, st_aud_orig["centered_rms_profile"]))
        ext_prof_accum["aud_ext_rf_centered"].append((n_fold, st_aud_ext["centered_rms_profile"]))

        eeg_gn_orig = _measure_last_gn_std(model.e0_base.encoders["eeg"], samp_eeg_z)
        eeg_gn_ext = _measure_last_gn_std(
            model.e0_base.encoders["eeg"],
            extend_input_context(samp_eeg_z, bw_val, mode="zeros"),
        )
        aud_gn_orig = _measure_last_gn_std(model.e0_base.audio_encoder, samp_aud_r)
        aud_gn_ext = _measure_last_gn_std(
            model.e0_base.audio_encoder,
            extend_input_context(samp_aud_r, bw_val, mode="reflect"),
        )

        for ec_name in ("zero_original", "real_original", *EXT_CONTEXT_CONDS):
            sc = fold_scores[ec_name]
            ext_rows.append({
                "fold": str(fold_num),
                "condition": ec_name,
                "coupling_only_acc": sc["coupling_only_acc"],
                "coupling_logit_rms": sc["coupling_logit_rms"],
                "acc_diff_vs_zero_original": sc["coupling_only_acc"] - z0_acc_f,
                "z0_ext_cropped_centered_rms": st_z0_ext["centered_overall_rms"],
                "z0_interior_orig_vs_ext_rms_diff": z0_cent_diff,
                "aud_interior_orig_vs_ext_reflect_rms_diff": aud_cent_diff,
                "eeg_last_gn_std_orig": eeg_gn_orig,
                "eeg_last_gn_std_ext": eeg_gn_ext,
                "aud_last_gn_std_orig": aud_gn_orig,
                "aud_last_gn_std_ext": aud_gn_ext,
            })

        # Per-fold paired comparison rows
        for pc_name in PHASE_F_COMPARE_CONDS:
            sc = fold_scores[pc_name]
            paired_fold_rows.append({
                "scope": f"fold_{fold_num:02d}",
                "condition": pc_name,
                "reference": "zero_original",
                "coupling_only_acc": sc["coupling_only_acc"],
                "delta_acc": sc["coupling_only_acc"] - z0_acc_f,
                "delta_acc_ci_low": float("nan"),
                "delta_acc_ci_high": float("nan"),
                "coupling_logit_rms": sc["coupling_logit_rms"],
                "delta_logit_rms": sc["coupling_logit_rms"] - fold_scores["zero_original"]["coupling_logit_rms"],
                "delta_abs_logit_ci_low": float("nan"),
                "delta_abs_logit_ci_high": float("nan"),
                "n_groups": int(len(np.unique(win_content[te_idx]))),
            })

        drift = assert_model_parameters_unchanged(model, param_snap, atol=0.0)
        max_param_drift = max(max_param_drift, drift)
        logger.info(
            "Fold %02d | z0_orig=%.4f z0_eeg_sup=%.4f z0_aud_sup=%.4f z0_both_sup=%.4f z0_cent=%.4f | real_orig=%.4f real_cent=%.4f",
            fold_num,
            z0_acc_f,
            fold_scores["zero_eeg_edge_suppressed"]["coupling_only_acc"],
            fold_scores["zero_audio_edge_suppressed"]["coupling_only_acc"],
            fold_scores["zero_both_edge_suppressed"]["coupling_only_acc"],
            fold_scores["zero_center_only_cropped"]["coupling_only_acc"],
            r0_acc_f,
            fold_scores["real_center_only_cropped"]["coupling_only_acc"],
        )

    # Pooled aggregations across outer-test folds
    all_y = np.concatenate(pooled_labels, axis=0)
    all_g = np.concatenate(pooled_groups, axis=0)
    all_s = np.concatenate(pooled_subjects, axis=0)

    # Pooled Phase A stats & profiles
    pooled_phase_a: dict[str, dict[str, Any]] = {}
    pooled_profiles_fig: dict[str, dict[str, np.ndarray]] = {}
    profile_csv_rows: list[dict[str, Any]] = []

    for m_key, items in phase_a_accum.items():
        tot_n = sum(w for w, _ in items)
        first_st = items[0][1]

        def _w_rms(field: str) -> float:
            vals = [w * (st[field] ** 2) for w, st in items]
            return float(np.sqrt(sum(vals) / max(1, tot_n)))

        def _w_mean(field: str) -> float:
            return float(sum(w * st[field] for w, st in items) / max(1, tot_n))

        c_edge = _w_rms("centered_edge_rms") if np.isfinite(first_st["centered_edge_rms"]) else float("nan")
        c_cent = _w_rms("centered_center_rms") if np.isfinite(first_st["centered_center_rms"]) else float("nan")
        c_b2c = float(c_edge / c_cent) if (np.isfinite(c_cent) and c_cent > 1e-15) else (0.0 if (np.isfinite(c_edge) and c_edge <= 1e-15) else float("nan"))

        # Exact energy fractions weighted by total centred energy per fold
        tot_e_list = [w * (st["centered_overall_rms"] ** 2) for w, st in items]
        tot_e = sum(tot_e_list)
        if tot_e > 1e-24 and all(np.isfinite(st["centered_edge_energy_fraction"]) for _, st in items):
            edge_frac = float(sum(te * st["centered_edge_energy_fraction"] for te, (_, st) in zip(tot_e_list, items)) / tot_e)
            cent_frac = float(sum(te * st["centered_center_energy_fraction"] for te, (_, st) in zip(tot_e_list, items)) / tot_e)
        else:
            edge_frac, cent_frac = float("nan"), float("nan")

        p_raw = np.sqrt(sum(w * (st["raw_rms_profile"] ** 2) for w, st in items) / max(1, tot_n))
        p_cent = np.sqrt(sum(w * (st["centered_rms_profile"] ** 2) for w, st in items) / max(1, tot_n))
        pw_raw = sum(w * st["per_window_avg_raw_rms_profile"] for w, st in items) / max(1, tot_n)
        pw_cent = sum(w * st["per_window_avg_centered_rms_profile"] for w, st in items) / max(1, tot_n)

        pooled_row = {
            "fold": "pooled",
            "condition": m_key,
            "receptive_field": receptive_field_val,
            "boundary_width": bw_val,
            "n_time": n_time_val,
            "nominal_edge_proportion": first_st["nominal_edge_proportion"],
            "raw_overall_rms": _w_rms("raw_overall_rms"),
            "raw_temporal_std": _w_mean("raw_temporal_std"),
            "mean_temporal_embedding_rms": _w_rms("mean_temporal_embedding_rms"),
            "mean_temporal_embedding_abs": _w_mean("mean_temporal_embedding_abs"),
            "centered_overall_rms": _w_rms("centered_overall_rms"),
            "centered_temporal_std": _w_mean("centered_temporal_std"),
            "centered_first_edge_rms": _w_rms("centered_first_edge_rms"),
            "centered_last_edge_rms": _w_rms("centered_last_edge_rms"),
            "centered_edge_rms": c_edge,
            "centered_center_rms": c_cent,
            "centered_boundary_to_center_rms_ratio": c_b2c,
            "centered_edge_energy_fraction": edge_frac,
            "centered_center_energy_fraction": cent_frac,
        }
        temp_stat_rows.append(pooled_row)
        pooled_phase_a[m_key] = pooled_row
        pooled_profiles_fig[m_key] = {"raw": p_raw, "centered": p_cent}

        for t_i in range(len(p_raw)):
            is_b = int(bw_val > 0 and (t_i < bw_val or t_i >= len(p_raw) - bw_val))
            profile_csv_rows.append({
                "condition": m_key,
                "t_idx": t_i,
                "is_boundary": is_b,
                "raw_rms": float(p_raw[t_i]),
                "centered_rms": float(p_cent[t_i]),
                "per_window_avg_raw_rms": float(pw_raw[t_i]),
                "per_window_avg_centered_rms": float(pw_cent[t_i]),
            })

    # Pooled Phase C & E summaries
    pooled_cond_summary: dict[str, dict[str, Any]] = {}
    for cname in all_cond_names:
        lg_all = np.concatenate(pooled_logits[cname], axis=0)
        preds = np.concatenate(pooled_preds[cname], axis=0)
        pooled_acc = float(np.mean(preds == all_y))
        weighted_acc = float(np.average(pooled_fold_accs[cname], weights=fold_weights))
        assert abs(pooled_acc - weighted_acc) <= 1e-12, (
            f"Pooled vs weighted fold acc mismatch for {cname}: {pooled_acc:.6f} vs {weighted_acc:.6f}"
        )
        k_cands = lg_all.shape[1]
        raw_abs = float(sum(w * v for w, v in zip(fold_weights, pooled_raw_scores_abs[cname])) / max(1, sum(fold_weights)))
        pooled_cond_summary[cname] = {
            "coupling_only_acc": pooled_acc,
            "coupling_logit_std": float(np.std(lg_all)),
            "per_window_logit_std": float(np.mean(np.std(lg_all, axis=1))),
            "coupling_logit_rms": float(np.sqrt(np.mean(lg_all ** 2))),
            "mean_abs_coupling_score": raw_abs,
            "mean_abs_coupling_logit": float(np.mean(np.abs(lg_all))),
            "pred_dist": [float(np.mean(preds == k)) for k in range(k_cands)],
            "couple_logits": lg_all,
            "preds": preds,
        }

    z0_pool_acc = pooled_cond_summary["zero_original"]["coupling_only_acc"]
    r0_pool_acc = pooled_cond_summary["real_original"]["coupling_only_acc"]
    for cname in (*ZERO_ABLATION_CONDS, *REAL_ABLATION_CONDS):
        sc = pooled_cond_summary[cname]
        ablation_rows.append({
            "fold": "pooled",
            "condition": cname,
            "coupling_only_acc": sc["coupling_only_acc"],
            "coupling_logit_std": sc["coupling_logit_std"],
            "per_window_logit_std": sc["per_window_logit_std"],
            "coupling_logit_rms": sc["coupling_logit_rms"],
            "mean_abs_coupling_score": sc["mean_abs_coupling_score"],
            "mean_abs_coupling_logit": sc["mean_abs_coupling_logit"],
            "pred_slot_0": sc["pred_dist"][0],
            "pred_slot_1": sc["pred_dist"][1],
            "pred_slot_2": sc["pred_dist"][2],
            "pred_slot_3": sc["pred_dist"][3],
            "acc_diff_vs_zero_original": sc["coupling_only_acc"] - z0_pool_acc,
            "acc_diff_vs_real_original": sc["coupling_only_acc"] - r0_pool_acc,
        })

    # Pooled Phase D
    pooled_phase_d: dict[str, dict[str, Any]] = {}
    for d_key, items in phase_d_accum.items():
        tot_n = sum(w for w, _ in items)
        keys = list(items[0][1].keys())
        agg_d: dict[str, Any] = {}
        for fk in keys:
            if fk.endswith("_max_diff"):
                agg_d[fk] = float(max(dc[fk] for _, dc in items))
            elif fk.endswith("_rms"):
                agg_d[fk] = float(np.sqrt(sum(w * (dc[fk] ** 2) for w, dc in items) / max(1, tot_n)))
            else:
                agg_d[fk] = float(sum(w * dc[fk] for w, dc in items) / max(1, tot_n))
        pooled_phase_d[d_key] = agg_d
        corr_rows.append({"fold": "pooled", "condition": d_key, **agg_d})

    # Pooled Phase E profiles & rows
    tot_n_all = max(1, sum(fold_weights))
    pooled_ext_profiles = {
        k: np.sqrt(sum(w * (prof ** 2) for w, prof in plist) / tot_n_all)
        for k, plist in ext_prof_accum.items()
    }
    for ec_name in ("zero_original", "real_original", *EXT_CONTEXT_CONDS):
        sc = pooled_cond_summary[ec_name]
        sub_rows = [r for r in ext_rows if r["condition"] == ec_name]
        ext_rows.append({
            "fold": "pooled",
            "condition": ec_name,
            "coupling_only_acc": sc["coupling_only_acc"],
            "coupling_logit_rms": sc["coupling_logit_rms"],
            "acc_diff_vs_zero_original": sc["coupling_only_acc"] - z0_pool_acc,
            "z0_ext_cropped_centered_rms": float(np.mean([r["z0_ext_cropped_centered_rms"] for r in sub_rows])),
            "z0_interior_orig_vs_ext_rms_diff": float(np.mean([r["z0_interior_orig_vs_ext_rms_diff"] for r in sub_rows])),
            "aud_interior_orig_vs_ext_reflect_rms_diff": float(np.mean([r["aud_interior_orig_vs_ext_reflect_rms_diff"] for r in sub_rows])),
            "eeg_last_gn_std_orig": float(np.mean([r["eeg_last_gn_std_orig"] for r in sub_rows])),
            "eeg_last_gn_std_ext": float(np.mean([r["eeg_last_gn_std_ext"] for r in sub_rows])),
            "aud_last_gn_std_orig": float(np.mean([r["aud_last_gn_std_orig"] for r in sub_rows])),
            "aud_last_gn_std_ext": float(np.mean([r["aud_last_gn_std_ext"] for r in sub_rows])),
        })

    # Phase F: Pooled content-group bootstrap intervals & subject effects
    ref_z0_corr = (pooled_cond_summary["zero_original"]["preds"] == all_y).astype(np.float64)
    ref_z0_abs_lg = np.mean(np.abs(pooled_cond_summary["zero_original"]["couple_logits"]), axis=1)
    pooled_bootstrap_summary: list[dict[str, Any]] = []

    for pc_name in PHASE_F_COMPARE_CONDS:
        sc = pooled_cond_summary[pc_name]
        c_corr = (sc["preds"] == all_y).astype(np.float64)
        c_abs_lg = np.mean(np.abs(sc["couple_logits"]), axis=1)
        b_acc = paired_delta_group_bootstrap(c_corr, ref_z0_corr, all_g, n_boot=args.n_boot, seed=args.seed)
        b_lg = paired_delta_group_bootstrap(c_abs_lg, ref_z0_abs_lg, all_g, n_boot=args.n_boot, seed=args.seed + 17)
        row = {
            "scope": "pooled_group_bootstrap",
            "condition": pc_name,
            "reference": "zero_original",
            "coupling_only_acc": sc["coupling_only_acc"],
            "delta_acc": b_acc["delta"],
            "delta_acc_ci_low": b_acc["ci_low"],
            "delta_acc_ci_high": b_acc["ci_high"],
            "coupling_logit_rms": sc["coupling_logit_rms"],
            "delta_logit_rms": sc["coupling_logit_rms"] - pooled_cond_summary["zero_original"]["coupling_logit_rms"],
            "delta_abs_logit_ci_low": b_lg["ci_low"],
            "delta_abs_logit_ci_high": b_lg["ci_high"],
            "n_groups": b_acc["n_groups"],
        }
        paired_fold_rows.append(row)
        pooled_bootstrap_summary.append(row)

    # Also compare real_center_only_cropped & real_both_edge_suppressed against real_original
    ref_r0_corr = (pooled_cond_summary["real_original"]["preds"] == all_y).astype(np.float64)
    ref_r0_abs_lg = np.mean(np.abs(pooled_cond_summary["real_original"]["couple_logits"]), axis=1)
    for rc_name in ("real_eeg_edge_suppressed", "real_audio_edge_suppressed", "real_both_edge_suppressed", "real_center_only_cropped", "ext_real_eeg_ext_reflect_audio"):
        sc = pooled_cond_summary[rc_name]
        c_corr = (sc["preds"] == all_y).astype(np.float64)
        c_abs_lg = np.mean(np.abs(sc["couple_logits"]), axis=1)
        b_acc = paired_delta_group_bootstrap(c_corr, ref_r0_corr, all_g, n_boot=args.n_boot, seed=args.seed + 31)
        b_lg = paired_delta_group_bootstrap(c_abs_lg, ref_r0_abs_lg, all_g, n_boot=args.n_boot, seed=args.seed + 47)
        row = {
            "scope": "pooled_group_bootstrap",
            "condition": rc_name,
            "reference": "real_original",
            "coupling_only_acc": sc["coupling_only_acc"],
            "delta_acc": b_acc["delta"],
            "delta_acc_ci_low": b_acc["ci_low"],
            "delta_acc_ci_high": b_acc["ci_high"],
            "coupling_logit_rms": sc["coupling_logit_rms"],
            "delta_logit_rms": sc["coupling_logit_rms"] - pooled_cond_summary["real_original"]["coupling_logit_rms"],
            "delta_abs_logit_ci_low": b_lg["ci_low"],
            "delta_abs_logit_ci_high": b_lg["ci_high"],
            "n_groups": b_acc["n_groups"],
        }
        paired_fold_rows.append(row)
        pooled_bootstrap_summary.append(row)

    subject_rows: list[dict[str, Any]] = []
    subj_conds = (
        "real_original",
        "zero_original",
        "zero_constant_eeg",
        "zero_eeg_edge_suppressed",
        "zero_center_only_cropped",
        "zero_eeg_edge_only",
        "zero_audio_edge_suppressed",
        "zero_both_edge_suppressed",
        "ext_zero_eeg_ext_reflect_audio",
        "real_center_only_cropped",
    )
    for sid in sorted(np.unique(all_s).tolist()):
        mask = all_s == sid
        n_sw = int(np.sum(mask))
        z0_s_acc = float(np.mean(pooled_cond_summary["zero_original"]["preds"][mask] == all_y[mask]))
        r0_s_acc = float(np.mean(pooled_cond_summary["real_original"]["preds"][mask] == all_y[mask]))
        for cname in subj_conds:
            sc = pooled_cond_summary[cname]
            s_acc = float(np.mean(sc["preds"][mask] == all_y[mask]))
            s_rms = float(np.sqrt(np.mean(sc["couple_logits"][mask] ** 2)))
            subject_rows.append({
                "subject": int(sid),
                "n_windows": n_sw,
                "condition": cname,
                "coupling_only_acc": s_acc,
                "coupling_logit_rms": s_rms,
                "delta_acc_vs_zero_original": s_acc - z0_s_acc,
                "delta_acc_vs_real_original": s_acc - r0_s_acc,
            })

    # Save all required CSVs
    _write_csv(run_dir / "temporal_embedding_statistics.csv", temp_stat_rows)
    _write_csv(run_dir / "temporal_embedding_profiles.csv", profile_csv_rows)
    _write_csv(run_dir / "layerwise_zero_input_activations.csv", layer_rows)
    _write_csv(run_dir / "temporal_ablation_metrics.csv", ablation_rows)
    _write_csv(run_dir / "correlation_region_contributions.csv", corr_rows)
    _write_csv(run_dir / "extended_context_metrics.csv", ext_rows)
    _write_csv(run_dir / "paired_fold_comparisons.csv", paired_fold_rows)
    _write_csv(run_dir / "subject_effects.csv", subject_rows)

    meta_out = {
        "run_id": run_id,
        "experiment": "CONF-003",
        "montage": args.montage,
        "ref_mode": args.ref_mode,
        "split_mode": args.split_mode,
        "window_sec": args.window_sec,
        "hop_sec": args.hop_sec,
        "seed": args.seed,
        "n_boot": args.n_boot,
        "base_dir": str(base_dir),
        "checkpoints_evaluated": ckpt_paths_used,
        "receptive_field": receptive_field_val,
        "boundary_width": bw_val,
        "n_time": n_time_val,
        "nominal_edge_proportion": float(2 * bw_val) / float(max(1, n_time_val)),
        "frozen_param_max_abs_drift": max_param_drift,
        "audio_invariance_max_abs_diff": max_audio_inv_diff,
        "spk_of_slot_invariance_max_abs_diff": max_spk_inv_diff,
        "groupnorm_manual_verify_max_diff": max_gn_verify_diff,
        "pytorch_groupnorm_behavior": "Joint population mean and variance (unbiased=False) across (C // num_groups, T) per sample and group.",
        "hf_revision_pinned": PINNED_REVISION,
        "audio_only_probe": probe,
        "elapsed_sec": round(time.time() - t_start, 2),
        "env": collect_environment_metadata(str(REPO_ROOT)),
    }
    (run_dir / "experiment_metadata.json").write_text(json.dumps(meta_out, indent=2), encoding="utf-8")

    clean_ablation_summary = {
        k: {sk: sv for sk, sv in v.items() if sk not in ("couple_logits", "preds")}
        for k, v in pooled_cond_summary.items()
    }
    summary = {
        "run_dir": str(run_dir),
        "metadata": meta_out,
        "phase_a_temporal_centering": pooled_phase_a,
        "phase_c_and_e_pooled_conditions": clean_ablation_summary,
        "phase_d_correlation_decomposition": pooled_phase_d,
        "phase_f_group_bootstrap": pooled_bootstrap_summary,
    }
    (run_dir / "forensic_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    _generate_conf003_figures(
        run_dir=run_dir,
        bw=bw_val,
        receptive_field=receptive_field_val,
        pooled_profiles=pooled_profiles_fig,
        eeg_layer_profiles=first_eeg_layer_profiles,
        aud_layer_profiles=first_aud_layer_profiles,
        pooled_ablation=clean_ablation_summary,
        pooled_corr_decomp=pooled_phase_d,
        ext_profiles=pooled_ext_profiles,
    )

    z0_pa = pooled_phase_a["zero_eeg"]
    r0_pa = pooled_phase_a["real_eeg"]
    au_pa = pooled_phase_a["candidate_audio"]
    z0_pd = pooled_phase_d["zero_eeg"]
    r0_pd = pooled_phase_d["real_eeg"]

    report_lines = [
        "# CONF-003: EEG Zero-Input Temporal Artifact Attribution Report",
        "",
        "## 1. Observed Results (Exploratory Pooled Across Evaluated Within-Subject Folds)",
        "",
        "### Phase A: Raw vs Temporally Mean-Centred Embedding Statistics",
        f"- Encoder receptive field: `{receptive_field_val}` (`boundary_width = {bw_val}`, window `T = {n_time_val}`, nominal boundary share `{z0_pa['nominal_edge_proportion']:.4%}`).",
        f"- **Zero EEG (`Z0`)**: raw overall RMS=`{z0_pa['raw_overall_rms']:.4f}`, constant temporal-mean RMS=`{z0_pa['mean_temporal_embedding_rms']:.4f}`, **centred overall RMS=`{z0_pa['centered_overall_rms']:.4f}`**, centred edge RMS=`{z0_pa['centered_edge_rms']:.4f}`, centred centre RMS=`{z0_pa['centered_center_rms']:.6f}`, **centred edge energy fraction=`{z0_pa['centered_edge_energy_fraction']:.4%}`** (`1.0 - edge = {z0_pa['centered_center_energy_fraction']:.4%}`).",
        f"- **Real EEG**: raw overall RMS=`{r0_pa['raw_overall_rms']:.4f}`, centred overall RMS=`{r0_pa['centered_overall_rms']:.4f}`, centred edge RMS=`{r0_pa['centered_edge_rms']:.4f}`, centred centre RMS=`{r0_pa['centered_center_rms']:.4f}`, centred edge energy fraction=`{r0_pa['centered_edge_energy_fraction']:.4%}`.",
        f"- **Candidate Audio**: raw overall RMS=`{au_pa['raw_overall_rms']:.4f}`, centred overall RMS=`{au_pa['centered_overall_rms']:.4f}`, centred edge RMS=`{au_pa['centered_edge_rms']:.4f}`, centred centre RMS=`{au_pa['centered_center_rms']:.4f}`, centred edge energy fraction=`{au_pa['centered_edge_energy_fraction']:.4%}`.",
        "",
        "### Phase C & E: Controlled Temporal-Region and Extended-Context Coupling Ablations",
        "| Condition | Coupling-Only Acc | Logit RMS | Mean |Score| | Delta vs Zero Orig | Delta vs Real Orig |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for cname in (*ZERO_ABLATION_CONDS, *REAL_ABLATION_CONDS, *EXT_CONTEXT_CONDS):
        sc = clean_ablation_summary[cname]
        report_lines.append(
            f"| `{cname}` | `{sc['coupling_only_acc']:.4f}` | `{sc['coupling_logit_rms']:.4f}` | "
            f"`{sc['mean_abs_coupling_score']:.4f}` | `{sc['coupling_only_acc'] - z0_pool_acc:+.4f}` | "
            f"`{sc['coupling_only_acc'] - r0_pool_acc:+.4f}` |"
        )

    report_lines += [
        "",
        "### Phase D: Exact Pearson Numerator & Margin Decomposition (Original Full-Window Denominator)",
        f"- **Zero EEG**: numerator additivity max diff=`{z0_pd['numerator_additivity_max_diff']:.2e}`, `|N_edge|`=`{z0_pd['mean_abs_N_edge']:.4f}`, `|N_center|`=`{z0_pd['mean_abs_N_center']:.6f}`, edge numerator share=`{z0_pd['edge_abs_numerator_share']:.4%}`, full attended margin=`{z0_pd['full_attended_margin']:+.4f}` (edge part=`{z0_pd['edge_part_attended_margin']:+.4f}`, centre part=`{z0_pd['center_part_attended_margin']:+.6f}`), edge-part acc=`{z0_pd['edge_part_only_acc']:.4f}`, centre-part acc=`{z0_pd['center_part_only_acc']:.4f}`.",
        f"- **Real EEG**: numerator additivity max diff=`{r0_pd['numerator_additivity_max_diff']:.2e}`, `|N_edge|`=`{r0_pd['mean_abs_N_edge']:.4f}`, `|N_center|`=`{r0_pd['mean_abs_N_center']:.4f}`, edge numerator share=`{r0_pd['edge_abs_numerator_share']:.4%}`, full attended margin=`{r0_pd['full_attended_margin']:+.4f}` (edge part=`{r0_pd['edge_part_attended_margin']:+.4f}`, centre part=`{r0_pd['center_part_attended_margin']:+.4f}`), edge-part acc=`{r0_pd['edge_part_only_acc']:.4f}`, centre-part acc=`{r0_pd['center_part_only_acc']:.4f}`.",
        "",
        "## 2. Directly Demonstrated Mechanisms",
        f"1. **Constant offset removal by `CouplingHead`:** `zero_constant_eeg` yields coupling-logit RMS=`{clean_ablation_summary['zero_constant_eeg']['coupling_logit_rms']:.2e}` and deterministic tie-breaking accuracy=`{clean_ablation_summary['zero_constant_eeg']['coupling_only_acc']:.4f}`, confirming constant per-channel embedding offsets cannot produce coupling.",
        f"2. **PyTorch `GroupNorm` reduction verification:** Layerwise inspection verified PyTorch `GroupNorm` computes joint population mean/variance (`unbiased=False`) over `(C // num_groups, T)` (`max_abs_diff = {max_gn_verify_diff:.2e}`), which preserves temporal constancy in the unpadded interior of `Z0` while slightly coupling global scale to boundary statistics (`extended_context_metrics.csv`).",
        f"3. **Paired edge-suppression attribution:** Comparing `zero_eeg_edge_suppressed` (`{clean_ablation_summary['zero_eeg_edge_suppressed']['coupling_only_acc']:.4f}`, logit RMS=`{clean_ablation_summary['zero_eeg_edge_suppressed']['coupling_logit_rms']:.4f}`), `zero_audio_edge_suppressed` (`{clean_ablation_summary['zero_audio_edge_suppressed']['coupling_only_acc']:.4f}`, logit RMS=`{clean_ablation_summary['zero_audio_edge_suppressed']['coupling_logit_rms']:.4f}`), `zero_center_only_cropped` (`{clean_ablation_summary['zero_center_only_cropped']['coupling_only_acc']:.4f}`), and `zero_eeg_edge_only` (`{clean_ablation_summary['zero_eeg_edge_only']['coupling_only_acc']:.4f}`) against `zero_original` (`{z0_pool_acc:.4f}`) directly establishes the respective necessity and sufficiency of EEG vs audio boundary regions.",
        f"4. **Frozen invariance & parameter integrity:** Model parameter drift=`{max_param_drift:.2e}`, audio invariance max diff=`{max_audio_inv_diff:.2e}`, `spk_of_slot` invariance max diff=`{max_spk_inv_diff:.2e}`.",
        "",
        "## 3. Supported Hypotheses",
        f"- **Real EEG interior vs boundary contribution:** Under genuine EEG, `real_center_only_cropped` achieves `{clean_ablation_summary['real_center_only_cropped']['coupling_only_acc']:.4f}` (vs `real_original` `{r0_pool_acc:.4f}` and `zero_center_only_cropped` `{clean_ablation_summary['zero_center_only_cropped']['coupling_only_acc']:.4f}`), quantifying how much true cortical-audio coupling survives in the central `{n_time_val - 2 * bw_val}` samples when boundary positions are excluded.",
        "",
        "## 4. Unresolved Hypotheses & Methodological Limitations",
        "- **Within-subject listener sharing:** All 5 official `within` folds share the same 16 listeners across folds; per-subject effects (`subject_effects.csv`) and content-group (`tid`) bootstrap intervals (`paired_fold_comparisons.csv`) are exploratory and assume independent content groups despite repeated listeners.",
        "- **Stimulus-envelope cue origin:** While CONF-003 isolates the exact encoder temporal regions responsible for zero-EEG coupling, why the attended audio stream exhibits systematic temporal differences relative to distractors at those positions reflects properties of the candidate audio streams rather than EEG.",
        "- **Confidence-aware prediction limitation:** CONF-003 is a representation-attribution diagnostic on frozen `Ref-B`; post-hoc confidence scoring remains unsuitable as a corruption detector (`CONF-002` Real-vs-Corrupted AUROC ~`0.53`).",
    ]
    (run_dir / "CONF_003_TEMPORAL_ARTIFACT_REPORT.md").write_text("\n".join(report_lines), encoding="utf-8")

    logger.info("DONE CONF-003 | out=%s", run_dir)
    return summary


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="CONF-003: EEG zero-input temporal artifact attribution and coupling analysis"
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
    run_conf_003(parse_args())
