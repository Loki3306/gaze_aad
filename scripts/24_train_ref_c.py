"""Train Ref-C (boundary-free centre-cropped EEG-only AAD) with full anti-cheating audit.

Trains RefCAADModel on the official 5 within-subject folds (temporal_6ch_fc_cp,
good_subset_car, 10s window / 5s hop), saves checkpoints to outputs/ref_c_*,
and runs the complete anti-cheating audit battery (Evaluator, pathway decomposition,
zero_eeg, shuffled_eeg, mismatched_audio, zero_brain_emb, audio-only probe,
and per-subject breakdown across all 16 listeners).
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
from src.data.causal_dataset_builder import build_causal_mode_b_dataset
from src.data.maestro_builder import build_eeg_subset_dataset
from src.evaluation.boundary_free_coupling import compute_file_sha256, verify_pooled_fold_consistency
from src.evaluation.confidence_forensics import compute_pathway_metrics
from src.evaluation.error_audit import (
    build_error_audit_tables,
    compute_within_trial_window_positions,
    format_error_audit_markdown,
)
from src.evaluation.maestro_evaluator import Evaluator
from src.evaluation.temporal_artifact_analysis import (
    assert_model_parameters_unchanged,
    paired_delta_group_bootstrap,
    snapshot_model_parameters,
    verify_intervention_invariance,
)
from src.evaluation.information_screen import compute_prob_metrics
from src.evaluation.temporal_position_analysis import (
    build_temporal_position_analysis,
    format_temporal_position_markdown,
)
from src.models.ref_c_aad import VALID_EEG_BACKBONES, RefCAADModel
from src.models.wave1_aad import audio_only_probe_multiview, make_multiview_candidate_bank
from src.training.crossfit_distill import (
    build_content_disjoint_inner_folds,
    compute_distill_config_fingerprint,
    compute_kl_distillation_loss,
    load_and_verify_oof_teacher_targets,
    save_oof_teacher_targets,
)
from src.training.wave1_losses import wave1_total_loss
from src.preprocessing.audio_preprocessing import audio_only_probe, make_candidate_bank
from src.preprocessing.multiband_audio import (
    audio_only_probe_multiband,
    make_multiband_candidate_bank,
)
from src.preprocessing.montage import resolve_montage_channels
from src.preprocessing.windowing import (
    SubjectBatchSampler,
    carve_inner_val_content,
    content_per_window,
    get_official_split_windows,
    subject_per_window,
)
from src.splits.official_split_loader import load_within_splits
from src.utils.logging import get_logger
from src.utils.reproducibility import collect_environment_metadata, set_seed

logger = get_logger("train_ref_c")

AUDIT_INTERVENTIONS: tuple[str, ...] = (
    "real_eeg",
    "zero_eeg",
    "shuffled_eeg",
    "same_subj_diff_trial",
    "time_shift",
    "mismatched_audio",
    "zero_brain_emb",
)


def _load_h12():
    p = REPO_ROOT / "scripts" / "12_run_official_benchmark.py"
    spec = importlib.util.spec_from_file_location("official_benchmark_12_rc", p)
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(mod)
    return mod


def _load_h16():
    p = REPO_ROOT / "scripts" / "16_run_wave1_experiments.py"
    spec = importlib.util.spec_from_file_location("wave1_experiments_16_rc", p)
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(mod)
    return mod


def _load_h17():
    p = REPO_ROOT / "scripts" / "17_run_e7_e8_residual.py"
    spec = importlib.util.spec_from_file_location("e7_e8_residual_17_rc", p)
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(mod)
    return mod


LAG_SWEEP_MS: tuple[int, ...] = (0, 50, 100, 150, 200, 250, 300, 400)


def _compute_trial_aggregated_accuracy(
    fused_logits: np.ndarray,
    couple_logits: np.ndarray,
    spk_of_slot: np.ndarray,
    labels: np.ndarray,
    trial_ids: np.ndarray,
) -> dict[str, float]:
    """Un-permute slot logits per window to canonical speaker IDs and sum per trial_id."""
    n_win = fused_logits.shape[0]
    row_idx = np.arange(n_win)[:, None]
    can_fused = np.zeros_like(fused_logits)
    can_couple = np.zeros_like(couple_logits)
    can_fused[row_idx, spk_of_slot] = fused_logits
    can_couple[row_idx, spk_of_slot] = couple_logits
    can_true = spk_of_slot[np.arange(n_win), labels]

    uniq_t = np.unique(trial_ids)
    fused_ok, couple_ok = 0, 0
    for tid in uniq_t:
        m = trial_ids == tid
        t_true = int(can_true[m][0])
        if int(np.argmax(can_fused[m].sum(axis=0))) == t_true:
            fused_ok += 1
        if int(np.argmax(can_couple[m].sum(axis=0))) == t_true:
            couple_ok += 1
    n_t = max(len(uniq_t), 1)
    return {
        "trial_fused_acc": float(fused_ok / n_t),
        "trial_couple_acc": float(couple_ok / n_t),
        "n_trials": int(len(uniq_t)),
    }


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def _module_grad_norm(modules: list[torch.nn.Module | None]) -> float:
    sq = 0.0
    for mod in modules:
        if mod is None:
            continue
        for p in mod.parameters():
            if p.grad is not None:
                g = p.grad.detach()
                sq += float(torch.sum(g * g).item())
    return float(sq ** 0.5)


def _run_ref_c_epoch(
    model: RefCAADModel,
    tr_gpu: Any,
    sampler: SubjectBatchSampler,
    optimizer: torch.optim.Optimizer,
    lambda_nce: float = 0.0,
    lambda_rank: float = 0.0,
    nce_tau: float = 1.0,
    rank_margin: float = 0.5,
    w_aux: float = 0.3,
    w_adv: float = 0.3,
    loss_mode: str = "L1",
    tr_teacher_logits: torch.Tensor | None = None,
    lambda_distill: float = 0.0,
    distill_temperature: float = 2.0,
) -> dict[str, float]:
    model.train(True)
    loss_keys = ("total", "task", "aux", "clip", "null", "vic", "adv", "within_nce", "hard_rank", "distill")
    loss_sums: dict[str, float] = {k: 0.0 for k in loss_keys}
    grad_sums: dict[str, float] = {
        "grad_norm_total": 0.0,
        "grad_norm_eeg_encoder": 0.0,
        "grad_norm_audio_encoder": 0.0,
        "grad_norm_coupling_head": 0.0,
        "grad_norm_spatial_head": 0.0,
        "grad_norm_adversary": 0.0,
    }
    nb = 0
    tr_trial_id = getattr(tr_gpu, "trial_id", None)
    use_amp = tr_gpu.device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    n_batches = len(sampler)
    for idx_list in sampler:
        b = torch.tensor(idx_list, dtype=torch.long, device=tr_gpu.device)
        bsz = b.numel()
        perm = torch.argsort(torch.rand(bsz, tr_gpu.K, device=tr_gpu.device), dim=1)
        idx_exp = perm.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, tr_gpu.T, tr_gpu.F)
        cands = torch.gather(tr_gpu.A[b], 1, idx_exp)
        label = (perm == tr_gpu.pos[b].unsqueeze(1)).nonzero(as_tuple=False)[:, 1]

        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
            out = model(
                eeg=tr_gpu.eeg[b],
                audio=[cands[:, k] for k in range(tr_gpu.K)],
                spk_of_slot=perm,
            )
            loss, parts = wave1_total_loss(
                out,
                label,
                tr_gpu.subj[b],
                model.head,
                cfg={"w_aux": w_aux, "w_adv": w_adv},
                spk_label=tr_gpu.att[b],
                lambda_nce=lambda_nce,
                lambda_rank=lambda_rank,
                nce_tau=nce_tau,
                rank_margin=rank_margin,
                trial_id=tr_trial_id[b] if tr_trial_id is not None else None,
                loss_mode=loss_mode,
            )
            distill_val = 0.0
            if tr_teacher_logits is not None and lambda_distill > 0.0:
                l_distill = compute_kl_distillation_loss(
                    out["couple_logits"],
                    tr_teacher_logits[b],
                    perm,
                    temperature=distill_temperature,
                )
                loss = loss + float(lambda_distill) * l_distill
                distill_val = float(l_distill.item())
        optimizer.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        if nb == n_batches - 1:
            grad_sums["grad_norm_total"] += _module_grad_norm([model])
            grad_sums["grad_norm_eeg_encoder"] += _module_grad_norm([model.encoders["eeg"], model.projs["eeg"]])
            grad_sums["grad_norm_audio_encoder"] += _module_grad_norm([model.audio_encoder])
            grad_sums["grad_norm_coupling_head"] += _module_grad_norm([model.head])
            grad_sums["grad_norm_spatial_head"] += _module_grad_norm([model.spatial_heads])
            grad_sums["grad_norm_adversary"] += _module_grad_norm([model.adversary])
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()

        for k in loss_keys:
            if k == "distill":
                loss_sums[k] += distill_val
            elif k == "total":
                loss_sums[k] += float(parts.get(k, 0.0)) + float(lambda_distill) * distill_val
            else:
                loss_sums[k] += float(parts.get(k, 0.0))
        nb += 1

    denom = float(max(nb, 1))
    metrics = {f"loss_{k}": v / denom for k, v in loss_sums.items()}
    metrics.update(grad_sums)
    return metrics


@torch.no_grad()
def _fast_val_contributions(
    model: RefCAADModel,
    vl_gpu: Any,
    n_shuffle: int = 3,
    seed: int = 7,
) -> dict[str, float]:
    """Compute both fused and coupling-only inner-validation contribution (acc - null_mean)."""
    model.eval()
    n_tot, k_cands = vl_gpu.N, vl_gpu.K
    chunk = 512
    embs_list, auds_list = [], []
    for s0 in range(0, n_tot, chunk):
        s1 = min(s0 + chunk, n_tot)
        embs_list.append(model.encode({"eeg": vl_gpu.eeg[s0:s1]})["eeg"])
        cands_chunk = [vl_gpu.eval_cands[s0:s1, k] for k in range(k_cands)]
        if model.audio_n_bands > 1:
            auds_list.append(torch.stack(model._encode_audio_bands(cands_chunk), dim=1))
        else:
            auds_list.append(torch.stack([model.audio_encoder(a) for a in cands_chunk], dim=1))
    embs = torch.cat(embs_list, dim=0)
    auds = torch.cat(auds_list, dim=0)

    def _accs_for_perm(p_idx: torch.Tensor | None) -> tuple[float, float]:
        corr_fused, corr_couple = 0, 0
        for s0 in range(0, n_tot, chunk):
            s1 = min(s0 + chunk, n_tot)
            e_b = embs[s0:s1] if p_idx is None else embs[p_idx[s0:s1]]
            a_b = [auds[s0:s1, k] for k in range(k_cands)]
            if model.audio_n_bands > 1:
                lg_c, _ = model.couple_from_encoded_audio_bands(e_b, a_b)
            else:
                lg_c = model.head(e_b, a_b)
            slot = torch.gather(model.spatial_heads["eeg"](e_b), 1, vl_gpu.eval_perm[s0:s1])
            y_b = vl_gpu.eval_labels[s0:s1]
            corr_couple += int((lg_c.argmax(1) == y_b).sum())
            corr_fused += int(((lg_c + slot).argmax(1) == y_b).sum())
        return corr_fused / max(n_tot, 1), corr_couple / max(n_tot, 1)

    real_f, real_c = _accs_for_perm(None)
    nulls_f, nulls_c = [], []
    for k in range(n_shuffle):
        p = torch.from_numpy(np.random.default_rng(seed + k).permutation(n_tot)).to(vl_gpu.device)
        nf, nc = _accs_for_perm(p)
        nulls_f.append(nf)
        nulls_c.append(nc)
    null_f = sum(nulls_f) / max(len(nulls_f), 1)
    null_c = sum(nulls_c) / max(len(nulls_c), 1)
    return {
        "fused": float(real_f - null_f),
        "coupling": float(real_c - null_c),
        "fused_real": float(real_f),
        "fused_null": float(null_f),
        "coupling_real": float(real_c),
        "coupling_null": float(null_c),
    }


def _build_same_subject_diff_trial_indices(
    subjects: np.ndarray,
    trial_ids: np.ndarray,
    seed: int = 42,
) -> np.ndarray:
    """For each window i, sample another window of the same subject from a different trial."""
    rng = np.random.default_rng(seed)
    n_tot = len(subjects)
    out = np.arange(n_tot, dtype=np.int64)
    for sid in np.unique(subjects):
        s_mask = np.where(subjects == sid)[0]
        for pos_i in s_mask:
            diff_tr = s_mask[trial_ids[s_mask] != trial_ids[pos_i]]
            if len(diff_tr) > 0:
                out[pos_i] = int(rng.choice(diff_tr))
    return out


@torch.no_grad()
def _run_anti_cheating_audit(
    model: RefCAADModel,
    sp_gpu: Any,
    trial_ids_te: np.ndarray | None = None,
    subjects_te: np.ndarray | None = None,
    seed: int = 42,
    batch_size: int = 256,
) -> dict[str, Any]:
    """Run paired negative controls & pathway decomposition on frozen Ref-C checkpoint."""
    model.eval()
    rng = np.random.default_rng(seed)
    n_tot = sp_gpu.N
    perm_win = torch.from_numpy(rng.permutation(n_tot)).to(sp_gpu.device)
    shuf_eeg_full = sp_gpu.eeg[perm_win]
    if trial_ids_te is not None and subjects_te is not None:
        ssdt_idx = _build_same_subject_diff_trial_indices(subjects_te, trial_ids_te, seed=seed + 99)
        ssdt_eeg_full = sp_gpu.eeg[torch.from_numpy(ssdt_idx).to(sp_gpu.device)]
    else:
        ssdt_eeg_full = shuf_eeg_full
    roll_shift = max(1, n_tot // 3)
    roll_idx = torch.roll(torch.arange(n_tot, device=sp_gpu.device), shifts=roll_shift)

    store: dict[str, dict[str, list[np.ndarray]]] = {
        k: {"couple": [], "spatial_slot": [], "fused": []}
        for k in AUDIT_INTERVENTIONS
    }
    labels_all: list[np.ndarray] = []
    perms_all: list[np.ndarray] = []
    audio_max_diff = 0.0
    spk_max_diff = 0.0

    offset = 0
    for eeg, _, _, _, audio, label, spk_of_slot, _, _ in sp_gpu.iter_eval_batches(batch_size):
        bsz = label.numel()
        sl = slice(offset, offset + bsz)
        offset += bsz

        ref_audio_stack = torch.stack([a.detach().clone() for a in audio], dim=1)
        ref_spk_of_slot = spk_of_slot.detach().clone()

        eeg_zero = torch.zeros_like(eeg)
        eeg_shuf = shuf_eeg_full[sl]
        eeg_ssdt = ssdt_eeg_full[sl]
        t_shift = max(1, int(eeg.shape[1]) // 3)
        eeg_tshift = torch.roll(eeg, shifts=t_shift, dims=1)
        aud_mis = [sp_gpu.eval_cands[roll_idx[sl], k].clone() for k in range(sp_gpu.K)]

        cond_audio_map = {
            "real_eeg": [a.clone() for a in audio],
            "zero_eeg": [a.clone() for a in audio],
            "shuffled_eeg": [a.clone() for a in audio],
            "same_subj_diff_trial": [a.clone() for a in audio],
            "time_shift": [a.clone() for a in audio],
            "mismatched_audio": aud_mis,
            "zero_brain_emb": [a.clone() for a in audio],
        }
        cond_spk_map = {k: spk_of_slot.clone() for k in AUDIT_INTERVENTIONS}

        inv = verify_intervention_invariance(
            ref_audio_stack,
            ref_spk_of_slot,
            cond_audio_map,
            cond_spk_map,
            expect_mismatch_audio=("mismatched_audio",),
        )
        audio_max_diff = max(audio_max_diff, inv["audio_max_abs_diff"])
        spk_max_diff = max(spk_max_diff, inv["spk_of_slot_max_abs_diff"])

        real_b = model.encode({"eeg": eeg})["eeg"]
        zero_b = torch.zeros_like(real_b)

        cond_inputs = {
            "real_eeg": (eeg, cond_audio_map["real_eeg"], None),
            "zero_eeg": (eeg_zero, cond_audio_map["zero_eeg"], None),
            "shuffled_eeg": (eeg_shuf, cond_audio_map["shuffled_eeg"], None),
            "same_subj_diff_trial": (eeg_ssdt, cond_audio_map["same_subj_diff_trial"], None),
            "time_shift": (eeg_tshift, cond_audio_map["time_shift"], None),
            "mismatched_audio": (eeg, cond_audio_map["mismatched_audio"], None),
            "zero_brain_emb": (eeg, cond_audio_map["zero_brain_emb"], zero_b),
        }
        for cname, (eeg_in, aud_in, b_ov) in cond_inputs.items():
            out = model(eeg=eeg_in, audio=aud_in, spk_of_slot=cond_spk_map[cname], brain_override=b_ov)
            slot_sp = torch.gather(out["spk_logits"]["eeg"], 1, cond_spk_map[cname])
            store[cname]["couple"].append(out["couple_logits"].cpu().numpy())
            store[cname]["spatial_slot"].append(slot_sp.cpu().numpy())
            store[cname]["fused"].append(out["logits"].cpu().numpy())

        labels_all.append(label.cpu().numpy())
        perms_all.append(ref_spk_of_slot.cpu().numpy())

    y = np.concatenate(labels_all, axis=0)
    perms_np = np.concatenate(perms_all, axis=0)
    out_dict: dict[str, Any] = {
        "labels": y,
        "perms": perms_np,
        "audio_max_abs_diff": audio_max_diff,
        "spk_of_slot_max_abs_diff": spk_max_diff,
    }
    for cname in AUDIT_INTERVENTIONS:
        c_lg = np.concatenate(store[cname]["couple"], axis=0)
        s_lg = np.concatenate(store[cname]["spatial_slot"], axis=0)
        f_lg = np.concatenate(store[cname]["fused"], axis=0)
        pm = compute_pathway_metrics(c_lg, s_lg, f_lg, y, atol=1e-6)
        preds = np.argmax(f_lg, axis=1)
        out_dict[cname] = {
            **pm,
            "couple_max_abs_logit": float(np.max(np.abs(c_lg))),
            "fused_logit_rms": float(np.sqrt(np.mean(f_lg ** 2))),
            "preds": preds,
        }
        if cname == "real_eeg":
            out_dict["real_fused_logits"] = f_lg
            out_dict["real_couple_logits"] = c_lg
            out_dict["real_couple_preds"] = np.argmax(c_lg, axis=1)
            wrong_y = (y + 1) % f_lg.shape[1]
            out_dict["wrong_labels_acc"] = float(np.mean(preds == wrong_y))
    return out_dict


def _load_ref_c_dataset_and_bank(
    args: argparse.Namespace,
    cdir: Path,
    seed: int,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Build Ref-C dataset (with optional E7 multiband) and candidate bank (with optional A1a onset)."""
    if getattr(args, "dsp_mode", "offline") == "causal_mode_b":
        if args.use_e7:
            raise ValueError("Cannot combine --use-e7 with --dsp-mode causal_mode_b")
        if args.audio_feature_type not in ("gammatone8", "gammatone8_modeq4_8_qmatch"):
            raise ValueError("--dsp-mode causal_mode_b requires --audio-feature-type gammatone8 or gammatone8_modeq4_8_qmatch")
        if abs(float(args.window_sec) - 10.0) > 1e-6 or abs(float(args.hop_sec) - 5.0) > 1e-6:
            raise ValueError("--dsp-mode causal_mode_b requires 10.0s windows and 5.0s hop")
        data = build_causal_mode_b_dataset(
            montage=args.montage,
            ref_mode=args.ref_mode,
            align_mode=args.align_mode,
            causal_norm_mode=args.causal_norm_mode,
            warmup_sec=args.causal_warmup_sec,
            chunk_ms=args.causal_chunk_ms,
            bad_ch_policy=args.bad_ch_policy,
            cache_dir=cdir,
            rebuild_cache=args.rebuild_cache,
            num_workers=args.num_workers,
        )
        # Hard dataset-completeness invariants for full 16-subject MAESTRO causal training
        assert data["eeg"].shape == (8000, 640, 6), f"Unexpected causal EEG shape: {data['eeg'].shape}"
        assert len(data["att_idxs"]) == 8000, f"Expected 8000 att_idxs, got {len(data['att_idxs'])}"
        assert len(data["trial_meta_ids"]) == 1600, f"Expected 1600 trials, got {len(data['trial_meta_ids'])}"
        windows_per_trial = np.bincount(data["trial_ids"])
        assert len(windows_per_trial) == 1600, f"Expected 1600 trial bins, got {len(windows_per_trial)}"
        assert np.all(windows_per_trial == 5), (
            f"Expected 5 windows per trial, got min={int(windows_per_trial.min())} max={int(windows_per_trial.max())}"
        )
        class_counts = np.bincount(data["trial_meta_att_idx"], minlength=4)
        assert np.array_equal(class_counts, np.array([400, 400, 400, 400])), (
            f"Expected balanced [400, 400, 400, 400] classes, got {class_counts.tolist()}"
        )
    elif args.use_e7:
        h17 = _load_h17()
        data = h17.build_e7_multiband_dataset(
            montage=args.montage,
            ref_mode=args.ref_mode,
            window_sec=args.window_sec,
            hop_sec=args.hop_sec,
            cache_dir=cdir,
        )
        n_base_ch = len(resolve_montage_channels(args.montage))
        expected_packed_ch = n_base_ch * 5
        assert data["eeg"].shape[-1] == expected_packed_ch, (
            f"Expected packed {expected_packed_ch}ch E7 EEG, got {data['eeg'].shape[-1]}"
        )
    else:
        data = build_eeg_subset_dataset(
            montage=args.montage,
            ref_mode=args.ref_mode,
            window_sec=args.window_sec,
            hop_sec=args.hop_sec,
            cache_dir=cdir,
            align_mode=args.align_mode,
            cache_version=args.cache_version,
            rebuild_cache=args.rebuild_cache,
            bad_ch_policy=args.bad_ch_policy,
            audio_feature_type=args.audio_feature_type,
            n_audio_bands=args.audio_n_bands,
            num_workers=args.num_workers,
        )

    win_content = content_per_window(data)
    if args.audio_feature_type != "broadband":
        if args.use_onset:
            raise ValueError("Cannot combine --use-onset with non-broadband --audio-feature-type")
        bank = make_multiband_candidate_bank(
            data,
            construction="qmatch",
            equalize_mod_4_8=(args.audio_feature_type == "gammatone8_modeq4_8_qmatch"),
        )
        probe = audio_only_probe_multiband(bank, win_content, seed=seed)
        if not probe.get("passed_shortcut_gate", probe["accuracy"] <= 0.28):
            raise RuntimeError(f"Multi-band audio failed shortcut gate: {probe}")
    else:
        base_bank = make_candidate_bank(
            data,
            construction="qmatch",
            window_sec=args.window_sec,
            hop_sec=args.hop_sec,
            seed=seed,
        )
        if args.use_onset:
            bank = make_multiview_candidate_bank(data, base_bank, use_onset=True)
            probe = audio_only_probe_multiview(bank, win_content, seed=seed)
            if not probe.get("passed_shortcut_gate", probe["accuracy"] <= 0.28):
                raise RuntimeError(f"Multi-view audio failed shortcut gate: {probe}")
        else:
            bank = base_bank
            probe = audio_only_probe(bank, win_content, seed=seed)
            assert probe["accuracy"] <= 0.28, f"Audio-only probe exceeded shortcut gate: {probe['accuracy']:.4f}"
    return data, bank, probe


@torch.no_grad()
def run_ref_c_lag_diagnostic(args: argparse.Namespace) -> dict[str, Any]:
    """Zero-training lag sweep (0..400 ms) on frozen Ref-C checkpoints using inner_vl only."""
    if not args.ckpt_dir:
        raise ValueError("--ckpt-dir is required when --lag-sweep-only is set")
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    cdir = get_default_cache_dir(args.cache_dir)
    h16 = _load_h16()
    selected_channels = resolve_montage_channels(args.montage)

    data, bank, _ = _load_ref_c_dataset_and_bank(args, cdir, seed=args.seed)
    folds = load_within_splits(cache_dir=cdir)
    if args.folds is not None:
        fset = set(args.folds)
        folds = [f for f in folds if int(f["fold"]) in fset]

    lag_samples = [(ms, int(round(ms * 64.0 / 1000.0))) for ms in LAG_SWEEP_MS]
    couple_per_lag: dict[int, list[float]] = {ms: [] for ms in LAG_SWEEP_MS}
    fused_per_lag: dict[int, list[float]] = {ms: [] for ms in LAG_SWEEP_MS}
    fold_details: dict[str, Any] = {}

    for f_info in folds:
        f_num = int(f_info["fold"])
        ckpt = Path(args.ckpt_dir) / f"fold_{f_num:02d}.pt"
        if not ckpt.exists():
            raise FileNotFoundError(f"Missing Ref-C checkpoint: {ckpt}")
        tr_idx, _ = get_official_split_windows(data, f_info)
        _, inner_vl = carve_inner_val_content(data, tr_idx, val_frac=0.2, seed=args.seed + f_num)
        vl_gpu = h16.MultiViewGPUSplitTensors(data, bank, inner_vl, device, train=False)

        model = _build_ref_c_model(args, len(selected_channels), device)
        model.load_state_dict(torch.load(ckpt, map_location=device), strict=True)
        model.eval()

        eeg_emb = model.encode({"eeg": vl_gpu.eeg})["eeg"]
        cands_list = [vl_gpu.eval_cands[:, k] for k in range(vl_gpu.K)]
        if model.audio_n_bands > 1:
            aud_embs = model._encode_audio_bands(cands_list)
        else:
            aud_embs = [model.audio_encoder(a) for a in cands_list]
        slot = torch.gather(model.spatial_heads["eeg"](eeg_emb), 1, vl_gpu.eval_perm)

        f_lag_c, f_lag_f = {}, {}
        n_t_c = int(eeg_emb.shape[1])
        for ms, samp in lag_samples:
            if model.audio_n_bands > 1:
                if samp == 0:
                    lg, _ = model.couple_from_encoded_audio_bands(eeg_emb, aud_embs)
                else:
                    a_sh = [a[:, :, : n_t_c - samp] for a in aud_embs]
                    lg, _ = model.couple_from_encoded_audio_bands(eeg_emb[:, samp:], a_sh)
            elif samp == 0:
                lg = model.head(eeg_emb, aud_embs)
            else:
                s_scores = torch.stack(
                    [model.head.score_from_corr(model.head.corr(eeg_emb[:, samp:], a[:, : n_t_c - samp])) for a in aud_embs],
                    dim=1,
                )
                lg = s_scores - s_scores.mean(dim=1, keepdim=True)
            acc_c = float((lg.argmax(1) == vl_gpu.eval_labels).float().mean())
            acc_f = float(((lg + slot).argmax(1) == vl_gpu.eval_labels).float().mean())
            couple_per_lag[ms].append(acc_c)
            fused_per_lag[ms].append(acc_f)
            f_lag_c[str(ms)] = acc_c
            f_lag_f[str(ms)] = acc_f
        fold_details[str(f_num)] = {"coupling_only": f_lag_c, "fused": f_lag_f}
        logger.info("Ref-C A3-diag Fold %02d inner_vl coupling lag accs: %s", f_num, f_lag_c)

    agg_c = {str(ms): {"mean": float(np.mean(v)), "std": float(np.std(v))} for ms, v in couple_per_lag.items()}
    agg_f = {str(ms): {"mean": float(np.mean(v)), "std": float(np.std(v))} for ms, v in fused_per_lag.items()}
    best_ms = max(LAG_SWEEP_MS, key=lambda m: float(np.mean(couple_per_lag[m])))

    out_root = Path(args.out_dir) if args.out_dir else (REPO_ROOT / "outputs")
    out_dir = out_root / f"ref_c_a3_diag_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}"
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = {
        "task": "ref_c_a3_diag",
        "run_dir": str(out_dir),
        "ckpt_dir": str(args.ckpt_dir),
        "lag_sweep_ms": list(LAG_SWEEP_MS),
        "best_inner_val_lag_ms": best_ms,
        "aggregate_coupling": agg_c,
        "aggregate_fused": agg_f,
        "folds": fold_details,
    }
    (out_dir / "ref_c_a3_diag_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    logger.info("DONE Ref-C A3-diag | best inner_vl lag = %d ms -> %s", best_ms, out_dir)
    return summary


def _run_and_save_error_audit(
    out_dir: Path,
    data: dict[str, Any],
    win_subjects: np.ndarray,
    win_content: np.ndarray,
    fold_audit_records: list[dict[str, Any]],
    title: str = "Ref-C Error-Distribution Audit",
) -> dict[str, Any]:
    """Compute and persist listener/speaker/confusion/window-pos/trial error audit files."""
    folds_arr = np.concatenate(
        [np.full(len(r["te_idx"]), int(r["fold"]), dtype=np.int64) for r in fold_audit_records],
        axis=0,
    )
    window_idx_arr = np.concatenate(
        [np.asarray(r["te_idx"], dtype=np.int64) for r in fold_audit_records],
        axis=0,
    )
    subjects_arr = np.asarray(win_subjects[window_idx_arr], dtype=np.int64)
    content_tids_arr = np.asarray(win_content[window_idx_arr])
    win_pos_arr = np.concatenate(
        [compute_within_trial_window_positions(data["trial_ids"], r["te_idx"]) for r in fold_audit_records],
        axis=0,
    )
    spk_of_slot_arr = np.concatenate([r["perms"] for r in fold_audit_records], axis=0)
    true_slots_arr = np.concatenate([r["labels"] for r in fold_audit_records], axis=0)
    pred_fused_arr = np.concatenate([r["pred_fused"] for r in fold_audit_records], axis=0)
    pred_couple_arr = np.concatenate([r["pred_couple"] for r in fold_audit_records], axis=0)
    pred_zero_arr = np.concatenate([r["pred_zero"] for r in fold_audit_records], axis=0)

    audit_tables = build_error_audit_tables(
        folds=folds_arr,
        window_idx=window_idx_arr,
        subjects=subjects_arr,
        content_tids=content_tids_arr,
        win_pos_in_trial=win_pos_arr,
        spk_of_slot=spk_of_slot_arr,
        true_slots=true_slots_arr,
        pred_slots_fused=pred_fused_arr,
        pred_slots_couple=pred_couple_arr,
        pred_slots_zero=pred_zero_arr,
    )

    _write_csv(out_dir / "ref_c_per_window_predictions.csv", audit_tables["per_window"])
    _write_csv(out_dir / "ref_c_error_by_listener.csv", audit_tables["by_listener"])
    _write_csv(out_dir / "ref_c_error_by_speaker.csv", audit_tables["by_speaker"])
    _write_csv(out_dir / "ref_c_confusion_matrix.csv", audit_tables["confusion_matrix"])
    _write_csv(out_dir / "ref_c_error_by_win_pos.csv", audit_tables["by_win_pos"])
    _write_csv(out_dir / "ref_c_error_by_trial.csv", audit_tables["by_trial"])
    (out_dir / "REF_C_ERROR_AUDIT.md").write_text(
        format_error_audit_markdown(audit_tables, title=title),
        encoding="utf-8",
    )
    return audit_tables


def _build_ref_c_model(args: argparse.Namespace, n_eeg_ch: int, device: torch.device) -> RefCAADModel:
    """Construct RefCAADModel consistently across training, lag-sweep, error-audit, and position-analysis."""
    return RefCAADModel(
        n_eeg_ch=n_eeg_ch,
        norm_mode=args.norm_mode,
        eeg_backbone=args.eeg_backbone,
        use_multilag=args.use_multilag,
        lags=tuple(args.lags),
        use_onset_audio=args.use_onset,
        use_e7=args.use_e7,
        use_bilateral=args.use_bilateral,
        n_segments=args.n_segments,
        conformer_heads=args.conformer_heads,
        conformer_dim=args.conformer_dim,
        audio_n_bands=(args.audio_n_bands if args.audio_feature_type != "broadband" else 1),
    ).to(device)


def _run_and_save_position_analysis(
    out_dir: Path,
    data: dict[str, Any],
    bank: dict[str, Any],
    win_subjects: np.ndarray,
    win_content: np.ndarray,
    fold_audit_records: list[dict[str, Any]],
    n_boot: int = 500,
    seed: int = 42,
    title: str = "Within-Trial Temporal Position Diagnostic",
) -> dict[str, Any]:
    """Compute and persist trial-clustered within-trial temporal position tables and report."""
    folds_arr = np.concatenate(
        [np.full(len(r["te_idx"]), int(r["fold"]), dtype=np.int64) for r in fold_audit_records],
        axis=0,
    )
    window_idx_arr = np.concatenate(
        [np.asarray(r["te_idx"], dtype=np.int64) for r in fold_audit_records],
        axis=0,
    )
    trial_ids_arr = np.asarray(data["trial_ids"][window_idx_arr], dtype=np.int64)
    subjects_arr = np.asarray(win_subjects[window_idx_arr], dtype=np.int64)
    content_tids_arr = np.asarray(win_content[window_idx_arr])
    win_pos_arr = np.concatenate(
        [compute_within_trial_window_positions(data["trial_ids"], r["te_idx"]) for r in fold_audit_records],
        axis=0,
    )
    spk_of_slot_arr = np.concatenate([r["perms"] for r in fold_audit_records], axis=0)
    true_slots_arr = np.concatenate([r["labels"] for r in fold_audit_records], axis=0)
    fused_logits_arr = np.concatenate([r["fused_logits"] for r in fold_audit_records], axis=0)
    couple_logits_arr = np.concatenate([r["couple_logits"] for r in fold_audit_records], axis=0)
    pred_zero_arr = np.concatenate([r["pred_zero"] for r in fold_audit_records], axis=0)

    pos_tables = build_temporal_position_analysis(
        folds=folds_arr,
        window_idx=window_idx_arr,
        trial_ids=trial_ids_arr,
        subjects=subjects_arr,
        content_tids=content_tids_arr,
        win_pos_in_trial=win_pos_arr,
        spk_of_slot=spk_of_slot_arr,
        true_slots=true_slots_arr,
        fused_logits=fused_logits_arr,
        couple_logits=couple_logits_arr,
        pred_slots_zero=pred_zero_arr,
        eeg_windows=data.get("eeg"),
        raw_audio_list=data.get("audio"),
        qmatch_audio_bank=bank.get("A"),
        n_boot=n_boot,
        seed=seed,
    )

    _write_csv(out_dir / "ref_c_pos_summary.csv", pos_tables["by_position"])
    if pos_tables["paired_deltas"]:
        _write_csv(out_dir / "ref_c_pos_paired_deltas.csv", pos_tables["paired_deltas"])
    _write_csv(out_dir / "ref_c_pos_by_listener.csv", pos_tables["by_listener"])
    _write_csv(out_dir / "ref_c_pos_by_speaker.csv", pos_tables["by_speaker"])
    _write_csv(out_dir / "ref_c_pos_by_fold.csv", pos_tables["by_fold"])
    _write_csv(out_dir / "ref_c_pos_signal_stats.csv", pos_tables["signal_stats"])
    (out_dir / "TEMPORAL_POSITION_REPORT.md").write_text(
        format_temporal_position_markdown(pos_tables, title=title),
        encoding="utf-8",
    )
    return pos_tables


@torch.no_grad()
def _collect_split_logits(
    model: RefCAADModel,
    split_gpu: Any,
    *,
    win_subjects: np.ndarray,
    win_content: np.ndarray,
    trial_ids_all: np.ndarray,
    split_name: str,
) -> dict[str, np.ndarray]:
    model.eval()
    fused_list, couple_list = [], []
    for eeg, _, _, _, audio, _, spk_of_slot, _, _ in split_gpu.iter_eval_batches(256):
        out = model(eeg=eeg, audio=audio, spk_of_slot=spk_of_slot)
        fused_list.append(out["logits"].detach().cpu().numpy().astype(np.float32))
        couple_list.append(out["couple_logits"].detach().cpu().numpy().astype(np.float32))
    gidx = np.asarray(split_gpu.gidx, dtype=np.int64)
    return {
        "logits": np.concatenate(fused_list, axis=0),
        "couple_logits": np.concatenate(couple_list, axis=0),
        "true_slot": split_gpu.eval_labels.detach().cpu().numpy().astype(np.int64),
        "spk_of_slot": split_gpu.eval_perm.detach().cpu().numpy().astype(np.int64),
        "subject": np.asarray(win_subjects[gidx], dtype=np.int64),
        "content_tid": np.asarray(win_content[gidx], dtype=str),
        "trial_id": np.asarray(trial_ids_all[gidx], dtype=np.int64),
        "window_index": gidx,
        "split": np.full(len(gidx), split_name),
    }


@torch.no_grad()
def run_ref_c_logit_export(args: argparse.Namespace) -> dict[str, Any]:
    """Export calibration + outer_test logits and probabilistic metrics from frozen checkpoints."""
    if not args.ckpt_dir:
        raise ValueError("--ckpt-dir is required when --export-logits-only is set")
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    cdir = get_default_cache_dir(args.cache_dir)
    h16 = _load_h16()
    selected_channels = resolve_montage_channels(args.montage)

    data, bank, probe = _load_ref_c_dataset_and_bank(args, cdir, seed=args.seed)
    win_content = content_per_window(data)
    win_subjects = subject_per_window(data)
    folds = load_within_splits(cache_dir=cdir)
    if args.folds is not None:
        fset = set(args.folds)
        folds = [f for f in folds if int(f["fold"]) in fset]

    out_root = Path(args.out_dir) if args.out_dir else (Path(args.ckpt_dir) / "exported_logits")
    out_root.mkdir(parents=True, exist_ok=True)
    prefix = str(args.export_prefix or "h1b")

    fold_summaries: list[dict[str, Any]] = []
    pooled_outer_logits, pooled_outer_y = [], []
    pooled_cal_logits, pooled_cal_y = [], []
    for f_info in folds:
        f_num = int(f_info["fold"])
        ckpt = Path(args.ckpt_dir) / f"fold_{f_num:02d}.pt"
        if not ckpt.exists():
            raise FileNotFoundError(f"Missing Ref-C checkpoint: {ckpt}")
        tr_idx, te_idx = get_official_split_windows(data, f_info)
        inner_tr, inner_vl = carve_inner_val_content(data, tr_idx, val_frac=0.2, seed=args.seed + f_num)
        vl_gpu = h16.MultiViewGPUSplitTensors(data, bank, inner_vl, device, train=False)
        te_gpu = h16.MultiViewGPUSplitTensors(data, bank, te_idx, device, train=False)

        model = _build_ref_c_model(args, len(selected_channels), device)
        model.load_state_dict(torch.load(ckpt, map_location=device), strict=True)
        model.eval()

        cal_d = _collect_split_logits(
            model, vl_gpu, win_subjects=win_subjects, win_content=win_content,
            trial_ids_all=data["trial_ids"], split_name="calibration",
        )
        te_d = _collect_split_logits(
            model, te_gpu, win_subjects=win_subjects, win_content=win_content,
            trial_ids_all=data["trial_ids"], split_name="outer_test",
        )
        merged = {k: np.concatenate([cal_d[k], te_d[k]], axis=0) for k in cal_d}
        npz_path = out_root / f"{prefix}_fold_{f_num:02d}_logits.npz"
        np.savez_compressed(npz_path, **merged)

        audit = _run_anti_cheating_audit(
            model, te_gpu, trial_ids_te=data["trial_ids"][te_idx], subjects_te=win_subjects[te_idx], seed=args.seed + f_num
        )
        assert audit["zero_eeg"]["couple_max_abs_logit"] <= 1e-6

        cal_m = compute_prob_metrics(cal_d["logits"], cal_d["true_slot"])
        te_m = compute_prob_metrics(te_d["logits"], te_d["true_slot"])
        pooled_cal_logits.append(cal_d["logits"])
        pooled_cal_y.append(cal_d["true_slot"])
        pooled_outer_logits.append(te_d["logits"])
        pooled_outer_y.append(te_d["true_slot"])

        fold_summaries.append({
            "fold": f_num,
            "npz_path": str(npz_path),
            "calibration": cal_m,
            "outer_test": te_m,
            "negative_controls": {
                "zero_eeg": audit["zero_eeg"]["fused_acc"],
                "shuffled_eeg": audit["shuffled_eeg"]["fused_acc"],
                "ssdt": audit["same_subj_diff_trial"]["fused_acc"],
                "tshift": audit["time_shift"]["fused_acc"],
                "mismatched_audio": audit["mismatched_audio"]["fused_acc"],
                "zero_brain_emb": audit["zero_brain_emb"]["fused_acc"],
            },
        })
        logger.info(
            "Exported %s | cal_acc=%.4f cal_ce=%.4f | te_acc=%.4f te_ce=%.4f brier=%.4f",
            npz_path.name, cal_m["accuracy"], cal_m["ce_bits"], te_m["accuracy"], te_m["ce_bits"], te_m["brier_score"],
        )

    pooled_cal = compute_prob_metrics(np.concatenate(pooled_cal_logits, 0), np.concatenate(pooled_cal_y, 0))
    pooled_outer = compute_prob_metrics(np.concatenate(pooled_outer_logits, 0), np.concatenate(pooled_outer_y, 0))
    summary = {
        "export_prefix": prefix,
        "ckpt_dir": str(args.ckpt_dir),
        "out_dir": str(out_root),
        "audio_feature_type": args.audio_feature_type,
        "audio_only_probe": probe,
        "pooled_calibration": pooled_cal,
        "pooled_outer_test": pooled_outer,
        "folds": fold_summaries,
    }
    (out_root / f"{prefix}_logit_export_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


@torch.no_grad()
def run_ref_c_error_audit(args: argparse.Namespace) -> dict[str, Any]:
    """Run full error-distribution audit on frozen Ref-C checkpoints without retraining."""
    if not args.ckpt_dir:
        raise ValueError("--ckpt-dir is required when --error-audit-only is set")
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    cdir = get_default_cache_dir(args.cache_dir)
    h16 = _load_h16()
    selected_channels = resolve_montage_channels(args.montage)

    data, bank, _ = _load_ref_c_dataset_and_bank(args, cdir, seed=args.seed)
    win_content = content_per_window(data)
    win_subjects = subject_per_window(data)
    folds = load_within_splits(cache_dir=cdir)
    if args.folds is not None:
        fset = set(args.folds)
        folds = [f for f in folds if int(f["fold"]) in fset]

    fold_audit_records: list[dict[str, Any]] = []
    for f_info in folds:
        f_num = int(f_info["fold"])
        ckpt = Path(args.ckpt_dir) / f"fold_{f_num:02d}.pt"
        if not ckpt.exists():
            raise FileNotFoundError(f"Missing Ref-C checkpoint: {ckpt}")
        _, te_idx = get_official_split_windows(data, f_info)
        te_gpu = h16.MultiViewGPUSplitTensors(data, bank, te_idx, device, train=False)

        model = _build_ref_c_model(args, len(selected_channels), device)
        model.load_state_dict(torch.load(ckpt, map_location=device), strict=True)
        model.eval()

        audit = _run_anti_cheating_audit(
            model,
            te_gpu,
            trial_ids_te=data["trial_ids"][te_idx],
            subjects_te=win_subjects[te_idx],
            seed=args.seed + f_num,
        )
        zero_couple_max = audit["zero_eeg"]["couple_max_abs_logit"]
        assert zero_couple_max <= 1e-6, f"Ref-C zero_eeg couple_logits too large: {zero_couple_max:.3e}"
        fold_audit_records.append({
            "fold": f_num,
            "te_idx": te_idx,
            "labels": audit["labels"],
            "perms": audit["perms"],
            "pred_fused": audit["real_eeg"]["preds"],
            "pred_couple": audit["real_couple_preds"],
            "pred_zero": audit["zero_eeg"]["preds"],
            "fused_logits": audit["real_fused_logits"],
            "couple_logits": audit["real_couple_logits"],
        })

    out_root = Path(args.out_dir) if args.out_dir else (REPO_ROOT / "outputs")
    tag_task = "ref_c_pos_analysis" if getattr(args, "position_analysis_only", False) else "ref_c_error_audit"
    out_dir = out_root / f"{tag_task}_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}"
    out_dir.mkdir(parents=True, exist_ok=True)
    audit_tables = _run_and_save_error_audit(
        out_dir,
        data,
        win_subjects,
        win_content,
        fold_audit_records,
        title=f"Ref-C Error-Distribution Audit ({Path(args.ckpt_dir).name})",
    )
    pos_tables = _run_and_save_position_analysis(
        out_dir,
        data,
        bank,
        win_subjects,
        win_content,
        fold_audit_records,
        n_boot=args.n_boot,
        seed=args.seed,
        title=f"Within-Trial Temporal Position Analysis ({Path(args.ckpt_dir).name})",
    )
    summary = {
        "task": tag_task,
        "run_dir": str(out_dir),
        "ckpt_dir": str(args.ckpt_dir),
        "summary": audit_tables["summary"],
        "by_listener": audit_tables["by_listener"],
        "by_speaker": audit_tables["by_speaker"],
        "confusion_matrix": audit_tables["confusion_matrix"],
        "by_win_pos": audit_tables["by_win_pos"],
        "position_analysis": pos_tables,
    }
    (out_dir / "ref_c_error_audit_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    logger.info(
        "DONE Ref-C Error Audit | real_fused=%.4f real_couple=%.4f fold_std=%.4f listener_std=%.4f -> %s",
        audit_tables["summary"]["pooled_fused_acc"],
        audit_tables["summary"]["pooled_couple_acc"],
        audit_tables["summary"]["fold_acc_std"],
        audit_tables["summary"]["listener_acc_std"],
        out_dir,
    )
    return summary


def run_ref_c_training(args: argparse.Namespace) -> dict[str, Any]:
    t_start = time.time()
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    cdir = get_default_cache_dir(args.cache_dir)
    h12 = _load_h12()
    h16 = _load_h16()
    selected_channels = resolve_montage_channels(args.montage)

    data, bank, probe = _load_ref_c_dataset_and_bank(args, cdir, seed=args.seed)
    win_content = content_per_window(data)
    win_subjects = subject_per_window(data)

    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    norm_tag = "stepnorm" if args.norm_mode == "step_layer" else "groupnorm"
    feat_tags = []
    if args.lambda_nce > 0 or args.lambda_rank > 0:
        feat_tags.append(f"nce{args.lambda_nce:g}_rank{args.lambda_rank:g}")
    if args.use_multilag:
        feat_tags.append("a3b")
    if args.eeg_backbone != "ref_c":
        feat_tags.append(args.eeg_backbone)
    if args.use_e7:
        feat_tags.append("e7")
    if args.use_bilateral:
        feat_tags.append("bilat")
    if args.n_segments > 1:
        feat_tags.append(f"seg{args.n_segments}")
    if args.use_onset:
        feat_tags.append("a1a")
    if args.audio_feature_type != "broadband":
        feat_tags.append(args.audio_feature_type)
    if args.align_mode != "legacy":
        feat_tags.append(args.align_mode)
    if getattr(args, "dsp_mode", "offline") == "causal_mode_b":
        feat_tags.append(f"causal_b_{args.causal_norm_mode}_w{args.causal_warmup_sec:g}")
    elif args.cache_version != "v1_legacy":
        feat_tags.append(args.cache_version)
    if args.bad_ch_policy != "keep":
        feat_tags.append(f"bad_{args.bad_ch_policy}")
    if args.loss_mode != "L1":
        feat_tags.append(args.loss_mode)
    if args.w_aux == 0.0:
        feat_tags.append("noaux")
    if args.w_adv == 0.0:
        feat_tags.append("noadv")
    if args.teacher_oof_dir and args.lambda_distill > 0.0:
        feat_tags.append(f"distill{args.lambda_distill:g}_T{args.distill_temperature:g}")
    tag_str = ("_" + "_".join(feat_tags)) if feat_tags else ""
    val_metric_eff = (
        ("coupling" if (args.lambda_nce > 0 or args.lambda_rank > 0) else "fused")
        if args.val_metric == "auto"
        else args.val_metric
    )
    run_id = (
        f"ref_c_{norm_tag}{tag_str}_{args.montage}_{args.ref_mode}_"
        f"{args.split_mode}_w{args.window_sec:g}_h{args.hop_sec:g}_s{args.seed}_{ts}"
    )
    out_root = Path(args.out_dir) if args.out_dir else (REPO_ROOT / "outputs")
    run_dir = out_root / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    logger.info(
        "Starting %s | norm=%s | nce=%.2f rank=%.2f val=%s | probe=%.4f | device=%s",
        run_id,
        args.norm_mode,
        args.lambda_nce,
        args.lambda_rank,
        val_metric_eff,
        probe["accuracy"],
        device,
    )

    folds = load_within_splits(cache_dir=cdir)
    if args.folds is not None:
        fset = set(args.folds)
        folds = [f for f in folds if int(f["fold"]) in fset]

    fold_rows: list[dict[str, Any]] = []
    pathway_rows: list[dict[str, Any]] = []
    training_histories: dict[str, list[dict[str, Any]]] = {}
    ckpt_hashes: dict[str, str] = {}

    fold_weights: list[int] = []
    pooled_labels: list[np.ndarray] = []
    pooled_groups: list[np.ndarray] = []
    pooled_subjects: list[np.ndarray] = []
    pooled_preds: dict[str, list[np.ndarray]] = {c: [] for c in AUDIT_INTERVENTIONS}
    pooled_fold_accs: dict[str, list[float]] = {c: [] for c in AUDIT_INTERVENTIONS}
    fold_audit_records: list[dict[str, Any]] = []

    param_breakdown: dict[str, int] = {}
    arch_meta: dict[str, Any] = {}
    n_params = 0
    n_eeg_encoder_params = 0
    receptive_field_val = 0
    eeg_receptive_field_val = 0
    eeg_norm_groups: int | None = None
    cropped_len_val = 0
    max_param_drift = 0.0
    infer_elapsed_sec = 0.0
    infer_windows_total = 0

    for fold_info in folds:
        fold_num = int(fold_info["fold"])
        tr_idx, te_idx = get_official_split_windows(data, fold_info)
        inner_tr, inner_vl = carve_inner_val_content(data, tr_idx, val_frac=0.2, seed=args.seed + fold_num)

        tr_gpu = h16.MultiViewGPUSplitTensors(data, bank, inner_tr, device, train=True)
        vl_gpu = h16.MultiViewGPUSplitTensors(data, bank, inner_vl, device, train=False)
        te_gpu = h16.MultiViewGPUSplitTensors(data, bank, te_idx, device, train=False)
        tr_teacher_logits = None
        if args.teacher_oof_dir is not None and args.lambda_distill > 0.0:
            expected_fp = compute_distill_config_fingerprint(
                teacher_montage=args.teacher_montage,
                ref_mode=args.ref_mode,
                cache_version=args.cache_version,
                align_mode=args.align_mode,
                bad_ch_policy=args.bad_ch_policy,
                norm_mode=args.norm_mode,
                n_segments=args.n_segments,
                loss_mode=args.loss_mode,
                lambda_nce=args.lambda_nce,
                lambda_rank=args.lambda_rank,
                window_sec=args.window_sec,
                hop_sec=args.hop_sec,
                seed=args.seed,
                n_inner_folds=args.n_inner_folds,
                outer_fold=fold_num,
            )
            tr_teacher_np = load_and_verify_oof_teacher_targets(
                args.teacher_oof_dir,
                outer_fold=fold_num,
                data=data,
                inner_tr_idx=inner_tr,
                expected_fingerprint=expected_fp,
            )
            tr_teacher_logits = torch.from_numpy(tr_teacher_np).to(device)
        sampler = SubjectBatchSampler(win_subjects[inner_tr], args.batch_size, seed=args.seed + fold_num)

        set_seed(h12._mode_seed(args.seed + fold_num, "eeg"))
        model = _build_ref_c_model(args, len(selected_channels), device)
        if args.init_dir is not None:
            init_ckpt = Path(args.init_dir) / f"fold_{fold_num:02d}.pt"
            if not init_ckpt.exists():
                raise FileNotFoundError(f"Missing --init-dir checkpoint: {init_ckpt}")
            model.load_base_checkpoint(init_ckpt, map_location=device)
        param_breakdown = model.parameter_breakdown()
        arch_meta = model.architecture_metadata()
        n_params = param_breakdown["n_total_params"]
        n_eeg_encoder_params = param_breakdown["n_eeg_encoder_params"]
        receptive_field_val = model.receptive_field
        eeg_receptive_field_val = arch_meta["eeg_receptive_field"]
        eeg_norm_groups = arch_meta["eeg_norm_groups"]

        opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
        sch = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", factor=0.5, patience=5, min_lr=1e-6)
        ckpt_path = run_dir / f"fold_{fold_num:02d}.pt"
        best_contrib, best_fused_c, best_couple_c, best_epoch, bad = -9e9, 0.0, 0.0, 0, 0
        fold_hist: list[dict[str, Any]] = []
        stop_reason = "max_epochs"

        for ep in range(1, args.epochs + 1):
            ep_metrics = _run_ref_c_epoch(
                model,
                tr_gpu,
                sampler,
                opt,
                lambda_nce=args.lambda_nce,
                lambda_rank=args.lambda_rank,
                nce_tau=args.nce_tau,
                rank_margin=args.rank_margin,
                w_aux=args.w_aux,
                w_adv=args.w_adv,
                loss_mode=args.loss_mode,
                tr_teacher_logits=tr_teacher_logits,
                lambda_distill=args.lambda_distill,
                distill_temperature=args.distill_temperature,
            )
            val_contribs = _fast_val_contributions(model, vl_gpu, n_shuffle=3, seed=7)
            val_score = val_contribs[val_metric_eff]
            cur_lr = float(opt.param_groups[0]["lr"])
            sch.step(val_score)
            is_best = val_score > best_contrib
            if is_best:
                best_contrib = val_score
                best_fused_c = val_contribs["fused"]
                best_couple_c = val_contribs["coupling"]
                best_epoch = ep
                torch.save(model.state_dict(), ckpt_path)
                bad = 0
            else:
                bad += 1
            fold_hist.append({
                "fold": fold_num,
                "epoch": ep,
                "lr": cur_lr,
                **ep_metrics,
                "val_real_acc": float(val_contribs["fused_real"]),
                "val_null_acc": float(val_contribs["fused_null"]),
                "val_contribution": float(val_contribs["fused"]),
                "val_coupling_acc": float(val_contribs["coupling_real"]),
                "val_coupling_contribution": float(val_contribs["coupling"]),
                "val_fused_acc": float(val_contribs["fused_real"]),
                "is_best": bool(is_best),
            })
            if bad >= args.patience:
                stop_reason = "early_stop_patience"
                break

        training_histories[f"fold_{fold_num:02d}"] = fold_hist
        _write_csv(run_dir / f"ref_c_fold_{fold_num:02d}_history.csv", fold_hist)

        model.load_state_dict(torch.load(ckpt_path, map_location=device))
        model.eval()
        ckpt_hashes[f"fold_{fold_num:02d}"] = compute_file_sha256(ckpt_path)
        param_snap = snapshot_model_parameters(model)

        # Official Evaluator battery on 578-sample cropped representations + inference latency timing
        t_inf0 = time.perf_counter()
        ev = Evaluator(model, list(te_gpu.iter_eval_batches(256)), device, strata={"trial": data["trial_ids"][te_idx]})
        infer_elapsed_sec += time.perf_counter() - t_inf0
        infer_windows_total += len(te_idx)
        cropped_len_val = int(ev.embs["eeg"].shape[1])
        ev_res = ev.battery(n_shuffle=20, include_metrics=True)

        # Anti-cheating paired intervention & pathway audit
        audit = _run_anti_cheating_audit(
            model,
            te_gpu,
            trial_ids_te=data["trial_ids"][te_idx],
            subjects_te=win_subjects[te_idx],
            seed=args.seed + fold_num,
        )
        max_param_drift = max(max_param_drift, assert_model_parameters_unchanged(model, param_snap, atol=0.0))

        # Verify zero_eeg produces negligible/zero coupling logits in Ref-C
        zero_couple_max = audit["zero_eeg"]["couple_max_abs_logit"]
        assert zero_couple_max <= 1e-6, f"Ref-C zero_eeg couple_logits too large: {zero_couple_max:.3e}"
        assert audit["audio_max_abs_diff"] == 0.0
        assert audit["spk_of_slot_max_abs_diff"] == 0.0

        y_te = audit["labels"]
        n_fold = len(y_te)
        fold_weights.append(n_fold)
        pooled_labels.append(y_te)
        pooled_groups.append(win_content[te_idx])
        pooled_subjects.append(win_subjects[te_idx])
        fold_audit_records.append({
            "fold": fold_num,
            "te_idx": te_idx,
            "labels": y_te,
            "perms": audit["perms"],
            "pred_fused": audit["real_eeg"]["preds"],
            "pred_couple": audit["real_couple_preds"],
            "pred_zero": audit["zero_eeg"]["preds"],
            "fused_logits": audit["real_fused_logits"],
            "couple_logits": audit["real_couple_logits"],
        })

        for cname in AUDIT_INTERVENTIONS:
            ar = audit[cname]
            pooled_preds[cname].append(ar["preds"])
            pooled_fold_accs[cname].append(ar["fused_acc"])
            pathway_rows.append({
                "fold": str(fold_num),
                "intervention": cname,
                "coupling_only_acc": ar["coupling_only_acc"],
                "spatial_only_acc": ar["spatial_only_acc"],
                "fused_acc": ar["fused_acc"],
                "couple_max_abs_logit": ar["couple_max_abs_logit"],
                "fused_logit_rms": ar["fused_logit_rms"],
                "fused_identity_max_diff": ar["fused_identity_max_diff"],
            })

        trial_agg = _compute_trial_aggregated_accuracy(
            audit["real_fused_logits"],
            audit["real_couple_logits"],
            audit["perms"],
            y_te,
            data["trial_ids"][te_idx],
        )

        fold_rows.append({
            "fold": fold_num,
            "n_windows": n_fold,
            "n_trials": trial_agg["n_trials"],
            "best_epoch": best_epoch,
            "early_stop_reason": stop_reason,
            "val_selection_metric": val_metric_eff,
            "best_val_contribution": float(best_contrib),
            "best_val_fused_contrib": float(best_fused_c),
            "best_val_coupling_contrib": float(best_couple_c),
            "evaluator_acc": float(ev_res["accuracy"]),
            "trial_agg_fused_acc": trial_agg["trial_fused_acc"],
            "trial_agg_couple_acc": trial_agg["trial_couple_acc"],
            "evaluator_null_mean": float(ev_res["null_mean"]),
            "evaluator_null_trial": float(ev_res.get("null_trial", float("nan"))),
            "evaluator_zeros_acc": float(ev_res["zeros_accuracy"]),
            "evaluator_contribution": float(ev_res["contribution"]),
            "evaluator_p_perm": float(ev_res["p_permutation"]),
            "evaluator_collapse": float(ev_res["collapse"]),
            "macro_f1": float(ev_res["classification_metrics"]["macro_f1"]),
            "real_coupled_acc": audit["real_eeg"]["coupling_only_acc"],
            "real_spatial_acc": audit["real_eeg"]["spatial_only_acc"],
            "zero_fused_acc": audit["zero_eeg"]["fused_acc"],
            "zero_couple_max_abs": zero_couple_max,
            "shuffled_fused_acc": audit["shuffled_eeg"]["fused_acc"],
            "same_subj_diff_trial_acc": audit["same_subj_diff_trial"]["fused_acc"],
            "time_shift_acc": audit["time_shift"]["fused_acc"],
            "wrong_labels_acc": audit["wrong_labels_acc"],
            "mismatched_audio_fused_acc": audit["mismatched_audio"]["fused_acc"],
            "zero_brain_emb_fused_acc": audit["zero_brain_emb"]["fused_acc"],
            "band_weights_json": (
                json.dumps([round(float(x), 6) for x in torch.softmax(model.band_logits.detach(), dim=0).cpu().tolist()])
                if model.band_logits is not None
                else ""
            ),
        })
        if model.band_logits is not None:
            bw = [round(float(x), 4) for x in torch.softmax(model.band_logits.detach(), dim=0).cpu().tolist()]
            logger.info("Fold %02d Learned Band Weights: %s", fold_num, bw)
        logger.info(
            "Fold %02d (ep=%02d) | real=%.4f (couple=%.4f, spatial=%.4f) | zero=%.4f | shuf=%.4f | ssdt=%.4f | tshift=%.4f | mis=%.4f",
            fold_num,
            best_epoch,
            audit["real_eeg"]["fused_acc"],
            audit["real_eeg"]["coupling_only_acc"],
            audit["real_eeg"]["spatial_only_acc"],
            audit["zero_eeg"]["fused_acc"],
            audit["shuffled_eeg"]["fused_acc"],
            audit["same_subj_diff_trial"]["fused_acc"],
            audit["time_shift"]["fused_acc"],
            audit["mismatched_audio"]["fused_acc"],
        )

    # Pooled aggregations + strict consistency assertions
    all_y = np.concatenate(pooled_labels, axis=0)
    all_g = np.concatenate(pooled_groups, axis=0)
    all_s = np.concatenate(pooled_subjects, axis=0)

    pooled_accs: dict[str, float] = {}
    pooled_preds_all: dict[str, np.ndarray] = {}
    for cname in AUDIT_INTERVENTIONS:
        p_all = np.concatenate(pooled_preds[cname], axis=0)
        pooled_preds_all[cname] = p_all
        pooled_accs[cname] = verify_pooled_fold_consistency(
            pooled_fold_accs[cname], fold_weights, p_all, all_y, f"ref_c_{cname}"
        )

    pooled_accs["wrong_labels"] = float(np.average([fr["wrong_labels_acc"] for fr in fold_rows], weights=fold_weights))
    trial_agg_mean_fused = float(np.mean([fr["trial_agg_fused_acc"] for fr in fold_rows]))
    trial_agg_mean_couple = float(np.mean([fr["trial_agg_couple_acc"] for fr in fold_rows]))

    real_corr = (pooled_preds_all["real_eeg"] == all_y).astype(np.float64)
    zero_corr = (pooled_preds_all["zero_eeg"] == all_y).astype(np.float64)
    shuf_corr = (pooled_preds_all["shuffled_eeg"] == all_y).astype(np.float64)
    boot_real_vs_zero = paired_delta_group_bootstrap(real_corr, zero_corr, all_g, n_boot=args.n_boot, seed=args.seed)
    boot_real_vs_shuf = paired_delta_group_bootstrap(real_corr, shuf_corr, all_g, n_boot=args.n_boot, seed=args.seed + 13)

    subject_rows: list[dict[str, Any]] = []
    for sid in sorted(np.unique(all_s).tolist()):
        m = all_s == sid
        r_acc = float(np.mean(pooled_preds_all["real_eeg"][m] == all_y[m]))
        z_acc = float(np.mean(pooled_preds_all["zero_eeg"][m] == all_y[m]))
        s_acc = float(np.mean(pooled_preds_all["shuffled_eeg"][m] == all_y[m]))
        ma_acc = float(np.mean(pooled_preds_all["mismatched_audio"][m] == all_y[m]))
        subject_rows.append({
            "subject": int(sid),
            "n_windows": int(np.sum(m)),
            "real_acc": r_acc,
            "zero_acc": z_acc,
            "shuffled_acc": s_acc,
            "mismatched_audio_acc": ma_acc,
            "delta_real_vs_zero": r_acc - z_acc,
            "delta_real_vs_shuffled": r_acc - s_acc,
        })

    n_beat_zero = sum(1 for r in subject_rows if r["delta_real_vs_zero"] > 0.0)
    n_beat_shuf = sum(1 for r in subject_rows if r["delta_real_vs_shuffled"] > 0.0)

    _write_csv(run_dir / "ref_c_fold_metrics.csv", fold_rows)
    _write_csv(run_dir / "ref_c_anti_cheating_pathway.csv", pathway_rows)
    _write_csv(run_dir / "ref_c_subject_metrics.csv", subject_rows)
    (run_dir / "ref_c_training_histories.json").write_text(json.dumps(training_histories, indent=2), encoding="utf-8")
    error_audit_tables = _run_and_save_error_audit(
        run_dir,
        data,
        win_subjects,
        win_content,
        fold_audit_records,
        title=f"Ref-C Error-Distribution Audit ({run_id})",
    )
    pos_analysis_tables = _run_and_save_position_analysis(
        run_dir,
        data,
        bank,
        win_subjects,
        win_content,
        fold_audit_records,
        n_boot=args.n_boot,
        seed=args.seed,
        title=f"Within-Trial Temporal Position Diagnostic ({run_id})",
    )

    infer_ms_per_win = (1000.0 * infer_elapsed_sec / max(infer_windows_total, 1))
    meta_out = {
        "run_id": run_id,
        "experiment": "Ref-C",
        "norm_mode": args.norm_mode,
        "eeg_backbone": args.eeg_backbone,
        "conformer_heads": args.conformer_heads,
        "conformer_dim": args.conformer_dim,
        "use_multilag": args.use_multilag,
        "lags": list(args.lags) if args.use_multilag else [0],
        "use_e7": args.use_e7,
        "use_bilateral": args.use_bilateral,
        "n_segments": args.n_segments,
        "use_onset": args.use_onset,
        "audio_feature_type": args.audio_feature_type,
        "audio_n_bands": int(args.audio_n_bands if args.audio_feature_type != "broadband" else 1),
        "align_mode": args.align_mode,
        "lambda_nce": args.lambda_nce,
        "lambda_rank": args.lambda_rank,
        "nce_tau": args.nce_tau,
        "rank_margin": args.rank_margin,
        "w_aux": args.w_aux,
        "w_adv": args.w_adv,
        "loss_mode": args.loss_mode,
        "cache_version": args.cache_version,
        "bad_ch_policy": args.bad_ch_policy,
        "val_metric": val_metric_eff,
        "init_dir": str(args.init_dir) if args.init_dir else None,
        "teacher_oof_dir": str(args.teacher_oof_dir) if args.teacher_oof_dir else None,
        "teacher_montage": args.teacher_montage if args.teacher_oof_dir else None,
        "lambda_distill": args.lambda_distill,
        "distill_temperature": args.distill_temperature,
        "montage": args.montage,
        "ref_mode": args.ref_mode,
        "split_mode": args.split_mode,
        "folds_evaluated": [int(f["fold"]) for f in folds],
        "window_sec": args.window_sec,
        "hop_sec": args.hop_sec,
        "seed": args.seed,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "weight_decay": args.weight_decay,
        "patience": args.patience,
        "n_params": n_params,
        "n_eeg_encoder_params": n_eeg_encoder_params,
        "parameter_breakdown": param_breakdown,
        "receptive_field": receptive_field_val,
        "common_receptive_field": receptive_field_val,
        "eeg_receptive_field": eeg_receptive_field_val,
        "eeg_norm_type": arch_meta.get("eeg_norm_type"),
        "audio_norm_type": arch_meta.get("audio_norm_type"),
        "eeg_norm_groups": eeg_norm_groups,
        "temporal_mixing_type": arch_meta.get("temporal_mixing_type"),
        "attention_config": arch_meta.get("attention_config"),
        "graph_adjacency": arch_meta.get("graph_adjacency"),
        "kernel_sizes": arch_meta.get("kernel_sizes"),
        "dilations": arch_meta.get("dilations"),
        "pre_cropped_in_encoder": arch_meta.get("pre_cropped_in_encoder"),
        "cropped_seq_len": cropped_len_val,
        "preprocessing": {
            "dsp_mode": getattr(args, "dsp_mode", "offline"),
            "notch_hz": 60.0,
            "bandpass_hz": [1.0, 40.0],
            "target_fs_hz": 64,
            "eeg_zscore_scope": (
                args.causal_norm_mode
                if getattr(args, "dsp_mode", "offline") == "causal_mode_b"
                else "full_unmasked_trial"
            ),
            "causal_norm_mode": (
                args.causal_norm_mode if getattr(args, "dsp_mode", "offline") == "causal_mode_b" else None
            ),
            "causal_warmup_sec": (
                float(args.causal_warmup_sec) if getattr(args, "dsp_mode", "offline") == "causal_mode_b" else None
            ),
            "causal_chunk_ms": (
                float(args.causal_chunk_ms) if getattr(args, "dsp_mode", "offline") == "causal_mode_b" else None
            ),
            "audio_candidate_bank": bank.get("construction", "qmatch"),
            "ref_mode": args.ref_mode,
            "montage": args.montage,
            "selected_channels": selected_channels,
            "align_mode": args.align_mode,
        },
        "checkpoint_sha256": ckpt_hashes,
        "frozen_eval_param_drift": max_param_drift,
        "hf_revision_pinned": PINNED_REVISION,
        "audio_only_probe": probe,
        "elapsed_sec": round(time.time() - t_start, 2),
        "inference_latency_ms_per_window": round(infer_ms_per_win, 4),
        "env": collect_environment_metadata(str(REPO_ROOT)),
    }
    (run_dir / "ref_c_experiment_metadata.json").write_text(json.dumps(meta_out, indent=2), encoding="utf-8")

    summary = {
        "run_dir": str(run_dir),
        "metadata": meta_out,
        "pooled_accuracy": pooled_accs,
        "trial_agg_mean_fused_acc": trial_agg_mean_fused,
        "trial_agg_mean_couple_acc": trial_agg_mean_couple,
        "boot_real_vs_zero": boot_real_vs_zero,
        "boot_real_vs_shuf": boot_real_vs_shuf,
        "n_subjects_beat_zero": n_beat_zero,
        "n_subjects_beat_shuffled": n_beat_shuf,
        "n_subjects_total": len(subject_rows),
        "fold_metrics": fold_rows,
        "subject_metrics": subject_rows,
        "error_audit_summary": error_audit_tables["summary"],
        "position_analysis_summary": pos_analysis_tables["summary"],
    }
    (run_dir / "ref_c_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    report = [
        f"# Ref-C Training & Anti-Cheating Audit Report (`norm_mode={args.norm_mode}`)",
        "",
        "## 1. Pooled Results & Negative Controls",
        f"- Cropped temporal length: `{cropped_len_val}` (`receptive_field={receptive_field_val}`).",
        f"- Audio-only probe: `{probe['accuracy']:.4f}` (gate `<= 0.2800`).",
        f"- **`real_eeg` pooled accuracy (10s windows):** **`{pooled_accs['real_eeg']:.4f}`**",
        f"- **30s trial-aggregated accuracy (separate metric):** fused=`{trial_agg_mean_fused:.4f}`, coupling=`{trial_agg_mean_couple:.4f}`",
        f"- **`zero_eeg` pooled accuracy:** **`{pooled_accs['zero_eeg']:.4f}`** (`couple_logits <= 1e-6` verified)",
        f"- **`shuffled_eeg` pooled accuracy:** **`{pooled_accs['shuffled_eeg']:.4f}`**",
        f"- **`same_subj_diff_trial` pooled accuracy:** **`{pooled_accs['same_subj_diff_trial']:.4f}`**",
        f"- **`time_shift` pooled accuracy:** **`{pooled_accs['time_shift']:.4f}`**",
        f"- **`wrong_labels` pooled accuracy:** **`{pooled_accs['wrong_labels']:.4f}`**",
        f"- **`mismatched_audio` pooled accuracy:** **`{pooled_accs['mismatched_audio']:.4f}`**",
        f"- **`zero_brain_emb` pooled accuracy:** **`{pooled_accs['zero_brain_emb']:.4f}`**",
        "",
        "## 2. Exploratory Paired Gains & Listener Consistency",
        f"- `real_eeg` vs `zero_eeg`: `{boot_real_vs_zero['delta']:+.4f}` (95% exploratory CI `[{boot_real_vs_zero['ci_low']:+.4f}, {boot_real_vs_zero['ci_high']:+.4f}]`, `n_groups={boot_real_vs_zero['n_groups']}`).",
        f"- `real_eeg` vs `shuffled_eeg`: `{boot_real_vs_shuf['delta']:+.4f}` (95% exploratory CI `[{boot_real_vs_shuf['ci_low']:+.4f}, {boot_real_vs_shuf['ci_high']:+.4f}]`).",
        f"- Subjects beating `zero_eeg`: **`{n_beat_zero}/{len(subject_rows)}`**; beating `shuffled_eeg`: **`{n_beat_shuf}/{len(subject_rows)}`** (listeners shared across within-subject folds).",
        "",
        "## 3. Per-Fold Summary",
        "| Fold | Real Acc | Zero Acc | Shuffled Acc | Mismatched Audio | Zero Brain Emb | Evaluator `null_trial` |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for fr in fold_rows:
        report.append(
            f"| `{fr['fold']:02d}` | `{fr['evaluator_acc']:.4f}` | `{fr['zero_fused_acc']:.4f}` | "
            f"`{fr['shuffled_fused_acc']:.4f}` | `{fr['mismatched_audio_fused_acc']:.4f}` | "
            f"`{fr['zero_brain_emb_fused_acc']:.4f}` | `{fr['evaluator_null_trial']:.4f}` |"
        )
    (run_dir / "REF_C_TRAINING_AND_AUDIT_REPORT.md").write_text("\n".join(report), encoding="utf-8")

    logger.info(
        "DONE Ref-C | real=%.4f zero=%.4f shuf=%.4f mis=%.4f | subjects>zero=%d/%d | out=%s",
        pooled_accs["real_eeg"],
        pooled_accs["zero_eeg"],
        pooled_accs["shuffled_eeg"],
        pooled_accs["mismatched_audio"],
        n_beat_zero,
        len(subject_rows),
        run_dir,
    )
    return summary


@torch.no_grad()
def _predict_canonical_couple_logits(
    model: RefCAADModel,
    split_gpu: Any,
    batch_size: int = 256,
) -> np.ndarray:
    """Predict canonical-order `(N, 4)` `couple_logits` using EEG + unpermuted candidates `A`."""
    model.eval()
    preds: list[np.ndarray] = []
    for s0 in range(0, split_gpu.N, batch_size):
        s1 = min(s0 + batch_size, split_gpu.N)
        out = model(
            eeg=split_gpu.eeg[s0:s1],
            audio=[split_gpu.A[s0:s1, k] for k in range(split_gpu.K)],
        )
        preds.append(out["couple_logits"].detach().cpu().numpy().astype(np.float32))
    return np.concatenate(preds, axis=0)


def run_oof_teacher_generation(args: argparse.Namespace) -> dict[str, Any]:
    """Generate strict trial/content-disjoint OOF 32ch teacher predictions for every outer fold."""
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    cdir = get_default_cache_dir(args.cache_dir)
    h12 = _load_h12()
    h16 = _load_h16()
    selected_channels = resolve_montage_channels(args.montage)

    data, bank, probe = _load_ref_c_dataset_and_bank(args, cdir, seed=args.seed)
    win_subjects = subject_per_window(data)
    win_content = content_per_window(data)
    folds = load_within_splits(cache_dir=cdir)
    if args.folds is not None:
        fset = set(args.folds)
        folds = [f for f in folds if int(f["fold"]) in fset]

    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_dir = (
        Path(args.out_dir)
        if args.out_dir
        else (REPO_ROOT / "outputs" / f"ref_c_oof_teacher_{args.montage}_{args.loss_mode}_s{args.seed}_{ts}")
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_root = out_dir / "teacher_ckpts"
    ckpt_root.mkdir(parents=True, exist_ok=True)

    val_metric_eff = (
        ("coupling" if (args.lambda_nce > 0 or args.lambda_rank > 0) else "fused")
        if args.val_metric == "auto"
        else args.val_metric
    )

    outer_summaries: dict[str, Any] = {}
    for fold_info in folds:
        fold_num = int(fold_info["fold"])
        tr_idx, te_idx = get_official_split_windows(data, fold_info)
        inner_tr, inner_vl = carve_inner_val_content(data, tr_idx, val_frac=0.2, seed=args.seed + fold_num)

        fp = compute_distill_config_fingerprint(
            teacher_montage=args.montage,
            ref_mode=args.ref_mode,
            cache_version=args.cache_version,
            align_mode=args.align_mode,
            bad_ch_policy=args.bad_ch_policy,
            norm_mode=args.norm_mode,
            n_segments=args.n_segments,
            loss_mode=args.loss_mode,
            lambda_nce=args.lambda_nce,
            lambda_rank=args.lambda_rank,
            window_sec=args.window_sec,
            hop_sec=args.hop_sec,
            seed=args.seed,
            n_inner_folds=args.n_inner_folds,
            outer_fold=fold_num,
        )

        # Resume if complete OOF file for this outer fold already matches fingerprint
        oof_npz = out_dir / f"oof_fold_{fold_num:02d}.npz"
        oof_man = out_dir / f"oof_fold_{fold_num:02d}_manifest.json"
        if oof_npz.exists() and oof_man.exists():
            try:
                _ = load_and_verify_oof_teacher_targets(
                    out_dir,
                    outer_fold=fold_num,
                    data=data,
                    inner_tr_idx=inner_tr,
                    expected_fingerprint=fp,
                )
                logger.info("Resuming: verified OOF targets already exist for outer fold %02d", fold_num)
                outer_summaries[f"fold_{fold_num:02d}"] = {"status": "resumed", "fingerprint": fp}
                continue
            except Exception:
                pass

        inner_splits = build_content_disjoint_inner_folds(
            data, inner_tr, n_inner_folds=args.n_inner_folds, seed=args.seed + fold_num
        )
        pos_map = {int(g): i for i, g in enumerate(inner_tr.tolist())}
        oof_logits_full = np.full((len(inner_tr), 4), np.nan, dtype=np.float32)
        inner_fold_ids = np.full(len(inner_tr), -1, dtype=np.int64)
        ckpt_ids: list[str] = []
        inner_audit: list[dict[str, Any]] = []

        te_set = set(te_idx.tolist())
        vl_set = set(inner_vl.tolist())
        te_tids = set(data["trial_ids"][te_idx].tolist())
        vl_tids = set(data["trial_ids"][inner_vl].tolist())

        for j, (teacher_pool_idx, oof_idx) in enumerate(inner_splits):
            teacher_tr_idx, teacher_es_idx = carve_inner_val_content(
                data, teacher_pool_idx, val_frac=0.2, seed=args.seed + 100 * fold_num + j
            )
            # Hard isolation assertions before training
            pool_set = set(teacher_pool_idx.tolist())
            oof_set = set(oof_idx.tolist())
            assert not (pool_set & oof_set), "OOF overlap in teacher pool!"
            assert not (pool_set & te_set), "Outer test leaked into teacher pool!"
            assert not (pool_set & vl_set), "Student inner_vl leaked into teacher pool!"
            pool_tids = set(data["trial_ids"][teacher_pool_idx].tolist())
            assert not (pool_tids & set(data["trial_ids"][oof_idx].tolist())), "Trial overlap!"
            assert not (pool_tids & te_tids), "Outer test trial overlap!"
            assert not (pool_tids & vl_tids), "Student inner_vl trial overlap!"

            t_tr_gpu = h16.MultiViewGPUSplitTensors(data, bank, teacher_tr_idx, device, train=True)
            t_es_gpu = h16.MultiViewGPUSplitTensors(data, bank, teacher_es_idx, device, train=False)
            t_oof_gpu = h16.MultiViewGPUSplitTensors(data, bank, oof_idx, device, train=False)
            sampler = SubjectBatchSampler(win_subjects[teacher_tr_idx], args.batch_size, seed=args.seed + 100 * fold_num + j)

            set_seed(h12._mode_seed(args.seed + 100 * fold_num + j, "eeg"))
            t_model = _build_ref_c_model(args, len(selected_channels), device)
            opt = torch.optim.AdamW(t_model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
            sch = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", factor=0.5, patience=5, min_lr=1e-6)

            ckpt_path = ckpt_root / f"teacher_f{fold_num:02d}_in{j:02d}.pt"
            best_c, best_ep, bad = -9e9, 0, 0
            for ep in range(1, args.epochs + 1):
                _run_ref_c_epoch(
                    t_model,
                    t_tr_gpu,
                    sampler,
                    opt,
                    lambda_nce=args.lambda_nce,
                    lambda_rank=args.lambda_rank,
                    nce_tau=args.nce_tau,
                    rank_margin=args.rank_margin,
                    w_aux=args.w_aux,
                    w_adv=args.w_adv,
                    loss_mode=args.loss_mode,
                )
                es_c = _fast_val_contributions(t_model, t_es_gpu, n_shuffle=3, seed=7)
                score = es_c[val_metric_eff]
                sch.step(score)
                if score > best_c:
                    best_c, best_ep, bad = score, ep, 0
                    torch.save(t_model.state_dict(), ckpt_path)
                else:
                    bad += 1
                if bad >= args.patience:
                    break

            t_model.load_state_dict(torch.load(ckpt_path, map_location=device))
            oof_preds = _predict_canonical_couple_logits(t_model, t_oof_gpu)
            oof_acc = float(np.mean(np.argmax(oof_preds, axis=1) == bank["pos"][oof_idx]))

            for k_row, g in enumerate(oof_idx.tolist()):
                idx_pos = pos_map[int(g)]
                oof_logits_full[idx_pos] = oof_preds[k_row]
                inner_fold_ids[idx_pos] = j

            ckpt_sha = compute_file_sha256(ckpt_path)
            ckpt_ids.append(f"{ckpt_path.name}:{ckpt_sha[:12]}")
            inner_audit.append({
                "inner_fold": j,
                "n_teacher_train_windows": int(len(teacher_tr_idx)),
                "n_teacher_es_windows": int(len(teacher_es_idx)),
                "n_oof_windows": int(len(oof_idx)),
                "n_oof_unique_contents": int(len(np.unique(win_content[oof_idx]))),
                "best_epoch": int(best_ep),
                "teacher_es_contrib": float(best_c),
                "oof_couple_acc": oof_acc,
            })
            logger.info(
                "OOF Teacher F%02d/in%02d | ep=%02d es_c=%.4f oof_acc=%.4f | n_oof=%d",
                fold_num,
                j,
                best_ep,
                best_c,
                oof_acc,
                len(oof_idx),
            )

        npz_p, man_p = save_oof_teacher_targets(
            out_dir,
            outer_fold=fold_num,
            data=data,
            inner_tr_idx=inner_tr,
            oof_logits_canonical=oof_logits_full,
            inner_fold_ids=inner_fold_ids,
            config_fingerprint=fp,
            teacher_ckpt_ids=ckpt_ids,
            inner_folds_audit=inner_audit,
        )
        mean_oof_acc = float(np.mean(np.argmax(oof_logits_full, axis=1) == bank["pos"][inner_tr]))
        outer_summaries[f"fold_{fold_num:02d}"] = {
            "oof_npz": str(npz_p),
            "manifest": str(man_p),
            "fingerprint": fp,
            "mean_oof_couple_acc": mean_oof_acc,
            "n_windows": int(len(inner_tr)),
        }
        logger.info("Saved verified OOF fold %02d | oof_acc=%.4f | dir=%s", fold_num, mean_oof_acc, out_dir)

    return {"out_dir": str(out_dir), "probe": probe, "folds": outer_summaries}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train Ref-C boundary-free EEG-only AAD with anti-cheating audit")
    p.add_argument("--norm-mode", default="group", choices=["group", "step_layer"])
    p.add_argument("--eeg-backbone", default="ref_c", choices=list(VALID_EEG_BACKBONES))
    p.add_argument("--conformer-heads", type=int, default=4)
    p.add_argument("--conformer-dim", type=int, default=24)
    p.add_argument("--lambda-nce", type=float, default=0.0)
    p.add_argument("--lambda-rank", type=float, default=0.0)
    p.add_argument("--nce-tau", type=float, default=1.0)
    p.add_argument("--rank-margin", type=float, default=0.5)
    p.add_argument("--w-aux", type=float, default=0.3)
    p.add_argument("--w-adv", type=float, default=0.3)
    p.add_argument("--loss-mode", default="L1", choices=["L0", "L1", "L2", "L3", "L4"])
    p.add_argument("--val-metric", default="auto", choices=["auto", "coupling", "fused"])
    p.add_argument("--use-multilag", action="store_true")
    p.add_argument("--lags", type=int, nargs="+", default=[0, 4, 8, 12, 16])
    p.add_argument("--lag-sweep-only", action="store_true")
    p.add_argument("--error-audit-only", action="store_true")
    p.add_argument("--position-analysis-only", action="store_true")
    p.add_argument("--export-logits-only", action="store_true")
    p.add_argument("--export-prefix", default="h1b")
    p.add_argument("--ckpt-dir", default=None)
    p.add_argument("--use-e7", action="store_true")
    p.add_argument("--use-bilateral", action="store_true")
    p.add_argument("--n-segments", type=int, default=1)
    p.add_argument("--use-onset", action="store_true")
    p.add_argument(
        "--audio-feature-type",
        default="broadband",
        choices=["broadband", "gammatone8", "gammatone8_modeq4_8_qmatch"],
    )
    p.add_argument("--audio-n-bands", type=int, default=8)
    p.add_argument("--align-mode", default="legacy", choices=["legacy", "anchor_pad", "abs_time_pad"])
    p.add_argument("--dsp-mode", default="offline", choices=["offline", "causal_mode_b"])
    p.add_argument("--causal-norm-mode", default="rolling_30s", choices=["rolling_30s", "window_10s", "expanding", "ewma"])
    p.add_argument("--causal-warmup-sec", type=float, default=0.5)
    p.add_argument("--causal-chunk-ms", type=float, default=500.0)
    p.add_argument("--cache-version", default="v1_legacy", choices=["v1_legacy", "v2_repaired"])
    p.add_argument("--rebuild-cache", action="store_true")
    p.add_argument("--bad-ch-policy", default="keep", choices=["keep", "mask_zero", "exclude_trial"])
    p.add_argument("--init-dir", default=None)
    p.add_argument("--generate-oof-teacher", action="store_true")
    p.add_argument("--n-inner-folds", type=int, default=5)
    p.add_argument("--teacher-oof-dir", default=None)
    p.add_argument("--teacher-montage", default="full_32ch")
    p.add_argument("--lambda-distill", type=float, default=0.0)
    p.add_argument("--distill-temperature", type=float, default=2.0)
    p.add_argument("--montage", default="temporal_6ch_fc_cp")
    p.add_argument("--ref-mode", default="good_subset_car")
    p.add_argument("--split-mode", default="within", choices=["within"])
    p.add_argument("--window-sec", type=float, default=10.0)
    p.add_argument("--hop-sec", type=float, default=5.0)
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--patience", type=int, default=12)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--seeds", type=int, nargs="+", default=None)
    p.add_argument("--n-boot", type=int, default=500)
    p.add_argument("--folds", type=int, nargs="+", default=None)
    p.add_argument("--cache-dir", default=None)
    p.add_argument("--num-workers", type=int, default=1, help="Parallel worker processes for trial preprocessing.")
    p.add_argument("--out-dir", default=None)
    p.add_argument("--cpu", action="store_true")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> dict[str, Any]:
    args = parse_args(argv)
    if args.generate_oof_teacher:
        return run_oof_teacher_generation(args)
    if args.lag_sweep_only:
        return run_ref_c_lag_diagnostic(args)
    if args.export_logits_only:
        return run_ref_c_logit_export(args)
    if args.error_audit_only or args.position_analysis_only:
        if not args.ckpt_dir:
            flag = "--position-analysis-only" if args.position_analysis_only else "--error-audit-only"
            raise ValueError(f"--ckpt-dir is required when {flag} is set")
        return run_ref_c_error_audit(args)
    if args.seeds:
        results = {}
        accs = []
        for s in args.seeds:
            args_s = argparse.Namespace(**vars(args))
            args_s.seed = int(s)
            res = run_ref_c_training(args_s)
            results[str(s)] = res
            accs.append(res["pooled_accuracy"]["real_eeg"])
        logger.info(
            "MULTI-SEED Ref-C (%s) | mean=%.4f std=%.4f | per_seed=%s",
            args.seeds,
            float(np.mean(accs)),
            float(np.std(accs)),
            {k: round(v["pooled_accuracy"]["real_eeg"], 4) for k, v in results.items()},
        )
        return {"seeds": results, "mean_real_acc": float(np.mean(accs)), "std_real_acc": float(np.std(accs))}
    return run_ref_c_training(args)


if __name__ == "__main__":
    main()
