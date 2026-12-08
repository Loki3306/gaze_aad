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
from src.data.maestro_builder import build_eeg_subset_dataset
from src.evaluation.boundary_free_coupling import compute_file_sha256, verify_pooled_fold_consistency
from src.evaluation.confidence_forensics import compute_pathway_metrics
from src.evaluation.maestro_evaluator import Evaluator
from src.evaluation.temporal_artifact_analysis import (
    assert_model_parameters_unchanged,
    paired_delta_group_bootstrap,
    snapshot_model_parameters,
    verify_intervention_invariance,
)
from src.models.ref_c_aad import RefCAADModel
from src.training.wave1_losses import wave1_total_loss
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


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def _run_ref_c_epoch(
    model: RefCAADModel,
    tr_gpu: Any,
    sampler: SubjectBatchSampler,
    optimizer: torch.optim.Optimizer,
    lambda_nce: float = 0.0,
    lambda_rank: float = 0.0,
    rank_margin: float = 0.5,
) -> float:
    model.train(True)
    total_l, nb = 0.0, 0
    for idx_list in sampler:
        b = torch.tensor(idx_list, dtype=torch.long, device=tr_gpu.device)
        bsz = b.numel()
        perm = torch.argsort(torch.rand(bsz, tr_gpu.K, device=tr_gpu.device), dim=1)
        idx_exp = perm.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, tr_gpu.T, tr_gpu.F)
        cands = torch.gather(tr_gpu.A[b], 1, idx_exp)
        label = (perm == tr_gpu.pos[b].unsqueeze(1)).nonzero(as_tuple=False)[:, 1]

        out = model(
            eeg=tr_gpu.eeg[b],
            audio=[cands[:, k] for k in range(tr_gpu.K)],
            spk_of_slot=perm,
        )
        loss, _ = wave1_total_loss(
            out,
            label,
            tr_gpu.subj[b],
            model.head,
            spk_label=tr_gpu.att[b],
            lambda_nce=lambda_nce,
            lambda_rank=lambda_rank,
            rank_margin=rank_margin,
        )
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        total_l += float(loss.detach())
        nb += 1
    return total_l / max(nb, 1)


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
        auds_list.append(torch.stack([model.audio_encoder(vl_gpu.eval_cands[s0:s1, k]) for k in range(k_cands)], dim=1))
    embs = torch.cat(embs_list, dim=0)
    auds = torch.cat(auds_list, dim=0)

    def _accs_for_perm(p_idx: torch.Tensor | None) -> tuple[float, float]:
        corr_fused, corr_couple = 0, 0
        for s0 in range(0, n_tot, chunk):
            s1 = min(s0 + chunk, n_tot)
            e_b = embs[s0:s1] if p_idx is None else embs[p_idx[s0:s1]]
            a_b = [auds[s0:s1, k] for k in range(k_cands)]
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
    return {
        "fused": float(real_f - (sum(nulls_f) / max(len(nulls_f), 1))),
        "coupling": float(real_c - (sum(nulls_c) / max(len(nulls_c), 1))),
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

    y = np.concatenate(labels_all, axis=0)
    out_dict: dict[str, Any] = {
        "labels": y,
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
    return out_dict


def run_ref_c_training(args: argparse.Namespace) -> dict[str, Any]:
    t_start = time.time()
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    cdir = get_default_cache_dir(args.cache_dir)
    h12 = _load_h12()
    h16 = _load_h16()
    selected_channels = resolve_montage_channels(args.montage)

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
    assert probe["accuracy"] <= 0.28, f"Audio-only probe exceeded shortcut gate: {probe['accuracy']:.4f}"

    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    norm_tag = "stepnorm" if args.norm_mode == "step_layer" else "groupnorm"
    a2_tag = ""
    if args.lambda_nce > 0 or args.lambda_rank > 0:
        a2_tag = f"_nce{args.lambda_nce:g}_rank{args.lambda_rank:g}"
    val_metric_eff = (
        ("coupling" if (args.lambda_nce > 0 or args.lambda_rank > 0) else "fused")
        if args.val_metric == "auto"
        else args.val_metric
    )
    run_id = (
        f"ref_c_{norm_tag}{a2_tag}_{args.montage}_{args.ref_mode}_"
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
    ckpt_hashes: dict[str, str] = {}

    fold_weights: list[int] = []
    pooled_labels: list[np.ndarray] = []
    pooled_groups: list[np.ndarray] = []
    pooled_subjects: list[np.ndarray] = []
    pooled_preds: dict[str, list[np.ndarray]] = {c: [] for c in AUDIT_INTERVENTIONS}
    pooled_fold_accs: dict[str, list[float]] = {c: [] for c in AUDIT_INTERVENTIONS}

    n_params = 0
    receptive_field_val = 0
    cropped_len_val = 0
    max_param_drift = 0.0

    for fold_info in folds:
        fold_num = int(fold_info["fold"])
        tr_idx, te_idx = get_official_split_windows(data, fold_info)
        inner_tr, inner_vl = carve_inner_val_content(data, tr_idx, val_frac=0.2, seed=args.seed + fold_num)

        tr_gpu = h16.MultiViewGPUSplitTensors(data, bank, inner_tr, device, train=True)
        vl_gpu = h16.MultiViewGPUSplitTensors(data, bank, inner_vl, device, train=False)
        te_gpu = h16.MultiViewGPUSplitTensors(data, bank, te_idx, device, train=False)
        sampler = SubjectBatchSampler(win_subjects[inner_tr], args.batch_size, seed=args.seed + fold_num)

        set_seed(h12._mode_seed(args.seed + fold_num, "eeg"))
        model = RefCAADModel(
            n_eeg_ch=len(selected_channels),
            norm_mode=args.norm_mode,
        ).to(device)
        n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        receptive_field_val = model.receptive_field

        opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
        sch = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", factor=0.5, patience=5, min_lr=1e-6)
        ckpt_path = run_dir / f"fold_{fold_num:02d}.pt"
        best_contrib, best_fused_c, best_couple_c, best_epoch, bad = -9e9, 0.0, 0.0, 0, 0

        for ep in range(1, args.epochs + 1):
            _run_ref_c_epoch(
                model,
                tr_gpu,
                sampler,
                opt,
                lambda_nce=args.lambda_nce,
                lambda_rank=args.lambda_rank,
                rank_margin=args.rank_margin,
            )
            val_contribs = _fast_val_contributions(model, vl_gpu, n_shuffle=3, seed=7)
            val_score = val_contribs[val_metric_eff]
            sch.step(val_score)
            if val_score > best_contrib:
                best_contrib = val_score
                best_fused_c = val_contribs["fused"]
                best_couple_c = val_contribs["coupling"]
                best_epoch = ep
                torch.save(model.state_dict(), ckpt_path)
                bad = 0
            else:
                bad += 1
            if bad >= args.patience:
                break

        model.load_state_dict(torch.load(ckpt_path, map_location=device))
        model.eval()
        ckpt_hashes[f"fold_{fold_num:02d}"] = compute_file_sha256(ckpt_path)
        param_snap = snapshot_model_parameters(model)

        # Official Evaluator battery on 578-sample cropped representations
        ev = Evaluator(model, list(te_gpu.iter_eval_batches(256)), device, strata={"trial": data["trial_ids"][te_idx]})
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

        fold_rows.append({
            "fold": fold_num,
            "n_windows": n_fold,
            "best_epoch": best_epoch,
            "val_selection_metric": val_metric_eff,
            "best_val_contribution": float(best_contrib),
            "best_val_fused_contrib": float(best_fused_c),
            "best_val_coupling_contrib": float(best_couple_c),
            "evaluator_acc": float(ev_res["accuracy"]),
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
            "mismatched_audio_fused_acc": audit["mismatched_audio"]["fused_acc"],
            "zero_brain_emb_fused_acc": audit["zero_brain_emb"]["fused_acc"],
        })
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

    meta_out = {
        "run_id": run_id,
        "experiment": "Ref-C",
        "norm_mode": args.norm_mode,
        "lambda_nce": args.lambda_nce,
        "lambda_rank": args.lambda_rank,
        "rank_margin": args.rank_margin,
        "val_metric": val_metric_eff,
        "montage": args.montage,
        "ref_mode": args.ref_mode,
        "split_mode": args.split_mode,
        "window_sec": args.window_sec,
        "hop_sec": args.hop_sec,
        "seed": args.seed,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "weight_decay": args.weight_decay,
        "patience": args.patience,
        "n_params": n_params,
        "receptive_field": receptive_field_val,
        "cropped_seq_len": cropped_len_val,
        "checkpoint_sha256": ckpt_hashes,
        "frozen_eval_param_drift": max_param_drift,
        "hf_revision_pinned": PINNED_REVISION,
        "audio_only_probe": probe,
        "elapsed_sec": round(time.time() - t_start, 2),
        "env": collect_environment_metadata(str(REPO_ROOT)),
    }
    (run_dir / "ref_c_experiment_metadata.json").write_text(json.dumps(meta_out, indent=2), encoding="utf-8")

    summary = {
        "run_dir": str(run_dir),
        "metadata": meta_out,
        "pooled_accuracy": pooled_accs,
        "boot_real_vs_zero": boot_real_vs_zero,
        "boot_real_vs_shuf": boot_real_vs_shuf,
        "n_subjects_beat_zero": n_beat_zero,
        "n_subjects_beat_shuffled": n_beat_shuf,
        "n_subjects_total": len(subject_rows),
        "fold_metrics": fold_rows,
        "subject_metrics": subject_rows,
    }
    (run_dir / "ref_c_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    report = [
        f"# Ref-C Training & Anti-Cheating Audit Report (`norm_mode={args.norm_mode}`)",
        "",
        "## 1. Pooled Results & Negative Controls",
        f"- Cropped temporal length: `{cropped_len_val}` (`receptive_field={receptive_field_val}`).",
        f"- Audio-only probe: `{probe['accuracy']:.4f}` (gate `<= 0.2800`).",
        f"- **`real_eeg` pooled accuracy:** **`{pooled_accs['real_eeg']:.4f}`**",
        f"- **`zero_eeg` pooled accuracy:** **`{pooled_accs['zero_eeg']:.4f}`** (`couple_logits <= 1e-6` verified)",
        f"- **`shuffled_eeg` pooled accuracy:** **`{pooled_accs['shuffled_eeg']:.4f}`**",
        f"- **`same_subj_diff_trial` pooled accuracy:** **`{pooled_accs['same_subj_diff_trial']:.4f}`**",
        f"- **`time_shift` pooled accuracy:** **`{pooled_accs['time_shift']:.4f}`**",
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


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train Ref-C boundary-free EEG-only AAD with anti-cheating audit")
    p.add_argument("--norm-mode", default="group", choices=["group", "step_layer"])
    p.add_argument("--lambda-nce", type=float, default=0.0)
    p.add_argument("--lambda-rank", type=float, default=0.0)
    p.add_argument("--rank-margin", type=float, default=0.5)
    p.add_argument("--val-metric", default="auto", choices=["auto", "coupling", "fused"])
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
    p.add_argument("--n-boot", type=int, default=500)
    p.add_argument("--folds", type=int, nargs="+", default=None)
    p.add_argument("--cache-dir", default=None)
    p.add_argument("--out-dir", default=None)
    p.add_argument("--cpu", action="store_true")
    return p.parse_args(argv)


if __name__ == "__main__":
    run_ref_c_training(parse_args())
