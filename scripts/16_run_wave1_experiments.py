"""Wave 1 runner: Referencing (Ref-A..D), Lag (A3-diag/A3b), Objectives (A2), & Onset Audio (A1a)."""

from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data.hf_streaming import DEFAULT_REPO_ID, PINNED_REVISION, get_default_cache_dir
from src.data.maestro_builder import build_eeg_subset_dataset
from src.data.trial_loader import load_metadata_bundle
from src.evaluation.maestro_evaluator import Evaluator
from src.evaluation.montage_comparison import (
    compare_summaries_paired,
    compute_per_subject_accuracy,
)
from src.models.maestro_classification import AADModel
from src.models.wave1_aad import (
    Wave1AADModel,
    audio_only_probe_multiview,
    make_multiview_candidate_bank,
)
from src.preprocessing.audio_preprocessing import audio_only_probe, make_candidate_bank
from src.preprocessing.montage import resolve_montage_channels
from src.preprocessing.windowing import (
    SubjectBatchSampler,
    carve_inner_val,
    carve_inner_val_content,
    compute_global_content_holdout,
    content_per_window,
    get_official_split_windows,
    subject_per_window,
)
from src.splits.official_split_loader import load_loso_splits, load_within_splits
from src.training.wave1_losses import wave1_total_loss
from src.utils.logging import get_logger
from src.utils.reproducibility import collect_environment_metadata, set_seed

logger = get_logger("wave1_experiments")

WAVE1_EXPS: dict[str, dict[str, Any]] = {
    "Ref-A": {"ref_mode": "subset_car", "lambda_nce": 0.0, "lambda_rank": 0.0, "use_multilag": False, "use_onset": False},
    "Ref-B": {"ref_mode": "good_subset_car", "lambda_nce": 0.0, "lambda_rank": 0.0, "use_multilag": False, "use_onset": False},
    "Ref-C": {"ref_mode": "robust_median_car", "lambda_nce": 0.0, "lambda_rank": 0.0, "use_multilag": False, "use_onset": False},
    "Ref-D": {"ref_mode": "none", "lambda_nce": 0.0, "lambda_rank": 0.0, "use_multilag": False, "use_onset": False},
    "A2b": {"ref_mode": "subset_car", "lambda_nce": 0.3, "lambda_rank": 0.0, "use_multilag": False, "use_onset": False},
    "A2c": {"ref_mode": "subset_car", "lambda_nce": 0.0, "lambda_rank": 0.3, "use_multilag": False, "use_onset": False},
    "A2d": {"ref_mode": "subset_car", "lambda_nce": 0.3, "lambda_rank": 0.3, "use_multilag": False, "use_onset": False},
    "A3b": {"ref_mode": "subset_car", "lambda_nce": 0.0, "lambda_rank": 0.0, "use_multilag": True, "use_onset": False},
    "A1a": {"ref_mode": "subset_car", "lambda_nce": 0.0, "lambda_rank": 0.0, "use_multilag": False, "use_onset": True},
}

LAG_SWEEP_MS: tuple[int, ...] = (0, 50, 100, 150, 200, 250, 300, 400)


def _load_h12():
    path = REPO_ROOT / "scripts" / "12_run_official_benchmark.py"
    spec = importlib.util.spec_from_file_location("official_benchmark_12", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class MultiViewGPUSplitTensors:
    """GPU split holder supporting 3D `(N, K, T)` or 4D `(N, K, T, F)` audio candidates."""

    def __init__(self, data: dict[str, Any], bank: dict[str, Any], gidx: np.ndarray, device: torch.device, train: bool):
        self.gidx = np.asarray(gidx)
        self.N = len(self.gidx)
        A_sub = bank["A"][self.gidx]
        if A_sub.ndim == 3:
            A_sub = A_sub[..., np.newaxis]
        self.K = A_sub.shape[1]
        self.T = A_sub.shape[2]
        self.F = A_sub.shape[3]
        self.device = device

        self.eeg = torch.from_numpy(data["eeg"][self.gidx]).to(device)
        self.A = torch.from_numpy(A_sub).to(device)  # (N, K, T, F)
        self.pos = torch.from_numpy(bank["pos"][self.gidx].astype(np.int64)).to(device)
        self.att = torch.from_numpy(data["att_idxs"][self.gidx].astype(np.int64)).to(device)
        self.subj = torch.from_numpy(subject_per_window(data)[self.gidx].astype(np.int64)).to(device)
        self.trial_id = torch.from_numpy(data["trial_ids"][self.gidx].astype(np.int64)).to(device)

        if not train:
            perms = np.stack([np.random.default_rng(int(g)).permutation(self.K) for g in self.gidx], axis=0)
            self.eval_perm = torch.from_numpy(perms.astype(np.int64)).to(device)
            idx_exp = self.eval_perm.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, self.T, self.F)
            self.eval_cands = torch.gather(self.A, 1, idx_exp).contiguous()
            self.eval_labels = (self.eval_perm == self.pos.unsqueeze(1)).nonzero(as_tuple=False)[:, 1]
        else:
            self.eval_perm = None

    def iter_eval_batches(self, batch_size: int = 256):
        for s0 in range(0, self.N, batch_size):
            s1 = min(s0 + batch_size, self.N)
            yield (
                self.eeg[s0:s1],
                None,
                None,
                None,
                [self.eval_cands[s0:s1, k] for k in range(self.K)],
                self.eval_labels[s0:s1],
                self.eval_perm[s0:s1],
                self.att[s0:s1],
                self.subj[s0:s1],
            )


def _run_wave1_epoch(
    model: Wave1AADModel,
    tr_gpu: MultiViewGPUSplitTensors,
    sampler: SubjectBatchSampler,
    optimizer: torch.optim.Optimizer,
    lambda_nce: float = 0.0,
    lambda_rank: float = 0.0,
) -> tuple[float, dict[str, float]]:
    model.train(True)
    total_l, nb = 0.0, 0
    parts_acc: dict[str, float] = {}
    for idx_list in sampler:
        b = torch.tensor(idx_list, dtype=torch.long, device=tr_gpu.device)
        B = b.numel()
        perm = torch.argsort(torch.rand(B, tr_gpu.K, device=tr_gpu.device), dim=1)
        idx_exp = perm.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, tr_gpu.T, tr_gpu.F)
        cands = torch.gather(tr_gpu.A[b], 1, idx_exp)
        label = (perm == tr_gpu.pos[b].unsqueeze(1)).nonzero(as_tuple=False)[:, 1]
        out = model(eeg=tr_gpu.eeg[b], audio=[cands[:, k] for k in range(tr_gpu.K)], spk_of_slot=perm)
        loss, parts = wave1_total_loss(
            out,
            label,
            tr_gpu.subj[b],
            model.head,
            spk_label=tr_gpu.att[b],
            lambda_nce=lambda_nce,
            lambda_rank=lambda_rank,
        )
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        total_l += float(loss.detach())
        for k, v in parts.items():
            parts_acc[k] = parts_acc.get(k, 0.0) + float(v)
        nb += 1
    denom = max(nb, 1)
    return total_l / denom, {k: v / denom for k, v in parts_acc.items()}


@torch.no_grad()
def run_a3_lag_diagnostic(
    e0_dir: Path,
    window_sec: float = 10.0,
    hop_sec: float = 5.0,
    montage: str = "temporal_6ch_fc_cp",
    seed: int = 42,
    repo_id: str = DEFAULT_REPO_ID,
    cache_dir: str | None = None,
    output_dir: Path | None = None,
) -> dict[str, Any]:
    """Zero-training lag sweep (0..400 ms) on frozen E0 checkpoints using inner validation only."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cdir = get_default_cache_dir(cache_dir)
    data = build_eeg_subset_dataset(montage=montage, window_sec=window_sec, hop_sec=hop_sec, repo_id=repo_id, cache_dir=cdir)
    bank = make_candidate_bank(data, construction="qmatch", window_sec=window_sec, hop_sec=hop_sec, seed=seed)
    folds = load_within_splits(repo_id=repo_id, cache_dir=cdir)

    lag_samples = [(ms, int(round(ms * 64.0 / 1000.0))) for ms in LAG_SWEEP_MS]
    results_per_lag: dict[int, list[float]] = {ms: [] for ms in LAG_SWEEP_MS}
    fold_details: dict[str, Any] = {}

    for f_info in folds:
        f_num = int(f_info["fold"])
        ckpt = Path(e0_dir) / f"fold_{f_num:02d}.pt"
        if not ckpt.exists():
            raise FileNotFoundError(f"Missing E0 checkpoint: {ckpt}")
        tr_idx, _ = get_official_split_windows(data, f_info)
        _, inner_vl = carve_inner_val_content(data, tr_idx, val_frac=0.2, seed=seed + f_num)
        vl_gpu = MultiViewGPUSplitTensors(data, bank, inner_vl, device, train=False)

        model = AADModel(mode="eeg", n_eeg_ch=len(resolve_montage_channels(montage))).to(device)
        model.load_state_dict(torch.load(ckpt, map_location=device), strict=True)
        model.eval()

        eeg_emb = model.encode({"eeg": vl_gpu.eeg})["eeg"]
        aud_embs = [model.audio_encoder(vl_gpu.eval_cands[:, k, :, :1]) for k in range(vl_gpu.K)]
        slot = torch.gather(model.spatial_heads["eeg"](eeg_emb), 1, vl_gpu.eval_perm)

        fold_lag_acc: dict[str, float] = {}
        for ms, samp in lag_samples:
            if samp == 0:
                lg = model.head(eeg_emb, aud_embs)
            else:
                T = eeg_emb.shape[1]
                s_scores = torch.stack(
                    [model.head.score_from_corr(model.head.corr(eeg_emb[:, samp:], a[:, : T - samp])) for a in aud_embs],
                    dim=1,
                )
                lg = s_scores - s_scores.mean(1, keepdim=True)
            acc = float(((lg + slot).argmax(1) == vl_gpu.eval_labels).float().mean())
            results_per_lag[ms].append(acc)
            fold_lag_acc[str(ms)] = acc
        fold_details[str(f_num)] = fold_lag_acc
        logger.info("A3-diag Fold %02d inner_vl lag accs: %s", f_num, fold_lag_acc)

    agg = {str(ms): {"mean": float(np.mean(v)), "std": float(np.std(v))} for ms, v in results_per_lag.items()}
    best_ms = max(LAG_SWEEP_MS, key=lambda m: float(np.mean(results_per_lag[m])))
    summary = {"task": "a3_diag", "lag_sweep_ms": list(LAG_SWEEP_MS), "best_inner_val_lag_ms": best_ms, "aggregate": agg, "folds": fold_details}
    out_dir = (output_dir or (REPO_ROOT / "outputs")) / f"wave1_a3_diag_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "a3_diag_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    logger.info("DONE A3-diag | best inner_vl lag = %d ms -> %s", best_ms, out_dir / "a3_diag_summary.json")
    return summary


def run_ref_signal_diagnostic(
    window_sec: float = 10.0,
    hop_sec: float = 5.0,
    montage: str = "temporal_6ch_fc_cp",
    repo_id: str = DEFAULT_REPO_ID,
    cache_dir: str | None = None,
    output_dir: Path | None = None,
) -> dict[str, Any]:
    """Compare within-ear vs cross-ear correlation & EEG-envelope corr across Ref-A..D."""
    cdir = get_default_cache_dir(cache_dir)
    modes = ("subset_car", "good_subset_car", "robust_median_car", "none")
    report: dict[str, Any] = {"task": "ref_diag", "montage": montage, "modes": {}}
    for mode in modes:
        d = build_eeg_subset_dataset(montage=montage, window_sec=window_sec, hop_sec=hop_sec, repo_id=repo_id, cache_dir=cdir, ref_mode=mode)
        eeg = d["eeg"]  # (N, T, 6)
        att_env = np.stack([d["audio"][a][i, :, 0] for i, a in enumerate(d["att_idxs"])], axis=0)
        # Pairwise channel correlation averaged across first 500 windows
        n_s = min(500, len(eeg))
        corrs = np.array([np.corrcoef(eeg[i].T) for i in range(n_s)])
        mean_corr = np.nanmean(corrs, axis=0)
        within_ear = float(np.mean([mean_corr[0, 1], mean_corr[1, 2], mean_corr[3, 4], mean_corr[4, 5]]))
        cross_ear = float(np.mean([mean_corr[0, 3], mean_corr[1, 4], mean_corr[2, 5]]))
        # Lagged (125 ms = 8 samples) EEG-attended envelope Pearson correlation
        lag = 8
        e_sub = eeg[:n_s, lag:, :]
        a_sub = att_env[:n_s, : eeg.shape[1] - lag, None]
        e_c = e_sub - e_sub.mean(axis=1, keepdims=True)
        a_c = a_sub - a_sub.mean(axis=1, keepdims=True)
        env_r = np.mean(np.abs((e_c * a_c).sum(1) / ((np.linalg.norm(e_c, axis=1) * np.linalg.norm(a_c, axis=1)) + 1e-8)))
        report["modes"][mode] = {
            "within_ear_corr": within_ear,
            "homologous_cross_ear_corr": cross_ear,
            "mean_abs_eeg_att_env_corr_125ms": float(env_r),
        }
        logger.info("Ref-diag %-18s | within=%.4f cross=%.4f env_r=%.5f", mode, within_ear, cross_ear, env_r)

    out_dir = (output_dir or (REPO_ROOT / "outputs")) / f"wave1_ref_diag_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "ref_diag_summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def run_wave1_experiment(
    exp_id: str,
    split_setting: str = "within",
    window_sec: float = 10.0,
    hop_sec: float | None = None,
    montage: str = "temporal_6ch_fc_cp",
    epochs: int = 50,
    batch_size: int = 32,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    patience: int = 12,
    seed: int = 42,
    folds_filter: list[int] | None = None,
    e0_dir: Path | None = None,
    ref_mode: str | None = None,
    repo_id: str = DEFAULT_REPO_ID,
    cache_dir: str | None = None,
    output_dir: Path | None = None,
) -> dict[str, Any]:
    if exp_id not in WAVE1_EXPS:
        raise ValueError(f"Unknown Wave 1 experiment '{exp_id}'. Choose from {sorted(WAVE1_EXPS)}")
    ecfg = dict(WAVE1_EXPS[exp_id])
    eff_ref_mode = ref_mode if ref_mode is not None else ecfg["ref_mode"]
    ecfg["effective_ref_mode"] = eff_ref_mode
    t_start = time.time()
    start_utc = datetime.now(timezone.utc).isoformat()
    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cdir = get_default_cache_dir(cache_dir)
    h12 = _load_h12()

    selected_channels = resolve_montage_channels(montage)
    hop_eff = hop_sec if hop_sec is not None else (window_sec / 2.0 if window_sec < 30.0 else 15.0)
    ref_tag = f"_{eff_ref_mode}" if ref_mode is not None else ""
    run_id = (
        f"wave1_{exp_id}{ref_tag}_{montage}_{split_setting}_w{window_sec:g}_h{hop_eff:g}"
        f"_s{seed}_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}"
    )
    run_dir = (output_dir or (REPO_ROOT / "outputs")) / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    data = build_eeg_subset_dataset(
        montage=montage,
        window_sec=window_sec,
        hop_sec=hop_eff,
        repo_id=repo_id,
        cache_dir=cdir,
        ref_mode=eff_ref_mode,
    )
    base_bank = make_candidate_bank(data, construction="qmatch", window_sec=window_sec, hop_sec=hop_eff, seed=seed)
    if ecfg["use_onset"]:
        bank = make_multiview_candidate_bank(data, base_bank, use_onset=True)
        probe = audio_only_probe_multiview(bank, content_per_window(data), seed=seed)
        if not probe["passed_shortcut_gate"]:
            raise RuntimeError(f"Multi-view audio failed shortcut gate: {probe}")
    else:
        bank = base_bank
        probe = audio_only_probe(base_bank, content_per_window(data), seed=seed)
    logger.info("Starting %s | ref_mode=%s | lr=%.2e | probe=%.4f | device=%s", run_id, eff_ref_mode, lr, probe["accuracy"], device)

    folds = load_loso_splits(repo_id=repo_id, cache_dir=cdir) if split_setting == "loso" else load_within_splits(repo_id=repo_id, cache_dir=cdir)
    if folds_filter is not None:
        fset = set(folds_filter)
        folds = [f for f in folds if int(f["fold"]) in fset]

    win_content = content_per_window(data)
    win_subjects = subject_per_window(data)
    train_content = heldout_content = None
    if split_setting == "loso":
        train_content, heldout_content = compute_global_content_holdout(data, held_out_content_frac=0.2, seed=seed)

    fold_results: dict[int, dict[str, Any]] = {}
    csv_rows: list[dict[str, Any]] = []
    n_params = 0

    for fold_info in folds:
        fold_num = int(fold_info["fold"])
        tr_idx, te_idx = get_official_split_windows(data, fold_info)
        if split_setting == "loso":
            tr_idx = tr_idx[np.isin(win_content[tr_idx], list(train_content))]
            te_idx = te_idx[np.isin(win_content[te_idx], list(heldout_content))]
            inner_tr, inner_vl = carve_inner_val(data, tr_idx, val_frac=0.2, seed=seed + fold_num)
        else:
            inner_tr, inner_vl = carve_inner_val_content(data, tr_idx, val_frac=0.2, seed=seed + fold_num)

        tr_gpu = MultiViewGPUSplitTensors(data, bank, inner_tr, device, train=True)
        vl_gpu = MultiViewGPUSplitTensors(data, bank, inner_vl, device, train=False)
        te_gpu = MultiViewGPUSplitTensors(data, bank, te_idx, device, train=False)
        sampler = SubjectBatchSampler(win_subjects[inner_tr], batch_size, seed=seed + fold_num)

        set_seed(h12._mode_seed(seed + fold_num, "eeg"))
        model = Wave1AADModel(
            n_eeg_ch=len(selected_channels),
            use_multilag=ecfg["use_multilag"],
            use_onset_audio=ecfg["use_onset"],
        ).to(device)
        loaded_ckpt: str | None = None
        if e0_dir is not None:
            ckpt_e0 = Path(e0_dir) / f"fold_{fold_num:02d}.pt"
            if ckpt_e0.exists():
                model.load_e0_checkpoint(ckpt_e0, map_location=device)
                loaded_ckpt = str(ckpt_e0)
                logger.info("Fold %02d | loaded_ckpt=%s | ref_mode=%s | lr=%.2e", fold_num, loaded_ckpt, eff_ref_mode, lr)
            else:
                raise FileNotFoundError(f"Expected checkpoint not found: {ckpt_e0}")
        n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
        sch = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", factor=0.5, patience=5, min_lr=1e-6)
        ckpt_path = run_dir / f"fold_{fold_num:02d}.pt"
        best_contrib, bad = -9e9, 0
        best_loss_parts: dict[str, float] = {}

        for _ in range(1, epochs + 1):
            tr_loss, tr_parts = _run_wave1_epoch(
                model,
                tr_gpu,
                sampler,
                opt,
                lambda_nce=ecfg["lambda_nce"],
                lambda_rank=ecfg["lambda_rank"],
            )
            val_contrib = h12._fast_val_contribution(model, vl_gpu, n_shuffle=3, seed=7)
            sch.step(val_contrib)
            if val_contrib > best_contrib:
                best_contrib = val_contrib
                best_loss_parts = {"total": tr_loss, **tr_parts}
                torch.save(model.state_dict(), ckpt_path)
                bad = 0
            else:
                bad += 1
            if bad >= patience:
                break

        model.load_state_dict(torch.load(ckpt_path, map_location=device))
        ev = Evaluator(model, list(te_gpu.iter_eval_batches(256)), device, strata={"trial": data["trial_ids"][te_idx]})
        res = ev.battery(n_shuffle=20, include_metrics=True)
        y_pred = ev.logits().argmax(1).cpu().numpy()
        y_true = ev.labels.cpu().numpy()
        res["per_subject_accuracy"] = compute_per_subject_accuracy(y_true, y_pred, win_subjects[te_idx])
        res["best_val_contribution"] = float(best_contrib)
        res["loaded_checkpoint"] = loaded_ckpt
        res["loss_parts"] = best_loss_parts
        fold_results[fold_num] = res
        csv_rows.append({
            "fold": fold_num,
            "accuracy": res["accuracy"],
            "macro_f1": res["classification_metrics"]["macro_f1"],
            "null_mean": res["null_mean"],
            "null_trial": res.get("null_trial", float("nan")),
            "contribution": res["contribution"],
            "zeros_accuracy": res["zeros_accuracy"],
            "flip_rate": res["flip_rate"],
            "collapse": res["collapse"],
            "loaded_checkpoint": loaded_ckpt or "",
            "loss_total": best_loss_parts.get("total", float("nan")),
            "loss_task": best_loss_parts.get("task", float("nan")),
            "loss_within_nce": best_loss_parts.get("within_nce", float("nan")),
            "loss_hard_rank": best_loss_parts.get("hard_rank", float("nan")),
        })
        logger.info(
            "Fold %02d | acc=%.4f null=%.4f contrib=%+.4f macro_f1=%.4f | losses=%s",
            fold_num,
            res["accuracy"],
            res["null_mean"],
            res["contribution"],
            res["classification_metrics"]["macro_f1"],
            {k: round(v, 4) for k, v in best_loss_parts.items()},
        )

    agg = h12.aggregate_fold_results(fold_results)
    summary: dict[str, Any] = {
        "run_id": run_id,
        "exp_id": exp_id,
        "exp_config": ecfg,
        "trainable_params": int(n_params),
        "montage": montage,
        "selected_channels": selected_channels,
        "environment": collect_environment_metadata(str(REPO_ROOT)),
        "hf_revision_pinned": PINNED_REVISION,
        "start_time_utc": start_utc,
        "end_time_utc": datetime.now(timezone.utc).isoformat(),
        "runtime_sec": time.time() - t_start,
        "audio_only_probe": probe,
        "aggregate": agg,
        "folds": {str(k): v for k, v in sorted(fold_results.items())},
    }
    if e0_dir is not None and (Path(e0_dir) / "fusion_summary.json").exists():
        e0_sum = json.loads((Path(e0_dir) / "fusion_summary.json").read_text(encoding="utf-8"))
        summary["paired_vs_e0"] = compare_summaries_paired(summary, e0_sum, seed=seed)
    if e0_dir is not None and (Path(e0_dir) / "wave1_summary.json").exists():
        w1_sum = json.loads((Path(e0_dir) / "wave1_summary.json").read_text(encoding="utf-8"))
        summary["paired_vs_base"] = compare_summaries_paired(summary, w1_sum, seed=seed)

    (run_dir / "wave1_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    with open(run_dir / "fold_metrics.csv", "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(csv_rows[0].keys()))
        writer.writeheader()
        writer.writerows(csv_rows)

    logger.info("DONE %s | Accuracy = %.4f +- %.4f", run_id, agg["accuracy"]["mean"], agg["accuracy"]["std"])
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Wave 1 experiments: Ref-A..D, A3-diag/A3b, A2, A1a.")
    parser.add_argument("--task", choices=["ref_diag", "a3_diag", "exp"], default="exp")
    parser.add_argument("--exp", choices=sorted(WAVE1_EXPS), default="A2b")
    parser.add_argument("--split-setting", choices=["within", "loso"], default="within")
    parser.add_argument("--window-sec", type=float, default=10.0)
    parser.add_argument("--hop-sec", type=float, default=None)
    parser.add_argument("--montage", default="temporal_6ch_fc_cp")
    parser.add_argument(
        "--ref-mode",
        choices=["subset_car", "good_subset_car", "robust_median_car", "none"],
        default=None,
        help="Optional override for experiment ref_mode (default: keep WAVE1_EXPS[exp]['ref_mode'])",
    )
    parser.add_argument("--e0-dir", type=Path, default=None)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--folds", type=int, nargs="+", default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cache-dir", default=None)
    parser.add_argument("--output-dir", type=Path, default=REPO_ROOT / "outputs")
    args = parser.parse_args()

    if args.task == "ref_diag":
        run_ref_signal_diagnostic(args.window_sec, args.hop_sec or 5.0, args.montage, cache_dir=args.cache_dir, output_dir=args.output_dir)
    elif args.task == "a3_diag":
        if args.e0_dir is None:
            raise ValueError("--e0-dir is required for --task a3_diag")
        run_a3_lag_diagnostic(args.e0_dir, args.window_sec, args.hop_sec or 5.0, args.montage, args.seed, cache_dir=args.cache_dir, output_dir=args.output_dir)
    else:
        run_wave1_experiment(
            exp_id=args.exp,
            split_setting=args.split_setting,
            window_sec=args.window_sec,
            hop_sec=args.hop_sec,
            montage=args.montage,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            folds_filter=args.folds,
            seed=args.seed,
            e0_dir=args.e0_dir,
            ref_mode=args.ref_mode,
            cache_dir=args.cache_dir,
            output_dir=args.output_dir,
        )


if __name__ == "__main__":
    main()
