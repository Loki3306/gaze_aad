"""Train & distill DynamicCandidateAADNet with EEG-Audio + Gaze + Dual-Path IMU.

Trains on the locked 52/12/16/20 split (+ optional 16-fold LOSO) with:
  - Random candidate stream permutation per batch
  - Modality dropout (no_gaze, no_doa, no_imu) so every fallback path is calibrated
  - Optional KL distillation from Stage 3.6 teacher logits
  - VRAM-resident batching, FP16 autocast, and multi-GPU fold parallelism
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import logging
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data.imu_sequence_builder import FAST_CHANNELS, GYRO_SCALE_DPS, ACC_SCALE_MPS2, SLOW_CHANNELS
from src.models.dynamic_candidate_aad import DynamicCandidateAADNet
from src.preprocessing.candidate_relative_geometry import (
    MAESTRO_SPEAKER_AZIMUTH_DEG,
    azimuth_deg_to_head_unit_vec,
    compute_candidate_relative_features,
    extract_headset_gaze_unit_vectors,
)
from src.preprocessing.gaze_preprocessing import TARGET_FS

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("dynamic_candidate_train")

_F_IDX = {name: i for i, name in enumerate(FAST_CHANNELS)}
_S_IDX = {name: i for i, name in enumerate(SLOW_CHANNELS)}


def _permute_and_augment_batch(
    ea_lg: torch.Tensor,
    rel_feats: torch.Tensor,
    y: torch.Tensor,
    teacher_lg: torch.Tensor | None,
    *,
    imu_slow: torch.Tensor | None = None,
    imu_fast: torch.Tensor | None = None,
    has_imu: torch.Tensor | None = None,
    dropout_prob: float = 0.25,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
    """Randomly permute K candidate slots and apply independent modality dropout."""
    bsz, n_cand, _ = rel_feats.shape
    device = rel_feats.device

    noise = torch.rand(bsz, n_cand, device=device)
    perm = torch.argsort(noise, dim=1)
    inv_perm = torch.argsort(perm, dim=1)

    ea_p = torch.gather(ea_lg, 1, perm)
    rel_p = torch.gather(rel_feats, 1, perm.unsqueeze(-1).expand(bsz, n_cand, rel_feats.shape[-1])).clone()
    y_p = inv_perm[torch.arange(bsz, device=device), y]
    t_p = torch.gather(teacher_lg, 1, perm) if teacher_lg is not None else None

    s_p = imu_slow.clone() if imu_slow is not None else None
    f_p = imu_fast.clone() if imu_fast is not None else None
    hi_p = has_imu.clone() if has_imu is not None else None

    if dropout_prob > 0.0:
        drop_doa = (torch.rand(bsz, 1, device=device) < dropout_prob).float()
        drop_gaze = (torch.rand(bsz, 1, device=device) < (0.5 * dropout_prob)).float()
        drop_imu = (torch.rand(bsz, 1, device=device) < (0.5 * dropout_prob)).float()

        # Gaze features (0..5) disabled when gaze or DOA dropped
        keep_gd = (1.0 - drop_doa) * (1.0 - drop_gaze)
        rel_p[:, :, :6] *= keep_gd.unsqueeze(-1)
        rel_p[:, :, 11] *= (1.0 - drop_gaze)  # gaze_conf
        rel_p[:, :, 12] *= (1.0 - drop_doa)   # doa_conf

        # IMU directional features (6,7) need gaze+imu+doa; (8) needs imu+doa; (9,10) need imu
        rel_p[:, :, 6:8] *= ((1.0 - drop_gaze) * (1.0 - drop_imu) * (1.0 - drop_doa)).unsqueeze(-1)
        rel_p[:, :, 8] *= ((1.0 - drop_imu) * (1.0 - drop_doa))
        rel_p[:, :, 9:11] *= (1.0 - drop_imu).unsqueeze(-1)
        rel_p[:, :, 13] *= (1.0 - drop_imu)   # imu_conf

        if s_p is not None and f_p is not None and hi_p is not None:
            keep_imu_b = (1.0 - drop_imu).view(bsz, 1, 1)
            s_p *= keep_imu_b
            f_p *= keep_imu_b
            hi_p = hi_p & (drop_imu.view(bsz) < 0.5)

    return ea_p, rel_p, y_p, t_p, s_p, f_p, hi_p


def _mask_rel_modality(rel: torch.Tensor, *, keep_gaze: bool, keep_imu: bool, keep_doa: bool) -> torch.Tensor:
    out = rel.clone()
    if not keep_doa:
        out[:, :, :9] = 0.0
        out[:, :, 12] = 0.0
    if not keep_gaze:
        out[:, :, :8] = 0.0
        out[:, :, 11] = 0.0
    if not keep_imu:
        out[:, :, 6:11] = 0.0
        out[:, :, 13] = 0.0
    return out


def _train_single_fold(
    ea_all: np.ndarray,
    rel_all: np.ndarray,
    y_all: np.ndarray,
    teacher_all: np.ndarray | None,
    imu_slow_all: np.ndarray | None,
    imu_fast_all: np.ndarray | None,
    has_imu_all: np.ndarray | None,
    f: dict[str, Any],
    *,
    epochs: int,
    seed: int,
    device: torch.device,
    batch_size: int = 512,
    distill_alpha: float = 0.3,
    distill_temp: float = 2.0,
) -> dict[str, Any]:
    torch.manual_seed(int(seed))
    use_cuda = device.type == "cuda"
    if use_cuda:
        with torch.cuda.device(device):
            torch.cuda.manual_seed_all(int(seed))

    tr = np.asarray(f["train_gidx"], dtype=np.int64)
    va = np.asarray(f["inner_val_gidx"], dtype=np.int64)
    te = np.asarray(f["outer_test_gidx"], dtype=np.int64)

    use_imu = imu_slow_all is not None and imu_fast_all is not None and has_imu_all is not None
    model = DynamicCandidateAADNet(
        rel_dim=rel_all.shape[-1],
        use_imu_encoder=use_imu,
        slow_in_ch=imu_slow_all.shape[-1] if use_imu else 8,
        fast_in_ch=imu_fast_all.shape[-1] if use_imu else 10,
        imu_embed_dim=16,
        hidden_dim=32,
        dropout=0.2,
    ).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-3)
    scaler = torch.amp.GradScaler("cuda", enabled=use_cuda)

    ea_tr = torch.from_numpy(ea_all[tr]).to(device, non_blocking=use_cuda)
    rel_tr = torch.from_numpy(rel_all[tr]).to(device, non_blocking=use_cuda)
    y_tr = torch.from_numpy(y_all[tr]).to(device, non_blocking=use_cuda)
    t_tr = torch.from_numpy(teacher_all[tr]).to(device, non_blocking=use_cuda) if teacher_all is not None else None

    ea_va = torch.from_numpy(ea_all[va]).to(device, non_blocking=use_cuda)
    rel_va = torch.from_numpy(rel_all[va]).to(device, non_blocking=use_cuda)
    y_va = torch.from_numpy(y_all[va]).to(device, non_blocking=use_cuda)

    ea_te = torch.from_numpy(ea_all[te]).to(device, non_blocking=use_cuda)
    rel_te = torch.from_numpy(rel_all[te]).to(device, non_blocking=use_cuda)

    if use_imu:
        assert imu_slow_all is not None and imu_fast_all is not None and has_imu_all is not None
        s_tr = torch.from_numpy(imu_slow_all[tr]).to(device, non_blocking=use_cuda)
        f_tr = torch.from_numpy(imu_fast_all[tr]).to(device, non_blocking=use_cuda)
        hi_tr = torch.from_numpy(has_imu_all[tr]).to(device, non_blocking=use_cuda)
        s_va = torch.from_numpy(imu_slow_all[va]).to(device, non_blocking=use_cuda)
        f_va = torch.from_numpy(imu_fast_all[va]).to(device, non_blocking=use_cuda)
        hi_va = torch.from_numpy(has_imu_all[va]).to(device, non_blocking=use_cuda)
        s_te = torch.from_numpy(imu_slow_all[te]).to(device, non_blocking=use_cuda)
        f_te = torch.from_numpy(imu_fast_all[te]).to(device, non_blocking=use_cuda)
        hi_te = torch.from_numpy(has_imu_all[te]).to(device, non_blocking=use_cuda)
    else:
        s_tr = f_tr = hi_tr = s_va = f_va = hi_va = s_te = f_te = hi_te = None

    n_tr = len(ea_tr)
    bs = min(int(batch_size), max(n_tr, 1))
    best_score = (-1.0, -1e9)
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    for _ in range(int(epochs)):
        model.train()
        perm = torch.randperm(n_tr, device=device)
        for s in range(0, n_tr, bs):
            idx = perm[s:s + bs]
            eb, rb, yb, tb, sb, fb, hib = _permute_and_augment_batch(
                ea_tr[idx],
                rel_tr[idx],
                y_tr[idx],
                t_tr[idx] if t_tr is not None else None,
                imu_slow=s_tr[idx] if s_tr is not None else None,
                imu_fast=f_tr[idx] if f_tr is not None else None,
                has_imu=hi_tr[idx] if hi_tr is not None else None,
            )
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_cuda):
                out = model(rel_feats=rb, ea_logits=eb, imu_slow=sb, imu_fast=fb, has_imu=hib)
                ce = F.cross_entropy(out["logits"], yb)
                if tb is not None:
                    kl = F.kl_div(
                        F.log_softmax(out["logits"] / distill_temp, dim=-1),
                        F.softmax(tb / distill_temp, dim=-1),
                        reduction="batchmean",
                    ) * (distill_temp ** 2)
                    loss = (1.0 - distill_alpha) * ce + distill_alpha * kl
                else:
                    loss = ce
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()

        model.eval()
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_cuda):
            v_out = model(rel_feats=rel_va, ea_logits=ea_va, imu_slow=s_va, imu_fast=f_va, has_imu=hi_va)
            v_lg = v_out["logits"].float()
            v_acc = float((torch.argmax(v_lg, dim=-1) == y_va).float().mean().item())
            v_ce = float(F.cross_entropy(v_lg, y_va).item())
        score = (round(v_acc, 6), -v_ce)
        if score > best_score:
            best_score = score
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    model.eval()
    with torch.no_grad():
        te_full = model(rel_feats=rel_te, ea_logits=ea_te, imu_slow=s_te, imu_fast=f_te, has_imu=hi_te)
        te_ea_gaze = model(
            rel_feats=_mask_rel_modality(rel_te, keep_gaze=True, keep_imu=False, keep_doa=True),
            ea_logits=ea_te,
        )
        te_ea_imu = model(
            rel_feats=_mask_rel_modality(rel_te, keep_gaze=False, keep_imu=True, keep_doa=True),
            ea_logits=ea_te,
            imu_slow=s_te,
            imu_fast=f_te,
            has_imu=hi_te,
        )
        te_ea_only = model(
            rel_feats=_mask_rel_modality(rel_te, keep_gaze=True, keep_imu=True, keep_doa=False),
            ea_logits=ea_te,
            imu_slow=s_te,
            imu_fast=f_te,
            has_imu=hi_te,
        )

    return {
        "fold": int(f.get("fold", 0)),
        "te_idx": te,
        "probs_full": te_full["probs"].cpu().numpy(),
        "logits_full": te_full["logits"].cpu().numpy(),
        "alpha_full": te_full["alpha"].cpu().numpy(),
        "alpha_gaze": te_full["alpha_gaze"].cpu().numpy(),
        "alpha_imu": te_full["alpha_imu"].cpu().numpy(),
        "probs_ea_gaze": te_ea_gaze["probs"].cpu().numpy(),
        "probs_ea_imu": te_ea_imu["probs"].cpu().numpy(),
        "probs_ea_fallback": te_ea_only["probs"].cpu().numpy(),
        "state_dict": best_state,
    }


def run_dynamic_candidate_training(
    *,
    ea_logits: np.ndarray,
    rel_feats: np.ndarray,
    y_all: np.ndarray,
    folds: list[dict[str, Any]],
    out_dir: Path,
    teacher_logits: np.ndarray | None = None,
    imu_slow: np.ndarray | None = None,
    imu_fast: np.ndarray | None = None,
    has_imu: np.ndarray | None = None,
    epochs: int = 25,
    seed: int = 42,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(max(1, os.cpu_count() or 4))
    use_cuda = torch.cuda.is_available()
    if use_cuda:
        torch.backends.cudnn.benchmark = True
    n_gpus = torch.cuda.device_count() if use_cuda else 0

    def _job(fi_f: tuple[int, dict[str, Any]]) -> dict[str, Any]:
        fi, f = fi_f
        dev = torch.device(f"cuda:{fi % n_gpus}") if n_gpus > 1 else torch.device("cuda:0" if use_cuda else "cpu")
        return _train_single_fold(
            ea_logits,
            rel_feats,
            y_all,
            teacher_logits,
            imu_slow,
            imu_fast,
            has_imu,
            f,
            epochs=epochs,
            seed=seed + fi * 17,
            device=dev,
        )

    if n_gpus > 1 and len(folds) > 1:
        with ThreadPoolExecutor(max_workers=n_gpus) as ex:
            fold_outs = list(ex.map(_job, enumerate(folds)))
    else:
        fold_outs = [_job(item) for item in enumerate(folds)]

    n_total, n_cand = ea_logits.shape
    oof_probs_full = np.full((n_total, n_cand), 1.0 / n_cand, dtype=np.float64)
    oof_logits_full = np.zeros((n_total, n_cand), dtype=np.float64)
    oof_alpha = np.zeros((n_total, n_cand), dtype=np.float64)
    oof_alpha_gaze = np.zeros((n_total, n_cand), dtype=np.float64)
    oof_alpha_imu = np.zeros((n_total, n_cand), dtype=np.float64)
    oof_probs_ea_gaze = np.full((n_total, n_cand), 1.0 / n_cand, dtype=np.float64)
    oof_probs_ea_imu = np.full((n_total, n_cand), 1.0 / n_cand, dtype=np.float64)
    oof_probs_fallback = np.full((n_total, n_cand), 1.0 / n_cand, dtype=np.float64)

    for fo in fold_outs:
        te = fo["te_idx"]
        oof_probs_full[te] = fo["probs_full"]
        oof_logits_full[te] = fo["logits_full"]
        oof_alpha[te] = fo["alpha_full"]
        oof_alpha_gaze[te] = fo["alpha_gaze"]
        oof_alpha_imu[te] = fo["alpha_imu"]
        oof_probs_ea_gaze[te] = fo["probs_ea_gaze"]
        oof_probs_ea_imu[te] = fo["probs_ea_imu"]
        oof_probs_fallback[te] = fo["probs_ea_fallback"]
        torch.save(fo["state_dict"], out_dir / f"dynamic_candidate_fold{fo['fold']}.pt")

    acc_ea_raw = float(np.mean(np.argmax(ea_logits, axis=-1) == y_all))
    acc_fallback = float(np.mean(np.argmax(oof_probs_fallback, axis=-1) == y_all))
    acc_ea_gaze = float(np.mean(np.argmax(oof_probs_ea_gaze, axis=-1) == y_all))
    acc_ea_imu = float(np.mean(np.argmax(oof_probs_ea_imu, axis=-1) == y_all))
    acc_full = float(np.mean(np.argmax(oof_probs_full, axis=-1) == y_all))

    np.savez_compressed(
        out_dir / "dynamic_candidate_oof.npz",
        y_all=y_all,
        probs_full=oof_probs_full,
        logits_full=oof_logits_full,
        alpha_full=oof_alpha,
        alpha_gaze=oof_alpha_gaze,
        alpha_imu=oof_alpha_imu,
        probs_ea_gaze=oof_probs_ea_gaze,
        probs_ea_imu=oof_probs_ea_imu,
        probs_ea_fallback=oof_probs_fallback,
        ea_logits_raw=ea_logits,
    )
    summary = {
        "n_windows": int(n_total),
        "n_candidates": int(n_cand),
        "imu_integrated": bool(imu_slow is not None),
        "acc_ea_raw": acc_ea_raw,
        "acc_ea_fallback_no_doa": acc_fallback,
        "acc_ea_plus_gaze": acc_ea_gaze,
        "acc_ea_plus_imu": acc_ea_imu,
        "acc_ea_plus_gaze_plus_imu": acc_full,
        "mean_gate_alpha_gaze": float(np.mean(oof_alpha_gaze)),
        "mean_gate_alpha_imu": float(np.mean(oof_alpha_imu)),
        "epochs": int(epochs),
        "n_gpus_used": int(n_gpus),
    }
    (out_dir / "dynamic_candidate_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    logger.info(
        "DynamicCandidateAAD complete: ea=%.4f | ea+gaze=%.4f | ea+imu=%.4f | ea+gaze+imu=%.4f",
        acc_fallback,
        acc_ea_gaze,
        acc_ea_imu,
        acc_full,
    )
    return summary


def _build_synthetic_inputs(
    n_win: int = 200, n_cand: int = 4, seed: int = 42
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[dict[str, Any]]]:
    rng = np.random.default_rng(seed)
    y = rng.integers(0, n_cand, size=n_win, dtype=np.int64)
    ea = rng.normal(0.0, 0.5, size=(n_win, n_cand)).astype(np.float32)
    ea[np.arange(n_win), y] += 0.9

    cand_dirs = azimuth_deg_to_head_unit_vec(np.array(MAESTRO_SPEAKER_AZIMUTH_DEG[:n_cand], dtype=np.float32))
    t_len = 64
    g_seq = np.zeros((n_win, t_len, 3), dtype=np.float32)
    gyro = rng.normal(0.0, 0.05, size=(n_win, t_len, 3)).astype(np.float32)
    acc = rng.normal(0.0, 0.05, size=(n_win, t_len, 3)).astype(np.float32)
    for i in range(n_win):
        base = cand_dirs[y[i]][None, :] + rng.normal(0.0, 0.15, size=(t_len, 3)).astype(np.float32)
        g_seq[i] = base / np.maximum(np.linalg.norm(base, axis=-1, keepdims=True), 1e-6)
        acc[i] += 0.1 * cand_dirs[y[i]][None, :]

    g_val = np.ones((n_win, t_len), dtype=np.float32)
    imu_val = np.ones((n_win, t_len), dtype=np.float32)
    c_dirs_b = np.broadcast_to(cand_dirs[None, :, :], (n_win, n_cand, 3)).copy()
    doa_c = np.ones((n_win, n_cand), dtype=np.float32)

    rel = compute_candidate_relative_features(
        torch.from_numpy(g_seq),
        torch.from_numpy(g_val),
        torch.from_numpy(c_dirs_b),
        torch.from_numpy(doa_c),
        imu_gyro_head=torch.from_numpy(gyro),
        imu_acc_head=torch.from_numpy(acc),
        imu_valid=torch.from_numpy(imu_val),
        fs=TARGET_FS,
    ).numpy()

    imu_slow = rng.normal(0.0, 0.1, size=(n_win, t_len, len(SLOW_CHANNELS))).astype(np.float32)
    imu_fast = rng.normal(0.0, 0.1, size=(n_win, t_len, len(FAST_CHANNELS))).astype(np.float32)
    has_imu = np.ones(n_win, dtype=bool)

    folds = []
    fsz = n_win // 5
    for k in range(5):
        te = np.arange(k * fsz, (k + 1) * fsz)
        rem = np.setdiff1d(np.arange(n_win), te)
        va = rem[:fsz]
        tr = rem[fsz:]
        folds.append({"fold": k, "train_gidx": tr.tolist(), "inner_val_gidx": va.tolist(), "outer_test_gidx": te.tolist()})
    return ea, rel, y, imu_slow, imu_fast, has_imu, folds


def main() -> None:
    parser = argparse.ArgumentParser(description="Train DynamicCandidateAADNet with Gaze + IMU")
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "outputs" / "dynamic_candidate_aad")
    parser.add_argument("--gaze-cache-npz", type=Path, default=None)
    parser.add_argument("--imu-seq-npz", type=Path, default=None)
    parser.add_argument("--stage3-6-oof", type=Path, default=None)
    parser.add_argument("--split-manifest", type=Path, default=None)
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--synthetic-smoke", action="store_true")
    args = parser.parse_args()

    if args.synthetic_smoke:
        ea, rel, y, s_w, f_w, hi, folds = _build_synthetic_inputs()
        run_dynamic_candidate_training(
            ea_logits=ea, rel_feats=rel, y_all=y, folds=folds, out_dir=args.out_dir,
            imu_slow=s_w, imu_fast=f_w, has_imu=hi, epochs=5, seed=args.seed,
        )
        return

    if args.gaze_cache_npz is None or args.stage3_6_oof is None or args.split_manifest is None:
        raise ValueError("--gaze-cache-npz, --stage3-6-oof, and --split-manifest are required")

    manifest = json.loads(args.split_manifest.read_text(encoding="utf-8"))
    with np.load(args.gaze_cache_npz, allow_pickle=False) as zg:
        seq_causal = zg["seq_causal"].astype(np.float32)
    with np.load(args.stage3_6_oof, allow_pickle=False) as z36:
        y_all = z36["y_all"].astype(np.int64)
        ea_logits = z36["h1b_3seed_logits"].astype(np.float32)
        teacher_lg = np.log(np.clip(z36["probs_stage3_6_full"].astype(np.float32), 1e-7, 1.0)).astype(np.float32)

    imu_slow = imu_fast = has_imu = imu_gyro_rad = imu_acc_mps2 = imu_valid = None
    if args.imu_seq_npz is not None and args.imu_seq_npz.exists():
        with np.load(args.imu_seq_npz, allow_pickle=False) as zi:
            imu_slow = zi["slow" if "slow" in zi.files else "slow_w"].astype(np.float32)
            imu_fast = zi["fast" if "fast" in zi.files else "fast_w"].astype(np.float32)
            has_imu = zi["has_imu"].astype(bool)
        imu_gyro_rad = np.deg2rad(
            imu_fast[:, :, [_F_IDX["gx_corr_s"], _F_IDX["gy_corr_s"], _F_IDX["gz_corr_s"]]] * float(GYRO_SCALE_DPS)
        ).astype(np.float32)
        imu_acc_mps2 = (
            imu_fast[:, :, [_F_IDX["acc_dyn_x_s"], _F_IDX["acc_dyn_y_s"], _F_IDX["acc_dyn_z_s"]]] * float(ACC_SCALE_MPS2)
        ).astype(np.float32)
        imu_valid = (imu_slow[:, :, _S_IDX["sample_valid"]] > 0.5).astype(np.float32)
        imu_valid[~has_imu] = 0.0

    g_unit, g_val = extract_headset_gaze_unit_vectors(seq_causal)
    cand_dirs = azimuth_deg_to_head_unit_vec(np.array(MAESTRO_SPEAKER_AZIMUTH_DEG, dtype=np.float32))
    n_win = len(y_all)
    c_dirs_b = np.broadcast_to(cand_dirs[None, :, :], (n_win, 4, 3)).copy()
    doa_c = np.ones((n_win, 4), dtype=np.float32)

    rel_feats = compute_candidate_relative_features(
        torch.from_numpy(g_unit),
        torch.from_numpy(g_val.astype(np.float32)),
        torch.from_numpy(c_dirs_b),
        torch.from_numpy(doa_c),
        imu_gyro_head=torch.from_numpy(imu_gyro_rad) if imu_gyro_rad is not None else None,
        imu_acc_head=torch.from_numpy(imu_acc_mps2) if imu_acc_mps2 is not None else None,
        imu_valid=torch.from_numpy(imu_valid) if imu_valid is not None else None,
        fs=TARGET_FS,
    ).numpy()

    run_dynamic_candidate_training(
        ea_logits=ea_logits,
        rel_feats=rel_feats,
        y_all=y_all,
        folds=manifest["folds"],
        out_dir=args.out_dir,
        teacher_logits=teacher_lg,
        imu_slow=imu_slow,
        imu_fast=imu_fast,
        has_imu=has_imu,
        epochs=args.epochs,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
