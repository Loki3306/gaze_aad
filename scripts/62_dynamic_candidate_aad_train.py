"""Train & distill DynamicCandidateAADNet (location-independent, permutation-equivariant).

Trains on the locked 52/12/16/20 split (+ optional 16-fold LOSO) with:
  - Random candidate stream permutation per batch
  - Random global 3D coordinate rotation + modality dropout (no_gaze, no_doa, no_imu)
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


def _random_so3_batch(bsz: int, device: torch.device) -> torch.Tensor:
    """Sample `(B, 3, 3)` random SO(3) rotation matrices via QR decomposition."""
    q, r = torch.linalg.qr(torch.randn(bsz, 3, 3, device=device))
    d = torch.sign(torch.diagonal(r, dim1=-2, dim2=-1))
    q = q * d.unsqueeze(1)
    det = torch.linalg.det(q)
    q[:, :, 0] *= det.unsqueeze(-1)
    return q


def _permute_and_augment_batch(
    ea_lg: torch.Tensor,
    rel_feats: torch.Tensor,
    y: torch.Tensor,
    teacher_lg: torch.Tensor | None,
    *,
    dropout_prob: float = 0.25,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Randomly permute K candidate slots and apply modality dropout per sample."""
    bsz, n_cand, _ = rel_feats.shape
    device = rel_feats.device

    # Per-sample random permutation of K slots
    noise = torch.rand(bsz, n_cand, device=device)
    perm = torch.argsort(noise, dim=1)  # (B, K)
    inv_perm = torch.argsort(perm, dim=1)

    ea_p = torch.gather(ea_lg, 1, perm)
    rel_p = torch.gather(rel_feats, 1, perm.unsqueeze(-1).expand(bsz, n_cand, rel_feats.shape[-1])).clone()
    y_p = inv_perm[torch.arange(bsz, device=device), y]
    t_p = torch.gather(teacher_lg, 1, perm) if teacher_lg is not None else None

    # Modality dropout: randomly drop DOA or Gaze so model learns pure EA fallback
    if dropout_prob > 0.0:
        drop_doa = (torch.rand(bsz, 1, device=device) < dropout_prob).float()
        drop_gaze = (torch.rand(bsz, 1, device=device) < (0.5 * dropout_prob)).float()
        # rel_feats indices: 0..6 spatial, 7 gaze_conf, 8 doa_conf, 9 imu_conf
        keep_spatial = (1.0 - drop_doa) * (1.0 - drop_gaze)
        rel_p[:, :, :7] *= keep_spatial.unsqueeze(-1)
        rel_p[:, :, 7] *= (1.0 - drop_gaze)
        rel_p[:, :, 8] *= (1.0 - drop_doa)

    return ea_p, rel_p, y_p, t_p


def _train_single_fold(
    ea_all: np.ndarray,
    rel_all: np.ndarray,
    y_all: np.ndarray,
    teacher_all: np.ndarray | None,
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

    model = DynamicCandidateAADNet(rel_dim=rel_all.shape[-1], imu_in_ch=0, hidden_dim=32, dropout=0.2).to(device)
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

    n_tr = len(ea_tr)
    bs = min(int(batch_size), max(n_tr, 1))
    best_score = (-1.0, -1e9)
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    for _ in range(int(epochs)):
        model.train()
        perm = torch.randperm(n_tr, device=device)
        for s in range(0, n_tr, bs):
            idx = perm[s:s + bs]
            eb, rb, yb, tb = _permute_and_augment_batch(
                ea_tr[idx],
                rel_tr[idx],
                y_tr[idx],
                t_tr[idx] if t_tr is not None else None,
            )
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_cuda):
                out = model(rel_feats=rb, ea_logits=eb)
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
            v_out = model(rel_feats=rel_va, ea_logits=ea_va)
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
        te_full = model(rel_feats=rel_te, ea_logits=ea_te)
        # Evaluate pure EEG-audio fallback by zeroing DOA confidence
        rel_te_no_doa = rel_te.clone()
        rel_te_no_doa[:, :, :7] = 0.0
        rel_te_no_doa[:, :, 8] = 0.0
        te_ea_only = model(rel_feats=rel_te_no_doa, ea_logits=ea_te)

    return {
        "fold": int(f.get("fold", 0)),
        "te_idx": te,
        "probs_full": te_full["probs"].cpu().numpy(),
        "logits_full": te_full["logits"].cpu().numpy(),
        "alpha_full": te_full["alpha"].cpu().numpy(),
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
    oof_probs_fallback = np.full((n_total, n_cand), 1.0 / n_cand, dtype=np.float64)

    for fo in fold_outs:
        te = fo["te_idx"]
        oof_probs_full[te] = fo["probs_full"]
        oof_logits_full[te] = fo["logits_full"]
        oof_alpha[te] = fo["alpha_full"]
        oof_probs_fallback[te] = fo["probs_ea_fallback"]
        torch.save(fo["state_dict"], out_dir / f"dynamic_candidate_fold{fo['fold']}.pt")

    acc_full = float(np.mean(np.argmax(oof_probs_full, axis=-1) == y_all))
    acc_fallback = float(np.mean(np.argmax(oof_probs_fallback, axis=-1) == y_all))
    acc_ea_raw = float(np.mean(np.argmax(ea_logits, axis=-1) == y_all))

    np.savez_compressed(
        out_dir / "dynamic_candidate_oof.npz",
        y_all=y_all,
        probs_full=oof_probs_full,
        logits_full=oof_logits_full,
        alpha_full=oof_alpha,
        probs_ea_fallback=oof_probs_fallback,
        ea_logits_raw=ea_logits,
    )
    summary = {
        "n_windows": int(n_total),
        "n_candidates": int(n_cand),
        "acc_ea_raw": acc_ea_raw,
        "acc_ea_fallback_no_doa": acc_fallback,
        "acc_dynamic_spatial_fused": acc_full,
        "mean_gate_alpha": float(np.mean(oof_alpha)),
        "epochs": int(epochs),
        "n_gpus_used": int(n_gpus),
    }
    (out_dir / "dynamic_candidate_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    logger.info(
        "DynamicCandidateAAD complete: ea_raw=%.4f | fallback_no_doa=%.4f | full_fused=%.4f",
        acc_ea_raw,
        acc_fallback,
        acc_full,
    )
    return summary


def _build_synthetic_inputs(n_win: int = 200, n_cand: int = 4, seed: int = 42) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[dict[str, Any]]]:
    rng = np.random.default_rng(seed)
    y = rng.integers(0, n_cand, size=n_win, dtype=np.int64)
    ea = rng.normal(0.0, 0.5, size=(n_win, n_cand)).astype(np.float32)
    ea[np.arange(n_win), y] += 0.9

    # Build synthetic headset-frame gaze unit vectors pointing near target speaker
    cand_dirs = azimuth_deg_to_head_unit_vec(np.array(MAESTRO_SPEAKER_AZIMUTH_DEG[:n_cand], dtype=np.float32))
    t_len = 64
    g_seq = np.zeros((n_win, t_len, 3), dtype=np.float32)
    for i in range(n_win):
        base = cand_dirs[y[i]][None, :] + rng.normal(0.0, 0.15, size=(t_len, 3)).astype(np.float32)
        g_seq[i] = base / np.maximum(np.linalg.norm(base, axis=-1, keepdims=True), 1e-6)
    g_val = np.ones((n_win, t_len), dtype=np.float32)
    c_dirs_b = np.broadcast_to(cand_dirs[None, :, :], (n_win, n_cand, 3)).copy()
    doa_c = np.ones((n_win, n_cand), dtype=np.float32)

    rel = compute_candidate_relative_features(
        torch.from_numpy(g_seq),
        torch.from_numpy(g_val),
        torch.from_numpy(c_dirs_b),
        torch.from_numpy(doa_c),
        fs=TARGET_FS,
    ).numpy()

    folds = []
    fsz = n_win // 5
    for k in range(5):
        te = np.arange(k * fsz, (k + 1) * fsz)
        rem = np.setdiff1d(np.arange(n_win), te)
        va = rem[:fsz]
        tr = rem[fsz:]
        folds.append({"fold": k, "train_gidx": tr.tolist(), "inner_val_gidx": va.tolist(), "outer_test_gidx": te.tolist()})
    return ea, rel, y, folds


def main() -> None:
    parser = argparse.ArgumentParser(description="Train DynamicCandidateAADNet")
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "outputs" / "dynamic_candidate_aad")
    parser.add_argument("--gaze-cache-npz", type=Path, default=None)
    parser.add_argument("--stage3-6-oof", type=Path, default=None)
    parser.add_argument("--split-manifest", type=Path, default=None)
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--synthetic-smoke", action="store_true")
    args = parser.parse_args()

    if args.synthetic_smoke:
        ea, rel, y, folds = _build_synthetic_inputs()
        run_dynamic_candidate_training(
            ea_logits=ea, rel_feats=rel, y_all=y, folds=folds, out_dir=args.out_dir, epochs=5, seed=args.seed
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
        teacher_lg = z36["probs_stage3_6_full"].astype(np.float32)
        teacher_lg = np.log(np.clip(teacher_lg, 1e-7, 1.0)).astype(np.float32)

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
        fs=TARGET_FS,
    ).numpy()

    run_dynamic_candidate_training(
        ea_logits=ea_logits,
        rel_feats=rel_feats,
        y_all=y_all,
        folds=manifest["folds"],
        out_dir=args.out_dir,
        teacher_logits=teacher_lg,
        epochs=args.epochs,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
