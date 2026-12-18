"""Fast (~2-3 min) Cross-Modal Multimodal Upgrade (`CrossModalDynamicAADNet`) over saved OOFs.

Reuses `/kaggle/working/mh_gam_ons_3seed/gammatone_onset_mh_oof.npz` (zero EEG retraining!),
adds 8-ch `imu_rel_seq` (with `imu_rel_yaw`), dynamic `ea_reliability_gate`, and candidate-
equivariant Cross-Modal Self-Attention trained with `CrossEntropy + Pairwise Margin Ranking`
across `2s`, `5s`, and `10s`.

Usage:
  python -u scripts/91_crossmodal_multimodal_upgrade.py --mh-oof ... --oof-npz ... --manifest ... --imu-npz ... --gaze-npz ...
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import argparse
from contextlib import nullcontext
import importlib
import json
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data.imu_sequence_builder import ACC_SCALE_MPS2, GYRO_SCALE_DPS
from src.models.cross_modal_dynamic_aad import CrossModalDynamicAADNet
from src.preprocessing.candidate_relative_geometry import (
    MAESTRO_SPEAKER_AZIMUTH_DEG,
    azimuth_deg_to_head_unit_vec,
    compute_candidate_relative_features,
    compute_candidate_relative_sequence,
    compute_imu_candidate_relative_sequence,
    extract_headset_gaze_unit_vectors,
)

s80 = importlib.import_module("scripts.80_loso_eeg_truth_study")
s81 = importlib.import_module("scripts.81_full_6mod_loto_loso_dd_benchmark")
s88 = importlib.import_module("scripts.88_multilag_onset_aad")

HORIZONS_64HZ: tuple[int, ...] = (128, 320, 640)
HORIZON_PROBS: tuple[float, ...] = (0.25, 0.30, 0.45)


def _pairwise_margin_loss(logits: torch.Tensor, y: torch.Tensor, margin: float = 0.6) -> torch.Tensor:
    bsz, k = logits.shape
    pos = logits[torch.arange(bsz, device=logits.device), y].unsqueeze(1)
    mask = F.one_hot(y, num_classes=k).bool()
    neg = logits.masked_select(~mask).view(bsz, k - 1)
    return F.softplus(margin - (pos - neg)).mean()


def _compute_all_horizon_features(
    seq_c: np.ndarray,
    imu_s: np.ndarray,
    imu_f: np.ndarray,
    has_imu: np.ndarray,
    t_h: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    sc = seq_c[:, :t_h]
    ims = imu_s[:, :t_h]
    imf = imu_f[:, :t_h]
    g_unit, g_val = extract_headset_gaze_unit_vectors(sc)
    n_win = len(sc)
    c_dirs = np.broadcast_to(
        azimuth_deg_to_head_unit_vec(np.array(MAESTRO_SPEAKER_AZIMUTH_DEG, dtype=np.float32))[None],
        (n_win, 4, 3),
    ).copy()
    doa_c = np.ones((n_win, 4), dtype=np.float32)
    ig = np.deg2rad(
        imf[:, :, [s81._F_IDX["gx_corr_s"], s81._F_IDX["gy_corr_s"], s81._F_IDX["gz_corr_s"]]] * float(GYRO_SCALE_DPS)
    ).astype(np.float32)
    ia = (
        imf[:, :, [s81._F_IDX["acc_dyn_x_s"], s81._F_IDX["acc_dyn_y_s"], s81._F_IDX["acc_dyn_z_s"]]] * float(ACC_SCALE_MPS2)
    ).astype(np.float32)
    iv = (ims[:, :, s81._S_IDX["sample_valid"]] > 0.5).astype(np.float32)
    iv[~has_imu] = 0.0
    rel_yaw = (ims[:, :, s81._S_IDX["rel_yaw_rad"]] - ims[:, 0:1, s81._S_IDX["rel_yaw_rad"]]).astype(np.float32)

    rel_np = compute_candidate_relative_features(
        torch.from_numpy(g_unit),
        torch.from_numpy(g_val.astype(np.float32)),
        torch.from_numpy(c_dirs),
        torch.from_numpy(doa_c),
        imu_gyro_head=torch.from_numpy(ig),
        imu_acc_head=torch.from_numpy(ia),
        imu_valid=torch.from_numpy(iv),
        fs=64.0,
    ).numpy().astype(np.float32)

    lp, rp = sc[:, :, s81._G_IDX["L_pupil"]], sc[:, :, s81._G_IDX["R_pupil"]]
    lpv, rpv = sc[:, :, s81._G_IDX["L_pupil_valid"]] > 0.5, sc[:, :, s81._G_IDX["R_pupil_valid"]] > 0.5
    p_mean = np.where(lpv & rpv, 0.5 * (lp + rp), np.where(lpv, lp, np.where(rpv, rp, 0.0))).astype(np.float32)
    p_valid = (lpv | rpv).astype(np.float32)

    rseq_parts, imuseq_parts = [], []
    for s0 in range(0, n_win, 2000):
        s1 = min(s0 + 2000, n_win)
        rseq_parts.append(
            compute_candidate_relative_sequence(
                torch.from_numpy(g_unit[s0:s1]),
                torch.from_numpy(g_val[s0:s1].astype(np.float32)),
                torch.from_numpy(c_dirs[s0:s1]),
                torch.from_numpy(doa_c[s0:s1]),
                imu_gyro_head=torch.from_numpy(ig[s0:s1]),
                imu_acc_head=torch.from_numpy(ia[s0:s1]),
                imu_valid=torch.from_numpy(iv[s0:s1]),
                pupil_mean=torch.from_numpy(p_mean[s0:s1]),
                pupil_valid=torch.from_numpy(p_valid[s0:s1]),
                include_gaze_speed=True,
                fs=64.0,
                stride=4,
            ).numpy()
        )
        imuseq_parts.append(
            compute_imu_candidate_relative_sequence(
                torch.from_numpy(ig[s0:s1]),
                torch.from_numpy(ia[s0:s1]),
                torch.from_numpy(iv[s0:s1]),
                torch.from_numpy(c_dirs[s0:s1]),
                torch.from_numpy(doa_c[s0:s1]),
                imu_rel_yaw=torch.from_numpy(rel_yaw[s0:s1]),
                fs=64.0,
                stride=4,
            ).numpy()
        )
    return (
        rel_np,
        np.concatenate(rseq_parts, axis=0).astype(np.float32),
        np.concatenate(imuseq_parts, axis=0).astype(np.float32),
    )


def _train_cm_fold(
    *,
    ea_by_h: dict[int, torch.Tensor],
    rel_by_h: dict[int, torch.Tensor],
    rseq_by_h: dict[int, torch.Tensor],
    imuseq_by_h: dict[int, torch.Tensor],
    imu_s_dev: torch.Tensor,
    imu_f_dev: torch.Tensor,
    has_imu_dev: torch.Tensor,
    y_dev: torch.Tensor,
    tr_idx: np.ndarray,
    va_idx: np.ndarray,
    te_idx: np.ndarray,
    cuda_stream: Any = None,
    epochs: int = 36,
    patience: int = 10,
    batch_size: int = 128,
    lr: float = 1e-3,
    seed: int = 42,
) -> tuple[dict[int, np.ndarray], dict[str, torch.Tensor]]:
    device = imu_s_dev.device
    use_cuda = device.type == "cuda"
    s_ctx = torch.cuda.stream(cuda_stream) if (use_cuda and cuda_stream is not None) else nullcontext()

    with s_ctx:
        torch.manual_seed(int(seed))
        gen = torch.Generator(device=device)
        gen.manual_seed(int(seed))

        rel_seq_ch = int(rseq_by_h[HORIZONS_64HZ[0]].shape[2])
        imu_seq_ch = int(imuseq_by_h[HORIZONS_64HZ[0]].shape[2])
        model = CrossModalDynamicAADNet(rel_dim=14, rel_seq_ch=rel_seq_ch, imu_rel_seq_ch=imu_seq_ch).to(device)
        opt = s80._make_fused_adamw(model.parameters(), lr=lr, weight_decay=2e-4, use_cuda=use_cuda)
        sch = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", factor=0.5, patience=4, min_lr=1e-5)
        scaler = torch.amp.GradScaler("cuda", enabled=use_cuda)

        tr_t = torch.from_numpy(tr_idx).to(device=device, dtype=torch.long)
        va_t = torch.from_numpy(va_idx).to(device=device, dtype=torch.long)
        te_t = torch.from_numpy(te_idx).to(device=device, dtype=torch.long)

        best_score = (-1.0, -1e9)
        best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        bad = 0
        n_tr = tr_t.numel()

        for ep in range(1, int(epochs) + 1):
            model.train()
            rng_ep = np.random.default_rng(int(seed) * 991 + ep)
            perm = tr_t[torch.randperm(n_tr, generator=gen, device=device)]
            for s0 in range(0, n_tr, batch_size):
                b = perm[s0 : s0 + batch_size]
                bsz = b.numel()
                t_h = int(rng_ep.choice(HORIZONS_64HZ, p=HORIZON_PROBS))
                yb = y_dev[b]
                # Train on K in {2, 3, 4} so set_attn & ea_gate generalize to 2-speaker real-time cand_mask
                cand_mask = None
                if rng_ep.random() < 0.5:
                    k_keep = int(rng_ep.choice([2, 3]))
                    scores = torch.rand((bsz, 4), generator=gen, device=device)
                    scores[torch.arange(bsz, device=device), yb] = 2.0  # always keep true target active
                    topk_idx = torch.topk(scores, k=k_keep, dim=1).indices
                    cand_mask = torch.zeros((bsz, 4), dtype=torch.bool, device=device)
                    cand_mask.scatter_(1, topk_idx, True)
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_cuda):
                    out = model(
                        ea_logits=ea_by_h[t_h][b].float(),
                        rel_feats=rel_by_h[t_h][b].float(),
                        rel_seq=rseq_by_h[t_h][b].float(),
                        imu_rel_seq=imuseq_by_h[t_h][b].float(),
                        imu_slow=imu_s_dev[b, :t_h].float(),
                        imu_fast=imu_f_dev[b, :t_h].float(),
                        has_imu=has_imu_dev[b],
                        cand_mask=cand_mask,
                    )
                    lg = out["logits"].float()
                    loss = F.cross_entropy(lg, yb, label_smoothing=0.03) + 0.25 * _pairwise_margin_loss(lg, yb)
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()

            model.eval()
            accs, ces = [], []
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_cuda):
                for t_h in HORIZONS_64HZ:
                    va_lg = torch.cat(
                        [
                            model(
                                ea_logits=ea_by_h[t_h][va_t[s0 : s0 + 512]].float(),
                                rel_feats=rel_by_h[t_h][va_t[s0 : s0 + 512]].float(),
                                rel_seq=rseq_by_h[t_h][va_t[s0 : s0 + 512]].float(),
                                imu_rel_seq=imuseq_by_h[t_h][va_t[s0 : s0 + 512]].float(),
                                imu_slow=imu_s_dev[va_t[s0 : s0 + 512], :t_h].float(),
                                imu_fast=imu_f_dev[va_t[s0 : s0 + 512], :t_h].float(),
                                has_imu=has_imu_dev[va_t[s0 : s0 + 512]],
                            )["logits"].float()
                            for s0 in range(0, va_t.numel(), 512)
                        ],
                        dim=0,
                    )
                    accs.append(float((va_lg.argmax(dim=1) == y_dev[va_t]).float().mean().item()))
                    ces.append(float(F.cross_entropy(va_lg, y_dev[va_t]).item()))
            mean_acc = sum(accs) / len(accs)
            sch.step(mean_acc)
            sc = (round(mean_acc, 5), -(sum(ces) / len(ces)))
            if sc > best_score:
                best_score = sc
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
                bad = 0
            else:
                bad += 1
                if bad >= int(patience):
                    break

        model.load_state_dict(best_state)
        model.eval()
        te_by_h: dict[int, np.ndarray] = {}
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_cuda):
            for t_h in HORIZONS_64HZ:
                te_lg = torch.cat(
                    [
                        model(
                            ea_logits=ea_by_h[t_h][te_t[s0 : s0 + 512]].float(),
                            rel_feats=rel_by_h[t_h][te_t[s0 : s0 + 512]].float(),
                            rel_seq=rseq_by_h[t_h][te_t[s0 : s0 + 512]].float(),
                            imu_rel_seq=imuseq_by_h[t_h][te_t[s0 : s0 + 512]].float(),
                            imu_slow=imu_s_dev[te_t[s0 : s0 + 512], :t_h].float(),
                            imu_fast=imu_f_dev[te_t[s0 : s0 + 512], :t_h].float(),
                            has_imu=has_imu_dev[te_t[s0 : s0 + 512]],
                        )["logits"].float()
                        for s0 in range(0, te_t.numel(), 512)
                    ],
                    dim=0,
                )
                te_by_h[t_h] = te_lg.detach().cpu().numpy().astype(np.float32)
        cpu_state = {k: v.detach().cpu() for k, v in best_state.items()}
        if use_cuda and cuda_stream is not None:
            cuda_stream.synchronize()
        return te_by_h, cpu_state


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="CrossModalDynamicAADNet Multi-Horizon Upgrade (~2-3 min)")
    p.add_argument("--mh-oof", type=Path, required=True, help="gammatone_onset_mh_oof.npz")
    p.add_argument("--oof-npz", type=Path, required=True)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--imu-npz", type=Path, required=True)
    p.add_argument("--gaze-npz", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, default=REPO_ROOT / "outputs" / "crossmodal_mh_upgrade")
    p.add_argument("--seeds", type=str, default="42,100,2026")
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args(argv)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = args.out_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    with np.load(str(args.mh_oof)) as zm:
        ea_np = {128: zm["ea_128"].astype(np.float32), 320: zm["ea_320"].astype(np.float32), 640: zm["ea_640"].astype(np.float32)}
    with np.load(str(args.oof_npz), allow_pickle=True) as zo:
        y_all = np.asarray(zo["y_all"], dtype=np.int64)
        subjects = np.asarray(zo["subjects"], dtype=np.int64)
        trial_ids = np.asarray(zo["trial_ids"], dtype=np.int64)
    with np.load(str(args.imu_npz)) as zi:
        imu_s = zi["slow_v2" if "slow_v2" in zi.files else "slow"].astype(np.float32)
        imu_f = zi["fast_v2" if "fast_v2" in zi.files else "fast"].astype(np.float32)
        has_imu = zi["has_imu"].astype(bool)
    with np.load(str(args.gaze_npz)) as zg:
        seq_c = zg["seq_causal"].astype(np.float32)

    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    folds = manifest["folds"][:1] if args.smoke else manifest["folds"]
    seeds = [42] if args.smoke else [int(s.strip()) for s in args.seeds.split(",") if s.strip()]

    s80._log("Computing 2s/5s/10s Gaze + 8-ch IMU-rel features...")
    rel_h, rseq_h, imuseq_h = {}, {}, {}
    for h in HORIZONS_64HZ:
        rel_h[h], rseq_h[h], imuseq_h[h] = _compute_all_horizon_features(seq_c, imu_s, imu_f, has_imu, h)

    devices = [f"cuda:{i}" for i in range(torch.cuda.device_count())] if torch.cuda.is_available() else ["cpu"]
    vram: dict[str, tuple[Any, ...]] = {}
    slots: list[tuple[str, Any]] = []
    for d in devices:
        dev = torch.device(d)
        dt = torch.float16 if dev.type == "cuda" else torch.float32
        vram[d] = (
            {h: torch.from_numpy(ea_np[h]).to(device=dev, dtype=dt) for h in HORIZONS_64HZ},
            {h: torch.from_numpy(rel_h[h]).to(device=dev, dtype=dt) for h in HORIZONS_64HZ},
            {h: torch.from_numpy(rseq_h[h]).to(device=dev, dtype=dt) for h in HORIZONS_64HZ},
            {h: torch.from_numpy(imuseq_h[h]).to(device=dev, dtype=dt) for h in HORIZONS_64HZ},
            torch.from_numpy(imu_s).to(device=dev, dtype=dt),
            torch.from_numpy(imu_f).to(device=dev, dtype=dt),
            torch.from_numpy(has_imu).to(device=dev, dtype=torch.bool),
            torch.from_numpy(y_all).to(device=dev, dtype=torch.long),
        )
        if dev.type == "cuda":
            for _ in range(3):
                slots.append((d, torch.cuda.Stream(device=dev)))
        else:
            slots.append((d, None))

    jobs = [(si, fi) for si in range(len(seeds)) for fi in range(len(folds))]
    ens = {h: np.zeros((len(seeds), len(y_all), 4), dtype=np.float32) for h in HORIZONS_64HZ}
    te_mask = np.zeros(len(y_all), dtype=bool)
    for f_obj in folds:
        te_mask[np.asarray(f_obj["outer_test_gidx"], dtype=np.int64)] = True

    def _job(j_idx: int, dev_str: str, stream_obj: Any) -> None:
        si, fi = jobs[j_idx]
        sv = seeds[si]
        f_obj = folds[fi]
        tr_idx = np.asarray(f_obj["train_gidx" if "train_gidx" in f_obj else "train_52_gidx"], dtype=np.int64)
        va_idx = np.asarray(f_obj["inner_val_gidx" if "inner_val_gidx" in f_obj else "val_12_gidx"], dtype=np.int64)
        te_idx = np.asarray(f_obj["outer_test_gidx"], dtype=np.int64)
        ea_d, rel_d, rs_d, imrs_d, is_d, if_d, hi_d, y_d = vram[dev_str]
        te_h, st = _train_cm_fold(
            ea_by_h=ea_d, rel_by_h=rel_d, rseq_by_h=rs_d, imuseq_by_h=imrs_d,
            imu_s_dev=is_d, imu_f_dev=if_d, has_imu_dev=hi_d, y_dev=y_d,
            tr_idx=tr_idx, va_idx=va_idx, te_idx=te_idx, cuda_stream=stream_obj,
            epochs=(2 if args.smoke else 36), patience=(2 if args.smoke else 10), seed=sv + fi * 13,
        )
        for h in HORIZONS_64HZ:
            ens[h][si, te_idx] = te_h[h]
        torch.save(st, ckpt_dir / f"crossmodal_mh_s{sv}_fold{int(f_obj['fold'])}.pt")

    s80._log(f"Training CrossModalDynamicAADNet ({len(jobs)} jobs across {devices})...")
    s88._run_jobs_dynamic(len(jobs), slots, _job)

    metrics = {
        f"{h}_samples": s80.compute_4way_and_2way_metrics(ens[h].mean(axis=0)[te_mask], y_all[te_mask], subjects[te_mask], trial_ids[te_mask])
        for h in HORIZONS_64HZ
    }
    (args.out_dir / "crossmodal_summary.json").write_text(json.dumps({"metrics": metrics, "elapsed_sec": round(time.perf_counter() - t0, 1)}, indent=2))
    np.savez_compressed(str(args.out_dir / "crossmodal_mh_oof.npz"), mm_128=ens[128].mean(axis=0), mm_320=ens[320].mean(axis=0), mm_640=ens[640].mean(axis=0), te_mask=te_mask)

    print(f"\n=== CROSS-MODAL DYNAMIC AAD v2 ({time.perf_counter()-t0:.1f}s) ===")
    for h, sec, base4, base2 in ((128, "2s", 0.3736, 0.6218), (320, "5s", 0.4546, 0.7006), (640, "10s", 0.4948, 0.7344)):
        m = metrics[f"{h}_samples"]
        print(f"  {sec:3s} | 4w={m['acc_4way_10s']:.4f} ({m['acc_4way_10s']-base4:+.4f}) | 2w={m['acc_2way_10s']:.4f} ({m['acc_2way_10s']-base2:+.4f}) | 30s: 4w={m['acc_4way_30s']:.4f} 2w={m['acc_2way_30s']:.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
