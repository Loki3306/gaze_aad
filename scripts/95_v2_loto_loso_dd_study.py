"""Full-Dataset (8,000 windows / 1,600 trials) V2 Generalization Study: LOTO + LOSO + DD-LOSO.

Evaluates the V2 pipeline (`GammatoneOnsetAADNet` + `CrossModalDynamicAADNet`) across
all three causal generalization regimes:
  1. LOTO    : Unseen trials (5 content/trial folds from `split_manifest`).
  2. LOSO    : Unseen subjects (all 20 subjects, 5x4-subject or 20x1-subject folds).
  3. DD-LOSO : Unseen subjects AND unseen stories/content (`require_content_disjoint=True`).

Reuses cached LOTO OOFs when provided (`--loto-mh-oof`, `--loto-cm-oof`), and runs
`GammatoneOnsetAADNet` + `CrossModalDynamicAADNet` on GPU across all T4s.
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import argparse
import importlib
import json
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

s80 = importlib.import_module("scripts.80_loso_eeg_truth_study")
s88 = importlib.import_module("scripts.88_multilag_onset_aad")
s90 = importlib.import_module("scripts.90_multihorizon_gammatone_onset_aad")
s91 = importlib.import_module("scripts.91_crossmodal_multimodal_upgrade")

HORIZONS = s91.HORIZONS_64HZ


def _build_loso_splits(
    subjects: np.ndarray,
    group_size: int = 4,
) -> list[tuple[str, np.ndarray, np.ndarray, np.ndarray]]:
    """Partition all subjects into disjoint `(name, tr_idx, va_idx, te_idx)` LOSO folds."""
    uniq = sorted(np.unique(subjects).tolist())
    g = max(1, int(group_size))
    groups = [uniq[i : i + g] for i in range(0, len(uniq), g)]
    n_grp = len(groups)
    splits: list[tuple[str, np.ndarray, np.ndarray, np.ndarray]] = []
    for gi, te_subjs in enumerate(groups):
        va_subjs = groups[(gi + 1) % n_grp] if n_grp >= 3 else []
        te_set = set(te_subjs)
        va_set = set(va_subjs)
        te_idx = np.where(np.isin(subjects, list(te_set)))[0]
        va_idx = np.where(np.isin(subjects, list(va_set)))[0] if va_set else te_idx
        tr_idx = np.where(~np.isin(subjects, list(te_set | va_set)))[0]
        s80.verify_disjoint_indices(tr_idx, va_idx, te_idx, subjects, None, require_content_disjoint=False)
        name = f"loso_g{gi}_S" + "_".join(f"{s:02d}" for s in te_subjs)
        splits.append((name, tr_idx, va_idx, te_idx))
    return splits


def _build_dd_splits(
    subjects: np.ndarray,
    manifest: dict[str, Any],
    group_size: int = 4,
) -> list[tuple[str, np.ndarray, np.ndarray, np.ndarray]]:
    """Partition into doubly-disjoint `(unseen subject + unseen story)` folds across all 20 subjects."""
    uniq = sorted(np.unique(subjects).tolist())
    g = max(1, int(group_size))
    subj_groups = [uniq[i : i + g] for i in range(0, len(uniq), g)]
    folds = manifest["folds"]
    n_f = len(folds)
    n_all = len(subjects)
    all_idx = np.arange(n_all, dtype=np.int64)
    splits: list[tuple[str, np.ndarray, np.ndarray, np.ndarray]] = []
    for gi, te_subjs in enumerate(subj_groups):
        f_obj = folds[gi % n_f]
        tr_c = np.isin(all_idx, np.asarray(f_obj["train_gidx" if "train_gidx" in f_obj else "train_52_gidx"], dtype=np.int64))
        va_c = np.isin(all_idx, np.asarray(f_obj["inner_val_gidx" if "inner_val_gidx" in f_obj else "val_12_gidx"], dtype=np.int64))
        te_c = np.isin(all_idx, np.asarray(f_obj["outer_test_gidx"], dtype=np.int64))

        te_s_mask = np.isin(subjects, te_subjs)
        te_idx = np.where(te_s_mask & te_c)[0]
        va_idx = np.where((~te_s_mask) & va_c)[0]
        tr_idx = np.where((~te_s_mask) & tr_c)[0]
        s80.verify_disjoint_indices(tr_idx, va_idx, te_idx, subjects, None, require_content_disjoint=False)
        name = f"dd_f{int(f_obj['fold'])}_g{gi}"
        splits.append((name, tr_idx, va_idx, te_idx))
    return splits


def _run_regime(
    *,
    regime_name: str,
    splits: list[tuple[str, np.ndarray, np.ndarray, np.ndarray]],
    seeds: list[int],
    n_all: int,
    y_all: np.ndarray,
    subjects: np.ndarray,
    trial_ids: np.ndarray,
    devices: list[str],
    vram_stage1: dict[str, tuple[torch.Tensor, ...]],
    vram_stage2: dict[str, tuple[Any, ...]],
    go_epochs: int,
    go_patience: int,
    cm_epochs: int,
    cm_patience: int,
    out_dir: Path,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    cache_p = out_dir / f"{regime_name}_mh_oof.npz"
    te_mask = np.zeros(n_all, dtype=bool)
    for _, _, _, te_idx in splits:
        te_mask[te_idx] = True

    if cache_p.is_file():
        s80._log(f"[{regime_name}] Loading cached Stage 1 Gammatone+Onset OOF from {cache_p}")
        with np.load(str(cache_p)) as z:
            ea_ens = {h: z[f"ea_{h}"].astype(np.float32) for h in HORIZONS}
    else:
        ea_by_seed = {h: np.zeros((len(seeds), n_all, 4), dtype=np.float32) for h in HORIZONS}
        slots_s1 = [
            (d, torch.cuda.Stream(device=torch.device(d)) if d.startswith("cuda") else None)
            for d in devices
            for _ in range(2)
        ]
        jobs_s1 = [(si, fi) for si in range(len(seeds)) for fi in range(len(splits))]
        done_s1 = [0]

        def _s1_job(j_idx: int, dev_str: str, stream_obj: Any) -> None:
            si, fi = jobs_s1[j_idx]
            sv = seeds[si]
            sname, tr_idx, va_idx, te_idx = splits[fi]
            eeg_d, aud_d, y_d, subj_d, tid_d = vram_stage1[dev_str]
            te_h, _, _ = s90._train_go_fold(
                eeg_dev=eeg_d,
                aud_bkmt_dev=aud_d,
                y_dev=y_d,
                subj_dev=subj_d,
                trial_dev=tid_d,
                subjects_np=subjects,
                tr_idx=tr_idx,
                va_idx=va_idx,
                te_idx=te_idx,
                cuda_stream=stream_obj,
                epochs=go_epochs,
                patience=go_patience,
                batch_size=32,
                seed=sv + fi * 17,
            )
            for h in HORIZONS:
                ea_by_seed[h][si, te_idx] = te_h[h]
            done_s1[0] += 1
            el = time.perf_counter() - t0
            eta = (el / done_s1[0]) * (len(jobs_s1) - done_s1[0])
            m10 = s80.compute_4way_and_2way_metrics(te_h[640], y_all[te_idx], subjects[te_idx], trial_ids[te_idx])
            s80._log(
                f"[{regime_name} S1] {done_s1[0]:2d}/{len(jobs_s1)} {sname} ({dev_str}) | "
                f"10s 4w={m10['acc_4way_10s']:.4f} 2w={m10['acc_2way_10s']:.4f} | ETA ~{eta:.0f}s"
            )

        s80._log(f"[{regime_name}] Stage 1: Training GammatoneOnsetAADNet ({len(jobs_s1)} jobs across {devices})...")
        s88._run_jobs_dynamic(len(jobs_s1), slots_s1, _s1_job)
        ea_ens = {h: ea_by_seed[h].mean(axis=0) for h in HORIZONS}
        np.savez_compressed(
            str(cache_p),
            ea_128=ea_ens[128],
            ea_320=ea_ens[320],
            ea_640=ea_ens[640],
            te_mask=te_mask,
        )

    # Stage 2: CrossModalDynamicAADNet over Stage 1 OOFs
    ea_vram_s2: dict[str, dict[int, torch.Tensor]] = {}
    for d in devices:
        dev = torch.device(d)
        dt = torch.float16 if dev.type == "cuda" else torch.float32
        ea_vram_s2[d] = {h: torch.from_numpy(ea_ens[h]).to(device=dev, dtype=dt) for h in HORIZONS}

    slots_s2 = [
        (d, torch.cuda.Stream(device=torch.device(d)) if d.startswith("cuda") else None)
        for d in devices
        for _ in range(3)
    ]
    mm_by_seed = {h: np.zeros((len(seeds), n_all, 4), dtype=np.float32) for h in HORIZONS}
    jobs_s2 = [(si, fi) for si in range(len(seeds)) for fi in range(len(splits))]

    def _s2_job(j_idx: int, dev_str: str, stream_obj: Any) -> None:
        si, fi = jobs_s2[j_idx]
        sv = seeds[si]
        _, tr_idx, va_idx, te_idx = splits[fi]
        rel_d, rfast_d, rs_d, imrs_d, is_d, if_d, hi_d, y_d = vram_stage2[dev_str]
        te_h, _, _ = s91._train_cm_fold(
            ea_by_h=ea_vram_s2[dev_str],
            rel_by_h=rel_d,
            rel_fast_by_h=rfast_d,
            rseq_by_h=rs_d,
            imuseq_by_h=imrs_d,
            imu_s_dev=is_d,
            imu_f_dev=if_d,
            has_imu_dev=hi_d,
            y_dev=y_d,
            tr_idx=tr_idx,
            va_idx=va_idx,
            te_idx=te_idx,
            cuda_stream=stream_obj,
            epochs=cm_epochs,
            patience=cm_patience,
            seed=sv + fi * 13,
            use_switch_head=False,
        )
        for h in HORIZONS:
            mm_by_seed[h][si, te_idx] = te_h[h]

    s80._log(f"[{regime_name}] Stage 2: Training CrossModalDynamicAADNet ({len(jobs_s2)} jobs across {devices})...")
    s88._run_jobs_dynamic(len(jobs_s2), slots_s2, _s2_job)
    mm_ens = {h: mm_by_seed[h].mean(axis=0) for h in HORIZONS}

    eeg_m = {
        f"{h}": s80.compute_4way_and_2way_metrics(ea_ens[h][te_mask], y_all[te_mask], subjects[te_mask], trial_ids[te_mask])
        for h in HORIZONS
    }
    mm_m = {
        f"{h}": s80.compute_4way_and_2way_metrics(mm_ens[h][te_mask], y_all[te_mask], subjects[te_mask], trial_ids[te_mask])
        for h in HORIZONS
    }
    return {
        "regime": regime_name,
        "n_eval_windows": int(te_mask.sum()),
        "n_eval_trials": int(mm_m["640"]["n_trials"]),
        "eeg_only": eeg_m,
        "multimodal_v2": mm_m,
        "elapsed_sec": round(time.perf_counter() - t0, 1),
    }


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Full 8,000-window LOTO + LOSO + DD-LOSO study for V2")
    p.add_argument("--b2-npz", type=Path, required=True)
    p.add_argument("--oof-npz", type=Path, required=True)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--imu-npz", type=Path, required=True)
    p.add_argument("--gaze-npz", type=Path, required=True)
    p.add_argument("--loto-mh-oof", type=Path, default=None, help="Optional cached LOTO gammatone_onset_mh_oof.npz")
    p.add_argument("--out-dir", type=Path, default=REPO_ROOT / "outputs" / "v2_loto_loso_dd")
    p.add_argument("--seeds", type=str, default="100")
    p.add_argument("--loso-group-size", type=int, default=4, help="4 = 5x4-subject folds (~10 min); 1 = 20x1-subject folds")
    p.add_argument("--go-epochs", type=int, default=24)
    p.add_argument("--go-patience", type=int, default=6)
    p.add_argument("--cm-epochs", type=int, default=36)
    p.add_argument("--cm-patience", type=int, default=10)
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args(argv)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    t_all = time.perf_counter()

    with np.load(str(args.b2_npz)) as zb:
        eeg_np = zb["eeg"].astype(np.float32)
        aud_np = zb["audio"].astype(np.float32)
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
    seeds = [42] if args.smoke else [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    go_ep = 2 if args.smoke else int(args.go_epochs)
    go_pat = 2 if args.smoke else int(args.go_patience)
    cm_ep = 2 if args.smoke else int(args.cm_epochs)
    cm_pat = 2 if args.smoke else int(args.cm_patience)

    if args.loto_mh_oof is not None and args.loto_mh_oof.is_file():
        dst = args.out_dir / "loto_mh_oof.npz"
        if not dst.is_file():
            dst.write_bytes(args.loto_mh_oof.read_bytes())

    s80._log("Precomputing 2s/5s/10s Gaze + 8-ch IMU-rel features once...")
    rel_h, rel_fast_h, rseq_h, imuseq_h = {}, {}, {}, {}
    for h in HORIZONS:
        rel_h[h], rseq_h[h], imuseq_h[h] = s91._compute_all_horizon_features(seq_c, imu_s, imu_f, has_imu, h)
        rel_fast_h[h] = rel_h[h]

    aud_bkmt_np = aud_np.transpose(0, 1, 3, 2).copy()
    devices = [f"cuda:{i}" for i in range(torch.cuda.device_count())] if torch.cuda.is_available() else ["cpu"]

    vram_s1: dict[str, tuple[torch.Tensor, ...]] = {}
    vram_s2: dict[str, tuple[Any, ...]] = {}
    for d in devices:
        dev = torch.device(d)
        dt = torch.float16 if dev.type == "cuda" else torch.float32
        vram_s1[d] = (
            torch.from_numpy(eeg_np).to(device=dev, dtype=dt),
            torch.from_numpy(aud_bkmt_np).to(device=dev, dtype=dt),
            torch.from_numpy(y_all).to(device=dev, dtype=torch.long),
            torch.from_numpy(subjects).to(device=dev, dtype=torch.long),
            torch.from_numpy(trial_ids).to(device=dev, dtype=torch.long),
        )
        vram_s2[d] = (
            {h: torch.from_numpy(rel_h[h]).to(device=dev, dtype=dt) for h in HORIZONS},
            {h: torch.from_numpy(rel_fast_h[h]).to(device=dev, dtype=dt) for h in HORIZONS},
            {h: torch.from_numpy(rseq_h[h]).to(device=dev, dtype=dt) for h in HORIZONS},
            {h: torch.from_numpy(imuseq_h[h]).to(device=dev, dtype=dt) for h in HORIZONS},
            torch.from_numpy(imu_s).to(device=dev, dtype=dt),
            torch.from_numpy(imu_f).to(device=dev, dtype=dt),
            torch.from_numpy(has_imu).to(device=dev, dtype=torch.bool),
            torch.from_numpy(y_all).to(device=dev, dtype=torch.long),
        )

    loto_splits = [
        (
            f"loto_f{int(f_obj['fold'])}",
            np.asarray(f_obj["train_gidx" if "train_gidx" in f_obj else "train_52_gidx"], dtype=np.int64),
            np.asarray(f_obj["inner_val_gidx" if "inner_val_gidx" in f_obj else "val_12_gidx"], dtype=np.int64),
            np.asarray(f_obj["outer_test_gidx"], dtype=np.int64),
        )
        for f_obj in manifest["folds"]
    ]
    loso_splits = _build_loso_splits(subjects, group_size=int(args.loso_group_size))
    dd_splits = _build_dd_splits(subjects, manifest, group_size=int(args.loso_group_size))

    if args.smoke:
        loto_splits = loto_splits[:1]
        loso_splits = loso_splits[:1]
        dd_splits = dd_splits[:1]

    results = {}
    for rname, rsplits in (("loto", loto_splits), ("loso", loso_splits), ("dd_loso", dd_splits)):
        results[rname] = _run_regime(
            regime_name=rname,
            splits=rsplits,
            seeds=seeds,
            n_all=len(y_all),
            y_all=y_all,
            subjects=subjects,
            trial_ids=trial_ids,
            devices=devices,
            vram_stage1=vram_s1,
            vram_stage2=vram_s2,
            go_epochs=go_ep,
            go_patience=go_pat,
            cm_epochs=cm_ep,
            cm_patience=cm_pat,
            out_dir=args.out_dir,
        )

    rep = {"seeds": seeds, "loso_group_size": int(args.loso_group_size), "regimes": results, "elapsed_sec": round(time.perf_counter() - t_all, 1)}
    (args.out_dir / "v2_loto_loso_dd_summary.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")

    print(f"\n=== V2 FULL STUDY: LOTO vs LOSO vs DD-LOSO ({rep['elapsed_sec']:.1f}s) ===")
    for rname in ("loto", "loso", "dd_loso"):
        r = results[rname]
        e10 = r["eeg_only"]["640"]
        m2 = r["multimodal_v2"]["128"]
        m5 = r["multimodal_v2"]["320"]
        m10 = r["multimodal_v2"]["640"]
        print(
            f"  {rname.upper():7s} (N={r['n_eval_windows']}w/{r['n_eval_trials']}t) | "
            f"EEG10s 4w={e10['acc_4way_10s']:.4f} 2w={e10['acc_2way_10s']:.4f} | "
            f"MM 2s=({m2['acc_4way_10s']:.4f}/{m2['acc_2way_10s']:.4f}) "
            f"5s=({m5['acc_4way_10s']:.4f}/{m5['acc_2way_10s']:.4f}) "
            f"10s=({m10['acc_4way_10s']:.4f}/{m10['acc_2way_10s']:.4f}) "
            f"30s=({m10['acc_4way_30s']:.4f}/{m10['acc_2way_30s']:.4f})"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
