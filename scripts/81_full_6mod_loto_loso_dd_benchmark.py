"""Resumable, AMP-accelerated 6-Modality x 3-Regime (LOTO / LOSO / DD-LOSO) Benchmark.

Stages (independently runnable and atomically checkpointed with `--resume`):
  Stage A: Load NPZ caches & compute causal candidate-relative features (14 scalar, 9 seq).
  Stage B: Load or train 16-fold LOSO & 16-subject DD-LOSO RefCAADModel (`dd_loso/`).
  Stage C: Train 18-cell (6 modalities x 3 regimes) DynamicCandidateAADNet matrix in FP16 AMP,
           skipping disabled modality branches (`selectors/{regime}/{mod}/`), saving per-fold/subject.
  Stage D: Pre-separate real MAESTRO 2-speaker trials once on GPU (`sepformer_cache/`).
  Stage E: Replay real-time 2-speaker E2E (`rt/{regime}/{mod}/{trial}/`) using strict-matched
           selector reconstruction and explicit latency/CPU/GPU reporting.
  Stage F: Aggregate final `full_6mod_summary.json`.

Flags: `--resume`, `--offline-only`, `--realtime-only`, `--streams-per-gpu` (default 1).
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
import copy
import importlib
import json
from pathlib import Path
import queue
import sys
import time
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data.imu_sequence_builder import ACC_SCALE_MPS2, FAST_CHANNELS, GYRO_SCALE_DPS, SLOW_CHANNELS
from src.deployment.neural_separator import (
    CausalNeuralSeparatorConfig,
    CausalOverlapNeuralSeparator,
    make_speechbrain_sepformer_fn,
)
from src.deployment.virtual_mic_array import VirtualArrayConfig, VirtualHeadsetArray
from src.models.dynamic_candidate_aad import DynamicCandidateAADNet
from src.preprocessing.candidate_relative_geometry import (
    CANDIDATE_REL_FEATURE_NAMES,
    MAESTRO_SPEAKER_AZIMUTH_DEG,
    azimuth_deg_to_head_unit_vec,
    compute_candidate_relative_features,
    compute_candidate_relative_sequence,
    extract_headset_gaze_unit_vectors,
)
from src.preprocessing.gaze_preprocessing import CAUSAL_GAZE_CHANNELS

s64 = importlib.import_module("scripts.64_extract_pure_h1b_couple_logits")
s68 = importlib.import_module("scripts.68_batch_raw_realtime_eval")
s71 = importlib.import_module("scripts.71_realtime_neural_aad_e2e")
s80 = importlib.import_module("scripts.80_loso_eeg_truth_study")

MODALITIES: tuple[str, ...] = ("eeg", "imu", "gaze", "eeg+imu", "eeg+gaze", "eeg+imu+gaze")
_S_IDX = {n: i for i, n in enumerate(SLOW_CHANNELS)}
_F_IDX = {n: i for i, n in enumerate(FAST_CHANNELS)}
_G_IDX = {n: i for i, n in enumerate(CAUSAL_GAZE_CHANNELS)}
_REL_IDX = {n: i for i, n in enumerate(CANDIDATE_REL_FEATURE_NAMES)}

# Exact feature indices in CANDIDATE_REL_FEATURE_NAMES (14-dim):
#   0..5: gaze alignment/velocity/dwell/stability
#   6..10: IMU motion/acc/mag
#   11: gaze_conf, 12: doa_conf, 13: imu_conf
_GAZE_SCALAR_COLS = tuple(range(0, 6)) + (_REL_IDX["gaze_conf"],)
_IMU_SCALAR_COLS = tuple(range(6, 11)) + (_REL_IDX["imu_conf"],)
# Sequence channels (9-dim when include_gaze_speed=True):
#   0..5: gaze dir/align/dwell/valid, 6..7: IMU motion/acc, 8: gaze speed
_GAZE_SEQ_COLS = (0, 1, 2, 3, 4, 5, 8)
_IMU_SEQ_COLS = (6, 7)


def _mod_flags(mod: str) -> tuple[bool, bool, bool]:
    parts = set(mod.split("+"))
    return ("eeg" in parts, "imu" in parts, "gaze" in parts)


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def _atomic_torch_save(obj: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, str(tmp))
    tmp.replace(path)


def _atomic_npz_save(path: Path, **arrays: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / (path.stem + ".tmp.npz")
    np.savez_compressed(str(tmp), **arrays)
    tmp.replace(path)


def build_selector_from_state_dict(sd: dict[str, torch.Tensor]) -> DynamicCandidateAADNet:
    """Reconstruct `DynamicCandidateAADNet` with exact dims matching saved checkpoint `sd`."""
    imu_w = sd.get("imu_scorer.0.weight")
    in_imu = int(imu_w.shape[1]) if imu_w is not None else 7
    has_rel_tcn = "rel_tcn.stem.weight" in sd
    rel_seq_ch = int(sd["rel_tcn.stem.weight"].shape[1]) if has_rel_tcn else 9
    has_imu_tcn = "imu_rel_tcn.stem.weight" in sd
    imu_seq_ch = int(sd["imu_rel_tcn.stem.weight"].shape[1]) if has_imu_tcn else 6
    sel = DynamicCandidateAADNet(
        rel_dim=(16 if in_imu in (9, 25) else 14),
        use_imu_encoder=bool(in_imu in (23, 25)),
        use_rel_tcn=has_rel_tcn,
        rel_seq_ch=rel_seq_ch,
        use_imu_rel_tcn=has_imu_tcn,
        imu_rel_seq_ch=imu_seq_ch,
    )
    sel.load_state_dict(sd, strict=True)
    sel.eval()
    return sel


def _run_jobs_dynamic(n_jobs: int, slots: list[tuple[str, Any]], fn: Any) -> None:
    """Dynamic thread-safe work queue so no GPU sits idle when job counts aren't divisible."""
    if n_jobs <= 0:
        return
    n_workers = min(max(1, len(slots)), n_jobs)
    if n_workers == 1:
        d0, s0 = slots[0]
        for j in range(n_jobs):
            fn(j, d0, s0)
        return
    q: queue.Queue[int] = queue.Queue()
    for j in range(n_jobs):
        q.put(j)

    def _worker(slot_i: int) -> None:
        d_s, st_s = slots[slot_i]
        while True:
            try:
                j = q.get_nowait()
            except queue.Empty:
                return
            try:
                fn(j, d_s, st_s)
            finally:
                q.task_done()

    with ThreadPoolExecutor(max_workers=n_workers) as pool:
        futs = [pool.submit(_worker, s) for s in range(n_workers)]
        for f in futs:
            f.result()


def _apply_modality_masks(
    ea_b: torch.Tensor,
    rel_b: torch.Tensor,
    rseq_b: torch.Tensor | None,
    islow: torch.Tensor | None,
    ifast: torch.Tensor | None,
    himu: torch.Tensor | None,
    *,
    use_eeg: bool,
    use_imu: bool,
    use_gaze: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
    """Apply exact index-level modality masks & skip disabled temporal branches."""
    if not use_eeg:
        ea_b = torch.zeros_like(ea_b)
    rel_out = rel_b.clone()
    if not use_gaze:
        rel_out[..., list(_GAZE_SCALAR_COLS)] = 0.0
        rseq_out = None  # skip rel_tcn completely when gaze is disabled (alpha_gaze == 0)
    else:
        rseq_out = rseq_b.clone() if rseq_b is not None else None

    if not use_imu:
        rel_out[..., list(_IMU_SCALAR_COLS)] = 0.0
        if rel_out.shape[-1] >= 16:
            rel_out[..., 14:] = 0.0
        if rseq_out is not None:
            rseq_out[:, :, list(_IMU_SEQ_COLS), :] = 0.0
        islow_out, ifast_out, himu_out = None, None, None  # skip DualPathCausalIMUTCN completely
    else:
        islow_out, ifast_out, himu_out = islow, ifast, himu

    return ea_b, rel_out, rseq_out, islow_out, ifast_out, himu_out


def _train_selector_vram(
    *,
    ea_dev: torch.Tensor,
    rel_dev: torch.Tensor,
    rel_seq_dev: torch.Tensor | None,
    imu_slow_dev: torch.Tensor,
    imu_fast_dev: torch.Tensor,
    has_imu_dev: torch.Tensor,
    y_dev: torch.Tensor,
    tr_idx: np.ndarray,
    va_idx: np.ndarray,
    te_idx: np.ndarray,
    use_eeg: bool,
    use_imu: bool,
    use_gaze: bool,
    use_amp: bool = True,
    cuda_stream: Any = None,
    epochs: int = 25,
    patience: int = 6,
    batch_size: int = 256,
    lr: float = 2e-3,
    seed: int = 42,
) -> tuple[np.ndarray, dict[str, torch.Tensor]]:
    """Train `DynamicCandidateAADNet` in VRAM with FP16 AMP & disabled-branch skipping."""
    device = ea_dev.device
    use_cuda = device.type == "cuda"
    amp_on = bool(use_cuda and use_amp)
    s_ctx = torch.cuda.stream(cuda_stream) if (use_cuda and cuda_stream is not None) else nullcontext()

    with s_ctx:
        torch.manual_seed(int(seed))
        gen = torch.Generator(device=device)
        gen.manual_seed(int(seed))

        rel_ch = int(rel_seq_dev.shape[2]) if rel_seq_dev is not None else 9
        sel = DynamicCandidateAADNet(
            rel_dim=int(rel_dev.shape[-1]),
            use_imu_encoder=True,
            use_rel_tcn=(rel_seq_dev is not None),
            rel_seq_ch=rel_ch,
        ).to(device)
        opt = s80._make_fused_adamw(sel.parameters(), lr=lr, weight_decay=1e-4, use_cuda=use_cuda)
        scaler = torch.amp.GradScaler("cuda", enabled=amp_on)

        tr_t = torch.from_numpy(tr_idx).to(device=device, dtype=torch.long)
        va_t = torch.from_numpy(va_idx).to(device=device, dtype=torch.long)
        te_t = torch.from_numpy(te_idx).to(device=device, dtype=torch.long)

        def _forward_batch(b: torch.Tensor) -> torch.Tensor:
            ea_b, rel_b, rseq_b, islow, ifast, himu = _apply_modality_masks(
                ea_dev[b],
                rel_dev[b],
                rel_seq_dev[b] if rel_seq_dev is not None else None,
                imu_slow_dev[b],
                imu_fast_dev[b],
                has_imu_dev[b],
                use_eeg=use_eeg,
                use_imu=use_imu,
                use_gaze=use_gaze,
            )
            out = sel(
                ea_logits=ea_b,
                rel_feats=rel_b,
                imu_slow=islow,
                imu_fast=ifast,
                has_imu=himu,
                rel_seq=rseq_b,
            )
            return out["logits"]

        best_score = (-1.0, -1e9)
        best_state = {k: v.detach().clone() for k, v in sel.state_dict().items()}
        bad = 0
        n_tr = tr_t.numel()

        for _ in range(int(epochs)):
            sel.train()
            perm = tr_t[torch.randperm(n_tr, generator=gen, device=device)]
            for s0 in range(0, n_tr, batch_size):
                b = perm[s0 : s0 + batch_size]
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.float16, enabled=amp_on):
                    lg = _forward_batch(b).float()
                    loss = F.cross_entropy(lg, y_dev[b])
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()

            sel.eval()
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16, enabled=amp_on):
                va_lg = torch.cat(
                    [_forward_batch(va_t[s0 : s0 + 512]).float() for s0 in range(0, va_t.numel(), 512)], dim=0
                )
                va_acc = float((va_lg.argmax(dim=1) == y_dev[va_t]).float().mean().item())
                va_ce = float(F.cross_entropy(va_lg, y_dev[va_t]).item())
            sc = (round(va_acc, 5), -va_ce)
            if sc > best_score:
                best_score = sc
                best_state = {k: v.detach().clone() for k, v in sel.state_dict().items()}
                bad = 0
            else:
                bad += 1
                if bad >= int(patience):
                    break

        sel.load_state_dict(best_state)
        sel.eval()
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16, enabled=amp_on):
            te_lg = (
                torch.cat([_forward_batch(te_t[s0 : s0 + 512]).float() for s0 in range(0, te_t.numel(), 512)], dim=0)
                .cpu()
                .numpy()
                .astype(np.float32)
            )
        cpu_st = {k: v.detach().cpu() for k, v in best_state.items()}

    if use_cuda and cuda_stream is not None:
        cuda_stream.synchronize()
    return te_lg, cpu_st


def prepare_2spk_real_az_trial(base_td: dict[str, Any], mod: str) -> tuple[dict[str, Any], list[float]]:
    """Slice 4-speaker trial to `[target, comp_0]` at their REAL MAESTRO azimuths so Gaze/IMU align."""
    use_eeg, use_imu, use_gaze = _mod_flags(mod)
    td = copy.deepcopy(base_td)
    tgt = int(td.get("target_idx", 0))
    comp = next(i for i in range(td["aud_16khz"].shape[0]) if i != tgt)
    order = sorted([tgt, comp])
    td["aud_16khz"] = np.asarray(td["aud_16khz"][order], dtype=np.float32)
    td["target_idx"] = order.index(tgt)
    azs = [float(MAESTRO_SPEAKER_AZIMUTH_DEG[i]) for i in order]
    if not use_eeg:
        td["eeg_500hz"] = np.zeros_like(td["eeg_500hz"])
    if not use_imu:
        td["imu_acc"] = np.zeros_like(td["imu_acc"])
        td["imu_gyro"] = np.zeros_like(td["imu_gyro"])
    if not use_gaze:
        td["gaze_valid"] = np.zeros_like(td["gaze_valid"], dtype=bool)
    return td, azs


def run_offline_6mod_matrix(
    *,
    ea_by_regime: dict[str, np.ndarray],
    dd_eval_mask: np.ndarray,
    rel_np: np.ndarray,
    rel_seq_np: np.ndarray | None,
    imu_slow_np: np.ndarray,
    imu_fast_np: np.ndarray,
    has_imu_np: np.ndarray,
    y_all: np.ndarray,
    subjects: np.ndarray,
    trial_ids: np.ndarray,
    contents: np.ndarray,
    manifest: dict[str, Any],
    ckpt_root: Path | None = None,
    resume: bool = False,
    epochs: int = 25,
    patience: int = 6,
    streams_per_gpu: int = 1,
    devices: list[str] | None = None,
    t0: float | None = None,
) -> dict[str, Any]:
    """Run 6 modalities x 3 regimes offline in FP16 VRAM with per-unit atomic checkpointing."""
    if not devices:
        devices = [f"cuda:{i}" for i in range(torch.cuda.device_count())] if torch.cuda.is_available() else ["cpu"]

    banks: dict[str, dict[str, torch.Tensor]] = {}
    slots: list[tuple[str, Any]] = []
    for d in devices:
        dev = torch.device(d)
        dt = torch.float16 if dev.type == "cuda" else torch.float32
        banks[d] = {
            "rel": torch.from_numpy(rel_np).to(dev, dtype=dt),
            "rel_seq": torch.from_numpy(rel_seq_np).to(dev, dtype=dt) if rel_seq_np is not None else None,  # type: ignore[dict-item]
            "imu_slow": torch.from_numpy(imu_slow_np).to(dev, dtype=dt),
            "imu_fast": torch.from_numpy(imu_fast_np).to(dev, dtype=dt),
            "has_imu": torch.from_numpy(has_imu_np).to(dev),
            "y": torch.from_numpy(y_all).to(dev, dtype=torch.long),
            **{f"ea_{r}": torch.from_numpy(arr).to(dev, dtype=dt) for r, arr in ea_by_regime.items()},
        }
        if dev.type == "cuda":
            for _ in range(max(1, int(streams_per_gpu))):
                slots.append((d, torch.cuda.Stream(device=dev)))
        else:
            slots.append((d, None))

    uniq_subjs = sorted(int(s) for s in np.unique(subjects))
    n_subj = len(uniq_subjs)
    f0 = manifest["folds"][0]
    tr_c = np.isin(np.arange(len(y_all)), np.asarray(f0["train_gidx"], dtype=np.int64))
    va_c = np.isin(np.arange(len(y_all)), np.asarray(f0["inner_val_gidx"], dtype=np.int64))
    te_c = np.isin(np.arange(len(y_all)), np.asarray(f0["outer_test_gidx"], dtype=np.int64))

    offline_table: dict[str, Any] = {}
    selector_ckpts: dict[tuple[str, str, int], dict[str, torch.Tensor]] = {}

    for regime in ("LOTO", "LOSO", "DD-LOSO"):
        offline_table[regime] = {}
        for mod in MODALITIES:
            t_cell = time.perf_counter()
            use_eeg, use_imu, use_gaze = _mod_flags(mod)
            cell_dir = (ckpt_root / regime / mod) if ckpt_root is not None else None
            oof_p = (cell_dir / "oof_logits.npz") if cell_dir is not None else None
            sum_p = (cell_dir / "summary.json") if cell_dir is not None else None

            if resume and sum_p is not None and sum_p.exists() and oof_p is not None and oof_p.exists():
                metrics = json.loads(sum_p.read_text(encoding="utf-8"))
                offline_table[regime][mod] = metrics
                for pt in sorted(cell_dir.glob("unit_*.pt")):  # type: ignore[union-attr]
                    uid = int(pt.stem.replace("unit_", ""))
                    selector_ckpts[(regime, mod, uid)] = torch.load(str(pt), map_location="cpu", weights_only=True)
                if t0 is not None:
                    print(f"[+{time.perf_counter() - t0:6.1f}s] [RESUME {regime}/{mod}] loaded from disk", flush=True)
                continue

            oof_lg = np.zeros((len(y_all), 4), dtype=np.float32)

            if regime == "LOTO":
                n_units = len(manifest["folds"])
                unit_ids = list(range(n_units))
            else:
                n_units = n_subj
                unit_ids = list(uniq_subjs)

            unit_states: list[dict[str, torch.Tensor] | None] = [None] * n_units

            def _unit_job(ui: int, dev_s: str, st_obj: Any) -> None:
                uid = unit_ids[ui]
                pt_p = (cell_dir / f"unit_{uid}.pt") if cell_dir is not None else None
                lg_p = (cell_dir / f"unit_{uid}_logits.npz") if cell_dir is not None else None
                if regime == "LOTO":
                    f_obj = manifest["folds"][uid]
                    tr_i = np.asarray(f_obj["train_gidx"], dtype=np.int64)
                    va_i = np.asarray(f_obj["inner_val_gidx"], dtype=np.int64)
                    te_i = np.asarray(f_obj["outer_test_gidx"], dtype=np.int64)
                    ea_key, s_seed = "ea_LOTO", 42 + uid
                elif regime == "LOSO":
                    n_val_s = 2 if n_subj >= 6 else 1
                    val_s = {uniq_subjs[(ui + 1 + k) % n_subj] for k in range(n_val_s)}
                    te_i = np.where(subjects == uid)[0]
                    va_i = np.where(np.isin(subjects, list(val_s)))[0]
                    tr_i = np.where((subjects != uid) & (~np.isin(subjects, list(val_s))))[0]
                    s80.verify_disjoint_indices(tr_i, va_i, te_i, subjects, contents, require_content_disjoint=False)
                    ea_key, s_seed = "ea_LOSO", 142 + uid
                else:
                    te_i = np.where((subjects == uid) & te_c)[0]
                    va_i = np.where((subjects != uid) & va_c)[0]
                    tr_i = np.where((subjects != uid) & tr_c)[0]
                    s80.verify_disjoint_indices(tr_i, va_i, te_i, subjects, contents, require_content_disjoint=True)
                    ea_key, s_seed = "ea_DD", 242 + uid

                if resume and pt_p is not None and pt_p.exists() and lg_p is not None and lg_p.exists():
                    st = torch.load(str(pt_p), map_location="cpu", weights_only=True)
                    lg = np.load(str(lg_p), allow_pickle=False)["logits"].astype(np.float32)
                else:
                    bk = banks[dev_s]
                    lg, st = _train_selector_vram(
                        ea_dev=bk[ea_key], rel_dev=bk["rel"], rel_seq_dev=bk["rel_seq"],
                        imu_slow_dev=bk["imu_slow"], imu_fast_dev=bk["imu_fast"],
                        has_imu_dev=bk["has_imu"], y_dev=bk["y"],
                        tr_idx=tr_i, va_idx=va_i, te_idx=te_i,
                        use_eeg=use_eeg, use_imu=use_imu, use_gaze=use_gaze,
                        cuda_stream=st_obj, epochs=epochs, patience=patience, seed=s_seed,
                    )
                    if pt_p is not None and lg_p is not None:
                        _atomic_torch_save(st, pt_p)
                        _atomic_npz_save(lg_p, logits=lg)

                oof_lg[te_i] = lg
                unit_states[ui] = st

            _run_jobs_dynamic(n_units, slots, _unit_job)
            for ui, st in enumerate(unit_states):
                if st is not None:
                    selector_ckpts[(regime, mod, unit_ids[ui])] = st

            mask = dd_eval_mask if regime == "DD-LOSO" else None
            metrics = s80.compute_4way_and_2way_metrics(oof_lg, y_all, subjects, trial_ids, mask=mask)
            metrics["elapsed_sec"] = round(time.perf_counter() - t_cell, 2)
            offline_table[regime][mod] = metrics
            if oof_p is not None and sum_p is not None:
                _atomic_npz_save(oof_p, logits=oof_lg)
                _atomic_write_text(sum_p, json.dumps(metrics, indent=2))
            if t0 is not None:
                print(
                    f"[+{time.perf_counter() - t0:6.1f}s] [{regime:7s} / {mod:12s}] "
                    f"4w={metrics['acc_4way_10s']:.3f}/{metrics['acc_4way_30s']:.3f} | "
                    f"2w={metrics['acc_2way_10s']:.3f}/{metrics['acc_2way_30s']:.3f} ({metrics['elapsed_sec']:.1f}s)",
                    flush=True,
                )

    return {"offline": offline_table, "selector_ckpts": selector_ckpts}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Resumable 6-Modality x 3-Regime Causal Real-Time Benchmark.")
    ap.add_argument("--synthetic-smoke", action="store_true")
    ap.add_argument("--resume", action="store_true", help="Resume from saved DD-LOSO, selector, SepFormer & RT caches")
    ap.add_argument("--offline-only", action="store_true", help="Run Stages A-C only (no SepFormer/RT)")
    ap.add_argument("--realtime-only", action="store_true", help="Run Stages D-F using saved Stage B-C checkpoints")
    ap.add_argument("--b2-packed-npz", type=Path, default=None)
    ap.add_argument("--gaze-cache-npz", type=Path, default=None)
    ap.add_argument("--imu-seq-npz", type=Path, default=None)
    ap.add_argument("--pure-couple-logits-npz", type=Path, default=None)
    ap.add_argument("--meta-npz", type=Path, default=None)
    ap.add_argument("--oof-npz", type=Path, default=None)
    ap.add_argument("--split-manifest", type=Path, default=None)
    ap.add_argument("--h1b-dir", type=Path, default=None)
    ap.add_argument("--loso-dir", type=Path, default=Path("/kaggle/working/loso_truth_study"))
    ap.add_argument("--hf-root", type=Path, default=Path("/kaggle/working/hf_maestro_raw_cache"))
    ap.add_argument("--sep-dir", type=Path, default=Path("/kaggle/working/sb_2spk"))
    ap.add_argument("--n-rt-trials", type=int, default=10)
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--streams-per-gpu", type=int, default=1)
    ap.add_argument("--out-dir", type=Path, default=Path("/kaggle/working/full_6mod_benchmark"))
    args = ap.parse_args(argv)

    if args.synthetic_smoke:
        rng = np.random.default_rng(1)
        n_w = 80
        ea = rng.standard_normal((n_w, 4)).astype(np.float32)
        rel = rng.standard_normal((n_w, 4, 14)).astype(np.float32)
        rel_seq = rng.standard_normal((n_w, 4, 9, 160)).astype(np.float32)
        islow = rng.standard_normal((n_w, 640, 8)).astype(np.float32)
        ifast = rng.standard_normal((n_w, 640, 10)).astype(np.float32)
        himu = np.ones(n_w, dtype=bool)
        y = rng.integers(0, 4, size=n_w, dtype=np.int64)
        subjs = np.repeat(np.array([1, 2, 3, 4]), 20)
        tids = np.repeat(np.arange(16), 5)
        conts = np.tile(np.repeat(np.arange(4), 5), 4)
        f0 = {
            "fold": 0,
            "train_gidx": np.where(np.isin(conts, [0, 1]))[0].tolist(),
            "inner_val_gidx": np.where(conts == 2)[0].tolist(),
            "outer_test_gidx": np.where(conts == 3)[0].tolist(),
        }
        out = run_offline_6mod_matrix(
            ea_by_regime={"LOTO": ea, "LOSO": ea, "DD": ea},
            dd_eval_mask=(conts == 3),
            rel_np=rel, rel_seq_np=rel_seq,
            imu_slow_np=islow, imu_fast_np=ifast, has_imu_np=himu,
            y_all=y, subjects=subjs, trial_ids=tids, contents=conts,
            manifest={"folds": [f0]}, ckpt_root=(args.out_dir / "selectors"),
            resume=args.resume, epochs=2, devices=["cpu"],
        )
        _atomic_write_text(args.out_dir / "full_6mod_summary.json", json.dumps(out["offline"], indent=2))
        print(json.dumps(out["offline"], indent=2))
        return 0

    t_all0 = time.perf_counter()

    def _ts(msg: str) -> None:
        print(f"[+{time.perf_counter() - t_all0:6.1f}s] {msg}", flush=True)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    devs = [f"cuda:{i}" for i in range(torch.cuda.device_count())] if torch.cuda.is_available() else ["cpu"]
    if torch.cuda.is_available():
        torch.backends.cudnn.benchmark = True

    dd_dir = args.out_dir / "dd_loso"
    sel_root = args.out_dir / "selectors"
    off_table: dict[str, Any] = {}
    sel_ckpts: dict[tuple[str, str, int], dict[str, torch.Tensor]] = {}
    loso_states: dict[int, dict[str, torch.Tensor]] = {}
    dd_states: dict[int, dict[str, torch.Tensor]] = {}

    if not args.realtime_only:
        if not (args.b2_packed_npz and args.gaze_cache_npz and args.imu_seq_npz and args.oof_npz and args.meta_npz and args.split_manifest):
            raise SystemExit("Missing required dataset arguments for offline stages.")

        _ts("Stage A: Loading NPZ caches in parallel...")
        with ThreadPoolExecutor(max_workers=5) as io_pool:
            zb = io_pool.submit(lambda: np.load(str(args.b2_packed_npz), allow_pickle=False)).result()
            zg = io_pool.submit(lambda: np.load(str(args.gaze_cache_npz), allow_pickle=False)).result()
            zi = io_pool.submit(lambda: np.load(str(args.imu_seq_npz), allow_pickle=False)).result()
            zo = io_pool.submit(lambda: np.load(str(args.oof_npz), allow_pickle=True)).result()
            zm = io_pool.submit(lambda: np.load(str(args.meta_npz), allow_pickle=False)).result()

        eeg_np = zb["eeg"].astype(np.float32)
        aud_np = zb["audio"].astype(np.float32)
        seq_causal = zg["seq_causal"].astype(np.float32)
        imu_slow = zi["slow" if "slow" in zi.files else "slow_w"].astype(np.float32)
        imu_fast = zi["fast" if "fast" in zi.files else "fast_w"].astype(np.float32)
        has_imu = zi["has_imu"].astype(bool)
        y_all = np.asarray(zo["y_all"], dtype=np.int64)
        subjects = np.asarray(zo["subjects"], dtype=np.int64)
        trial_ids = np.asarray(zo["trial_ids"], dtype=np.int64)
        contents = np.asarray(zm["content_id"], dtype=np.int64)
        manifest = json.loads(args.split_manifest.read_text(encoding="utf-8"))
        _ts("Stage A: Computing causal candidate-relative features (14 scalar, 9 seq)...")

        g_unit, g_val = extract_headset_gaze_unit_vectors(seq_causal)
        cand_dirs = azimuth_deg_to_head_unit_vec(np.array(MAESTRO_SPEAKER_AZIMUTH_DEG, dtype=np.float32))
        n_win = len(y_all)
        c_dirs_b = np.broadcast_to(cand_dirs[None, :, :], (n_win, 4, 3)).copy()
        doa_c = np.ones((n_win, 4), dtype=np.float32)
        imu_gyro = np.deg2rad(imu_fast[:, :, [_F_IDX["gx_corr_s"], _F_IDX["gy_corr_s"], _F_IDX["gz_corr_s"]]] * float(GYRO_SCALE_DPS)).astype(np.float32)
        imu_acc = (imu_fast[:, :, [_F_IDX["acc_dyn_x_s"], _F_IDX["acc_dyn_y_s"], _F_IDX["acc_dyn_z_s"]]] * float(ACC_SCALE_MPS2)).astype(np.float32)
        imu_val = (imu_slow[:, :, _S_IDX["sample_valid"]] > 0.5).astype(np.float32)
        imu_val[~has_imu] = 0.0

        rel_np = compute_candidate_relative_features(
            torch.from_numpy(g_unit), torch.from_numpy(g_val.astype(np.float32)),
            torch.from_numpy(c_dirs_b), torch.from_numpy(doa_c),
            imu_gyro_head=torch.from_numpy(imu_gyro), imu_acc_head=torch.from_numpy(imu_acc), imu_valid=torch.from_numpy(imu_val),
            fs=64.0,
        ).numpy().astype(np.float32)

        lp, rp = seq_causal[:, :, _G_IDX["L_pupil"]], seq_causal[:, :, _G_IDX["R_pupil"]]
        lpv, rpv = seq_causal[:, :, _G_IDX["L_pupil_valid"]] > 0.5, seq_causal[:, :, _G_IDX["R_pupil_valid"]] > 0.5
        p_valid = (lpv | rpv).astype(np.float32)
        p_mean = np.where(lpv & rpv, 0.5 * (lp + rp), np.where(lpv, lp, np.where(rpv, rp, 0.0))).astype(np.float32)
        rel_seq_np = np.concatenate(
            [
                compute_candidate_relative_sequence(
                    torch.from_numpy(g_unit[s0 : s0 + 2000]),
                    torch.from_numpy(g_val[s0 : s0 + 2000].astype(np.float32)),
                    torch.from_numpy(c_dirs_b[s0 : s0 + 2000]),
                    torch.from_numpy(doa_c[s0 : s0 + 2000]),
                    imu_gyro_head=torch.from_numpy(imu_gyro[s0 : s0 + 2000]),
                    imu_acc_head=torch.from_numpy(imu_acc[s0 : s0 + 2000]),
                    imu_valid=torch.from_numpy(imu_val[s0 : s0 + 2000]),
                    pupil_mean=torch.from_numpy(p_mean[s0 : s0 + 2000]),
                    pupil_valid=torch.from_numpy(p_valid[s0 : s0 + 2000]),
                    include_gaze_speed=True, fs=64.0, stride=4,
                ).numpy()
                for s0 in range(0, n_win, 2000)
            ],
            axis=0,
        ).astype(np.float32)
        _ts(f"Stage A complete: rel={rel_np.shape}, rel_seq={rel_seq_np.shape}.")

        # Stage B: Load LOTO/LOSO + train/resume DD-LOSO RefCAADModel
        zp = np.load(str(args.pure_couple_logits_npz), allow_pickle=False)
        loto_ea = zp["couple_logits" if "couple_logits" in zp.files else "pure_couple_logits"].astype(np.float32)

        loso_npz = args.loso_dir / "loso_pure_couple_logits.npz"
        loso_ckpt_dir = args.loso_dir / "loso_ckpts"
        if loso_npz.exists() and loso_ckpt_dir.exists():
            loso_ea = np.load(str(loso_npz), allow_pickle=False)["couple_logits"].astype(np.float32)
            loso_states = {
                int(p.stem.replace("loso_S", "")): torch.load(str(p), map_location="cpu", weights_only=True)
                for p in sorted(loso_ckpt_dir.glob("loso_S*.pt"))
            }
            _ts(f"Stage B: Reused {len(loso_states)} LOSO RefCAAD checkpoints from {args.loso_dir}.")
        else:
            rep_l = s80.run_loso_study(
                eeg_np=eeg_np, aud_np=aud_np, y_all=y_all, subjects=subjects, trial_ids=trial_ids,
                contents=contents, loto_logits=loto_ea, manifest=manifest, epochs=30, patience=8, batch_size=128,
            )
            loso_ea = rep_l["_loso_logits"]
            loso_states = rep_l["_loso_states"]

        f0 = manifest["folds"][0]
        tr_c = np.isin(np.arange(n_win), np.asarray(f0["train_gidx"], dtype=np.int64))
        va_c = np.isin(np.arange(n_win), np.asarray(f0["inner_val_gidx"], dtype=np.int64))
        te_c = np.isin(np.arange(n_win), np.asarray(f0["outer_test_gidx"], dtype=np.int64))
        uniq_subjs = sorted(int(s) for s in np.unique(subjects))

        dd_logits_p = dd_dir / "dd_logits.npz"
        if args.resume and dd_logits_p.exists() and len(list(dd_dir.glob("dd_S*.pt"))) == len(uniq_subjs):
            dd_ea = np.load(str(dd_logits_p), allow_pickle=False)["couple_logits"].astype(np.float32)
            dd_states = {
                int(p.stem.replace("dd_S", "")): torch.load(str(p), map_location="cpu", weights_only=True)
                for p in sorted(dd_dir.glob("dd_S*.pt"))
            }
            _ts(f"Stage B: Resumed {len(dd_states)} DD-LOSO RefCAAD checkpoints from {dd_dir}.")
        else:
            aud_bkmt = np.ascontiguousarray(np.transpose(aud_np, (0, 1, 3, 2)))
            vram_dd = {
                d: (
                    torch.from_numpy(eeg_np).to(torch.device(d), dtype=torch.float16),
                    torch.from_numpy(aud_bkmt).to(torch.device(d), dtype=torch.float16),
                    torch.from_numpy(y_all).to(torch.device(d), dtype=torch.long),
                )
                for d in devs
            }
            dd_slots = [(d, torch.cuda.Stream(device=torch.device(d))) for d in devs for _ in range(max(1, args.streams_per_gpu))]
            dd_ea = np.zeros((n_win, 4), dtype=np.float32)
            dd_states_arr: list[dict[str, torch.Tensor] | None] = [None] * len(uniq_subjs)

            def _dd_ref_job(si: int, dev_s: str, st_obj: Any) -> None:
                s_te = uniq_subjs[si]
                ckpt_p = dd_dir / f"dd_S{s_te:02d}.pt"
                lg_p = dd_dir / f"dd_S{s_te:02d}_logits.npz"
                te_i = np.where((subjects == s_te) & te_c)[0]
                if args.resume and ckpt_p.exists() and lg_p.exists():
                    st = torch.load(str(ckpt_p), map_location="cpu", weights_only=True)
                    lg = np.load(str(lg_p), allow_pickle=False)["logits"].astype(np.float32)
                else:
                    va_i = np.where((subjects != s_te) & va_c)[0]
                    tr_i = np.where((subjects != s_te) & tr_c)[0]
                    ed, ad, yd = vram_dd[dev_s]
                    lg, st = s80._train_pure_coupling_vram(
                        eeg_dev=ed, aud_bkmt_dev=ad, y_dev=yd, tr_idx=tr_i, va_idx=va_i, te_idx=te_i,
                        cuda_stream=st_obj, epochs=30, patience=8, batch_size=128, seed=700 + s_te,
                    )
                    _atomic_torch_save(st, ckpt_p)
                    _atomic_npz_save(lg_p, logits=lg)
                dd_ea[te_i] = lg
                dd_states_arr[si] = st

            _run_jobs_dynamic(len(uniq_subjs), dd_slots, _dd_ref_job)
            dd_states = {uniq_subjs[i]: dd_states_arr[i] for i in range(len(uniq_subjs)) if dd_states_arr[i] is not None}
            _atomic_npz_save(dd_logits_p, couple_logits=dd_ea, te_mask=te_c)
            del vram_dd
            _ts(f"Stage B complete: DD-LOSO RefCAADModel saved ({len(dd_states)} subjects).")

        # Stage C: 18-cell FP16 selector matrix
        _ts("Stage C: Training 18-cell (6 modalities x 3 regimes) selector matrix in FP16 AMP...")
        off_res = run_offline_6mod_matrix(
            ea_by_regime={"LOTO": loto_ea, "LOSO": loso_ea, "DD": dd_ea},
            dd_eval_mask=te_c,
            rel_np=rel_np, rel_seq_np=rel_seq_np,
            imu_slow_np=imu_slow, imu_fast_np=imu_fast, has_imu_np=has_imu,
            y_all=y_all, subjects=subjects, trial_ids=trial_ids, contents=contents,
            manifest=manifest, ckpt_root=sel_root, resume=args.resume,
            epochs=args.epochs, streams_per_gpu=args.streams_per_gpu, devices=devs, t0=t_all0,
        )
        off_table = off_res["offline"]
        sel_ckpts = off_res["selector_ckpts"]
        _atomic_write_text(args.out_dir / "offline_6mod_summary.json", json.dumps(off_table, indent=2))
        _ts("Stage C complete: saved offline_6mod_summary.json + all selector checkpoints.")
    else:
        # --realtime-only: load saved Stage B & C checkpoints from disk
        off_p = args.out_dir / "offline_6mod_summary.json"
        if off_p.exists():
            off_table = json.loads(off_p.read_text(encoding="utf-8"))
        loso_states = {
            int(p.stem.replace("loso_S", "")): torch.load(str(p), map_location="cpu", weights_only=True)
            for p in sorted((args.loso_dir / "loso_ckpts").glob("loso_S*.pt"))
        }
        dd_states = {
            int(p.stem.replace("dd_S", "")): torch.load(str(p), map_location="cpu", weights_only=True)
            for p in sorted(dd_dir.glob("dd_S*.pt"))
        }
        for reg in ("LOTO", "LOSO", "DD-LOSO"):
            for mod in MODALITIES:
                for pt in sorted((sel_root / reg / mod).glob("unit_*.pt")):
                    sel_ckpts[(reg, mod, int(pt.stem.replace("unit_", "")))] = torch.load(
                        str(pt), map_location="cpu", weights_only=True
                    )
        _ts(f"Loaded saved checkpoints for --realtime-only ({len(sel_ckpts)} selectors).")

    # Stage D & E: Real-time 2-speaker SepFormer pre-separation + E2E replay
    rt_table: dict[str, Any] = {}
    if not args.offline_only:
        if args.h1b_dir is None or not args.h1b_dir.exists():
            raise SystemExit(f"Fail-closed: --h1b-dir is missing ({args.h1b_dir}).")

        from huggingface_hub import snapshot_download

        _ts("Stage D: Fetching/loading real MAESTRO trials & pre-separating with SepFormer...")
        cand_trials = s68.select_stratified_outer_trials(
            oof_npz=args.oof_npz, split_manifest=args.split_manifest, n_trials=int(args.n_rt_trials) + 4, seed=42
        )
        patterns = [
            p
            for tr in cand_trials
            for p in (
                f"data/eeg/subject={tr['subject_str']}/trial={tr['trial_str']}.parquet",
                f"data/gaze/subject={tr['subject_str']}/trial={tr['trial_str']}.parquet",
                f"data/imu/subject={tr['subject_str']}/trial={tr['trial_str']}.parquet",
                f"media/timing/subject={tr['subject_str']}/trial={tr['trial_str']}.json",
                f"media/audio/{tr['trial_str']}/*.flac",
            )
        ]
        n_cpu = max(4, os.cpu_count() or 4)
        hf_root = Path(
            snapshot_download(
                repo_id="aspire-osu/maestro-eeg-dataset",
                repo_type="dataset",
                allow_patterns=patterns,
                local_dir=str(args.hf_root),
                max_workers=min(32, n_cpu * 4),
                token=os.environ.get("HF_TOKEN") or None,
            )
        )
        picked_tds: list[tuple[dict[str, Any], dict[str, Any]]] = []
        for tr in cand_trials:
            if len(picked_tds) >= int(args.n_rt_trials):
                break
            try:
                td = s68._extract_raw_trial_from_hf(
                    hf_root=hf_root, subj_str=tr["subject_str"], trial_str=tr["trial_str"],
                    target_idx=int(tr["target_idx"]), duration_sec=30.0,
                )
                picked_tds.append((tr, td))
            except FileNotFoundError:
                continue
        n_rt = len(picked_tds)

        sep_cfg = CausalNeuralSeparatorConfig(n_sources=2, input_sr_hz=16000, model_sr_hz=8000, context_sec=1.6, step_sec=0.25)
        sep_cache_dir = args.out_dir / "sepformer_cache"
        rec_steps: list[tuple[np.ndarray, ...]] = [()] * n_rt
        sep_lat_ms: list[float] = [0.0] * n_rt

        # Check which trials still need SepFormer GPU inference
        need_sep_idx = [
            ti for ti, (tr, _) in enumerate(picked_tds)
            if not (args.resume and (sep_cache_dir / f"{tr['subject_str']}_{tr['trial_str']}.npz").exists())
        ]
        for ti, (tr, _) in enumerate(picked_tds):
            cp = sep_cache_dir / f"{tr['subject_str']}_{tr['trial_str']}.npz"
            if args.resume and cp.exists():
                z = np.load(str(cp), allow_pickle=False)
                arr_s = z["steps"]
                rec_steps[ti] = tuple(arr_s[k] for k in range(arr_s.shape[0]))
                sep_lat_ms[ti] = float(z["sep_p50_ms"])

        if need_sep_idx:
            gpu_seps = [
                (d, make_speechbrain_sepformer_fn(model_id="speechbrain/sepformer-libri2mix", savedir=str(args.sep_dir), device=d))
                for d in devs
            ]

            def _presep_job(qi: int, d_s: str, _: Any) -> None:
                ti = need_sep_idx[qi]
                s_fn = dict(gpu_seps)[d_s]
                tr, b_td = picked_tds[ti]
                td_2, azs = prepare_2spk_real_az_trial(b_td, "eeg")
                rec = s80._RecordSepFn(s_fn)
                arr = VirtualHeadsetArray(2, VirtualArrayConfig(sample_rate_hz=16000))
                sep_obj = CausalOverlapNeuralSeparator(rec, sep_cfg)
                aud = np.asarray(td_2["aud_16khz"], dtype=np.float64)
                aud = aud / np.sqrt(np.mean(aud ** 2, axis=1, keepdims=True) + 1e-12) * 0.08
                for s0 in range(0, aud.shape[1] - 320 + 1, 320):
                    mic = arr.mix_chunk(aud[:, s0 : s0 + 320], azs)
                    sep_obj.process_frame(0.5 * (mic[0] + mic[1]))
                rec_steps[ti] = tuple(rec.steps)
                sep_lat_ms[ti] = float(np.percentile(sep_obj.step_ms_log, 50)) if sep_obj.step_ms_log else 0.0
                _atomic_npz_save(
                    sep_cache_dir / f"{tr['subject_str']}_{tr['trial_str']}.npz",
                    steps=np.stack(rec.steps, axis=0),
                    sep_p50_ms=np.array(sep_lat_ms[ti], dtype=np.float32),
                )

            _run_jobs_dynamic(len(need_sep_idx), [(d, None) for d in devs], _presep_job)
            del gpu_seps
        _ts(f"Stage D complete: {n_rt} SepFormer caches ready.")

        # Preload LOTO H1b models (fail-closed)
        loto_h1b: dict[int, torch.nn.Module] = {}
        for f in sorted({int(tr["fold"]) for tr, _ in picked_tds}):
            ckpt_f = args.h1b_dir / f"fold_{f:02d}.pt"
            if not ckpt_f.exists():
                ckpt_f = args.h1b_dir / f"fold_{f}.pt"
            if not ckpt_f.exists():
                raise SystemExit(f"Fail-closed: missing LOTO H1b checkpoint {ckpt_f}")
            ref_m = s64.build_h1b_model(n_eeg_ch=6, n_segments=5, audio_n_bands=8)
            s64.load_h1b_state(ref_m, ckpt_f, torch.device("cpu"))
            ref_m.eval()
            loto_h1b[f] = ref_m

        _ts(f"Stage E: Running {len(MODALITIES) * 3 * n_rt} real-time replays (RefCAAD on GPU, selector on CPU as deployed)...")
        jobs = [(reg, mod, ti) for reg in ("LOTO", "LOSO", "DD-LOSO") for mod in MODALITIES for ti in range(n_rt)]
        job_res: list[dict[str, Any]] = [{}] * len(jobs)
        replay_slots = [(devs[w % len(devs)], None) for w in range(min(len(jobs), max(len(devs) * 2, n_cpu)))]

        def _rt_replay(jid: int, dev_s: str, _: Any) -> None:
            reg, mod, ti = jobs[jid]
            tr, b_td = picked_tds[ti]
            s_num = int(tr["subject_num"])
            fold = int(tr["fold"])
            rt_dir = args.out_dir / "rt" / reg / mod / f"{tr['subject_str']}_{tr['trial_str']}"
            rt_sum_p = rt_dir / "rt_result.json"

            if args.resume and rt_sum_p.exists():
                job_res[jid] = json.loads(rt_sum_p.read_text(encoding="utf-8"))
                return

            if reg == "LOTO":
                ref_m = copy.deepcopy(loto_h1b[fold])
                sel_sd = sel_ckpts[(reg, mod, fold)]
            elif reg == "LOSO":
                ref_m = s64.build_h1b_model(n_eeg_ch=6, n_segments=5, audio_n_bands=8)
                ref_m.load_state_dict(loso_states[s_num])
                sel_sd = sel_ckpts[(reg, mod, s_num)]
            else:
                ref_m = s64.build_h1b_model(n_eeg_ch=6, n_segments=5, audio_n_bands=8)
                ref_m.load_state_dict(dd_states[s_num])
                sel_sd = sel_ckpts[(reg, mod, s_num)]
            ref_m.eval()
            sel_m = build_selector_from_state_dict(sel_sd)

            td_2, azs = prepare_2spk_real_az_trial(b_td, mod)
            res = s71.run_realtime_neural_aad_e2e(
                ref_model=ref_m,
                selector=sel_m,
                separator=CausalOverlapNeuralSeparator(s80._ReplaySepFn(rec_steps[ti]), sep_cfg),
                trial_data=td_2,
                out_dir=rt_dir,
                n_sources=2,
                azimuths_deg=azs,
                device=dev_s,
                save_wav=False,
                data_label=f"{reg}_{mod}",
            )
            audio_e2e_ms = 240.0 + sep_lat_ms[ti] + 20.0
            fb_delay = (float(res["first_boost_t_ms"]) - 10000.0) if res["first_boost_t_ms"] is not None else float("nan")
            row = {
                "reg": reg, "mod": mod,
                "hop_acc": float(res["hop_acc_vs_target"]),
                "seg_1s_db": float(res["seg_si_sdr_gain_active_db"]),
                "post_boost_db": float(res["si_sdr_gain_post_boost_db"]),
                "oracle_db": float(res["oracle_sep_gain_active_db"]),
                "audio_e2e_ms": audio_e2e_ms,
                "first_boost_delay_ms": fb_delay,
            }
            _atomic_write_text(rt_sum_p, json.dumps(row, indent=2))
            job_res[jid] = row

        _run_jobs_dynamic(len(jobs), replay_slots, _rt_replay)
        for reg in ("LOTO", "LOSO", "DD-LOSO"):
            rt_table[reg] = {}
            for mod in MODALITIES:
                sub = [r for r in job_res if r["reg"] == reg and r["mod"] == mod]
                pb = [r["post_boost_db"] for r in sub if np.isfinite(r["post_boost_db"])]
                fb = [r["first_boost_delay_ms"] for r in sub if np.isfinite(r["first_boost_delay_ms"])]
                rt_table[reg][mod] = {
                    "hop_acc": float(np.nanmean([r["hop_acc"] for r in sub])),
                    "seg_1s_db": float(np.nanmean([r["seg_1s_db"] for r in sub])),
                    "post_boost_db": float(np.mean(pb)) if pb else float("nan"),
                    "oracle_db": float(np.nanmean([r["oracle_db"] for r in sub])),
                    "audio_e2e_ms": float(np.mean([r["audio_e2e_ms"] for r in sub])),
                    "first_boost_delay_ms": float(np.mean(fb)) if fb else float("nan"),
                }

    out_payload = {
        "offline": off_table,
        "realtime_e2e": rt_table,
        "total_wall_sec": round(time.perf_counter() - t_all0, 2),
    }
    _atomic_write_text(args.out_dir / "full_6mod_summary.json", json.dumps(out_payload, indent=2))

    if off_table:
        print("\n================ OFFLINE 6-MODALITY x 3-REGIME BENCHMARK ================")
        for reg in ("LOTO", "LOSO", "DD-LOSO"):
            print(f"\n--- {reg} ---")
            for mod in MODALITIES:
                m = off_table[reg][mod]
                print(
                    f"  {mod:14s} | 4-way: 10s={m['acc_4way_10s']:.4f} 30s={m['acc_4way_30s']:.4f} | "
                    f"2-way: 10s={m['acc_2way_10s']:.4f} 30s={m['acc_2way_30s']:.4f}"
                )
    if rt_table:
        print("\n================ REAL-TIME 2-SPK SEPFORMER E2E (TRUE MAESTRO AZIMUTHS) ================")
        for reg in ("LOTO", "LOSO", "DD-LOSO"):
            print(f"\n--- {reg} ---")
            for mod in MODALITIES:
                m = rt_table[reg][mod]
                print(
                    f"  {mod:14s} | hop_acc={m['hop_acc']:.3f} | seg_1s={m['seg_1s_db']:+.2f} dB | "
                    f"post_boost={m['post_boost_db']:+.2f} dB | audio_e2e={m['audio_e2e_ms']:.1f} ms | "
                    f"boost_lock={m['first_boost_delay_ms']:.0f} ms"
                )
    _ts(f"All stages complete in {out_payload['total_wall_sec']:.1f}s.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
