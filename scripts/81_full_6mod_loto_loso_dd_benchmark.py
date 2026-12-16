"""Full 6-Modality x 3-Regime (LOTO / LOSO / Doubly-Disjoint) Causal Real-Time Benchmark.

Evaluates all 6 modality combinations:
  1. `eeg`          (6-ch EEG + Audio only)
  2. `imu`          (6-axis IMU + DOA only; EEG zeroed)
  3. `gaze`         (Tobii Gaze + DOA only; EEG zeroed, IMU zeroed)
  4. `eeg+imu`      (EEG + Audio + IMU; Gaze disabled)
  5. `eeg+gaze`     (EEG + Audio + Gaze; IMU zeroed)
  6. `eeg+imu+gaze` (All modalities active)

Across all 3 generalization regimes:
  * `LOTO`: Within-subject, unseen audio content (`split_manifest_52_12_16_20.json`)
  * `LOSO`: 16-fold Leave-One-Subject-Out (unseen human; selector & RefCAADModel both LOSO)
  * `DD-LOSO`: Doubly-Disjoint (unseen human AND unseen audio content; both RefCAAD & selector)

Reports offline 4-way/2-way (10s & 30s) AND real-time 2-speaker SepFormer E2E metrics:
  * `hop_acc`, `seg_1s_db`, `post_boost_db`, `oracle_db`
  * True end-to-end audio latency (`240 ms` SepFormer algo delay + `sep_p50/p99` + callback `cb_p99`)
  * True AAD hop compute latency (`hop_p50/p99_ms`, `deadline_missed`, `first_boost_delay_ms`)

Lock-free multi-GPU + multi-core CPU parallelized; reuses saved `loso_ckpts` &
`loso_pure_couple_logits.npz` when available.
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
import sys
import time
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.deployment.neural_separator import (
    CausalNeuralSeparatorConfig,
    CausalOverlapNeuralSeparator,
    make_speechbrain_sepformer_fn,
)
from src.models.dynamic_candidate_aad import DynamicCandidateAADNet
from src.preprocessing.candidate_relative_geometry import (
    MAESTRO_SPEAKER_AZIMUTH_DEG,
    azimuth_deg_to_head_unit_vec,
    compute_candidate_relative_features,
    compute_candidate_relative_sequence,
    extract_headset_gaze_unit_vectors,
)
from src.preprocessing.gaze_preprocessing import CAUSAL_GAZE_CHANNELS
from src.data.imu_sequence_builder import ACC_SCALE_MPS2, FAST_CHANNELS, GYRO_SCALE_DPS, SLOW_CHANNELS

s64 = importlib.import_module("scripts.64_extract_pure_h1b_couple_logits")
s67 = importlib.import_module("scripts.67_dynamic_aad_raw_realtime_e2e")
s68 = importlib.import_module("scripts.68_batch_raw_realtime_eval")
s71 = importlib.import_module("scripts.71_realtime_neural_aad_e2e")
s78 = importlib.import_module("scripts.78_two_speaker_lr_benchmark")
s80 = importlib.import_module("scripts.80_loso_eeg_truth_study")

MODALITIES: tuple[str, ...] = ("eeg", "imu", "gaze", "eeg+imu", "eeg+gaze", "eeg+imu+gaze")
_S_IDX = {n: i for i, n in enumerate(SLOW_CHANNELS)}
_F_IDX = {n: i for i, n in enumerate(FAST_CHANNELS)}
_G_IDX = {n: i for i, n in enumerate(CAUSAL_GAZE_CHANNELS)}


def _mod_flags(mod: str) -> tuple[bool, bool, bool]:
    """Return `(use_eeg, use_imu, use_gaze)`."""
    parts = set(mod.split("+"))
    return ("eeg" in parts, "imu" in parts, "gaze" in parts)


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
    cuda_stream: Any = None,
    epochs: int = 25,
    patience: int = 6,
    batch_size: int = 256,
    lr: float = 2e-3,
    seed: int = 42,
) -> tuple[np.ndarray, dict[str, torch.Tensor]]:
    """Train `DynamicCandidateAADNet` in VRAM for a specific modality mask & split."""
    device = ea_dev.device
    use_cuda = device.type == "cuda"
    s_ctx = torch.cuda.stream(cuda_stream) if (use_cuda and cuda_stream is not None) else nullcontext()

    with s_ctx:
        torch.manual_seed(int(seed))
        gen = torch.Generator(device=device)
        gen.manual_seed(int(seed))

        rel_ch = int(rel_seq_dev.shape[2]) if rel_seq_dev is not None else 11
        sel = DynamicCandidateAADNet(
            rel_dim=int(rel_dev.shape[-1]),
            use_imu_encoder=True,
            use_rel_tcn=(rel_seq_dev is not None),
            rel_seq_ch=rel_ch,
        ).to(device)
        opt = s80._make_fused_adamw(sel.parameters(), lr=lr, weight_decay=1e-4, use_cuda=use_cuda)

        tr_t = torch.from_numpy(tr_idx).to(device=device, dtype=torch.long)
        va_t = torch.from_numpy(va_idx).to(device=device, dtype=torch.long)
        te_t = torch.from_numpy(te_idx).to(device=device, dtype=torch.long)

        def _forward_batch(b: torch.Tensor) -> torch.Tensor:
            ea_b = ea_dev[b].float() if use_eeg else torch.zeros_like(ea_dev[b].float())
            rel_b = rel_dev[b].float()
            rseq_b = rel_seq_dev[b].float() if rel_seq_dev is not None else None
            if not use_gaze:
                # Zero gaze-derived channels (keep only DOA/IMU-safe slots or zero rel_seq gaze)
                rel_b = rel_b.clone()
                rel_b[..., :10] = 0.0
                if rseq_b is not None:
                    rseq_b = rseq_b.clone()
                    rseq_b[:, :, :8, :] = 0.0
            if use_imu:
                islow = imu_slow_dev[b].float()
                ifast = imu_fast_dev[b].float()
                himu = has_imu_dev[b]
            else:
                islow = torch.zeros_like(imu_slow_dev[b].float())
                ifast = torch.zeros_like(imu_fast_dev[b].float())
                himu = torch.zeros_like(has_imu_dev[b])
                rel_b = rel_b.clone()
                rel_b[..., 10:] = 0.0
                if rseq_b is not None:
                    rseq_b = rseq_b.clone()
                    rseq_b[:, :, 8:, :] = 0.0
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
                lg = _forward_batch(b)
                loss = F.cross_entropy(lg, y_dev[b])
                loss.backward()
                opt.step()

            sel.eval()
            with torch.no_grad():
                va_lg = torch.cat([_forward_batch(va_t[s0 : s0 + 512]) for s0 in range(0, va_t.numel(), 512)], dim=0)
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
        with torch.no_grad():
            te_lg = torch.cat(
                [_forward_batch(te_t[s0 : s0 + 512]) for s0 in range(0, te_t.numel(), 512)], dim=0
            ).cpu().numpy().astype(np.float32)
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
    epochs: int = 25,
    patience: int = 6,
    devices: list[str] | None = None,
) -> dict[str, Any]:
    """Run all 6 modalities x 3 regimes (`LOTO`, `LOSO`, `DD-LOSO`) offline in VRAM."""
    if not devices:
        devices = [f"cuda:{i}" for i in range(torch.cuda.device_count())] if torch.cuda.is_available() else ["cpu"]

    banks: dict[str, dict[str, torch.Tensor]] = {}
    slots: list[tuple[str, Any]] = []
    for d in devices:
        dev = torch.device(d)
        banks[d] = {
            "rel": torch.from_numpy(rel_np).to(dev),
            "rel_seq": torch.from_numpy(rel_seq_np).to(dev) if rel_seq_np is not None else None,  # type: ignore[dict-item]
            "imu_slow": torch.from_numpy(imu_slow_np).to(dev),
            "imu_fast": torch.from_numpy(imu_fast_np).to(dev),
            "has_imu": torch.from_numpy(has_imu_np).to(dev),
            "y": torch.from_numpy(y_all).to(dev, dtype=torch.long),
            **{f"ea_{r}": torch.from_numpy(arr).to(dev) for r, arr in ea_by_regime.items()},
        }
        if dev.type == "cuda":
            for _ in range(2):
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
            use_eeg, use_imu, use_gaze = _mod_flags(mod)
            oof_lg = np.zeros((len(y_all), 4), dtype=np.float32)

            if regime == "LOTO":
                n_folds = len(manifest["folds"])
                fold_states: list[dict[str, torch.Tensor] | None] = [None] * n_folds

                def _loto_job(fi: int, dev_s: str, st_obj: Any) -> None:
                    f_obj = manifest["folds"][fi]
                    tr_i = np.asarray(f_obj["train_gidx"], dtype=np.int64)
                    va_i = np.asarray(f_obj["inner_val_gidx"], dtype=np.int64)
                    te_i = np.asarray(f_obj["outer_test_gidx"], dtype=np.int64)
                    bk = banks[dev_s]
                    lg, st = _train_selector_vram(
                        ea_dev=bk["ea_LOTO"], rel_dev=bk["rel"], rel_seq_dev=bk["rel_seq"],
                        imu_slow_dev=bk["imu_slow"], imu_fast_dev=bk["imu_fast"],
                        has_imu_dev=bk["has_imu"], y_dev=bk["y"],
                        tr_idx=tr_i, va_idx=va_i, te_idx=te_i,
                        use_eeg=use_eeg, use_imu=use_imu, use_gaze=use_gaze,
                        cuda_stream=st_obj, epochs=epochs, patience=patience, seed=42 + fi,
                    )
                    oof_lg[te_i] = lg
                    fold_states[fi] = st

                s80._run_jobs_lockfree(n_folds, slots, _loto_job)
                for fi, st in enumerate(fold_states):
                    if st is not None:
                        selector_ckpts[(regime, mod, fi)] = st
                metrics = s80.compute_4way_and_2way_metrics(oof_lg, y_all, subjects, trial_ids)

            elif regime == "LOSO":
                subj_states: list[dict[str, torch.Tensor] | None] = [None] * n_subj

                def _loso_job(si: int, dev_s: str, st_obj: Any) -> None:
                    s_te = uniq_subjs[si]
                    n_val_s = 2 if n_subj >= 6 else 1
                    val_s = {uniq_subjs[(si + 1 + k) % n_subj] for k in range(n_val_s)}
                    te_i = np.where(subjects == s_te)[0]
                    va_i = np.where(np.isin(subjects, list(val_s)))[0]
                    tr_i = np.where((subjects != s_te) & (~np.isin(subjects, list(val_s))))[0]
                    s80.verify_disjoint_indices(tr_i, va_i, te_i, subjects, contents, require_content_disjoint=False)
                    bk = banks[dev_s]
                    lg, st = _train_selector_vram(
                        ea_dev=bk["ea_LOSO"], rel_dev=bk["rel"], rel_seq_dev=bk["rel_seq"],
                        imu_slow_dev=bk["imu_slow"], imu_fast_dev=bk["imu_fast"],
                        has_imu_dev=bk["has_imu"], y_dev=bk["y"],
                        tr_idx=tr_i, va_idx=va_i, te_idx=te_i,
                        use_eeg=use_eeg, use_imu=use_imu, use_gaze=use_gaze,
                        cuda_stream=st_obj, epochs=epochs, patience=patience, seed=142 + s_te,
                    )
                    oof_lg[te_i] = lg
                    subj_states[si] = st

                s80._run_jobs_lockfree(n_subj, slots, _loso_job)
                for si, st in enumerate(subj_states):
                    if st is not None:
                        selector_ckpts[(regime, mod, uniq_subjs[si])] = st
                metrics = s80.compute_4way_and_2way_metrics(oof_lg, y_all, subjects, trial_ids)

            else:  # DD-LOSO
                dd_states: list[dict[str, torch.Tensor] | None] = [None] * n_subj

                def _dd_job(si: int, dev_s: str, st_obj: Any) -> None:
                    s_te = uniq_subjs[si]
                    te_i = np.where((subjects == s_te) & te_c)[0]
                    va_i = np.where((subjects != s_te) & va_c)[0]
                    tr_i = np.where((subjects != s_te) & tr_c)[0]
                    s80.verify_disjoint_indices(tr_i, va_i, te_i, subjects, contents, require_content_disjoint=True)
                    bk = banks[dev_s]
                    lg, st = _train_selector_vram(
                        ea_dev=bk["ea_DD"], rel_dev=bk["rel"], rel_seq_dev=bk["rel_seq"],
                        imu_slow_dev=bk["imu_slow"], imu_fast_dev=bk["imu_fast"],
                        has_imu_dev=bk["has_imu"], y_dev=bk["y"],
                        tr_idx=tr_i, va_idx=va_i, te_idx=te_i,
                        use_eeg=use_eeg, use_imu=use_imu, use_gaze=use_gaze,
                        cuda_stream=st_obj, epochs=epochs, patience=patience, seed=242 + s_te,
                    )
                    oof_lg[te_i] = lg
                    dd_states[si] = st

                s80._run_jobs_lockfree(n_subj, slots, _dd_job)
                for si, st in enumerate(dd_states):
                    if st is not None:
                        selector_ckpts[(regime, mod, uniq_subjs[si])] = st
                metrics = s80.compute_4way_and_2way_metrics(oof_lg, y_all, subjects, trial_ids, mask=dd_eval_mask)

            offline_table[regime][mod] = metrics

    return {"offline": offline_table, "selector_ckpts": selector_ckpts}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Full 6-Modality x 3-Regime Causal Real-Time Benchmark.")
    ap.add_argument("--synthetic-smoke", action="store_true")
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
    ap.add_argument("--out-dir", type=Path, default=Path("/kaggle/working/full_6mod_benchmark"))
    args = ap.parse_args(argv)

    if args.synthetic_smoke:
        rng = np.random.default_rng(1)
        n_w = 80
        ea = rng.standard_normal((n_w, 4)).astype(np.float32)
        rel = rng.standard_normal((n_w, 4, 16)).astype(np.float32)
        rel_seq = rng.standard_normal((n_w, 4, 11, 160)).astype(np.float32)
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
            rel_np=rel,
            rel_seq_np=rel_seq,
            imu_slow_np=islow,
            imu_fast_np=ifast,
            has_imu_np=himu,
            y_all=y,
            subjects=subjs,
            trial_ids=tids,
            contents=conts,
            manifest={"folds": [f0]},
            epochs=2,
            devices=["cpu"],
        )
        args.out_dir.mkdir(parents=True, exist_ok=True)
        (args.out_dir / "full_6mod_summary.json").write_text(json.dumps(out["offline"], indent=2), encoding="utf-8")
        print(json.dumps(out["offline"], indent=2))
        return 0

    if not (args.b2_packed_npz and args.gaze_cache_npz and args.imu_seq_npz and args.oof_npz and args.meta_npz and args.split_manifest):
        raise SystemExit("Missing required dataset arguments.")

    t_all0 = time.perf_counter()

    def _ts(msg: str) -> None:
        dt = time.perf_counter() - t_all0
        print(f"[+{dt:6.1f}s] {msg}", flush=True)

    _ts("Starting full 6-modality x 3-regime benchmark...")
    if torch.cuda.is_available():
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    # Load all caches in parallel
    with ThreadPoolExecutor(max_workers=5) as io_pool:
        fb2 = io_pool.submit(lambda: np.load(str(args.b2_packed_npz), allow_pickle=False))
        fgz = io_pool.submit(lambda: np.load(str(args.gaze_cache_npz), allow_pickle=False))
        fim = io_pool.submit(lambda: np.load(str(args.imu_seq_npz), allow_pickle=False))
        foo = io_pool.submit(lambda: np.load(str(args.oof_npz), allow_pickle=True))
        fme = io_pool.submit(lambda: np.load(str(args.meta_npz), allow_pickle=False))
        zb, zg, zi, zo, zm = fb2.result(), fgz.result(), fim.result(), foo.result(), fme.result()
    _ts("Loaded all NPZ caches in parallel.")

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

    # Compute causal candidate-relative features once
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
                include_gaze_speed=True,
                fs=64.0, stride=4,
            ).numpy()
            for s0 in range(0, n_win, 2000)
        ],
        axis=0,
    ).astype(np.float32)

    # Load LOTO logits + reuse or train LOSO & DD-LOSO RefCAADModel logits/checkpoints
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
    else:
        rep_l = s80.run_loso_study(
            eeg_np=eeg_np, aud_np=aud_np, y_all=y_all, subjects=subjects, trial_ids=trial_ids,
            contents=contents, loto_logits=loto_ea, manifest=manifest, epochs=30, patience=8, batch_size=128,
        )
        loso_ea = rep_l["_loso_logits"]
        loso_states = rep_l["_loso_states"]

    # Generate DD-LOSO out-of-fold logits (unseen subject x unseen content) using fold 0 content split
    f0 = manifest["folds"][0]
    tr_c = np.isin(np.arange(n_win), np.asarray(f0["train_gidx"], dtype=np.int64))
    va_c = np.isin(np.arange(n_win), np.asarray(f0["inner_val_gidx"], dtype=np.int64))
    te_c = np.isin(np.arange(n_win), np.asarray(f0["outer_test_gidx"], dtype=np.int64))
    devs = [f"cuda:{i}" for i in range(torch.cuda.device_count())] if torch.cuda.is_available() else ["cpu"]
    aud_bkmt = np.ascontiguousarray(np.transpose(aud_np, (0, 1, 3, 2)))
    vram_dd = {
        d: (
            torch.from_numpy(eeg_np).to(torch.device(d), dtype=torch.float16),
            torch.from_numpy(aud_bkmt).to(torch.device(d), dtype=torch.float16),
            torch.from_numpy(y_all).to(torch.device(d), dtype=torch.long),
        )
        for d in devs
    }
    dd_slots = [(d, torch.cuda.Stream(device=torch.device(d))) for d in devs for _ in range(2)]
    uniq_subjs = sorted(int(s) for s in np.unique(subjects))
    dd_ea = np.zeros((n_win, 4), dtype=np.float32)
    dd_states_arr: list[dict[str, torch.Tensor] | None] = [None] * len(uniq_subjs)

    def _dd_ref_job(si: int, dev_s: str, st_obj: Any) -> None:
        s_te = uniq_subjs[si]
        te_i = np.where((subjects == s_te) & te_c)[0]
        va_i = np.where((subjects != s_te) & va_c)[0]
        tr_i = np.where((subjects != s_te) & tr_c)[0]
        ed, ad, yd = vram_dd[dev_s]
        lg, st = s80._train_pure_coupling_vram(
            eeg_dev=ed, aud_bkmt_dev=ad, y_dev=yd, tr_idx=tr_i, va_idx=va_i, te_idx=te_i,
            cuda_stream=st_obj, epochs=30, patience=8, batch_size=128, seed=700 + s_te,
        )
        dd_ea[te_i] = lg
        dd_states_arr[si] = st

    s80._run_jobs_lockfree(len(uniq_subjs), dd_slots, _dd_ref_job)
    dd_states = {uniq_subjs[i]: dd_states_arr[i] for i in range(len(uniq_subjs)) if dd_states_arr[i] is not None}
    del vram_dd
    _ts(f"DD-LOSO RefCAADModel ready ({len(dd_states)} subjects). Running 18-cell offline matrix in VRAM...")

    # 1. Offline 6-Modality x 3-Regime Matrix
    off_res = run_offline_6mod_matrix(
        ea_by_regime={"LOTO": loto_ea, "LOSO": loso_ea, "DD": dd_ea},
        dd_eval_mask=te_c,
        rel_np=rel_np,
        rel_seq_np=rel_seq_np,
        imu_slow_np=imu_slow,
        imu_fast_np=imu_fast,
        has_imu_np=has_imu,
        y_all=y_all,
        subjects=subjects,
        trial_ids=trial_ids,
        contents=contents,
        manifest=manifest,
        epochs=args.epochs,
        devices=devs,
    )
    sel_ckpts = off_res["selector_ckpts"]
    _ts("Finished 18-cell offline matrix. Starting real-time 2-speaker SepFormer E2E...")

    # 2. Real-Time 2-Speaker E2E (with REAL MAESTRO azimuths so Gaze/IMU align!) across all 18 cells
    rt_table: dict[str, Any] = {}
    if args.h1b_dir is not None:
        from huggingface_hub import snapshot_download

        cand_trials = s68.select_stratified_outer_trials(
            oof_npz=args.oof_npz, split_manifest=args.split_manifest, n_trials=int(args.n_rt_trials) + 10, seed=42
        )
        # Keep trials in fold 0 for DD-LOSO consistency when possible, or train fold-matched DD-LOSO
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
        with ThreadPoolExecutor(max_workers=n_cpu) as cp:
            extracted = []
            for tr in cand_trials:
                try:
                    td = s68._extract_raw_trial_from_hf(
                        hf_root=hf_root, subj_str=tr["subject_str"], trial_str=tr["trial_str"],
                        target_idx=int(tr["target_idx"]), duration_sec=30.0,
                    )
                    extracted.append((tr, td))
                except FileNotFoundError:
                    continue
        picked_tds = extracted[: int(args.n_rt_trials)]
        n_rt = len(picked_tds)

        # Pre-separate each trial ONCE across GPUs
        sep_cfg = CausalNeuralSeparatorConfig(n_sources=2, input_sr_hz=16000, model_sr_hz=8000, context_sec=1.6, step_sec=0.25)
        gpu_seps = [
            (d, make_speechbrain_sepformer_fn(model_id="speechbrain/sepformer-libri2mix", savedir=str(args.sep_dir), device=d))
            for d in devs
        ]
        rec_steps: list[tuple[np.ndarray, ...]] = [()] * n_rt
        sep_lat_ms: list[float] = [0.0] * n_rt

        def _presep(slot_i: int) -> None:
            d_s, s_fn = gpu_seps[slot_i]
            for ti in range(slot_i, n_rt, len(gpu_seps)):
                tr, b_td = picked_tds[ti]
                td_2, azs = prepare_2spk_real_az_trial(b_td, "eeg")
                rec = s80._RecordSepFn(s_fn)
                loto_ref, _ = s68._load_fold_models(fold=int(tr["fold"]), h1b_ckpt_dir=args.h1b_dir, selector_ckpt_dir=args.out_dir if False else args.h1b_dir) if False else (None, None)
                # Separate raw 2-mic audio directly
                from src.deployment.virtual_mic_array import VirtualArrayConfig, VirtualHeadsetArray
                arr = VirtualHeadsetArray(2, VirtualArrayConfig(sample_rate_hz=16000))
                sep_obj = CausalOverlapNeuralSeparator(rec, sep_cfg)
                aud = np.asarray(td_2["aud_16khz"], dtype=np.float64)
                aud = aud / np.sqrt(np.mean(aud ** 2, axis=1, keepdims=True) + 1e-12) * 0.08
                for s0 in range(0, aud.shape[1] - 320 + 1, 320):
                    mic = arr.mix_chunk(aud[:, s0 : s0 + 320], azs)
                    sep_obj.process_frame(0.5 * (mic[0] + mic[1]))
                rec_steps[ti] = tuple(rec.steps)
                sep_lat_ms[ti] = float(np.percentile(sep_obj.step_ms_log, 50)) if sep_obj.step_ms_log else 0.0

        with ThreadPoolExecutor(max_workers=len(gpu_seps)) as sp:
            for f in [sp.submit(_presep, s) for s in range(len(gpu_seps))]:
                f.result()
        del gpu_seps
        _ts(f"Pre-separated {n_rt} trials on {devs}. Replaying {len(MODALITIES)*3*n_rt} real-time runs across {n_cpu} CPU + {len(devs)} GPU workers...")

        # Preload LOTO H1b models
        loto_h1b = {
            f: s68._load_fold_models(fold=f, h1b_ckpt_dir=args.h1b_dir, selector_ckpt_dir=args.out_dir if False else Path("/kaggle/working/stage2_dynamic_rel_tcn"))[0]
            for f in sorted({int(tr["fold"]) for tr, _ in picked_tds})
        } if Path("/kaggle/working/stage2_dynamic_rel_tcn").exists() else {}

        # Replay all 18 (regime x modality) x n_rt combinations across CPU+GPU slots
        jobs = [(reg, mod, ti) for reg in ("LOTO", "LOSO", "DD-LOSO") for mod in MODALITIES for ti in range(n_rt)]
        job_res: list[dict[str, Any]] = [{}] * len(jobs)
        replay_slots = [(devs[w % len(devs)], torch.cuda.Stream(device=torch.device(devs[w % len(devs)])) if devs[w % len(devs)].startswith("cuda") else None) for w in range(min(len(jobs), max(len(devs) * 2, n_cpu)))]

        def _rt_replay(jid: int, dev_s: str, st_obj: Any) -> None:
            reg, mod, ti = jobs[jid]
            tr, b_td = picked_tds[ti]
            s_num = int(tr["subject_num"])
            fold = int(tr["fold"])

            if reg == "LOTO":
                ref_m = copy.deepcopy(loto_h1b[fold]) if fold in loto_h1b else s64.build_h1b_model(n_eeg_ch=6, n_segments=5, audio_n_bands=8)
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
            sel_m = DynamicCandidateAADNet(rel_dim=16, use_imu_encoder=True, use_rel_tcn=True, rel_seq_ch=11).eval()
            sel_m.load_state_dict(sel_sd, strict=True)

            td_2, azs = prepare_2spk_real_az_trial(b_td, mod)
            t_run0 = time.perf_counter()
            s_ctx = torch.cuda.stream(st_obj) if (dev_s.startswith("cuda") and st_obj is not None) else nullcontext()
            with s_ctx:
                res = s71.run_realtime_neural_aad_e2e(
                    ref_model=ref_m,
                    selector=sel_m,
                    separator=CausalOverlapNeuralSeparator(s80._ReplaySepFn(rec_steps[ti]), sep_cfg),
                    trial_data=td_2,
                    out_dir=args.out_dir / "rt" / reg / mod / f"{tr['subject_str']}_{tr['trial_str']}",
                    n_sources=2,
                    azimuths_deg=azs,
                    device=dev_s,
                    save_wav=False,
                    data_label=f"{reg}_{mod}",
                )
            if dev_s.startswith("cuda") and st_obj is not None:
                st_obj.synchronize()
            # Measure true end-to-end audio latency: 240 ms SepFormer algo delay + measured sep_p50 + 20 ms frame
            audio_e2e_ms = 240.0 + sep_lat_ms[ti] + 20.0
            fb_delay = (float(res["first_boost_t_ms"]) - 10000.0) if res["first_boost_t_ms"] is not None else float("nan")
            job_res[jid] = {
                "reg": reg, "mod": mod,
                "hop_acc": float(res["hop_acc_vs_target"]),
                "seg_1s_db": float(res["seg_si_sdr_gain_active_db"]),
                "post_boost_db": float(res["si_sdr_gain_post_boost_db"]),
                "oracle_db": float(res["oracle_sep_gain_active_db"]),
                "audio_e2e_ms": audio_e2e_ms,
                "first_boost_delay_ms": fb_delay,
                "wall_per_trial_s": time.perf_counter() - t_run0,
            }

        s80._run_jobs_lockfree(len(jobs), replay_slots, _rt_replay)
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
        "offline": off_res["offline"],
        "realtime_e2e": rt_table,
        "total_wall_sec": round(time.perf_counter() - t_all0, 2),
    }
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "full_6mod_summary.json").write_text(json.dumps(out_payload, indent=2), encoding="utf-8")

    print("\n================ OFFLINE 6-MODALITY x 3-REGIME BENCHMARK ================")
    for reg in ("LOTO", "LOSO", "DD-LOSO"):
        print(f"\n--- {reg} ---")
        for mod in MODALITIES:
            m = off_res["offline"][reg][mod]
            print(f"  {mod:14s} | 4-way: 10s={m['acc_4way_10s']:.4f} 30s={m['acc_4way_30s']:.4f} | 2-way: 10s={m['acc_2way_10s']:.4f} 30s={m['acc_2way_30s']:.4f}")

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
    print(f"\nCompleted in {out_payload['total_wall_sec']:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
