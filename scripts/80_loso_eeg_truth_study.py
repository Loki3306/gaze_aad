"""Forensic LOTO vs. Strict 16-Fold LOSO & Doubly-Disjoint (Unseen Subject x Unseen Content) Study.

Answers with zero ambiguity whether the 2-speaker EEG performance came from:
  (A) Within-subject personalization in Stage 3.6 LOTO (`split_manifest_52_12_16_20.json`,
      where all 16 subjects appear in `train_52` and are tested on unseen `outer_test_20` contents),
  (B) 10-trial sampling / 4->2 choice reduction / 30s EMA smoothing, or
  (C) True zero-shot unseen-human generalization (LOSO).

Runs 4 strictly audited evaluations at maximum multi-GPU speed (all tensors preloaded in GPU VRAM,
fp16 AMP, parallelized across all available GPUs):
  1. Full 8,000-window / 1,600-trial LOTO Reference audit (`pure_couple_logits.npz`):
     4-way 10s, 4-way 30s, 2-way (target vs comp) 10s, and 2-way 30s accuracy.
  2. Strict 16-Fold LOSO (`Leave-One-Subject-Out`, 0 windows of test subject in train/val):
     Trains `RefCAADModel` (`n_segments=5`, `include_spatial_head=False`, random slot permutation)
     from scratch for each of the 16 subjects. Reports 4-way & 2-way accuracy + zero/shuffled EEG controls.
  3. Strict Doubly-Disjoint `LOSO x LOCO` (`Unseen Subject AND Unseen Audio Content`):
     For each test trial's content fold `f` and subject `S_k`, trains ONLY on
     `(other 15 subjects) INTERSECT (train_52 contents of fold f)` and tests ONLY on
     `(Unseen Subject S_k) INTERSECT (outer_test_20 contents of fold f)`.
     Zero subject overlap AND zero audio-content overlap.
  4. Real-Time 2-Speaker Left/Right `SepFormer` E2E (`scripts/71`) with Unseen-Subject LOSO models
     on the exact same 10 trials as `scripts/79`, comparing LOTO vs LOSO vs Doubly-Disjoint live!
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import copy
import importlib
import json
import os
from pathlib import Path
import sys
import threading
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
from src.models.ref_c_aad import RefCAADModel

s64 = importlib.import_module("scripts.64_extract_pure_h1b_couple_logits")
s67 = importlib.import_module("scripts.67_dynamic_aad_raw_realtime_e2e")
s68 = importlib.import_module("scripts.68_batch_raw_realtime_eval")
s71 = importlib.import_module("scripts.71_realtime_neural_aad_e2e")
s78 = importlib.import_module("scripts.78_two_speaker_lr_benchmark")


def verify_disjoint_indices(
    tr_idx: np.ndarray,
    va_idx: np.ndarray,
    te_idx: np.ndarray,
    subjects: np.ndarray,
    contents: np.ndarray | None = None,
    *,
    require_content_disjoint: bool = False,
) -> None:
    """Hard fail-closed assertion guaranteeing zero subject (and optional content) leakage."""
    tr_s = set(subjects[tr_idx].tolist())
    va_s = set(subjects[va_idx].tolist())
    te_s = set(subjects[te_idx].tolist())
    if tr_s & te_s:
        raise AssertionError(f"SUBJECT LEAKAGE between train and test: {tr_s & te_s}")
    if va_s & te_s:
        raise AssertionError(f"SUBJECT LEAKAGE between val and test: {va_s & te_s}")
    if set(tr_idx.tolist()) & set(te_idx.tolist()):
        raise AssertionError("INDEX LEAKAGE between train and test")
    if require_content_disjoint and contents is not None:
        tr_c = set(contents[tr_idx].tolist())
        va_c = set(contents[va_idx].tolist())
        te_c = set(contents[te_idx].tolist())
        if tr_c & te_c:
            raise AssertionError(f"CONTENT LEAKAGE between train and test: {tr_c & te_c}")
        if va_c & te_c:
            raise AssertionError(f"CONTENT LEAKAGE between val and test: {va_c & te_c}")


def compute_4way_and_2way_metrics(
    logits_4: np.ndarray,
    y_all: np.ndarray,
    subjects: np.ndarray,
    trial_ids: np.ndarray,
    mask: np.ndarray | None = None,
) -> dict[str, float]:
    """Compute 10s window and 30s trial-aggregated accuracy for 4-way and 2-way (target vs comp_0)."""
    if mask is not None:
        lg = np.asarray(logits_4[mask], dtype=np.float64)
        y = np.asarray(y_all[mask], dtype=np.int64)
        subj = np.asarray(subjects[mask], dtype=np.int64)
        tids = np.asarray(trial_ids[mask], dtype=np.int64)
    else:
        lg = np.asarray(logits_4, dtype=np.float64)
        y = np.asarray(y_all, dtype=np.int64)
        subj = np.asarray(subjects, dtype=np.int64)
        tids = np.asarray(trial_ids, dtype=np.int64)

    n = len(y)
    if n == 0:
        return {"acc_4way_10s": float("nan"), "acc_4way_30s": float("nan"), "acc_2way_10s": float("nan"), "acc_2way_30s": float("nan")}

    # 1. 4-way 10s
    acc_4_10s = float(np.mean(lg.argmax(axis=1) == y))

    # 2. Exact same 2-way pairing rule as prepare_2spk_lr_trial: comp = first slot != target
    comp = np.where(y == 0, 1, 0)
    tgt_scores = lg[np.arange(n), y]
    comp_scores = lg[np.arange(n), comp]
    acc_2_10s = float(np.mean(tgt_scores > comp_scores) + 0.5 * np.mean(tgt_scores == comp_scores))

    # 3. 30s trial-level sum over the 5 overlapping windows of each (subject, trial_id)
    ok_4_30s: list[float] = []
    ok_2_30s: list[float] = []
    pairs = {}
    for i in range(n):
        key = (int(subj[i]), int(tids[i]))
        pairs.setdefault(key, []).append(i)
    for idxs in pairs.values():
        arr = np.asarray(idxs, dtype=np.int64)
        lg_sum = lg[arr].sum(axis=0)
        yt = int(y[arr[0]])
        ct = 1 if yt == 0 else 0
        ok_4_30s.append(float(int(np.argmax(lg_sum)) == yt))
        if lg_sum[yt] > lg_sum[ct]:
            ok_2_30s.append(1.0)
        elif lg_sum[yt] == lg_sum[ct]:
            ok_2_30s.append(0.5)
        else:
            ok_2_30s.append(0.0)

    return {
        "n_windows": int(n),
        "n_trials": len(pairs),
        "acc_4way_10s": acc_4_10s,
        "acc_4way_30s": float(np.mean(ok_4_30s)),
        "acc_2way_10s": acc_2_10s,
        "acc_2way_30s": float(np.mean(ok_2_30s)),
    }


def _train_pure_coupling_vram(
    *,
    eeg_dev: torch.Tensor,
    aud_dev: torch.Tensor,
    y_dev: torch.Tensor,
    tr_idx: np.ndarray,
    va_idx: np.ndarray,
    te_idx: np.ndarray,
    epochs: int = 30,
    patience: int = 8,
    batch_size: int = 128,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    seed: int = 42,
) -> tuple[np.ndarray, dict[str, torch.Tensor]]:
    """Ultra-fast VRAM-resident training of pure RefCAADModel (`include_spatial_head=False`)."""
    device = eeg_dev.device
    use_cuda = device.type == "cuda"
    torch.manual_seed(int(seed))
    if use_cuda:
        with torch.cuda.device(device):
            torch.cuda.manual_seed(int(seed))

    model = s64.build_h1b_model(n_eeg_ch=6, n_segments=5, audio_n_bands=8).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=float(lr), weight_decay=float(weight_decay))
    scaler = torch.amp.GradScaler("cuda", enabled=use_cuda)

    tr_t = torch.from_numpy(tr_idx).to(device=device, dtype=torch.long)
    va_t = torch.from_numpy(va_idx).to(device=device, dtype=torch.long)
    te_t = torch.from_numpy(te_idx).to(device=device, dtype=torch.long)

    best_score = (-1.0, -1e9)
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    bad = 0
    gen = torch.Generator(device=device)
    gen.manual_seed(int(seed))

    n_tr = tr_t.numel()
    for ep in range(int(epochs)):
        model.train()
        perm_order = tr_t[torch.randperm(n_tr, generator=gen, device=device)]
        for s0 in range(0, n_tr, batch_size):
            b = perm_order[s0 : s0 + batch_size]
            bsz = b.numel()
            eb = eeg_dev[b]
            ab = aud_dev[b]
            yb = y_dev[b]

            # Random candidate-slot permutation on GPU (zero slot-order memorization)
            slot_perm = torch.argsort(torch.rand((bsz, 4), generator=gen, device=device), dim=1)
            inv_perm = torch.argsort(slot_perm, dim=1)
            ab_p = torch.gather(ab, 1, slot_perm.view(bsz, 4, 1, 1).expand_as(ab))
            yp = inv_perm[torch.arange(bsz, device=device), yb]

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_cuda):
                lg = model.forward_candidate_coupling(eb.float(), [ab_p[:, k].float() for k in range(4)])
                loss = F.cross_entropy(lg.float(), yp)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()

        # Fast VRAM validation
        model.eval()
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_cuda):
            va_outs = []
            for s0 in range(0, va_t.numel(), 256):
                b = va_t[s0 : s0 + 256]
                ab = aud_dev[b]
                va_outs.append(
                    model.forward_candidate_coupling(eeg_dev[b].float(), [ab[:, k].float() for k in range(4)]).float()
                )
            va_lg = torch.cat(va_outs, dim=0)
            va_y = y_dev[va_t]
            va_acc = float((va_lg.argmax(dim=1) == va_y).float().mean().item())
            va_ce = float(F.cross_entropy(va_lg, va_y).item())

        sc = (round(va_acc, 5), -va_ce)
        if sc > best_score:
            best_score = sc
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            bad = 0
        else:
            bad += 1
            if bad >= int(patience):
                break

    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    model.eval()
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_cuda):
        te_outs = []
        for s0 in range(0, te_t.numel(), 256):
            b = te_t[s0 : s0 + 256]
            ab = aud_dev[b]
            te_outs.append(
                model.forward_candidate_coupling(eeg_dev[b].float(), [ab[:, k].float() for k in range(4)]).float()
            )
        te_lg = torch.cat(te_outs, dim=0).detach().cpu().numpy().astype(np.float32)

    return te_lg, best_state


def run_loso_study(
    *,
    eeg_np: np.ndarray,
    aud_np: np.ndarray,
    y_all: np.ndarray,
    subjects: np.ndarray,
    trial_ids: np.ndarray,
    contents: np.ndarray,
    loto_logits: np.ndarray | None,
    manifest: dict[str, Any] | None,
    epochs: int = 30,
    patience: int = 8,
    batch_size: int = 128,
    seed: int = 42,
    devices: list[str] | None = None,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    if not devices:
        if torch.cuda.is_available():
            n_g = max(1, torch.cuda.device_count())
            devices = [f"cuda:{i}" for i in range(n_g)]
        else:
            devices = ["cpu"]

    # Preload full dataset once onto each device's VRAM (fp16 on CUDA saves 50% bandwidth)
    vram_banks: dict[str, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
    for d in devices:
        dev = torch.device(d)
        dt = torch.float16 if dev.type == "cuda" else torch.float32
        vram_banks[d] = (
            torch.from_numpy(eeg_np).to(device=dev, dtype=dt),
            torch.from_numpy(aud_np).to(device=dev, dtype=dt),
            torch.from_numpy(y_all).to(device=dev, dtype=torch.long),
        )
    dev_locks = {d: threading.Lock() for d in devices}

    report: dict[str, Any] = {"devices_used": devices}

    # 1. Full 8,000-window LOTO audit (if provided)
    if loto_logits is not None:
        report["loto_full_8000"] = compute_4way_and_2way_metrics(loto_logits, y_all, subjects, trial_ids)

    # 2. Strict 16-Fold LOSO (Unseen Subject)
    uniq_subjs = sorted(int(s) for s in np.unique(subjects))
    n_subj = len(uniq_subjs)
    loso_logits = np.zeros((len(y_all), 4), dtype=np.float32)
    loso_states: dict[int, dict[str, torch.Tensor]] = {}
    per_subject_loso: dict[str, Any] = {}

    def _loso_job(s_idx: int) -> None:
        s_test = uniq_subjs[s_idx]
        # Hold out 1 unseen test subject; pick 2 validation subjects (or 1 if n_subj <= 4)
        n_val_s = 2 if n_subj >= 6 else 1
        val_subjs = {uniq_subjs[(s_idx + 1 + k) % n_subj] for k in range(n_val_s)}
        te_idx = np.where(subjects == s_test)[0]
        va_idx = np.where(np.isin(subjects, list(val_subjs)))[0]
        tr_idx = np.where((subjects != s_test) & (~np.isin(subjects, list(val_subjs))))[0]
        verify_disjoint_indices(tr_idx, va_idx, te_idx, subjects, contents, require_content_disjoint=False)

        d = devices[s_idx % len(devices)]
        with dev_locks[d]:
            eeg_d, aud_d, y_d = vram_banks[d]
            te_lg, st = _train_pure_coupling_vram(
                eeg_dev=eeg_d,
                aud_dev=aud_d,
                y_dev=y_d,
                tr_idx=tr_idx,
                va_idx=va_idx,
                te_idx=te_idx,
                epochs=epochs,
                patience=patience,
                batch_size=batch_size,
                seed=seed + s_test * 13,
            )
        loso_logits[te_idx] = te_lg
        loso_states[s_test] = st
        per_subject_loso[f"S{s_test:02d}"] = compute_4way_and_2way_metrics(
            te_lg, y_all[te_idx], subjects[te_idx], trial_ids[te_idx]
        )

    if len(devices) > 1 and n_subj > 1:
        with ThreadPoolExecutor(max_workers=len(devices)) as ex:
            list(ex.map(_loso_job, range(n_subj)))
    else:
        for i in range(n_subj):
            _loso_job(i)

    report["loso_unseen_subject_8000"] = compute_4way_and_2way_metrics(loso_logits, y_all, subjects, trial_ids)
    report["loso_per_subject"] = dict(sorted(per_subject_loso.items()))

    # Negative controls on LOSO models (zero EEG and subject-shuffled EEG)
    zero_lg = np.zeros_like(loso_logits)
    shuf_lg = np.zeros_like(loso_logits)
    rng = np.random.default_rng(seed + 999)
    for s_idx, s_test in enumerate(uniq_subjs):
        d = devices[s_idx % len(devices)]
        dev = torch.device(d)
        te_idx = np.where(subjects == s_test)[0]
        m = s64.build_h1b_model(n_eeg_ch=6, n_segments=5, audio_n_bands=8).to(dev)
        m.load_state_dict({k: v.to(dev) for k, v in loso_states[s_test].items()})
        m.eval()
        eeg_d, aud_d, _ = vram_banks[d]
        te_t = torch.from_numpy(te_idx).to(device=dev, dtype=torch.long)
        perm_t = te_t[torch.from_numpy(rng.permutation(len(te_idx))).to(device=dev, dtype=torch.long)]
        with torch.no_grad():
            ab = aud_d[te_t].float()
            alist = [ab[:, k] for k in range(4)]
            z_e = torch.zeros_like(eeg_d[te_t].float())
            zero_lg[te_idx] = m.forward_candidate_coupling(z_e, alist).cpu().numpy()
            shuf_lg[te_idx] = m.forward_candidate_coupling(eeg_d[perm_t].float(), alist).cpu().numpy()

    report["loso_zero_eeg_control"] = compute_4way_and_2way_metrics(zero_lg, y_all, subjects, trial_ids)
    report["loso_shuffled_eeg_control"] = compute_4way_and_2way_metrics(shuf_lg, y_all, subjects, trial_ids)

    # 3. Strict Doubly-Disjoint `LOSO x LOCO` (Unseen Subject AND Unseen Audio Content)
    # Using fold 0's content partition (`train_52` / `inner_val_12` / `outer_test_20`):
    # Each subject `S_k` is evaluated on `S_k INTERSECT outer_test_20`, trained ONLY on
    # `(subjects != S_k) INTERSECT train_52` -> ZERO shared subject AND ZERO shared content!
    doubly_states: dict[int, dict[str, torch.Tensor]] = {}
    if manifest is not None and "folds" in manifest:
        f0 = manifest["folds"][0]
        tr_c_mask = np.isin(np.arange(len(y_all)), np.asarray(f0["train_gidx"], dtype=np.int64))
        va_c_mask = np.isin(np.arange(len(y_all)), np.asarray(f0["inner_val_gidx"], dtype=np.int64))
        te_c_mask = np.isin(np.arange(len(y_all)), np.asarray(f0["outer_test_gidx"], dtype=np.int64))

        dd_logits = np.zeros((len(y_all), 4), dtype=np.float32)
        dd_eval_mask = np.zeros(len(y_all), dtype=bool)

        def _dd_job(s_idx: int) -> None:
            s_test = uniq_subjs[s_idx]
            te_idx = np.where((subjects == s_test) & te_c_mask)[0]
            va_idx = np.where((subjects != s_test) & va_c_mask)[0]
            tr_idx = np.where((subjects != s_test) & tr_c_mask)[0]
            verify_disjoint_indices(tr_idx, va_idx, te_idx, subjects, contents, require_content_disjoint=True)

            d = devices[s_idx % len(devices)]
            with dev_locks[d]:
                eeg_d, aud_d, y_d = vram_banks[d]
                te_lg, st = _train_pure_coupling_vram(
                    eeg_dev=eeg_d,
                    aud_dev=aud_d,
                    y_dev=y_d,
                    tr_idx=tr_idx,
                    va_idx=va_idx,
                    te_idx=te_idx,
                    epochs=epochs,
                    patience=patience,
                    batch_size=batch_size,
                    seed=seed + 500 + s_test * 13,
                )
            dd_logits[te_idx] = te_lg
            dd_eval_mask[te_idx] = True
            doubly_states[s_test] = st

        if len(devices) > 1 and n_subj > 1:
            with ThreadPoolExecutor(max_workers=len(devices)) as ex:
                list(ex.map(_dd_job, range(n_subj)))
        else:
            for i in range(n_subj):
                _dd_job(i)

        report["doubly_disjoint_unseen_subj_unseen_content"] = compute_4way_and_2way_metrics(
            dd_logits, y_all, subjects, trial_ids, mask=dd_eval_mask
        )

    report["elapsed_sec"] = round(time.perf_counter() - t0, 2)
    report["_loso_states"] = loso_states
    report["_loso_logits"] = loso_logits
    return report


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Forensic LOTO vs 16-Fold LOSO & Doubly-Disjoint EEG Study.")
    ap.add_argument("--synthetic-smoke", action="store_true")
    ap.add_argument("--b2-packed-npz", type=Path, default=None)
    ap.add_argument("--pure-couple-logits-npz", type=Path, default=None)
    ap.add_argument("--meta-npz", type=Path, default=None)
    ap.add_argument("--oof-npz", type=Path, default=None)
    ap.add_argument("--split-manifest", type=Path, default=None)
    ap.add_argument("--h1b-dir", type=Path, default=None)
    ap.add_argument("--selector-dir", type=Path, default=None)
    ap.add_argument("--hf-root", type=Path, default=Path("/kaggle/working/hf_maestro_raw_cache"))
    ap.add_argument("--sep-dir", type=Path, default=Path("/kaggle/working/sb_2spk"))
    ap.add_argument("--run-realtime-2spk", action="store_true", help="Also run SepFormer 2-spk L/R with LOSO models")
    ap.add_argument("--n-rt-trials", type=int, default=10)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--patience", type=int, default=8)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--out-dir", type=Path, default=Path("/kaggle/working/loso_truth_study"))
    args = ap.parse_args(argv)

    if args.synthetic_smoke:
        rng = np.random.default_rng(0)
        n_w = 80
        eeg = rng.standard_normal((n_w, 640, 6)).astype(np.float32)
        aud = rng.standard_normal((n_w, 4, 640, 8)).astype(np.float32)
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
        rep = run_loso_study(
            eeg_np=eeg,
            aud_np=aud,
            y_all=y,
            subjects=subjs,
            trial_ids=tids,
            contents=conts,
            loto_logits=rng.standard_normal((n_w, 4)).astype(np.float32),
            manifest={"folds": [f0]},
            epochs=2,
            patience=2,
            batch_size=32,
            devices=["cpu"],
        )
        clean = {k: v for k, v in rep.items() if not k.startswith("_")}
        args.out_dir.mkdir(parents=True, exist_ok=True)
        (args.out_dir / "loso_truth_summary.json").write_text(json.dumps(clean, indent=2), encoding="utf-8")
        print(json.dumps(clean, indent=2))
        return 0

    if not (args.b2_packed_npz and args.oof_npz and args.meta_npz and args.split_manifest):
        raise SystemExit("--b2-packed-npz, --oof-npz, --meta-npz, and --split-manifest are required.")

    torch.set_num_threads(max(1, os.cpu_count() or 4))
    if torch.cuda.is_available():
        torch.backends.cudnn.benchmark = True

    zb = np.load(str(args.b2_packed_npz), allow_pickle=False)
    eeg_np = zb["eeg"].astype(np.float32)
    aud_np = zb["audio"].astype(np.float32)

    zo = np.load(str(args.oof_npz), allow_pickle=True)
    y_all = np.asarray(zo["y_all"], dtype=np.int64)
    subjects = np.asarray(zo["subjects"], dtype=np.int64)
    trial_ids = np.asarray(zo["trial_ids"], dtype=np.int64)

    zm = np.load(str(args.meta_npz), allow_pickle=False)
    contents = np.asarray(zm["content_id"], dtype=np.int64)

    loto_logits = None
    if args.pure_couple_logits_npz and args.pure_couple_logits_npz.exists():
        zp = np.load(str(args.pure_couple_logits_npz), allow_pickle=False)
        key = "couple_logits" if "couple_logits" in zp.files else "pure_couple_logits"
        loto_logits = zp[key].astype(np.float32)

    manifest = json.loads(args.split_manifest.read_text(encoding="utf-8"))

    rep = run_loso_study(
        eeg_np=eeg_np,
        aud_np=aud_np,
        y_all=y_all,
        subjects=subjects,
        trial_ids=trial_ids,
        contents=contents,
        loto_logits=loto_logits,
        manifest=manifest,
        epochs=args.epochs,
        patience=args.patience,
        batch_size=args.batch_size,
    )

    loso_states = rep.pop("_loso_states")
    loso_logits = rep.pop("_loso_logits")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out_dir / "loso_pure_couple_logits.npz", couple_logits=loso_logits, y_all=y_all)
    ckpt_dir = args.out_dir / "loso_ckpts"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    for s_num, st in loso_states.items():
        torch.save(st, ckpt_dir / f"loso_S{s_num:02d}.pt")

    # 4. Optional Real-Time 2-Speaker L/R SepFormer E2E comparing LOTO vs Unseen-Subject LOSO on the exact same trials
    if args.run_realtime_2spk and args.h1b_dir and args.selector_dir:
        from huggingface_hub import snapshot_download

        cand_trials = s68.select_stratified_outer_trials(
            oof_npz=args.oof_npz, split_manifest=args.split_manifest, n_trials=int(args.n_rt_trials) + 10, seed=42
        )
        patterns = []
        for tr in cand_trials:
            s_str, t_str = tr["subject_str"], tr["trial_str"]
            patterns.extend(
                [
                    f"data/eeg/subject={s_str}/trial={t_str}.parquet",
                    f"data/gaze/subject={s_str}/trial={t_str}.parquet",
                    f"data/imu/subject={s_str}/trial={t_str}.parquet",
                    f"media/timing/subject={s_str}/trial={t_str}.json",
                    f"media/audio/{t_str}/*.flac",
                ]
            )
        hf_root = Path(
            snapshot_download(
                repo_id="aspire-osu/maestro-eeg-dataset",
                repo_type="dataset",
                allow_patterns=patterns,
                local_dir=str(args.hf_root),
                max_workers=16,
                token=os.environ.get("HF_TOKEN") or None,
            )
        )
        picked_tds = []
        for tr in cand_trials:
            if len(picked_tds) >= int(args.n_rt_trials):
                break
            try:
                td = s68._extract_raw_trial_from_hf(
                    hf_root=hf_root,
                    subj_str=tr["subject_str"],
                    trial_str=tr["trial_str"],
                    target_idx=int(tr["target_idx"]),
                    duration_sec=30.0,
                )
            except FileNotFoundError:
                continue
            picked_tds.append((tr, td))

        devs = rep["devices_used"]
        sep_fns = {
            d: make_speechbrain_sepformer_fn(
                model_id="speechbrain/sepformer-libri2mix",
                savedir=str(args.sep_dir),
                device=("cuda:0" if d == "cuda" else d),
            )
            for d in devs
        }
        d_locks = {d: threading.Lock() for d in devs}
        rt_rows: list[dict[str, Any]] = [None] * len(picked_tds)  # type: ignore[list-item]

        # Train fold-matched Doubly-Disjoint models (Unseen Subject AND Unseen Content) for every (subject_num, fold) in picked_tds
        needed_pairs = sorted({(int(tr["subject_num"]), int(tr["fold"])) for tr, _ in picked_tds})
        dd_pair_states: dict[tuple[int, int], dict[str, torch.Tensor]] = {}
        vram_rt = {
            d: (
                torch.from_numpy(eeg_np).to(device=torch.device(d), dtype=(torch.float16 if d.startswith("cuda") else torch.float32)),
                torch.from_numpy(aud_np).to(device=torch.device(d), dtype=(torch.float16 if d.startswith("cuda") else torch.float32)),
                torch.from_numpy(y_all).to(device=torch.device(d), dtype=torch.long),
            )
            for d in devs
        }

        def _train_dd_pair(p_idx: int) -> None:
            s_num, f_idx = needed_pairs[p_idx]
            f_obj = manifest["folds"][f_idx]
            tr_c = np.isin(np.arange(len(y_all)), np.asarray(f_obj["train_gidx"], dtype=np.int64))
            va_c = np.isin(np.arange(len(y_all)), np.asarray(f_obj["inner_val_gidx"], dtype=np.int64))
            te_c = np.isin(np.arange(len(y_all)), np.asarray(f_obj["outer_test_gidx"], dtype=np.int64))
            tr_i = np.where((subjects != s_num) & tr_c)[0]
            va_i = np.where((subjects != s_num) & va_c)[0]
            te_i = np.where((subjects == s_num) & te_c)[0]
            verify_disjoint_indices(tr_i, va_i, te_i, subjects, contents, require_content_disjoint=True)
            d = devs[p_idx % len(devs)]
            with d_locks[d]:
                ed, ad, yd = vram_rt[d]
                _, st = _train_pure_coupling_vram(
                    eeg_dev=ed, aud_dev=ad, y_dev=yd,
                    tr_idx=tr_i, va_idx=va_i, te_idx=te_i,
                    epochs=args.epochs, patience=args.patience, batch_size=args.batch_size,
                    seed=900 + s_num * 17 + f_idx,
                )
            dd_pair_states[(s_num, f_idx)] = st

        if len(devs) > 1 and len(needed_pairs) > 1:
            with ThreadPoolExecutor(max_workers=len(devs)) as ex:
                list(ex.map(_train_dd_pair, range(len(needed_pairs))))
        else:
            for p_idx in range(len(needed_pairs)):
                _train_dd_pair(p_idx)
        del vram_rt

        def _rt_job(i: int) -> None:
            tr, base_td = picked_tds[i]
            d = devs[i % len(devs)]
            s_num = int(tr["subject_num"])
            fold = int(tr["fold"])
            with d_locks[d]:
                loto_ref, sel_m = s68._load_fold_models(
                    fold=fold, h1b_ckpt_dir=args.h1b_dir, selector_ckpt_dir=args.selector_dir
                )
                loso_ref = s64.build_h1b_model(n_eeg_ch=6, n_segments=5, audio_n_bands=8)
                loso_ref.load_state_dict(loso_states[s_num])
                loso_ref.eval()

                dd_ref = s64.build_h1b_model(n_eeg_ch=6, n_segments=5, audio_n_bands=8)
                dd_ref.load_state_dict(dd_pair_states[(s_num, fold)])
                dd_ref.eval()

                # Zero-leakage selector for LOSO/DD: untrained default gates + zeroed gaze/IMU -> pure ea_logits / T
                pure_ea_sel = DynamicCandidateAADNet(rel_dim=16, use_imu_encoder=True, use_rel_tcn=True, rel_seq_ch=8).eval()

            td_loto = s78.prepare_2spk_lr_trial(base_td, drop_gaze=True)
            td_pure_ea = copy.deepcopy(td_loto)
            td_pure_ea["imu_acc"] = np.zeros_like(td_pure_ea["imu_acc"])
            td_pure_ea["imu_gyro"] = np.zeros_like(td_pure_ea["imu_gyro"])

            # Cache SepFormer once across LOTO, LOSO, and Doubly-Disjoint on the exact same trial
            s79 = importlib.import_module("scripts.79_audit_2spk_lr_cheating")
            cached_fn = s79._StepCachedSepFn(sep_fns[d])
            sep_cfg = CausalNeuralSeparatorConfig(n_sources=2, input_sr_hz=16000, model_sr_hz=8000, context_sec=1.6, step_sec=0.25)

            with d_locks[d]:
                r_loto = s71.run_realtime_neural_aad_e2e(
                    ref_model=loto_ref,
                    selector=sel_m,
                    separator=CausalOverlapNeuralSeparator(cached_fn, sep_cfg),
                    trial_data=td_loto,
                    out_dir=args.out_dir / "rt_loto" / f"{tr['subject_str']}_{tr['trial_str']}",
                    n_sources=2,
                    azimuths_deg=[-45.0, 45.0],
                    device=d,
                    save_wav=False,
                    data_label="RT_LOTO",
                )
            cached_fn.start_replay()
            with d_locks[d]:
                r_loso = s71.run_realtime_neural_aad_e2e(
                    ref_model=loso_ref,
                    selector=copy.deepcopy(pure_ea_sel),
                    separator=CausalOverlapNeuralSeparator(cached_fn, sep_cfg),
                    trial_data=td_pure_ea,
                    out_dir=args.out_dir / "rt_loso" / f"{tr['subject_str']}_{tr['trial_str']}",
                    n_sources=2,
                    azimuths_deg=[-45.0, 45.0],
                    device=d,
                    save_wav=False,
                    data_label="RT_LOSO_UNSEEN_SUBJECT",
                )
            cached_fn.start_replay()
            with d_locks[d]:
                r_dd = s71.run_realtime_neural_aad_e2e(
                    ref_model=dd_ref,
                    selector=copy.deepcopy(pure_ea_sel),
                    separator=CausalOverlapNeuralSeparator(cached_fn, sep_cfg),
                    trial_data=td_pure_ea,
                    out_dir=args.out_dir / "rt_doubly_disjoint" / f"{tr['subject_str']}_{tr['trial_str']}",
                    n_sources=2,
                    azimuths_deg=[-45.0, 45.0],
                    device=d,
                    save_wav=False,
                    data_label="RT_DOUBLY_DISJOINT_UNSEEN_SUBJ_UNSEEN_CONTENT",
                )
            rt_rows[i] = {
                "trial": f"{tr['subject_str']}_{tr['trial_str']}",
                "loto_hop_acc": float(r_loto["hop_acc_vs_target"]),
                "loto_post_boost_db": float(r_loto["si_sdr_gain_post_boost_db"]),
                "loso_hop_acc": float(r_loso["hop_acc_vs_target"]),
                "loso_post_boost_db": float(r_loso["si_sdr_gain_post_boost_db"]),
                "dd_hop_acc": float(r_dd["hop_acc_vs_target"]),
                "dd_post_boost_db": float(r_dd["si_sdr_gain_post_boost_db"]),
            }

        if len(devs) > 1 and len(picked_tds) > 1:
            with ThreadPoolExecutor(max_workers=len(devs)) as ex:
                list(ex.map(_rt_job, range(len(picked_tds))))
        else:
            for i in range(len(picked_tds)):
                _rt_job(i)

        rep["realtime_2spk_loto_vs_loso"] = {
            "n_trials": len(rt_rows),
            "loto_hop_acc_mean": float(np.nanmean([r["loto_hop_acc"] for r in rt_rows])),
            "loto_post_boost_mean_db": float(
                np.nanmean([r["loto_post_boost_db"] for r in rt_rows if np.isfinite(r["loto_post_boost_db"])])
            ),
            "loso_hop_acc_mean": float(np.nanmean([r["loso_hop_acc"] for r in rt_rows])),
            "loso_post_boost_mean_db": float(
                np.nanmean([r["loso_post_boost_db"] for r in rt_rows if np.isfinite(r["loso_post_boost_db"])])
            ),
            "dd_hop_acc_mean": float(np.nanmean([r["dd_hop_acc"] for r in rt_rows])),
            "dd_post_boost_mean_db": float(
                np.nanmean([r["dd_post_boost_db"] for r in rt_rows if np.isfinite(r["dd_post_boost_db"])])
            ),
            "rows": rt_rows,
        }

    (args.out_dir / "loso_truth_summary.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")

    print("\n================ FORENSIC LOTO vs LOSO TRUTH REPORT ================")
    for key in (
        "loto_full_8000",
        "loso_unseen_subject_8000",
        "doubly_disjoint_unseen_subj_unseen_content",
        "loso_zero_eeg_control",
        "loso_shuffled_eeg_control",
    ):
        if key in rep:
            m = rep[key]
            print(
                f"{key:43s} | 4-way 10s={m['acc_4way_10s']:.4f} 30s={m['acc_4way_30s']:.4f} | "
                f"2-way 10s={m['acc_2way_10s']:.4f} 30s={m['acc_2way_30s']:.4f} (n={m['n_windows']})"
            )
    if "realtime_2spk_loto_vs_loso" in rep:
        rt = rep["realtime_2spk_loto_vs_loso"]
        print("\n=== REAL-TIME 2-SPEAKER L/R SEPFORMER: LOTO vs LOSO vs DOUBLY-DISJOINT ===")
        print(f"LOTO (seen subj, unseen audio)   : hop_acc={rt['loto_hop_acc_mean']:.3f} | post_boost={rt['loto_post_boost_mean_db']:+.2f} dB")
        print(f"LOSO (unseen subj, shared audio) : hop_acc={rt['loso_hop_acc_mean']:.3f} | post_boost={rt['loso_post_boost_mean_db']:+.2f} dB")
        print(f"DOUBLY-DISJOINT (unseen BOTH!)   : hop_acc={rt['dd_hop_acc_mean']:.3f} | post_boost={rt['dd_post_boost_mean_db']:+.2f} dB")
        for r in rt["rows"]:
            print(
                f"  {r['trial']:14s} | LOTO={r['loto_hop_acc']:.3f} ({r['loto_post_boost_db']:+.2f} dB) | "
                f"LOSO={r['loso_hop_acc']:.3f} ({r['loso_post_boost_db']:+.2f} dB) | "
                f"DD={r['dd_hop_acc']:.3f} ({r['dd_post_boost_db']:+.2f} dB)"
            )
    print(f"\nCompleted in {rep['elapsed_sec']:.1f}s across {rep['devices_used']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
