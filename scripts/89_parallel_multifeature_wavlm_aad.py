"""Parallel Multi-Feature Dynamic-Contribution AAD (`Gammatone + CausalOnset + CausalWavLM`).

Stage 1 (Parallel 2x GPU Extraction + Cache):
  Downloads MAESTRO 100 trials x 4 speaker FLACs + timing JSONs in parallel, runs strictly
  causal chunked `microsoft/wavlm-base-plus` (layers 5-9 -> 64-dim orthogonal projection)
  across all GPUs, aligns per-(subject, trial, win_pos) windows via `timing.json`, and
  caches `wavlm_causal_bank.npz` (~100 MB, zero-copy GPU-sliceable `(100, 4, T_64, 64)`).

Stage 2 (Parallel Multi-Feature L3 Training & Dynamic Contribution Benchmark):
  Trains `ParallelMultiFeatureAADNet` across GPU streams with `SubjectBatchSampler` + `L3`
  trial-disjoint CLIP InfoNCE + `null_hinges` + FP32 VICReg per branch and joint dynamic gate.
  Reports standalone accuracy of each feature (`gammatone`, `onset_flux`, `wavlm`), dynamic
  gate weights `alpha`, and fused accuracy vs `H1b` (`4w_10s=0.4144, 2w_10s=0.6495`).

Usage:
  python -u scripts/89_parallel_multifeature_wavlm_aad.py --b2-npz ... --oof-npz ... --manifest ... --smoke
  python -u scripts/89_parallel_multifeature_wavlm_aad.py --b2-npz ... --oof-npz ... --manifest ...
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

from src.data.hf_streaming import DEFAULT_REPO_ID, download_hf_file, get_default_cache_dir, resolve_hf_token
from src.data.trial_loader import fetch_json_file, load_timing_json
from src.models.maestro_losses import anti_collapse, contrastive, null_hinges
from src.models.parallel_multifeature_aad import ParallelMultiFeatureAADNet
from src.preprocessing.wavlm_causal_extractor import (
    CausalWavLMChunkEncoder,
    causal_linear_resample_50_to_64,
    extract_causal_chunked_features,
)
from src.synchronization.clock_alignment import get_audio_device_start_unix
from src.synchronization.timing_parser import parse_timing_json

s80 = importlib.import_module("scripts.80_loso_eeg_truth_study")
s88 = importlib.import_module("scripts.88_multilag_onset_aad")

WINDOW_LEN_64 = 640
HOP_LEN_64 = 320
MAX_TRIAL_64 = 2240  # 35 s @ 64 Hz (covers 30 s trial + any <= 5 s timing offset)


def _slice_wavlm_windows_gpu(
    wav_bank_dev: torch.Tensor,
    tid_idx_b: torch.Tensor,
    start_samp_b: torch.Tensor,
    *,
    window_len: int = WINDOW_LEN_64,
) -> torch.Tensor:
    """Zero-copy-style vectorized GPU slice `(100, 4, T_max, D)` -> `(B, 4, D, 640)`."""
    bsz = tid_idx_b.shape[0]
    k_cand = wav_bank_dev.shape[1]
    t_offsets = torch.arange(window_len, device=wav_bank_dev.device, dtype=torch.long).view(1, 1, window_len)
    t_idx = start_samp_b.unsqueeze(-1) + t_offsets  # (B, 4, 640)
    t_idx = torch.clamp(t_idx, 0, wav_bank_dev.shape[2] - 1)
    s_idx = tid_idx_b.view(bsz, 1, 1).expand(bsz, k_cand, window_len)
    k_idx = torch.arange(k_cand, device=wav_bank_dev.device, dtype=torch.long).view(1, k_cand, 1).expand(bsz, k_cand, window_len)
    # Gather -> (B, 4, 640, D) -> permute to (B, 4, D, 640)
    sliced = wav_bank_dev[s_idx, k_idx, t_idx]
    return sliced.permute(0, 1, 3, 2).contiguous()


def build_or_load_wavlm_bank(
    *,
    cache_path: Path,
    hf_root: Path,
    subjects_all: np.ndarray,
    content_tids_all: np.ndarray,
    win_pos_all: np.ndarray,
    devices: list[str],
    model_name: str = "microsoft/wavlm-base-plus",
    out_dim: int = 64,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return `(wav_bank (N_tid, 4, T_max, D), win_tid_idx (N,), win_start_samp (N, 4))`."""
    if cache_path.is_file():
        s80._log(f"Loading cached causal WavLM bank from {cache_path}")
        with np.load(str(cache_path), allow_pickle=False) as z:
            return z["wav_bank"], z["win_tid_idx"], z["win_start_samp"]

    import soundfile as sf

    hf_root = get_default_cache_dir(str(hf_root))
    tok = resolve_hf_token()
    audio_manifest = fetch_json_file("metadata/audio_manifest.json", repo_id=DEFAULT_REPO_ID, cache_dir=hf_root)

    uniq_tids = sorted(set(str(t) for t in content_tids_all.tolist()))
    tid_to_i = {t: i for i, t in enumerate(uniq_tids)}
    win_tid_idx = np.array([tid_to_i[str(t)] for t in content_tids_all.tolist()], dtype=np.int64)

    # 1. Prefetch all unique audio FLACs and (subject, tid) timing JSONs in parallel
    rel_paths: list[str] = []
    for tid in uniq_tids:
        for _, fname in sorted(audio_manifest[tid].items(), key=lambda kv: int(kv[0]))[:4]:
            rel_paths.append(f"media/audio/{tid}/{fname}")
    uniq_pairs = sorted(set((f"S{int(s):02d}", str(t)) for s, t in zip(subjects_all.tolist(), content_tids_all.tolist())))
    for sid, tid in uniq_pairs:
        rel_paths.append(f"media/timing/subject={sid}/trial={tid}.json")

    s80._log(f"Prefetching {len(rel_paths)} MAESTRO audio/timing files across 24 threads...")
    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=24) as pool:
        futs = [pool.submit(download_hf_file, rp, DEFAULT_REPO_ID, hf_root, tok) for rp in rel_paths]
        for f in futs:
            f.result()
    s80._log(f"Prefetch complete in {time.perf_counter()-t0:.1f}s")

    # 2. Extract causal chunked WavLM features across all GPUs in parallel (400 FLAC files)
    encoders = [CausalWavLMChunkEncoder(model_name=model_name, out_dim=out_dim, device=d) for d in devices]
    wav_bank = np.zeros((len(uniq_tids), 4, MAX_TRIAL_64, out_dim), dtype=np.float16)
    file_jobs: list[tuple[int, int, str]] = []
    for ti, tid in enumerate(uniq_tids):
        spk_items = sorted(audio_manifest[tid].items(), key=lambda kv: int(kv[0]))[:4]
        for ki, (_, fname) in enumerate(spk_items):
            file_jobs.append((ti, ki, f"media/audio/{tid}/{fname}"))

    q_jobs: queue.Queue[tuple[int, int, str]] = queue.Queue()
    for jb in file_jobs:
        q_jobs.put(jb)

    t_ext = time.perf_counter()
    done_cnt = [0]

    def _gpu_extract_worker(slot_i: int) -> None:
        enc = encoders[slot_i]
        if enc.device.type == "cuda":
            torch.cuda.set_device(enc.device)
        while True:
            try:
                ti, ki, rel_p = q_jobs.get_nowait()
            except queue.Empty:
                return
            try:
                lp = download_hf_file(rel_p, DEFAULT_REPO_ID, hf_root, tok)
                wav, sr = sf.read(str(lp), dtype="float32", always_2d=False)
                if wav.ndim > 1:
                    wav = wav[:, 0]
                if int(sr) != 16000:
                    raise ValueError(f"Expected 16 kHz audio, got {sr} for {rel_p}")
                feat_50 = extract_causal_chunked_features(wav, enc, sr=16000, chunk_sec=2.0, hop_sec=0.5, batch_chunks=32)
                n_64 = min(MAX_TRIAL_64, int(round(len(wav) * 64.0 / 16000.0)))
                feat_64 = causal_linear_resample_50_to_64(feat_50, n_64)
                # Causal z-score per dimension using expanding/trial stats (finite, zero NaN)
                mu = feat_64.mean(axis=0, keepdims=True)
                sd = feat_64.std(axis=0, keepdims=True) + 1e-5
                wav_bank[ti, ki, :n_64, :] = ((feat_64 - mu) / sd).astype(np.float16)
                done_cnt[0] += 1
                if done_cnt[0] % 80 == 0 or done_cnt[0] == len(file_jobs):
                    el = time.perf_counter() - t_ext
                    eta = (el / max(1, done_cnt[0])) * (len(file_jobs) - done_cnt[0])
                    s80._log(f"WavLM causal extract {done_cnt[0]}/{len(file_jobs)} files ({el:.1f}s, ETA ~{eta:.0f}s)")
            finally:
                q_jobs.task_done()

    with ThreadPoolExecutor(max_workers=len(encoders)) as pool:
        futs = [pool.submit(_gpu_extract_worker, i) for i in range(len(encoders))]
        for f in futs:
            f.result()

    # Free WavLM encoders from VRAM before Stage 2 training
    del encoders
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # 3. Map each of the 8,000 windows to exact timing-aligned 64 Hz start sample
    audio_layout = fetch_json_file("metadata/audio_layout.json", repo_id=DEFAULT_REPO_ID, cache_dir=hf_root)
    attendable = sorted(
        [spk for spk in audio_layout["speakers"] if spk.get("attendable", True)],
        key=lambda x: int(x["speaker"]),
    )[:4]
    pair_offsets: dict[tuple[str, str], np.ndarray] = {}
    for sid, tid in uniq_pairs:
        t_info = parse_timing_json(load_timing_json(sid, tid, repo_id=DEFAULT_REPO_ID, cache_dir=hf_root))
        offs = np.zeros(4, dtype=np.int64)
        for k, spk in enumerate(attendable):
            audio_t0, _ = get_audio_device_start_unix(spk.get("device"), t_info)
            offs[k] = max(0, int(round((t_info.anchor_unix - audio_t0) * 64.0)))
        pair_offsets[(sid, tid)] = offs

    win_start_samp = np.zeros((len(subjects_all), 4), dtype=np.int64)
    for idx in range(len(subjects_all)):
        sid = f"S{int(subjects_all[idx]):02d}"
        tid = str(content_tids_all[idx])
        wp = int(win_pos_all[idx])
        win_start_samp[idx] = np.clip(pair_offsets[(sid, tid)] + wp * HOP_LEN_64, 0, MAX_TRIAL_64 - WINDOW_LEN_64)

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(str(cache_path), wav_bank=wav_bank, win_tid_idx=win_tid_idx, win_start_samp=win_start_samp)
    s80._log(f"Saved causal WavLM bank to {cache_path} ({cache_path.stat().st_size / 1e6:.1f} MB)")
    return wav_bank, win_tid_idx, win_start_samp


def _multifeature_l3_loss(
    model: ParallelMultiFeatureAADNet,
    out: dict[str, Any],
    yp_slot: torch.Tensor,
    y_canon: torch.Tensor,
    subj_b: torch.Tensor,
    trial_b: torch.Tensor,
) -> torch.Tensor:
    device = yp_slot.device
    bsz = yp_slot.shape[0]
    row_idx = torch.arange(bsz, device=device)

    # 1. Independent per-branch L3 losses (zero gradient interference between experts)
    loss = torch.zeros((), device=device, dtype=torch.float32)
    for name in model.BRANCH_NAMES:
        br = model.branches[name]
        s_m = out["branch_logits"][name].float()
        f_m = out["branch_fused_logits"][name].float()
        sp_m = out["branch_spk_logits"][name].float()
        adv_m = out["branch_adv_logits"][name].float()

        loss = loss + F.cross_entropy(f_m, yp_slot, label_smoothing=0.1)
        loss = loss + 0.3 * F.cross_entropy(s_m, yp_slot, label_smoothing=0.05)
        loss = loss + 0.3 * F.cross_entropy(sp_m, y_canon)
        loss = loss + 0.3 * F.cross_entropy(adv_m, yp_slot)

        with torch.amp.autocast("cuda", enabled=False):
            b_enc = out["branch_brain"][name].float()
            a_pos = out["branch_aud"][name][row_idx, yp_slot].float()
            l_clip = contrastive(br.head, b_enc, a_pos, subj_b, trial_id=trial_b)
            l_null = null_hinges(br.head, b_enc, a_pos, margin=0.5, subject=subj_b, trial_id=trial_b)
            l_vic = anti_collapse(b_enc)
            loss = loss + 1.0 * l_clip + 0.5 * l_null + 0.1 * l_vic
    return loss


@torch.no_grad()
def _eval_parallel_val(
    model: ParallelMultiFeatureAADNet,
    eeg_dev: torch.Tensor,
    aud_gam_dev: torch.Tensor,
    wav_bank_dev: torch.Tensor,
    tid_idx_dev: torch.Tensor,
    start_samp_dev: torch.Tensor,
    y_dev: torch.Tensor,
    va_t: torch.Tensor,
    va_perms: list[torch.Tensor],
    use_cuda: bool,
    chunk: int = 128,
) -> tuple[float, float, float]:
    model.eval()
    outs: list[torch.Tensor] = []
    with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_cuda):
        for s0 in range(0, va_t.numel(), chunk):
            idx = va_t[s0 : s0 + chunk]
            aw = _slice_wavlm_windows_gpu(wav_bank_dev, tid_idx_dev[idx], start_samp_dev[idx])
            outs.append(model(eeg_dev[idx].float(), aud_gam_dev[idx].float(), aw.float()).float())
    lg = torch.cat(outs, dim=0)
    va_y = y_dev[va_t]
    real_acc = float((lg.argmax(dim=1) == va_y).float().mean().item())
    va_ce = float(F.cross_entropy(lg, va_y).item())

    # Null check with permuted EEG
    null_accs = []
    for p in va_perms:
        n_outs = []
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_cuda):
            for s0 in range(0, va_t.numel(), chunk):
                idx_a = va_t[s0 : s0 + chunk]
                idx_e = va_t[p[s0 : s0 + chunk]]
                aw = _slice_wavlm_windows_gpu(wav_bank_dev, tid_idx_dev[idx_a], start_samp_dev[idx_a])
                n_outs.append(model(eeg_dev[idx_e].float(), aud_gam_dev[idx_a].float(), aw.float()).float())
        null_accs.append(float((torch.cat(n_outs, dim=0).argmax(dim=1) == va_y).float().mean().item()))
    return real_acc - (sum(null_accs) / max(1, len(null_accs))), real_acc, va_ce


def _train_parallel_fold(
    *,
    eeg_dev: torch.Tensor,
    aud_gam_dev: torch.Tensor,
    wav_bank_dev: torch.Tensor,
    tid_idx_dev: torch.Tensor,
    start_samp_dev: torch.Tensor,
    y_dev: torch.Tensor,
    subj_dev: torch.Tensor,
    trial_dev: torch.Tensor,
    subjects_np: np.ndarray,
    tr_idx: np.ndarray,
    va_idx: np.ndarray,
    te_idx: np.ndarray,
    cuda_stream: Any = None,
    epochs: int = 35,
    patience: int = 9,
    batch_size: int = 32,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    seed: int = 42,
) -> tuple[np.ndarray, dict[str, np.ndarray], np.ndarray, dict[str, float]]:
    device = eeg_dev.device
    use_cuda = device.type == "cuda"
    stream_ctx = torch.cuda.stream(cuda_stream) if (use_cuda and cuda_stream is not None) else nullcontext()

    with stream_ctx:
        gen = torch.Generator(device=device)
        gen.manual_seed(int(seed))
        torch.manual_seed(int(seed))

        wav_dim = int(wav_bank_dev.shape[-1])
        model = ParallelMultiFeatureAADNet(wavlm_dim=wav_dim).to(device)
        # Separate optimizers per expert so each branch converges at full H1b LR without cross-branch grad clipping!
        branch_opts = {
            n: torch.optim.AdamW(model.branches[n].parameters(), lr=float(lr), weight_decay=float(weight_decay))
            for n in model.BRANCH_NAMES
        }
        gate_opt = torch.optim.AdamW(model.gate.parameters(), lr=float(lr) * 2.0, weight_decay=1e-3)
        sch = torch.optim.lr_scheduler.ReduceLROnPlateau(branch_opts["gammatone"], mode="max", factor=0.5, patience=4, min_lr=1e-5)
        scaler = torch.amp.GradScaler("cuda", enabled=use_cuda)

        va_t = torch.from_numpy(va_idx).to(device=device, dtype=torch.long, non_blocking=use_cuda)
        te_t = torch.from_numpy(te_idx).to(device=device, dtype=torch.long, non_blocking=use_cuda)
        va_perms = [
            torch.from_numpy(np.random.default_rng(7 + k).permutation(len(va_idx))).to(device=device, dtype=torch.long)
            for k in range(2)
        ]

        # Independent best-state tracking per branch (prevents weak wavlm from early-stopping gammatone!)
        best_br_score: dict[str, tuple[float, float]] = {n: (-1e9, -1e9) for n in model.BRANCH_NAMES}
        best_br_ep: dict[str, int] = {n: 0 for n in model.BRANCH_NAMES}
        best_br_state: dict[str, dict[str, torch.Tensor]] = {
            n: {k: v.detach().clone() for k, v in model.branches[n].state_dict().items()}
            for n in model.BRANCH_NAMES
        }
        best_gate_score = (-1e9, -1e9)
        best_gate_state = {k: v.detach().clone() for k, v in model.gate.state_dict().items()}
        bad_gam = 0

        for ep in range(1, int(epochs) + 1):
            model.train()
            rng_ep = np.random.default_rng(int(seed) * 1009 + ep)
            flat_np, offsets = s88._build_subject_batches(tr_idx, subjects_np, int(batch_size), rng_ep)
            flat_gpu = torch.from_numpy(flat_np).to(device=device, dtype=torch.long, non_blocking=use_cuda)

            for s0, s1 in offsets:
                b = flat_gpu[s0:s1]
                bsz = b.numel()
                eb = eeg_dev[b]
                ag = aud_gam_dev[b]
                aw = _slice_wavlm_windows_gpu(wav_bank_dev, tid_idx_dev[b], start_samp_dev[b])
                yb = y_dev[b]

                slot_perm = torch.argsort(torch.rand((bsz, 4), generator=gen, device=device), dim=1)
                inv_perm = torch.argsort(slot_perm, dim=1)
                ag_p = torch.gather(ag, 1, slot_perm.view(bsz, 4, 1, 1).expand_as(ag))
                aw_p = torch.gather(aw, 1, slot_perm.view(bsz, 4, 1, 1).expand_as(aw))
                yp = inv_perm[torch.arange(bsz, device=device), yb]

                for bo in branch_opts.values():
                    bo.zero_grad(set_to_none=True)
                gate_opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_cuda):
                    out = model.forward_detailed(
                        eb.float(), ag_p.float(), aw_p.float(),
                        spk_of_slot=slot_perm, include_train_heads=True, detach_for_gate=True,
                    )
                    loss_br = _multifeature_l3_loss(model, out, yp, yb, subj_dev[b], trial_dev[b])
                    loss_gate = F.cross_entropy(out["couple_logits"].float(), yp, label_smoothing=0.05)
                    loss = loss_br + loss_gate

                scaler.scale(loss).backward()
                for n, bo in branch_opts.items():
                    scaler.unscale_(bo)
                    torch.nn.utils.clip_grad_norm_(model.branches[n].parameters(), 1.0)
                    scaler.step(bo)
                scaler.unscale_(gate_opt)
                torch.nn.utils.clip_grad_norm_(model.gate.parameters(), 1.0)
                scaler.step(gate_opt)
                scaler.update()

            # Evaluate each branch + dynamic gate independently on inner_val
            model.eval()
            va_y = y_dev[va_t]
            br_va_outs: dict[str, list[torch.Tensor]] = {n: [] for n in model.BRANCH_NAMES}
            dyn_va_outs: list[torch.Tensor] = []
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_cuda):
                for s0 in range(0, va_t.numel(), 128):
                    idx = va_t[s0 : s0 + 128]
                    aw = _slice_wavlm_windows_gpu(wav_bank_dev, tid_idx_dev[idx], start_samp_dev[idx])
                    det = model.forward_detailed(eeg_dev[idx].float(), aud_gam_dev[idx].float(), aw.float(), include_train_heads=False)
                    dyn_va_outs.append(det["couple_logits"].float())
                    for n in model.BRANCH_NAMES:
                        br_va_outs[n].append(det["branch_logits"][n].float())

            for n in model.BRANCH_NAMES:
                lg_n = torch.cat(br_va_outs[n], dim=0)
                acc_n = float((lg_n.argmax(dim=1) == va_y).float().mean().item())
                ce_n = float(F.cross_entropy(lg_n, va_y).item())
                sc_n = (round(acc_n, 5), -ce_n)
                if sc_n > best_br_score[n]:
                    best_br_score[n] = sc_n
                    best_br_ep[n] = ep
                    best_br_state[n] = {k: v.detach().clone() for k, v in model.branches[n].state_dict().items()}
                    if n == "gammatone":
                        bad_gam = 0
                elif n == "gammatone":
                    bad_gam += 1

            lg_dyn = torch.cat(dyn_va_outs, dim=0)
            acc_dyn = float((lg_dyn.argmax(dim=1) == va_y).float().mean().item())
            ce_dyn = float(F.cross_entropy(lg_dyn, va_y).item())
            sc_dyn = (round(acc_dyn, 5), -ce_dyn)
            if sc_dyn > best_gate_score:
                best_gate_score = sc_dyn
                best_gate_state = {k: v.detach().clone() for k, v in model.gate.state_dict().items()}

            sch.step(best_br_score["gammatone"][0])
            if bad_gam >= int(patience):
                break

        for n in model.BRANCH_NAMES:
            model.branches[n].load_state_dict(best_br_state[n])
        model.gate.load_state_dict(best_gate_state)
        best_ep = best_br_ep["gammatone"]
        model.eval()
        te_lg_list, te_alpha_list = [], []
        br_lists: dict[str, list[torch.Tensor]] = {n: [] for n in model.BRANCH_NAMES}
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_cuda):
            for s0 in range(0, te_t.numel(), 128):
                idx = te_t[s0 : s0 + 128]
                aw = _slice_wavlm_windows_gpu(wav_bank_dev, tid_idx_dev[idx], start_samp_dev[idx])
                det = model.forward_detailed(eeg_dev[idx].float(), aud_gam_dev[idx].float(), aw.float(), include_train_heads=False)
                te_lg_list.append(det["couple_logits"].float())
                te_alpha_list.append(det["alpha"].float())
                for n in model.BRANCH_NAMES:
                    br_lists[n].append(det["branch_logits"][n].float())

            z_chk = te_t[: min(16, te_t.numel())]
            aw_z = _slice_wavlm_windows_gpu(wav_bank_dev, tid_idx_dev[z_chk], start_samp_dev[z_chk])
            z_lg = model(torch.zeros_like(eeg_dev[z_chk].float()), aud_gam_dev[z_chk].float(), aw_z.float()).float()
            zero_max = float(z_lg.abs().max().item())

        if zero_max > 1e-5:
            raise AssertionError(f"Zero-EEG neutrality violated: max={zero_max:.3e}")

        te_lg = torch.cat(te_lg_list, dim=0).detach().cpu().numpy().astype(np.float32)
        te_alpha = torch.cat(te_alpha_list, dim=0).detach().cpu().numpy().astype(np.float32)
        br_np = {n: torch.cat(br_lists[n], dim=0).detach().cpu().numpy().astype(np.float32) for n in model.BRANCH_NAMES}
        if use_cuda and cuda_stream is not None:
            cuda_stream.synchronize()
        return te_lg, br_np, te_alpha, {"best_ep": float(best_ep), "zero_max": zero_max}


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Parallel Multi-Feature Dynamic AAD (Gammatone + Onset + Causal WavLM)")
    p.add_argument("--b2-npz", type=Path, required=True)
    p.add_argument("--oof-npz", type=Path, required=True)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, default=REPO_ROOT / "outputs" / "parallel_multifeature_wavlm")
    p.add_argument("--wavlm-cache", type=Path, default=None)
    p.add_argument("--hf-root", type=Path, default=Path("/kaggle/working/hf_maestro_raw_cache"))
    p.add_argument("--wavlm-model", type=str, default="microsoft/wavlm-base-plus")
    p.add_argument("--seeds", type=str, default="100")
    p.add_argument("--epochs", type=int, default=35)
    p.add_argument("--patience", type=int, default=9)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--streams-per-gpu", type=int, default=2)
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args(argv)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    prev_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    if torch.cuda.is_available():
        torch.backends.cudnn.benchmark = False
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    t_all = time.perf_counter()
    try:
        with np.load(str(args.b2_npz), allow_pickle=True) as z:
            eeg_np = np.asarray(z["eeg"], dtype=np.float32)
            aud_np = np.asarray(z["audio" if "audio" in z.files else "aud"], dtype=np.float32)

        with np.load(str(args.oof_npz), allow_pickle=True) as zo:
            y_all = np.asarray(zo["y_all"], dtype=np.int64)
            subjects = np.asarray(zo["subjects"], dtype=np.int64)
            trial_ids = np.asarray(zo["trial_ids"], dtype=np.int64)
            content_tids = np.asarray(zo["content_tid"])
            win_pos = np.asarray(zo["win_pos"], dtype=np.int64)

        manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
        folds = manifest["folds"]
        seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
        epochs, patience = (2, 2) if args.smoke else (int(args.epochs), int(args.patience))
        if args.smoke:
            folds = folds[:1]
            seeds = seeds[:1]

        devices = [f"cuda:{i}" for i in range(torch.cuda.device_count())] if torch.cuda.is_available() else ["cpu"]
        wav_cache = args.wavlm_cache or (args.out_dir / "wavlm_causal_bank.npz")
        wav_bank_np, win_tid_idx_np, win_start_np = build_or_load_wavlm_bank(
            cache_path=wav_cache,
            hf_root=args.hf_root,
            subjects_all=subjects,
            content_tids_all=content_tids,
            win_pos_all=win_pos,
            devices=devices,
            model_name=args.wavlm_model,
            out_dim=64,
        )
        # Apply causal 4-8 Hz syllabic modulation bandpass to WavLM features (removes <1 Hz DC drift!)
        from scipy.signal import butter, sosfilt
        sos_4_8 = butter(4, [4.0 / 32.0, 8.0 / 32.0], btype="bandpass", output="sos")
        wav_bp = sosfilt(sos_4_8, wav_bank_np.astype(np.float32), axis=2)
        wav_sd = wav_bp.std(axis=2, keepdims=True) + 1e-5
        wav_bank_np = (wav_bp / wav_sd).astype(np.float16)

        aud_bkmt = np.ascontiguousarray(np.transpose(aud_np, (0, 1, 3, 2)))
        vram_banks: dict[str, tuple[torch.Tensor, ...]] = {}
        worker_slots: list[tuple[str, Any]] = []
        for d in devices:
            dev = torch.device(d)
            dt = torch.float16 if dev.type == "cuda" else torch.float32
            vram_banks[d] = (
                torch.from_numpy(np.ascontiguousarray(eeg_np)).to(device=dev, dtype=dt),
                torch.from_numpy(aud_bkmt).to(device=dev, dtype=dt),
                torch.from_numpy(np.ascontiguousarray(wav_bank_np)).to(device=dev, dtype=dt),
                torch.from_numpy(np.ascontiguousarray(win_tid_idx_np)).to(device=dev, dtype=torch.long),
                torch.from_numpy(np.ascontiguousarray(win_start_np)).to(device=dev, dtype=torch.long),
                torch.from_numpy(np.ascontiguousarray(y_all)).to(device=dev, dtype=torch.long),
                torch.from_numpy(np.ascontiguousarray(subjects)).to(device=dev, dtype=torch.long),
                torch.from_numpy(np.ascontiguousarray(trial_ids)).to(device=dev, dtype=torch.long),
            )
            if dev.type == "cuda":
                for _ in range(max(1, int(args.streams_per_gpu))):
                    worker_slots.append((d, torch.cuda.Stream(device=dev)))
            else:
                for _ in range(min(4, max(1, (os.cpu_count() or 2) // 2))):
                    worker_slots.append((d, None))

        jobs = [(si, fi) for si in range(len(seeds)) for fi in range(len(folds))]
        ens_logits = np.zeros((len(seeds), len(y_all), 4), dtype=np.float32)
        ens_alphas = np.zeros((len(seeds), len(y_all), 3), dtype=np.float32)
        ens_branches = {n: np.zeros((len(seeds), len(y_all), 4), dtype=np.float32) for n in ParallelMultiFeatureAADNet.BRANCH_NAMES}
        te_mask = np.zeros(len(y_all), dtype=bool)
        for f_obj in folds:
            te_mask[np.asarray(f_obj["outer_test_gidx"], dtype=np.int64)] = True

        done_jobs: list[int] = []
        t_tr0 = time.perf_counter()

        def _job(j_idx: int, dev_str: str, stream_obj: Any) -> None:
            tf0 = time.perf_counter()
            si, f_idx = jobs[j_idx]
            seed_val = seeds[si]
            f_obj = folds[f_idx]
            tr_idx = np.asarray(f_obj["train_gidx" if "train_gidx" in f_obj else "train_52_gidx"], dtype=np.int64)
            va_idx = np.asarray(f_obj["inner_val_gidx" if "inner_val_gidx" in f_obj else "val_12_gidx"], dtype=np.int64)
            te_idx = np.asarray(f_obj["outer_test_gidx"], dtype=np.int64)

            eeg_d, gam_d, wav_d, tid_d, st_d, y_d, subj_d, trial_d = vram_banks[dev_str]
            te_lg, br_np, te_al, diag = _train_parallel_fold(
                eeg_dev=eeg_d,
                aud_gam_dev=gam_d,
                wav_bank_dev=wav_d,
                tid_idx_dev=tid_d,
                start_samp_dev=st_d,
                y_dev=y_d,
                subj_dev=subj_d,
                trial_dev=trial_d,
                subjects_np=subjects,
                tr_idx=tr_idx,
                va_idx=va_idx,
                te_idx=te_idx,
                cuda_stream=stream_obj,
                epochs=epochs,
                patience=patience,
                batch_size=args.batch_size,
                seed=seed_val + f_idx,
            )
            ens_logits[si, te_idx] = te_lg
            ens_alphas[si, te_idx] = te_al
            for n, arr in br_np.items():
                ens_branches[n][si, te_idx] = arr
            done_jobs.append(j_idx)
            mf = s80.compute_4way_and_2way_metrics(te_lg, y_all[te_idx], subjects[te_idx], trial_ids[te_idx])
            al_m = te_al.mean(axis=0)
            el = time.perf_counter() - t_tr0
            eta = (el / max(1, len(done_jobs))) * (len(jobs) - len(done_jobs))
            s80._log(
                f"Job {len(done_jobs):2d}/{len(jobs)} [s={seed_val} f={f_idx}] ({dev_str}, {time.perf_counter()-tf0:.1f}s, "
                f"ep={int(diag['best_ep'])}) | 4w={mf['acc_4way_10s']:.4f} 2w={mf['acc_2way_10s']:.4f} | "
                f"alpha=[{al_m[0]:.2f},{al_m[1]:.2f},{al_m[2]:.2f}] | ETA ~{eta:.0f}s"
            )

        s80._log(f"Starting ParallelMultiFeatureAADNet LOTO ({len(jobs)} jobs across {devices}, slots={len(worker_slots)})")
        s88._run_jobs_dynamic(len(jobs), worker_slots, _job)

        dyn_lg = ens_logits.mean(axis=0)
        dyn_m = s80.compute_4way_and_2way_metrics(dyn_lg[te_mask], y_all[te_mask], subjects[te_mask], trial_ids[te_mask])
        br_metrics = {
            n: s80.compute_4way_and_2way_metrics(arr.mean(axis=0)[te_mask], y_all[te_mask], subjects[te_mask], trial_ids[te_mask])
            for n, arr in ens_branches.items()
        }
        alpha_mean = ens_alphas[:, te_mask].mean(axis=(0, 1)).tolist()

        summary = {
            "smoke": bool(args.smoke),
            "seeds": seeds,
            "dynamic_gate_mean_alpha": {"gammatone": alpha_mean[0], "onset_flux": alpha_mean[1], "wavlm": alpha_mean[2]},
            "branch_loto": br_metrics,
            "dynamic_fused_loto": dyn_m,
            "baseline_ref_caad_3seed_loto": {"acc_4way_10s": 0.4144, "acc_4way_30s": 0.5369, "acc_2way_10s": 0.6495, "acc_2way_30s": 0.7538},
            "elapsed_sec": round(time.perf_counter() - t_all, 1),
        }
        (args.out_dir / "parallel_multifeature_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        np.savez_compressed(
            str(args.out_dir / "parallel_multifeature_logits.npz"),
            dyn_logits=dyn_lg,
            alphas=ens_alphas.mean(axis=0),
            te_mask=te_mask,
            **{f"branch_{n}": arr.mean(axis=0) for n, arr in ens_branches.items()},
        )

        print("\n=== PARALLEL MULTI-FEATURE DYNAMIC AAD (LOTO) ===")
        for i, n in enumerate(ParallelMultiFeatureAADNet.BRANCH_NAMES):
            bm = br_metrics[n]
            print(f"  Branch {n:10s} (avg alpha={alpha_mean[i]:.3f}) | 4w_10s={bm['acc_4way_10s']:.4f} 4w_30s={bm['acc_4way_30s']:.4f} | 2w_10s={bm['acc_2way_10s']:.4f} 2w_30s={bm['acc_2way_30s']:.4f}")
        print(f"  DYNAMIC FUSED ({len(seeds)}s)                  | 4w_10s={dyn_m['acc_4way_10s']:.4f} ({dyn_m['acc_4way_10s']-0.4144:+.4f}) | 4w_30s={dyn_m['acc_4way_30s']:.4f} ({dyn_m['acc_4way_30s']-0.5369:+.4f}) | 2w_10s={dyn_m['acc_2way_10s']:.4f} ({dyn_m['acc_2way_10s']-0.6495:+.4f})")
    finally:
        torch.set_num_threads(prev_threads)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
