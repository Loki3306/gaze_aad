#!/usr/bin/env python3
"""Stage 5: Full 8-Control Negative-Control & Stress-Test Suite for Dynamic AAD.

Executes all 8 mandatory negative controls from docs/DYNAMIC_AAD_IMPLEMENTATION_PLAN.md:
  1. Zero EEG                 (couple_logits == 0 <= 1e-6; gaze/IMU or 1/K_t no_doa fallback)
  2. Shuffled EEG             (subject/trial-matched wrong-trial EEG -> s_ea ~ 1/K_t)
  3. Mismatched EEG-Audio     (permute audio candidates relative to EEG -> s_ea ~ 1/K_t)
  4. Wrong Source Association (mis-map source_id -> stream_id / invert d_k -> gain < 0 dB)
  5. Random Candidate Ordering(randomize candidate_index per window -> diff < 1e-5)
  6. Source Arrival / Removal (K_t: 4 -> 3 -> 5 -> 2 -> no crash, sum(probs)==1, smooth ramp)
  7. Random Gain              (uniform [-6, +4] dB -> TIR gain ~ 0 dB null floor)
  8. Oracle Selection         (ground-truth p_k = 0.97 -> upper-bound SI-SDR / TIR ceiling)

Boundary rule (docs/DYNAMIC_AAD_IMPLEMENTATION_PLAN.md §4):
  * ``--synthetic-smoke`` is strictly for CI verification and unit testing.
    Its summary is explicitly labelled ``mode="synthetic_smoke"`` and
    ``is_real_audio=False``; NEVER report those numbers as scientific or product
    performance.
  * When ``--synthetic-smoke`` is omitted, external real-data artifacts
    (``--ea-logits-npz`` / ``--audio-dir``) are required. If missing, the script
    exits non-zero instead of silently falling back to synthetic fixtures.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np
import torch

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.deployment.audio_controller import (
    AudioControllerConfig,
    compute_si_sdr_db,
    compute_target_to_interference_ratio_db,
    db_to_linear,
    make_audio_controller,
)
from src.deployment.audio_renderer import RendererConfig, StreamMixerRenderer
from src.deployment.audio_source_manager import (
    AudioSourceManager,
    AudioSourceManagerConfig,
    SourceDetection,
)
from src.deployment.temporal_attention_filter import CausalTemporalAttentionFilter
from src.models.dynamic_candidate_aad import DynamicCandidateAADNet
from src.models.ref_c_aad import RefCAADModel
from src.preprocessing.candidate_relative_geometry import (
    CANDIDATE_REL_FEATURE_NAMES,
    MAESTRO_SPEAKER_AZIMUTH_DEG,
    azimuth_deg_to_head_unit_vec,
    compute_candidate_relative_features,
)

EXPECTED_CONTROL_IDS: tuple[str, ...] = (
    "zero_eeg",
    "shuffled_eeg",
    "mismatched_eeg_audio",
    "wrong_source_association",
    "random_candidate_ordering",
    "source_arrival_removal",
    "random_gain",
    "oracle_selection",
)

SYNTHETIC_LABEL = "synthetic_smoke_ci_only_never_report_as_real_performance"


def _make_derangement(n: int, rng: np.random.Generator) -> np.ndarray:
    """Return a permutation of ``0..n-1`` with no fixed points (requires n >= 2)."""
    if n < 2:
        raise ValueError(f"derangement requires n >= 2, got {n}")
    for _ in range(256):
        p = rng.permutation(n)
        if not np.any(p == np.arange(n)):
            return p
    return np.roll(np.arange(n), 1)


def _subject_matched_wrong_trial_indices(
    subject_ids: np.ndarray,
    trial_ids: np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    """For each window, pick a wrong-trial index from the same subject when available."""
    n = len(subject_ids)
    out = np.empty(n, dtype=np.int64)
    for i in range(n):
        same_subj_diff_trial = np.flatnonzero(
            (subject_ids == subject_ids[i]) & (trial_ids != trial_ids[i])
        )
        if len(same_subj_diff_trial) > 0:
            out[i] = int(rng.choice(same_subj_diff_trial))
        else:
            diff_trial = np.flatnonzero(trial_ids != trial_ids[i])
            if len(diff_trial) > 0:
                out[i] = int(rng.choice(diff_trial))
            else:
                out[i] = (i + 1) % n
    return out


def _render_window_metrics(
    streams: dict[str, np.ndarray],
    target_source_id: str,
    target_gains_lin: dict[str, float],
    *,
    sample_rate_hz: int = 16000,
    mix_reference_k: float = 4.0,
    safety_peak: float = 0.95,
) -> dict[str, float]:
    """Compute SI-SDR, TIR, and delta gains vs neutral (0 dB) mix for one window."""
    sids = list(streams.keys())
    k_ref = max(float(mix_reference_k), 1.0)
    peak = float(min(safety_peak, 0.95))

    tgt_sig = np.asarray(streams[target_source_id], dtype=np.float64)
    intf_base = np.zeros_like(tgt_sig)
    intf_proc = np.zeros_like(tgt_sig)

    for sid in sids:
        sig = np.asarray(streams[sid], dtype=np.float64)
        g = float(target_gains_lin.get(sid, 1.0))
        if sid == target_source_id:
            tgt_proc = g * sig
        else:
            intf_base += sig
            intf_proc += g * sig

    mix_base = (tgt_sig + intf_base) / k_ref
    mix_proc = (tgt_proc + intf_proc) / k_ref
    out_base = peak * np.tanh(mix_base / peak)
    out_proc = peak * np.tanh(mix_proc / peak)

    si_sdr_base = compute_si_sdr_db(out_base, tgt_sig)
    si_sdr_proc = compute_si_sdr_db(out_proc, tgt_sig)
    tir_base = compute_target_to_interference_ratio_db(tgt_sig / k_ref, intf_base / k_ref)
    tir_proc = compute_target_to_interference_ratio_db(tgt_proc / k_ref, intf_proc / k_ref)

    return {
        "si_sdr_db": float(si_sdr_proc),
        "si_sdr_base_db": float(si_sdr_base),
        "si_sdr_gain_db": float(si_sdr_proc - si_sdr_base),
        "tir_db": float(tir_proc),
        "tir_base_db": float(tir_base),
        "tir_gain_db": float(tir_proc - tir_base),
        "max_output_peak": float(np.max(np.abs(out_proc))),
        "clipping_rate": float(np.mean(np.abs(mix_proc) > peak)),
        "sample_rate_hz": float(sample_rate_hz),
    }


def _oracle_probs(k: int, target_idx: int, p_target: float = 0.97) -> np.ndarray:
    if k < 2:
        return np.ones(max(k, 1), dtype=np.float64)
    p = np.full(k, (1.0 - p_target) / float(k - 1), dtype=np.float64)
    p[target_idx] = p_target
    return p


def _steady_state_controller_gains(
    probs: np.ndarray,
    source_ids: list[str],
    controller_mode: str,
    n_steps: int = 8,
    delta_t: float = 1.0,
) -> dict[str, float]:
    cfg = AudioControllerConfig(
        n_candidates=len(source_ids),
        mix_reference_k=4.0,
        safety_peak=0.95,
        hysteresis_updates=1,
    )
    ctrl = make_audio_controller(controller_mode, cfg)
    res: dict[str, Any] = {}
    for _ in range(n_steps):
        res = ctrl.update_attention(probs, delta_t=delta_t, source_ids=source_ids)
    return {sid: float(res["target_gains_lin"][i]) for i, sid in enumerate(source_ids)}


def _build_synthetic_speech_streams(
    n_windows: int,
    k_cand: int,
    n_samples: int,
    rng: np.random.Generator,
    sample_rate_hz: int = 16000,
) -> list[dict[str, np.ndarray]]:
    """Build deterministic amplitude-modulated harmonic streams (CI smoke only)."""
    t = np.arange(n_samples, dtype=np.float64) / float(sample_rate_hz)
    all_streams: list[dict[str, np.ndarray]] = []
    for w in range(n_windows):
        win_streams: dict[str, np.ndarray] = {}
        for k in range(k_cand):
            sid = f"spk_{k}"
            f0 = 110.0 + 55.0 * k + rng.uniform(-8.0, 8.0)
            mod_f = 3.0 + 1.1 * k + rng.uniform(-0.3, 0.3)
            phase = rng.uniform(0.0, 2.0 * np.pi)
            mod_phase = rng.uniform(0.0, 2.0 * np.pi)
            carrier = (
                0.55 * np.sin(2.0 * np.pi * f0 * t + phase)
                + 0.25 * np.sin(2.0 * np.pi * (2.0 * f0) * t + 0.7 * phase)
                + 0.12 * rng.standard_normal(n_samples)
            )
            env = 0.55 + 0.45 * np.sin(2.0 * np.pi * mod_f * t + mod_phase)
            sig = env * carrier
            # RMS-normalize each speaker to ~0.18 so 4-speaker mix stays comfortably below 0.95
            rms = float(np.sqrt(np.mean(sig ** 2)) + 1e-12)
            win_streams[sid] = (sig * (0.18 / rms)).astype(np.float32)
        all_streams.append(win_streams)
    return all_streams


def build_synthetic_smoke_bundle(
    *,
    seed: int = 42,
    n_windows: int = 48,
    n_subjects: int = 4,
    k_cand: int = 4,
    sample_rate_hz: int = 16000,
    window_sec: float = 0.5,
) -> dict[str, Any]:
    """Build synthetic CI-only fixture exercising every Stage 1-4 component."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    # Small RefCAADModel for Zero-EEG coupling invariance check
    ref_model = RefCAADModel(
        n_eeg_ch=8,
        D_common=8,
        D_eeg=8,
        layers=3,
        dropout=0.0,
        norm_mode="step_layer",
        direction="centred",
    ).eval()

    # DynamicCandidateAADNet (no fixed spatial heads)
    dyn_model = DynamicCandidateAADNet(
        rel_dim=len(CANDIDATE_REL_FEATURE_NAMES),
        use_imu_encoder=True,
        imu_embed_dim=8,
        hidden_dim=16,
        dropout=0.0,
    ).eval()

    t_ref = 64
    eeg_sample = torch.randn(4, t_ref, 8)
    audio_sample = [torch.randn(4, t_ref, 1) for _ in range(k_cand)]

    # Matched window-level synthetic dataset
    subject_ids = np.array([f"S{(i % n_subjects):02d}" for i in range(n_windows)])
    trial_ids = np.array([f"T{(i // n_subjects):03d}" for i in range(n_windows)])
    target_idx = rng.integers(0, k_cand, size=n_windows)
    source_ids_per_win = [[f"spk_{k}" for k in range(k_cand)] for _ in range(n_windows)]

    # Simulated pure couple_logits with realistic matched SNR (CI smoke only)
    ea_logits_np = rng.normal(0.0, 0.7, size=(n_windows, k_cand)).astype(np.float32)
    for i in range(n_windows):
        ea_logits_np[i, target_idx[i]] += 2.6
    ea_logits_np -= ea_logits_np.mean(axis=1, keepdims=True)
    ea_logits = torch.from_numpy(ea_logits_np)

    # Build headset-frame candidate directions & gaze pointing at target
    az = torch.tensor(MAESTRO_SPEAKER_AZIMUTH_DEG[:k_cand], dtype=torch.float32)
    cand_dir_base = azimuth_deg_to_head_unit_vec(az)  # (K, 3)
    cand_dir = cand_dir_base.unsqueeze(0).expand(n_windows, k_cand, 3).contiguous()
    t_geom = 32
    gaze_dir = torch.zeros(n_windows, t_geom, 3, dtype=torch.float32)
    for i in range(n_windows):
        gaze_dir[i] = cand_dir_base[int(target_idx[i])].unsqueeze(0)
    gaze_valid = torch.ones(n_windows, t_geom, dtype=torch.float32)
    doa_conf = torch.ones(n_windows, k_cand, dtype=torch.float32)
    imu_gyro = torch.zeros(n_windows, t_geom, 3, dtype=torch.float32)
    imu_acc = torch.zeros(n_windows, t_geom, 3, dtype=torch.float32)
    imu_valid = torch.ones(n_windows, t_geom, dtype=torch.float32)
    cand_mask = torch.ones(n_windows, k_cand, dtype=torch.bool)

    rel_feats = compute_candidate_relative_features(
        gaze_dir,
        gaze_valid,
        cand_dir,
        doa_conf,
        imu_gyro_head=imu_gyro,
        imu_acc_head=imu_acc,
        imu_valid=imu_valid,
        cand_mask=cand_mask,
    )

    n_samples = max(int(round(window_sec * sample_rate_hz)), 1600)
    streams = _build_synthetic_speech_streams(n_windows, k_cand, n_samples, rng, sample_rate_hz)

    return {
        "mode": "synthetic_smoke",
        "is_real_audio": False,
        "data_label": SYNTHETIC_LABEL,
        "split": "synthetic_smoke",
        "ref_model": ref_model,
        "dyn_model": dyn_model,
        "eeg_sample": eeg_sample,
        "audio_sample": audio_sample,
        "ea_logits": ea_logits,
        "rel_feats": rel_feats,
        "cand_mask": cand_mask,
        "cand_dir": cand_dir,
        "gaze_dir": gaze_dir,
        "gaze_valid": gaze_valid,
        "doa_conf": doa_conf,
        "imu_gyro": imu_gyro,
        "imu_acc": imu_acc,
        "imu_valid": imu_valid,
        "subject_ids": subject_ids,
        "trial_ids": trial_ids,
        "target_idx": target_idx,
        "source_ids": source_ids_per_win,
        "streams": streams,
        "sample_rate_hz": sample_rate_hz,
    }


def _load_flac_trial_segments(
    audio_dir: Path,
    *,
    k_cand: int,
    n_windows: int,
    min_segments: int = 60,
) -> tuple[list[dict[str, np.ndarray]], int]:
    """Load real MAESTRO .flac 4-speaker tracks across 1+ trial dirs via soundfile."""
    import math
    import soundfile as sf

    all_flacs = sorted(Path(audio_dir).rglob("*.flac"))
    if not all_flacs:
        raise FileNotFoundError(f"No .flac files found under {audio_dir}")

    by_dir: dict[Path, list[Path]] = {}
    for fp in all_flacs:
        by_dir.setdefault(fp.parent, []).append(fp)
    trial_dirs = [sorted(v)[:k_cand] for v in by_dir.values() if len(v) >= k_cand]
    if not trial_dirs:
        if len(all_flacs) < k_cand:
            raise FileNotFoundError(f"Expected >= {k_cand} .flac files in {audio_dir}, found {len(all_flacs)}")
        trial_dirs = [all_flacs[:k_cand]]

    streams: list[dict[str, np.ndarray]] = []
    sr_real = 16000
    target_segs = max(min_segments, min(n_windows, 120))
    per_trial = max(1, math.ceil(target_segs / len(trial_dirs)))

    for t_files in trial_dirs:
        loaded_tracks: list[np.ndarray] = []
        for fp in t_files:
            wav, sr_i = sf.read(str(fp), dtype="float32", always_2d=False)
            if wav.ndim > 1:
                wav = wav.mean(axis=1)
            sr_real = int(sr_i)
            loaded_tracks.append(wav.astype(np.float32))
        min_len = min(len(w) for w in loaded_tracks)
        seg_len = min(min_len, sr_real * 2)  # 2 s per segment
        n_possible = max(1, min_len // seg_len)
        if len(trial_dirs) == 1 and n_possible < target_segs and min_len > seg_len:
            stride = max(1, (min_len - seg_len) // max(1, target_segs - 1))
            starts = list(range(0, min_len - seg_len + 1, stride))[:target_segs]
        else:
            starts = [wi * seg_len for wi in range(min(per_trial, n_possible))]
        for start in starts:
            streams.append({f"spk_{k}": loaded_tracks[k][start : start + seg_len] for k in range(k_cand)})
            if len(streams) >= target_segs:
                break
        if len(streams) >= target_segs:
            break
    return streams, sr_real


def load_real_controls_bundle(
    *,
    ea_logits_npz: Path,
    audio_dir: Path | None,
    split: str,
    selector_ckpt: Path | None = None,
    gaze_cache_npz: Path | None = None,
    imu_seq_npz: Path | None = None,
) -> dict[str, Any]:
    """Load external real-data artifacts for Stage 5 negative controls.

    Fails cleanly if artifacts are missing (never silently substitutes synthetic data).
    """
    if not ea_logits_npz.exists():
        raise FileNotFoundError(
            f"Missing pure couple_logits artifact: {ea_logits_npz}. "
            "Run Stage 1 (scripts/64_extract_pure_h1b_couple_logits.py) on Kaggle checkpoints "
            "or pass --synthetic-smoke for local CI verification only."
        )
    if audio_dir is not None and not audio_dir.exists():
        raise FileNotFoundError(f"Missing real-audio directory: {audio_dir}")

    data = np.load(ea_logits_npz, allow_pickle=True)
    required = ("ea_logits", "target_idx", "subject_ids", "trial_ids")
    missing = [k for k in required if k not in data]
    if missing:
        raise ValueError(f"{ea_logits_npz} missing required keys {missing}; found {list(data.keys())}")

    ea_logits = torch.from_numpy(np.asarray(data["ea_logits"], dtype=np.float32))
    n_windows, k_cand = ea_logits.shape
    target_idx = np.asarray(data["target_idx"], dtype=np.int64)
    subject_ids = np.asarray(data["subject_ids"])
    trial_ids = np.asarray(data["trial_ids"])
    cand_mask = (
        torch.from_numpy(np.asarray(data["cand_mask"], dtype=bool))
        if "cand_mask" in data
        else torch.ones(n_windows, k_cand, dtype=torch.bool)
    )
    if "rel_feats" in data:
        rel_feats = torch.from_numpy(np.asarray(data["rel_feats"], dtype=np.float32))
    elif gaze_cache_npz is not None:
        if not gaze_cache_npz.exists():
            raise FileNotFoundError(f"Missing gaze cache: {gaze_cache_npz}")
        from src.data.imu_sequence_builder import ACC_SCALE_MPS2, FAST_CHANNELS, GYRO_SCALE_DPS, SLOW_CHANNELS
        from src.preprocessing.candidate_relative_geometry import (
            MAESTRO_SPEAKER_AZIMUTH_DEG,
            azimuth_deg_to_head_unit_vec,
            extract_headset_gaze_unit_vectors,
        )
        from src.preprocessing.gaze_preprocessing import TARGET_FS

        with np.load(gaze_cache_npz, allow_pickle=False) as zg:
            seq_causal = zg["seq_causal"][:n_windows].astype(np.float32)
        g_unit, g_val = extract_headset_gaze_unit_vectors(seq_causal)
        cand_dirs = azimuth_deg_to_head_unit_vec(np.array(MAESTRO_SPEAKER_AZIMUTH_DEG[:k_cand], dtype=np.float32))
        c_dirs_b = np.broadcast_to(cand_dirs[None, :, :], (n_windows, k_cand, 3)).copy()
        doa_c = np.ones((n_windows, k_cand), dtype=np.float32)
        imu_gyro_rad = imu_acc_mps2 = imu_valid = None
        if imu_seq_npz is not None and imu_seq_npz.exists():
            f_idx = {c: i for i, c in enumerate(FAST_CHANNELS)}
            s_idx = {c: i for i, c in enumerate(SLOW_CHANNELS)}
            with np.load(imu_seq_npz, allow_pickle=False) as zi:
                slow_a = zi["slow" if "slow" in zi.files else "slow_w"][:n_windows].astype(np.float32)
                fast_a = zi["fast" if "fast" in zi.files else "fast_w"][:n_windows].astype(np.float32)
                has_imu = zi["has_imu"][:n_windows].astype(bool)
            imu_gyro_rad = np.deg2rad(fast_a[:, :, [f_idx["gx_corr_s"], f_idx["gy_corr_s"], f_idx["gz_corr_s"]]] * float(GYRO_SCALE_DPS)).astype(np.float32)
            imu_acc_mps2 = (fast_a[:, :, [f_idx["acc_dyn_x_s"], f_idx["acc_dyn_y_s"], f_idx["acc_dyn_z_s"]]] * float(ACC_SCALE_MPS2)).astype(np.float32)
            imu_valid = (slow_a[:, :, s_idx["sample_valid"]] > 0.5).astype(np.float32)
            imu_valid[~has_imu] = 0.0
        rel_feats = compute_candidate_relative_features(
            torch.from_numpy(g_unit),
            torch.from_numpy(g_val.astype(np.float32)),
            torch.from_numpy(c_dirs_b),
            torch.from_numpy(doa_c),
            imu_gyro_head=torch.from_numpy(imu_gyro_rad) if imu_gyro_rad is not None else None,
            imu_acc_head=torch.from_numpy(imu_acc_mps2) if imu_acc_mps2 is not None else None,
            imu_valid=torch.from_numpy(imu_valid) if imu_valid is not None else None,
            fs=TARGET_FS,
        )
    else:
        rel_feats = torch.zeros(n_windows, k_cand, len(CANDIDATE_REL_FEATURE_NAMES), dtype=torch.float32)
    source_ids = [[f"spk_{k}" for k in range(k_cand)] for _ in range(n_windows)]

    ref_model = RefCAADModel(
        n_eeg_ch=61,
        D_common=16,
        D_eeg=16,
        layers=5,
        dropout=0.0,
        norm_mode="step_layer",
        direction="centred",
    ).eval()
    if selector_ckpt is not None:
        if not selector_ckpt.exists():
            raise FileNotFoundError(f"Missing selector checkpoint: {selector_ckpt}")
        sd = torch.load(selector_ckpt, map_location="cpu", weights_only=True)
        if isinstance(sd, dict) and "state_dict" in sd:
            sd = sd["state_dict"]
        imu_w = sd.get("imu_scorer.0.weight") if isinstance(sd, dict) else None
        in_imu = int(imu_w.shape[1]) if imu_w is not None else 7
        use_imu_enc = bool(in_imu in (23, 25))
        rel_dim = 16 if in_imu in (9, 25) or int(rel_feats.shape[-1]) >= 16 else 14
        dyn_model = DynamicCandidateAADNet(rel_dim=rel_dim, use_imu_encoder=use_imu_enc, dropout=0.0)
        dyn_model.load_state_dict(sd, strict=False)
        dyn_model.eval()
    else:
        dyn_model = DynamicCandidateAADNet(
            rel_dim=int(rel_feats.shape[-1]),
            use_imu_encoder=True,
            dropout=0.0,
        ).eval()

    if audio_dir is None:
        raise FileNotFoundError(
            "Real-audio evaluation requires --audio-dir pointing to MAESTRO per-speaker .flac tracks "
            "(or pass --synthetic-smoke for local CI verification only)."
        )
    streams, sr_real = _load_flac_trial_segments(audio_dir, k_cand=k_cand, n_windows=n_windows, min_segments=60)
    n_audio_wins = len(streams)
    if n_audio_wins < n_windows:
        ea_logits = ea_logits[:n_audio_wins]
        rel_feats = rel_feats[:n_audio_wins]
        cand_mask = cand_mask[:n_audio_wins]
        target_idx = target_idx[:n_audio_wins]
        subject_ids = subject_ids[:n_audio_wins]
        trial_ids = trial_ids[:n_audio_wins]
        source_ids = source_ids[:n_audio_wins]
        n_windows = n_audio_wins

    return {
        "mode": "real_audio",
        "is_real_audio": True,
        "data_label": f"maestro_real_audio_{split}",
        "split": split,
        "ref_model": ref_model,
        "dyn_model": dyn_model,
        "eeg_sample": torch.zeros(2, 64, 61),
        "audio_sample": [torch.randn(2, 64, 1) for _ in range(k_cand)],
        "ea_logits": ea_logits,
        "rel_feats": rel_feats,
        "cand_mask": cand_mask,
        "subject_ids": subject_ids,
        "trial_ids": trial_ids,
        "target_idx": target_idx,
        "source_ids": source_ids,
        "streams": streams,
        "sample_rate_hz": sr_real,
    }


@torch.no_grad()
def control_1_zero_eeg(bundle: dict[str, Any]) -> dict[str, Any]:
    """Control 1: eeg=0 -> couple_logits==0 <= 1e-6; selector falls back properly."""
    ref_model: RefCAADModel = bundle["ref_model"]
    dyn_model: DynamicCandidateAADNet = bundle["dyn_model"]

    eeg_zero = torch.zeros_like(bundle["eeg_sample"])
    couple_zero = ref_model.forward_candidate_coupling(eeg_zero, bundle["audio_sample"])
    max_abs_couple = float(couple_zero.abs().max().item())

    # DynamicCandidateAADNet with zero ea_logits and NO DOA -> exact uniform 1/K_t
    k_cand = int(bundle["ea_logits"].shape[1])
    ea_zero = torch.zeros((4, k_cand), dtype=torch.float32)
    rel_no_doa = bundle["rel_feats"][:4].clone()
    rel_no_doa[:, :, -3:] = 0.0  # gaze_conf=0, doa_conf=0, imu_conf=0
    mask_4 = bundle["cand_mask"][:4]
    out_no_doa = dyn_model(rel_feats=rel_no_doa, ea_logits=ea_zero, cand_mask=mask_4)
    expected_unif = mask_4.float() / mask_4.float().sum(dim=1, keepdim=True).clamp(min=1.0)
    max_unif_err = float((out_no_doa["probs"] - expected_unif).abs().max().item())

    # With gaze+DOA present and zero EEG -> selector falls back to gaze/IMU (alpha > 0, finite probs)
    rel_with_doa = bundle["rel_feats"][:4].clone()
    out_fallback = dyn_model(rel_feats=rel_with_doa, ea_logits=ea_zero, cand_mask=mask_4)
    alpha_gaze_max = float(out_fallback["alpha_gaze"].max().item())
    fallback_prob_sum_err = float((out_fallback["probs"].sum(dim=-1) - 1.0).abs().max().item())
    fallback_finite = bool(torch.isfinite(out_fallback["probs"]).all().item())

    passed = (
        max_abs_couple <= 1e-6
        and max_unif_err <= 1e-5
        and alpha_gaze_max > 0.0
        and fallback_prob_sum_err <= 1e-5
        and fallback_finite
    )
    return {
        "control_id": "zero_eeg",
        "name": "Zero EEG",
        "passed": passed,
        "gate": "max|couple_logits(0)| <= 1e-6; no_doa probs == 1/K_t; gaze/IMU fallback active",
        "metrics": {
            "max_abs_couple_logits": max_abs_couple,
            "max_no_doa_uniform_err": max_unif_err,
            "fallback_alpha_gaze_max": alpha_gaze_max,
            "fallback_prob_sum_err": fallback_prob_sum_err,
            "fallback_finite": fallback_finite,
        },
        "notes": "Zero EEG yields exact zero coupling via time-centred Pearson head; no_doa falls back to 1/K_t.",
    }


@torch.no_grad()
def control_2_shuffled_eeg(bundle: dict[str, Any], rng: np.random.Generator) -> dict[str, Any]:
    """Control 2: Trial/subject-matched wrong-trial EEG -> s_ea collapses to ~1/K_t."""
    ea_logits: torch.Tensor = bundle["ea_logits"]
    cand_mask: torch.Tensor = bundle["cand_mask"]
    target_idx: np.ndarray = bundle["target_idx"]
    subject_ids: np.ndarray = bundle["subject_ids"]
    trial_ids: np.ndarray = bundle["trial_ids"]
    dyn_model: DynamicCandidateAADNet = bundle["dyn_model"]

    n_win, k_cand = ea_logits.shape
    chance = 1.0 / float(k_cand)

    # Matched s_ea accuracy
    out_match = dyn_model(
        rel_feats=bundle["rel_feats"],
        ea_logits=ea_logits,
        cand_mask=cand_mask,
    )
    pred_match = out_match["s_ea"].argmax(dim=-1).numpy()
    acc_match = float(np.mean(pred_match == target_idx))

    # Wrong-trial EEG (same subject, different trial)
    wrong_idx = _subject_matched_wrong_trial_indices(subject_ids, trial_ids, rng)
    ea_shuffled = ea_logits[wrong_idx]
    out_shuf = dyn_model(
        rel_feats=bundle["rel_feats"],
        ea_logits=ea_shuffled,
        cand_mask=cand_mask,
    )
    pred_shuf = out_shuf["s_ea"].argmax(dim=-1).numpy()
    acc_shuf = float(np.mean(pred_shuf == target_idx))

    tol = max(0.18, 3.0 * float(np.sqrt(chance * (1.0 - chance) / max(n_win, 1))))
    passed = abs(acc_shuf - chance) <= tol and (acc_match - acc_shuf) > 0.15
    return {
        "control_id": "shuffled_eeg",
        "name": "Shuffled EEG",
        "passed": bool(passed),
        "gate": f"|s_ea_acc_shuffled - {chance:.3f}| <= {tol:.3f} and drop > 0.15",
        "metrics": {
            "n_windows": int(n_win),
            "chance": float(chance),
            "s_ea_acc_matched": acc_match,
            "s_ea_acc_shuffled": acc_shuf,
            "acc_drop": float(acc_match - acc_shuf),
            "tolerance": float(tol),
        },
        "notes": "Subject/trial-matched wrong-trial EEG collapses s_ea accuracy to chance.",
    }


@torch.no_grad()
def control_3_mismatched_eeg_audio(bundle: dict[str, Any], rng: np.random.Generator) -> dict[str, Any]:
    """Control 3: Permute audio candidate streams relative to EEG -> s_ea collapses to ~1/K_t."""
    ea_logits: torch.Tensor = bundle["ea_logits"]
    cand_mask: torch.Tensor = bundle["cand_mask"]
    target_idx: np.ndarray = bundle["target_idx"]
    dyn_model: DynamicCandidateAADNet = bundle["dyn_model"]

    n_win, k_cand = ea_logits.shape
    chance = 1.0 / float(k_cand)

    out_match = dyn_model(rel_feats=bundle["rel_feats"], ea_logits=ea_logits, cand_mask=cand_mask)
    acc_match = float(np.mean(out_match["s_ea"].argmax(dim=-1).numpy() == target_idx))

    # Random candidate permutation relative to EEG (expected accuracy ~ 1/K_t)
    # plus strict derangement (no fixed points; checks zero leakage).
    ea_mis = ea_logits.clone()
    ea_der = ea_logits.clone()
    for i in range(n_win):
        perm = rng.permutation(k_cand)
        ea_mis[i] = ea_logits[i, torch.from_numpy(perm)]
        der = _make_derangement(k_cand, rng)
        ea_der[i] = ea_logits[i, torch.from_numpy(der)]

    out_mis = dyn_model(rel_feats=bundle["rel_feats"], ea_logits=ea_mis, cand_mask=cand_mask)
    acc_mis = float(np.mean(out_mis["s_ea"].argmax(dim=-1).numpy() == target_idx))
    out_der = dyn_model(rel_feats=bundle["rel_feats"], ea_logits=ea_der, cand_mask=cand_mask)
    acc_der = float(np.mean(out_der["s_ea"].argmax(dim=-1).numpy() == target_idx))

    tol = max(0.18, 3.0 * float(np.sqrt(chance * (1.0 - chance) / max(n_win, 1))))
    passed = abs(acc_mis - chance) <= tol and (acc_match - acc_mis) > 0.25 and acc_der <= chance
    return {
        "control_id": "mismatched_eeg_audio",
        "name": "Mismatched EEG-Audio",
        "passed": bool(passed),
        "gate": f"|s_ea_acc_mismatched - {chance:.3f}| <= {tol:.3f}, drop > 0.25, deranged <= {chance:.3f}",
        "metrics": {
            "n_windows": int(n_win),
            "chance": float(chance),
            "s_ea_acc_matched": acc_match,
            "s_ea_acc_mismatched": acc_mis,
            "s_ea_acc_deranged": acc_der,
            "acc_drop": float(acc_match - acc_mis),
            "tolerance": float(tol),
        },
        "notes": "Per-window audio-candidate permutation collapses s_ea to chance (~1/K_t); derangement confirms no leakage.",
    }


def control_4_wrong_source_association(
    bundle: dict[str, Any],
    controller_mode: str,
) -> dict[str, Any]:
    """Control 4: Mis-map source_id -> stream_id and invert d_k -> SI-SDR / TIR gain < 0 dB."""
    streams_list: list[dict[str, np.ndarray]] = bundle["streams"]
    target_idx: np.ndarray = bundle["target_idx"]
    source_ids_all: list[list[str]] = bundle["source_ids"]
    sr: int = int(bundle["sample_rate_hz"])

    si_sdr_gains = []
    tir_gains = []
    for i, win_streams in enumerate(streams_list):
        sids = source_ids_all[i]
        k = len(sids)
        t_idx = int(target_idx[i])
        t_sid = sids[t_idx]
        p_oracle = _oracle_probs(k, t_idx, p_target=0.97)
        gains_by_sid = _steady_state_controller_gains(p_oracle, sids, controller_mode)

        # Mis-map source_id -> wrong stream_id via cyclic shift by +1
        wrong_gains_by_stream = {
            sids[(j + 1) % k]: gains_by_sid[sids[j]] for j in range(k)
        }
        m = _render_window_metrics(win_streams, t_sid, wrong_gains_by_stream, sample_rate_hz=sr)
        si_sdr_gains.append(m["si_sdr_gain_db"])
        tir_gains.append(m["tir_gain_db"])

    mean_si_sdr_gain = float(np.mean(si_sdr_gains))
    mean_tir_gain = float(np.mean(tir_gains))

    # Also verify direction inversion d_k -> -d_k flips gaze cosine alignment sign
    cos_flip_err = None
    if "cand_dir" in bundle and "gaze_dir" in bundle:
        rf_orig = compute_candidate_relative_features(
            bundle["gaze_dir"][:4],
            bundle["gaze_valid"][:4],
            bundle["cand_dir"][:4],
            bundle["doa_conf"][:4],
            cand_mask=bundle["cand_mask"][:4],
        )
        rf_inv = compute_candidate_relative_features(
            bundle["gaze_dir"][:4],
            bundle["gaze_valid"][:4],
            -bundle["cand_dir"][:4],
            bundle["doa_conf"][:4],
            cand_mask=bundle["cand_mask"][:4],
        )
        # Feature 0 is cos_align_mean
        cos_flip_err = float((rf_orig[:, :, 0] + rf_inv[:, :, 0]).abs().max().item())

    passed = (
        mean_si_sdr_gain < 0.0
        and mean_tir_gain < 0.0
        and (cos_flip_err is None or cos_flip_err <= 1e-5)
    )
    return {
        "control_id": "wrong_source_association",
        "name": "Wrong Source Association",
        "passed": bool(passed),
        "gate": "mean SI-SDR gain < 0 dB and mean TIR gain < 0 dB (d_k inversion flips cos_align)",
        "metrics": {
            "mean_si_sdr_gain_db": mean_si_sdr_gain,
            "mean_tir_gain_db": mean_tir_gain,
            "dir_inversion_cos_sum_max_err": cos_flip_err,
            "controller_mode": controller_mode,
        },
        "notes": "Cyclic source_id->stream_id mis-mapping boosts a competitor and degrades target metrics.",
    }


@torch.no_grad()
def control_5_random_candidate_ordering(
    bundle: dict[str, Any],
    controller_mode: str,
    rng: np.random.Generator,
) -> dict[str, Any]:
    """Control 5: Randomize candidate_index per window -> exact identical metrics (diff < 1e-5)."""
    dyn_model: DynamicCandidateAADNet = bundle["dyn_model"]
    ea_logits: torch.Tensor = bundle["ea_logits"]
    rel_feats: torch.Tensor = bundle["rel_feats"]
    cand_mask: torch.Tensor = bundle["cand_mask"]
    target_idx: np.ndarray = bundle["target_idx"]
    source_ids_all: list[list[str]] = bundle["source_ids"]
    streams_list: list[dict[str, np.ndarray]] = bundle["streams"]
    sr: int = int(bundle["sample_rate_hz"])

    n_win, k_cand = ea_logits.shape
    out_orig = dyn_model(rel_feats=rel_feats, ea_logits=ea_logits, cand_mask=cand_mask)
    probs_orig = out_orig["probs"].numpy()

    ea_perm = ea_logits.clone()
    rf_perm = rel_feats.clone()
    mask_perm = cand_mask.clone()
    perms = []
    for i in range(n_win):
        p = rng.permutation(k_cand)
        perms.append(p)
        p_t = torch.from_numpy(p)
        ea_perm[i] = ea_logits[i, p_t]
        rf_perm[i] = rel_feats[i, p_t]
        mask_perm[i] = cand_mask[i, p_t]

    out_perm = dyn_model(rel_feats=rf_perm, ea_logits=ea_perm, cand_mask=mask_perm)
    probs_perm_raw = out_perm["probs"].numpy()

    # Un-permute back to canonical source_id order
    probs_perm_aligned = np.empty_like(probs_orig)
    for i in range(n_win):
        inv = np.argsort(perms[i])
        probs_perm_aligned[i] = probs_perm_raw[i, inv]

    max_prob_diff = float(np.max(np.abs(probs_orig - probs_perm_aligned)))
    acc_orig = float(np.mean(np.argmax(probs_orig, axis=1) == target_idx))
    acc_perm = float(np.mean(np.argmax(probs_perm_aligned, axis=1) == target_idx))
    acc_diff = abs(acc_orig - acc_perm)

    si_sdr_diffs = []
    tir_diffs = []
    for i, win_streams in enumerate(streams_list):
        sids_orig = source_ids_all[i]
        sids_perm = [sids_orig[j] for j in perms[i]]
        t_sid = sids_orig[int(target_idx[i])]

        g_orig = _steady_state_controller_gains(probs_orig[i], sids_orig, controller_mode)
        g_perm = _steady_state_controller_gains(probs_perm_raw[i], sids_perm, controller_mode)

        m_orig = _render_window_metrics(win_streams, t_sid, g_orig, sample_rate_hz=sr)
        m_perm = _render_window_metrics(win_streams, t_sid, g_perm, sample_rate_hz=sr)
        si_sdr_diffs.append(abs(m_orig["si_sdr_gain_db"] - m_perm["si_sdr_gain_db"]))
        tir_diffs.append(abs(m_orig["tir_gain_db"] - m_perm["tir_gain_db"]))

    max_si_sdr_diff = float(np.max(si_sdr_diffs))
    max_tir_diff = float(np.max(tir_diffs))
    passed = (
        max_prob_diff < 1e-5
        and acc_diff < 1e-5
        and max_si_sdr_diff < 1e-5
        and max_tir_diff < 1e-5
    )
    return {
        "control_id": "random_candidate_ordering",
        "name": "Random Candidate Ordering",
        "passed": bool(passed),
        "gate": "max diff (probs, source_id acc, SI-SDR, TIR) < 1e-5",
        "metrics": {
            "max_prob_diff": max_prob_diff,
            "source_id_acc_orig": acc_orig,
            "source_id_acc_perm": acc_perm,
            "source_id_acc_diff": acc_diff,
            "max_si_sdr_gain_diff_db": max_si_sdr_diff,
            "max_tir_gain_diff_db": max_tir_diff,
            "controller_mode": controller_mode,
        },
        "notes": "Permutation-equivariant selector + source_id-keyed controller yield invariant outcomes.",
    }


@torch.no_grad()
def control_6_source_arrival_removal(
    bundle: dict[str, Any],
    rng: np.random.Generator,
) -> dict[str, Any]:
    """Control 6: K_t schedule 4 -> 3 -> 5 -> 2 across manager, model, HMM, controller, renderer."""
    k_max = 6
    schedule = [
        (["spk_0", "spk_1", "spk_2", "spk_3"], "spk_1"),            # K=4
        (["spk_0", "spk_1", "spk_3"], "spk_1"),                     # K=3 (spk_2 leaves)
        (["spk_0", "spk_1", "spk_3", "spk_4", "spk_5"], "spk_4"),   # K=5 (spk_4, spk_5 arrive)
        (["spk_1", "spk_4"], "spk_4"),                              # K=2 (3 speakers leave)
    ]

    mgr = AudioSourceManager(
        AudioSourceManagerConfig(
            k_max=k_max,
            confirm_hits=1,
            max_coast_sec=0.0,
            include_tentative_in_candidates=True,
        )
    )
    hmm = CausalTemporalAttentionFilter(k_max=k_max, mode="hmm", dt_sec=1.0)
    ctrl = make_audio_controller(
        "B_heintz",
        AudioControllerConfig(n_candidates=4, mix_reference_k=4.0, safety_peak=0.95, gain_ramp_sec=0.05),
    )
    renderer = StreamMixerRenderer(
        RendererConfig(sample_rate_hz=16000, gain_ramp_sec=0.05, mix_reference_k=4.0, safety_peak=0.95)
    )
    dyn_model: DynamicCandidateAADNet = bundle["dyn_model"]

    az_pool = np.linspace(-70.0, 70.0, 6)
    dir_pool = {f"spk_{i}": azimuth_deg_to_head_unit_vec(np.array(az_pool[i])) for i in range(6)}

    sr = 16000
    hop_n = 4000  # 0.25 s
    max_model_sum_err = 0.0
    max_hmm_sum_err = 0.0
    max_inactive_prob = 0.0
    max_sample_jump = 0.0
    max_heintz_delta_sum_err = 0.0
    k_seen: list[int] = []
    all_finite = True

    prev_tail: float | None = None
    for step_idx, (active_sids, target_sid) in enumerate(schedule):
        t = float(step_idx + 1)
        k_t = len(active_sids)
        k_seen.append(k_t)

        dets = [
            SourceDetection(direction=dir_pool[sid], stream_id=sid, source_id=sid, confidence=1.0)
            for sid in active_sids
        ]
        mgr.update(dets, t=t)
        c_arr = mgr.candidate_arrays(t=t)
        mask_np = np.asarray(c_arr["cand_mask"], dtype=bool)
        if int(mask_np.sum()) != k_t:
            raise AssertionError(f"Expected {k_t} active slots, got {int(mask_np.sum())}")

        # DynamicCandidateAADNet forward with variable cand_mask
        mask_t = torch.from_numpy(mask_np).unsqueeze(0)
        rf_t = torch.zeros((1, k_max, len(CANDIDATE_REL_FEATURE_NAMES)), dtype=torch.float32)
        ea_t = torch.zeros((1, k_max), dtype=torch.float32)
        for slot, sid in enumerate(c_arr["source_ids"]):
            if sid == target_sid:
                ea_t[0, slot] = 2.0
        out = dyn_model(rel_feats=rf_t, ea_logits=ea_t, cand_mask=mask_t)
        p_model = out["probs"][0].numpy()
        max_model_sum_err = max(max_model_sum_err, abs(float(np.sum(p_model)) - 1.0))
        max_inactive_prob = max(max_inactive_prob, float(np.max(np.abs(p_model[~mask_np]))))

        # HMM filter birth/death renormalization
        p_hmm = hmm.step(ea_t[0].numpy(), active=mask_np)
        max_hmm_sum_err = max(max_hmm_sum_err, abs(float(np.sum(p_hmm)) - 1.0))
        max_inactive_prob = max(max_inactive_prob, float(np.max(np.abs(p_hmm[~mask_np]))))

        # Controller B (1/K_t adaptation: sum(p_k - 1/K_t) == 0)
        slot_sids = [c_arr["source_ids"][s] for s in np.flatnonzero(mask_np)]
        slot_probs = p_hmm[mask_np]
        slot_probs = slot_probs / np.sum(slot_probs)
        max_heintz_delta_sum_err = max(
            max_heintz_delta_sum_err,
            abs(float(np.sum(slot_probs - 1.0 / float(k_t)))),
        )
        ctrl_out = ctrl.update_attention(slot_probs, delta_t=1.0, source_ids=slot_sids)
        gains = {sid: float(ctrl_out["target_gains_lin"][i]) for i, sid in enumerate(slot_sids)}

        # Render smooth audio across transition
        tt = np.arange(hop_n, dtype=np.float64) / float(sr)
        frame_streams = {
            sid: (0.15 * np.sin(2.0 * np.pi * (150.0 + 40.0 * idx) * tt)).astype(np.float32)
            for idx, sid in enumerate(slot_sids)
        }
        y = renderer.render(frame_streams, gains)
        if not np.all(np.isfinite(y)):
            all_finite = False
        if prev_tail is not None:
            max_sample_jump = max(max_sample_jump, abs(float(y[0]) - prev_tail))
        prev_tail = float(y[-1])

    tel = renderer.get_telemetry()
    passed = (
        k_seen == [4, 3, 5, 2]
        and all_finite
        and max_model_sum_err <= 1e-5
        and max_hmm_sum_err <= 1e-5
        and max_inactive_prob <= 1e-6
        and max_heintz_delta_sum_err <= 1e-6
        and max_sample_jump < 0.25
        and tel["clipping_rate"] < 1e-3
        and tel["max_output_peak"] <= 0.95
    )
    return {
        "control_id": "source_arrival_removal",
        "name": "Source Arrival / Removal",
        "passed": bool(passed),
        "gate": "K_t 4->3->5->2 without crash/NaN; sum(probs)==1; smooth ramp; 1/K_t adapts",
        "metrics": {
            "k_schedule": k_seen,
            "all_finite": all_finite,
            "max_model_prob_sum_err": float(max_model_sum_err),
            "max_hmm_prob_sum_err": float(max_hmm_sum_err),
            "max_inactive_prob": float(max_inactive_prob),
            "max_heintz_delta_sum_err": float(max_heintz_delta_sum_err),
            "max_boundary_sample_jump": float(max_sample_jump),
            "clipping_rate": float(tel["clipping_rate"]),
            "max_output_peak": float(tel["max_output_peak"]),
        },
        "notes": "Lifecycle, cand_mask, HMM birth/death, Heintz 1/K_t centering, and fixed-headroom mixer stayed stable.",
    }


def control_7_random_gain(
    bundle: dict[str, Any],
    rng: np.random.Generator,
    oracle_tir_gain_db: float | None = None,
) -> dict[str, Any]:
    """Control 7: Uniform random gains in [-6, +4] dB -> TIR gain ~ 0 dB null floor."""
    streams_list: list[dict[str, np.ndarray]] = bundle["streams"]
    target_idx: np.ndarray = bundle["target_idx"]
    source_ids_all: list[list[str]] = bundle["source_ids"]
    sr: int = int(bundle["sample_rate_hz"])

    tir_gains = []
    si_sdr_gains = []
    for i, win_streams in enumerate(streams_list):
        sids = source_ids_all[i]
        t_sid = sids[int(target_idx[i])]
        rand_db = rng.uniform(-6.0, 4.0, size=len(sids))
        gains = {sid: float(db_to_linear(rand_db[j])) for j, sid in enumerate(sids)}
        m = _render_window_metrics(win_streams, t_sid, gains, sample_rate_hz=sr)
        tir_gains.append(m["tir_gain_db"])
        si_sdr_gains.append(m["si_sdr_gain_db"])

    mean_tir_gain = float(np.mean(tir_gains))
    std_tir_gain = float(np.std(tir_gains))
    mean_si_sdr_gain = float(np.mean(si_sdr_gains))
    exceeds_oracle = oracle_tir_gain_db is not None and mean_tir_gain >= oracle_tir_gain_db
    passed = abs(mean_tir_gain) < 1.5 and not exceeds_oracle
    return {
        "control_id": "random_gain",
        "name": "Random Gain",
        "passed": bool(passed),
        "gate": "|mean TIR gain| < 1.5 dB null floor (and below oracle ceiling)",
        "metrics": {
            "mean_tir_gain_db": mean_tir_gain,
            "std_tir_gain_db": std_tir_gain,
            "mean_si_sdr_gain_db": mean_si_sdr_gain,
            "gain_range_db": [-6.0, 4.0],
        },
        "notes": "Uniform random gains in [-6, +4] dB establish the ~0 dB null audio floor.",
    }


def control_8_oracle_selection(
    bundle: dict[str, Any],
    controller_mode: str,
) -> dict[str, Any]:
    """Control 8: Ground-truth p_k = 0.97 -> upper-bound SI-SDR / TIR ceiling."""
    streams_list: list[dict[str, np.ndarray]] = bundle["streams"]
    target_idx: np.ndarray = bundle["target_idx"]
    source_ids_all: list[list[str]] = bundle["source_ids"]
    sr: int = int(bundle["sample_rate_hz"])

    si_sdr_gains = []
    tir_gains = []
    max_peak = 0.0
    max_clip = 0.0
    for i, win_streams in enumerate(streams_list):
        sids = source_ids_all[i]
        t_idx = int(target_idx[i])
        t_sid = sids[t_idx]
        p_oracle = _oracle_probs(len(sids), t_idx, p_target=0.97)
        gains = _steady_state_controller_gains(p_oracle, sids, controller_mode)
        m = _render_window_metrics(win_streams, t_sid, gains, sample_rate_hz=sr)
        si_sdr_gains.append(m["si_sdr_gain_db"])
        tir_gains.append(m["tir_gain_db"])
        max_peak = max(max_peak, m["max_output_peak"])
        max_clip = max(max_clip, m["clipping_rate"])

    mean_si_sdr_gain = float(np.mean(si_sdr_gains))
    mean_tir_gain = float(np.mean(tir_gains))
    passed = mean_si_sdr_gain > 0.0 and mean_tir_gain > 0.0 and max_peak <= 0.95 and max_clip < 1e-3
    return {
        "control_id": "oracle_selection",
        "name": "Oracle Selection",
        "passed": bool(passed),
        "gate": "mean SI-SDR gain > 0 dB, mean TIR gain > 0 dB, max_peak <= 0.95, clipping < 1e-3",
        "metrics": {
            "oracle_p_target": 0.97,
            "mean_si_sdr_gain_db": mean_si_sdr_gain,
            "mean_tir_gain_db": mean_tir_gain,
            "max_output_peak": float(max_peak),
            "max_clipping_rate": float(max_clip),
            "controller_mode": controller_mode,
        },
        "notes": "Ground-truth p_k=0.97 establishes upper-bound Topology A ceiling.",
    }


def run_all_negative_controls(
    bundle: dict[str, Any],
    *,
    controller_mode: str = "A_conf",
    seed: int = 42,
) -> dict[str, Any]:
    """Execute all 8 mandatory negative controls and return a JSON-serializable summary."""
    rng = np.random.default_rng(seed)

    c1 = control_1_zero_eeg(bundle)
    c2 = control_2_shuffled_eeg(bundle, rng)
    c3 = control_3_mismatched_eeg_audio(bundle, rng)
    c4 = control_4_wrong_source_association(bundle, controller_mode)
    c5 = control_5_random_candidate_ordering(bundle, controller_mode, rng)
    c6 = control_6_source_arrival_removal(bundle, rng)
    c8 = control_8_oracle_selection(bundle, controller_mode)
    c7 = control_7_random_gain(bundle, rng, oracle_tir_gain_db=c8["metrics"]["mean_tir_gain_db"])

    controls = [c1, c2, c3, c4, c5, c6, c7, c8]
    all_passed = all(c["passed"] for c in controls)

    return {
        "schema_version": "1.0",
        "mode": bundle["mode"],
        "is_real_audio": bool(bundle["is_real_audio"]),
        "data_label": bundle["data_label"],
        "split": bundle["split"],
        "controller_mode": controller_mode,
        "seed": int(seed),
        "n_windows": int(bundle["ea_logits"].shape[0]),
        "all_passed": bool(all_passed),
        "n_passed": int(sum(1 for c in controls if c["passed"])),
        "n_controls": len(controls),
        "controls": controls,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    }


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Stage 5: 8-Control Negative-Control Suite for Dynamic AAD.")
    p.add_argument(
        "--synthetic-smoke",
        action="store_true",
        help="Run on synthetic CI fixtures ONLY (strictly labelled synthetic_smoke; never report as real performance).",
    )
    p.add_argument("--ea-logits-npz", type=Path, default=None, help="Path to Stage 1 pure couple_logits .npz.")
    p.add_argument("--audio-dir", type=Path, default=None, help="Path to real MAESTRO per-speaker .flac tracks.")
    p.add_argument("--selector-ckpt", type=Path, default=None, help="Trained DynamicCandidateAADNet checkpoint.")
    p.add_argument("--gaze-cache-npz", type=Path, default=None, help="Optional stage3_8_gaze_cache.npz to compute real rel_feats.")
    p.add_argument("--imu-seq-npz", type=Path, default=None, help="Optional imu_seq_64hz_v1.npz to compute real rel_feats.")
    p.add_argument("--split", type=str, default="outer_test_20", help="Evaluation split name.")
    p.add_argument(
        "--controller",
        type=str,
        default="A_conf",
        choices=("A_conf", "B_heintz", "C_hybrid"),
        help="Audio controller mode.",
    )
    p.add_argument("--n-windows", type=int, default=48, help="Number of windows in --synthetic-smoke mode.")
    p.add_argument("--seed", type=int, default=42, help="Random seed.")
    p.add_argument("--output-json", type=Path, default=None, help="Optional path to write JSON summary.")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    if args.synthetic_smoke:
        bundle = build_synthetic_smoke_bundle(seed=args.seed, n_windows=args.n_windows)
    else:
        if args.ea_logits_npz is None:
            print(
                "ERROR: Provide --ea-logits-npz and --audio-dir for real-audio Stage 5 controls, "
                "or pass --synthetic-smoke for local CI verification only.",
                file=sys.stderr,
            )
            return 2
        bundle = load_real_controls_bundle(
            ea_logits_npz=args.ea_logits_npz,
            audio_dir=args.audio_dir,
            split=args.split,
            selector_ckpt=args.selector_ckpt,
            gaze_cache_npz=args.gaze_cache_npz,
            imu_seq_npz=args.imu_seq_npz,
        )

    summary = run_all_negative_controls(bundle, controller_mode=args.controller, seed=args.seed)
    text = json.dumps(summary, indent=2)
    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(text + "\n", encoding="utf-8")

    tag = "SYNTHETIC_SMOKE (CI ONLY)" if not summary["is_real_audio"] else f"REAL_AUDIO ({summary['split']})"
    print(f"[Stage 5 Controls] {tag} | controller={summary['controller_mode']} | {summary['n_passed']}/{summary['n_controls']} passed")
    for c in summary["controls"]:
        status = "PASS" if c["passed"] else "FAIL"
        print(f"  [{status}] {c['control_id']}: {c['name']}")
    return 0 if summary["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
