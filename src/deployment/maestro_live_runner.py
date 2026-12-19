"""Real-Time 1.0x MAESTRO End-to-End Live Runner for the AAD Visualizer Server.

Streams raw MAESTRO trial data (500 Hz EEG, ~50 Hz Tobii Gaze, ~120 Hz IMU, 16 kHz 4-ch FLAC)
tick-by-tick (20 ms frames @ 1.0x real time) through:
  - `VirtualHeadsetArray` (2-mic L/R mixture) + `CausalGCCPhatDOA` (real 2-mic SRP-PHAT DOA)
  - `sep_mode="oracle_streams"` (CPU-fast: clean 2 streams -> `StreamMixerRenderer` with real
    predicted `gains_db`) OR `sep_mode="sepformer"` (Kaggle GPU: `CausalOverlapNeuralSeparator`)
  - `RawDynamicAADPipeline` (`StatefulCausalEEGPreprocessor`, `StatefulCausalGammatonePreprocessor`,
    `StatefulCausalIMUPreprocessor` + `CausalVQF6D`, `CausalZOHGazeTracker`)
  - Fold-matched `RefCAADModel` (`s_ea`) + `DynamicCandidateAADNet` (`s_gaze`, `s_imu`, `probs`,
    `margin`, `gains_db`)

Exposes thread-safe `get_telemetry_frame()` (`TelemetryFrame v1`) and synchronized 16 kHz
`(seq, raw_mix, enhanced)` audio chunks for `/ws/maestro-audio`.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import importlib
import json
import math
import os
from pathlib import Path
import queue
import re
import threading
import time
from typing import Any, Callable
import wave

import numpy as np
import pandas as pd
import torch

from src.data.imu_sequence_builder import ACC_SCALE_MPS2, FAST_CHANNELS, GYRO_SCALE_DPS, SLOW_CHANNELS
from src.deployment.imu_streaming_preprocessor import TOBII_SENSOR_TO_BODY
from src.deployment.attention_switch_sim import build_spliced_switch_trial
from src.deployment.audio_renderer import MonoExtractionBoundary, RendererConfig, StreamMixerRenderer
from src.deployment.audio_source_manager import SourceDetection
from src.deployment.gcc_phat_doa import CausalGCCPhatDOA
from src.deployment.raw_realtime_pipeline import RawDynamicAADPipeline
from src.deployment.speech_vad import CausalStreamVAD, CausalStreamVADConfig
from src.deployment.stage3_6_streaming_runtime import (
    DynamicAADRuntimeConfig,
    DynamicAADStreamingRuntime,
)
from src.deployment.v2_ensemble_loader import (
    auto_discover_v2_paths,
    load_conformer_fold_models,
    load_switch_gru_fold_models,
    load_v2_fold_models,
    load_v3_unified_fold_models,
)
from src.deployment.virtual_mic_array import VirtualArrayConfig, VirtualHeadsetArray
from src.evaluation.melt_telemetry import MELTCollector
from src.models.dynamic_candidate_aad import DynamicCandidateAADNet
from src.models.ref_c_aad import RefCAADModel
from src.models.v3_unified_multimodal import (
    V3_HOP_FEATURE_DIM,
    _compute_ea_sharpness,
    build_v3_single_hop_features,
)

_FAST_IDX = {c: i for i, c in enumerate(FAST_CHANNELS)}
_SLOW_IDX = {c: i for i, c in enumerate(SLOW_CHANNELS)}

REPO_ROOT = Path(__file__).resolve().parents[2]
EEG_CH_NAMES = ["FC5", "T7", "CP5", "FC6", "T8", "CP6"]


def _safe_filename_token(val: str) -> str:
    """Replace Windows/POSIX path-invalid characters (`\\/:*?\"<>|`) with `_`."""
    return re.sub(r'[\\/:*?"<>|]+', "_", str(val)).strip("_") or "custom"


def _sanitize_json(obj: Any) -> Any:
    """Recursively replace non-finite floats (NaN/Inf) with 0.0 for strict JSON."""
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else 0.0
    if isinstance(obj, (np.floating,)):
        v = float(obj)
        return v if math.isfinite(v) else 0.0
    if isinstance(obj, dict):
        return {k: _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_sanitize_json(v) for v in obj]
    return obj
_MAESTRO_AZ_DEG = (-67.5, -22.5, 22.5, 67.5)


@dataclass
class MaestroDiscoveredPaths:
    h1b_dir: Path | None = None
    selector_dir: Path | None = None
    oof_npz: Path | None = None
    split_manifest: Path | None = None
    hf_root: Path | None = None
    go_ckpt_dir: Path | None = None
    cm_ckpt_dir: Path | None = None
    gru_ckpt_dir: Path | None = None
    conformer_ckpt_dir: Path | None = None
    v3_unified_ckpt_dir: Path | None = None


def auto_discover_maestro_paths(
    *,
    h1b_dir: Path | None = None,
    selector_dir: Path | None = None,
    oof_npz: Path | None = None,
    split_manifest: Path | None = None,
    hf_root: Path | None = None,
    go_ckpt_dir: Path | None = None,
    cm_ckpt_dir: Path | None = None,
    gru_ckpt_dir: Path | None = None,
    conformer_ckpt_dir: Path | None = None,
    v3_unified_ckpt_dir: Path | None = None,
    models_root: Path | None = None,
) -> MaestroDiscoveredPaths:
    """Auto-discover checkpoints, OOF npz, split manifest, and HF cache under `data_cache/models/`."""
    explicit_v1 = (
        (h1b_dir is not None or selector_dir is not None)
        and (go_ckpt_dir is None and cm_ckpt_dir is None and conformer_ckpt_dir is None and v3_unified_ckpt_dir is None)
    )
    explicit_v2 = (
        (go_ckpt_dir is not None or cm_ckpt_dir is not None or gru_ckpt_dir is not None)
        and (conformer_ckpt_dir is None and v3_unified_ckpt_dir is None)
    )
    m_root = models_root or (REPO_ROOT / "data_cache" / "models")
    d_root = REPO_ROOT / "data_cache"

    def _has_h1b(d: Path) -> bool:
        return d.is_dir() and any((d / f"fold_{i:02d}.pt").exists() or (d / f"fold_{i}.pt").exists() for i in range(5))

    def _has_sel(d: Path) -> bool:
        return d.is_dir() and any((d / f"dynamic_candidate_fold{i}.pt").exists() for i in range(5))

    if h1b_dir is None and m_root.exists():
        cands = [m_root / "h1b", m_root / "ref_caad", m_root]
        cands.extend(p.parent for p in sorted(m_root.rglob("fold_00.pt")))
        for cand in cands:
            if _has_h1b(cand):
                h1b_dir = cand
                break

    if selector_dir is None and m_root.exists():
        cands = [m_root / "selector", m_root / "dynamic_candidate", m_root]
        cands.extend(p.parent for p in sorted(m_root.rglob("dynamic_candidate_fold0.pt")))
        for cand in cands:
            if _has_sel(cand):
                selector_dir = cand
                break

    if oof_npz is None:
        for base in [m_root, d_root, REPO_ROOT / "results"]:
            if base.exists():
                for cand in sorted(base.rglob("*oof*.npz")) + sorted(base.rglob("*couple*.npz")):
                    try:
                        with np.load(str(cand), allow_pickle=False) as z:
                            if {"subjects", "trial_ids", "y_all"}.issubset(z.files):
                                oof_npz = cand
                                break
                    except Exception:
                        continue
                if oof_npz is not None:
                    break

    if split_manifest is None:
        for base in [m_root, d_root, REPO_ROOT / "configs", REPO_ROOT / "results"]:
            if base.exists():
                for cand in sorted(base.rglob("*split*manifest*.json")) + sorted(base.rglob("*folds*.json")):
                    try:
                        obj = json.loads(cand.read_text(encoding="utf-8"))
                        if isinstance(obj, dict) and "folds" in obj:
                            split_manifest = cand
                            break
                    except Exception:
                        continue
                if split_manifest is not None:
                    break

    if hf_root is None:
        for cand in [
            d_root / "hf_maestro_raw_cache",
            d_root / "maestro",
            REPO_ROOT / "hf_maestro_raw_cache",
        ]:
            if (cand / "data" / "eeg").exists():
                hf_root = cand
                break
        if hf_root is None:
            hf_root = d_root / "hf_maestro_raw_cache"

    if not explicit_v1:
        if explicit_v2:
            go_ckpt_dir, cm_ckpt_dir, gru_ckpt_dir = auto_discover_v2_paths(
                models_root=m_root,
                go_ckpt_dir=go_ckpt_dir,
                cm_ckpt_dir=cm_ckpt_dir,
                gru_ckpt_dir=gru_ckpt_dir,
            )
        else:
            go_ckpt_dir, cm_ckpt_dir, gru_ckpt_dir, conformer_ckpt_dir, v3_unified_ckpt_dir = auto_discover_v2_paths(
                models_root=m_root,
                go_ckpt_dir=go_ckpt_dir,
                cm_ckpt_dir=cm_ckpt_dir,
                gru_ckpt_dir=gru_ckpt_dir,
                conformer_ckpt_dir=conformer_ckpt_dir,
                v3_unified_ckpt_dir=v3_unified_ckpt_dir,
                include_v3=True,
            )

    return MaestroDiscoveredPaths(
        h1b_dir=h1b_dir,
        selector_dir=selector_dir,
        oof_npz=oof_npz,
        split_manifest=split_manifest,
        hf_root=hf_root,
        go_ckpt_dir=go_ckpt_dir,
        cm_ckpt_dir=cm_ckpt_dir,
        gru_ckpt_dir=gru_ckpt_dir,
        conformer_ckpt_dir=conformer_ckpt_dir,
        v3_unified_ckpt_dir=v3_unified_ckpt_dir,
    )


def load_fold_models(
    *,
    fold: int,
    h1b_ckpt_dir: Path,
    selector_ckpt_dir: Path,
) -> tuple[RefCAADModel, DynamicCandidateAADNet]:
    """Load fold-matched `RefCAADModel` and `DynamicCandidateAADNet` checkpoints."""
    s68 = importlib.import_module("scripts.68_batch_raw_realtime_eval")
    return s68._load_fold_models(
        fold=int(fold),
        h1b_ckpt_dir=Path(h1b_ckpt_dir),
        selector_ckpt_dir=Path(selector_ckpt_dir),
    )


def _parse_trial_id(trial_id: str) -> tuple[str, str]:
    """Parse `'S01/eval_001'` or `'S01_eval_001'` into `('S01', 'eval_001')`."""
    s = str(trial_id).strip().replace("\\", "/")
    m = re.match(r"^(S\d+)[/_](eval_\d+)$", s, flags=re.IGNORECASE)
    if m:
        return m.group(1).upper(), m.group(2).lower()
    raise ValueError(f"Expected trial_id like 'S01/eval_001', got '{trial_id}'")


def _select_2spk_pair(target_idx: int) -> tuple[list[int], int]:
    """Select 2 well-separated MAESTRO speakers containing `target_idx` -> `(src_indices, target_slot)`."""
    t = int(target_idx) % 4
    comp = (t + 2) % 4  # 90 deg separation in (-67.5, -22.5, 22.5, 67.5)
    pair = sorted([t, comp])
    return pair, pair.index(t)


def load_raw_maestro_trial_from_hf(
    *,
    hf_root: Path,
    subj_str: str,
    trial_str: str,
    target_idx: int = 0,
    duration_sec: float = 30.0,
) -> dict[str, Any]:
    """Load aligned 500 Hz EEG, ~50 Hz Tobii Gaze (with pupil), ~120 Hz IMU, and 16 kHz FLAC."""
    s67 = importlib.import_module("scripts.67_dynamic_aad_raw_realtime_e2e")

    eeg_pq = hf_root / "data" / "eeg" / f"subject={subj_str}" / f"trial={trial_str}.parquet"
    gaze_pq = hf_root / "data" / "gaze" / f"subject={subj_str}" / f"trial={trial_str}.parquet"
    imu_pq = hf_root / "data" / "imu" / f"subject={subj_str}" / f"trial={trial_str}.parquet"
    timing_json = hf_root / "media" / "timing" / f"subject={subj_str}" / f"trial={trial_str}.json"
    flac_dir = hf_root / "media" / "audio" / trial_str

    missing = [p for p in (eeg_pq, gaze_pq, imu_pq, timing_json) if not p.exists()]
    if missing or not flac_dir.exists() or not any(flac_dir.glob("*.flac")):
        hf_token = os.environ.get("HF_TOKEN") or None
        try:
            from huggingface_hub import snapshot_download

            hf_root.mkdir(parents=True, exist_ok=True)
            snapshot_download(
                repo_id="aspire-osu/maestro-eeg-dataset",
                repo_type="dataset",
                local_dir=str(hf_root),
                token=hf_token,
                max_workers=8,
                allow_patterns=[
                    f"data/eeg/subject={subj_str}/trial={trial_str}.parquet",
                    f"data/gaze/subject={subj_str}/trial={trial_str}.parquet",
                    f"data/imu/subject={subj_str}/trial={trial_str}.parquet",
                    f"media/timing/subject={subj_str}/trial={trial_str}.json",
                    f"media/audio/{trial_str}/*",
                ],
            )
        except Exception as exc:
            raise FileNotFoundError(
                f"Missing MAESTRO trial files in {hf_root} (auto-download failed: {exc})"
            ) from exc

    for p in (eeg_pq, gaze_pq, imu_pq, timing_json):
        if not p.exists():
            raise FileNotFoundError(f"Missing MAESTRO trial file: {p}")

    df_eeg = pd.read_parquet(eeg_pq)
    df_gaze = pd.read_parquet(gaze_pq)
    df_imu = pd.read_parquet(imu_pq)
    timing = json.loads(timing_json.read_text(encoding="utf-8"))

    col_map = {c.upper(): c for c in df_eeg.columns}
    eeg_cols: list[str] = []
    for ch in EEG_CH_NAMES:
        if ch in col_map:
            eeg_cols.append(col_map[ch])
        elif f"CH_{ch}" in col_map:
            eeg_cols.append(col_map[f"CH_{ch}"])
        else:
            raise KeyError(f"Missing EEG channel {ch} in {eeg_pq}: {list(df_eeg.columns)}")
    eeg_6 = np.nan_to_num(df_eeg[eeg_cols].to_numpy(dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)

    gaze_t = df_gaze["t"].to_numpy(dtype=np.float64)
    gaze_xyz = df_gaze[["gaze3d_x", "gaze3d_y", "gaze3d_z"]].to_numpy(dtype=np.float32)
    gaze_valid = np.isfinite(gaze_xyz).all(axis=1)
    if "gaze2d_x" in df_gaze.columns:
        gaze_valid = gaze_valid & np.isfinite(df_gaze["gaze2d_x"].to_numpy(dtype=np.float32))

    # Extract separate L_pupil / R_pupil if available
    l_pup = df_gaze["L_pupil"].to_numpy(dtype=np.float32) if "L_pupil" in df_gaze.columns else np.full(len(gaze_t), np.nan, dtype=np.float32)
    r_pup = df_gaze["R_pupil"].to_numpy(dtype=np.float32) if "R_pupil" in df_gaze.columns else np.full(len(gaze_t), np.nan, dtype=np.float32)
    pupil_lr = np.stack([l_pup, r_pup], axis=1)

    imu_t = df_imu["t"].to_numpy(dtype=np.float64)
    imu_acc = df_imu[["ax", "ay", "az"]].to_numpy(dtype=np.float32)
    imu_gyro = df_imu[["gx", "gy", "gz"]].to_numpy(dtype=np.float32)

    raw_trial: dict[str, Any] = {
        "eeg_500hz": eeg_6,
        "gaze_t": gaze_t,
        "gaze_xyz": gaze_xyz,
        "gaze_valid": gaze_valid,
        "gaze_pupil_lr": pupil_lr,
        "imu_t": imu_t,
        "imu_acc": imu_acc,
        "imu_gyro": imu_gyro,
        "target_idx": int(target_idx),
    }
    aligned = s67.align_raw_trial_with_timing_json(raw_trial, timing)
    # Also align pupil_lr with the same gaze mask if timing offset was applied
    if len(aligned["gaze_t"]) != len(gaze_t) and len(gaze_t) > 0:
        n_keep = len(aligned["gaze_t"])
        aligned["gaze_pupil_lr"] = pupil_lr[-n_keep:]
    aligned["aud_16khz"] = s67._load_flac_4ch(flac_dir, sample_rate_hz=16000, duration_sec=duration_sec)
    aligned["trial_id"] = f"{subj_str}/{trial_str}"
    return aligned


class _V3UnifiedSelectorAdapter(torch.nn.Module):
    """Online per-hop adapter wrapping `V3RichLatentUnifiedNet` for `DynamicAADStreamingRuntime`."""

    def __init__(
        self,
        *,
        v3_unified: torch.nn.Module,
        k_max: int = 4,
        trail_samples: int = 128,
    ) -> None:
        super().__init__()
        self.v3_unified = v3_unified
        self.k_max = int(k_max)
        self.trail_samples = int(trail_samples)
        self.rel_tcn = None
        self.imu_rel_tcn = None
        self.rel_dim = 14
        self.use_switch_head = True
        self._h_prev: torch.Tensor | None = None
        self._pending_hop_inputs: tuple[np.ndarray, ...] | None = None

    def get_temperature(self) -> float:
        return 1.0

    def reset(self) -> None:
        self._h_prev = None
        self._pending_hop_inputs = None

    def prepare_hop(
        self,
        *,
        pipe: RawDynamicAADPipeline,
        end_64: int,
        detections: list[SourceDetection],
        has_doa: bool,
    ) -> None:
        """Snapshot trailing causal gaze, IMU, and candidate DOA buffers for `build_v3_single_hop_features`."""
        cur_trail = max(1, min(self.trail_samples, int(end_64)))
        g_dir_np, g_val_np = pipe.gaze_tracker.read_window(end_64, cur_trail)
        imu_out = pipe.imu_prep.read_window(end_64, cur_trail)
        slow_w = np.nan_to_num(
            np.asarray(imu_out["slow_v2"][:, : len(SLOW_CHANNELS)], dtype=np.float32),
            nan=0.0,
            posinf=0.0,
            neginf=0.0,
        )
        fast_w = np.nan_to_num(
            np.asarray(imu_out["fast_v2"][:, : len(FAST_CHANNELS)], dtype=np.float32),
            nan=0.0,
            posinf=0.0,
            neginf=0.0,
        )
        has_imu_b = bool(imu_out["has_imu"])
        ig_rad = np.nan_to_num(
            np.deg2rad(
                fast_w[:, [_FAST_IDX["gx_corr_s"], _FAST_IDX["gy_corr_s"], _FAST_IDX["gz_corr_s"]]]
                * float(GYRO_SCALE_DPS)
            ).astype(np.float32),
            nan=0.0,
            posinf=0.0,
            neginf=0.0,
        )
        ia_mps2 = np.nan_to_num(
            (
                fast_w[:, [_FAST_IDX["acc_dyn_x_s"], _FAST_IDX["acc_dyn_y_s"], _FAST_IDX["acc_dyn_z_s"]]]
                * float(ACC_SCALE_MPS2)
            ).astype(np.float32),
            nan=0.0,
            posinf=0.0,
            neginf=0.0,
        )
        iv_np = ((slow_w[:, _SLOW_IDX["sample_valid"]] > 0.5) & has_imu_b).astype(np.float32)
        ry_np = np.nan_to_num(slow_w[:, _SLOW_IDX["rel_yaw_rad"]].astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
        ry_np = ry_np - ry_np[0:1]

        c_dirs = np.zeros((self.k_max, 3), dtype=np.float32)
        c_dirs[:, 2] = 1.0
        doa_conf = np.zeros((self.k_max,), dtype=np.float32)
        k_act = min(len(detections), self.k_max)
        for k in range(k_act):
            d = np.asarray(detections[k].direction, dtype=np.float32)
            nrm = float(np.linalg.norm(d))
            if nrm > 1e-6:
                c_dirs[k] = d / nrm
            if has_doa:
                doa_conf[k] = float(np.clip(getattr(detections[k], "confidence", 1.0), 0.0, 1.0))

        self._pending_hop_inputs = (
            np.asarray(g_dir_np, dtype=np.float32),
            np.asarray(g_val_np, dtype=np.float32),
            c_dirs,
            doa_conf,
            ig_rad,
            ia_mps2,
            iv_np,
            ry_np,
        )

    @torch.no_grad()
    def forward(self, **sel_kwargs: Any) -> dict[str, torch.Tensor]:
        cand_mask = sel_kwargs.get("cand_mask")
        ea_logits = sel_kwargs.get("ea_logits")
        ea_logits_mh = sel_kwargs.get("ea_logits_mh")
        rel_feats = sel_kwargs.get("rel_feats")

        if cand_mask is not None:
            bsz, k_max = cand_mask.shape
            out_dev = cand_mask.device
        elif ea_logits is not None:
            bsz, k_max = ea_logits.shape
            out_dev = ea_logits.device
        else:
            bsz, k_max = 1, self.k_max
            out_dev = torch.device("cpu")

        s_ea_2s = torch.zeros((bsz, k_max), dtype=torch.float32, device=out_dev)
        s_ea_5s = torch.zeros((bsz, k_max), dtype=torch.float32, device=out_dev)
        s_ea_10s = torch.zeros((bsz, k_max), dtype=torch.float32, device=out_dev)
        if ea_logits_mh is not None and ea_logits_mh.shape[-1] >= 3:
            k_use = min(k_max, ea_logits_mh.shape[1])
            s_ea_2s[:, :k_use] = ea_logits_mh[:, :k_use, 0].to(device=out_dev, dtype=torch.float32)
            s_ea_5s[:, :k_use] = ea_logits_mh[:, :k_use, 1].to(device=out_dev, dtype=torch.float32)
            s_ea_10s[:, :k_use] = (
                ea_logits[:, :k_use] if ea_logits is not None else ea_logits_mh[:, :k_use, 2]
            ).to(device=out_dev, dtype=torch.float32)
        elif ea_logits is not None:
            k_use = min(k_max, ea_logits.shape[1])
            ea_c = ea_logits[:, :k_use].to(device=out_dev, dtype=torch.float32)
            s_ea_2s[:, :k_use] = ea_c
            s_ea_5s[:, :k_use] = ea_c
            s_ea_10s[:, :k_use] = ea_c

        if self._pending_hop_inputs is not None:
            g_dir_np, g_val_np, c_dirs_np, doa_np, ig_np, ia_np, iv_np, ry_np = self._pending_hop_inputs
            c_dirs_use = c_dirs_np[:k_max]
            doa_use = doa_np[:k_max]
            g_dir_t = torch.from_numpy(g_dir_np).to(device=out_dev, dtype=torch.float32).unsqueeze(0).expand(bsz, -1, -1)
            g_val_t = torch.from_numpy(g_val_np).to(device=out_dev, dtype=torch.float32).unsqueeze(0).expand(bsz, -1)
            c_dir_t = torch.from_numpy(c_dirs_use).to(device=out_dev, dtype=torch.float32).unsqueeze(0).expand(bsz, -1, -1)
            doa_t = torch.from_numpy(doa_use).to(device=out_dev, dtype=torch.float32).unsqueeze(0).expand(bsz, -1)
            ig_t = torch.from_numpy(ig_np).to(device=out_dev, dtype=torch.float32).unsqueeze(0).expand(bsz, -1, -1)
            ia_t = torch.from_numpy(ia_np).to(device=out_dev, dtype=torch.float32).unsqueeze(0).expand(bsz, -1, -1)
            iv_t = torch.from_numpy(iv_np).to(device=out_dev, dtype=torch.float32).unsqueeze(0).expand(bsz, -1)
            ry_t = torch.from_numpy(ry_np).to(device=out_dev, dtype=torch.float32).unsqueeze(0).expand(bsz, -1)
            x_bkd = build_v3_single_hop_features(
                s_ea_2s=s_ea_2s,
                s_ea_5s=s_ea_5s,
                s_ea_10s=s_ea_10s,
                gaze_dir_head=g_dir_t,
                gaze_valid=g_val_t,
                cand_dir_head=c_dir_t,
                doa_conf=doa_t,
                imu_gyro_head=ig_t,
                imu_acc_head=ia_t,
                imu_valid=iv_t,
                imu_rel_yaw=ry_t,
                cand_mask=cand_mask,
                fs=64.0,
                hop_samples=32,
                stride=4,
                validate_linear_acc=False,
            )
        else:
            x_bkd = torch.zeros((bsz, k_max, V3_HOP_FEATURE_DIM), dtype=torch.float32, device=out_dev)
            ea_margin, ea_std = _compute_ea_sharpness(s_ea_10s, cand_mask=cand_mask)
            x_bkd[:, :, 0] = s_ea_2s
            x_bkd[:, :, 1] = s_ea_5s
            x_bkd[:, :, 2] = s_ea_10s
            x_bkd[:, :, 3] = ea_margin
            x_bkd[:, :, 4] = ea_std
            if rel_feats is not None:
                k_use = min(k_max, rel_feats.shape[1])
                r_use = min(14, rel_feats.shape[-1])
                x_bkd[:, :k_use, 5 : 5 + r_use] = rel_feats[:, :k_use, :r_use].to(device=out_dev, dtype=torch.float32)

        try:
            v3_dev = next(self.v3_unified.parameters()).device
        except StopIteration:
            v3_dev = out_dev

        mask_arg = cand_mask.to(device=v3_dev) if cand_mask is not None else None
        out, h_next = self.v3_unified.step(x_bkd.to(device=v3_dev), self._h_prev, cand_mask=mask_arg)
        self._h_prev = h_next
        return {
            "logits": out["logits"].to(device=out_dev),
            "probs": out["probs"].to(device=out_dev),
            "switch_prob": out["switch_prob"].to(device=out_dev),
            "alpha_gaze": x_bkd[:, :, 16].to(device=out_dev),
            "alpha_imu": x_bkd[:, :, 18].to(device=out_dev),
            "s_gaze": x_bkd[:, :, 24].to(device=out_dev),
            "s_imu": x_bkd[:, :, 25].to(device=out_dev),
        }


class MaestroLiveRunner:
    """1.0x real-time MAESTRO replay engine driving TelemetryFrame v1 & 16 kHz audio chunks."""

    def __init__(
        self,
        *,
        h1b_dir: Path | None = None,
        selector_dir: Path | None = None,
        oof_npz: Path | None = None,
        split_manifest: Path | None = None,
        hf_root: Path | None = None,
        go_ckpt_dir: Path | None = None,
        cm_ckpt_dir: Path | None = None,
        gru_ckpt_dir: Path | None = None,
        conformer_ckpt_dir: Path | None = None,
        v3_unified_ckpt_dir: Path | None = None,
        calibrate_subject: bool | None = None,
        trial_id: str | None = None,
        sep_mode: str = "oracle_streams",
        device: str = "cpu",
        hop_sec: float = 0.5,
        frame_ms: float = 20.0,
        duration_sec: float = 30.0,
        loop: bool = True,
        use_bocpd: bool | None = None,
        enable_vad: bool = True,
        target_gain_db: float = 4.0,
        competitor_gain_db: float = -12.0,
        on_audio_chunk: Callable[[int, np.ndarray, np.ndarray], None] | None = None,
    ) -> None:
        if sep_mode not in ("oracle_streams", "sepformer"):
            raise ValueError(f"Unsupported sep_mode '{sep_mode}'; expected 'oracle_streams' or 'sepformer'")

        self.sep_mode = str(sep_mode)
        self.device = str(device)
        self.hop_sec = float(hop_sec)
        self.frame_ms = float(frame_ms)
        self.duration_sec = float(duration_sec)
        self.loop = bool(loop)
        self.enable_vad = bool(enable_vad)
        self.target_gain_db = float(target_gain_db)
        self.competitor_gain_db = float(competitor_gain_db)
        self.on_audio_chunk = on_audio_chunk

        paths = auto_discover_maestro_paths(
            h1b_dir=h1b_dir,
            selector_dir=selector_dir,
            oof_npz=oof_npz,
            split_manifest=split_manifest,
            hf_root=hf_root,
            go_ckpt_dir=go_ckpt_dir,
            cm_ckpt_dir=cm_ckpt_dir,
            gru_ckpt_dir=gru_ckpt_dir,
            conformer_ckpt_dir=conformer_ckpt_dir,
            v3_unified_ckpt_dir=v3_unified_ckpt_dir,
        )
        self.h1b_dir = paths.h1b_dir
        self.selector_dir = paths.selector_dir
        self.oof_npz = paths.oof_npz
        self.split_manifest = paths.split_manifest
        self.hf_root = paths.hf_root
        self.go_ckpt_dir = paths.go_ckpt_dir
        self.cm_ckpt_dir = paths.cm_ckpt_dir
        self.gru_ckpt_dir = paths.gru_ckpt_dir
        self.conformer_ckpt_dir = paths.conformer_ckpt_dir
        self.v3_unified_ckpt_dir = paths.v3_unified_ckpt_dir

        has_v3 = self.conformer_ckpt_dir is not None and self.v3_unified_ckpt_dir is not None
        has_v2 = self.go_ckpt_dir is not None and self.cm_ckpt_dir is not None
        self.calibrate_subject = bool(calibrate_subject) if calibrate_subject is not None else bool(has_v3)
        self.use_bocpd = bool(use_bocpd) if use_bocpd is not None else bool(has_v2 and not has_v3 and self.gru_ckpt_dir is None)

        self._lock = threading.Lock()
        self._stop_evt = threading.Event()
        self._playing = False
        self._thread: threading.Thread | None = None
        self._infer_thread: threading.Thread | None = None
        self._hop_lock = threading.Lock()
        self._infer_lock = threading.Lock()
        self._hop_evt = threading.Event()
        self._hop_pending: tuple[int, Any, Any, float, list[SourceDetection], dict[str, bool] | None] | None = None
        self._trial_gen: int = 0
        self.audio_queue: queue.Queue[tuple[int, np.ndarray, np.ndarray]] = queue.Queue(maxsize=64)

        self._trial_catalog: list[dict[str, Any]] = self._build_trial_catalog()
        self._trial_lookup: dict[str, dict[str, Any]] = {
            c["trial_id"]: c for c in self._trial_catalog
        }
        self._loading_trial: str | None = None
        self._fold_cache: dict[int, tuple[Any, Any, Any | None, str]] = {}
        self._separator: Any = None
        self._gru_adapter: Any = None
        self._vad: CausalStreamVAD | None = None

        # Active trial & runtime state
        self._current_trial_meta: dict[str, Any] = {}
        self._trial_data: dict[str, Any] | None = None
        self._pipe: RawDynamicAADPipeline | None = None
        self._runtime: DynamicAADStreamingRuntime | None = None
        self._arr: VirtualHeadsetArray | None = None
        self._doa: CausalGCCPhatDOA | None = None
        self._mixer: StreamMixerRenderer | None = None
        self._boundary: MonoExtractionBoundary | None = None

        # Per-tick cursor & captured outputs
        self._tk = 0
        self._n_ticks = 0
        self._seq = 0
        self._audio_seq = 0
        self._last_eeg_read = 0
        self._g_cur = 0
        self._i_cur = 0
        self._delay_ticks = 0
        self._eeg_fifo: deque[np.ndarray] = deque()
        self._mic_ring = np.zeros((2, 16000), dtype=np.float64)
        self._sep_ring = np.zeros((2, 16000), dtype=np.float64)
        self._sep_phat_ema: np.ndarray | None = None
        self._last_matched_azs: list[float] | None = None
        self._cur_gains: dict[str, float] = {"sep_0": 1.0, "sep_1": 1.0}

        self._src_indices: list[int] = [0, 1]
        self._target_slot: int = 0
        self._post_switch_target_slot: int | None = None
        self._switch_t_sec: float | None = None
        self._azimuths_deg: list[float] = [-67.5, -22.5]
        self._backend_name: str = "v1_h1b"

        self._latest_s_ea = [0.0, 0.0]
        self._latest_s_gaze = [0.0, 0.0]
        self._latest_s_imu = [0.0, 0.0]
        self._latest_alpha_gaze = [0.5, 0.5]
        self._latest_alpha_imu = [0.5, 0.5]
        self._latest_probs = [0.5, 0.5]
        self._latest_margin = 0.0
        self._latest_active_spk = 0
        self._latest_gains_db = [0.0, 0.0]
        self._latest_est_az = [-67.5, -22.5]
        self._latest_spk_rms = [0.0, 0.0]
        self._latest_spk_vad = [False, False]
        self._latest_vad_frozen = False
        self._latest_cp_prob = 0.0
        self._latest_switch_prob = 0.0
        self._latest_switch_reset = False
        self._latest_warmed_up = False
        self._latest_pupil_mm = 3.4
        self._last_valid_gaz_az = 0.0
        self._last_valid_gaz_el = 0.0
        self._latest_omega_dps = [0.0, 0.0, 0.0]
        self._latest_accel_mps2 = [0.0, 0.0, 9.81]
        self._latest_sep_ms = 0.0
        self._latest_dsp_ms = 0.0
        self._latest_nn_ms = 0.0
        self._latest_e2e_ms = 0.0
        self._mod_enabled: dict[str, bool] = {"eeg": True, "gaze": True, "imu": True}

        # Load initial trial if assets are available
        has_any_ckpt = has_v3 or has_v2 or (self.h1b_dir is not None and self.selector_dir is not None)
        if trial_id is not None or (has_any_ckpt and self.hf_root is not None):
            init_id = trial_id or (self._trial_catalog[0]["trial_id"] if self._trial_catalog else "S04/eval_016")
            self.select_trial(init_id)

    def _build_trial_catalog(self) -> list[dict[str, Any]]:
        """Index all available trials from OOF/manifest (cached first, plus on-demand HF)."""
        cached_list: list[dict[str, Any]] = []
        remote_list: list[dict[str, Any]] = []
        seen_tids: set[str] = set()

        if self.oof_npz is not None and self.split_manifest is not None and self.oof_npz.exists() and self.split_manifest.exists():
            with np.load(str(self.oof_npz), allow_pickle=True) as z:
                subjects = np.asarray(z["subjects"]).astype(int)
                trial_ids = np.asarray(z["trial_ids"]).astype(int)
                y_all = np.asarray(z["y_all"]).astype(int)
            manifest = json.loads(self.split_manifest.read_text(encoding="utf-8"))
            for f_idx, f_obj in enumerate(manifest.get("folds", [])):
                for g in np.asarray(f_obj.get("outer_test_gidx", []), dtype=np.int64):
                    s_num = int(subjects[g])
                    t_num = int(trial_ids[g])
                    subj_str = f"S{s_num:02d}"
                    trial_str = f"eval_{(t_num % 100) + 1:03d}"
                    tid = f"{subj_str}/{trial_str}"
                    if tid in seen_tids:
                        continue
                    seen_tids.add(tid)
                    is_cached = bool(
                        self.hf_root is not None
                        and (self.hf_root / "data" / "eeg" / f"subject={subj_str}" / f"trial={trial_str}.parquet").exists()
                    )
                    entry = {
                        "trial_id": tid,
                        "fold": int(f_idx),
                        "subject_str": subj_str,
                        "trial_str": trial_str,
                        "target_idx": int(y_all[g]),
                        "cached": is_cached,
                    }
                    if is_cached:
                        cached_list.append(entry)
                    else:
                        remote_list.append(entry)

        if not cached_list and self.hf_root is not None and (self.hf_root / "data" / "eeg").exists():
            for subj_dir in sorted((self.hf_root / "data" / "eeg").glob("subject=S*")):
                subj_str = subj_dir.name.split("=", 1)[1]
                for pq in sorted(subj_dir.glob("trial=*.parquet")):
                    trial_str = pq.stem.split("=", 1)[1]
                    tid = f"{subj_str}/{trial_str}"
                    if tid in seen_tids:
                        continue
                    seen_tids.add(tid)
                    cached_list.append(
                        {
                            "trial_id": tid,
                            "fold": 0,
                            "subject_str": subj_str,
                            "trial_str": trial_str,
                            "target_idx": 0,
                            "cached": True,
                        }
                    )

        cached_list.sort(key=lambda e: e["trial_id"])
        remote_list.sort(key=lambda e: e["trial_id"])
        catalog: list[dict[str, Any]] = list(cached_list)

        # Curated dynamic-switch demo trials from cached entries (instant load)
        if len(cached_list) >= 2:
            for idx in range(min(3, len(cached_list) // 2)):
                a = cached_list[2 * idx]
                b = cached_list[2 * idx + 1]
                catalog.append(
                    {
                        "trial_id": f"SWITCH::{a['trial_id']}__TO__{b['trial_id']}",
                        "fold": int(a["fold"]),
                        "subject_str": a["subject_str"],
                        "trial_str": a["trial_str"],
                        "target_idx": 0,
                        "cached": True,
                        "is_switch": True,
                        "trial_a": a,
                        "trial_b": b,
                    }
                )
        catalog.extend(remote_list)
        return catalog

    def available_trials(self, *, limit: int | None = None) -> list[str]:
        if limit is None:
            return [c["trial_id"] for c in self._trial_catalog]
        out: list[str] = []
        cur_tid = self._current_trial_meta.get("trial_id")
        if cur_tid:
            out.append(str(cur_tid))
        for c in self._trial_catalog:
            tid = str(c["trial_id"])
            if tid not in out:
                out.append(tid)
            if len(out) >= int(limit):
                break
        return out

    def _get_fold_models(self, fold: int) -> tuple[Any, Any, Any | None, str]:
        if fold not in self._fold_cache:
            if self.conformer_ckpt_dir is not None and self.v3_unified_ckpt_dir is not None:
                is_cpu = self.device == "cpu"
                ref_m = load_conformer_fold_models(
                    fold=fold,
                    conformer_ckpt_dir=self.conformer_ckpt_dir,
                    fast_cpu=is_cpu,
                    device=self.device,
                )
                v3_m = load_v3_unified_fold_models(
                    fold=fold,
                    v3_unified_ckpt_dir=self.v3_unified_ckpt_dir,
                    fast_cpu=is_cpu,
                    device=self.device,
                )
                self._fold_cache[fold] = (ref_m, v3_m, v3_m, "v3_conformer_unified")
            elif self.go_ckpt_dir is not None and self.cm_ckpt_dir is not None:
                is_cpu = self.device == "cpu"
                ref_m, sel_m = load_v2_fold_models(
                    fold=fold,
                    go_ckpt_dir=self.go_ckpt_dir,
                    cm_ckpt_dir=self.cm_ckpt_dir,
                    fast_cpu=is_cpu,
                )
                gru_m = None
                backend = "v2_crossmodal"
                if self.gru_ckpt_dir is not None:
                    gru_m = load_switch_gru_fold_models(
                        fold=fold,
                        gru_ckpt_dir=self.gru_ckpt_dir,
                        fast_cpu=is_cpu,
                    )
                    has_unified = any(Path(self.gru_ckpt_dir).glob(f"gru_unified_s*_fold{fold}.pt"))
                    backend = "v2_unified_gru" if has_unified else "v2_gru"
                self._fold_cache[fold] = (ref_m, sel_m, gru_m, backend)
            else:
                if self.h1b_dir is None or self.selector_dir is None:
                    raise FileNotFoundError(
                        "Missing V3 (conformer/v3_unified), V2 (go/cm), or V1 (h1b/selector) checkpoint directories."
                    )
                ref_m, sel_m = load_fold_models(
                    fold=fold,
                    h1b_ckpt_dir=self.h1b_dir,
                    selector_ckpt_dir=self.selector_dir,
                )
                self._fold_cache[fold] = (ref_m, sel_m, None, "v1_h1b")
        return self._fold_cache[fold]

    def _ensure_separator(self) -> Any:
        if self._separator is None:
            from src.deployment.neural_separator import (
                CausalNeuralSeparatorConfig,
                CausalOverlapNeuralSeparator,
                make_speechbrain_sepformer_fn,
            )

            sep_fn = make_speechbrain_sepformer_fn(device=self.device)
            self._separator = CausalOverlapNeuralSeparator(
                sep_fn,
                CausalNeuralSeparatorConfig(input_sr_hz=16000, n_sources=2),
            )
        return self._separator

    def load_trial_data(self, trial_data: dict[str, Any], *, fold: int = 0, trial_id: str = "custom/trial_0") -> None:
        """Bind an already-loaded raw trial dict (used by `select_trial` and unit tests)."""
        ref_model, selector, gru_model, backend_name = self._get_fold_models(fold)
        self._setup_pipeline(
            ref_model=ref_model,
            selector=selector,
            gru_model=gru_model,
            backend_name=backend_name,
            trial_data=trial_data,
            trial_id=trial_id,
            fold=fold,
        )

    def _setup_pipeline(
        self,
        *,
        ref_model: Any,
        selector: Any,
        gru_model: Any | None = None,
        backend_name: str = "v1_h1b",
        trial_data: dict[str, Any],
        trial_id: str,
        fold: int,
    ) -> None:
        # Attach forward hook on selector to capture s_gaze & s_imu cleanly
        def _sel_hook(_mod: Any, _inp: Any, out: Any) -> None:
            if isinstance(out, dict):
                if "s_gaze" in out:
                    self._latest_s_gaze = [float(x) for x in out["s_gaze"][0, :2].detach().cpu().tolist()]
                if "s_imu" in out:
                    self._latest_s_imu = [float(x) for x in out["s_imu"][0, :2].detach().cpu().tolist()]

        ctrl_overrides = {
            "tau_sec": 0.75,
            "min_margin": 0.05,
            "min_norm_certainty": 0.012,
            "moderate_margin": 0.12,
            "high_margin": 0.22,
            "moderate_certainty": 0.04,
            "high_certainty": 0.12,
            "moderate_target_gain_db": min(2.0, self.target_gain_db * 0.5),
            "moderate_competitor_gain_db": max(-6.0, self.competitor_gain_db * 0.5),
            "high_target_gain_db": float(self.target_gain_db),
            "high_competitor_gain_db": float(self.competitor_gain_db),
            "competitor_floor_db": float(self.competitor_gain_db),
            "vad_freeze_enable": bool(self.enable_vad),
            "vad_max_freeze_sec": 2.5,
            "vad_hold_decay_after_sec": 1.0,
        }
        melt = MELTCollector(run_id=f"maestro_live_{_safe_filename_token(trial_id)}")
        eff_filter = "bocpd" if (self.use_bocpd and gru_model is None) else "ema"
        cfg = DynamicAADRuntimeConfig(
            k_max=4,
            hop_sec=self.hop_sec,
            filter_mode=eff_filter,
            controller_mode="A_conf",
            sample_rate_hz=16000,
            mix_reference_k=1.0,
            confirm_hits=1,
            ema_tau_sec=0.75,
            controller_cfg_overrides=ctrl_overrides,
        )

        eff_selector = selector
        gru_adapter: Any = None
        if backend_name == "v3_conformer_unified" and gru_model is not None:
            gru_adapter = _V3UnifiedSelectorAdapter(
                v3_unified=gru_model,
                k_max=int(cfg.k_max),
            )
            gru_adapter.reset()
            eff_selector = gru_adapter
        elif gru_model is not None:
            s71 = importlib.import_module("scripts.71_realtime_neural_aad_e2e")
            gru_adapter = s71._SwitchGRUSelectorAdapter(
                selector=selector,
                switch_gru=gru_model,
                k_max=int(cfg.k_max),
            )
            gru_adapter.reset()
            eff_selector = gru_adapter

        runtime = DynamicAADStreamingRuntime(eff_selector, cfg=cfg, melt=melt, device="cpu")
        if hasattr(self, "_sel_hook_handle") and self._sel_hook_handle is not None:
            self._sel_hook_handle.remove()
        hook_target = eff_selector if backend_name == "v3_conformer_unified" else selector
        self._sel_hook_handle = hook_target.register_forward_hook(_sel_hook)

        pipe = RawDynamicAADPipeline(
            ref_model=ref_model,
            runtime=runtime,
            window_samples_64hz=640,
            fast_lock_min_sec=1.5,
            device=self.device,
            n_audio_streams=4,
            calibrate_subject=self.calibrate_subject,
        )

        raw_target = int(trial_data.get("target_idx", 0))
        aud_all = np.asarray(trial_data["aud_16khz"], dtype=np.float64)
        is_switch_trial = "switch_t_ms" in trial_data
        if is_switch_trial:
            src_indices = [0, 1]
            target_slot = raw_target
            post_switch_slot = int(trial_data.get("post_switch_target_idx", 1))
            switch_t_sec = float(trial_data["switch_t_ms"]) / 1000.0
            aud_2 = aud_all[:2].copy()
            azs = list(trial_data.get("azimuths_deg", [-45.0, 45.0]))[:2]
        elif aud_all.shape[0] == 2:
            src_indices = [0, 1]
            target_slot = raw_target % 2
            post_switch_slot = None
            switch_t_sec = None
            aud_2 = aud_all[:2].copy()
            azs = list(trial_data.get("azimuths_deg", [-45.0, 45.0]))[:2]
        else:
            src_indices, target_slot = _select_2spk_pair(raw_target)
            post_switch_slot = None
            switch_t_sec = None
            aud_2 = aud_all[src_indices].copy()
            azs = [_MAESTRO_AZ_DEG[i] for i in src_indices]

        rms = np.sqrt(np.mean(aud_2 ** 2, axis=1, keepdims=True) + 1e-12)
        aud_2 = aud_2 / rms * 0.08

        prepared = dict(trial_data)
        prepared["aud_2ch"] = aud_2

        vad = CausalStreamVAD(CausalStreamVADConfig(sample_rate_hz=16000)) if self.enable_vad else None

        with self._lock:
            self._current_trial_meta = {"trial_id": trial_id, "fold": int(fold), "target_slot": target_slot}
            self._trial_data = prepared
            self._src_indices = src_indices
            self._target_slot = target_slot
            self._post_switch_target_slot = post_switch_slot
            self._switch_t_sec = switch_t_sec
            self._azimuths_deg = [float(a) for a in azs]
            self._backend_name = backend_name
            self._gru_adapter = gru_adapter
            self._vad = vad
            self._runtime = runtime
            self._pipe = pipe
            self._arr = VirtualHeadsetArray(2, VirtualArrayConfig(sample_rate_hz=16000))
            self._doa = CausalGCCPhatDOA()
            self._mixer = StreamMixerRenderer(RendererConfig(sample_rate_hz=16000, mix_reference_k=1.0))
            if self.sep_mode == "sepformer":
                sep = self._ensure_separator()
                self._boundary = MonoExtractionBoundary(separator=sep, mixer=self._mixer)
                frame_aud = int(round((self.frame_ms / 1000.0) * 16000))
                self._delay_ticks = max(0, math.ceil(int(sep._step_in) / float(frame_aud)) - 1)
            else:
                self._boundary = None
                self._delay_ticks = 0
            self._reset_cursors_locked()

    def _reset_cursors_locked(self) -> None:
        assert self._trial_data is not None and self._pipe is not None and self._arr is not None and self._doa is not None
        self._trial_gen += 1
        with self._hop_lock:
            self._hop_pending = None
        with self._infer_lock:
            self._pipe.reset(session_id=f"live_{_safe_filename_token(self._current_trial_meta.get('trial_id', '0'))}")
            if self._gru_adapter is not None:
                self._gru_adapter.reset()
        self._arr.reset()
        self._doa.reset()
        if self._mixer is not None:
            self._mixer.reset()
        if self._boundary is not None:
            self._boundary.separator.reset()
        if self._vad is not None:
            self._vad.reset()

        aud_2 = self._trial_data["aud_2ch"]
        eeg_500 = self._trial_data["eeg_500hz"]
        frame_aud = int(round((self.frame_ms / 1000.0) * 16000))
        frame_eeg = int(round((self.frame_ms / 1000.0) * 500))
        self._n_ticks = min(aud_2.shape[1] // frame_aud, len(eeg_500) // frame_eeg)
        self._tk = 0
        self._last_eeg_read = 0
        self._g_cur = 0
        self._i_cur = 0
        self._eeg_fifo.clear()
        self._mic_ring.fill(0.0)
        self._sep_ring.fill(0.0)
        self._sep_phat_ema = None
        self._last_matched_azs = None
        self._cur_gains = {"sep_0": 1.0, "sep_1": 1.0}
        self._latest_s_ea = [0.0, 0.0]
        self._latest_s_gaze = [0.0, 0.0]
        self._latest_s_imu = [0.0, 0.0]
        self._latest_alpha_gaze = [0.5, 0.5]
        self._latest_alpha_imu = [0.5, 0.5]
        self._latest_probs = [0.5, 0.5]
        self._latest_margin = 0.0
        self._latest_active_spk = 0
        self._latest_gains_db = [0.0, 0.0]
        self._latest_est_az = list(self._azimuths_deg)
        self._latest_spk_rms = [0.0, 0.0]
        self._latest_spk_vad = [False, False]
        self._latest_vad_frozen = False
        self._latest_cp_prob = 0.0
        self._latest_switch_prob = 0.0
        self._latest_switch_reset = False
        self._latest_warmed_up = False
        self._latest_pupil_mm = 3.4
        self._last_valid_gaz_az = 0.0
        self._last_valid_gaz_el = 0.0
        self._latest_omega_dps = [0.0, 0.0, 0.0]
        self._latest_accel_mps2 = [0.0, 0.0, 9.81]
        while not self.audio_queue.empty():
            try:
                self.audio_queue.get_nowait()
            except queue.Empty:
                break

    def select_trial(self, trial_id: str, *, t_switch_sec: float = 15.0) -> None:
        """Load and reset to `trial_id` (e.g. `'S01/eval_001'` or `'SWITCH::A__TO__B'`)."""
        if self.hf_root is None:
            raise FileNotFoundError("Missing --hf-root (MAESTRO raw dataset directory)")

        s_id = str(trial_id).strip()
        self._loading_trial = s_id
        try:
            if s_id.startswith("SWITCH::") and "__TO__" in s_id:
                t_sw = max(5.0, min(25.0, float(t_switch_sec)))
                pair_spec = s_id[len("SWITCH::") :]
                tid_a, tid_b = pair_spec.split("__TO__", 1)
                subj_a, tr_a = _parse_trial_id(tid_a)
                subj_b, tr_b = _parse_trial_id(tid_b)
                info_a = self._trial_lookup.get(f"{subj_a}/{tr_a}", {})
                info_b = self._trial_lookup.get(f"{subj_b}/{tr_b}", {})
                fold_a, tgt_a = int(info_a.get("fold", 0)), int(info_a.get("target_idx", 0))
                fold_b, tgt_b = int(info_b.get("fold", 0)), int(info_b.get("target_idx", 0))

                def _prep_2ch_role(raw_td: dict[str, Any], raw_tgt: int, desired_role: int) -> tuple[dict[str, Any], float]:
                    idx_pair, slot = _select_2spk_pair(raw_tgt)
                    aud2 = np.asarray(raw_td["aud_16khz"], dtype=np.float32)[idx_pair]
                    azs = [_MAESTRO_AZ_DEG[idx_pair[0]], _MAESTRO_AZ_DEG[idx_pair[1]]]
                    if slot != desired_role:
                        aud2 = aud2[[1, 0]]
                        azs = [azs[1], azs[0]]
                    out_td = dict(raw_td)
                    out_td["aud_16khz"] = aud2
                    out_td["target_idx"] = int(desired_role)
                    out_td["azimuths_deg"] = azs
                    return out_td, float(azs[desired_role])

                raw_a = load_raw_maestro_trial_from_hf(
                    hf_root=self.hf_root, subj_str=subj_a, trial_str=tr_a, target_idx=tgt_a, duration_sec=self.duration_sec
                )
                raw_b = load_raw_maestro_trial_from_hf(
                    hf_root=self.hf_root, subj_str=subj_b, trial_str=tr_b, target_idx=tgt_b, duration_sec=self.duration_sec
                )
                td_a, az_pre = _prep_2ch_role(raw_a, tgt_a, 0)
                td_b, az_post = _prep_2ch_role(raw_b, tgt_b, 1)
                sw_td = build_spliced_switch_trial(td_a, td_b, t_switch_sec=t_sw, crossfade_ms=50.0)
                if abs(az_pre - az_post) < 1e-3:
                    az_post = -az_pre if abs(az_pre) > 1e-3 else 45.0
                sw_td["azimuths_deg"] = [az_pre, az_post]
                ref_model, selector, gru_model, backend_name = self._get_fold_models(fold_a)
                self._setup_pipeline(
                    ref_model=ref_model,
                    selector=selector,
                    gru_model=gru_model,
                    backend_name=backend_name,
                    trial_data=sw_td,
                    trial_id=s_id,
                    fold=fold_a,
                )
                return

            subj_str, trial_str = _parse_trial_id(s_id)
            canonical_tid = f"{subj_str}/{trial_str}"
            info = self._trial_lookup.get(canonical_tid, {})
            fold = int(info.get("fold", 0))
            target_idx = int(info.get("target_idx", 0))
            ref_model, selector, gru_model, backend_name = self._get_fold_models(fold)
            trial_data = load_raw_maestro_trial_from_hf(
                hf_root=self.hf_root,
                subj_str=subj_str,
                trial_str=trial_str,
                target_idx=target_idx,
                duration_sec=self.duration_sec,
            )
            self._setup_pipeline(
                ref_model=ref_model,
                selector=selector,
                gru_model=gru_model,
                backend_name=backend_name,
                trial_data=trial_data,
                trial_id=canonical_tid,
                fold=fold,
            )
        finally:
            self._loading_trial = None

    def set_mod_enabled(self, mod: str, enabled: bool) -> None:
        with self._lock:
            if mod in self._mod_enabled:
                self._mod_enabled[mod] = bool(enabled)

    def play(self) -> None:
        with self._lock:
            if self._trial_data is None:
                raise RuntimeError("No MAESTRO trial loaded; pass --hf-root / --h1b-dir / --selector-dir")
            self._playing = True
        self._stop_evt.clear()
        if self._infer_thread is None or not self._infer_thread.is_alive():
            self._infer_thread = threading.Thread(target=self._infer_loop, name="maestro-live-infer", daemon=True)
            self._infer_thread.start()
        if self._thread is None or not self._thread.is_alive():
            self._thread = threading.Thread(target=self._run_loop, name="maestro-live-runner", daemon=True)
            self._thread.start()

    def pause(self) -> None:
        with self._lock:
            self._playing = False

    def restart(self) -> None:
        with self._lock:
            if self._trial_data is not None:
                self._reset_cursors_locked()

    def stop(self) -> None:
        self._playing = False
        self._stop_evt.set()
        self._hop_evt.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=1.0)
        if self._infer_thread is not None and self._infer_thread.is_alive():
            self._infer_thread.join(timeout=1.0)

    def _run_loop(self) -> None:
        period_s = self.frame_ms / 1000.0
        next_t = time.perf_counter()
        while not self._stop_evt.is_set():
            with self._lock:
                playing = self._playing
            if not playing:
                time.sleep(0.02)
                next_t = time.perf_counter()
                continue
            self.step_tick(async_infer=True)
            next_t += period_s
            rem = next_t - time.perf_counter()
            if rem > 0.0005:
                time.sleep(rem)
            elif rem < -0.2:
                next_t = time.perf_counter()

    def _infer_loop(self) -> None:
        """Background neural inference thread so 20 ms audio ticks never stall."""
        while not self._stop_evt.is_set():
            self._hop_evt.wait(timeout=0.1)
            if self._stop_evt.is_set():
                break
            self._hop_evt.clear()
            with self._hop_lock:
                item = self._hop_pending
                self._hop_pending = None
            if item is None:
                continue
            trial_gen, pipe, gru_adapter, t_ms, step_dets, vad_arg = item
            self._execute_hop_inference(
                trial_gen=trial_gen,
                pipe=pipe,
                gru_adapter=gru_adapter,
                t_ms=t_ms,
                step_dets=step_dets,
                vad_arg=vad_arg,
            )

    def _execute_hop_inference(
        self,
        *,
        trial_gen: int,
        pipe: RawDynamicAADPipeline,
        gru_adapter: Any | None,
        t_ms: float,
        step_dets: list[SourceDetection],
        vad_arg: dict[str, bool] | None,
    ) -> None:
        """Run hop neural models without holding `self._lock` and atomically publish outputs."""
        with self._infer_lock:
            if trial_gen != self._trial_gen:
                return
            if gru_adapter is not None:
                avail_64 = min(pipe.eeg_ring.total_written, *(r.total_written for r in pipe.aud_rings))
                min_samples = (
                    pipe.window_samples
                    if pipe.fast_lock_min_samples is None
                    else min(pipe.window_samples, pipe.fast_lock_min_samples)
                )
                if avail_64 >= min_samples:
                    gru_adapter.prepare_hop(pipe=pipe, end_64=int(avail_64), detections=step_dets, has_doa=True)

            res = pipe.step_if_ready(
                t_ms=t_ms,
                detections=step_dets,
                has_doa=True,
                deadline_budget_ms=self.hop_sec * 1000.0,
                stream_vad=vad_arg,
            )
        if not res.get("warmed_up"):
            return
        with self._lock:
            if trial_gen != self._trial_gen:
                return
            tg = res.get("target_gains_lin") or {}
            self._cur_gains = {f"sep_{k}": float(tg.get(f"sep_{k}", 1.0)) for k in range(2)}
            self._latest_s_ea = [float(x) for x in res["s_ea"][:2]]
            self._latest_probs = [float(x) for x in res["probs"][:2]]
            self._latest_alpha_gaze = [float(x) for x in res["alpha_gaze"][:2]]
            self._latest_alpha_imu = [float(x) for x in res["alpha_imu"][:2]]
            self._latest_margin = float(res["margin"])
            self._latest_active_spk = int(np.argmax(np.asarray(self._latest_probs)))
            self._latest_gains_db = [
                round(20.0 * math.log10(max(self._cur_gains[f"sep_{k}"], 1e-6)), 2) for k in range(2)
            ]
            self._latest_cp_prob = float(res.get("changepoint_prob", 0.0))
            self._latest_switch_prob = float(res.get("switch_prob", 0.0))
            self._latest_switch_reset = bool(res.get("switch_reset", False))
            self._latest_vad_frozen = bool(res.get("vad_frozen", False))
            self._latest_warmed_up = True
            self._latest_nn_ms = float(res.get("ref_caad_ms", 0.0)) + float(res.get("dynamic_selector_ms", 0.0))
            self._latest_e2e_ms = float(res.get("total_hop_ms", 0.0)) + self._latest_sep_ms

    def step_tick(self, *, async_infer: bool = False) -> None:
        """Advance one 20 ms frame (`async_infer=True` in real-time thread so audio never stalls)."""
        hop_job: tuple[int, Any, Any, float, list[SourceDetection], dict[str, bool] | None] | None = None
        with self._lock:
            if self._trial_data is None or self._pipe is None or self._arr is None or self._doa is None or self._mixer is None:
                return
            if self._tk >= self._n_ticks:
                if self.loop:
                    self._reset_cursors_locked()
                else:
                    self._playing = False
                    return

            tk = self._tk
            self._tk += 1
            t_sec = (tk + 1) * (self.frame_ms / 1000.0)
            t_ms = t_sec * 1000.0

            frame_aud = int(round((self.frame_ms / 1000.0) * 16000))
            frame_eeg = int(round((self.frame_ms / 1000.0) * 500))
            s0, s1 = tk * frame_aud, (tk + 1) * frame_aud
            e0, e1 = tk * frame_eeg, (tk + 1) * frame_eeg

            aud_2 = self._trial_data["aud_2ch"]
            eeg_500 = self._trial_data["eeg_500hz"]
            gaze_t = self._trial_data["gaze_t"]
            gaze_xyz = self._trial_data["gaze_xyz"]
            gaze_valid = self._trial_data["gaze_valid"]
            pupil_lr = self._trial_data.get("gaze_pupil_lr")
            imu_t = self._trial_data["imu_t"]
            imu_acc = self._trial_data["imu_acc"]
            imu_gyro = self._trial_data["imu_gyro"]

            # 1. Virtual 2-mic mixture + GCC-PHAT DOA + Separation/Rendering
            chunk2 = aud_2[:, s0:s1]
            mic_f = self._arr.mix_chunk(chunk2, self._azimuths_deg)
            self._doa.push_audio(mic_f)
            self._mic_ring = np.concatenate([self._mic_ring[:, frame_aud:], mic_f.astype(np.float64)], axis=1)
            raw_mix = 0.5 * (mic_f[0] + mic_f[1]).astype(np.float64)
            raw_mix_clean = 0.5 * (chunk2[0] + chunk2[1]).astype(np.float64)

            t_sep0 = time.perf_counter()
            if self.sep_mode == "sepformer" and self._boundary is not None:
                streams = self._boundary.separate(raw_mix)
                enhanced = self._boundary.mixer.render(streams, self._cur_gains).astype(np.float64)
                log = getattr(self._boundary.separator, "step_ms_log", None)
                self._latest_sep_ms = float(log[-1]) if log else (time.perf_counter() - t_sep0) * 1000.0
            else:
                streams = {"sep_0": chunk2[0], "sep_1": chunk2[1]}
                enhanced = self._mixer.render(streams, self._cur_gains).astype(np.float64)
                self._latest_sep_ms = (time.perf_counter() - t_sep0) * 1000.0

            sep_arr = np.stack([streams["sep_0"], streams["sep_1"]], axis=0)
            self._sep_ring = np.concatenate([self._sep_ring[:, frame_aud:], sep_arr], axis=1)
            self._latest_spk_rms = [
                float(np.sqrt(np.mean(sep_arr[0] ** 2) + 1e-12)),
                float(np.sqrt(np.mean(sep_arr[1] ** 2) + 1e-12)),
            ]
            if self._vad is not None:
                vad_res = self._vad.update_streams(streams, sample_rate_hz=16000)
                self._latest_spk_vad = [bool(vad_res.get("sep_0", False)), bool(vad_res.get("sep_1", False))]
            else:
                self._latest_spk_vad = [True, True]

            self._audio_seq += 1
            aseq = self._audio_seq
            if self.on_audio_chunk is not None:
                self.on_audio_chunk(aseq, raw_mix_clean, enhanced)
            if self.audio_queue.full():
                try:
                    self.audio_queue.get_nowait()
                except queue.Empty:
                    pass
            self.audio_queue.put_nowait((aseq, raw_mix_clean.copy(), enhanced.copy()))

            # 2. Push EEG / Audio / Gaze / IMU into RawDynamicAADPipeline
            self._eeg_fifo.append(eeg_500[e0:e1])
            if tk < self._delay_ticks:
                return

            tk_phys = tk - self._delay_ticks
            t_phys_sec = (tk_phys + 1) * (self.frame_ms / 1000.0)

            sep_4 = np.zeros((4, sep_arr.shape[1]), dtype=sep_arr.dtype)
            sep_4[:2] = sep_arr
            aud_dsp_ms = self._pipe.push_audio_chunk(sep_4)
            eeg_dsp_ms = self._pipe.push_eeg_chunk(self._eeg_fifo.popleft())

            gi_dsp_ms = 0.0
            g_next = int(np.searchsorted(gaze_t, t_phys_sec, side="right"))
            if g_next > self._g_cur:
                gi_dsp_ms += self._pipe.push_gaze_samples(
                    gaze_t[self._g_cur : g_next],
                    gaze_xyz[self._g_cur : g_next],
                    gaze_valid[self._g_cur : g_next],
                )
                if pupil_lr is not None and g_next > 0:
                    p_slice = pupil_lr[max(0, g_next - 1)]
                    fin = p_slice[np.isfinite(p_slice)]
                    if len(fin) > 0:
                        self._latest_pupil_mm = float(np.mean(fin))
                self._g_cur = g_next

            i_next = int(np.searchsorted(imu_t, t_phys_sec, side="right"))
            if i_next > self._i_cur:
                gi_dsp_ms += self._pipe.push_imu_samples(
                    imu_t[self._i_cur : i_next],
                    imu_acc[self._i_cur : i_next],
                    imu_gyro[self._i_cur : i_next],
                    covered_until_rel_sec=t_phys_sec,
                )
                acc_body = TOBII_SENSOR_TO_BODY @ np.asarray(imu_acc[i_next - 1], dtype=np.float64)
                gyro_body = TOBII_SENSOR_TO_BODY @ np.asarray(imu_gyro[i_next - 1], dtype=np.float64)
                vqf = getattr(self._pipe.imu_prep, "vqf", None)
                if vqf is not None:
                    gyro_body = gyro_body - vqf.bias_dps
                if np.all(np.isfinite(acc_body)):
                    self._latest_accel_mps2 = acc_body.tolist()
                if np.all(np.isfinite(gyro_body)):
                    self._latest_omega_dps = gyro_body.tolist()
                self._i_cur = i_next
            else:
                self._pipe.imu_prep.advance_clock_to(t_phys_sec)

            self._latest_dsp_ms = eeg_dsp_ms + aud_dsp_ms + gi_dsp_ms

            # 3. Every hop_sec, run DOA + RefCAADModel + DynamicCandidateAADNet
            hops_every_ticks = max(1, int(round((self.hop_sec * 1000.0) / self.frame_ms)))
            if (tk_phys + 1) % hops_every_ticks == 0:
                gcc_dets = self._doa.detect_sources()
                gcc_azs = sorted(math.degrees(math.atan2(float(d.direction[0]), float(d.direction[2]))) for d in gcc_dets)
                if len(gcc_azs) >= 2:
                    if self.sep_mode == "sepformer":
                        s71 = importlib.import_module("scripts.71_realtime_neural_aad_e2e")
                        matched, self._sep_phat_ema = s71._match_sep_streams_to_doa(
                            self._sep_ring,
                            self._mic_ring,
                            gcc_azs,
                            sep_phat_ema=self._sep_phat_ema,
                            delay_hint_smp=int(self._delay_ticks * frame_aud),
                        )
                        if len(matched) == 2:
                            self._last_matched_azs = matched
                    else:
                        # Match the 2 GCC-PHAT peaks to the 2 oracle stream azimuths by proximity
                        a0, a1 = gcc_azs[0], gcc_azs[-1]
                        if abs(a0 - self._azimuths_deg[0]) + abs(a1 - self._azimuths_deg[1]) <= abs(a1 - self._azimuths_deg[0]) + abs(a0 - self._azimuths_deg[1]):
                            self._last_matched_azs = [a0, a1]
                        else:
                            self._last_matched_azs = [a1, a0]

                est_azs = self._last_matched_azs if self._last_matched_azs is not None else self._azimuths_deg
                self._latest_est_az = [float(est_azs[0]), float(est_azs[1])]
                step_dets = [
                    SourceDetection(
                        direction=np.array([math.sin(math.radians(az)), 0.0, math.cos(math.radians(az))]),
                        confidence=0.85,
                        stream_id=f"sep_{k}",
                        source_id=f"sep_{k}",
                    )
                    for k, az in enumerate(est_azs)
                ]

                vad_arg = (
                    {"sep_0": self._latest_spk_vad[0], "sep_1": self._latest_spk_vad[1]}
                    if self.enable_vad
                    else None
                )
                hop_job = (
                    self._trial_gen,
                    self._pipe,
                    self._gru_adapter,
                    t_ms,
                    step_dets,
                    vad_arg,
                )

        if hop_job is not None:
            if async_infer:
                with self._hop_lock:
                    self._hop_pending = hop_job
                self._hop_evt.set()
            else:
                self._execute_hop_inference(
                    trial_gen=hop_job[0],
                    pipe=hop_job[1],
                    gru_adapter=hop_job[2],
                    t_ms=hop_job[3],
                    step_dets=hop_job[4],
                    vad_arg=hop_job[5],
                )

    def get_telemetry_frame(self) -> dict[str, Any]:
        """Build a canonical `TelemetryFrame v1` dict from the live MAESTRO pipeline state."""
        with self._lock:
            self._seq += 1
            t_sec = round(self._tk * (self.frame_ms / 1000.0), 3)

            # Real 64 Hz EEG samples (z-scored against short 2.0 s ring so subject switches recover quickly)
            if self._pipe is not None and self._pipe.eeg_ring.total_written > 0:
                tot = self._pipe.eeg_ring.total_written
                diff = tot - self._last_eeg_read
                if diff > 0:
                    n_new = min(8, diff)
                    eeg_w = self._pipe.eeg_ring.read_window_ending_at(tot, n_new).astype(np.float64)
                    ref_len = min(tot, 128)
                    if ref_len >= 8:
                        ref_w = self._pipe.eeg_ring.read_window_ending_at(tot, ref_len).astype(np.float64)
                        mu = np.mean(ref_w, axis=0, keepdims=True)
                        sd = np.std(ref_w, axis=0, keepdims=True)
                        eeg_w = np.clip((eeg_w - mu) / np.maximum(sd, 1e-9), -4.0, 4.0)
                    self._last_eeg_read = tot
                    eeg_samples = [[round(float(v), 4) for v in eeg_w[:, ch]] for ch in range(6)]
                else:
                    eeg_samples = [[] for _ in range(6)]
            else:
                eeg_samples = [[] for _ in range(6)]

            # Real VQF6D head pose
            vqf = getattr(self._pipe.imu_prep, "vqf", None) if self._pipe is not None else None
            if vqf is not None and vqf.n_updates > 0 and np.all(np.isfinite(vqf.q)):
                quat = [round(float(q), 5) for q in vqf.q.tolist()]
                roll_deg, pitch_deg = vqf.tilt_deg()
                yaw_deg = float(np.degrees(vqf.relative_yaw_rad(10.0)))
                if not (math.isfinite(yaw_deg) and math.isfinite(pitch_deg) and math.isfinite(roll_deg)):
                    yaw_deg, pitch_deg, roll_deg = 0.0, 0.0, 0.0
            else:
                quat = [1.0, 0.0, 0.0, 0.0]
                yaw_deg, pitch_deg, roll_deg = 0.0, 0.0, 0.0

            # Real GazeTracker 64 Hz state (hold last valid gaze angle across blinks to prevent 0-deg snaps)
            if self._pipe is not None and self._pipe.gaze_tracker.ring.total_written > 0:
                gw = self._pipe.gaze_tracker.ring.read_window_ending_at(
                    self._pipe.gaze_tracker.ring.total_written, 1
                )[0]
                gx, gy, gz = float(gw[0]), float(gw[1]), float(gw[2])
                g_valid = bool(gw[3] > 0.5)
                if g_valid:
                    self._last_valid_gaz_az = float(np.degrees(np.arctan2(gx, gz)))
                    self._last_valid_gaz_el = float(np.degrees(np.arcsin(np.clip(gy, -1.0, 1.0))))
                gaz_az = self._last_valid_gaz_az
                gaz_el = self._last_valid_gaz_el
            else:
                gx, gy, gz, g_valid, gaz_az, gaz_el = 0.0, 0.0, 1.0, False, 0.0, 0.0

            # Real Gammatone 8-band envelopes (normalized against trailing 5 s peak for visible bars)
            gammatone = []
            for k in range(2):
                if self._pipe is not None and self._pipe.aud_rings[k].total_written > 0:
                    tot_a = self._pipe.aud_rings[k].total_written
                    aw = self._pipe.aud_rings[k].read_window_ending_at(tot_a, 1)[0].astype(np.float64)
                    ref_a = self._pipe.aud_rings[k].read_window_ending_at(tot_a, min(tot_a, 320)).astype(np.float64)
                    scale_a = float(np.percentile(ref_a, 95)) if ref_a.size else 0.1
                    aw_norm = np.clip(aw / max(scale_a, 1e-4), 0.0, 1.0)
                    gammatone.append([round(float(v), 4) for v in aw_norm])
                else:
                    gammatone.append([0.0] * 8)

            cur_target_slot = self._target_slot
            if (
                self._switch_t_sec is not None
                and self._post_switch_target_slot is not None
                and t_sec >= self._switch_t_sec
            ):
                cur_target_slot = self._post_switch_target_slot

            if not self._latest_warmed_up:
                switch_state = "WARMING"
            elif self._latest_vad_frozen:
                switch_state = "FROZEN_SILENCE"
            elif self._latest_cp_prob >= 0.40 or self._latest_switch_prob >= 0.55 or self._latest_switch_reset:
                switch_state = "SWITCHING"
            else:
                switch_state = "LOCKED"

            return {
                "v": 1,
                "seq": self._seq,
                "t_sec": t_sec,
                "mode": "replay",
                "phase": "LOADING" if self._loading_trial else ("PLAYING" if self._playing else "PAUSED"),
                "head": {
                    "quat": quat,
                    "euler_deg": [round(yaw_deg, 2), round(pitch_deg, 2), round(roll_deg, 2)],
                    "omega_dps": [round(float(v), 2) for v in self._latest_omega_dps],
                    "accel_mps2": [round(float(v), 3) for v in self._latest_accel_mps2],
                },
                "gaze": {
                    "xyz": [round(gx, 4), round(gy, 4), round(gz, 4)],
                    "az_deg": round(gaz_az, 2),
                    "el_deg": round(gaz_el, 2),
                    "world_az_deg": round(yaw_deg + gaz_az, 2),
                    "valid": g_valid and self._mod_enabled["gaze"],
                    "pupil_mm": round(self._latest_pupil_mm, 2),
                },
                "eeg": {
                    "channels": EEG_CH_NAMES,
                    "samples_64hz": eeg_samples,
                    "enabled": self._mod_enabled["eeg"],
                },
                "audio": {
                    "est_az_deg": [round(a, 1) for a in self._latest_est_az],
                    "spk_rms": [round(r, 5) for r in self._latest_spk_rms],
                    "spk_vad": list(self._latest_spk_vad),
                    "gammatone_8band": gammatone,
                    "sep_mode": self.sep_mode,
                    "audio_active": self._playing,
                    "audio_error": None,
                },
                "aad": {
                    "s_ea": [round(v, 3) for v in self._latest_s_ea],
                    "s_gaze": [round(v, 3) for v in self._latest_s_gaze],
                    "s_imu": [round(v, 3) for v in self._latest_s_imu],
                    "alpha_gaze": round(float(np.mean(self._latest_alpha_gaze)), 3),
                    "alpha_imu": round(float(np.mean(self._latest_alpha_imu)), 3),
                    "probs": [round(v, 4) for v in self._latest_probs],
                    "margin": round(self._latest_margin, 4),
                    "active_spk": self._latest_active_spk,
                    "gains_db": [round(v, 2) for v in self._latest_gains_db],
                    "mod_enabled": dict(self._mod_enabled),
                    "backend": self._backend_name,
                    "switch_state": switch_state,
                    "changepoint_prob": round(max(self._latest_cp_prob, self._latest_switch_prob), 4),
                    "vad_frozen": bool(self._latest_vad_frozen),
                },
                "latency": {
                    "sep_ms": round(self._latest_sep_ms, 2),
                    "dsp_ms": round(self._latest_dsp_ms, 2),
                    "nn_ms": round(self._latest_nn_ms, 2),
                    "e2e_ms": round(self._latest_e2e_ms, 1),
                },
                "replay": {
                    "trial_id": self._current_trial_meta.get("trial_id"),
                    "fold": self._current_trial_meta.get("fold"),
                    "target_slot": cur_target_slot,
                    "t_switch_sec": self._switch_t_sec,
                    "loading_trial": self._loading_trial,
                    "playing": self._playing,
                    "t_trial_sec": t_sec,
                    "duration_sec": round(self._n_ticks * (self.frame_ms / 1000.0), 2),
                    "available_trials": self.available_trials(limit=40),
                },
            }

    @staticmethod
    def _write_wav_pcm16(path: Path, x: np.ndarray, sr: int = 16000) -> None:
        arr = np.asarray(x, dtype=np.float64).reshape(-1)
        rms = float(np.sqrt(np.mean(arr * arr) + 1e-12))
        if rms > 1e-6:
            arr = arr * (0.09 / rms)
        peak = float(np.max(np.abs(arr))) if arr.size else 0.0
        if peak > 0.88:
            arr = arr * (0.88 / peak)
        pcm = np.clip(np.round(arr * 32767.0), -32768, 32767).astype("<i2")
        with wave.open(str(path), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(int(sr))
            wf.writeframes(pcm.tobytes())

    def export_replay_bundle(self, out_dir: Path) -> Path:
        """Run the loaded trial unpaced end-to-end and write raw_mix.wav, enhanced.wav, telemetry.json."""
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        with self._lock:
            if self._trial_data is None:
                raise RuntimeError("No MAESTRO trial loaded.")
            was_playing = self._playing
            self._playing = False
            self._reset_cursors_locked()
            n_ticks = int(self._n_ticks)
            meta = dict(self._current_trial_meta)
            target_slot = int(self._target_slot)
            sep_mode = str(self.sep_mode)
            fps = 1000.0 / float(self.frame_ms)

        raw_chunks: list[np.ndarray] = []
        enh_chunks: list[np.ndarray] = []
        frames: list[dict[str, Any]] = []

        prev_cb = self.on_audio_chunk
        self.on_audio_chunk = lambda _seq, r, e: (raw_chunks.append(r.copy()), enh_chunks.append(e.copy()))
        try:
            for _ in range(n_ticks):
                self.step_tick()
                frames.append(self.get_telemetry_frame())
        finally:
            self.on_audio_chunk = prev_cb

        raw_all = np.concatenate(raw_chunks) if raw_chunks else np.zeros(16000, dtype=np.float64)
        enh_all = np.concatenate(enh_chunks) if enh_chunks else np.zeros(16000, dtype=np.float64)
        self._write_wav_pcm16(out_dir / "raw_mix.wav", raw_all, sr=16000)
        self._write_wav_pcm16(out_dir / "enhanced.wav", enh_all, sr=16000)

        bundle = {
            "trial_id": meta.get("trial_id"),
            "fold": meta.get("fold"),
            "target_slot": target_slot,
            "t_switch_sec": self._switch_t_sec,
            "sep_mode": sep_mode,
            "duration_sec": round(n_ticks * (self.frame_ms / 1000.0), 2),
            "fps": round(fps, 3),
            "available_trials": self.available_trials(),
            "frames": _sanitize_json(frames),
        }
        (out_dir / "telemetry.json").write_text(json.dumps(bundle, allow_nan=False), encoding="utf-8")

        with self._lock:
            self._reset_cursors_locked()
            self._playing = was_playing
        return out_dir
