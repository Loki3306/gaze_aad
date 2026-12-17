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

from src.deployment.imu_streaming_preprocessor import TOBII_SENSOR_TO_BODY
from src.deployment.audio_renderer import MonoExtractionBoundary, RendererConfig, StreamMixerRenderer
from src.deployment.audio_source_manager import SourceDetection
from src.deployment.gcc_phat_doa import CausalGCCPhatDOA
from src.deployment.raw_realtime_pipeline import RawDynamicAADPipeline
from src.deployment.stage3_6_streaming_runtime import (
    DynamicAADRuntimeConfig,
    DynamicAADStreamingRuntime,
)
from src.deployment.virtual_mic_array import VirtualArrayConfig, VirtualHeadsetArray
from src.evaluation.melt_telemetry import MELTCollector
from src.models.dynamic_candidate_aad import DynamicCandidateAADNet
from src.models.ref_c_aad import RefCAADModel

REPO_ROOT = Path(__file__).resolve().parents[2]
EEG_CH_NAMES = ["FC5", "T7", "CP5", "FC6", "T8", "CP6"]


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


def auto_discover_maestro_paths(
    *,
    h1b_dir: Path | None = None,
    selector_dir: Path | None = None,
    oof_npz: Path | None = None,
    split_manifest: Path | None = None,
    hf_root: Path | None = None,
    models_root: Path | None = None,
) -> MaestroDiscoveredPaths:
    """Auto-discover checkpoints, OOF npz, split manifest, and HF cache under `data_cache/models/`."""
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

    return MaestroDiscoveredPaths(
        h1b_dir=h1b_dir,
        selector_dir=selector_dir,
        oof_npz=oof_npz,
        split_manifest=split_manifest,
        hf_root=hf_root,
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
        trial_id: str | None = None,
        sep_mode: str = "oracle_streams",
        device: str = "cpu",
        hop_sec: float = 0.5,
        frame_ms: float = 20.0,
        duration_sec: float = 30.0,
        loop: bool = True,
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
        self.on_audio_chunk = on_audio_chunk

        paths = auto_discover_maestro_paths(
            h1b_dir=h1b_dir,
            selector_dir=selector_dir,
            oof_npz=oof_npz,
            split_manifest=split_manifest,
            hf_root=hf_root,
        )
        self.h1b_dir = paths.h1b_dir
        self.selector_dir = paths.selector_dir
        self.oof_npz = paths.oof_npz
        self.split_manifest = paths.split_manifest
        self.hf_root = paths.hf_root

        self._lock = threading.Lock()
        self._stop_evt = threading.Event()
        self._playing = False
        self._thread: threading.Thread | None = None
        self.audio_queue: queue.Queue[tuple[int, np.ndarray, np.ndarray]] = queue.Queue(maxsize=64)

        self._trial_catalog: list[dict[str, Any]] = self._build_trial_catalog()
        self._fold_cache: dict[int, tuple[RefCAADModel, DynamicCandidateAADNet]] = {}
        self._separator: Any = None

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
        self._azimuths_deg: list[float] = [-67.5, -22.5]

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
        if trial_id is not None or (self.h1b_dir is not None and self.selector_dir is not None and self.hf_root is not None):
            init_id = trial_id or (self._trial_catalog[0]["trial_id"] if self._trial_catalog else "S04/eval_016")
            self.select_trial(init_id)

    def _build_trial_catalog(self) -> list[dict[str, Any]]:
        """Build available `(trial_id, fold, subject_str, trial_str, target_idx)` list."""
        catalog: list[dict[str, Any]] = []
        if self.oof_npz is not None and self.split_manifest is not None and self.oof_npz.exists() and self.split_manifest.exists():
            s68 = importlib.import_module("scripts.68_batch_raw_realtime_eval")
            picked = s68.select_stratified_outer_trials(
                oof_npz=self.oof_npz,
                split_manifest=self.split_manifest,
                n_trials=20,
                seed=42,
            )
            for tr in picked:
                tid = f"{tr['subject_str']}/{tr['trial_str']}"
                if self.hf_root is not None:
                    eeg_pq = self.hf_root / "data" / "eeg" / f"subject={tr['subject_str']}" / f"trial={tr['trial_str']}.parquet"
                    if not eeg_pq.exists():
                        continue
                catalog.append(
                    {
                        "trial_id": tid,
                        "fold": int(tr["fold"]),
                        "subject_str": tr["subject_str"],
                        "trial_str": tr["trial_str"],
                        "target_idx": int(tr["target_idx"]),
                    }
                )
        if not catalog and self.hf_root is not None and (self.hf_root / "data" / "eeg").exists():
            for subj_dir in sorted((self.hf_root / "data" / "eeg").glob("subject=S*")):
                subj_str = subj_dir.name.split("=", 1)[1]
                for pq in sorted(subj_dir.glob("trial=*.parquet"))[:5]:
                    trial_str = pq.stem.split("=", 1)[1]
                    catalog.append(
                        {
                            "trial_id": f"{subj_str}/{trial_str}",
                            "fold": 0,
                            "subject_str": subj_str,
                            "trial_str": trial_str,
                            "target_idx": 0,
                        }
                    )
        return catalog

    def available_trials(self) -> list[str]:
        return [c["trial_id"] for c in self._trial_catalog]

    def _get_fold_models(self, fold: int) -> tuple[RefCAADModel, DynamicCandidateAADNet]:
        if fold not in self._fold_cache:
            if self.h1b_dir is None or self.selector_dir is None:
                raise FileNotFoundError(
                    "Missing H1b or Selector checkpoint directory. Pass --h1b-dir and --selector-dir or place fold checkpoints in data_cache/models/."
                )
            self._fold_cache[fold] = load_fold_models(
                fold=fold,
                h1b_ckpt_dir=self.h1b_dir,
                selector_ckpt_dir=self.selector_dir,
            )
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
        ref_model, selector = self._get_fold_models(fold)
        self._setup_pipeline(ref_model=ref_model, selector=selector, trial_data=trial_data, trial_id=trial_id, fold=fold)

    def _setup_pipeline(
        self,
        *,
        ref_model: RefCAADModel,
        selector: DynamicCandidateAADNet,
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
            "moderate_target_gain_db": 2.5,
            "moderate_competitor_gain_db": -14.0,
            "high_target_gain_db": 3.0,
            "high_competitor_gain_db": -24.0,
            "competitor_floor_db": -24.0,
        }
        melt = MELTCollector(run_id=f"maestro_live_{trial_id.replace('/', '_')}")
        cfg = DynamicAADRuntimeConfig(
            k_max=4,
            hop_sec=self.hop_sec,
            filter_mode="ema",
            controller_mode="A_conf",
            sample_rate_hz=16000,
            mix_reference_k=1.0,
            confirm_hits=1,
            ema_tau_sec=0.75,
            controller_cfg_overrides=ctrl_overrides,
        )
        runtime = DynamicAADStreamingRuntime(selector, cfg=cfg, melt=melt, device="cpu")
        if hasattr(self, "_sel_hook_handle") and self._sel_hook_handle is not None:
            self._sel_hook_handle.remove()
        self._sel_hook_handle = selector.register_forward_hook(_sel_hook)

        pipe = RawDynamicAADPipeline(
            ref_model=ref_model,
            runtime=runtime,
            window_samples_64hz=640,
            fast_lock_min_sec=1.5,
            device=self.device,
            n_audio_streams=4,
        )

        raw_target = int(trial_data.get("target_idx", 0))
        src_indices, target_slot = _select_2spk_pair(raw_target)
        aud_4 = np.asarray(trial_data["aud_16khz"], dtype=np.float64)
        aud_2 = aud_4[src_indices].copy()
        rms = np.sqrt(np.mean(aud_2 ** 2, axis=1, keepdims=True) + 1e-12)
        aud_2 = aud_2 / rms * 0.08
        azs = [_MAESTRO_AZ_DEG[i] for i in src_indices]

        prepared = dict(trial_data)
        prepared["aud_2ch"] = aud_2

        with self._lock:
            self._current_trial_meta = {"trial_id": trial_id, "fold": int(fold), "target_slot": target_slot}
            self._trial_data = prepared
            self._src_indices = src_indices
            self._target_slot = target_slot
            self._azimuths_deg = azs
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
        self._pipe.reset(session_id=f"live_{self._current_trial_meta.get('trial_id', '0')}")
        self._arr.reset()
        self._doa.reset()
        if self._mixer is not None:
            self._mixer.reset()
        if self._boundary is not None:
            self._boundary.separator.reset()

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

    def select_trial(self, trial_id: str) -> None:
        """Load and reset to `trial_id` (e.g. `'S01/eval_001'`)."""
        subj_str, trial_str = _parse_trial_id(trial_id)
        fold = 0
        target_idx = 0
        for item in self._trial_catalog:
            if item["subject_str"] == subj_str and item["trial_str"] == trial_str:
                fold = int(item["fold"])
                target_idx = int(item["target_idx"])
                break
        if self.hf_root is None:
            raise FileNotFoundError("Missing --hf-root (MAESTRO raw dataset directory)")
        ref_model, selector = self._get_fold_models(fold)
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
            trial_data=trial_data,
            trial_id=f"{subj_str}/{trial_str}",
            fold=fold,
        )

    def set_mod_enabled(self, mod: str, enabled: bool) -> None:
        with self._lock:
            if mod in self._mod_enabled:
                self._mod_enabled[mod] = bool(enabled)

    def play(self) -> None:
        with self._lock:
            if self._trial_data is None:
                raise RuntimeError("No MAESTRO trial loaded; pass --hf-root / --h1b-dir / --selector-dir")
            self._playing = True
        if self._thread is None or not self._thread.is_alive():
            self._stop_evt.clear()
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
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=1.0)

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
            self.step_tick()
            next_t += period_s
            rem = next_t - time.perf_counter()
            if rem > 0.0005:
                time.sleep(rem)
            elif rem < -0.2:
                next_t = time.perf_counter()

    def step_tick(self) -> None:
        """Advance one 20 ms frame synchronously (also callable directly in tests)."""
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

                res = self._pipe.step_if_ready(
                    t_ms=t_ms,
                    detections=step_dets,
                    has_doa=True,
                    deadline_budget_ms=self.hop_sec * 1000.0,
                )
                if res.get("warmed_up"):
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
                    self._latest_nn_ms = float(res.get("ref_caad_ms", 0.0)) + float(res.get("dynamic_selector_ms", 0.0))
                    self._latest_e2e_ms = float(res.get("total_hop_ms", 0.0)) + self._latest_sep_ms

    def get_telemetry_frame(self) -> dict[str, Any]:
        """Build a canonical `TelemetryFrame v1` dict from the live MAESTRO pipeline state."""
        with self._lock:
            self._seq += 1
            t_sec = round(self._tk * (self.frame_ms / 1000.0), 3)

            # Real 64 Hz EEG samples (z-scored against trailing 10 s ring so uV/V signals display cleanly)
            if self._pipe is not None and self._pipe.eeg_ring.total_written > 0:
                tot = self._pipe.eeg_ring.total_written
                n_new = max(1, min(8, tot - self._last_eeg_read))
                eeg_w = self._pipe.eeg_ring.read_window_ending_at(tot, n_new).astype(np.float64)  # (n_new, 6)
                ref_len = min(tot, 640)
                if ref_len >= 16:
                    ref_w = self._pipe.eeg_ring.read_window_ending_at(tot, ref_len).astype(np.float64)
                    mu = np.mean(ref_w, axis=0, keepdims=True)
                    sd = np.std(ref_w, axis=0, keepdims=True)
                    eeg_w = np.clip((eeg_w - mu) / np.maximum(sd, 1e-9), -4.0, 4.0)
                self._last_eeg_read = tot
                eeg_samples = [[round(float(v), 4) for v in eeg_w[:, ch]] for ch in range(6)]
            else:
                eeg_samples = [[0.0] for _ in range(6)]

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

            return {
                "v": 1,
                "seq": self._seq,
                "t_sec": t_sec,
                "mode": "replay",
                "phase": "PLAYING" if self._playing else "PAUSED",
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
                    "target_slot": self._target_slot,
                    "playing": self._playing,
                    "t_trial_sec": t_sec,
                    "duration_sec": round(self._n_ticks * (self.frame_ms / 1000.0), 2),
                    "available_trials": self.available_trials(),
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

        for _ in range(n_ticks):
            self.step_tick()
            while True:
                try:
                    _, raw_c, enh_c = self.audio_queue.get_nowait()
                    raw_chunks.append(raw_c)
                    enh_chunks.append(enh_c)
                except queue.Empty:
                    break
            frames.append(self.get_telemetry_frame())

        raw_all = np.concatenate(raw_chunks) if raw_chunks else np.zeros(16000, dtype=np.float64)
        enh_all = np.concatenate(enh_chunks) if enh_chunks else np.zeros(16000, dtype=np.float64)
        self._write_wav_pcm16(out_dir / "raw_mix.wav", raw_all, sr=16000)
        self._write_wav_pcm16(out_dir / "enhanced.wav", enh_all, sr=16000)

        bundle = {
            "trial_id": meta.get("trial_id"),
            "fold": meta.get("fold"),
            "target_slot": target_slot,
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
