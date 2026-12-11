"""Frozen H1b checkpoint manager, hardware compatibility gate, and stage-timed Mode A runtime."""

from __future__ import annotations

import hashlib
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from scipy.signal import butter, sosfilt, sosfiltfilt
import torch

from src.models.ref_c_aad import RefCAADModel
from src.preprocessing.audio_preprocessing import AUDIO_FS_RAW, N_SPEAKERS
from src.preprocessing.eeg_preprocessing import EEG_FS_RAW, TARGET_FS, resample_signal, zscore_channels
from src.preprocessing.montage import filter_reference_subset_eeg, resolve_montage_channels
from src.preprocessing.multiband_audio import (
    DEFAULT_F_HIGH_HZ,
    DEFAULT_F_LOW_HZ,
    DEFAULT_GAMMATONE_CHANNELS,
    DEFAULT_GAMMATONE_GROUPS,
    DEFAULT_POWER_COMPRESS,
    _cached_gammatone_filterbank,
    _gammatone_rectified_groups_torch,
    equalize_modulation_4_8_hz,
    quantile_match_multiband_candidates,
)
from src.preprocessing.windowing import window_trial_arrays
from src.synchronization.clock_alignment import get_audio_device_start_unix, map_eeg_to_unix
from src.synchronization.timing_parser import TrialTimingInfo

FROZEN_H1B_CHANNELS: tuple[str, ...] = ("FC5", "T7", "CP5", "FC6", "T8", "CP6")

FROZEN_H1B_CONFIG: dict[str, Any] = {
    "model": "RefCAADModel",
    "eeg_backbone": "ref_c",
    "montage": "temporal_6ch_fc_cp",
    "channels": list(FROZEN_H1B_CHANNELS),
    "n_eeg_ch": 6,
    "eeg_fs_raw_hz": EEG_FS_RAW,
    "audio_fs_raw_hz": AUDIO_FS_RAW,
    "model_fs_hz": TARGET_FS,
    "ref_mode": "good_subset_car",
    "bad_ch_policy": "keep",
    "align_mode": "legacy",
    "norm_mode": "group",
    "n_segments": 5,
    "audio_feature_type": "gammatone8_modeq4_8_qmatch",
    "n_gammatone_filters": DEFAULT_GAMMATONE_CHANNELS,
    "n_audio_bands": DEFAULT_GAMMATONE_GROUPS,
    "window_sec": 10.0,
    "hop_sec": 5.0,
    "n_candidates": N_SPEAKERS,
    "frozen_10s_reference_acc": 0.424375,
}

STAGE_LATENCY_KEYS: tuple[str, ...] = (
    "eeg_packet_rx_ms",
    "audio_packet_rx_ms",
    "sync_align_ms",
    "eeg_preproc_ms",
    "eeg_resample_ms",
    "gammatone_extract_ms",
    "audio_resample_norm_ms",
    "mod_eq_ms",
    "qmatch_ms",
    "tensor_transfer_ms",
    "model_forward_ms",
    "candidate_scoring_ms",
    "final_decision_ms",
    "total_window_processing_ms",
)


def compute_file_sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def sync_accelerator(device: torch.device) -> None:
    """Synchronize asynchronous device queues before/after wall-clock timing."""
    if device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize(device)


def validate_hardware_stream_spec(
    ch_names: Sequence[str],
    eeg_fs_hz: float,
    audio_fs_hz: float,
    n_audio_streams: int,
    strict: bool = True,
) -> dict[str, Any]:
    """Hardware compatibility gate verifying physical/recorded stream matches frozen H1b expectations."""
    upper_map = {str(c).upper(): str(c) for c in ch_names}
    missing = [ch for ch in FROZEN_H1B_CHANNELS if ch.upper() not in upper_map]
    issues: list[str] = []
    if missing:
        issues.append(
            f"Missing required H1b scalp channels {missing}; available={list(ch_names)}. "
            "Different physical electrode sites constitute domain transfer, not direct H1b reproduction."
        )
    if int(round(eeg_fs_hz)) != EEG_FS_RAW:
        issues.append(f"Expected raw EEG fs={EEG_FS_RAW} Hz, got {eeg_fs_hz} Hz.")
    if int(round(audio_fs_hz)) != AUDIO_FS_RAW:
        issues.append(f"Expected raw audio fs={AUDIO_FS_RAW} Hz, got {audio_fs_hz} Hz.")
    if int(n_audio_streams) < N_SPEAKERS:
        issues.append(f"Expected >= {N_SPEAKERS} synchronized audio streams, got {n_audio_streams}.")

    passed = len(issues) == 0
    if strict and not passed:
        raise ValueError("Hardware compatibility gate failed: " + " | ".join(issues))
    return {
        "passed": passed,
        "expected_channels": list(FROZEN_H1B_CHANNELS),
        "matched_order": [upper_map[ch.upper()] for ch in FROZEN_H1B_CHANNELS if ch.upper() in upper_map],
        "eeg_fs_hz": float(eeg_fs_hz),
        "audio_fs_hz": float(audio_fs_hz),
        "n_audio_streams": int(n_audio_streams),
        "issues": issues,
    }


def build_frozen_h1b_model(device: torch.device) -> RefCAADModel:
    """Instantiate the exact frozen H1b RefCAADModel architecture in eval mode."""
    expected = list(resolve_montage_channels(FROZEN_H1B_CONFIG["montage"]))
    assert expected == list(FROZEN_H1B_CHANNELS), f"Montage drift detected: {expected}"
    model = RefCAADModel(
        n_eeg_ch=6,
        norm_mode="group",
        eeg_backbone="ref_c",
        n_segments=5,
        audio_n_bands=8,
    ).to(device)
    model.eval()
    return model


def lock_and_load_h1b_checkpoints(
    ckpt_dir: str | Path,
    device: torch.device,
    folds: Sequence[int] = (0, 1, 2, 3, 4),
) -> tuple[dict[int, RefCAADModel], dict[str, str]]:
    """Verify, SHA-256 hash, and load fold-specific H1b checkpoints strictly."""
    cdir = Path(ckpt_dir)
    models: dict[int, RefCAADModel] = {}
    hashes: dict[str, str] = {}
    for f_num in folds:
        ckpt_path = cdir / f"fold_{int(f_num):02d}.pt"
        if not ckpt_path.exists():
            raise FileNotFoundError(f"Missing frozen H1b checkpoint: {ckpt_path}")
        sha = compute_file_sha256(ckpt_path)
        m = build_frozen_h1b_model(device)
        state = torch.load(ckpt_path, map_location=device)
        m.load_state_dict(state, strict=True)
        m.eval()
        models[int(f_num)] = m
        hashes[f"fold_{int(f_num):02d}"] = sha
    return models, hashes


class H1bOfflineRuntime:
    """Mode A (Offline-Equivalent Replay) runner reproducing frozen H1b with 13-stage latency instrumentation."""

    def __init__(self, device: torch.device, use_gpu_gammatone: bool = False) -> None:
        self.device = device
        self.use_gpu_gammatone = bool(use_gpu_gammatone and device.type == "cuda")

    @torch.inference_mode()
    def infer_single_window_timed(
        self,
        model: RefCAADModel,
        eeg_win_tc: np.ndarray,
        raw_cands_ktm: np.ndarray,
        perm_slot_to_spk: np.ndarray,
    ) -> dict[str, Any]:
        """Run Stages 8-13 on one `(640, 6)` EEG window and `(4, 640, 8)` raw Gammatone window (`B=1`)."""
        model.eval()
        A_1 = raw_cands_ktm[np.newaxis, ...]  # (1, 4, 640, 8)

        # Stage 8: 4-8 Hz modulation equalization
        t0 = time.perf_counter()
        A_eq = equalize_modulation_4_8_hz(A_1, fs=float(TARGET_FS), low_hz=4.0, high_hz=8.0, taper_hz=1.0)
        mod_eq_ms = (time.perf_counter() - t0) * 1000.0

        # Stage 9: Per-band candidate qmatch + candidate slot permutation
        t0 = time.perf_counter()
        A_qm = quantile_match_multiband_candidates(A_eq)  # (1, 4, 640, 8)
        perm = np.asarray(perm_slot_to_spk, dtype=np.int64)
        A_perm = A_qm[:, perm, :, :]  # (1, 4, 640, 8)
        qmatch_ms = (time.perf_counter() - t0) * 1000.0

        # Stage 10: Tensor creation & CPU -> device transfer
        sync_accelerator(self.device)
        t0 = time.perf_counter()
        eeg_t = torch.from_numpy(np.ascontiguousarray(eeg_win_tc[np.newaxis, ...], dtype=np.float32)).to(self.device)
        aud_t = [
            torch.from_numpy(np.ascontiguousarray(A_perm[:, k, :, :], dtype=np.float32)).to(self.device)
            for k in range(N_SPEAKERS)
        ]
        perm_t = torch.from_numpy(perm[np.newaxis, :]).to(device=self.device, dtype=torch.long)
        sync_accelerator(self.device)
        tensor_transfer_ms = (time.perf_counter() - t0) * 1000.0

        # Stage 11: Model encoder forward pass (EEG + shared 8-band audio encoder)
        t0 = time.perf_counter()
        brain_enc = model.encode({"eeg": eeg_t})["eeg"]
        encs_mb = model._encode_audio_bands(aud_t)
        sync_accelerator(self.device)
        model_forward_ms = (time.perf_counter() - t0) * 1000.0

        # Stage 12: Candidate coupling & spatial scoring
        t0 = time.perf_counter()
        couple_logits, band_w = model.couple_from_encoded_audio_bands(brain_enc, encs_mb)
        spk_logits = model.spatial_heads["eeg"](brain_enc)
        slot_sp = torch.gather(spk_logits, 1, perm_t)
        logits = couple_logits + slot_sp
        sync_accelerator(self.device)
        candidate_scoring_ms = (time.perf_counter() - t0) * 1000.0

        # Stage 13: Final decision & device -> CPU readback
        t0 = time.perf_counter()
        probs_t = torch.softmax(logits, dim=-1)
        pred_slot = int(torch.argmax(logits, dim=-1).item())
        logits_np = logits.squeeze(0).cpu().numpy().astype(np.float32)
        couple_np = couple_logits.squeeze(0).cpu().numpy().astype(np.float32)
        probs_np = probs_t.squeeze(0).cpu().numpy().astype(np.float32)
        sync_accelerator(self.device)
        final_decision_ms = (time.perf_counter() - t0) * 1000.0

        return {
            "logits": logits_np,
            "couple_logits": couple_np,
            "probs": probs_np,
            "pred_slot": pred_slot,
            "pred_speaker": int(perm[pred_slot]),
            "qmatch_cands": A_qm[0],
            "timings_ms": {
                "mod_eq_ms": mod_eq_ms,
                "qmatch_ms": qmatch_ms,
                "tensor_transfer_ms": tensor_transfer_ms,
                "model_forward_ms": model_forward_ms,
                "candidate_scoring_ms": candidate_scoring_ms,
                "final_decision_ms": final_decision_ms,
            },
        }

    def preprocess_raw_trial_timed(
        self,
        eeg_raw: np.ndarray,
        ch_names: Sequence[str],
        t_sec: np.ndarray,
        audio_files: dict[int, dict[str, Any]],
        audio_layout: dict[str, Any],
        timing: TrialTimingInfo,
        attended_speaker: int,
        *,
        eeg_packet_rx_ms: float = 0.0,
        audio_packet_rx_ms: float = 0.0,
    ) -> dict[str, Any]:
        """Run Stages 3-7 on raw 500 Hz EEG and 16 kHz audio, matching frozen H1b preprocessing identically."""
        validate_hardware_stream_spec(
            ch_names=ch_names,
            eeg_fs_hz=EEG_FS_RAW,
            audio_fs_hz=float(next(iter(audio_files.values()))["sample_rate"]),
            n_audio_streams=len(audio_files),
            strict=False,
        )

        # Stage 3: Synchronization & legacy timestamp slicing + two-pass RMS target
        t0 = time.perf_counter()
        eeg_unix = map_eeg_to_unix(t_sec, timing)
        eeg_mask = (eeg_unix >= timing.anchor_unix) & (eeg_unix <= timing.anchor_unix + timing.overlap_sec)

        attendable = sorted(
            [spk for spk in audio_layout["speakers"] if spk.get("attendable", True)],
            key=lambda x: int(x["speaker"]),
        )
        raw_waveforms: list[tuple[np.ndarray, int]] = []
        for spk in attendable:
            spk_n = int(spk["speaker"])
            dev_id = spk.get("device")
            audio_t0, _ = get_audio_device_start_unix(dev_id, timing)
            ainfo = audio_files[spk_n]
            wav = ainfo["waveform"]
            sr = int(ainfo["sample_rate"])
            raw_i0 = int(round((timing.anchor_unix - audio_t0) * sr))
            raw_i1 = int(round((timing.anchor_unix + timing.overlap_sec - audio_t0) * sr))
            i0 = max(0, raw_i0)
            seg = wav[i0 : max(i0, raw_i1)]
            raw_waveforms.append((seg, sr))

        valid_rms = [float(np.sqrt(np.mean(w.astype(np.float64) ** 2))) for w, _ in raw_waveforms if len(w) > 0]
        trial_target_rms = float(np.mean(valid_rms)) if valid_rms else 1.0
        sync_align_ms = (time.perf_counter() - t0) * 1000.0

        # Stage 4: EEG subsetting, 60 Hz notch, 1-40 Hz bandpass, bad-channel detection, good_subset_car, z-score
        t0 = time.perf_counter()
        eeg_filtered, selected_channels, bads, ref_method = filter_reference_subset_eeg(
            eeg_raw,
            ch_names,
            montage=FROZEN_H1B_CHANNELS,
            fs_in=EEG_FS_RAW,
            ref_mode="good_subset_car",
            bad_ch_policy="keep",
        )
        eeg_preproc_ms = (time.perf_counter() - t0) * 1000.0

        # Stage 5: EEG polyphase resampling 500 Hz -> 64 Hz
        t0 = time.perf_counter()
        eeg_proc = resample_signal(eeg_filtered[eeg_mask], EEG_FS_RAW, TARGET_FS)
        eeg_resample_ms = (time.perf_counter() - t0) * 1000.0

        # Stage 6 & 7: 28-ch Gammatone -> 8 groups + 20 Hz LP (Stage 6), then 16k->64 Hz resample + z-score (Stage 7)
        gt_extract_ms = 0.0
        aud_resamp_ms = 0.0
        envs_mb: list[np.ndarray] = []
        for w, sr in raw_waveforms:
            t_g0 = time.perf_counter()
            x = np.asarray(w, dtype=np.float64).reshape(-1)
            cur_rms = float(np.sqrt(np.mean(x ** 2))) + 1e-8
            x = x * (trial_target_rms / cur_rms)

            sos_all, groups, lp_sos = _cached_gammatone_filterbank(
                int(sr),
                int(DEFAULT_GAMMATONE_CHANNELS),
                int(DEFAULT_GAMMATONE_GROUPS),
                float(DEFAULT_F_LOW_HZ),
                float(DEFAULT_F_HIGH_HZ),
            )
            lp_groups: list[np.ndarray] = []
            if self.use_gpu_gammatone:
                sync_accelerator(self.device)
                grp_means = _gammatone_rectified_groups_torch(
                    x, sos_all, groups, power=float(DEFAULT_POWER_COMPRESS), device=self.device
                )
                sync_accelerator(self.device)
                for gi in range(len(groups)):
                    lp_groups.append(sosfiltfilt(lp_sos, grp_means[gi]).astype(np.float32))
            else:
                for idx in groups:
                    grp_acc: np.ndarray | None = None
                    for ch_i in idx:
                        sub = sosfilt(sos_all[int(ch_i)], x)
                        rect = np.maximum(sub, 0.0) ** float(DEFAULT_POWER_COMPRESS)
                        grp_acc = rect if grp_acc is None else (grp_acc + rect)
                    assert grp_acc is not None
                    grp_mean = (grp_acc / float(len(idx))).astype(np.float32)
                    lp_groups.append(sosfiltfilt(lp_sos, grp_mean).astype(np.float32))
            gt_extract_ms += (time.perf_counter() - t_g0) * 1000.0

            t_r0 = time.perf_counter()
            band_64 = [zscore_channels(resample_signal(env_lp, sr, TARGET_FS)) for env_lp in lp_groups]
            envs_mb.append(np.stack(band_64, axis=1).astype(np.float32))
            aud_resamp_ms += (time.perf_counter() - t_r0) * 1000.0

        win_out = window_trial_arrays(eeg_proc, envs_mb, attended_speaker, window_sec=10.0, hop_sec=5.0)
        if win_out is None:
            raise ValueError("Trial shorter than 10s window after overlap alignment.")
        n_win = int(win_out["n_windows"])

        # Amortize trial-level DSP stages evenly across the trial's 5 windows (and record raw trial totals)
        amort = float(max(1, n_win))
        trial_stage_per_win = {
            "eeg_packet_rx_ms": eeg_packet_rx_ms / amort,
            "audio_packet_rx_ms": audio_packet_rx_ms / amort,
            "sync_align_ms": sync_align_ms / amort,
            "eeg_preproc_ms": eeg_preproc_ms / amort,
            "eeg_resample_ms": eeg_resample_ms / amort,
            "gammatone_extract_ms": gt_extract_ms / amort,
            "audio_resample_norm_ms": aud_resamp_ms / amort,
        }
        return {
            "eeg_64hz": eeg_proc,
            "envs_mb_64hz": envs_mb,
            "windows": win_out,
            "selected_channels": selected_channels,
            "detected_bads": bads,
            "ref_method": ref_method,
            "trial_timings_ms": {
                "eeg_packet_rx_ms": eeg_packet_rx_ms,
                "audio_packet_rx_ms": audio_packet_rx_ms,
                "sync_align_ms": sync_align_ms,
                "eeg_preproc_ms": eeg_preproc_ms,
                "eeg_resample_ms": eeg_resample_ms,
                "gammatone_extract_ms": gt_extract_ms,
                "audio_resample_norm_ms": aud_resamp_ms,
            },
            "per_window_amortized_ms": trial_stage_per_win,
        }
