"""Real-Time Causal Neural Separation + AAD Boosting End-to-End (Topology C).

Combines:
  1. `CausalOverlapNeuralSeparator` (trailing causal context + overlap permutation tracking)
     implementing `CausalSourceSeparatorProtocol` / `MonoExtractionBoundary`.
  2. `RawDynamicAADPipeline` (causal EEG + Gammatone + Gaze + IMU -> `RefCAADModel` ->
     `DynamicCandidateAADNet` -> `ConfidenceAwareAudioController` -> `StreamMixerRenderer`).
"""

from __future__ import annotations

import argparse
from collections import deque
import importlib
import json
import math
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.signal import fftconvolve
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

s67 = importlib.import_module("scripts.67_dynamic_aad_raw_realtime_e2e")
s70 = importlib.import_module("scripts.70_step1b_2mic_beamformer_e2e")
from src.data.imu_sequence_builder import FAST_CHANNELS, GYRO_SCALE_DPS, SLOW_CHANNELS
from src.deployment.audio_controller import compute_si_sdr_db
from src.deployment.audio_renderer import MonoExtractionBoundary, RendererConfig, StreamMixerRenderer
from src.deployment.audio_source_manager import SourceDetection
from src.deployment.gcc_phat_doa import CausalGCCPhatDOA
from src.deployment.neural_separator import (
    CausalNeuralSeparatorConfig,
    CausalOverlapNeuralSeparator,
    make_speechbrain_sepformer_fn,
)
from src.deployment.raw_realtime_pipeline import RawDynamicAADPipeline
from src.deployment.stage3_6_streaming_runtime import (
    DynamicAADRuntimeConfig,
    DynamicAADStreamingRuntime,
)
from src.deployment.virtual_mic_array import VirtualArrayConfig, VirtualHeadsetArray
from src.evaluation.melt_telemetry import MELTCollector
from src.models.dynamic_candidate_aad import DynamicCandidateAADNet
from src.models.ref_c_aad import RefCAADModel

_FAST_IDX = {c: i for i, c in enumerate(FAST_CHANNELS)}
_SLOW_IDX = {c: i for i, c in enumerate(SLOW_CHANNELS)}


class _SwitchGRUSelectorAdapter(torch.nn.Module):
    """Per-hop adapter wrapping `CausalSwitchGRUHead` for `DynamicAADStreamingRuntime`."""

    def __init__(
        self,
        *,
        selector: torch.nn.Module,
        switch_gru: torch.nn.Module,
        k_max: int = 4,
        record_hops: list[np.ndarray] | None = None,
    ) -> None:
        super().__init__()
        self.base_selector = selector
        self.switch_gru = switch_gru
        self.k_max = int(k_max)
        self.record_hops = record_hops
        self.rel_tcn = None
        self.imu_rel_tcn = None
        self.rel_dim = int(getattr(selector, "rel_dim", 14))
        self.use_switch_head = True
        self._h_prev: torch.Tensor | None = None
        self._gaze_hist: deque[tuple[np.ndarray, np.ndarray]] = deque(maxlen=4)
        self._pending_hop_6: tuple[np.ndarray, ...] | None = None

    def get_temperature(self) -> float:
        return 1.0

    def reset(self) -> None:
        self._h_prev = None
        self._gaze_hist.clear()
        self._pending_hop_6 = None

    def prepare_hop(
        self,
        *,
        pipe: RawDynamicAADPipeline,
        end_64: int,
        detections: list[SourceDetection],
        has_doa: bool,
    ) -> None:
        """Compute the 6 gaze/IMU/DOA per-hop features from the last 0.5s (32 @ 64Hz) buffers."""
        k_act = min(len(detections), self.k_max)
        g_dir_32, g_val_32 = pipe.gaze_tracker.read_window(end_64, 32)
        imu_out = pipe.imu_prep.read_window(end_64, 32)
        slow_32 = np.nan_to_num(
            np.asarray(imu_out["slow_v2"][:, : len(SLOW_CHANNELS)], dtype=np.float32),
            nan=0.0,
            posinf=0.0,
            neginf=0.0,
        )
        fast_32 = np.nan_to_num(
            np.asarray(imu_out["fast_v2"][:, : len(FAST_CHANNELS)], dtype=np.float32),
            nan=0.0,
            posinf=0.0,
            neginf=0.0,
        )
        has_imu_b = bool(imu_out["has_imu"])
        ig_rad = np.nan_to_num(
            np.deg2rad(
                fast_32[:, [_FAST_IDX["gx_corr_s"], _FAST_IDX["gy_corr_s"], _FAST_IDX["gz_corr_s"]]]
                * float(GYRO_SCALE_DPS)
            ).astype(np.float32),
            nan=0.0,
            posinf=0.0,
            neginf=0.0,
        )
        iv = (slow_32[:, _SLOW_IDX["sample_valid"]] > 0.5) & has_imu_b

        gaze_cos_05s = np.zeros(self.k_max, dtype=np.float32)
        imu_turn_05s = np.zeros(self.k_max, dtype=np.float32)
        q_gaze = np.zeros(self.k_max, dtype=np.float32)
        q_doa = np.zeros(self.k_max, dtype=np.float32)
        q_imu = np.zeros(self.k_max, dtype=np.float32)

        if k_act > 0 and has_doa:
            c_dirs = np.stack(
                [np.asarray(detections[k].direction, dtype=np.float32) for k in range(k_act)],
                axis=0,
            )
            c_norm = np.linalg.norm(c_dirs, axis=1, keepdims=True)
            c_dirs = np.where(c_norm > 1e-6, c_dirs / np.maximum(c_norm, 1e-6), 0.0).astype(np.float32)

            gv_f = (g_val_32 > 0.5).astype(np.float32)
            gv_sum = max(float(gv_f.sum()), 1.0)
            cos_t = g_dir_32 @ c_dirs.T  # (32, k_act)
            gaze_cos_05s[:k_act] = ((cos_t * gv_f[:, None]).sum(axis=0) / gv_sum).astype(np.float32)
            q_gaze[:k_act] = float(gv_f.mean())
            q_doa[:k_act] = 1.0

            g_cross_d = np.cross(g_dir_32[:, None, :], c_dirs[None, :, :])  # (32, k_act, 3)
            hm_t = np.einsum("td,tkd->tk", ig_rad, g_cross_d).astype(np.float32)
            yaw_hm_t = (ig_rad[:, 1:2] * c_dirs[None, :, 0]).astype(np.float32)
            turn_t = np.where(gv_f[:, None] > 0.5, hm_t, yaw_hm_t)
            iv_f = iv.astype(np.float32)
            iv_sum = max(float(iv_f.sum()), 1.0)
            imu_turn_05s[:k_act] = ((turn_t * iv_f[:, None]).sum(axis=0) / iv_sum).astype(np.float32)
            q_imu[:k_act] = float(iv_f.mean())
        elif k_act > 0:
            iv_f = iv.astype(np.float32)
            q_imu[:k_act] = float(iv_f.mean())

        self._gaze_hist.append((gaze_cos_05s.copy(), q_gaze.copy()))
        num = sum(g * w for g, w in self._gaze_hist)
        den = np.maximum(sum(w for _, w in self._gaze_hist), 1.0)
        gaze_cos_2s = (num / den).astype(np.float32)

        self._pending_hop_6 = (gaze_cos_05s, gaze_cos_2s, imu_turn_05s, q_gaze, q_doa, q_imu)

    @torch.no_grad()
    def forward(self, **sel_kwargs: Any) -> dict[str, torch.Tensor]:
        cand_mask = sel_kwargs.get("cand_mask")
        ea_logits = sel_kwargs.get("ea_logits")
        ea_logits_mh = sel_kwargs.get("ea_logits_mh")

        if cand_mask is not None:
            bsz, k_max = cand_mask.shape
            out_dev = cand_mask.device
        elif ea_logits is not None:
            bsz, k_max = ea_logits.shape
            out_dev = ea_logits.device
        else:
            bsz, k_max = 1, self.k_max
            out_dev = torch.device("cpu")

        x_bkd = torch.zeros((bsz, k_max, 9), dtype=torch.float32, device=out_dev)
        if ea_logits_mh is not None and ea_logits_mh.shape[-1] >= 3:
            k_use = min(k_max, ea_logits_mh.shape[1])
            x_bkd[:, :k_use, 0:3] = ea_logits_mh[:, :k_use, :3].to(device=out_dev, dtype=torch.float32)
        elif ea_logits is not None:
            k_use = min(k_max, ea_logits.shape[1])
            x_bkd[:, :k_use, 0:3] = ea_logits[:, :k_use].unsqueeze(-1).expand(bsz, k_use, 3).to(
                device=out_dev, dtype=torch.float32
            )

        if self._pending_hop_6 is not None:
            hop6_np = np.stack(self._pending_hop_6, axis=-1)[:k_max]  # (k_max, 6)
            x_bkd[:, : hop6_np.shape[0], 3:9] = (
                torch.from_numpy(hop6_np).to(device=out_dev, dtype=torch.float32).unsqueeze(0).expand(bsz, -1, 6)
            )
        if self.record_hops is not None:
            self.record_hops.append(x_bkd[0].detach().cpu().numpy().copy())

        try:
            gru_dev = next(self.switch_gru.parameters()).device
        except StopIteration:
            gru_dev = out_dev

        mask_arg = cand_mask.to(device=gru_dev) if cand_mask is not None else None
        out, h_next = self.switch_gru.step(x_bkd.to(device=gru_dev), self._h_prev, cand_mask=mask_arg)
        self._h_prev = h_next
        probs = out["probs"].to(device=out_dev)
        zeros = torch.zeros_like(probs)
        return {
            "logits": out["logits"].to(device=out_dev),
            "probs": probs,
            "switch_prob": out["switch_prob"].to(device=out_dev),
            "alpha_gaze": zeros,
            "alpha_imu": zeros,
        }


def _match_sep_streams_to_doa(
    sep_hist: np.ndarray,
    mic_hist: np.ndarray,
    cand_azs_deg: list[float],
    *,
    sep_phat_ema: np.ndarray | None = None,
    mic_spacing_m: float = 0.16,
    sr_hz: int = 16000,
    delay_hint_smp: int = 3840,
) -> tuple[list[float], np.ndarray | None]:
    """Assign each separated stream sep_k to its physical 2-mic azimuth via T-F mask-weighted SRP-PHAT."""
    k_src = sep_hist.shape[0]
    m_az = len(cand_azs_deg)
    if k_src == 0 or m_az < k_src or mic_hist.shape[1] < delay_hint_smp + 2048:
        return [], sep_phat_ema
    win = min(12000, sep_hist.shape[1], mic_hist.shape[1] - delay_hint_smp)
    if win < 1024:
        return [], sep_phat_ema

    s_seg = sep_hist[:, -win:]  # (K, win)
    m_seg = mic_hist[:, mic_hist.shape[1] - delay_hint_smp - win : mic_hist.shape[1] - delay_hint_smp]  # (2, win)

    n_fft = 512
    hop = 160
    if win < n_fft:
        return [], sep_phat_ema
    window = np.hanning(n_fft).astype(np.float64)
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / float(sr_hz))
    f_mask = (freqs >= 200.0) & (freqs <= 5500.0)
    f_sel = freqs[f_mask]
    n_f = int(np.sum(f_mask))

    n_frames = 1 + (win - n_fft) // hop
    s_pow = np.zeros((k_src, n_frames, n_f), dtype=np.float64)
    phat_tf = np.zeros((n_frames, n_f), dtype=np.complex128)

    for fi in range(n_frames):
        i0 = fi * hop
        xl = np.fft.rfft(m_seg[0, i0 : i0 + n_fft] * window)[f_mask]
        xr = np.fft.rfft(m_seg[1, i0 : i0 + n_fft] * window)[f_mask]
        cross = xl * np.conj(xr)
        phat_tf[fi] = cross / (np.abs(cross) + 1e-12)
        for k in range(k_src):
            sk_f = np.fft.rfft(s_seg[k, i0 : i0 + n_fft] * window)[f_mask]
            s_pow[k, fi] = np.abs(sk_f) ** 2

    tot_pow = np.sum(s_pow, axis=0, keepdims=True) + 1e-12
    # Dominance weight: emphasize T-F bins where stream k clearly dominates the mixture
    dom_mask = (s_pow / tot_pow) ** 2 * (s_pow > 1e-8)  # (K, T_f, F_sel)

    if sep_phat_ema is None or sep_phat_ema.shape != (k_src, n_f):
        ema_state = np.zeros((k_src, n_f), dtype=np.complex128)
    else:
        ema_state = sep_phat_ema.copy()

    for k in range(k_src):
        w_k = dom_mask[k]  # (T_f, F_sel)
        w_sum = np.sum(w_k, axis=0)  # (F_sel,)
        act_f = w_sum > 1e-5
        if np.any(act_f):
            cur_phat = np.sum(w_k[:, act_f] * phat_tf[:, act_f], axis=0) / w_sum[act_f]
            uninit = np.abs(ema_state[k, act_f]) < 1e-9
            blended = 0.80 * ema_state[k, act_f] + 0.20 * cur_phat
            ema_state[k, act_f] = np.where(uninit, cur_phat, blended)

    score = np.zeros((k_src, m_az), dtype=np.float64)
    for j, az in enumerate(cand_azs_deg):
        tau = (float(mic_spacing_m) / 343.0) * math.sin(math.radians(float(az)))
        steer = np.exp(+1j * 2.0 * math.pi * tau * f_sel)  # (F_sel,)
        for k in range(k_src):
            valid_bins = np.abs(ema_state[k]) > 1e-9
            if np.any(valid_bins):
                score[k, j] = float(np.mean(np.real(ema_state[k, valid_bins] * steer[valid_bins])))

    row_ind, col_ind = linear_sum_assignment(-score)
    out = [cand_azs_deg[0]] * k_src
    for r, c in zip(row_ind, col_ind):
        out[r] = float(cand_azs_deg[c])
    return out, ema_state


def _compute_segmental_and_post_boost_gains(
    *,
    enh_act: np.ndarray,
    raw_act: np.ndarray,
    tgt_act: np.ndarray,
    enh_delay_smp: int,
    first_boost_t_ms: float | None,
    active_start_t_ms: float,
    sr_hz: int = 16000,
) -> tuple[float, float]:
    """Return `(seg_si_sdr_gain_1s_db, post_boost_si_sdr_gain_db)` using causal delay alignment."""
    raw_delay_smp = s70.estimate_output_delay_samples(raw_act, tgt_act, max_lag=512)
    e_al = np.asarray(enh_act[enh_delay_smp:], dtype=np.float64)
    r_al = np.asarray(raw_act[raw_delay_smp:], dtype=np.float64)
    n_c = min(len(e_al), len(r_al), len(tgt_act) - max(enh_delay_smp, raw_delay_smp))
    if n_c < sr_hz:
        return float("nan"), float("nan")
    e_al = e_al[:n_c]
    r_al = r_al[:n_c]
    t_al = np.asarray(tgt_act[:n_c], dtype=np.float64)

    # 1. 1-second segmental SI-SDR gain (immune to global constant-scale penalty on smooth gain ramps)
    seg_gains: list[float] = []
    for s0 in range(0, n_c - sr_hz + 1, sr_hz):
        t_seg = t_al[s0 : s0 + sr_hz]
        if float(np.sqrt(np.mean(t_seg ** 2))) < 1e-3:
            continue
        g_seg = compute_si_sdr_db(e_al[s0 : s0 + sr_hz], t_seg) - compute_si_sdr_db(r_al[s0 : s0 + sr_hz], t_seg)
        seg_gains.append(float(g_seg))
    seg_gain_db = float(np.mean(seg_gains)) if seg_gains else float("nan")

    # 2. Steady-state post-boost SI-SDR gain over [first_boost_t_ms, end]
    post_boost_db = float("nan")
    if first_boost_t_ms is not None:
        off = max(0, int(round(((float(first_boost_t_ms) - float(active_start_t_ms)) / 1000.0) * sr_hz)))
        if n_c - off >= sr_hz:
            post_boost_db = float(
                compute_si_sdr_db(e_al[off:], t_al[off:]) - compute_si_sdr_db(r_al[off:], t_al[off:])
            )
    return seg_gain_db, post_boost_db


def run_realtime_neural_aad_e2e(
    *,
    ref_model: RefCAADModel,
    selector: DynamicCandidateAADNet,
    separator: CausalOverlapNeuralSeparator,
    trial_data: dict[str, Any],
    out_dir: Path,
    n_sources: int = 2,
    azimuths_deg: list[float] | None = None,
    hop_sec: float = 0.5,
    frame_ms: float = 20.0,
    equal_rms: bool = True,
    align_sensors_to_separator: bool = True,
    device: str = "cpu",
    save_wav: bool = True,
    data_label: str = "REALTIME_NEURAL_AAD_TOPOLOGY_C",
    s2st_engine: Any = None,
    pace_realtime: bool = False,
    on_hop_callback: Any = None,
    window_sec: float = 10.0,
    fast_lock_min_sec: float | None = None,
    controller_cfg_overrides: dict[str, Any] | None = None,
    filter_mode: str = "hmm",
    switch_gru: torch.nn.Module | None = None,
    record_gru_hops: list[np.ndarray] | None = None,
) -> dict[str, Any]:
    aud_16k = np.asarray(trial_data["aud_16khz"], dtype=np.float64)[:n_sources]
    if equal_rms:
        rms = np.sqrt(np.mean(aud_16k ** 2, axis=1, keepdims=True) + 1e-12)
        aud_16k = aud_16k / rms * 0.08
    mix_mono = np.mean(aud_16k, axis=0).astype(np.float64)
    use_2mic = azimuths_deg is not None and len(azimuths_deg) >= n_sources
    arr = VirtualHeadsetArray(n_sources, VirtualArrayConfig(sample_rate_hz=16000)) if use_2mic else None
    doa = CausalGCCPhatDOA() if use_2mic else None
    mic_ring = np.zeros((2, 16000), dtype=np.float64)
    sep_ring = np.zeros((n_sources, 16000), dtype=np.float64)

    eeg_500 = np.asarray(trial_data["eeg_500hz"], dtype=np.float32)
    gaze_t = np.asarray(trial_data["gaze_t"], dtype=np.float64)
    gaze_xyz = np.asarray(trial_data["gaze_xyz"], dtype=np.float32)
    gaze_valid = np.asarray(trial_data["gaze_valid"], dtype=bool)
    imu_t = np.asarray(trial_data["imu_t"], dtype=np.float64)
    imu_acc = np.asarray(trial_data["imu_acc"], dtype=np.float32)
    imu_gyro = np.asarray(trial_data["imu_gyro"], dtype=np.float32)
    target_idx = int(trial_data.get("target_idx", 0))
    if target_idx >= n_sources:
        raise ValueError(
            f"target_idx={target_idx} is not among the first n_sources={n_sources} mixed tracks; "
            "the attended speaker would be absent from the mixture."
        )

    # Responsive confidence-aware neural-separation controller gains:
    # grows smoothly from 0 dB -> +5.5 dB target / -16 dB competitor as margin & certainty rise,
    # and relaxes back toward 0 dB when uncertain.
    ctrl_overrides = {
        "tau_sec": 0.9,
        "min_margin": 0.06,
        "min_norm_certainty": 0.015,
        "moderate_margin": 0.16,
        "high_margin": 0.32,
        "moderate_certainty": 0.06,
        "high_certainty": 0.18,
        "moderate_target_gain_db": 3.0,
        "moderate_competitor_gain_db": -9.0,
        "high_target_gain_db": 5.5,
        "high_competitor_gain_db": -16.0,
        "competitor_floor_db": -16.0,
    }
    if controller_cfg_overrides:
        ctrl_overrides.update(controller_cfg_overrides)
    melt = MELTCollector(run_id="step1b_neural_aad")
    # Note: Mixture-consistent projection already ensures sum_k sep_k == mix_f, so mix_reference_k=1.0
    # preserves exact 1:1 loudness during 0-10s warmup (no -6 dB volume drop) and true +5.5 dB boost!
    cfg = DynamicAADRuntimeConfig(
        k_max=4,
        hop_sec=hop_sec,
        filter_mode=str(filter_mode),
        controller_mode="A_conf",
        sample_rate_hz=16000,
        mix_reference_k=1.0,
        confirm_hits=1,
        ema_tau_sec=0.75,
        controller_cfg_overrides=ctrl_overrides,
    )
    eff_selector: torch.nn.Module = selector
    gru_adapter: _SwitchGRUSelectorAdapter | None = None
    if switch_gru is not None:
        gru_adapter = _SwitchGRUSelectorAdapter(
            selector=selector,
            switch_gru=switch_gru,
            k_max=int(cfg.k_max),
            record_hops=record_gru_hops,
        )
        gru_adapter.reset()
        eff_selector = gru_adapter
    runtime = DynamicAADStreamingRuntime(eff_selector, cfg=cfg, melt=melt, device="cpu")
    win_smp = max(32, int(round(float(window_sec) * 64.0)))
    pipe = RawDynamicAADPipeline(
        ref_model=ref_model,
        runtime=runtime,
        window_samples_64hz=win_smp,
        fast_lock_min_sec=fast_lock_min_sec,
        device=device,
    )
    pipe.reset(session_id="neural_aad_0")
    pipe.warmup()

    boundary = MonoExtractionBoundary(
        separator=separator,
        mixer=StreamMixerRenderer(RendererConfig(sample_rate_hz=16000, mix_reference_k=1.0)),
    )

    frame_aud = int(round((frame_ms / 1000.0) * 16000))
    frame_eeg = int(round((frame_ms / 1000.0) * 500))
    n_ticks = min(len(mix_mono) // frame_aud, len(eeg_500) // frame_eeg)
    hops_every_ticks = max(1, int(round((hop_sec * 1000.0) / frame_ms)))

    # When 2-mic DOA is enabled, directions come purely from CausalGCCPhatDOA + stream matching (no oracle).
    dummy_dets = [
        SourceDetection(direction=np.array([0.0, 0.0, 1.0]), confidence=0.5, stream_id=f"sep_{k}", source_id=f"sep_{k}")
        for k in range(n_sources)
    ]
    last_matched_azs: list[float] | None = None
    sep_phat_ema: np.ndarray | None = None
    gaze_imu_active = False

    g_cur = 0
    i_cur = 0
    delay_ticks = max(0, math.ceil(int(separator._step_in) / float(frame_aud)) - 1) if align_sensors_to_separator else 0
    eeg_fifo: deque[np.ndarray] = deque()
    enh_chunks: list[np.ndarray] = []
    raw_chunks: list[np.ndarray] = []
    tgt_chunks: list[np.ndarray] = []
    sep_chunks: list[np.ndarray] = []
    sep_ms_list: list[float] = []
    hop_timeline: list[dict[str, Any]] = []
    gain_trace: list[dict[str, Any]] = []
    cur_gains = {f"sep_{k}": 1.0 for k in range(n_sources)}
    cur_chosen_spk: str | None = None
    cur_conf: float = 0.0
    s2st_chunks: list[np.ndarray] = []
    wall_t0 = time.perf_counter()

    for tk in range(n_ticks):
        t_sec = (tk + 1) * (frame_ms / 1000.0)
        if pace_realtime:
            rem_s = (wall_t0 + t_sec) - time.perf_counter()
            if rem_s > 0.0005:
                time.sleep(rem_s)
        t_ms = t_sec * 1000.0
        s0, s1 = tk * frame_aud, (tk + 1) * frame_aud
        if arr is not None and doa is not None and azimuths_deg is not None:
            mic_f = arr.mix_chunk(aud_16k[:, s0:s1], azimuths_deg[:n_sources])
            doa.push_audio(mic_f)
            mic_ring = np.concatenate([mic_ring[:, frame_aud:], mic_f.astype(np.float64)], axis=1)
            mix_f = 0.5 * (mic_f[0] + mic_f[1]).astype(np.float64)
        else:
            mix_f = mix_mono[s0:s1]

        t0 = time.perf_counter()
        streams = boundary.separate(mix_f)
        out_f = boundary.mixer.render(streams, cur_gains)
        sep_ms_list.append((time.perf_counter() - t0) * 1000.0)

        enh_chunks.append(out_f)
        raw_chunks.append(mix_f.astype(np.float32))
        tgt_chunks.append(aud_16k[target_idx, s0:s1].astype(np.float32))
        if s2st_engine is not None:
            att_f = streams.get(cur_chosen_spk, out_f) if cur_chosen_spk is not None else out_f
            s2st_out_f, _ = s2st_engine.step_frame(
                att_f,
                chosen_speaker=cur_chosen_spk,
                confidence_level=cur_conf,
                t_ms=t_ms,
                force_flush=(tk == n_ticks - 1),
            )
            s2st_chunks.append(s2st_out_f)

        sep_arr = np.stack([streams[f"sep_{k}"] for k in range(n_sources)], axis=0)
        sep_chunks.append(sep_arr.astype(np.float32))
        sep_ring = np.concatenate([sep_ring[:, frame_aud:], sep_arr], axis=1)

        e0, e1 = tk * frame_eeg, (tk + 1) * frame_eeg
        eeg_fifo.append(eeg_500[e0:e1])

        # Wait until separator finishes its initial step fill (`delay_ticks`, e.g. 240 ms) so
        # `sep_arr` and delayed `(eeg, gaze, imu)` enter RawDynamicAADPipeline at exact 0 ms skew.
        if tk < delay_ticks:
            continue

        tk_phys = tk - delay_ticks
        t_phys_sec = (tk_phys + 1) * (frame_ms / 1000.0)

        if n_sources < 4:
            sep_4 = np.zeros((4, sep_arr.shape[1]), dtype=sep_arr.dtype)
            sep_4[:n_sources] = sep_arr
        else:
            sep_4 = sep_arr[:4]
        pipe.push_audio_chunk(sep_4)
        pipe.push_eeg_chunk(eeg_fifo.popleft())

        g_next = int(np.searchsorted(gaze_t, t_phys_sec, side="right"))
        if g_next > g_cur:
            pipe.push_gaze_samples(gaze_t[g_cur:g_next], gaze_xyz[g_cur:g_next], gaze_valid[g_cur:g_next])
            g_cur = g_next

        i_next = int(np.searchsorted(imu_t, t_phys_sec, side="right"))
        if i_next > i_cur:
            pipe.push_imu_samples(imu_t[i_cur:i_next], imu_acc[i_cur:i_next], imu_gyro[i_cur:i_next], covered_until_rel_sec=t_phys_sec)
            i_cur = i_next
        else:
            pipe.imu_prep.advance_clock_to(t_phys_sec)

        if (tk_phys + 1) % hops_every_ticks == 0:
            step_dets = dummy_dets
            step_has_doa = False
            if doa is not None:
                gcc_dets = doa.detect_sources()
                gcc_azs = sorted(math.degrees(math.atan2(float(d.direction[0]), float(d.direction[2]))) for d in gcc_dets)
                if len(gcc_azs) >= n_sources:
                    matched, sep_phat_ema = _match_sep_streams_to_doa(
                        sep_ring, mic_ring, gcc_azs[: max(n_sources, len(gcc_azs))],
                        sep_phat_ema=sep_phat_ema,
                        delay_hint_smp=int(delay_ticks * frame_aud),
                    )
                    if len(matched) == n_sources:
                        last_matched_azs = matched
                if last_matched_azs is not None:
                    step_dets = [
                        SourceDetection(
                            direction=np.array([math.sin(math.radians(az)), 0.0, math.cos(math.radians(az))]),
                            confidence=0.85,
                            stream_id=f"sep_{k}",
                            source_id=f"sep_{k}",
                        )
                        for k, az in enumerate(last_matched_azs)
                    ]
                    step_has_doa = True
                    gaze_imu_active = True

            if gru_adapter is not None:
                avail_64 = min(pipe.eeg_ring.total_written, *(r.total_written for r in pipe.aud_rings))
                min_samples = (
                    pipe.window_samples
                    if pipe.fast_lock_min_samples is None
                    else min(pipe.window_samples, pipe.fast_lock_min_samples)
                )
                if avail_64 >= min_samples:
                    gru_adapter.prepare_hop(
                        pipe=pipe,
                        end_64=int(avail_64),
                        detections=step_dets,
                        has_doa=bool(step_has_doa),
                    )

            t_aad0 = time.perf_counter()
            res = pipe.step_if_ready(
                t_ms=t_ms,
                detections=step_dets,
                has_doa=step_has_doa,
                deadline_budget_ms=hop_sec * 1000.0,
            )
            aad_hop_ms = (time.perf_counter() - t_aad0) * 1000.0
            if res.get("warmed_up"):
                hop_timeline.append(res)
                # Use ConfidenceAwareAudioController's continuous, confidence-aware gains (grows/lessens with margin & certainty)
                tg = res.get("target_gains_lin") or {}
                if tg:
                    cur_gains = {f"sep_{k}": float(tg.get(f"sep_{k}", 1.0)) for k in range(n_sources)}
                else:
                    raise RuntimeError("step_if_ready returned no target_gains_lin: controller gains would never reach the renderer")
                cur_chosen_spk = res.get("chosen_speaker")
                cur_conf = float(res.get("confidence_level", 0.0))
                gain_trace.append({"t_ms": float(res["t_ms"]), "top": int(np.argmax(np.asarray(res["probs"][:n_sources]))), "gains_db": {k: round(20.0 * float(np.log10(max(v, 1e-6))), 2) for k, v in cur_gains.items()}, "margin": float(res["margin"]), "conf": float(res.get("confidence_level", 0.0))})
            if on_hop_callback is not None:
                step_log = separator.step_ms_log
                cb_ms = float(sep_ms_list[-1]) if sep_ms_list else 0.0
                on_hop_callback({
                    "t_sec": float(t_sec),
                    "t_phys_sec": float(t_phys_sec),
                    "wall_sec": float(time.perf_counter() - wall_t0),
                    "warmed_up": bool(res.get("warmed_up", False)),
                    "has_doa": bool(step_has_doa),
                    "est_azs": [round(float(a), 1) for a in last_matched_azs] if last_matched_azs is not None else None,
                    "sep_last_ms": float(step_log[-1]) if step_log else 0.0,
                    "sep_p50_ms": float(np.percentile(step_log, 50)) if step_log else 0.0,
                    "sep_p99_ms": float(np.percentile(step_log, 99)) if step_log else 0.0,
                    "algo_buf_ms": float(separator.algorithmic_latency_ms),
                    "cb_ms": cb_ms,
                    "aad_hop_ms": float(aad_hop_ms),
                    "eeg_dsp_ms": float(res.get("eeg_dsp_ms", 0.0)),
                    "aud_dsp_ms": float(res.get("audio_env_ms", 0.0)),
                    "gi_dsp_ms": float(res.get("gaze_imu_dsp_ms", 0.0)),
                    "ref_ms": float(res.get("ref_caad_ms", 0.0)),
                    "sel_ms": float(res.get("dynamic_selector_ms", 0.0)),
                    "s_ea": [float(x) for x in (res.get("s_ea") or [])[:n_sources]],
                    "alpha_gaze": [float(x) for x in (res.get("alpha_gaze") or [])[:n_sources]],
                    "alpha_imu": [float(x) for x in (res.get("alpha_imu") or [])[:n_sources]],
                    "cert": float(res.get("norm_certainty", 0.0)),
                    "probs": [float(x) for x in (res.get("probs") or [])[:n_sources]],
                    "margin": float(res.get("margin", 0.0)),
                    "conf": float(res.get("confidence_level", 0.0)),
                    "chosen_spk": res.get("chosen_speaker"),
                    "top_idx": int(np.argmax(np.asarray(res["probs"][:n_sources]))) if res.get("warmed_up") and res.get("probs") else None,
                    "gains_db": {k: round(20.0 * float(np.log10(max(v, 1e-6))), 2) for k, v in cur_gains.items()},
                })

    runtime.end_session()
    out_dir.mkdir(parents=True, exist_ok=True)

    act_tk = 0
    if hop_timeline:
        act_tk = min(len(enh_chunks) - 1, max(0, int(round((hop_timeline[0]["t_ms"] / 1000.0) / (frame_ms / 1000.0)))))

    enh_act = np.concatenate(enh_chunks[act_tk:])
    raw_act = np.concatenate(raw_chunks[act_tk:])
    tgt_act = np.concatenate(tgt_chunks[act_tk:])
    sep_act = np.concatenate(sep_chunks[act_tk:], axis=1)  # (K, N_act)
    si_raw = s70._lag_aligned_si_sdr_db(raw_act, tgt_act)
    si_enh = s70._lag_aligned_si_sdr_db(enh_act, tgt_act)
    delay_smp = s70.estimate_output_delay_samples(enh_act, tgt_act)

    # Determine which separated stream sep_k actually holds the target speaker (permutation-invariant!)
    sep_sdrs = [s70._lag_aligned_si_sdr_db(sep_act[k], tgt_act) for k in range(n_sources)]
    true_sep_idx = int(np.argmax(sep_sdrs))
    oracle_gains = np.array([10.0 ** (4.0 / 20.0) if k == true_sep_idx else 10.0 ** (-14.0 / 20.0) for k in range(n_sources)])
    enh_oracle_act = np.sum(sep_act * oracle_gains[:, None], axis=0)
    si_oracle = s70._lag_aligned_si_sdr_db(enh_oracle_act, tgt_act)

    first_boost_ms = next((g["t_ms"] for g in gain_trace if max(g["gains_db"].values()) > 0.1), None)
    active_start_ms = float(hop_timeline[0]["t_ms"]) if hop_timeline else 10000.0
    seg_gain_db, post_boost_gain_db = _compute_segmental_and_post_boost_gains(
        enh_act=enh_act,
        raw_act=raw_act,
        tgt_act=tgt_act,
        enh_delay_smp=delay_smp,
        first_boost_t_ms=first_boost_ms,
        active_start_t_ms=active_start_ms,
    )

    if save_wav:
        import soundfile as sf

        sf.write(str(out_dir / "raw_mix_30s.wav"), np.concatenate(raw_chunks), 16000)
        sf.write(str(out_dir / "neural_aad_enhanced_30s.wav"), np.concatenate(enh_chunks), 16000)
        sf.write(str(out_dir / "sep_streams_30s.wav"), np.concatenate(sep_chunks, axis=1).T, 16000)
        sf.write(str(out_dir / "raw_mix_active.wav"), raw_act, 16000)
        sf.write(str(out_dir / "neural_aad_enhanced_active.wav"), enh_act, 16000)
        sf.write(str(out_dir / "target_active.wav"), tgt_act, 16000)
        if s2st_engine is not None and s2st_chunks:
            sf.write(str(out_dir / "aad_translated_30s.wav"), np.concatenate(s2st_chunks), 16000)

    summary = {
        "data_label": data_label,
        "n_sources": int(n_sources),
        "n_active_hops": len(hop_timeline),
        "sensor_delay_aligned_ms": float(delay_ticks * frame_ms),
        "si_sdr_raw_active_db": float(si_raw),
        "si_sdr_enhanced_active_db": float(si_enh),
        "si_sdr_gain_active_db": float(si_enh - si_raw),
        "seg_si_sdr_gain_active_db": seg_gain_db,
        "si_sdr_gain_post_boost_db": post_boost_gain_db,
        "enhanced_output_delay_ms": float(1000.0 * delay_smp / 16000.0),
        "separator_algorithmic_latency_ms": float(separator.algorithmic_latency_ms),
        "separator_step_ms_p50": float(np.percentile(separator.step_ms_log, 50)) if separator.step_ms_log else 0.0,
        "separator_step_ms_p99": float(np.percentile(separator.step_ms_log, 99)) if separator.step_ms_log else 0.0,
        "separator_step_budget_ms": float(1000.0 * separator.cfg.step_sec),
        "separator_realtime_ok": bool(
            separator.step_ms_log and float(np.percentile(separator.step_ms_log, 99)) < 1000.0 * separator.cfg.step_sec
        ),
        "true_sep_idx": true_sep_idx,
        "oracle_sep_gain_active_db": float(si_oracle - si_raw),
        "hop_acc_vs_target": float(np.mean([g["top"] == true_sep_idx for g in gain_trace])) if gain_trace else float("nan"),
        "first_boost_t_ms": first_boost_ms,
        "max_target_gain_db": float(max((max(g["gains_db"].values()) for g in gain_trace), default=0.0)),
        "gaze_imu_informative": bool(gaze_imu_active),
        "matched_sep_azimuths_deg": [round(a, 1) for a in last_matched_azs] if last_matched_azs is not None else None,
        "gaze_imu_note": (
            "Active 2-mic GCC-PHAT DOA matched to separated streams (EEG+Gaze+IMU all active)."
            if gaze_imu_active
            else "All candidates share one dummy direction (no DOA for separated streams): EEG-audio only."
        ),
        "s2st": s2st_engine.summary() if s2st_engine is not None else None,
        "gain_trace": gain_trace,
        "sep_frame_p50_ms": float(np.percentile(sep_ms_list, 50)) if sep_ms_list else 0.0,
        "sep_frame_p99_ms": float(np.percentile(sep_ms_list, 99)) if sep_ms_list else 0.0,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Real-time causal neural separation + AAD boosting E2E.")
    p.add_argument("--synthetic-smoke", action="store_true")
    p.add_argument("--n-sources", type=int, default=2)
    p.add_argument("--duration-sec", type=float, default=12.0)
    p.add_argument("--out-dir", type=Path, default=ROOT / "outputs" / "realtime_neural_aad")
    args = p.parse_args(argv)

    if args.synthetic_smoke:
        ref = RefCAADModel(n_eeg_ch=6, n_segments=1, audio_n_bands=8, direction="centred").eval()
        sel = DynamicCandidateAADNet(rel_dim=14, use_imu_encoder=True).eval()
        sep = CausalOverlapNeuralSeparator(
            lambda x: np.stack([x * 0.7, x * 0.3], axis=0)[: args.n_sources],
            CausalNeuralSeparatorConfig(n_sources=args.n_sources, input_sr_hz=16000, model_sr_hz=16000, context_sec=1.0, step_sec=0.25),
        )
        trial = s67._make_synthetic_raw_trial(duration_sec=args.duration_sec, target_idx=0, seed=42)
        summary = run_realtime_neural_aad_e2e(
            ref_model=ref, selector=sel, separator=sep, trial_data=trial,
            out_dir=args.out_dir, n_sources=args.n_sources, device="cpu", save_wav=False,
            data_label="SYNTHETIC_CI_SMOKE_NEURAL_AAD",
        )
        print(f"[NEURAL_AAD_SMOKE] hops={summary['n_active_hops']} p50_ms={summary['sep_frame_p50_ms']:.3f}")
        return 0
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
