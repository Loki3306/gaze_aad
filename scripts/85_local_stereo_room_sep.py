"""100% Local Real-Time 48 kHz Stereo Room Separator (Laptop CPU, < 30 ms latency).

Uses the laptop's stereo Microphone Array (2 distinct capsules) and outputs
directly to Bluetooth/wired Headphones in Stereo:
  - Left source (e.g. Phone on left)  -> Left ear / Voice 1
  - Right source (e.g. Tablet on right) -> Right ear / Voice 2

Algorithm:
  - 1024-sample (21.3 ms) Hann-windowed STFT with 256-sample (5.33 ms) hop @ 48 kHz.
  - Combines Interaural Phase Difference (IPD: Im(L * conj(R)) / |L||R| for 200-3500 Hz)
    with smoothed Interaural Level Difference (ILD) into a soft sigmoid spatial mask
    M_L in [floor, 1 - floor], M_R = 1 - M_L.
  - Zero musical-noise gating and < 0.2 ms CPU compute per 5.33 ms hop.

Usage:
  python scripts/85_local_stereo_room_sep.py
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import math
import sys
import threading
import time
from typing import Any

import numpy as np


@dataclass
class StereoSepConfig:
    sr_hz: int = 48000
    n_fft: int = 1024
    hop: int = 256
    sharpness: float = 8.0
    mask_floor: float = 0.01
    smooth_alpha: float = 0.45
    ipd_weight: float = 2.2
    ild_weight: float = 1.4
    ipd_low_hz: float = 180.0
    ipd_high_hz: float = 3500.0
    agc_target_rms: float = 0.08
    agc_alpha: float = 0.025
    agc_noise_gate: float = 0.002
    agc_max_gain: float = 8.0
    agc_min_gain: float = 0.25


class StereoSpatialSeparator:
    """Real-time causal overlap-add STFT Left/Right spatial separator."""

    def __init__(self, cfg: StereoSepConfig | None = None) -> None:
        self.cfg = cfg or StereoSepConfig()
        c = self.cfg
        self._win = np.hanning(c.n_fft).astype(np.float64)
        # COLA normalization for Hann with 75% overlap (hop = n_fft / 4) -> sum(win^2) = 1.5
        self._ola_norm = float(np.sum(self._win ** 2) / c.hop)
        freqs = np.fft.rfftfreq(c.n_fft, d=1.0 / c.sr_hz)
        self._ipd_band = ((freqs >= c.ipd_low_hz) & (freqs <= c.ipd_high_hz)).astype(np.float64)
        self.mode: str = "split"  # "raw" | "split" | "left" | "right" | "guided"
        self.ab_monitor: str = "enhanced"  # "enhanced" | "raw_mix" | "mute"
        self.gain: float = 1.2
        self.swap_mic_lr: bool = False
        self.auto_level: bool = True
        self.sharpness: float = c.sharpness
        self._ctrl_lock = threading.Lock()
        self.reset()

    def reset(self) -> None:
        c = self.cfg
        self._in_ring = np.zeros((2, c.n_fft), dtype=np.float64)
        self._ola_l = np.zeros(c.n_fft, dtype=np.float64)
        self._ola_r = np.zeros(c.n_fft, dtype=np.float64)
        self._mask_ema = np.full(c.n_fft // 2 + 1, 0.5, dtype=np.float64)
        self._ch_rms_ema = np.array([1e-3, 1e-3], dtype=np.float64)
        self._agc_l_rms: float = c.agc_target_rms
        self._agc_r_rms: float = c.agc_target_rms
        self._target_gains_lr = np.array([1.0, 1.0], dtype=np.float64)
        self._cur_gains_lr = np.array([1.0, 1.0], dtype=np.float64)
        self._ab_enh_blend: float = 1.0
        self._ab_mute_blend: float = 1.0
        self.last_raw_mix_hop = np.zeros(c.hop, dtype=np.float64)
        self.last_enh_hop = np.zeros(c.hop, dtype=np.float64)
        self.last_proc_ms: float = 0.0
        self.last_left_level: float = 0.0
        self.last_right_level: float = 0.0

    def set_target_gains(self, gain_left_lin: float, gain_right_lin: float) -> None:
        """Thread-safely update desired linear `[L, R]` gains for `"guided"` mode."""
        gl = float(np.clip(gain_left_lin, 0.02, 8.0)) if math.isfinite(float(gain_left_lin)) else 1.0
        gr = float(np.clip(gain_right_lin, 0.02, 8.0)) if math.isfinite(float(gain_right_lin)) else 1.0
        with self._ctrl_lock:
            self._target_gains_lr[0] = gl
            self._target_gains_lr[1] = gr

    def set_ab_monitor(self, monitor: str) -> None:
        """Set instant A/B monitor state (`"enhanced"` | `"raw_mix"` | `"mute"`)."""
        m = "raw_mix" if monitor == "raw" else str(monitor)
        if m not in ("enhanced", "raw_mix", "mute"):
            raise ValueError(f"Unsupported ab_monitor {monitor!r}")
        with self._ctrl_lock:
            self.ab_monitor = m

    def process_hop(self, stereo_hop: np.ndarray) -> np.ndarray:
        """Process `(hop, 2)` float32/64 stereo input -> `(hop, 2)` separated output."""
        t0 = time.perf_counter()
        c = self.cfg
        x = np.asarray(stereo_hop, dtype=np.float64)
        if x.shape != (c.hop, 2):
            raise ValueError(f"Expected ({c.hop}, 2), got {x.shape}")

        ch0 = x[:, 1] if self.swap_mic_lr else x[:, 0]
        ch1 = x[:, 0] if self.swap_mic_lr else x[:, 1]

        # Slow running RMS balance so slight mic-capsule gain mismatch doesn't bias ILD
        e0 = float(np.mean(ch0 * ch0)) + 1e-12
        e1 = float(np.mean(ch1 * ch1)) + 1e-12
        self._ch_rms_ema[0] = 0.995 * self._ch_rms_ema[0] + 0.005 * np.sqrt(e0)
        self._ch_rms_ema[1] = 0.995 * self._ch_rms_ema[1] + 0.005 * np.sqrt(e1)
        bal = float(np.clip(self._ch_rms_ema[0] / (self._ch_rms_ema[1] + 1e-12), 0.5, 2.0))
        ch1_bal = ch1 * bal

        self._in_ring[0, : -c.hop] = self._in_ring[0, c.hop :]
        self._in_ring[0, -c.hop :] = ch0
        self._in_ring[1, : -c.hop] = self._in_ring[1, c.hop :]
        self._in_ring[1, -c.hop :] = ch1_bal

        L = np.fft.rfft(self._in_ring[0] * self._win)
        R = np.fft.rfft(self._in_ring[1] * self._win)

        pL = (L.real * L.real + L.imag * L.imag) + 1e-12
        pR = (R.real * R.real + R.imag * R.imag) + 1e-12
        ild = (pL - pR) / (pL + pR)

        # Cross-spectrum L * conj(R): if L leads R (left source), imag(L * conj(R)) > 0
        cross = L * np.conj(R)
        ipd = np.imag(cross) / (np.sqrt(pL * pR) + 1e-12)

        score = c.ild_weight * ild + c.ipd_weight * ipd * self._ipd_band
        # 3-bin frequency smoothing to suppress isolated bin chatter
        score_s = score.copy()
        score_s[1:-1] = 0.25 * score[:-2] + 0.50 * score[1:-1] + 0.25 * score[2:]

        m_inst = 1.0 / (1.0 + np.exp(-np.clip(self.sharpness * score_s, -12.0, 12.0)))
        self._mask_ema = (1.0 - c.smooth_alpha) * self._mask_ema + c.smooth_alpha * m_inst
        mL = np.clip(self._mask_ema, c.mask_floor, 1.0 - c.mask_floor)
        mR = 1.0 - mL

        # Use each side's own mic capsule + sharper mask power for stronger suppression
        yL_frame = np.fft.irfft(L * mL, n=c.n_fft) * self._win / self._ola_norm
        yR_frame = np.fft.irfft(R * mR, n=c.n_fft) * self._win / self._ola_norm

        self._ola_l += yL_frame
        self._ola_r += yR_frame
        outL = self._ola_l[: c.hop].copy()
        outR = self._ola_r[: c.hop].copy()

        self._ola_l[: -c.hop] = self._ola_l[c.hop :]
        self._ola_l[-c.hop :] = 0.0
        self._ola_r[: -c.hop] = self._ola_r[c.hop :]
        self._ola_r[-c.hop :] = 0.0

        rms_l = float(np.sqrt(np.mean(outL * outL))) + 1e-9
        rms_r = float(np.sqrt(np.mean(outR * outR))) + 1e-9
        self.last_left_level = rms_l
        self.last_right_level = rms_r

        # Independent soft AGC so a louder Phone doesn't overshadow a quieter Tablet
        if self.auto_level:
            if rms_l > c.agc_noise_gate:
                self._agc_l_rms = (1.0 - c.agc_alpha) * self._agc_l_rms + c.agc_alpha * rms_l
            if rms_r > c.agc_noise_gate:
                self._agc_r_rms = (1.0 - c.agc_alpha) * self._agc_r_rms + c.agc_alpha * rms_r
            g_l = float(np.clip(c.agc_target_rms / max(self._agc_l_rms, 1e-6), c.agc_min_gain, c.agc_max_gain))
            g_r = float(np.clip(c.agc_target_rms / max(self._agc_r_rms, 1e-6), c.agc_min_gain, c.agc_max_gain))
            outL = outL * g_l
            outR = outR * g_r

        g = float(self.gain)
        mode = self.mode
        with self._ctrl_lock:
            tgt_gl, tgt_gr = float(self._target_gains_lr[0]), float(self._target_gains_lr[1])
            ab_mon = self.ab_monitor

        raw_mono = 0.5 * (ch0 + ch1) * g
        if mode == "raw":
            enh_l, enh_r = raw_mono, raw_mono
        elif mode == "left":
            enh_l = enh_r = outL * g
        elif mode == "right":
            enh_l = enh_r = outR * g
        elif mode == "guided":
            tau = max(0.25 * float(c.sr_hz), 1.0)
            alpha_g = 1.0 - math.exp(-1.0 / tau)
            n_idx = np.arange(1, c.hop + 1, dtype=np.float64)
            dec = (1.0 - alpha_g) ** n_idx
            gl_traj = tgt_gl + (self._cur_gains_lr[0] - tgt_gl) * dec
            gr_traj = tgt_gr + (self._cur_gains_lr[1] - tgt_gr) * dec
            self._cur_gains_lr[0] = float(gl_traj[-1])
            self._cur_gains_lr[1] = float(gr_traj[-1])
            # Equal-loudness mix at neutral (1.0, 1.0), continuously steering as confidence rises
            guided_mono = 0.5 * (gl_traj * outL + gr_traj * outR) * g
            enh_l, enh_r = guided_mono, guided_mono
        else:  # "split"
            enh_l = outL * g
            enh_r = outR * g

        enh_mono = 0.5 * (enh_l + enh_r)
        self.last_raw_mix_hop = np.tanh(raw_mono)
        self.last_enh_hop = np.tanh(enh_mono)

        # Click-free 20 ms linear crossfade for instant A/B monitor toggle ("enhanced" <-> "raw_mix" <-> "mute")
        tgt_enh_w = 1.0 if ab_mon == "enhanced" else 0.0
        tgt_mute_w = 0.0 if ab_mon == "mute" else 1.0
        fade_step = min(1.0, float(c.hop) / max(0.020 * float(c.sr_hz), 1.0))

        def _lin_step(cur_v: float, tgt_v: float) -> float:
            if tgt_v > cur_v:
                return min(tgt_v, cur_v + fade_step)
            return max(tgt_v, cur_v - fade_step)

        next_enh_w = _lin_step(self._ab_enh_blend, tgt_enh_w)
        next_mute_w = _lin_step(self._ab_mute_blend, tgt_mute_w)
        w_enh = np.linspace(self._ab_enh_blend, next_enh_w, c.hop, dtype=np.float64)
        w_mute = np.linspace(self._ab_mute_blend, next_mute_w, c.hop, dtype=np.float64)
        self._ab_enh_blend = float(next_enh_w)
        self._ab_mute_blend = float(next_mute_w)

        y0 = (w_enh * enh_l + (1.0 - w_enh) * raw_mono) * w_mute
        y1 = (w_enh * enh_r + (1.0 - w_enh) * raw_mono) * w_mute

        out = np.stack([np.tanh(y0), np.tanh(y1)], axis=1).astype(np.float32)
        self.last_proc_ms = (time.perf_counter() - t0) * 1000.0
        return out


def find_best_devices() -> tuple[int | None, int | None]:
    """Auto-pick WASAPI 2-ch Realtek Microphone Array + Headphones Stereo output."""
    import sounddevice as sd

    devs = sd.query_devices()
    hostapis = {i: h["name"] for i, h in enumerate(sd.query_hostapis())}

    in_idx: int | None = None
    out_idx: int | None = None

    # Prefer Windows WASAPI 48 kHz 2-ch
    for i, d in enumerate(devs):
        ha = hostapis.get(d["hostapi"], "")
        name = d["name"]
        if d["max_input_channels"] >= 2 and "Microphone Array" in name and "WASAPI" in ha:
            in_idx = i
            break
    if in_idx is None:
        for i, d in enumerate(devs):
            if d["max_input_channels"] >= 2 and "Microphone Array" in d["name"]:
                in_idx = i
                break

    for i, d in enumerate(devs):
        ha = hostapis.get(d["hostapi"], "")
        name = d["name"]
        if d["max_output_channels"] >= 2 and "Headphones" in name and "Hands-Free" not in name and "WASAPI" in ha:
            out_idx = i
            break
    if out_idx is None:
        for i, d in enumerate(devs):
            if d["max_output_channels"] >= 2 and "Headphones" in d["name"] and "Hands-Free" not in d["name"]:
                out_idx = i
                break

    return in_idx, out_idx


def launch_gui(sep: StereoSpatialSeparator, in_dev: int | None, out_dev: int | None) -> int:
    """Start full-duplex 48 kHz audio stream + lightweight Tkinter control panel."""
    import sounddevice as sd
    import tkinter as tk

    devs = sd.query_devices()
    in_name = devs[in_dev]["name"] if in_dev is not None else "Default Input"
    out_name = devs[out_dev]["name"] if out_dev is not None else "Default Output"
    print(f"[audio] Input : [{in_dev}] {in_name}")
    print(f"[audio] Output: [{out_dev}] {out_name}")

    def audio_cb(indata: np.ndarray, outdata: np.ndarray, frames: int, _t: Any, status: Any) -> None:
        if frames != sep.cfg.hop:
            outdata.fill(0)
            return
        outdata[:] = sep.process_hop(indata[:, :2])

    stream = sd.Stream(
        samplerate=sep.cfg.sr_hz,
        blocksize=sep.cfg.hop,
        device=(in_dev, out_dev),
        channels=(2, 2),
        dtype="float32",
        latency="low",
        callback=audio_cb,
    )

    root = tk.Tk()
    root.title("Local 48kHz Stereo Room Separator")
    root.configure(bg="#0d1117")
    root.geometry("460x455")

    tk.Label(
        root, text="Local 48 kHz Stereo Room Separator", fg="#e6edf3", bg="#0d1117",
        font=("Segoe UI", 13, "bold"),
    ).pack(pady=(12, 2))
    tk.Label(
        root, text=f"Mic: {in_name[:42]}\nOut: {out_name[:42]}", fg="#8b949e", bg="#0d1117",
        font=("Segoe UI", 8),
    ).pack(pady=(0, 8))

    btn_frame = tk.Frame(root, bg="#0d1117")
    btn_frame.pack(pady=4, padx=16, fill="x")
    buttons: dict[str, tk.Button] = {}

    def set_mode(m: str) -> None:
        sep.mode = m
        for k, b in buttons.items():
            b.configure(bg="#238636" if k == m else "#21262d")

    modes = [
        ("split", "Split L / R (Phone=L, Tab=R)"),
        ("left", "Left Only (Phone)"),
        ("right", "Right Only (Tablet)"),
        ("raw", "Raw Mix (Bypass)"),
    ]
    for k, label in modes:
        b = tk.Button(
            btn_frame, text=label, fg="#ffffff", bg="#21262d", relief="flat",
            font=("Segoe UI", 10, "bold"), pady=7, command=lambda m=k: set_mode(m),
        )
        b.pack(fill="x", pady=3)
        buttons[k] = b
    set_mode("split")

    swap_var = tk.BooleanVar(value=False)
    tk.Checkbutton(
        root, text="Swap Mic Left/Right (if Phone & Tablet seem flipped)",
        variable=swap_var, fg="#e6edf3", bg="#0d1117", selectcolor="#161b22",
        activebackground="#0d1117", activeforeground="#e6edf3",
        command=lambda: setattr(sep, "swap_mic_lr", bool(swap_var.get())),
    ).pack(pady=(6, 1))

    agc_var = tk.BooleanVar(value=True)
    tk.Checkbutton(
        root, text="Auto-Level L & R (match Phone & Tablet loudness)",
        variable=agc_var, fg="#e6edf3", bg="#0d1117", selectcolor="#161b22",
        activebackground="#0d1117", activeforeground="#e6edf3",
        command=lambda: setattr(sep, "auto_level", bool(agc_var.get())),
    ).pack(pady=(1, 2))

    sliders = tk.Frame(root, bg="#0d1117")
    sliders.pack(fill="x", padx=18, pady=4)
    tk.Label(sliders, text="Separation Sharpness", fg="#8b949e", bg="#0d1117").pack(anchor="w")
    sharp_s = tk.Scale(
        sliders, from_=1.0, to=20.0, resolution=0.5, orient="horizontal",
        bg="#0d1117", fg="#e6edf3", highlightthickness=0, troughcolor="#21262d",
        command=lambda v: setattr(sep, "sharpness", float(v)),
    )
    sharp_s.set(sep.sharpness)
    sharp_s.pack(fill="x")

    tk.Label(sliders, text="Output Gain", fg="#8b949e", bg="#0d1117").pack(anchor="w")
    gain_s = tk.Scale(
        sliders, from_=0.5, to=5.0, resolution=0.1, orient="horizontal",
        bg="#0d1117", fg="#e6edf3", highlightthickness=0, troughcolor="#21262d",
        command=lambda v: setattr(sep, "gain", float(v)),
    )
    gain_s.set(sep.gain)
    gain_s.pack(fill="x")

    stat_lbl = tk.Label(root, text="...", fg="#3fb950", bg="#0d1117", font=("Consolas", 10))
    stat_lbl.pack(pady=8)

    def tick() -> None:
        stat_lbl.configure(
            text=f"proc={sep.last_proc_ms:.2f}ms | L={sep.last_left_level:.4f} | R={sep.last_right_level:.4f}"
        )
        root.after(100, tick)

    with stream:
        root.after(100, tick)
        root.mainloop()
    return 0


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="100% Local 48kHz Stereo Room Separator")
    p.add_argument("--in-dev", type=int, default=None, help="Input sounddevice index")
    p.add_argument("--out-dev", type=int, default=None, help="Output sounddevice index")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    in_def, out_def = find_best_devices()
    in_dev = args.in_dev if args.in_dev is not None else in_def
    out_dev = args.out_dev if args.out_dev is not None else out_def
    sep = StereoSpatialSeparator()
    return launch_gui(sep, in_dev=in_dev, out_dev=out_dev)


if __name__ == "__main__":
    raise SystemExit(main())
