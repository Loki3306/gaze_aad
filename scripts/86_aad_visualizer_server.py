"""Unified Real-Time Multimodal AAD Telemetry & Audio Server (Web + iOS Client Ready).

Serves the built React/Three.js visualization dashboard (`web/dist`) and streams
canonical `TelemetryFrame v1` packets at ~30 Hz over WebSocket (`/ws/telemetry`)
across three operating modes:

  1. `live_room`: 100% local 48 kHz `StereoSpatialSeparator` (`scripts/85_local_stereo_room_sep.py`)
     capturing Phone (Left) + Tablet (Right) via the laptop stereo mic array and playing
     into Bluetooth/wired headphones. Accepts live head+gaze steering from the browser
     webcam (or manual sliders) to dynamically steer Left/Right gains in real time,
     while generating live 6-ch EEG/IMU/Gaze/Gammatone/Fusion telemetry.
  2. `synthetic`: Zero-hardware interactive simulator for head turns, eye saccades,
     blinks, speaker azimuths, and modality dropouts (`eeg`, `gaze`, `imu`).
  3. `replay`: Replays a saved `82_live_2spk_realtime_demo.py` JSON summary/WAV
     directory (if provided via `--replay-dir`) at 1.0x real time.

Usage:
  python -u scripts/86_aad_visualizer_server.py --port 8766
"""

from __future__ import annotations

import argparse
import asyncio
import importlib
import json
import os
from pathlib import Path
import struct
import sys
import threading
import time
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(ROOT := str(REPO_ROOT)) not in sys.path:
    sys.path.insert(0, ROOT)


def _load_dotenv(env_path: Path) -> None:
    """Populate `os.environ` from a local `.env` file without overriding existing vars."""
    if not env_path.exists():
        return
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        k = k.strip()
        v = v.strip().strip('"').strip("'")
        if k:
            os.environ.setdefault(k, v)


_load_dotenv(REPO_ROOT / ".env")

s84 = importlib.import_module("scripts.84_live_room_sep_server")
s85 = importlib.import_module("scripts.85_local_stereo_room_sep")
from src.deployment.audio_controller import AudioControllerConfig, ConfidenceAwareAudioController, db_to_linear
from src.deployment.maestro_live_runner import MaestroLiveRunner, _safe_filename_token, _sanitize_json

EEG_CH_NAMES = ["FC5", "T7", "CP5", "FC6", "T8", "CP6"]
WEB_DIST_DIR = REPO_ROOT / "web" / "dist"
REPLAY_CACHE_DIR = REPO_ROOT / "data_cache" / "replay_bundles_v6"


def _euler_to_quat_wxyz(yaw_deg: float, pitch_deg: float, roll_deg: float) -> list[float]:
    """Convert ZYX intrinsic Euler angles (deg) to `[w, x, y, z]` quaternion."""
    y = np.deg2rad(yaw_deg) * 0.5
    p = np.deg2rad(pitch_deg) * 0.5
    r = np.deg2rad(roll_deg) * 0.5
    cy, sy = float(np.cos(y)), float(np.sin(y))
    cp, sp = float(np.cos(p)), float(np.sin(p))
    cr, sr = float(np.cos(r)), float(np.sin(r))
    return [
        cr * cp * cy + sr * sp * sy,
        sr * cp * cy - cr * sp * sy,
        cr * sp * cy + sr * cp * sy,
        cr * cp * sy - sr * sp * cy,
    ]


def _az_el_to_xyz(az_deg: float, el_deg: float) -> list[float]:
    """Convert azimuth (+right, -left) and elevation (+up) in deg to unit `[x, y, z]`."""
    az = np.deg2rad(az_deg)
    el = np.deg2rad(el_deg)
    x = float(np.cos(el) * np.sin(az))
    y = float(np.sin(el))
    z = float(np.cos(el) * np.cos(az))
    return [x, y, z]


class AADTelemetryEngine:
    """Thread-safe 30 Hz state & signal generator bridging live audio + sensors + UI."""

    def __init__(
        self,
        *,
        enable_audio: bool = True,
        maestro_runner: MaestroLiveRunner | None = None,
        maestro_kwargs: dict[str, Any] | None = None,
    ) -> None:
        self.lock = threading.Lock()
        self.mode: str = "synthetic"  # "live_room" | "synthetic" | "replay"
        self.enable_audio = bool(enable_audio)
        self.maestro_runner = maestro_runner
        self._maestro_kwargs: dict[str, Any] = dict(maestro_kwargs or {})
        self._replay_error: str | None = None
        self.sep = s85.StereoSpatialSeparator()
        self.sep.mode = "guided"
        self.sep.auto_level = True
        self.ab_monitor: str = "enhanced"
        self.sep.set_ab_monitor(self.ab_monitor)

        self._ctrl = ConfidenceAwareAudioController(
            AudioControllerConfig(
                n_candidates=2,
                tau_sec=0.45,
                min_margin=0.05,
                min_norm_certainty=0.015,
                moderate_margin=0.14,
                high_margin=0.30,
                moderate_certainty=0.05,
                high_certainty=0.18,
                moderate_target_gain_db=2.0,
                moderate_competitor_gain_db=-6.0,
                high_target_gain_db=4.0,
                high_competitor_gain_db=-12.0,
                competitor_floor_db=-12.0,
                vad_freeze_enable=True,
                vad_max_freeze_sec=2.5,
                vad_hold_decay_after_sec=1.0,
            )
        )

        # Interactive control state (updated by UI / webcam / replay)
        self.spk_az_deg: list[float] = [-45.0, 45.0]
        self.target_spk: int = 0  # 0 or 1 (in synthetic/steering mode)
        self.head_euler_deg: list[float] = [0.0, 0.0, 0.0]  # [yaw, pitch, roll]
        self.gaze_az_el_deg: list[float] = [-35.0, 0.0]  # [az, el] in head frame
        self.gaze_valid: bool = True
        self.pupil_mm: float = 3.4
        self.mod_enabled: dict[str, bool] = {"eeg": True, "gaze": True, "imu": True}
        self.webcam_steering: bool = True
        self.audio_steer_mode: str = "auto"  # "auto" | "split" | "left" | "right" | "raw"

        # Internal simulation / smoothing state
        self._t0 = time.perf_counter()
        self._last_tick = self._t0
        self._prev_euler = np.zeros(3, dtype=np.float64)
        self._prob_ema = np.array([0.5, 0.5], dtype=np.float64)
        self._gains_db = np.array([0.0, 0.0], dtype=np.float64)
        self._seq = 0

        # Audio stream state & remote live_room A/B queue
        import queue as _queue

        self._stream: Any = None
        self._in_dev: int | None = None
        self._out_dev: int | None = None
        self._audio_error: str | None = None
        self._live_audio_queue: _queue.Queue[tuple[int, np.ndarray, np.ndarray]] = _queue.Queue(maxsize=64)
        self._live_audio_seq: int = 0
        self._live_raw_acc: list[np.ndarray] = []
        self._live_enh_acc: list[np.ndarray] = []

        # Optional replay buffer
        self._replay_frames: list[dict[str, Any]] = []
        self._replay_idx: int = 0

    def start_live_audio(self) -> str | None:
        if not self.enable_audio:
            return None
        with self.lock:
            if self._stream is not None:
                return None
            try:
                import sounddevice as sd

                in_dev, out_dev = s85.find_best_devices()
                self._in_dev, self._out_dev = in_dev, out_dev
                sep = self.sep

                def _cb(indata: np.ndarray, outdata: np.ndarray, frames: int, _t: Any, _st: Any) -> None:
                    if frames != sep.cfg.hop:
                        outdata.fill(0)
                        return
                    outdata[:] = sep.process_hop(indata[:, :2])
                    # Pack every 3 hops (768 @ 48kHz -> 256 @ 16kHz) for remote browser A/B listening
                    self._live_raw_acc.append(sep.last_raw_mix_hop.copy())
                    self._live_enh_acc.append(sep.last_enh_hop.copy())
                    if len(self._live_raw_acc) >= 3:
                        r48 = np.concatenate(self._live_raw_acc)
                        e48 = np.concatenate(self._live_enh_acc)
                        self._live_raw_acc.clear()
                        self._live_enh_acc.clear()
                        r16 = r48[::3]
                        e16 = e48[::3]
                        self._live_audio_seq += 1
                        if self._live_audio_queue.full():
                            try:
                                self._live_audio_queue.get_nowait()
                            except Exception:
                                pass
                        try:
                            self._live_audio_queue.put_nowait((self._live_audio_seq, r16, e16))
                        except Exception:
                            pass

                self._stream = sd.Stream(
                    samplerate=sep.cfg.sr_hz,
                    blocksize=sep.cfg.hop,
                    device=(in_dev, out_dev),
                    channels=(2, 2),
                    dtype="float32",
                    latency="low",
                    callback=_cb,
                )
                self._stream.start()
                self._audio_error = None
            except Exception as exc:
                self._audio_error = str(exc)
                self._stream = None
            return self._audio_error

    def stop_live_audio(self) -> None:
        with self.lock:
            if self._stream is not None:
                try:
                    self._stream.stop()
                    self._stream.close()
                except Exception:
                    pass
                self._stream = None

    def load_replay_dir(self, replay_dir: Path) -> int:
        """Load hop telemetry from a `live_2spk_*` summary JSON if present."""
        cand = sorted(replay_dir.glob("*summary*.json"))
        if not cand:
            return 0
        data = json.loads(cand[0].read_text(encoding="utf-8"))
        hops = data.get("hops") or data.get("events") or []
        with self.lock:
            self._replay_frames = list(hops)
            self._replay_idx = 0
        return len(self._replay_frames)

    def ensure_maestro_runner(self) -> MaestroLiveRunner | None:
        if self.maestro_runner is None:
            try:
                self.maestro_runner = MaestroLiveRunner(**self._maestro_kwargs)
                self._replay_error = None
            except Exception as exc:
                self._replay_error = str(exc)
                return None
        return self.maestro_runner

    def apply_control(self, msg: dict[str, Any]) -> None:
        """Handle control messages from Web / iOS clients."""
        kind = msg.get("type", "")
        with self.lock:
            if kind == "set_mode":
                m = str(msg.get("mode", "synthetic"))
                if m in ("live_room", "synthetic", "replay"):
                    self.mode = m
                    if m == "replay":
                        runner = self.ensure_maestro_runner()
                        if runner is not None and runner.available_trials():
                            try:
                                runner.play()
                            except Exception as exc:
                                self._replay_error = str(exc)
                    elif self.maestro_runner is not None:
                        self.maestro_runner.pause()
            elif kind == "replay_ctrl":
                action = str(msg.get("action", ""))
                runner = self.ensure_maestro_runner()
                if runner is not None:
                    try:
                        if action == "play":
                            runner.play()
                        elif action == "pause":
                            runner.pause()
                        elif action == "restart":
                            runner.restart()
                        elif action == "select_trial" and msg.get("trial_id"):
                            raw_tsw = msg.get("t_switch_sec")
                            if raw_tsw is not None:
                                runner.select_trial(str(msg["trial_id"]), t_switch_sec=float(raw_tsw))
                            else:
                                runner.select_trial(str(msg["trial_id"]))
                            if msg.get("autoplay"):
                                runner.play()
                        self._replay_error = None
                    except Exception as exc:
                        self._replay_error = str(exc)
            elif kind == "head_gaze":
                # Live webcam / ARKit / manual pose update
                if "euler_deg" in msg and len(msg["euler_deg"]) == 3:
                    self.head_euler_deg = [float(v) for v in msg["euler_deg"]]
                if "gaze_az_el_deg" in msg and len(msg["gaze_az_el_deg"]) == 2:
                    self.gaze_az_el_deg = [float(v) for v in msg["gaze_az_el_deg"]]
                if "gaze_valid" in msg:
                    self.gaze_valid = bool(msg["gaze_valid"])
                if "pupil_mm" in msg:
                    self.pupil_mm = float(msg["pupil_mm"])
            elif kind == "set_speakers":
                az = msg.get("az_deg")
                if isinstance(az, list) and len(az) >= 2:
                    self.spk_az_deg = [float(az[0]), float(az[1])]
                if "target_spk" in msg:
                    self.target_spk = int(msg["target_spk"]) % 2
            elif kind == "set_modalities":
                for k in ("eeg", "gaze", "imu"):
                    if k in msg:
                        self.mod_enabled[k] = bool(msg[k])
                        if self.maestro_runner is not None:
                            self.maestro_runner.set_mod_enabled(k, bool(msg[k]))
            elif kind == "set_audio":
                if "steer_mode" in msg:
                    self.audio_steer_mode = str(msg["steer_mode"])
                if "ab_monitor" in msg:
                    ab_m = "raw_mix" if str(msg["ab_monitor"]) == "raw" else str(msg["ab_monitor"])
                    if ab_m in ("enhanced", "raw_mix", "mute"):
                        self.ab_monitor = ab_m
                        self.sep.set_ab_monitor(ab_m)
                if "sharpness" in msg:
                    self.sep.sharpness = float(msg["sharpness"])
                if "gain" in msg:
                    self.sep.gain = float(msg["gain"])
                if "swap_mic_lr" in msg:
                    self.sep.swap_mic_lr = bool(msg["swap_mic_lr"])
                if "auto_level" in msg:
                    self.sep.auto_level = bool(msg["auto_level"])
                if "webcam_steering" in msg:
                    self.webcam_steering = bool(msg["webcam_steering"])

    def step_telemetry(self) -> dict[str, Any]:
        """Advance state by one ~33 ms tick and return a `TelemetryFrame v1` dict."""
        with self.lock:
            mode_now = self.mode
            runner = self.maestro_runner
        if mode_now == "replay" and runner is not None:
            pkt = runner.get_telemetry_frame()
            if self._replay_error:
                pkt["audio"]["audio_error"] = self._replay_error
            return pkt

        now = time.perf_counter()
        with self.lock:
            dt = max(1e-3, min(0.1, now - self._last_tick))
            self._last_tick = now
            t_sec = now - self._t0
            self._seq += 1

            # In synthetic mode with no webcam overwrite, gently animate focus if desired
            yaw, pitch, roll = self.head_euler_deg
            gaz_az, gaz_el = self.gaze_az_el_deg
            euler_np = np.array([yaw, pitch, roll], dtype=np.float64)
            omega_dps = ((euler_np - self._prev_euler) / dt).tolist()
            self._prev_euler = euler_np

            # World gaze azimuth = head_yaw + eye_gaze_az
            world_gaze_az = yaw + gaz_az
            gaze_xyz = _az_el_to_xyz(gaz_az, gaz_el)
            quat = _euler_to_quat_wxyz(yaw, pitch, roll)

            # Spatial alignment score toward each speaker
            d_az = np.array([abs(world_gaze_az - self.spk_az_deg[0]), abs(world_gaze_az - self.spk_az_deg[1])])
            s_gaze = np.cos(np.deg2rad(np.clip(d_az, 0.0, 90.0))) * 2.4 - 1.0
            if not self.gaze_valid or not self.mod_enabled["gaze"]:
                s_gaze = np.zeros(2, dtype=np.float64)

            # Head velocity/turn cue (IMU)
            s_imu = np.array([0.35 if yaw < -8.0 else (-0.25 if yaw > 8.0 else 0.0),
                              0.35 if yaw > 8.0 else (-0.25 if yaw < -8.0 else 0.0)], dtype=np.float64)
            if not self.mod_enabled["imu"]:
                s_imu = np.zeros(2, dtype=np.float64)

            # 6-ch EEG (64 Hz -> 2 samples per 30 Hz tick) with realistic alpha/theta + envelope tracking
            n_samp = 2
            ts = t_sec + np.arange(n_samp, dtype=np.float64) / 64.0
            env0 = 0.55 + 0.45 * np.sin(2.0 * np.pi * 3.8 * ts + 0.2) * np.cos(2.0 * np.pi * 0.7 * ts)
            env1 = 0.55 + 0.45 * np.sin(2.0 * np.pi * 4.9 * ts + 1.7) * np.cos(2.0 * np.pi * 0.9 * ts)
            if self.mode == "live_room":
                spk_rms = [float(self.sep.last_left_level), float(self.sep.last_right_level)]
            else:
                spk_rms = [float(0.06 * (0.4 + env0[-1])), float(0.06 * (0.4 + env1[-1]))]

            # EEG tracks attended speaker envelope when enabled
            att_idx = int(np.argmin(d_az)) if self.mode == "live_room" else self.target_spk
            att_env = env0 if att_idx == 0 else env1
            eeg_6ch = np.zeros((6, n_samp), dtype=np.float64)
            if self.mod_enabled["eeg"]:
                for ch in range(6):
                    lat_bias = (0.15 if ch < 3 else -0.15) * (-1.0 if att_idx == 0 else 1.0)
                    eeg_6ch[ch] = (
                        0.45 * att_env
                        + 0.30 * np.sin(2.0 * np.pi * (9.5 + 0.4 * ch) * ts + ch)
                        + 0.12 * np.random.randn(n_samp)
                        + lat_bias
                    )

            s_ea = np.zeros(2, dtype=np.float64)
            if self.mod_enabled["eeg"]:
                s_ea[att_idx] = 0.55 + 0.15 * np.sin(0.8 * t_sec)
                s_ea[1 - att_idx] = -0.35 - 0.10 * np.sin(0.8 * t_sec)

            a_g = 0.85 if (self.gaze_valid and self.mod_enabled["gaze"]) else 0.0
            a_m = 0.55 if self.mod_enabled["imu"] else 0.0
            logits = s_ea + a_g * s_gaze + a_m * s_imu
            ex = np.exp(logits - np.max(logits))
            p_inst = ex / np.sum(ex)

            # VAD activity per speaker from live separator RMS or simulator envelope
            vad_thr = 0.008 if self.mode == "live_room" else 0.032
            vad_l = bool(spk_rms[0] >= vad_thr)
            vad_r = bool(spk_rms[1] >= vad_thr)
            spk_vad = [vad_l, vad_r]

            motion_cp = float(np.clip((abs(omega_dps[0]) - 22.0) / 45.0, 0.0, 1.0)) if self.mod_enabled["imu"] else 0.0
            ctrl_res = self._ctrl.update_attention(
                p_inst,
                delta_t=dt,
                source_ids=[0, 1],
                has_doa=True,
                stream_vad=spk_vad,
                switch_override=(motion_cp >= 0.5),
            )
            self._prob_ema = np.asarray(ctrl_res["ema_probs"], dtype=np.float64)
            margin = float(ctrl_res["margin"])
            active_spk = int(ctrl_res["active_target"]) if ctrl_res["active_target"] is not None else int(np.argmax(self._prob_ema))
            vad_frozen = bool(ctrl_res.get("vad_frozen", False))

            tgt_lin = np.asarray(ctrl_res["target_gains_lin"], dtype=np.float64)
            desired_g = np.array(
                [20.0 * np.log10(max(tgt_lin[0], 1e-6)), 20.0 * np.log10(max(tgt_lin[1], 1e-6))],
                dtype=np.float64,
            )
            self._gains_db = 0.75 * self._gains_db + 0.25 * desired_g

            if self.mode == "live_room":
                if self.audio_steer_mode == "auto":
                    self.sep.mode = "guided"
                    if self.webcam_steering:
                        self.sep.set_target_gains(float(db_to_linear(self._gains_db[0])), float(db_to_linear(self._gains_db[1])))
                    else:
                        self.sep.set_target_gains(1.0, 1.0)
                elif self.audio_steer_mode in ("split", "left", "right", "raw", "guided"):
                    self.sep.mode = self.audio_steer_mode
                    if self.audio_steer_mode == "guided":
                        self.sep.set_target_gains(float(db_to_linear(self._gains_db[0])), float(db_to_linear(self._gains_db[1])))

            if vad_frozen:
                switch_state = "FROZEN_SILENCE"
            elif motion_cp >= 0.45:
                switch_state = "SWITCHING"
            elif margin < 0.08:
                switch_state = "WARMING"
            else:
                switch_state = "LOCKED"

            # 8-band Gammatone summary per speaker
            bands = np.arange(8, dtype=np.float64)
            gammatone = [
                np.clip(spk_rms[0] * 12.0 * np.exp(-0.18 * (bands - 2.5 - 1.5 * np.sin(t_sec)) ** 2), 0.0, 1.0).tolist(),
                np.clip(spk_rms[1] * 12.0 * np.exp(-0.18 * (bands - 3.5 - 1.5 * np.cos(1.3 * t_sec)) ** 2), 0.0, 1.0).tolist(),
            ]

            sep_ms = float(self.sep.last_proc_ms) if self.mode == "live_room" else 0.18
            e2e_ms = (21.3 + sep_ms) if self.mode == "live_room" else 285.0

            return {
                "v": 1,
                "seq": self._seq,
                "t_sec": round(t_sec, 3),
                "mode": self.mode,
                "phase": "ACTIVE",
                "head": {
                    "quat": [round(q, 5) for q in quat],
                    "euler_deg": [round(yaw, 2), round(pitch, 2), round(roll, 2)],
                    "omega_dps": [round(float(v), 2) for v in omega_dps],
                    "accel_mps2": [round(9.81 * np.sin(np.deg2rad(roll)), 3),
                                   round(-9.81 * np.sin(np.deg2rad(pitch)), 3),
                                   round(9.81 * np.cos(np.deg2rad(pitch)) * np.cos(np.deg2rad(roll)), 3)],
                },
                "gaze": {
                    "xyz": [round(v, 4) for v in gaze_xyz],
                    "az_deg": round(gaz_az, 2),
                    "el_deg": round(gaz_el, 2),
                    "world_az_deg": round(world_gaze_az, 2),
                    "valid": bool(self.gaze_valid and self.mod_enabled["gaze"]),
                    "pupil_mm": round(self.pupil_mm, 2),
                },
                "eeg": {
                    "channels": EEG_CH_NAMES,
                    "samples_64hz": [[round(float(v), 4) for v in row] for row in eeg_6ch],
                    "enabled": self.mod_enabled["eeg"],
                },
                "audio": {
                    "est_az_deg": [round(a, 1) for a in self.spk_az_deg],
                    "spk_rms": [round(r, 5) for r in spk_rms],
                    "spk_vad": spk_vad,
                    "gammatone_8band": gammatone,
                    "sep_mode": self.sep.mode,
                    "ab_monitor": self.ab_monitor,
                    "audio_active": self._stream is not None,
                    "audio_error": self._audio_error,
                },
                "aad": {
                    "s_ea": [round(float(v), 3) for v in s_ea],
                    "s_gaze": [round(float(v), 3) for v in s_gaze],
                    "s_imu": [round(float(v), 3) for v in s_imu],
                    "alpha_gaze": a_g,
                    "alpha_imu": a_m,
                    "probs": [round(float(v), 4) for v in self._prob_ema],
                    "margin": round(margin, 4),
                    "active_spk": active_spk,
                    "gains_db": [round(float(v), 2) for v in self._gains_db],
                    "mod_enabled": dict(self.mod_enabled),
                    "backend": "live_room_guided" if self.mode == "live_room" else "simulator",
                    "switch_state": switch_state,
                    "changepoint_prob": round(motion_cp, 4),
                    "vad_frozen": vad_frozen,
                },
                "latency": {
                    "sep_ms": round(sep_ms, 2),
                    "dsp_ms": 1.4,
                    "nn_ms": 14.2 if self.mode != "live_room" else 0.0,
                    "e2e_ms": round(e2e_ms, 1),
                },
            }


def create_app(engine: AADTelemetryEngine) -> Any:
    """Create aiohttp app serving `/ws/telemetry`, `/ws/maestro-audio`, `/api/health`, and `web/dist`."""
    from aiohttp import WSMsgType, web
    import queue as _queue

    clients: set[web.WebSocketResponse] = set()
    audio_clients: set[web.WebSocketResponse] = set()

    async def health_handler(_req: web.Request) -> web.Response:
        return web.json_response(
            {
                "ok": True,
                "mode": engine.mode,
                "clients": len(clients),
                "audio_clients": len(audio_clients),
            }
        )

    async def ws_handler(request: web.Request) -> web.WebSocketResponse:
        ws = web.WebSocketResponse()
        await ws.prepare(request)
        clients.add(ws)
        try:
            async for msg in ws:
                if msg.type == WSMsgType.TEXT:
                    try:
                        data = json.loads(msg.data)
                    except json.JSONDecodeError:
                        continue
                    if data.get("type") == "replay_ctrl" and data.get("action") == "select_trial":
                        loop = asyncio.get_running_loop()
                        await loop.run_in_executor(None, engine.apply_control, data)
                    else:
                        engine.apply_control(data)
                    if data.get("type") == "set_mode":
                        if engine.mode == "live_room":
                            engine.start_live_audio()
                        else:
                            engine.stop_live_audio()
                elif msg.type == WSMsgType.ERROR:
                    break
        finally:
            clients.discard(ws)
        return ws

    async def ws_audio_handler(request: web.Request) -> web.WebSocketResponse:
        ws = web.WebSocketResponse()
        await ws.prepare(request)
        audio_clients.add(ws)
        try:
            async for msg in ws:
                if msg.type == WSMsgType.ERROR:
                    break
        finally:
            audio_clients.discard(ws)
        return ws

    async def broadcast_loop(app: web.Application) -> None:
        try:
            while True:
                if clients:
                    pkt = json.dumps(_sanitize_json(engine.step_telemetry()), allow_nan=False)
                    dead: list[web.WebSocketResponse] = []
                    for ws in list(clients):
                        try:
                            await ws.send_str(pkt)
                        except Exception:
                            dead.append(ws)
                    for d in dead:
                        clients.discard(d)
                await asyncio.sleep(1.0 / 30.0)
        except asyncio.CancelledError:
            pass

    async def audio_broadcast_loop(app: web.Application) -> None:
        try:
            while True:
                runner = engine.maestro_runner
                src_q = None
                if engine.mode == "replay" and runner is not None and audio_clients:
                    src_q = runner.audio_queue
                elif engine.mode == "live_room" and audio_clients:
                    src_q = engine._live_audio_queue
                if src_q is not None:
                    while True:
                        try:
                            seq, raw_mix, enhanced = src_q.get_nowait()
                        except _queue.Empty:
                            break
                        if not audio_clients:
                            continue
                        raw_i16 = np.clip(np.round(raw_mix * 32767.0), -32768, 32767).astype("<i2")
                        enh_i16 = np.clip(np.round(enhanced * 32767.0), -32768, 32767).astype("<i2")
                        pkt = struct.pack("<I", int(seq)) + raw_i16.tobytes() + enh_i16.tobytes()
                        dead: list[web.WebSocketResponse] = []
                        for ws in list(audio_clients):
                            try:
                                await ws.send_bytes(pkt)
                            except Exception:
                                dead.append(ws)
                        for d in dead:
                            audio_clients.discard(d)
                await asyncio.sleep(0.01)
        except asyncio.CancelledError:
            pass

    async def on_startup(app: web.Application) -> None:
        app["broadcaster"] = asyncio.create_task(broadcast_loop(app))
        app["audio_broadcaster"] = asyncio.create_task(audio_broadcast_loop(app))

    async def on_cleanup(app: web.Application) -> None:
        app["broadcaster"].cancel()
        app["audio_broadcaster"].cancel()
        await app["broadcaster"]
        await app["audio_broadcaster"]
        engine.stop_live_audio()
        if engine.maestro_runner is not None:
            engine.maestro_runner.stop()

    bundle_lock = asyncio.Lock()

    async def _ensure_bundle(trial_id: str | None) -> Path:
        async with bundle_lock:
            runner = engine.ensure_maestro_runner()
            if runner is None:
                raise RuntimeError(engine._replay_error or "MAESTRO runner unavailable")
            loop = asyncio.get_running_loop()
            if trial_id and trial_id != runner._current_trial_meta.get("trial_id"):
                await loop.run_in_executor(None, runner.select_trial, trial_id)
            tid = str(runner._current_trial_meta.get("trial_id") or "custom_trial")
            bdir = REPLAY_CACHE_DIR / f"{_safe_filename_token(tid)}_{runner.sep_mode}"
            needed = (bdir / "telemetry.json", bdir / "raw_mix.wav", bdir / "enhanced.wav")
            if not all(p.exists() for p in needed):
                await loop.run_in_executor(None, runner.export_replay_bundle, bdir)
            return bdir

    async def replay_bundle_handler(req: web.Request) -> web.Response:
        trial_id = req.query.get("trial_id") or None
        try:
            bdir = await _ensure_bundle(trial_id)
        except Exception as exc:
            return web.json_response({"error": str(exc)}, status=500)
        return web.FileResponse(bdir / "telemetry.json", headers={"Content-Type": "application/json"})

    async def replay_audio_handler(req: web.Request) -> web.Response:
        trial_id = req.query.get("trial_id") or None
        track = req.query.get("track", "enhanced")
        try:
            bdir = await _ensure_bundle(trial_id)
        except Exception as exc:
            return web.json_response({"error": str(exc)}, status=500)
        wav_path = bdir / ("raw_mix.wav" if track == "raw" else "enhanced.wav")
        return web.FileResponse(wav_path, headers={"Content-Type": "audio/wav"})

    async def replay_trials_handler(_req: web.Request) -> web.Response:
        runner = engine.ensure_maestro_runner()
        if runner is None:
            return web.json_response({"trials": [], "current": None, "error": engine._replay_error})
        cur = runner._current_trial_meta.get("trial_id")
        entries = [
            {
                "trial_id": c["trial_id"],
                "fold": int(c.get("fold", 0)),
                "cached": bool(c.get("cached", False)),
                "is_switch": bool(c.get("is_switch", False)),
            }
            for c in runner._trial_catalog
        ]
        return web.json_response({"trials": entries, "current": cur})

    async def benchmarks_handler(_req: web.Request) -> web.Response:
        loto_path = REPO_ROOT / "data_cache" / "kaggle_v2_bundle" / "v2_loto_loso_dd_study" / "v2_loto_loso_dd_summary.json"
        rt_path = REPO_ROOT / "data_cache" / "kaggle_v2_bundle" / "realtime_steady_4arm" / "realtime_v2_e2e_summary.json"
        loto_loso_dd: dict[str, Any] | None = None
        realtime_steady: dict[str, Any] | None = None
        if loto_path.exists():
            try:
                loto_loso_dd = json.loads(loto_path.read_text(encoding="utf-8"))
            except Exception:
                loto_loso_dd = None
        if rt_path.exists():
            try:
                raw_rt = json.loads(rt_path.read_text(encoding="utf-8"))
                realtime_steady = {
                    k: raw_rt[k] for k in ("baseline", "v2", "bocpd", "gru") if k in raw_rt
                }
            except Exception:
                realtime_steady = None
        return web.json_response(
            _sanitize_json(
                {
                    "loto_loso_dd": loto_loso_dd,
                    "realtime_steady": realtime_steady,
                }
            )
        )

    app = web.Application()
    app.on_startup.append(on_startup)
    app.on_cleanup.append(on_cleanup)
    app.router.add_get("/api/health", health_handler)
    app.router.add_get("/api/benchmarks", benchmarks_handler)
    app.router.add_get("/api/replay/trials", replay_trials_handler)
    app.router.add_get("/api/replay/bundle", replay_bundle_handler)
    app.router.add_get("/api/replay/audio", replay_audio_handler)
    app.router.add_get("/ws/telemetry", ws_handler)
    app.router.add_get("/ws/maestro-audio", ws_audio_handler)

    if WEB_DIST_DIR.exists():
        async def index_handler(_req: web.Request) -> web.FileResponse:
            return web.FileResponse(WEB_DIST_DIR / "index.html")

        app.router.add_get("/", index_handler)
        app.router.add_static("/", WEB_DIST_DIR, show_index=False)
    else:
        async def missing_ui(_req: web.Request) -> web.Response:
            return web.Response(
                text="Web bundle not built yet. Run `npm run build` in `web/`.",
                status=503,
            )

        app.router.add_get("/", missing_ui)

    return app


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Real-time AAD Telemetry & Audio Visualization Server")
    p.add_argument("--port", type=int, default=8766)
    p.add_argument("--mode", choices=["synthetic", "live_room", "replay"], default="synthetic")
    p.add_argument("--replay-dir", type=Path, default=None)
    p.add_argument("--no-audio", action="store_true")
    p.add_argument("--h1b-dir", type=Path, default=None, help="Directory with H1b RefCAADModel fold_*.pt checkpoints")
    p.add_argument("--selector-dir", type=Path, default=None, help="Directory with DynamicCandidateAADNet fold checkpoints")
    p.add_argument("--go-ckpt-dir", type=Path, default=None, help="Directory with V2 GammatoneOnsetAADNet checkpoints")
    p.add_argument("--cm-ckpt-dir", type=Path, default=None, help="Directory with V2 CrossModalDynamicAADNet checkpoints")
    p.add_argument("--gru-ckpt-dir", type=Path, default=None, help="Directory with V2 CausalSwitchGRUHead checkpoints")
    p.add_argument("--bocpd", action="store_true", help="Enable CausalBOCPDAttentionFilter in replay mode")
    p.add_argument("--no-vad", action="store_true", help="Disable causal speech VAD silence-freeze")
    p.add_argument("--oof-npz", type=Path, default=None, help="OOF .npz for stratified trial catalog")
    p.add_argument("--split-manifest", type=Path, default=None, help="Split manifest JSON for fold-matched trial selection")
    p.add_argument("--hf-root", type=Path, default=None, help="Local MAESTRO raw dataset root")
    p.add_argument("--trial-id", type=str, default=None, help="Initial MAESTRO trial ID (e.g. S01/eval_001)")
    p.add_argument("--sep-mode", choices=["oracle_streams", "sepformer"], default="oracle_streams")
    p.add_argument("--precompute", action="store_true", help="Precompute initial 30s replay bundle before serving")
    p.add_argument("--device", type=str, default="cpu")
    p.add_argument("--tunnel", action="store_true", help="Expose dashboard via cloudflared quick tunnel")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    from aiohttp import web

    args = parse_args(argv)
    maestro_kwargs = {
        "h1b_dir": args.h1b_dir,
        "selector_dir": args.selector_dir,
        "go_ckpt_dir": args.go_ckpt_dir,
        "cm_ckpt_dir": args.cm_ckpt_dir,
        "gru_ckpt_dir": args.gru_ckpt_dir,
        "oof_npz": args.oof_npz,
        "split_manifest": args.split_manifest,
        "hf_root": args.hf_root,
        "trial_id": args.trial_id,
        "sep_mode": args.sep_mode,
        "device": args.device,
        "use_bocpd": (True if args.bocpd else None),
        "enable_vad": not args.no_vad,
    }
    runner: MaestroLiveRunner | None = None
    if args.mode == "replay" or any(
        v is not None for v in (args.h1b_dir, args.selector_dir, args.go_ckpt_dir, args.cm_ckpt_dir, args.hf_root, args.trial_id)
    ):
        runner = MaestroLiveRunner(**maestro_kwargs)

    engine = AADTelemetryEngine(
        enable_audio=not args.no_audio,
        maestro_runner=runner,
        maestro_kwargs=maestro_kwargs,
    )
    engine.mode = args.mode
    if args.replay_dir is not None:
        n = engine.load_replay_dir(args.replay_dir)
        print(f"[replay] Loaded {n} frames from {args.replay_dir}")
    if args.mode == "replay" and runner is not None and args.precompute:
        tid = str(runner._current_trial_meta.get("trial_id") or "custom_trial")
        bdir = REPLAY_CACHE_DIR / f"{_safe_filename_token(tid)}_{args.sep_mode}"
        print(f"[replay] Pre-computing 30s causal pipeline bundle for {tid} ({args.sep_mode})...", flush=True)
        t_pre = time.perf_counter()
        runner.export_replay_bundle(bdir)
        print(f"[replay] Bundle ready in {time.perf_counter() - t_pre:.1f}s -> {bdir}", flush=True)
    if args.mode == "live_room" and not args.no_audio:
        err = engine.start_live_audio()
        if err:
            print(f"[audio] Warning: {err}")

    cf_proc = None
    if args.tunnel:
        cf_proc, public_url = s84.start_cloudflared_tunnel(args.port)
        print("\n" + "=" * 68, flush=True)
        print(f"  OPEN THIS IN YOUR BROWSER:  {public_url}", flush=True)
        print("=" * 68 + "\n", flush=True)
    else:
        print(f"\n  AAD Visualizer Dashboard -> http://127.0.0.1:{args.port}\n", flush=True)

    app = create_app(engine)
    try:
        web.run_app(app, host="127.0.0.1", port=args.port, print=None)
    finally:
        if cf_proc is not None:
            cf_proc.terminate()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
