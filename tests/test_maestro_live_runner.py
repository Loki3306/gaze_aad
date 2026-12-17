"""End-to-end tests for MaestroLiveRunner and /ws/maestro-audio binary streaming."""

from __future__ import annotations

import asyncio
import importlib.util
import json
import math
from pathlib import Path
import struct
import sys
import unittest

import numpy as np

from src.deployment.maestro_live_runner import MaestroLiveRunner

REPO_ROOT = Path(__file__).resolve().parents[1]
H1B_DIR = (
    REPO_ROOT
    / "data_cache"
    / "models"
    / "stage3_6_confirmatory_freeze"
    / "stage3_6_confirmatory_freeze"
    / "checkpoints"
    / "h1b_s42"
)
SELECTOR_DIR = REPO_ROOT / "data_cache" / "models" / "dynamic_caches" / "stage2_dynamic_core"
SERVER_SCRIPT = REPO_ROOT / "scripts" / "86_aad_visualizer_server.py"


def _load_server_module():
    if "s86" in sys.modules:
        return sys.modules["s86"]
    spec = importlib.util.spec_from_file_location("s86", SERVER_SCRIPT)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["s86"] = mod
    spec.loader.exec_module(mod)
    return mod


def _make_synthetic_maestro_trial(duration_sec: float = 3.0, seed: int = 7) -> dict[str, object]:
    """Build a synthetic raw MAESTRO-shaped trial dict (500Hz EEG, 120Hz IMU, 50Hz Gaze, 16kHz audio)."""
    rng = np.random.default_rng(seed)

    # 500 Hz EEG (6 channels: FC5, T7, CP5, FC6, T8, CP6)
    n_eeg = int(round(duration_sec * 500))
    t_eeg = np.arange(n_eeg, dtype=np.float32) / 500.0
    eeg_500 = np.stack(
        [
            8.0 * np.sin(2.0 * np.pi * (4.0 + 0.5 * ch) * t_eeg) + rng.normal(0.0, 1.0, n_eeg).astype(np.float32)
            for ch in range(6)
        ],
        axis=1,
    ).astype(np.float32)

    # 120 Hz IMU
    imu_t = np.arange(0.0, duration_sec, 1.0 / 120.0, dtype=np.float64)
    n_imu = len(imu_t)
    imu_acc = np.tile(np.array([[0.0, 0.0, 9.81]], dtype=np.float32), (n_imu, 1))
    imu_acc += rng.normal(0.0, 0.02, (n_imu, 3)).astype(np.float32)
    imu_gyro = np.zeros((n_imu, 3), dtype=np.float32)
    imu_gyro[:, 2] = (5.0 * np.sin(2.0 * np.pi * 0.4 * imu_t)).astype(np.float32)

    # 50 Hz Gaze looking toward speaker 0 (-67.5 deg)
    gaze_t = np.arange(0.0, duration_sec, 1.0 / 50.0, dtype=np.float64)
    n_gaze = len(gaze_t)
    az_rad = math.radians(-67.5)
    gaze_vec = np.array([math.sin(az_rad), 0.0, math.cos(az_rad)], dtype=np.float32)
    gaze_xyz = np.tile(gaze_vec[None, :], (n_gaze, 1))
    gaze_valid = np.ones(n_gaze, dtype=bool)
    gaze_pupil_lr = np.full((n_gaze, 2), 3.5, dtype=np.float32)

    # 16 kHz 4-channel speech-like modulated audio
    n_aud = int(round(duration_sec * 16000))
    t_aud = np.arange(n_aud, dtype=np.float32) / 16000.0
    aud_4 = np.zeros((4, n_aud), dtype=np.float32)
    for ch in range(4):
        env = 0.5 * (1.0 + np.sin(2.0 * np.pi * (3.5 + 0.7 * ch) * t_aud))
        carrier = np.sin(2.0 * np.pi * (180.0 + 70.0 * ch) * t_aud) + 0.4 * rng.normal(0.0, 1.0, n_aud).astype(np.float32)
        aud_4[ch] = (0.1 * env * carrier).astype(np.float32)

    return {
        "eeg_500hz": eeg_500,
        "gaze_t": gaze_t,
        "gaze_xyz": gaze_xyz,
        "gaze_valid": gaze_valid,
        "gaze_pupil_lr": gaze_pupil_lr,
        "imu_t": imu_t,
        "imu_acc": imu_acc,
        "imu_gyro": imu_gyro,
        "aud_16khz": aud_4,
        "target_idx": 0,
    }


@unittest.skipUnless(
    (H1B_DIR / "fold_00.pt").exists() and (SELECTOR_DIR / "dynamic_candidate_fold0.pt").exists(),
    "Real extracted checkpoints (fold_00.pt + dynamic_candidate_fold0.pt) not found",
)
class TestMaestroLiveRunner(unittest.TestCase):
    def test_end_to_end_real_checkpoints_and_telemetry(self) -> None:
        runner = MaestroLiveRunner(
            h1b_dir=H1B_DIR,
            selector_dir=SELECTOR_DIR,
            sep_mode="oracle_streams",
            device="cpu",
            hop_sec=0.5,
            frame_ms=20.0,
            duration_sec=3.0,
            loop=False,
        )
        try:
            trial = _make_synthetic_maestro_trial(duration_sec=3.0)
            runner.load_trial_data(trial, fold=0, trial_id="S02/eval_007")

            # Step 125 ticks = 2.5 s (> fast_lock_min_sec=1.5s, triggers multiple 0.5s neural hops)
            for _ in range(125):
                runner.step_tick()

            pkt = runner.get_telemetry_frame()
            self.assertEqual(pkt["v"], 1)
            self.assertEqual(pkt["mode"], "replay")
            self.assertGreater(pkt["t_sec"], 2.0)

            # Head & Gaze
            self.assertEqual(len(pkt["head"]["quat"]), 4)
            self.assertAlmostEqual(float(np.linalg.norm(pkt["head"]["quat"])), 1.0, places=3)
            self.assertEqual(len(pkt["head"]["euler_deg"]), 3)
            self.assertEqual(len(pkt["head"]["omega_dps"]), 3)
            self.assertEqual(len(pkt["head"]["accel_mps2"]), 3)
            self.assertEqual(len(pkt["gaze"]["xyz"]), 3)
            self.assertTrue(pkt["gaze"]["valid"])
            self.assertAlmostEqual(pkt["gaze"]["pupil_mm"], 3.5, places=1)

            # EEG & Audio
            self.assertEqual(pkt["eeg"]["channels"], ["FC5", "T7", "CP5", "FC6", "T8", "CP6"])
            self.assertEqual(len(pkt["eeg"]["samples_64hz"]), 6)
            self.assertEqual(len(pkt["audio"]["est_az_deg"]), 2)
            self.assertEqual(len(pkt["audio"]["spk_rms"]), 2)
            self.assertGreater(max(pkt["audio"]["spk_rms"]), 0.0)
            self.assertEqual(len(pkt["audio"]["gammatone_8band"]), 2)
            self.assertEqual(len(pkt["audio"]["gammatone_8band"][0]), 8)
            self.assertEqual(pkt["audio"]["sep_mode"], "oracle_streams")

            # AAD neural outputs
            aad = pkt["aad"]
            self.assertEqual(len(aad["s_ea"]), 2)
            self.assertEqual(len(aad["s_gaze"]), 2)
            self.assertEqual(len(aad["s_imu"]), 2)
            self.assertEqual(len(aad["probs"]), 2)
            self.assertAlmostEqual(sum(aad["probs"]), 1.0, places=3)
            self.assertEqual(len(aad["gains_db"]), 2)
            self.assertTrue(all(math.isfinite(x) for x in aad["s_ea"] + aad["s_gaze"] + aad["s_imu"]))

            # Replay metadata
            self.assertEqual(pkt["replay"]["trial_id"], "S02/eval_007")
            self.assertEqual(pkt["replay"]["fold"], 0)

            # Audio queue chunks (320 samples @ 16kHz per 20ms tick)
            self.assertFalse(runner.audio_queue.empty())
            aseq, raw_mix, enhanced = runner.audio_queue.get_nowait()
            self.assertGreaterEqual(aseq, 1)
            self.assertEqual(raw_mix.shape, (320,))
            self.assertEqual(enhanced.shape, (320,))
            self.assertTrue(np.all(np.isfinite(raw_mix)))
            self.assertTrue(np.all(np.isfinite(enhanced)))

            # Modality disable propagates to telemetry
            runner.set_mod_enabled("gaze", False)
            pkt_nogaze = runner.get_telemetry_frame()
            self.assertFalse(pkt_nogaze["gaze"]["valid"])

            # Restart resets cursor and drains audio_queue
            runner.restart()
            self.assertTrue(runner.audio_queue.empty())
            pkt_rst = runner.get_telemetry_frame()
            self.assertEqual(pkt_rst["t_sec"], 0.0)
        finally:
            runner.stop()

    def test_ws_maestro_audio_packet_format_and_replay_ctrl(self) -> None:
        from aiohttp.test_utils import TestClient, TestServer

        s86 = _load_server_module()
        runner = MaestroLiveRunner(
            h1b_dir=H1B_DIR,
            selector_dir=SELECTOR_DIR,
            sep_mode="oracle_streams",
            device="cpu",
            hop_sec=0.5,
            frame_ms=20.0,
            duration_sec=2.0,
            loop=False,
        )
        runner.load_trial_data(_make_synthetic_maestro_trial(duration_sec=2.0), fold=0, trial_id="S02/eval_007")

        async def _run() -> None:
            eng = s86.AADTelemetryEngine(enable_audio=False, maestro_runner=runner)
            app = s86.create_app(eng)
            async with TestClient(TestServer(app)) as client:
                async with client.ws_connect("/ws/telemetry") as ws_tel, client.ws_connect("/ws/maestro-audio") as ws_aud:
                    await ws_tel.send_str(json.dumps({"type": "set_mode", "mode": "replay"}))
                    await asyncio.sleep(0.05)

                    # Produce a deterministic audio chunk via step_tick()
                    runner.step_tick()
                    raw_pkt = await asyncio.wait_for(ws_aud.receive_bytes(), timeout=2.0)

                    # Binary packet: <I uint32 seq + int16[320] raw_mix + int16[320] enhanced
                    self.assertEqual(len(raw_pkt), 4 + 4 * 320)
                    seq = struct.unpack_from("<I", raw_pkt, 0)[0]
                    self.assertGreaterEqual(seq, 1)
                    pcm = np.frombuffer(raw_pkt[4:], dtype="<i2")
                    self.assertEqual(pcm.shape, (640,))

                    # Pause & restart via replay_ctrl
                    await ws_tel.send_str(json.dumps({"type": "replay_ctrl", "action": "pause"}))
                    await ws_tel.send_str(json.dumps({"type": "replay_ctrl", "action": "restart"}))
                    tel = None
                    deadline = asyncio.get_running_loop().time() + 2.0
                    while asyncio.get_running_loop().time() < deadline:
                        tel_raw = await asyncio.wait_for(ws_tel.receive_str(), timeout=2.0)
                        cand = json.loads(tel_raw)
                        if cand.get("mode") == "replay" and cand.get("phase") == "PAUSED":
                            tel = cand
                            break
                    self.assertIsNotNone(tel)
                    assert tel is not None
                    self.assertEqual(tel["v"], 1)
                    self.assertEqual(tel["mode"], "replay")
                    self.assertEqual(tel["phase"], "PAUSED")

        try:
            asyncio.run(_run())
        finally:
            runner.stop()

    def test_sepformer_mode_e2e_mocked_separator(self) -> None:
        from unittest.mock import patch

        if not H1B_DIR.exists() or not SELECTOR_DIR.exists():
            self.skipTest("Extracted fold checkpoints not found under data_cache/models/")

        def _fake_sep_fn(x_1d: np.ndarray) -> np.ndarray:
            return np.stack([0.6 * x_1d, 0.4 * x_1d], axis=0).astype(np.float64)

        with patch("src.deployment.neural_separator.make_speechbrain_sepformer_fn", return_value=_fake_sep_fn):
            runner = MaestroLiveRunner(
                h1b_dir=H1B_DIR,
                selector_dir=SELECTOR_DIR,
                sep_mode="sepformer",
                device="cpu",
                hop_sec=0.5,
                frame_ms=20.0,
                duration_sec=3.0,
                loop=False,
            )
            try:
                trial = _make_synthetic_maestro_trial(duration_sec=3.0)
                runner.load_trial_data(trial, fold=0, trial_id="S04/eval_016")
                for _ in range(130):
                    runner.step_tick()
                pkt = runner.get_telemetry_frame()
                self.assertEqual(pkt["audio"]["sep_mode"], "sepformer")
                self.assertGreater(pkt["latency"]["sep_ms"], 0.0)
                self.assertEqual(len(pkt["aad"]["gains_db"]), 2)
            finally:
                runner.stop()

    def test_export_replay_bundle_and_http_endpoints(self) -> None:
        import tempfile
        from aiohttp.test_utils import TestClient, TestServer

        if not H1B_DIR.exists() or not SELECTOR_DIR.exists():
            self.skipTest("Extracted fold checkpoints not found under data_cache/models/")

        s86 = _load_server_module()

        runner = MaestroLiveRunner(
            h1b_dir=H1B_DIR,
            selector_dir=SELECTOR_DIR,
            sep_mode="oracle_streams",
            device="cpu",
            hop_sec=0.5,
            frame_ms=20.0,
            duration_sec=2.0,
            loop=False,
        )
        try:
            trial = _make_synthetic_maestro_trial(duration_sec=2.0)
            runner.load_trial_data(trial, fold=0, trial_id="S02/eval_007")
            with tempfile.TemporaryDirectory() as tmp:
                bdir = runner.export_replay_bundle(Path(tmp) / "bundle")
                self.assertTrue((bdir / "raw_mix.wav").exists())
                self.assertTrue((bdir / "enhanced.wav").exists())
                self.assertTrue((bdir / "telemetry.json").exists())
                bjson = json.loads((bdir / "telemetry.json").read_text(encoding="utf-8"))
                self.assertEqual(bjson["trial_id"], "S02/eval_007")
                self.assertEqual(len(bjson["frames"]), 100)

                async def _http() -> None:
                    old_cache = s86.REPLAY_CACHE_DIR
                    s86.REPLAY_CACHE_DIR = Path(tmp) / "cache"
                    try:
                        eng = s86.AADTelemetryEngine(enable_audio=False, maestro_runner=runner)
                        eng.mode = "replay"
                        app = s86.create_app(eng)
                        async with TestClient(TestServer(app)) as client:
                            r1 = await client.get("/api/replay/bundle?trial_id=S02/eval_007")
                            self.assertEqual(r1.status, 200)
                            r2 = await client.get("/api/replay/audio?trial_id=S02/eval_007&track=enhanced")
                            self.assertEqual(r2.status, 200)
                            wav_bytes = await r2.read()
                            self.assertEqual(wav_bytes[:4], b"RIFF")
                    finally:
                        s86.REPLAY_CACHE_DIR = old_cache

                asyncio.run(_http())
        finally:
            runner.stop()


if __name__ == "__main__":
    unittest.main()
