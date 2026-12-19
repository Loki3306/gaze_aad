"""Tests for V2 demo upgrades: CausalStreamVAD, silence-freeze, guided gain + A/B bypass, and V2/switch MaestroLiveRunner."""

from __future__ import annotations

import asyncio
import importlib.util
import json
import math
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.deployment.attention_switch_sim import build_spliced_switch_trial
from src.deployment.audio_controller import AudioControllerConfig, ConfidenceAwareAudioController
from src.deployment.maestro_live_runner import MaestroDiscoveredPaths, MaestroLiveRunner
from src.deployment.speech_vad import CausalStreamVAD, CausalStreamVADConfig
from src.models.causal_switch_gru import CausalSwitchGRUHead
from src.models.cross_modal_dynamic_aad import CrossModalDynamicAADNet
from src.models.gammatone_onset_aad import GammatoneOnsetAADNet


def _load_script(rel_path: str, mod_name: str):
    if mod_name in sys.modules:
        return sys.modules[mod_name]
    spec = importlib.util.spec_from_file_location(mod_name, REPO_ROOT / rel_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod


def _make_synthetic_maestro_trial(duration_sec: float = 6.0, seed: int = 11, target_idx: int = 0) -> dict[str, object]:
    rng = np.random.default_rng(seed)
    n_eeg = int(round(duration_sec * 500))
    t_eeg = np.arange(n_eeg, dtype=np.float32) / 500.0
    eeg_500 = np.stack(
        [
            6.0 * np.sin(2.0 * np.pi * (4.0 + 0.4 * ch) * t_eeg) + rng.normal(0.0, 0.8, n_eeg).astype(np.float32)
            for ch in range(6)
        ],
        axis=1,
    ).astype(np.float32)

    imu_t = np.arange(0.0, duration_sec, 1.0 / 120.0, dtype=np.float64)
    n_imu = len(imu_t)
    imu_acc = np.tile(np.array([[0.0, 0.0, 9.81]], dtype=np.float32), (n_imu, 1))
    imu_gyro = np.zeros((n_imu, 3), dtype=np.float32)

    gaze_t = np.arange(0.0, duration_sec, 1.0 / 50.0, dtype=np.float64)
    n_gaze = len(gaze_t)
    az = -45.0 if target_idx == 0 else 45.0
    gv = np.array([math.sin(math.radians(az)), 0.0, math.cos(math.radians(az))], dtype=np.float32)
    gaze_xyz = np.tile(gv[None, :], (n_gaze, 1))
    gaze_valid = np.ones(n_gaze, dtype=bool)
    gaze_pupil_lr = np.full((n_gaze, 2), 3.4, dtype=np.float32)

    n_aud = int(round(duration_sec * 16000))
    t_aud = np.arange(n_aud, dtype=np.float32) / 16000.0
    aud_4 = np.stack(
        [
            (0.08 * (0.5 + 0.5 * np.sin(2.0 * np.pi * (3.5 + 0.5 * k) * t_aud)) * np.sin(2.0 * np.pi * (180.0 + 60.0 * k) * t_aud)).astype(np.float32)
            for k in range(4)
        ],
        axis=0,
    )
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
        "target_idx": int(target_idx),
        "azimuths_deg": [-67.5, -22.5, 22.5, 67.5],
    }


class TestDemoUpgradeV2AndVAD(unittest.TestCase):
    def test_causal_stream_vad_speech_vs_noise_and_hangover(self) -> None:
        vad = CausalStreamVAD(CausalStreamVADConfig(sample_rate_hz=16000, attack_sec=0.04, hangover_sec=0.20))
        rng = np.random.default_rng(0)
        sr = 16000
        hop = 320  # 20 ms
        t = np.arange(hop, dtype=np.float64) / sr

        # Quiet noise baseline (flat spectrum, low RMS)
        noise = 0.002 * rng.standard_normal(hop)
        for _ in range(10):
            res = vad.update_streams({"sep_0": noise, "sep_1": noise})
        self.assertFalse(res["sep_0"])

        # Tonal harmonic speech active on sep_0 only (>= attack_sec = 40ms -> 3 hops)
        speech = 0.08 * (np.sin(2 * np.pi * 220.0 * t) + 0.5 * np.sin(2 * np.pi * 440.0 * t))
        for _ in range(4):
            res = vad.update_streams({"sep_0": speech, "sep_1": noise})
        self.assertTrue(res["sep_0"])
        self.assertFalse(res["sep_1"])

        # Brief 100ms pause stays active under 200ms hangover, then drops after 300ms
        for _ in range(5):
            res_hang = vad.update_streams({"sep_0": noise, "sep_1": noise})
        self.assertTrue(res_hang["sep_0"])

        for _ in range(12):
            res_after = vad.update_streams({"sep_0": noise, "sep_1": noise})
        self.assertFalse(res_after["sep_0"])

    def test_controller_vad_silence_freeze_and_switch_override(self) -> None:
        ctrl = ConfidenceAwareAudioController(
            AudioControllerConfig(
                n_candidates=2,
                tau_sec=0.5,
                vad_freeze_enable=True,
                vad_max_freeze_sec=2.0,
                vad_hold_decay_after_sec=1.0,
            )
        )
        # Lock strongly onto speaker 0
        for _ in range(4):
            st = ctrl.update_attention(np.array([0.92, 0.08]), delta_t=0.5, source_ids=[0, 1], stream_vad=[True, True])
        self.assertEqual(st["active_source_id"], 0)
        self.assertFalse(st["vad_frozen"])

        # Both silent + adversarial noisy posteriors: should stay frozen on 0
        st_f = ctrl.update_attention(np.array([0.35, 0.65]), delta_t=0.5, source_ids=[0, 1], stream_vad=[False, False])
        self.assertTrue(st_f["vad_frozen"])
        self.assertEqual(st_f["active_source_id"], 0)

        # After > vad_max_freeze_sec, freeze expires and allows switch
        for _ in range(4):
            st_u = ctrl.update_attention(np.array([0.10, 0.90]), delta_t=0.5, source_ids=[0, 1], stream_vad=[False, True])
        self.assertFalse(st_u["vad_frozen"])
        self.assertEqual(st_u["active_source_id"], 1)

        # Immediate unfreeze when switch_override=True even on first silent step
        st_sw = ctrl.update_attention(
            np.array([0.95, 0.05]),
            delta_t=0.5,
            source_ids=[0, 1],
            stream_vad=[True, False],
            switch_override=True,
        )
        self.assertFalse(st_sw["vad_frozen"])

    def test_stereo_separator_guided_mode_and_ab_monitor(self) -> None:
        s85 = _load_script("scripts/85_local_stereo_room_sep.py", "s85")
        sep = s85.StereoSpatialSeparator()
        sep.mode = "guided"
        sep.set_target_gains(1.5, 0.25)
        hop = sep.cfg.hop
        t = np.arange(hop, dtype=np.float64) / sep.cfg.sr_hz
        stereo = np.stack([0.08 * np.sin(2 * np.pi * 300.0 * t), 0.05 * np.sin(2 * np.pi * 700.0 * t)], axis=1)

        out_enh = sep.process_hop(stereo)
        self.assertEqual(out_enh.shape, (hop, 2))
        self.assertTrue(np.all(np.isfinite(out_enh)))

        sep.set_ab_monitor("raw_mix")
        for _ in range(8):
            out_raw = sep.process_hop(stereo)
        self.assertTrue(np.all(np.isfinite(out_raw)))
        self.assertEqual(sep.last_raw_mix_hop.shape, (hop,))
        self.assertEqual(sep.last_enh_hop.shape, (hop,))

        sep.set_ab_monitor("mute")
        for _ in range(10):
            out_mute = sep.process_hop(stereo)
        self.assertLess(float(np.max(np.abs(out_mute))), 1e-4)

    def test_v2_checkpoints_switch_trial_and_server_ab_controls(self) -> None:
        s86 = _load_script("scripts/86_aad_visualizer_server.py", "s86")
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            go_dir = tmp_p / "go"
            cm_dir = tmp_p / "cm"
            gru_dir = tmp_p / "gru"
            go_dir.mkdir()
            cm_dir.mkdir()
            gru_dir.mkdir()

            torch.save(GammatoneOnsetAADNet().state_dict(), go_dir / "gammatone_onset_s42_fold00.pt")
            torch.save(
                CrossModalDynamicAADNet(rel_dim=14, rel_seq_ch=11, imu_rel_seq_ch=8, use_switch_head=True).state_dict(),
                cm_dir / "crossmodal_mh_s42_fold0.pt",
            )
            torch.save(CausalSwitchGRUHead().state_dict(), gru_dir / "gru_sw_s42_fold0.pt")

            from unittest.mock import patch

            disc = MaestroDiscoveredPaths(go_ckpt_dir=go_dir, cm_ckpt_dir=cm_dir, gru_ckpt_dir=gru_dir)
            with patch("src.deployment.maestro_live_runner.auto_discover_maestro_paths", return_value=disc):
                runner = MaestroLiveRunner(
                    go_ckpt_dir=go_dir,
                    cm_ckpt_dir=cm_dir,
                    gru_ckpt_dir=gru_dir,
                    sep_mode="oracle_streams",
                    device="cpu",
                    hop_sec=0.5,
                    frame_ms=20.0,
                    duration_sec=30.0,
                    loop=False,
                    use_bocpd=True,
                    enable_vad=True,
                )
            try:
                td_a = _make_synthetic_maestro_trial(duration_sec=30.0, seed=1, target_idx=0)
                td_b = _make_synthetic_maestro_trial(duration_sec=30.0, seed=2, target_idx=1)
                sw_td = build_spliced_switch_trial(td_a, td_b, t_switch_sec=15.0, crossfade_ms=20.0)
                sw_td["azimuths_deg"] = [-45.0, 45.0]
                runner.load_trial_data(sw_td, fold=0, trial_id="SWITCH::S01/eval_001__TO__S02/eval_002")

                # Pre-switch check (t = 2.0s)
                for _ in range(100):
                    runner.step_tick()
                pkt_pre = runner.get_telemetry_frame()
                self.assertEqual(pkt_pre["aad"]["backend"], "v2_gru")
                self.assertIn(pkt_pre["aad"]["switch_state"], ("WARMING", "LOCKED", "SWITCHING", "FROZEN_SILENCE"))
                self.assertEqual(len(pkt_pre["audio"]["spk_vad"]), 2)
                self.assertEqual(pkt_pre["replay"]["target_slot"], 0)
                self.assertAlmostEqual(float(pkt_pre["replay"]["t_switch_sec"]), 15.0, places=2)

                # Post-switch check (step to t = 16.0s)
                for _ in range(700):
                    runner.step_tick()
                pkt_post = runner.get_telemetry_frame()
                self.assertEqual(pkt_post["replay"]["target_slot"], 1)
                self.assertIsNotNone(json.dumps(pkt_post))

                # HTTP /api/replay/bundle with SWITCH:: trial_id (checks Windows-safe path sanitization)
                from aiohttp.test_utils import TestClient, TestServer

                async def _http_sw() -> None:
                    old_cache = s86.REPLAY_CACHE_DIR
                    s86.REPLAY_CACHE_DIR = tmp_p / "replay_cache"
                    try:
                        eng = s86.AADTelemetryEngine(enable_audio=False, maestro_runner=runner)
                        eng.mode = "replay"
                        app = s86.create_app(eng)
                        async with TestClient(TestServer(app)) as client:
                            rt = await client.get("/api/replay/trials")
                            self.assertEqual(rt.status, 200)
                            rt_json = await rt.json()
                            self.assertIn("trials", rt_json)
                            r = await client.get(
                                "/api/replay/bundle?trial_id=SWITCH::S01/eval_001__TO__S02/eval_002"
                            )
                            self.assertEqual(r.status, 200)
                    finally:
                        s86.REPLAY_CACHE_DIR = old_cache

                asyncio.run(_http_sw())
            finally:
                runner.stop()

        # Server live_room A/B control
        eng = s86.AADTelemetryEngine(enable_audio=False)
        eng.apply_control({"type": "set_mode", "mode": "live_room"})
        eng.apply_control({"type": "set_audio", "ab_monitor": "raw_mix", "steer_mode": "auto"})
        pkt = eng.step_telemetry()
        self.assertEqual(pkt["audio"]["ab_monitor"], "raw_mix")
        self.assertEqual(pkt["audio"]["sep_mode"], "guided")
        self.assertEqual(pkt["aad"]["backend"], "live_room_guided")
        self.assertEqual(len(pkt["audio"]["spk_vad"]), 2)

    def test_live_audio_nonblocking_and_pause_no_repeat_eeg(self) -> None:
        import time

        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            go_dir = tmp_p / "go"
            cm_dir = tmp_p / "cm"
            go_dir.mkdir()
            cm_dir.mkdir()
            torch.save(GammatoneOnsetAADNet().state_dict(), go_dir / "gammatone_onset_s42_fold00.pt")
            torch.save(
                CrossModalDynamicAADNet(rel_dim=14, rel_seq_ch=11, imu_rel_seq_ch=8, use_switch_head=True).state_dict(),
                cm_dir / "crossmodal_mh_s42_fold0.pt",
            )
            from unittest.mock import patch

            disc = MaestroDiscoveredPaths(go_ckpt_dir=go_dir, cm_ckpt_dir=cm_dir)
            with patch("src.deployment.maestro_live_runner.auto_discover_maestro_paths", return_value=disc):
                runner = MaestroLiveRunner(
                    go_ckpt_dir=go_dir,
                    cm_ckpt_dir=cm_dir,
                    sep_mode="oracle_streams",
                    device="cpu",
                    hop_sec=0.5,
                    frame_ms=20.0,
                    duration_sec=4.0,
                    loop=False,
                )
            try:
                runner.load_trial_data(_make_synthetic_maestro_trial(duration_sec=4.0, seed=9), fold=0, trial_id="S02/eval_007")
                # Check idle/pause emits empty sample slices rather than repeating stale samples
                pkt_p1 = runner.get_telemetry_frame()
                pkt_p2 = runner.get_telemetry_frame()
                self.assertEqual(pkt_p1["eeg"]["samples_64hz"], [[] for _ in range(6)])
                self.assertEqual(pkt_p2["eeg"]["samples_64hz"], [[] for _ in range(6)])

                # Live play must emit steady 20ms audio packets even across V2 warm-up + hops
                runner.play()
                recv_ts: list[float] = []
                deadline = time.perf_counter() + 2.4
                while time.perf_counter() < deadline and len(recv_ts) < 90:
                    try:
                        _ = runner.audio_queue.get(timeout=0.15)
                        recv_ts.append(time.perf_counter())
                    except Exception:
                        pass
                runner.pause()
                self.assertGreaterEqual(len(recv_ts), 70)
                gaps_ms = [(recv_ts[i] - recv_ts[i - 1]) * 1000.0 for i in range(1, len(recv_ts))]
                self.assertLess(max(gaps_ms), 150.0)
            finally:
                runner.stop()

    def test_benchmarks_endpoint_strips_row_arrays(self) -> None:
        from aiohttp.test_utils import TestClient, TestServer

        s86 = _load_script("scripts/86_aad_visualizer_server.py", "s86")

        async def _check() -> None:
            eng = s86.AADTelemetryEngine(enable_audio=False)
            app = s86.create_app(eng)
            async with TestClient(TestServer(app)) as client:
                r = await client.get("/api/benchmarks")
                self.assertEqual(r.status, 200)
                data = await r.json()
                self.assertIn("loto_loso_dd", data)
                self.assertIn("realtime_steady", data)
                if data["loto_loso_dd"] is not None:
                    self.assertIn("regimes", data["loto_loso_dd"])
                    self.assertIn("loto", data["loto_loso_dd"]["regimes"])
                if data["realtime_steady"] is not None:
                    for k in data["realtime_steady"]:
                        self.assertFalse(k.endswith("_rows"), f"Unexpected rows array: {k}")
                        self.assertIn(k, ("baseline", "v2", "bocpd", "gru"))

        asyncio.run(_check())

    def test_select_trial_custom_t_switch_sec(self) -> None:
        from unittest.mock import patch

        s86 = _load_script("scripts/86_aad_visualizer_server.py", "s86")
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            go_dir = tmp_p / "go"
            cm_dir = tmp_p / "cm"
            hf_dir = tmp_p / "hf"
            go_dir.mkdir()
            cm_dir.mkdir()
            hf_dir.mkdir()
            torch.save(GammatoneOnsetAADNet().state_dict(), go_dir / "gammatone_onset_s42_fold00.pt")
            torch.save(
                CrossModalDynamicAADNet(rel_dim=14, rel_seq_ch=11, imu_rel_seq_ch=8, use_switch_head=True).state_dict(),
                cm_dir / "crossmodal_mh_s42_fold0.pt",
            )
            disc = MaestroDiscoveredPaths(go_ckpt_dir=go_dir, cm_ckpt_dir=cm_dir)
            with patch("src.deployment.maestro_live_runner.auto_discover_maestro_paths", return_value=disc):
                runner = MaestroLiveRunner(
                    go_ckpt_dir=go_dir,
                    cm_ckpt_dir=cm_dir,
                    hf_root=hf_dir,
                    sep_mode="oracle_streams",
                    device="cpu",
                    duration_sec=30.0,
                    loop=False,
                )
            runner.hf_root = hf_dir
            try:
                def _fake_load(**kwargs):
                    tgt = 0 if kwargs.get("subj_str") == "S01" else 1
                    return _make_synthetic_maestro_trial(duration_sec=30.0, seed=10 + tgt, target_idx=tgt)

                with patch("src.deployment.maestro_live_runner.load_raw_maestro_trial_from_hf", side_effect=_fake_load):
                    runner.select_trial("SWITCH::S01/eval_001__TO__S02/eval_002", t_switch_sec=10.0)
                    pkt10 = runner.get_telemetry_frame()
                    self.assertAlmostEqual(float(pkt10["replay"]["t_switch_sec"]), 10.0, places=2)

                    # Verify server apply_control forwards & clamps t_switch_sec to [5.0, 25.0]
                    eng = s86.AADTelemetryEngine(enable_audio=False, maestro_runner=runner)
                    eng.mode = "replay"
                    eng.apply_control(
                        {
                            "type": "replay_ctrl",
                            "action": "select_trial",
                            "trial_id": "SWITCH::S01/eval_001__TO__S02/eval_002",
                            "t_switch_sec": 29.5,
                        }
                    )
                    pkt25 = runner.get_telemetry_frame()
                    self.assertAlmostEqual(float(pkt25["replay"]["t_switch_sec"]), 25.0, places=2)
            finally:
                runner.stop()


if __name__ == "__main__":
    unittest.main()
