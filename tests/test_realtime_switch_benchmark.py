"""Unit and E2E tests for Dynamic Attention Switch simulation and Script 93."""

from __future__ import annotations

import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.deployment.attention_switch_sim import (
    build_spliced_switch_trial,
    compute_switch_metrics,
    infer_pre_post_target_speakers,
    make_synthetic_switch_trial,
)
from src.deployment.audio_controller import compute_si_sdr_db


class TestAttentionSwitchSim(unittest.TestCase):
    def test_build_spliced_switch_trial_shapes_monotonicity_and_crossfade(self) -> None:
        trial_a = make_synthetic_switch_trial(duration_sec=30.0, t_switch_sec=15.0, seed=11)
        trial_b = make_synthetic_switch_trial(duration_sec=30.0, t_switch_sec=15.0, seed=22)

        # Replace audio with known constants to verify cosine crossfade behavior cleanly.
        trial_a["aud_16khz"] = np.ones((2, 30 * 16000), dtype=np.float64)
        trial_b["aud_16khz"] = -np.ones((2, 30 * 16000), dtype=np.float64)

        # Inject a duplicate timestamp in trial_b to verify strict monotonicity enforcement.
        trial_b["gaze_t"][0] = 0.0
        trial_a["gaze_t"][-1] = 14.999
        trial_b["imu_t"][0] = 0.0

        spliced = build_spliced_switch_trial(
            trial_a,
            trial_b,
            t_switch_sec=15.0,
            crossfade_ms=50.0,
        )

        self.assertEqual(spliced["target_idx"], 0)
        self.assertEqual(spliced["post_switch_target_idx"], 1)
        self.assertEqual(spliced["switch_t_ms"], 15000.0)

        self.assertEqual(spliced["eeg_500hz"].shape, (30 * 500, 6))
        self.assertEqual(spliced["aud_16khz"].shape, (2, 30 * 16000))

        gaze_t = spliced["gaze_t"]
        imu_t = spliced["imu_t"]
        self.assertGreater(gaze_t.size, 0)
        self.assertGreater(imu_t.size, 0)
        self.assertTrue(np.all(np.diff(gaze_t) > 0.0), "gaze_t must be strictly increasing")
        self.assertTrue(np.all(np.diff(imu_t) > 0.0), "imu_t must be strictly increasing")

        self.assertEqual(spliced["gaze_xyz"].shape, (gaze_t.shape[0], 3))
        self.assertEqual(spliced["gaze_valid"].shape, (gaze_t.shape[0],))
        self.assertEqual(spliced["imu_acc"].shape, (imu_t.shape[0], 3))
        self.assertEqual(spliced["imu_gyro"].shape, (imu_t.shape[0], 3))

        for key in ("eeg_500hz", "aud_16khz", "gaze_t", "gaze_xyz", "imu_t", "imu_acc", "imu_gyro"):
            self.assertTrue(np.all(np.isfinite(spliced[key])), f"{key} contains non-finite values")

        n_sw = int(round(15.0 * 16000))
        n_cf = int(round(0.050 * 16000))
        aud = spliced["aud_16khz"]
        self.assertTrue(np.allclose(aud[:, :n_sw], 1.0))
        self.assertTrue(np.allclose(aud[:, n_sw + n_cf :], -1.0))

        cf_slice = aud[0, n_sw : n_sw + n_cf]
        self.assertAlmostEqual(float(cf_slice[0]), 1.0, places=4)
        self.assertAlmostEqual(float(cf_slice[n_cf // 2]), 0.0, delta=0.02)
        self.assertAlmostEqual(float(cf_slice[-1]), -1.0, places=4)
        self.assertTrue(np.all(np.diff(cf_slice) <= 1e-12), "crossfade must transition monotonically")

    def test_build_spliced_switch_trial_validates_bounds(self) -> None:
        trial = make_synthetic_switch_trial(duration_sec=30.0, t_switch_sec=15.0, seed=1)
        with self.assertRaises(ValueError):
            build_spliced_switch_trial(trial, trial, t_switch_sec=0.0)
        with self.assertRaises(ValueError):
            build_spliced_switch_trial(trial, trial, t_switch_sec=30.0)
        with self.assertRaises(ValueError):
            build_spliced_switch_trial(trial, trial, t_switch_sec=15.0, crossfade_ms=-1.0)

    def test_make_synthetic_switch_trial_reproducibility_and_azimuth_shift(self) -> None:
        t1 = make_synthetic_switch_trial(duration_sec=30.0, t_switch_sec=15.0, seed=42)
        t2 = make_synthetic_switch_trial(duration_sec=30.0, t_switch_sec=15.0, seed=42)
        t3 = make_synthetic_switch_trial(duration_sec=30.0, t_switch_sec=15.0, seed=99)

        for key in ("eeg_500hz", "aud_16khz", "gaze_t", "gaze_xyz", "gaze_valid", "imu_t", "imu_acc", "imu_gyro"):
            self.assertTrue(np.array_equal(t1[key], t2[key]), f"Mismatch for deterministic key {key}")

        self.assertFalse(np.array_equal(t1["eeg_500hz"], t3["eeg_500hz"]))
        self.assertEqual(t1["target_idx"], 0)
        self.assertEqual(t1["post_switch_target_idx"], 1)
        self.assertEqual(t1["switch_t_ms"], 15000.0)
        self.assertEqual(t1["azimuths_deg"], [-45.0, 45.0])

        gaze_t = t1["gaze_t"]
        gaze_xyz = t1["gaze_xyz"]
        az_deg = np.degrees(np.arctan2(gaze_xyz[:, 0], gaze_xyz[:, 2]))

        pre_az = float(np.mean(az_deg[gaze_t < 15.0]))
        post_az = float(np.mean(az_deg[gaze_t >= 16.0]))
        self.assertAlmostEqual(pre_az, -45.0, delta=1.5)
        self.assertAlmostEqual(post_az, 45.0, delta=1.5)

        imu_t = t1["imu_t"]
        gyro_y = t1["imu_gyro"][:, 1]
        self.assertTrue(np.allclose(gyro_y[imu_t < 15.0], 0.0))
        turn_mask = (imu_t >= 15.0) & (imu_t <= 15.6)
        self.assertTrue(np.any(gyro_y[turn_mask] > 0.0))
        integrated_yaw_deg = math.degrees(float(np.sum(gyro_y[turn_mask]) * (1.0 / 64.0)))
        self.assertAlmostEqual(integrated_yaw_deg, 90.0, delta=5.0)

    def test_compute_switch_metrics_controlled_hops_and_sisdr(self) -> None:
        sr = 16000
        t_switch_ms = 2000.0
        n_total = 4 * sr
        t_vec = np.arange(n_total, dtype=np.float64) / sr
        tgt0 = np.sin(2.0 * math.pi * 210.0 * t_vec)
        tgt1 = np.sin(2.0 * math.pi * 330.0 * t_vec)

        sw_idx = int(round((t_switch_ms / 1000.0) * sr))
        raw = np.empty(n_total, dtype=np.float64)
        enh = np.empty(n_total, dtype=np.float64)
        raw[:sw_idx] = tgt0[:sw_idx] + 0.5 * tgt1[:sw_idx]
        enh[:sw_idx] = tgt0[:sw_idx] + 0.05 * tgt1[:sw_idx]
        raw[sw_idx:] = tgt1[sw_idx:] + 0.5 * tgt0[sw_idx:]
        enh[sw_idx:] = tgt1[sw_idx:] + 0.05 * tgt0[sw_idx:]

        # Pre-switch: 4/5 correct ("sep_0") -> 0.80
        # Post-switch:
        #   2000 ms: isolated "sep_1" (gain -2.0) -> followed by "sep_0" at 2250 ms (resets streak)
        #   2500 ms: "sep_1" (gain 0.5) -> first of 2 consecutive -> detect latency = 500.0 ms
        #   2750 ms: "sep_1" (gain 1.2) -> first >= 1.0 dB -> reboost latency = 750.0 ms
        #   3000 ms: "sep_1" (gain 2.5)
        #   Post-switch: 4/5 correct ("sep_1") -> 0.80
        hop_events = [
            {"t_ms": 1750.0, "chosen_speaker": "sep_1", "gains_db": {"sep_1": -6.0}},
            {"t_ms": 500.0, "chosen_speaker": "sep_0", "gains_db": {"sep_1": -6.0}},
            {"t_ms": 750.0, "chosen_speaker": "sep_0", "gains_db": {"sep_1": -6.0}},
            {"t_ms": 1000.0, "chosen_speaker": "sep_0", "gains_db": {"sep_1": -6.0}},
            {"t_ms": 1250.0, "chosen_speaker": "sep_0", "gains_db": {"sep_1": -6.0}},
            {"t_ms": 2000.0, "chosen_speaker": "sep_1", "gains_db": {"sep_1": -2.0}},
            {"t_ms": 2250.0, "chosen_speaker": "sep_0", "gains_db": {"sep_1": -1.0}},
            {"t_ms": 2500.0, "chosen_speaker": "sep_1", "gains_db": {"sep_1": 0.5}},
            {"t_ms": 2750.0, "chosen_speaker": "sep_1", "gains_db": {"sep_1": 1.2}},
            {"t_ms": 3000.0, "chosen_speaker": "sep_1", "gains_db": {"sep_1": 2.5}},
        ]

        metrics = compute_switch_metrics(
            hop_events=hop_events,
            raw_audio=raw,
            enh_audio=enh,
            tgt0_audio=tgt0,
            tgt1_audio=tgt1,
            t_switch_ms=t_switch_ms,
            sr_hz=sr,
        )

        self.assertAlmostEqual(metrics["pre_switch_hop_acc"], 0.8, places=6)
        self.assertAlmostEqual(metrics["post_switch_hop_acc"], 0.8, places=6)
        self.assertAlmostEqual(metrics["switch_detect_latency_ms"], 500.0, places=6)
        self.assertAlmostEqual(metrics["switch_reboost_latency_ms"], 750.0, places=6)

        expected_pre_gain = compute_si_sdr_db(enh[:sw_idx], tgt0[:sw_idx]) - compute_si_sdr_db(
            raw[:sw_idx], tgt0[:sw_idx]
        )
        expected_post_gain = compute_si_sdr_db(enh[sw_idx:], tgt1[sw_idx:]) - compute_si_sdr_db(
            raw[sw_idx:], tgt1[sw_idx:]
        )
        self.assertGreater(metrics["pre_switch_si_sdr_gain_db"], 10.0)
        self.assertGreater(metrics["post_switch_si_sdr_gain_db"], 10.0)
        self.assertAlmostEqual(metrics["pre_switch_si_sdr_gain_db"], expected_pre_gain, places=6)
        self.assertAlmostEqual(metrics["post_switch_si_sdr_gain_db"], expected_post_gain, places=6)

    def test_compute_switch_metrics_handles_inverted_sep_permutation(self) -> None:
        sr = 16000
        n = 4 * sr
        sw_idx = 2 * sr
        t = np.arange(n, dtype=np.float64) / sr
        tgt0 = np.sin(2.0 * np.pi * 210.0 * t)
        tgt1 = np.sin(2.0 * np.pi * 340.0 * t)
        # Separator puts tgt0 into sep_1 pre-switch and tgt1 into sep_0 post-switch.
        sep_streams = np.stack(
            [
                np.concatenate([tgt1[:sw_idx], tgt1[sw_idx:]]),
                np.concatenate([tgt0[:sw_idx], tgt0[sw_idx:]]),
            ],
            axis=0,
        )
        pre_spk, post_spk = infer_pre_post_target_speakers(
            sep_streams=sep_streams,
            tgt0_audio=tgt0,
            tgt1_audio=tgt1,
            t_switch_ms=2000.0,
            sr_hz=sr,
        )
        self.assertEqual((pre_spk, post_spk), ("sep_1", "sep_0"))

        hops = [
            {"t_ms": 1500.0, "chosen_speaker": "sep_1", "gains_db": {"sep_0": -10.0, "sep_1": 4.0}},
            {"t_ms": 1750.0, "chosen_speaker": "sep_1", "gains_db": {"sep_0": -10.0, "sep_1": 4.0}},
            {"t_ms": 2250.0, "chosen_speaker": "sep_0", "gains_db": {"sep_0": 0.5, "sep_1": -2.0}},
            {"t_ms": 2500.0, "chosen_speaker": "sep_0", "gains_db": {"sep_0": 3.0, "sep_1": -8.0}},
        ]
        metrics = compute_switch_metrics(
            hop_events=hops,
            raw_audio=tgt0 + tgt1,
            enh_audio=tgt0 + tgt1,
            tgt0_audio=tgt0,
            tgt1_audio=tgt1,
            t_switch_ms=2000.0,
            sr_hz=sr,
            pre_target_speaker=pre_spk,
            post_target_speaker=post_spk,
        )
        self.assertAlmostEqual(metrics["pre_switch_hop_acc"], 1.0, places=6)
        self.assertAlmostEqual(metrics["post_switch_hop_acc"], 1.0, places=6)
        self.assertAlmostEqual(metrics["switch_detect_latency_ms"], 250.0, places=6)
        self.assertAlmostEqual(metrics["switch_reboost_latency_ms"], 500.0, places=6)

    def test_lag_aligned_infer_and_sisdr_with_separator_delay(self) -> None:
        sr = 16000
        n = 4 * sr
        sw_idx = 2 * sr
        delay = 4800  # 300 ms causal separator delay
        rng = np.random.default_rng(7)
        tgt0 = rng.standard_normal(n)
        tgt1 = rng.standard_normal(n)
        # Delayed separated streams with inverted permutation: sep_0=tgt1, sep_1=tgt0
        sep0 = np.concatenate([np.zeros(delay), tgt1[:-delay]])
        sep1 = np.concatenate([np.zeros(delay), tgt0[:-delay]])
        sep_streams = np.stack([sep0, sep1], axis=0)

        pre_spk, post_spk = infer_pre_post_target_speakers(
            sep_streams=sep_streams,
            tgt0_audio=tgt0,
            tgt1_audio=tgt1,
            t_switch_ms=2000.0,
            sr_hz=sr,
        )
        self.assertEqual((pre_spk, post_spk), ("sep_1", "sep_0"))

        enh = np.concatenate([sep1[:sw_idx], sep0[sw_idx:]])
        metrics = compute_switch_metrics(
            hop_events=[
                {"t_ms": 1500.0, "chosen_speaker": "sep_1", "gains_db": {"sep_0": -10.0, "sep_1": 4.0}},
                {"t_ms": 2250.0, "chosen_speaker": "sep_0", "gains_db": {"sep_0": 4.0, "sep_1": -10.0}},
                {"t_ms": 2500.0, "chosen_speaker": "sep_0", "gains_db": {"sep_0": 4.0, "sep_1": -10.0}},
            ],
            raw_audio=tgt0 + tgt1,
            enh_audio=enh,
            tgt0_audio=tgt0,
            tgt1_audio=tgt1,
            t_switch_ms=2000.0,
            sr_hz=sr,
            pre_target_speaker=pre_spk,
            post_target_speaker=post_spk,
        )
        self.assertGreater(metrics["pre_switch_si_sdr_gain_db"], 10.0)
        self.assertGreater(metrics["post_switch_si_sdr_gain_db"], 10.0)

    def test_fast_horizon_switch_reset_triggers_on_confirmed_flip(self) -> None:
        import torch
        from src.deployment.audio_source_manager import SourceDetection
        from src.deployment.raw_realtime_pipeline import RawDynamicAADPipeline
        from src.deployment.stage3_6_streaming_runtime import DynamicAADRuntimeConfig, DynamicAADStreamingRuntime
        from src.models.dynamic_candidate_aad import DynamicCandidateAADNet
        from src.models.ref_c_aad import RefCAADModel

        class _GazeAlignSelector(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.rel_dim = 14
                self.rel_tcn = None
                self.imu_rel_tcn = None

            def get_temperature(self) -> float:
                return 1.0

            def forward(self, *, rel_feats, cand_mask=None, **_kwargs):
                logits = 4.0 * rel_feats[..., 0]
                if cand_mask is not None:
                    logits = logits.masked_fill(~cand_mask, -1e4)
                probs = torch.softmax(logits, dim=-1)
                z = torch.zeros_like(probs)
                return {"logits": logits, "probs": probs, "alpha_gaze": z, "alpha_imu": z}

        ref = RefCAADModel(n_eeg_ch=6, n_segments=1, audio_n_bands=8, direction="centred").eval()
        sel = _GazeAlignSelector().eval()
        rt = DynamicAADStreamingRuntime(sel, cfg=DynamicAADRuntimeConfig(k_max=2, hop_sec=0.5), device="cpu")
        pipe = RawDynamicAADPipeline(
            ref_model=ref,
            runtime=rt,
            window_samples_64hz=640,
            fast_lock_min_sec=1.5,
            n_audio_streams=2,
            enable_switch_reset=True,
            switch_margin_thresh=0.85,
            switch_confirm_hops=2,
        )
        pipe.reset("switch_reset_test")

        dets = [
            SourceDetection(direction=np.array([-0.707, 0.0, 0.707]), confidence=0.9, stream_id="sep_0", source_id="sep_0"),
            SourceDetection(direction=np.array([0.707, 0.0, 0.707]), confidence=0.9, stream_id="sep_1", source_id="sep_1"),
        ]
        rng = np.random.default_rng(123)
        reset_times: list[float] = []
        # 12s trial: [0, 6s) gaze left (sep_0), [6s, 12s) gaze right (sep_1)
        for hop in range(24):
            t0 = hop * 0.5
            t1 = (hop + 1) * 0.5
            pipe.push_eeg_chunk(rng.standard_normal((250, 6)).astype(np.float32) * 0.1)
            pipe.push_audio_chunk(rng.standard_normal((2, 8000)).astype(np.float32) * 0.05)
            g_t = np.linspace(t0 + 0.01, t1, 25)
            g_dir = np.tile(np.array([-0.707, 0.0, 0.707] if t0 < 6.0 else [0.707, 0.0, 0.707], dtype=np.float32), (25, 1))
            pipe.push_gaze_samples(g_t, g_dir, np.ones(25, dtype=bool))
            i_t = np.linspace(t0 + 0.008, t1, 32)
            pipe.push_imu_samples(
                i_t,
                np.tile(np.array([0.0, 9.81, 0.0], dtype=np.float32), (32, 1)),
                np.zeros((32, 3), dtype=np.float32),
                covered_until_rel_sec=t1,
            )
            res = pipe.step_if_ready(t_ms=t1 * 1000.0, detections=dets, has_doa=True)
            if res.get("switch_reset"):
                reset_times.append(t1)

        self.assertGreaterEqual(len(reset_times), 1)
        self.assertGreaterEqual(reset_times[0], 6.5)
        self.assertLessEqual(reset_times[0], 8.5)


class TestRealtimeSwitchBenchmarkScript(unittest.TestCase):
    def test_synthetic_smoke_e2e_cli(self) -> None:
        script_path = REPO_ROOT / "scripts" / "93_realtime_switch_benchmark.py"
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "switch_smoke_out"
            proc = subprocess.run(
                [
                    sys.executable,
                    str(script_path),
                    "--synthetic-smoke",
                    "--out-dir",
                    str(out_dir),
                ],
                cwd=str(REPO_ROOT),
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(
                proc.returncode,
                0,
                msg=f"Script 93 failed (rc={proc.returncode}):\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}",
            )

            summary_path = out_dir / "realtime_switch_benchmark_summary.json"
            self.assertTrue(summary_path.exists(), "Expected summary JSON file was not written")

            rep = json.loads(summary_path.read_text(encoding="utf-8"))
            self.assertEqual(rep["mode"], "synthetic_smoke")
            for top_key in ("mode", "t_switch_sec", "baseline", "v2", "baseline_rows", "v2_rows", "elapsed_sec"):
                self.assertIn(top_key, rep)

            expected_arm_keys = {
                "n_trials",
                "n_switch_detected",
                "n_switch_reboosted",
                "pre_switch_hop_acc",
                "post_switch_hop_acc",
                "switch_detect_latency_ms",
                "switch_reboost_latency_ms",
                "pre_switch_si_sdr_gain_db",
                "post_switch_si_sdr_gain_db",
                "aad_p50_ms",
                "aad_p99_ms",
                "sep_p50_ms",
            }
            for arm in ("baseline", "v2", "bocpd"):
                self.assertEqual(rep[arm]["n_trials"], 1)
                self.assertTrue(expected_arm_keys.issubset(rep[arm].keys()))
                self.assertEqual(len(rep[f"{arm}_rows"]), 1)

    def test_synthetic_smoke_all_four_arms_with_gru_ckpt(self) -> None:
        import torch
        from src.models.causal_switch_gru import CausalSwitchGRUHead

        script_path = REPO_ROOT / "scripts" / "93_realtime_switch_benchmark.py"
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            gru_dir = tmp_dir / "gru_ckpts"
            gru_dir.mkdir(parents=True, exist_ok=True)
            torch.save(CausalSwitchGRUHead().state_dict(), gru_dir / "gru_sw_s42_fold0.pt")

            out_dir = tmp_dir / "switch_smoke_all_arms"
            proc = subprocess.run(
                [
                    sys.executable,
                    str(script_path),
                    "--synthetic-smoke",
                    "--arms",
                    "baseline,v2,bocpd,gru",
                    "--gru-ckpt-dir",
                    str(gru_dir),
                    "--out-dir",
                    str(out_dir),
                ],
                cwd=str(REPO_ROOT),
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(
                proc.returncode,
                0,
                msg=f"Script 93 failed (rc={proc.returncode}):\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}",
            )
            rep = json.loads((out_dir / "realtime_switch_benchmark_summary.json").read_text(encoding="utf-8"))
            self.assertEqual(rep["arms"], ["baseline", "v2", "bocpd", "gru"])
            for arm in ("baseline", "v2", "bocpd", "gru"):
                self.assertEqual(rep[arm]["n_trials"], 1)
                self.assertEqual(len(rep[f"{arm}_rows"]), 1)

    def test_s71_switch_gru_adapter_reset_and_bocpd(self) -> None:
        import importlib
        import torch
        from src.deployment.neural_separator import CausalNeuralSeparatorConfig, CausalOverlapNeuralSeparator
        from src.models.causal_switch_gru import CausalSwitchGRUHead
        from src.models.dynamic_candidate_aad import DynamicCandidateAADNet
        from src.models.ref_c_aad import RefCAADModel

        s71 = importlib.import_module("scripts.71_realtime_neural_aad_e2e")
        td = make_synthetic_switch_trial(duration_sec=6.0, t_switch_sec=3.0, seed=7)
        ref = RefCAADModel(n_eeg_ch=6, n_segments=1, audio_n_bands=8, direction="centred").eval()
        sel = DynamicCandidateAADNet(rel_dim=14, use_imu_encoder=True).eval()
        gru = CausalSwitchGRUHead().eval()
        sep_cfg = CausalNeuralSeparatorConfig(n_sources=2, input_sr_hz=16000, model_sr_hz=16000, context_sec=0.5, step_sec=0.25)

        with tempfile.TemporaryDirectory() as tmp:
            res_bocpd = s71.run_realtime_neural_aad_e2e(
                ref_model=ref,
                selector=sel,
                separator=CausalOverlapNeuralSeparator(lambda x: np.stack([x * 0.7, x * 0.3], axis=0), sep_cfg),
                trial_data=td,
                out_dir=Path(tmp) / "bocpd",
                n_sources=2,
                azimuths_deg=td["azimuths_deg"],
                device="cpu",
                save_wav=False,
                window_sec=10.0,
                fast_lock_min_sec=1.5,
                filter_mode="bocpd",
            )
            self.assertGreater(res_bocpd["n_active_hops"], 0)

            res_gru = s71.run_realtime_neural_aad_e2e(
                ref_model=ref,
                selector=sel,
                separator=CausalOverlapNeuralSeparator(lambda x: np.stack([x * 0.7, x * 0.3], axis=0), sep_cfg),
                trial_data=td,
                out_dir=Path(tmp) / "gru",
                n_sources=2,
                azimuths_deg=td["azimuths_deg"],
                device="cpu",
                save_wav=False,
                window_sec=10.0,
                fast_lock_min_sec=1.5,
                filter_mode="hmm",
                switch_gru=gru,
            )
            self.assertGreater(res_gru["n_active_hops"], 0)

            adapter = s71._SwitchGRUSelectorAdapter(selector=sel, switch_gru=gru, k_max=4)
            x_out = adapter(
                ea_logits=torch.zeros((1, 4)),
                ea_logits_mh=torch.zeros((1, 4, 3)),
                cand_mask=torch.tensor([[True, True, False, False]]),
            )
            self.assertIn("switch_prob", x_out)
            self.assertIsNotNone(adapter._h_prev)
            adapter.reset()
            self.assertIsNone(adapter._h_prev)
            self.assertEqual(len(adapter._gaze_hist), 0)


if __name__ == "__main__":
    unittest.main()
