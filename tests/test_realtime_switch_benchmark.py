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
            for arm in ("baseline", "v2"):
                self.assertEqual(rep[arm]["n_trials"], 1)
                self.assertTrue(expected_arm_keys.issubset(rep[arm].keys()))
                self.assertEqual(len(rep[f"{arm}_rows"]), 1)


if __name__ == "__main__":
    unittest.main()
