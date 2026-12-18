"""Tests for CrossModalDynamicAADNet and Script 91."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.models.cross_modal_dynamic_aad import CrossModalDynamicAADNet


class TestCrossModalDynamicAAD(unittest.TestCase):
    def test_permutation_equivariance_and_script91_smoke(self) -> None:
        torch.manual_seed(0)
        m = CrossModalDynamicAADNet().eval()
        ea = torch.randn(2, 4)
        rf = torch.randn(2, 4, 14)
        rf[:, :, 11:14] = 0.8
        rs = torch.randn(2, 4, 11, 32)
        imrs = torch.randn(2, 4, 8, 32)
        ims = torch.randn(2, 128, 8)
        imf = torch.randn(2, 128, 10) * 0.1
        hi = torch.ones(2, dtype=torch.bool)

        o1 = m(ea_logits=ea, rel_feats=rf, rel_seq=rs, imu_rel_seq=imrs, imu_slow=ims, imu_fast=imf, has_imu=hi)["logits"]
        perm = torch.tensor([2, 0, 3, 1], dtype=torch.long)
        o2 = m(ea_logits=ea[:, perm], rel_feats=rf[:, perm], rel_seq=rs[:, perm], imu_rel_seq=imrs[:, perm], imu_slow=ims, imu_fast=imf, has_imu=hi)["logits"]
        torch.testing.assert_close(o2, o1[:, perm], atol=1e-5, rtol=1e-5)

        spec = importlib.util.spec_from_file_location("s91", REPO_ROOT / "scripts" / "91_crossmodal_multimodal_upgrade.py")
        assert spec is not None and spec.loader is not None
        s91 = importlib.util.module_from_spec(spec)
        sys.modules["s91"] = s91
        spec.loader.exec_module(s91)

        rng = np.random.default_rng(7)
        n = 48
        y = rng.integers(0, 4, size=n, dtype=np.int64)
        subjects = np.repeat(np.array([1, 2, 3, 4]), 12)
        trial_ids = np.tile(np.repeat(np.arange(3), 4), 4)
        f0 = {"fold": 0, "train_gidx": np.where(np.isin(trial_ids, [0, 1]))[0].tolist(), "inner_val_gidx": np.where(trial_ids == 2)[0][:8].tolist(), "outer_test_gidx": np.where(trial_ids == 2)[0][8:].tolist()}
        with tempfile.TemporaryDirectory() as tmp:
            mh = Path(tmp) / "mh.npz"
            oof = Path(tmp) / "oof.npz"
            imu = Path(tmp) / "imu.npz"
            gaze = Path(tmp) / "gaze.npz"
            mf = Path(tmp) / "manifest.json"
            out = Path(tmp) / "out"
            np.savez(mh, ea_128=rng.normal(size=(n, 4)).astype(np.float32), ea_320=rng.normal(size=(n, 4)).astype(np.float32), ea_640=rng.normal(size=(n, 4)).astype(np.float32))
            np.savez(oof, y_all=y, subjects=subjects, trial_ids=trial_ids)
            np.savez(imu, slow=(rng.normal(size=(n, 640, 8)) * 0.1).astype(np.float32), fast=(rng.normal(size=(n, 640, 10)) * 0.05).astype(np.float32), has_imu=np.ones(n, dtype=bool))
            np.savez(gaze, seq_causal=rng.normal(size=(n, 640, 16)).astype(np.float32))
            mf.write_text(json.dumps({"folds": [f0]}), encoding="utf-8")
            rc = s91.main(["--mh-oof", str(mh), "--oof-npz", str(oof), "--manifest", str(mf), "--imu-npz", str(imu), "--gaze-npz", str(gaze), "--out-dir", str(out), "--smoke"])
            self.assertEqual(rc, 0)
            self.assertTrue((out / "checkpoints" / "crossmodal_mh_s42_fold0.pt").is_file())
            summary = json.loads((out / "crossmodal_summary.json").read_text(encoding="utf-8"))
            self.assertTrue(summary["switch_aware"])
            self.assertIn("switch_2s_post", summary["metrics"])

    def test_onepass_multihorizon_and_switch_head_streaming_integration(self) -> None:
        from src.deployment.audio_source_manager import SourceDetection
        from src.deployment.raw_realtime_pipeline import RawDynamicAADPipeline
        from src.deployment.stage3_6_streaming_runtime import DynamicAADRuntimeConfig, DynamicAADStreamingRuntime
        from src.models.gammatone_onset_aad import GammatoneOnsetAADNet

        torch.manual_seed(11)
        go = GammatoneOnsetAADNet().eval()
        eeg = torch.randn(2, 640, 6)
        aud = [torch.randn(2, 640, 8) for _ in range(4)]

        s_ref = go.forward_candidate_coupling(eeg, aud)
        s_full, s_mh = go.forward_multihorizon_coupling(eeg, aud)
        torch.testing.assert_close(s_full, s_ref, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(s_mh[:, :, 2], s_ref, atol=1e-5, rtol=1e-5)

        # Exact EEG == 0 neutrality across all 3 horizons
        z_full, z_mh = go.forward_multihorizon_coupling(torch.zeros_like(eeg), aud)
        self.assertLess(float(z_full.abs().max().item()), 1e-6)
        self.assertLess(float(z_mh.abs().max().item()), 1e-6)

        # Switch-head candidate permutation equivariance & invariance (with cand_mask K=2)
        cm = CrossModalDynamicAADNet(use_switch_head=True).eval()
        # Give non-zero weights to switch heads so we actively test equivariance
        for p in cm.switch_det_mlp.parameters():
            torch.nn.init.normal_(p, std=0.1)
        for p in cm.fast_cand_mlp.parameters():
            torch.nn.init.normal_(p, std=0.1)

        ea = torch.randn(2, 4)
        ea_mh = torch.randn(2, 4, 3)
        rf = torch.randn(2, 4, 14)
        rf_fast = torch.randn(2, 4, 14)
        rf[:, :, 11:14] = 0.85
        rf_fast[:, :, 11:14] = 0.90
        rs = torch.randn(2, 4, 11, 160)
        imrs = torch.randn(2, 4, 8, 160)
        ims = torch.randn(2, 640, 8)
        imf = torch.randn(2, 640, 10) * 0.1
        hi = torch.ones(2, dtype=torch.bool)
        mask = torch.tensor([[True, True, False, False], [False, True, False, True]])

        r1 = cm(
            ea_logits=ea, ea_logits_mh=ea_mh, rel_feats=rf, rel_feats_fast=rf_fast,
            rel_seq=rs, imu_rel_seq=imrs, imu_slow=ims, imu_fast=imf, has_imu=hi, cand_mask=mask,
        )
        perm = torch.tensor([2, 0, 3, 1], dtype=torch.long)
        r2 = cm(
            ea_logits=ea[:, perm], ea_logits_mh=ea_mh[:, perm], rel_feats=rf[:, perm], rel_feats_fast=rf_fast[:, perm],
            rel_seq=rs[:, perm], imu_rel_seq=imrs[:, perm], imu_slow=ims, imu_fast=imf, has_imu=hi, cand_mask=mask[:, perm],
        )
        torch.testing.assert_close(r2["logits"], r1["logits"][:, perm], atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(r2["switch_prob"], r1["switch_prob"], atol=1e-5, rtol=1e-5)

        # Full streaming pipeline integration (enable_switch_reset defaults to False)
        rt = DynamicAADStreamingRuntime(cm, cfg=DynamicAADRuntimeConfig(k_max=2, hop_sec=0.5), device="cpu")
        pipe = RawDynamicAADPipeline(
            ref_model=go,
            runtime=rt,
            window_samples_64hz=640,
            fast_lock_min_sec=1.5,
            n_audio_streams=2,
        )
        self.assertFalse(pipe.enable_switch_reset)
        pipe.reset("cm_sw_stream")
        dets = [
            SourceDetection(direction=np.array([-0.707, 0.0, 0.707]), confidence=0.9, stream_id="sep_0", source_id="sep_0"),
            SourceDetection(direction=np.array([0.707, 0.0, 0.707]), confidence=0.9, stream_id="sep_1", source_id="sep_1"),
        ]
        rng = np.random.default_rng(5)
        last_res = {}
        for hop in range(6):
            t0, t1 = hop * 0.5, (hop + 1) * 0.5
            pipe.push_eeg_chunk(rng.standard_normal((250, 6)).astype(np.float32) * 0.1)
            pipe.push_audio_chunk(rng.standard_normal((2, 8000)).astype(np.float32) * 0.05)
            pipe.push_gaze_samples(np.linspace(t0 + 0.01, t1, 25), np.tile(np.array([0.707, 0.0, 0.707], dtype=np.float32), (25, 1)), np.ones(25, dtype=bool))
            pipe.push_imu_samples(
                np.linspace(t0 + 0.01, t1, 32),
                np.tile(np.array([0.0, 9.81, 0.0], dtype=np.float32), (32, 1)),
                np.zeros((32, 3), dtype=np.float32),
                covered_until_rel_sec=t1,
            )
            last_res = pipe.step_if_ready(t_ms=t1 * 1000.0, detections=dets, has_doa=True)
        self.assertTrue(last_res.get("warmed_up", False))


if __name__ == "__main__":
    unittest.main()
