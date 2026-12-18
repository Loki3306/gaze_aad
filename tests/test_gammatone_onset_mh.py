"""Tests for Multi-Horizon GammatoneOnsetAADNet and Script 90."""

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

from src.models.gammatone_onset_aad import GammatoneOnsetAADNet


class TestGammatoneOnsetMH(unittest.TestCase):
    def test_multihorizon_neutrality_and_candidate_coupling_compat(self) -> None:
        torch.manual_seed(0)
        model = GammatoneOnsetAADNet().eval()
        for t_h in (128, 320, 640):
            eeg = torch.randn(2, t_h, 6)
            aud = torch.randn(2, 4, 8, t_h)
            lg = model(eeg, aud)
            self.assertEqual(lg.shape, (2, 4))

            z_lg = model(torch.zeros_like(eeg), aud)
            torch.testing.assert_close(z_lg, torch.zeros(2, 4), atol=1e-6, rtol=1e-6)

            cands_bktm = [aud[:, k].permute(0, 2, 1).contiguous() for k in range(4)]
            lg2 = model.forward_candidate_coupling(eeg, cands_bktm)
            torch.testing.assert_close(lg, lg2, atol=1e-6, rtol=1e-6)

    def test_script90_smoke_end_to_end(self) -> None:
        spec = importlib.util.spec_from_file_location(
            "s90", REPO_ROOT / "scripts" / "90_multihorizon_gammatone_onset_aad.py"
        )
        assert spec is not None and spec.loader is not None
        s90 = importlib.util.module_from_spec(spec)
        sys.modules["s90"] = s90
        spec.loader.exec_module(s90)

        rng = np.random.default_rng(7)
        n = 48
        eeg = rng.normal(size=(n, 640, 6)).astype(np.float32)
        aud = rng.normal(size=(n, 4, 640, 8)).astype(np.float32)
        imu_s = (rng.normal(size=(n, 640, 8)) * 0.1).astype(np.float32)
        imu_f = (rng.normal(size=(n, 640, 10)) * 0.05).astype(np.float32)
        has_imu = np.ones(n, dtype=bool)
        seq_c = rng.normal(size=(n, 640, 16)).astype(np.float32)
        y = rng.integers(0, 4, size=n, dtype=np.int64)
        subjects = np.repeat(np.array([1, 2, 3, 4]), 12)
        trial_ids = np.tile(np.repeat(np.arange(3), 4), 4)
        f0 = {
            "fold": 0,
            "train_gidx": np.where(np.isin(trial_ids, [0, 1]))[0].tolist(),
            "inner_val_gidx": np.where(trial_ids == 2)[0][:8].tolist(),
            "outer_test_gidx": np.where(trial_ids == 2)[0][8:].tolist(),
        }
        with tempfile.TemporaryDirectory() as tmp:
            b2 = Path(tmp) / "b2.npz"
            oof = Path(tmp) / "oof.npz"
            imu = Path(tmp) / "imu.npz"
            gaze = Path(tmp) / "gaze.npz"
            mf = Path(tmp) / "manifest.json"
            out_dir = Path(tmp) / "out"
            np.savez(b2, eeg=eeg, audio=aud)
            np.savez(oof, y_all=y, subjects=subjects, trial_ids=trial_ids)
            np.savez(imu, slow=imu_s, fast=imu_f, has_imu=has_imu)
            np.savez(gaze, seq_causal=seq_c)
            mf.write_text(json.dumps({"folds": [f0]}), encoding="utf-8")

            rc = s90.main(
                [
                    "--b2-npz", str(b2),
                    "--oof-npz", str(oof),
                    "--manifest", str(mf),
                    "--imu-npz", str(imu),
                    "--gaze-npz", str(gaze),
                    "--out-dir", str(out_dir),
                    "--smoke",
                ]
            )
            self.assertEqual(rc, 0)
            summary = json.loads((out_dir / "multihorizon_summary.json").read_text(encoding="utf-8"))
            self.assertIn("128_samples", summary["eeg_only_gammatone_onset"])
            self.assertIn("128_samples", summary["multimodal_eeg_gaze_imu"])


if __name__ == "__main__":
    unittest.main()
