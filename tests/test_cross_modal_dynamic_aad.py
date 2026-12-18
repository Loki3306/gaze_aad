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


if __name__ == "__main__":
    unittest.main()
