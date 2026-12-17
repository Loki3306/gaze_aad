"""Tests for MultiLagOnsetAADNet and Scripts 88."""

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

from src.models.multilag_onset_aad import MultiLagOnsetAADNet, compute_causal_onset_audio


class TestMultiLagOnsetAAD(unittest.TestCase):
    def test_strict_causality_and_zero_eeg_neutrality(self) -> None:
        torch.manual_seed(0)
        aud = torch.randn(2, 4, 8, 640)
        onset1 = compute_causal_onset_audio(aud)
        self.assertEqual(onset1.shape, (2, 4, 16, 640))

        # Mutate future audio t >= 300 -> onset features at t < 300 MUST be identical
        aud_mut = aud.clone()
        aud_mut[:, :, :, 300:] += 50.0
        onset2 = compute_causal_onset_audio(aud_mut)
        torch.testing.assert_close(onset1[:, :, :, :300], onset2[:, :, :, :300], atol=1e-6, rtol=1e-6)

        # Zero-EEG exact neutrality
        model = MultiLagOnsetAADNet().eval()
        zero_eeg = torch.zeros(2, 640, 6)
        logits = model(zero_eeg, aud)
        self.assertEqual(logits.shape, (2, 4))
        torch.testing.assert_close(logits, torch.zeros(2, 4), atol=1e-6, rtol=1e-6)

    def test_script88_smoke(self) -> None:
        spec = importlib.util.spec_from_file_location("s88", REPO_ROOT / "scripts" / "88_multilag_onset_aad.py")
        assert spec is not None and spec.loader is not None
        s88 = importlib.util.module_from_spec(spec)
        sys.modules["s88"] = s88
        spec.loader.exec_module(s88)

        rng = np.random.default_rng(7)
        n = 40
        eeg = rng.normal(size=(n, 640, 6)).astype(np.float32)
        aud = rng.normal(size=(n, 4, 640, 8)).astype(np.float32)
        y = rng.integers(0, 4, size=n, dtype=np.int64)
        subjects = np.repeat(np.array([1, 2, 3, 4]), 10)
        trial_ids = np.tile(np.repeat(np.arange(2), 5), 4)
        f0 = {
            "fold": 0,
            "train_gidx": np.arange(0, 20).tolist(),
            "inner_val_gidx": np.arange(20, 30).tolist(),
            "outer_test_gidx": np.arange(30, 40).tolist(),
        }
        with tempfile.TemporaryDirectory() as tmp:
            b2 = Path(tmp) / "b2.npz"
            mf = Path(tmp) / "manifest.json"
            out_dir = Path(tmp) / "out"
            np.savez(b2, eeg=eeg, audio=aud, y_all=y, subjects=subjects, trial_ids=trial_ids)
            mf.write_text(json.dumps({"folds": [f0]}), encoding="utf-8")
            rc = s88.main(["--b2-npz", str(b2), "--manifest", str(mf), "--out-dir", str(out_dir), "--smoke"])
            self.assertEqual(rc, 0)
            summary = json.loads((out_dir / "multilag_onset_summary.json").read_text(encoding="utf-8"))
            self.assertIn("loto", summary)


if __name__ == "__main__":
    unittest.main()
