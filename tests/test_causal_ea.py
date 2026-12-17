"""Tests for src/preprocessing/causal_ea.py and scripts/87_causal_ea_ablation.py."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.preprocessing.causal_ea import causal_euclidean_align_windows


class TestCausalEA(unittest.TestCase):
    def test_strict_causality_and_whitening(self) -> None:
        rng = np.random.default_rng(7)
        # Correlated 6-ch EEG for 2 subjects, 4 trials each
        n = 8
        t = 640
        mix = rng.normal(size=(6, 6))
        raw = rng.normal(size=(n, 6, t)).astype(np.float32)
        eeg = np.einsum("ij,njt->nit", mix, raw).astype(np.float32)
        subjects = np.array([1, 1, 1, 1, 2, 2, 2, 2])
        trial_ids = np.array([10, 11, 12, 13, 10, 11, 12, 13])

        al_1 = causal_euclidean_align_windows(eeg, subjects, trial_ids, ema_alpha=0.2, shrinkage=0.02)
        self.assertEqual(al_1.shape, eeg.shape)
        self.assertTrue(np.all(np.isfinite(al_1)))

        # Mutate future trial (idx 3 of subject 1) and subject 2 -> past idx 0..2 MUST be bit-identical
        eeg_mut = eeg.copy()
        eeg_mut[3] *= 25.0
        eeg_mut[4:] += 99.0
        al_2 = causal_euclidean_align_windows(eeg_mut, subjects, trial_ids, ema_alpha=0.2, shrinkage=0.02)
        np.testing.assert_allclose(al_1[:3], al_2[:3], atol=1e-6)

        # Verify spatial covariance off-diagonals are strongly whitened vs raw
        c_raw = np.cov(eeg[0])
        c_al = np.cov(al_1[0])
        off_raw = np.mean(np.abs(c_raw - np.diag(np.diag(c_raw)))) / (np.mean(np.diag(c_raw)) + 1e-9)
        off_al = np.mean(np.abs(c_al - np.diag(np.diag(c_al)))) / (np.mean(np.diag(c_al)) + 1e-9)
        self.assertLess(off_al, 0.25 * off_raw)

    def test_ablation_script_smoke(self) -> None:
        spec = importlib.util.spec_from_file_location("s87", REPO_ROOT / "scripts" / "87_causal_ea_ablation.py")
        assert spec is not None and spec.loader is not None
        s87 = importlib.util.module_from_spec(spec)
        sys.modules["s87"] = s87
        spec.loader.exec_module(s87)

        rng = np.random.default_rng(11)
        n = 48
        eeg = rng.normal(size=(n, 640, 6)).astype(np.float32)
        aud = rng.normal(size=(n, 4, 640, 8)).astype(np.float32)
        y = rng.integers(0, 4, size=n, dtype=np.int64)
        subjects = np.repeat(np.array([1, 2, 3, 4]), 12)
        trial_ids = np.tile(np.repeat(np.arange(4), 3), 4)
        contents = trial_ids.copy()

        with tempfile.TemporaryDirectory() as tmp:
            b2 = Path(tmp) / "b2.npz"
            out_dir = Path(tmp) / "out"
            np.savez(b2, eeg=eeg, aud=aud, y=y, subjects=subjects, trial_ids=trial_ids, contents=contents)
            rc = s87.main(["--b2-npz", str(b2), "--out-dir", str(out_dir), "--smoke"])
            self.assertEqual(rc, 0)
            summary = json.loads((out_dir / "ea_ablation_summary.json").read_text(encoding="utf-8"))
            self.assertIn("loso", summary["baseline"])
            self.assertIn("loso", summary["causal_ea"])


if __name__ == "__main__":
    unittest.main()
