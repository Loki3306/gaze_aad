"""Smoke test for scripts/95_v2_loto_loso_dd_study.py (LOTO + LOSO + DD-LOSO)."""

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


class TestV2LotoLosoDdStudy(unittest.TestCase):
    def test_script95_smoke_all_three_regimes(self) -> None:
        spec = importlib.util.spec_from_file_location("s95", REPO_ROOT / "scripts" / "95_v2_loto_loso_dd_study.py")
        assert spec is not None and spec.loader is not None
        s95 = importlib.util.module_from_spec(spec)
        sys.modules["s95"] = s95
        spec.loader.exec_module(s95)

        rng = np.random.default_rng(7)
        n = 60
        subjects = np.repeat(np.array([1, 2, 3, 4, 5, 6]), 10)
        trial_ids = np.tile(np.repeat(np.array([0, 1]), 5), 6)
        y_all = rng.integers(0, 4, size=n, dtype=np.int64)
        f0 = {
            "fold": 0,
            "train_gidx": np.where(trial_ids == 0)[0][:20].tolist(),
            "inner_val_gidx": np.where(trial_ids == 0)[0][20:].tolist(),
            "outer_test_gidx": np.where(trial_ids == 1)[0].tolist(),
        }
        with tempfile.TemporaryDirectory() as tmp:
            b2 = Path(tmp) / "b2.npz"
            oof = Path(tmp) / "oof.npz"
            imu = Path(tmp) / "imu.npz"
            gaze = Path(tmp) / "gaze.npz"
            mf = Path(tmp) / "manifest.json"
            out = Path(tmp) / "out"
            np.savez(b2, eeg=rng.normal(size=(n, 640, 6)).astype(np.float32), audio=rng.normal(size=(n, 4, 640, 8)).astype(np.float32))
            np.savez(oof, y_all=y_all, subjects=subjects, trial_ids=trial_ids)
            np.savez(imu, slow=(rng.normal(size=(n, 640, 8)) * 0.1).astype(np.float32), fast=(rng.normal(size=(n, 640, 10)) * 0.05).astype(np.float32), has_imu=np.ones(n, dtype=bool))
            np.savez(gaze, seq_causal=rng.normal(size=(n, 640, 16)).astype(np.float32))
            mf.write_text(json.dumps({"folds": [f0]}), encoding="utf-8")

            rc = s95.main([
                "--b2-npz", str(b2),
                "--oof-npz", str(oof),
                "--manifest", str(mf),
                "--imu-npz", str(imu),
                "--gaze-npz", str(gaze),
                "--loso-group-size", "2",
                "--out-dir", str(out),
                "--smoke",
            ])
            self.assertEqual(rc, 0)
            rep = json.loads((out / "v2_loto_loso_dd_summary.json").read_text(encoding="utf-8"))
            self.assertEqual(set(rep["regimes"].keys()), {"loto", "loso", "dd_loso"})


if __name__ == "__main__":
    unittest.main()
