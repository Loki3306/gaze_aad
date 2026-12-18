"""Tests for Real-Time v2 Ensemble wrappers and Script 92."""

from __future__ import annotations

import importlib.util
from pathlib import Path
import sys
import tempfile
import unittest

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.models.cross_modal_dynamic_aad import CrossModalDynamicAADNet
from src.models.gammatone_onset_aad import GammatoneOnsetAADNet


class TestRealtimeV2Wrappers(unittest.TestCase):
    def test_load_v2_fold_models_and_forward_compat(self) -> None:
        spec = importlib.util.spec_from_file_location("s92", REPO_ROOT / "scripts" / "92_realtime_v2_e2e_benchmark.py")
        assert spec is not None and spec.loader is not None
        s92 = importlib.util.module_from_spec(spec)
        sys.modules["s92"] = s92
        spec.loader.exec_module(s92)

        with tempfile.TemporaryDirectory() as tmp:
            go_dir = Path(tmp) / "go"
            cm_dir = Path(tmp) / "cm"
            go_dir.mkdir()
            cm_dir.mkdir()
            for sv in (42, 100):
                torch.save(GammatoneOnsetAADNet().state_dict(), go_dir / f"gammatone_onset_s{sv}_fold00.pt")
                torch.save(CrossModalDynamicAADNet().state_dict(), cm_dir / f"crossmodal_mh_s{sv}_fold0.pt")

            ref_ens, sel_ens = s92.load_v2_fold_models(fold=0, go_ckpt_dir=go_dir, cm_ckpt_dir=cm_dir, seeds=(42, 100, 2026))
            eeg = torch.randn(1, 128, 6)
            cands = [torch.randn(1, 128, 8) for _ in range(4)]
            ea = ref_ens.forward_candidate_coupling(eeg, cands)
            self.assertEqual(ea.shape, (1, 4))

            mask = torch.tensor([[True, True, False, False]])
            out = sel_ens(
                ea_logits=ea,
                rel_feats=torch.randn(1, 4, 14),
                rel_seq=torch.randn(1, 4, 11, 32),
                imu_rel_seq=torch.randn(1, 4, 8, 32),
                imu_slow=torch.randn(1, 128, 8),
                imu_fast=torch.randn(1, 128, 10) * 0.05,
                has_imu=torch.ones(1, dtype=torch.bool),
                cand_mask=mask,
            )
            self.assertEqual(out["probs"].shape, (1, 4))
            torch.testing.assert_close(out["probs"][0, 2:], torch.zeros(2), atol=1e-6, rtol=1e-6)
            self.assertAlmostEqual(float(out["probs"][0, :2].sum()), 1.0, places=5)


if __name__ == "__main__":
    unittest.main()
