"""Tests for Real-Time v2 Ensemble wrappers and Script 92."""

from __future__ import annotations

import importlib.util
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.deployment.neural_separator import CausalNeuralSeparatorConfig, CausalOverlapNeuralSeparator
from src.models.cross_modal_dynamic_aad import CrossModalDynamicAADNet
from src.models.gammatone_onset_aad import GammatoneOnsetAADNet


class TestRealtimeV2Wrappers(unittest.TestCase):
    def test_load_v2_fold_models_and_full_e2e_streaming_replay(self) -> None:
        spec = importlib.util.spec_from_file_location("s92", REPO_ROOT / "scripts" / "92_realtime_v2_e2e_benchmark.py")
        assert spec is not None and spec.loader is not None
        s92 = importlib.util.module_from_spec(spec)
        sys.modules["s92"] = s92
        spec.loader.exec_module(s92)
        s67 = importlib.import_module("scripts.67_dynamic_aad_raw_realtime_e2e")
        s71 = importlib.import_module("scripts.71_realtime_neural_aad_e2e")
        s80 = importlib.import_module("scripts.80_loso_eeg_truth_study")

        with tempfile.TemporaryDirectory() as tmp:
            go_dir = Path(tmp) / "go"
            cm_dir = Path(tmp) / "cm"
            go_dir.mkdir()
            cm_dir.mkdir()
            for sv in (42, 100):
                torch.save(GammatoneOnsetAADNet().state_dict(), go_dir / f"gammatone_onset_s{sv}_fold00.pt")
                torch.save(CrossModalDynamicAADNet().state_dict(), cm_dir / f"crossmodal_mh_s{sv}_fold0.pt")

            ref_ens, sel_ens = s92.load_v2_fold_models(fold=0, go_ckpt_dir=go_dir, cm_ckpt_dir=cm_dir, seeds=(42, 100, 2026))

            # Full end-to-end streaming replay through s71.run_realtime_neural_aad_e2e with _RecordSepFn -> _ReplaySepFn
            td = s67._make_synthetic_raw_trial(duration_sec=5.0, target_idx=0, seed=42)
            sep_cfg = CausalNeuralSeparatorConfig(n_sources=2, input_sr_hz=16000, model_sr_hz=16000, context_sec=0.5, step_sec=0.25)
            rec = s80._RecordSepFn(lambda x: np.stack([x * 0.7, x * 0.3], axis=0))
            res1 = s71.run_realtime_neural_aad_e2e(
                ref_model=ref_ens,
                selector=sel_ens,
                separator=CausalOverlapNeuralSeparator(rec, sep_cfg),
                trial_data=td,
                out_dir=Path(tmp) / "run1",
                n_sources=2,
                azimuths_deg=[-67.5, 22.5],
                device="cpu",
                save_wav=False,
                window_sec=10.0,
                fast_lock_min_sec=1.5,
            )
            aad_log: list[float] = []
            res2 = s71.run_realtime_neural_aad_e2e(
                ref_model=ref_ens,
                selector=sel_ens,
                separator=CausalOverlapNeuralSeparator(s80._ReplaySepFn(tuple(rec.steps)), sep_cfg),
                trial_data=td,
                out_dir=Path(tmp) / "run2",
                n_sources=2,
                azimuths_deg=[-67.5, 22.5],
                device="cpu",
                save_wav=False,
                window_sec=10.0,
                fast_lock_min_sec=1.5,
                on_hop_callback=lambda ev: aad_log.append(float(ev.get("aad_hop_ms", 0.0))),
            )
            self.assertGreater(len(rec.steps), 0)
            self.assertAlmostEqual(float(res1["hop_acc_vs_target"]), float(res2["hop_acc_vs_target"]), places=5)
            row = s92.make_row({"subject_str": "S01", "trial_str": "eval_001", "fold": 0}, res2, aad_log)
            summary = s92._summarize_arm([row])
            self.assertIn("global_20s_gain_mean_db", summary)
            self.assertIn("aad_p50_mean_ms", summary)


if __name__ == "__main__":
    unittest.main()
