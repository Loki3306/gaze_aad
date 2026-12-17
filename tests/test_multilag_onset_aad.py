"""Tests for MultiLagOnsetAADNet v3 (`L3` Multi-Lag CLIP) and Script 88."""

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
    def test_zero_eeg_neutrality_and_slot_equivariance(self) -> None:
        torch.manual_seed(0)
        aud = torch.randn(2, 4, 8, 640)
        onset1 = compute_causal_onset_audio(aud)
        self.assertEqual(onset1.shape, (2, 4, 16, 640))

        aud_mut = aud.clone()
        aud_mut[:, :, :, 300:] += 50.0
        onset2 = compute_causal_onset_audio(aud_mut)
        torch.testing.assert_close(onset1[:, :, :, :300], onset2[:, :, :, :300], atol=1e-6, rtol=1e-6)

        model = MultiLagOnsetAADNet().eval()
        # Even after perturbing gamma_bi and lag_res_w away from 0, zero-EEG MUST remain exact 0.0
        with torch.no_grad():
            assert model.gamma_bi is not None and model.head.lag_res_w is not None
            model.gamma_bi.fill_(0.7)
            model.head.lag_res_w.weight.normal_(0.0, 0.2)

        zero_eeg = torch.zeros(2, 640, 6)
        logits_zero = model(zero_eeg, aud)
        self.assertEqual(logits_zero.shape, (2, 4))
        torch.testing.assert_close(logits_zero, torch.zeros(2, 4), atol=1e-6, rtol=1e-6)

        # Slot permutation equivariance + forward_candidate_coupling parity
        eeg = torch.randn(3, 640, 6)
        aud3 = torch.randn(3, 4, 8, 640)
        lg1 = model(eeg, aud3)
        perm = torch.tensor([2, 0, 3, 1], dtype=torch.long)
        lg_perm = model(eeg, aud3[:, perm])
        torch.testing.assert_close(lg_perm, lg1[:, perm], atol=1e-5, rtol=1e-5)

        cands_bktm = [aud3[:, k].permute(0, 2, 1).contiguous() for k in range(4)]
        lg_compat = model.forward_candidate_coupling(eeg, cands_bktm)
        torch.testing.assert_close(lg1, lg_compat, atol=1e-6, rtol=1e-6)

        # Pairwise CLIP matrix diagonal must match 1-to-1 paired_multilag_score
        b_enc = model.encode_eeg(eeg)
        a_pos = model.encode_audio_bkmt(aud3)[:, 0, 0]
        s_mat = model.head.pairwise_multilag_scores(b_enc, a_pos)
        s_diag = model.head.paired_multilag_score(b_enc, a_pos)
        torch.testing.assert_close(torch.diagonal(s_mat), s_diag, atol=1e-5, rtol=1e-5)

    def test_script88_smoke_and_dummy_att_idxs_guard(self) -> None:
        spec = importlib.util.spec_from_file_location("s88", REPO_ROOT / "scripts" / "88_multilag_onset_aad.py")
        assert spec is not None and spec.loader is not None
        s88 = importlib.util.module_from_spec(spec)
        sys.modules["s88"] = s88
        spec.loader.exec_module(s88)

        rng = np.random.default_rng(7)
        n = 48
        eeg = rng.normal(size=(n, 640, 6)).astype(np.float32)
        aud = rng.normal(size=(n, 4, 640, 8)).astype(np.float32)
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
            mf = Path(tmp) / "manifest.json"
            out_dir = Path(tmp) / "out"
            # Mimic real b2_packed_8000.npz having dummy all-zero att_idxs
            np.savez(b2, eeg=eeg, audio=aud, att_idxs=np.zeros(n, dtype=np.int64))
            np.savez(oof, y_all=y, subjects=subjects, trial_ids=trial_ids)
            mf.write_text(json.dumps({"folds": [f0]}), encoding="utf-8")
            rc = s88.main(
                [
                    "--b2-npz",
                    str(b2),
                    "--oof-npz",
                    str(oof),
                    "--manifest",
                    str(mf),
                    "--out-dir",
                    str(out_dir),
                    "--smoke",
                ]
            )
            self.assertEqual(rc, 0)
            summary = json.loads((out_dir / "multilag_onset_summary.json").read_text(encoding="utf-8"))
            self.assertIn("ensemble_loto", summary)
            self.assertIn("per_seed_loto", summary)


if __name__ == "__main__":
    unittest.main()
