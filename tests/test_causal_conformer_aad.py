"""Tests for CausalConformerAADNet and Script 98 (V3 Conformer EEG AAD)."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.models.causal_conformer_aad import CausalConformerAADNet


class TestCausalConformerAAD(unittest.TestCase):
    def test_param_count_and_multihorizon_api_shapes(self) -> None:
        torch.manual_seed(0)
        model = CausalConformerAADNet().eval()
        n_params = sum(p.numel() for p in model.parameters())
        self.assertGreaterEqual(n_params, 100_000)
        self.assertLessEqual(n_params, 180_000)

        for t_h in (128, 320, 640):
            eeg = torch.randn(2, t_h, 6)
            aud_bkmt = torch.randn(2, 4, 8, t_h)
            aud_list = [aud_bkmt[:, k].permute(0, 2, 1).contiguous() for k in range(4)]

            lg = model(eeg, aud_bkmt)
            lg_cand = model.forward_candidate_coupling(eeg, aud_list)
            s_full, s_mh = model.forward_multihorizon_coupling(eeg, aud_list, horizons_64hz=(128, 320, 640))

            self.assertEqual(lg.shape, (2, 4))
            self.assertEqual(s_full.shape, (2, 4))
            self.assertEqual(s_mh.shape, (2, 4, 3))
            torch.testing.assert_close(lg, lg_cand, atol=1e-6, rtol=1e-6)
            torch.testing.assert_close(lg, s_full, atol=1e-6, rtol=1e-6)

        # Also check active-candidate pruning K=2
        aud_2 = [torch.randn(2, 128, 8) for _ in range(2)]
        s2_full, s2_mh = model.forward_multihorizon_coupling(torch.randn(2, 128, 6), aud_2)
        self.assertEqual(s2_full.shape, (2, 2))
        self.assertEqual(s2_mh.shape, (2, 2, 3))

    def test_exact_zero_eeg_neutrality(self) -> None:
        torch.manual_seed(7)
        model = CausalConformerAADNet().eval()
        with torch.no_grad():
            for p in model.parameters():
                if p.ndim >= 1:
                    p.normal_(0.0, 0.25)

        for t_h in (128, 320, 640):
            eeg_zero = torch.zeros(3, t_h, 6)
            aud_bkmt = torch.randn(3, 4, 8, t_h)
            aud_list = [aud_bkmt[:, k].permute(0, 2, 1).contiguous() for k in range(4)]

            lg = model(eeg_zero, aud_bkmt)
            lg_cand = model.forward_candidate_coupling(eeg_zero, aud_list)
            s_full, s_mh = model.forward_multihorizon_coupling(eeg_zero, aud_list)
            det = model.forward_detailed(eeg_zero, aud_bkmt, include_train_heads=False)

            self.assertLess(float(lg.abs().max().item()), 1e-6)
            self.assertLess(float(lg_cand.abs().max().item()), 1e-6)
            self.assertLess(float(s_full.abs().max().item()), 1e-6)
            self.assertLess(float(s_mh.abs().max().item()), 1e-6)
            for bname in model.BRANCH_NAMES:
                self.assertLess(float(det["branch_logits"][bname].abs().max().item()), 1e-6)

    def test_strict_causality_future_perturbation_and_prefix(self) -> None:
        torch.manual_seed(11)
        model = CausalConformerAADNet().eval()

        t_total = 256
        t0 = 128
        eeg = torch.randn(2, t_total, 6)
        eeg_fut = eeg.clone()
        eeg_fut[:, t0 + 1 :, :] += 50.0

        aud_bkmt = torch.randn(2, 4, 8, t_total)
        aud_fut = aud_bkmt.clone()
        aud_fut[:, :, :, t0 + 1 :] += 50.0

        with torch.no_grad():
            # 1. EEG front-end: perturbing t > T0 produces exact 0.0 diff at <= T0
            z1 = model.encode_eeg(eeg)
            z2 = model.encode_eeg(eeg_fut)
            self.assertEqual(float((z1[:, : t0 + 1, :] - z2[:, : t0 + 1, :]).abs().max().item()), 0.0)

            # 2. Causal prefix evaluation matches full-sequence prefix slice (within FP32 SDPA tile tol)
            z_pref = model.encode_eeg(eeg[:, : t0 + 1, :])
            torch.testing.assert_close(z_pref, z1[:, : t0 + 1, :], atol=1e-5, rtol=1e-5)

            # 3. Gammatone branch audio encoder & causal cross-attention readout: 0.0 diff at <= T0
            br_gam = model.branches["gammatone"]
            b1 = br_gam.encode_eeg_branch(z1)
            b2 = br_gam.encode_eeg_branch(z2)
            a1, x1 = br_gam.compute_sequences(b1, aud_bkmt)
            a2, x2 = br_gam.compute_sequences(b2, aud_fut)
            self.assertEqual(float((a1[:, :, : t0 + 1, :] - a2[:, :, : t0 + 1, :]).abs().max().item()), 0.0)
            t_x_safe = t0 // br_gam.XATTN_STRIDE
            self.assertEqual(float((x1[:, :, :t_x_safe] - x2[:, :, :t_x_safe]).abs().max().item()), 0.0)

            # 4. Candidate coupling on causal prefix [0..T0] is unaffected by t > T0 perturbation
            aud_pref = [aud_fut[:, k, :, : t0 + 1].permute(0, 2, 1).contiguous() for k in range(4)]
            aud_orig_pref = [aud_bkmt[:, k, :, : t0 + 1].permute(0, 2, 1).contiguous() for k in range(4)]
            c_orig = model.forward_candidate_coupling(eeg[:, : t0 + 1, :], aud_orig_pref)
            c_fut = model.forward_candidate_coupling(eeg_fut[:, : t0 + 1, :], aud_pref)
            self.assertEqual(float((c_orig - c_fut).abs().max().item()), 0.0)

    def test_candidate_permutation_equivariance(self) -> None:
        torch.manual_seed(23)
        model = CausalConformerAADNet().eval()
        eeg = torch.randn(3, 192, 6)
        aud = torch.randn(3, 4, 8, 192)
        perm = torch.tensor([3, 1, 0, 2], dtype=torch.long)

        with torch.no_grad():
            d1 = model.forward_detailed(eeg, aud, include_train_heads=True)
            d2 = model.forward_detailed(eeg, aud[:, perm], include_train_heads=True)
            torch.testing.assert_close(d2["couple_logits"], d1["couple_logits"][:, perm], atol=1e-5, rtol=1e-5)
            for bname in model.BRANCH_NAMES:
                torch.testing.assert_close(
                    d2["branch_logits"][bname], d1["branch_logits"][bname][:, perm], atol=1e-5, rtol=1e-5
                )
            torch.testing.assert_close(d2["subj_adv_logits"], d1["subj_adv_logits"], atol=1e-5, rtol=1e-5)

            aud_list = [aud[:, k].permute(0, 2, 1).contiguous() for k in range(4)]
            aud_perm = [aud_list[int(i)] for i in perm]
            sf1, smh1 = model.forward_multihorizon_coupling(eeg, aud_list)
            sf2, smh2 = model.forward_multihorizon_coupling(eeg, aud_perm)
            torch.testing.assert_close(sf2, sf1[:, perm], atol=1e-5, rtol=1e-5)
            torch.testing.assert_close(smh2, smh1[:, perm, :], atol=1e-5, rtol=1e-5)

    def test_training_gradient_flow_and_grl_sign(self) -> None:
        torch.manual_seed(31)
        model = CausalConformerAADNet(n_subjects=20).train()
        eeg = torch.randn(4, 128, 6, requires_grad=True)
        aud = torch.randn(4, 4, 8, 128)
        y_slot = torch.tensor([0, 2, 1, 3], dtype=torch.long)
        spk_slot = torch.tensor([[0, 1, 2, 3], [1, 0, 3, 2], [2, 3, 0, 1], [3, 2, 1, 0]], dtype=torch.long)
        subj_ids = torch.tensor([0, 1, 2, 3], dtype=torch.long)

        out = model.forward_detailed(
            eeg,
            aud,
            spk_of_slot=spk_slot,
            subj_ids=subj_ids,
            adv_lam=1.0,
            include_train_heads=True,
        )
        self.assertIn("subj_adv_logits", out)
        self.assertEqual(out["subj_adv_logits"].shape, (4, 20))
        self.assertIn("branch_fused_logits", out)

        loss = (
            F.cross_entropy(out["couple_logits"], y_slot)
            + 0.2 * F.cross_entropy(out["subj_adv_logits"], subj_ids)
            + sum(
                F.cross_entropy(out["branch_fused_logits"][b], y_slot)
                + 0.3 * F.cross_entropy(out["branch_adv_logits"][b], y_slot)
                for b in model.BRANCH_NAMES
            )
        )
        loss.backward()

        assert eeg.grad is not None
        self.assertTrue(torch.isfinite(eeg.grad).all())
        self.assertGreater(float(eeg.grad.abs().sum().item()), 0.0)

        for name, p in model.named_parameters():
            if p.requires_grad and "head.w" not in name:
                self.assertIsNotNone(p.grad, f"Missing gradient for {name}")
                self.assertTrue(torch.isfinite(p.grad).all(), f"Non-finite gradient for {name}")

        # Verify GradientReversal flips EEG gradient sign when adv_lam flips sign
        model.eval()
        eeg_grl = torch.randn(4, 128, 6, requires_grad=True)
        out_pos = model.forward_detailed(eeg_grl, aud, adv_lam=1.0, include_train_heads=True)
        F.cross_entropy(out_pos["subj_adv_logits"], subj_ids).backward()
        g_pos = eeg_grl.grad.detach().clone()
        eeg_grl.grad.zero_()
        out_neg = model.forward_detailed(eeg_grl, aud, adv_lam=-1.0, include_train_heads=True)
        F.cross_entropy(out_neg["subj_adv_logits"], subj_ids).backward()
        g_neg = eeg_grl.grad.detach().clone()
        torch.testing.assert_close(g_pos, -g_neg, atol=1e-5, rtol=1e-5)

        # Verify zero-EEG backward produces finite zero-safe gradients
        model.zero_grad()
        z_eeg = torch.zeros(2, 128, 6, requires_grad=True)
        z_out = model.forward_detailed(z_eeg, aud[:2], include_train_heads=True)
        z_loss = z_out["couple_logits"].pow(2).sum() + z_out["subj_adv_logits"].pow(2).sum()
        z_loss.backward()
        assert z_eeg.grad is not None
        self.assertTrue(torch.isfinite(z_eeg.grad).all())

    def test_script98_smoke_both_regimes_with_calibrate(self) -> None:
        spec = importlib.util.spec_from_file_location(
            "s98", REPO_ROOT / "scripts" / "98_v3_conformer_eeg_aad.py"
        )
        assert spec is not None and spec.loader is not None
        s98 = importlib.util.module_from_spec(spec)
        sys.modules["s98"] = s98
        spec.loader.exec_module(s98)

        rng = np.random.default_rng(19)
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
            np.savez(b2, eeg=eeg, audio=aud)
            np.savez(oof, y_all=y, subjects=subjects, trial_ids=trial_ids)
            mf.write_text(json.dumps({"folds": [f0]}), encoding="utf-8")

            rc = s98.main(
                [
                    "--b2-npz", str(b2),
                    "--oof-npz", str(oof),
                    "--manifest", str(mf),
                    "--out-dir", str(out_dir),
                    "--regime", "both",
                    "--calibrate",
                    "--smoke",
                ]
            )
            self.assertEqual(rc, 0)
            self.assertTrue((out_dir / "checkpoints" / "conformer_s42_fold00.pt").is_file())
            self.assertTrue((out_dir / "checkpoints" / "conformer_loso_s42_S01.pt").is_file())
            self.assertTrue((out_dir / "v3_conformer_mh_oof.npz").is_file())

            with np.load(str(out_dir / "v3_conformer_mh_oof.npz")) as z:
                for k in ("ea_128", "ea_320", "ea_640", "te_mask", "loso_ea_128", "loso_ea_320", "loso_ea_640", "loso_te_mask"):
                    self.assertIn(k, z.files)
                self.assertEqual(z["ea_640"].shape, (n, 4))

            summary = json.loads((out_dir / "v3_conformer_summary.json").read_text(encoding="utf-8"))
            self.assertTrue(summary["calibrated"])
            self.assertEqual(summary["regime"], "both")
            self.assertIn("128_samples", summary["loto"])
            self.assertIn("640_samples", summary["loso"])


if __name__ == "__main__":
    unittest.main()
