"""Tests for causal WavLM extractor, ParallelMultiFeatureAADNet, and Script 89."""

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

from src.models.parallel_multifeature_aad import ParallelMultiFeatureAADNet
from src.preprocessing.wavlm_causal_extractor import (
    causal_linear_resample_50_to_64,
    extract_causal_chunked_features,
)


class TestParallelMultiFeatureAAD(unittest.TestCase):
    def test_causal_chunked_extractor_strict_causality(self) -> None:
        rng = np.random.default_rng(0)
        wav = rng.standard_normal(16000 * 4).astype(np.float32)  # 4 s @ 16 kHz

        def _dummy_chunk_enc(chunks: np.ndarray) -> np.ndarray:
            # Causal-style 50 Hz pooled representation (B, T_50, 8)
            bsz, length = chunks.shape
            n50 = length // 320
            x = chunks[:, : n50 * 320].reshape(bsz, n50, 320)
            return np.stack([x.mean(axis=-1), x.std(axis=-1)], axis=-1)

        f1_50 = extract_causal_chunked_features(wav, _dummy_chunk_enc, sr=16000, chunk_sec=2.0, hop_sec=0.5)
        wav_mut = wav.copy()
        wav_mut[16000 * 2 :] += 100.0  # mutate t >= 2.0 s
        f2_50 = extract_causal_chunked_features(wav_mut, _dummy_chunk_enc, sr=16000, chunk_sec=2.0, hop_sec=0.5)
        # Frames strictly before 2.0 s (index < 100 @ 50 Hz) must be identical
        np.testing.assert_allclose(f1_50[:100], f2_50[:100], atol=1e-6, rtol=1e-6)

        # Causal 50 -> 64 Hz resampler must also match before 2.0 s (index < 128 @ 64 Hz)
        r1 = causal_linear_resample_50_to_64(f1_50, 256)
        r2 = causal_linear_resample_50_to_64(f2_50, 256)
        np.testing.assert_allclose(r1[:128], r2[:128], atol=1e-6, rtol=1e-6)

    def test_zero_eeg_neutrality_and_gate_slot_invariance(self) -> None:
        torch.manual_seed(42)
        model = ParallelMultiFeatureAADNet(wavlm_dim=16).eval()
        with torch.no_grad():
            for p in model.gate.parameters():
                p.normal_(0.0, 0.5)

        eeg = torch.randn(3, 640, 6)
        gam = torch.randn(3, 4, 8, 640)
        wav = torch.randn(3, 4, 16, 640)

        # 1. Exact Zero-EEG neutrality
        z_out = model(torch.zeros_like(eeg), gam, wav)
        torch.testing.assert_close(z_out, torch.zeros(3, 4), atol=1e-6, rtol=1e-6)

        # 2. Candidate-slot permutation invariance for alpha, equivariance for logits
        d1 = model.forward_detailed(eeg, gam, wav, include_train_heads=False)
        perm = torch.tensor([3, 1, 0, 2], dtype=torch.long)
        d2 = model.forward_detailed(eeg, gam[:, perm], wav[:, perm], include_train_heads=False)
        torch.testing.assert_close(d1["alpha"], d2["alpha"], atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(d2["couple_logits"], d1["couple_logits"][:, perm], atol=1e-5, rtol=1e-5)

    def test_script89_smoke_with_cached_wavlm(self) -> None:
        spec = importlib.util.spec_from_file_location(
            "s89", REPO_ROOT / "scripts" / "89_parallel_multifeature_wavlm_aad.py"
        )
        assert spec is not None and spec.loader is not None
        s89 = importlib.util.module_from_spec(spec)
        sys.modules["s89"] = s89
        spec.loader.exec_module(s89)

        rng = np.random.default_rng(7)
        n = 48
        eeg = rng.normal(size=(n, 640, 6)).astype(np.float32)
        aud = rng.normal(size=(n, 4, 640, 8)).astype(np.float32)
        y = rng.integers(0, 4, size=n, dtype=np.int64)
        subjects = np.repeat(np.array([1, 2, 3, 4]), 12)
        trial_ids = np.tile(np.repeat(np.arange(3), 4), 4)
        content_tid = np.array([f"eval_{t+1:03d}" for t in trial_ids])
        win_pos = np.tile(np.arange(4), 12)

        wav_bank = rng.normal(size=(3, 4, 2240, 16)).astype(np.float16)
        win_tid_idx = trial_ids.copy()
        win_start_samp = np.repeat((win_pos * 320)[:, None], 4, axis=1)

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
            wc = Path(tmp) / "wav_cache.npz"
            out_dir = Path(tmp) / "out"
            np.savez(b2, eeg=eeg, audio=aud)
            np.savez(oof, y_all=y, subjects=subjects, trial_ids=trial_ids, content_tid=content_tid, win_pos=win_pos)
            np.savez(wc, wav_bank=wav_bank, win_tid_idx=win_tid_idx, win_start_samp=win_start_samp)
            mf.write_text(json.dumps({"folds": [f0]}), encoding="utf-8")

            rc = s89.main(
                [
                    "--b2-npz",
                    str(b2),
                    "--oof-npz",
                    str(oof),
                    "--manifest",
                    str(mf),
                    "--wavlm-cache",
                    str(wc),
                    "--out-dir",
                    str(out_dir),
                    "--smoke",
                ]
            )
            self.assertEqual(rc, 0)
            summary = json.loads((out_dir / "parallel_multifeature_summary.json").read_text(encoding="utf-8"))
            self.assertIn("dynamic_fused_loto", summary)
            self.assertIn("wavlm", summary["branch_loto"])


if __name__ == "__main__":
    unittest.main()
