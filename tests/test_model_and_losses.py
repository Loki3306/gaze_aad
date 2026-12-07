"""Unit tests for official MAESTRO EEG-only model, losses, and Evaluator parity."""

from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import DataLoader

from src.evaluation.maestro_evaluator import Evaluator
from src.models.maestro_classification import AADModel, CouplingHead
from src.models.maestro_losses import total_loss
from src.preprocessing.audio_preprocessing import make_candidate_bank
from src.preprocessing.windowing import AADDataset, collate_fn


def test_coupling_head_constant_embedding_yields_zero_scores():
    head = CouplingHead(d_common=16)
    const_b = torch.ones(4, 320, 16) * 2.5
    auds = [torch.randn(4, 320, 16) for _ in range(4)]
    scores = head(const_b, auds)
    assert scores.shape == (4, 4)
    torch.testing.assert_close(scores, torch.zeros_like(scores), atol=1e-6, rtol=1e-6)


def test_aad_model_loss_and_evaluator_on_synthetic_batch():
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    n_win, T = 16, 320
    data = {
        "eeg": rng.normal(size=(n_win, T, 32)).astype(np.float32),
        "audio": [rng.normal(size=(n_win, T, 1)).astype(np.float32) for _ in range(4)],
        "att_idxs": np.array([i % 4 for i in range(n_win)], dtype=np.int64),
        "trial_ids": np.arange(n_win, dtype=np.int64) // 2,
        "trial_meta_ids": np.arange(8, dtype=np.int64),
        "trial_meta_subject": np.array([1, 1, 1, 1, 2, 2, 2, 2], dtype=np.int64),
        "trial_meta_tid": np.array([f"eval_{i:03d}" for i in range(1, 9)], dtype=object),
    }
    bank = make_candidate_bank(data, construction="qmatch", window_sec=5.0, hop_sec=5.0)
    ds = AADDataset(data, np.arange(n_win), bank, train=True)
    loader = DataLoader(ds, batch_size=8, shuffle=False, collate_fn=collate_fn)

    model = AADModel(mode="eeg")
    eeg, _, _, _, audio, label, spk_of_slot, att, subj = next(iter(loader))
    out = model(eeg=eeg, audio=audio, spk_of_slot=spk_of_slot)
    assert out["logits"].shape == (8, 4)

    loss, parts = total_loss(out, label, subj, model.head, spk_label=att)
    assert torch.isfinite(loss)
    assert set(["task", "aux", "clip", "null", "vic", "adv"]).issubset(parts.keys())
    loss.backward()

    res = Evaluator(model, loader, torch.device("cpu")).battery(n_shuffle=4, include_metrics=True)
    assert 0.0 <= res["accuracy"] <= 1.0
    assert "classification_metrics" in res
    assert len(res["classification_metrics"]["confusion_matrix"]) == 4
