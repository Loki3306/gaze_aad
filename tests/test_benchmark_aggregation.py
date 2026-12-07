"""Unit tests for Stage 2.4 fold aggregation and GPUSplitTensors parity."""

from __future__ import annotations

from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import numpy as np
import torch

from src.preprocessing.audio_preprocessing import make_candidate_bank
from src.preprocessing.windowing import AADDataset


def _load_bench_mod():
    spec = spec_from_file_location(
        "bench_mod",
        Path(__file__).resolve().parents[1] / "scripts" / "12_run_official_benchmark.py",
    )
    mod = module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_aggregate_fold_results():
    mod = _load_bench_mod()
    folds = {
        0: {"accuracy": 0.60, "null_mean": 0.25, "contribution": 0.35, "classification_metrics": {"macro_f1": 0.59}},
        1: {"accuracy": 0.64, "null_mean": 0.27, "contribution": 0.37, "classification_metrics": {"macro_f1": 0.63}},
    }
    agg = mod.aggregate_fold_results(folds)
    assert agg["n_folds"] == 2
    assert abs(agg["accuracy"]["mean"] - 0.62) < 1e-9
    assert abs(agg["accuracy"]["std"] - 0.02) < 1e-9
    assert abs(agg["macro_f1"]["mean"] - 0.61) < 1e-9


def test_gpu_split_tensors_eval_parity_with_aad_dataset():
    mod = _load_bench_mod()
    rng = np.random.default_rng(3)
    n_win, T = 12, 320
    data = {
        "eeg": rng.normal(size=(n_win, T, 32)).astype(np.float32),
        "audio": [rng.normal(size=(n_win, T, 1)).astype(np.float32) for _ in range(4)],
        "att_idxs": np.array([i % 4 for i in range(n_win)], dtype=np.int64),
        "trial_ids": np.arange(n_win, dtype=np.int64) // 2,
        "trial_meta_ids": np.arange(6, dtype=np.int64),
        "trial_meta_subject": np.array([1, 1, 1, 2, 2, 2], dtype=np.int64),
        "trial_meta_tid": np.array([f"eval_{i+1:03d}" for i in range(6)], dtype=object),
    }
    bank = make_candidate_bank(data, construction="qmatch", window_sec=5.0, hop_sec=5.0)
    idx = np.array([1, 3, 5, 7, 9, 11])

    ds = AADDataset(data, idx, bank, train=False)
    gpu_t = mod.GPUSplitTensors(data, bank, idx, torch.device("cpu"), train=False)
    batches = list(gpu_t.iter_eval_batches(batch_size=6))
    eeg_b, _, _, _, audio_b, label_b, spk_b, att_b, subj_b = batches[0]

    for i in range(len(idx)):
        d_eeg, _, _, _, d_cands, d_lab, d_spk, d_att, d_subj = ds[i]
        torch.testing.assert_close(eeg_b[i], d_eeg)
        for k in range(4):
            torch.testing.assert_close(audio_b[k][i], d_cands[k])
        assert int(label_b[i]) == d_lab
        torch.testing.assert_close(spk_b[i], d_spk)
        assert int(att_b[i]) == d_att
        assert int(subj_b[i]) == d_subj

    from src.evaluation.maestro_evaluator import Evaluator
    from src.models.maestro_classification import AADModel

    model = AADModel(mode="eeg")
    ev_c = Evaluator(model, batches, torch.device("cpu")).battery(n_shuffle=3, seed=7)["contribution"]
    fast_c = mod._fast_val_contribution(model, gpu_t, n_shuffle=3, seed=7)
    assert abs(ev_c - fast_c) <= 1e-5
