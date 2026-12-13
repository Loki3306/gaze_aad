"""Unit test for merging multiple H1b-Causal v2 seed logit exports with different slot permutations."""
from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_merge_seed_dirs_handles_permuted_slots(tmp_path: Path):
    spec = importlib.util.spec_from_file_location("script53", REPO_ROOT / "scripts" / "53_merge_h1b_seed_logits.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    rng = np.random.default_rng(0)
    d1, d2, dout = tmp_path / "s1", tmp_path / "s2", tmp_path / "out"
    d1.mkdir(); d2.mkdir()

    for f in range(5):
        n_cal, n_te = 20, 25
        n = n_cal + n_te
        gi = np.arange(n, dtype=np.int64) + f * 100
        sp = np.array(["calibration"] * n_cal + ["outer_test"] * n_te)
        y_spk = np.arange(n, dtype=np.int64) % 4
        canon1 = np.zeros((n, 4), dtype=np.float32)
        canon2 = np.zeros((n, 4), dtype=np.float32)
        canon1[np.arange(n), y_spk] = 2.0
        canon2[np.arange(n), y_spk] = 4.0

        p1 = np.tile(np.array([0, 1, 2, 3], dtype=np.int64), (n, 1))
        p2 = np.tile(np.array([3, 2, 1, 0], dtype=np.int64), (n, 1))
        ts1 = np.array([int(np.where(p1[i] == y_spk[i])[0][0]) for i in range(n)], dtype=np.int64)
        ts2 = np.array([int(np.where(p2[i] == y_spk[i])[0][0]) for i in range(n)], dtype=np.int64)
        lg1 = canon1[np.arange(n)[:, None], p1]
        lg2 = canon2[np.arange(n)[:, None], p2]

        np.savez(d1 / f"h1b_fold_{f:02d}_logits.npz", logits=lg1, true_slot=ts1, spk_of_slot=p1, window_index=gi, split=sp)
        np.savez(d2 / f"h1b_fold_{f:02d}_logits.npz", logits=lg2, true_slot=ts2, spk_of_slot=p2, window_index=gi, split=sp)

    res = mod.merge_seed_dirs([d1, d2], dout, prefix="h1b_ens")
    assert res["ens_10s"] == 1.0
    assert res["ens_30s"] == 1.0
    z = np.load(dout / "h1b_ens_fold_00_logits.npz", allow_pickle=True)
    # Average of 2.0 and 4.0 on true speaker slot must equal exact 3.0
    true_vals = z["logits"][np.arange(len(z["true_slot"])), z["true_slot"]]
    assert np.allclose(true_vals, 3.0, atol=1e-5)


def test_merge_seed_dirs_rejects_mismatched_calibration_by_default(tmp_path: Path):
    import pytest

    spec = importlib.util.spec_from_file_location("script53_mis", REPO_ROOT / "scripts" / "53_merge_h1b_seed_logits.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    d1, d2, dout = tmp_path / "s1", tmp_path / "s2", tmp_path / "out"
    d1.mkdir()
    d2.mkdir()
    for f in range(5):
        n_cal, n_te = 20, 25
        n = n_cal + n_te
        gi1 = np.arange(n, dtype=np.int64) + f * 200
        gi2 = gi1.copy()
        gi2[:n_cal] += 50  # Different inner calibration window indices
        sp = np.array(["calibration"] * n_cal + ["outer_test"] * n_te)
        p = np.tile(np.array([0, 1, 2, 3], dtype=np.int64), (n, 1))
        ts = np.arange(n, dtype=np.int64) % 4
        lg = np.zeros((n, 4), dtype=np.float32)
        lg[np.arange(n), ts] = 2.0
        np.savez(d1 / f"h1b_fold_{f:02d}_logits.npz", logits=lg, true_slot=ts, spk_of_slot=p, window_index=gi1, split=sp)
        np.savez(d2 / f"h1b_fold_{f:02d}_logits.npz", logits=lg, true_slot=ts, spk_of_slot=p, window_index=gi2, split=sp)

    with pytest.raises(ValueError, match="calibration window_index mismatch"):
        mod.merge_seed_dirs([d1, d2], dout, prefix="h1b_ens", allow_mismatched_cal=False)

    res_exp = mod.merge_seed_dirs([d1, d2], dout, prefix="h1b_ens", allow_mismatched_cal=True)
    assert res_exp["ens_10s"] == 1.0
