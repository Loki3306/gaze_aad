"""Tests for CausalSwitchGRUHead and scripts/94_causal_gru_sequence_switcher.py."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import sys
import tempfile

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.models.causal_switch_gru import CAUSAL_SWITCH_GRU_FEATURES, CausalSwitchGRUHead


def test_parameter_count_and_strict_causality() -> None:
    torch.manual_seed(0)
    model = CausalSwitchGRUHead().eval()
    n_params = sum(p.numel() for p in model.parameters())
    assert 15_000 <= n_params <= 40_000, f"Expected ~25k params, got {n_params}"
    assert len(CAUSAL_SWITCH_GRU_FEATURES) == 9

    x1 = torch.randn(2, 12, 4, 9)
    x2 = x1.clone()
    x2[:, 7:, :, :] = torch.randn(2, 5, 4, 9) * 5.0

    with torch.no_grad():
        o1 = model.forward_sequence(x1)
        o2 = model.forward_sequence(x2)
    torch.testing.assert_close(o1["logits"][:, :7], o2["logits"][:, :7], atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(o1["switch_prob"][:, :7], o2["switch_prob"][:, :7], atol=1e-6, rtol=1e-6)


def test_candidate_permutation_equivariance() -> None:
    torch.manual_seed(1)
    model = CausalSwitchGRUHead().eval()
    x = torch.randn(2, 10, 4, 9)
    mask = torch.tensor([[True, True, True, False], [True, False, True, True]])
    perm = torch.tensor([2, 0, 3, 1], dtype=torch.long)

    with torch.no_grad():
        o1 = model.forward_sequence(x, cand_mask=mask)
        o2 = model.forward_sequence(x[:, :, perm, :], cand_mask=mask[:, perm])

    torch.testing.assert_close(o2["logits"], o1["logits"][:, :, perm], atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(o2["probs"], o1["probs"][:, :, perm], atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(o2["switch_logit"], o1["switch_logit"], atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(o2["switch_prob"], o1["switch_prob"], atol=1e-5, rtol=1e-5)


def test_cand_mask_invariance_k2_vs_k4() -> None:
    torch.manual_seed(2)
    model = CausalSwitchGRUHead().eval()
    x_k2 = torch.randn(2, 8, 2, 9)

    x_k4 = torch.randn(2, 8, 4, 9) * 10.0  # garbage in inactive slots
    x_k4[:, :, 1, :] = x_k2[:, :, 0, :]
    x_k4[:, :, 3, :] = x_k2[:, :, 1, :]
    mask_k4 = torch.tensor([[False, True, False, True], [False, True, False, True]])

    with torch.no_grad():
        o2 = model.forward_sequence(x_k2, cand_mask=None)
        o4 = model.forward_sequence(x_k4, cand_mask=mask_k4)

    torch.testing.assert_close(o4["logits"][:, :, [1, 3]], o2["logits"], atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(o4["probs"][:, :, [1, 3]], o2["probs"], atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(o4["switch_logit"], o2["switch_logit"], atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(o4["switch_prob"], o2["switch_prob"], atol=1e-5, rtol=1e-5)
    assert float(o4["probs"][:, :, [0, 2]].abs().max().item()) == 0.0


def test_step_vs_forward_sequence_equivalence() -> None:
    torch.manual_seed(3)
    model = CausalSwitchGRUHead().eval()
    bsz, t_hops, k = 3, 15, 4
    x = torch.randn(bsz, t_hops, k, 9)
    mask = torch.tensor(
        [
            [True, True, True, True],
            [True, False, True, False],
            [False, True, True, True],
        ]
    )

    with torch.no_grad():
        seq_out = model.forward_sequence(x, cand_mask=mask)
        h = None
        step_logits, step_probs, step_sw_lg, step_sw_p = [], [], [], []
        for t in range(t_hops):
            out_t, h = model.step(x[:, t], h_prev=h, cand_mask=mask)
            step_logits.append(out_t["logits"])
            step_probs.append(out_t["probs"])
            step_sw_lg.append(out_t["switch_logit"])
            step_sw_p.append(out_t["switch_prob"])

    torch.testing.assert_close(torch.stack(step_logits, dim=1), seq_out["logits"], atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(torch.stack(step_probs, dim=1), seq_out["probs"], atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(torch.stack(step_sw_lg, dim=1), seq_out["switch_logit"], atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(torch.stack(step_sw_p, dim=1), seq_out["switch_prob"], atol=1e-5, rtol=1e-5)


def test_script94_smoke_cli() -> None:
    spec = importlib.util.spec_from_file_location("s94", REPO_ROOT / "scripts" / "94_causal_gru_sequence_switcher.py")
    assert spec is not None and spec.loader is not None
    s94 = importlib.util.module_from_spec(spec)
    sys.modules["s94"] = s94
    spec.loader.exec_module(s94)

    rng = np.random.default_rng(17)
    # 4 subjects x 4 trials x 5 windows = 80 windows
    n = 80
    subjects = np.repeat(np.array([1, 2, 3, 4]), 20)
    trial_ids = np.tile(np.repeat(np.arange(4), 5), 4)
    y = np.tile(np.repeat(np.array([0, 1, 2, 3]), 5), 4).astype(np.int64)

    f0 = {
        "fold": 0,
        "train_gidx": np.where(np.isin(trial_ids, [0, 1, 2]))[0].tolist(),
        "inner_val_gidx": np.where((trial_ids == 3) & (subjects <= 2))[0].tolist(),
        "outer_test_gidx": np.where((trial_ids == 3) & (subjects > 2))[0].tolist(),
    }

    with tempfile.TemporaryDirectory() as tmp:
        mh = Path(tmp) / "mh.npz"
        oof = Path(tmp) / "oof.npz"
        imu = Path(tmp) / "imu.npz"
        gaze = Path(tmp) / "gaze.npz"
        mf = Path(tmp) / "manifest.json"
        out = Path(tmp) / "out"

        np.savez(
            mh,
            ea_128=rng.normal(size=(n, 4)).astype(np.float32),
            ea_320=rng.normal(size=(n, 4)).astype(np.float32),
            ea_640=rng.normal(size=(n, 4)).astype(np.float32),
        )
        np.savez(oof, y_all=y, subjects=subjects, trial_ids=trial_ids)
        np.savez(
            imu,
            slow=(rng.normal(size=(n, 640, 8)) * 0.1).astype(np.float32),
            fast=(rng.normal(size=(n, 640, 10)) * 0.05).astype(np.float32),
            has_imu=np.ones(n, dtype=bool),
        )
        np.savez(gaze, seq_causal=rng.normal(size=(n, 640, 16)).astype(np.float32))
        mf.write_text(json.dumps({"folds": [f0]}), encoding="utf-8")

        rc = s94.main(
            [
                "--mh-oof", str(mh),
                "--oof-npz", str(oof),
                "--manifest", str(mf),
                "--imu-npz", str(imu),
                "--gaze-npz", str(gaze),
                "--out-dir", str(out),
                "--smoke",
            ]
        )
        assert rc == 0
        ckpt = out / "checkpoints" / "gru_sw_s42_fold0.pt"
        summary_path = out / "gru_switch_summary.json"
        assert ckpt.is_file(), f"Missing checkpoint {ckpt}"
        assert summary_path.is_file(), f"Missing summary {summary_path}"

        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        assert summary["model"] == "CausalSwitchGRUHead"
        assert len(summary["features"]) == 9
        assert "switch_2_5s_post_4way" in summary["metrics"]
        assert "acc_4way_30s" in summary["metrics"]
