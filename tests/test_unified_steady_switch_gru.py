"""Tests for scripts/96_unified_steady_switch_gru.py."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import sys
import tempfile

import numpy as np
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.models.causal_switch_gru import CausalSwitchGRUHead
from src.models.cross_modal_dynamic_aad import CrossModalDynamicAADNet
from src.preprocessing.candidate_relative_geometry import MAESTRO_SPEAKER_AZIMUTH_DEG


def _load_s96():
    spec = importlib.util.spec_from_file_location("s96", REPO_ROOT / "scripts" / "96_unified_steady_switch_gru.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["s96"] = mod
    spec.loader.exec_module(mod)
    return mod


def test_randomized_switch_trajectory_generation() -> None:
    s96 = _load_s96()
    device = torch.device("cpu")
    gen = torch.Generator(device=device).manual_seed(123)

    h_sw, turn_dur = s96.sample_switch_params(64, device=device, generator=gen)
    assert h_sw.shape == (64,)
    assert h_sw.dtype == torch.long
    assert int(h_sw.min().item()) >= 10
    assert int(h_sw.max().item()) <= 50
    assert int(h_sw.unique().numel()) > 1

    assert turn_dur.shape == (64,)
    assert turn_dur.dtype == torch.float32
    assert float(turn_dur.min().item()) >= 0.8
    assert float(turn_dur.max().item()) <= 2.2
    assert float(turn_dur.std().item()) > 0.05

    bsz = 6
    x_a = torch.randn(bsz, 60, 4, 9)
    x_b = torch.randn(bsz, 60, 4, 9)
    y_a = torch.tensor([0, 1, 2, 3, 0, 1], dtype=torch.long)
    y_b = torch.tensor([2, 3, 0, 1, 0, 2], dtype=torch.long)  # idx 4 has y_a == y_b
    h_sw_sub = torch.tensor([10, 18, 25, 35, 42, 50], dtype=torch.long)
    td_sub = torch.tensor([0.8, 1.1, 1.4, 1.7, 2.0, 2.2], dtype=torch.float32)
    az_rad = torch.deg2rad(torch.tensor(MAESTRO_SPEAKER_AZIMUTH_DEG, dtype=torch.float32))

    x_traj, y_hops, sw_tgt, ce_w = s96.make_randomized_spliced_trajectories(
        x_a, y_a, x_b, y_b, h_sw_sub, az_rad, turn_dur_sec=td_sub
    )
    assert x_traj.shape == (bsz, 60, 4, 9)
    assert y_hops.shape == (bsz, 60)
    assert sw_tgt.shape == (bsz, 60)
    assert ce_w.shape == (bsz, 60)
    assert torch.isfinite(x_traj).all()

    for i in range(bsz):
        h0 = int(h_sw_sub[i].item())
        assert bool((y_hops[i, :h0] == y_a[i]).all())
        assert bool((y_hops[i, h0:] == y_b[i]).all())
        if y_a[i] != y_b[i]:
            assert bool((sw_tgt[i, h0 : h0 + 5] == 1.0).all())
            assert bool((ce_w[i, h0 : h0 + 5] == 3.0).all())
            assert float(sw_tgt[i, :h0].sum().item()) == 0.0
            assert float(sw_tgt[i, h0 + 5 :].sum().item()) == 0.0
        else:
            assert float(sw_tgt[i].sum().item()) == 0.0
            assert bool((ce_w[i] == 1.0).all())


def test_steady_kl_distillation_loss_and_backward() -> None:
    s96 = _load_s96()
    torch.manual_seed(7)
    model = CausalSwitchGRUHead()
    x_steady = torch.randn(4, 60, 4, 9)
    z_v2 = torch.randn(4, 60, 4)

    out = model.forward_sequence(x_steady)
    z_gru = out["logits"]

    # Zero KL when student == teacher
    kl_zero = s96.steady_kl_distillation_loss(z_v2.clone().requires_grad_(True), z_v2, temperature=1.5, lambda_kl=1.0)
    assert float(kl_zero.item()) < 1e-6

    # Exact formula check
    temp = 1.5
    lam = 1.25
    kl_loss = s96.steady_kl_distillation_loss(z_gru, z_v2, temperature=temp, lambda_kl=lam)
    expected = lam * (temp ** 2) * F.kl_div(
        F.log_softmax(z_gru / temp, dim=-1),
        F.softmax(z_v2 / temp, dim=-1),
        reduction="batchmean",
    )
    torch.testing.assert_close(kl_loss, expected, atol=1e-6, rtol=1e-6)

    # Masked KL finite check
    cmask = torch.tensor(
        [
            [True, True, False, False],
            [True, True, True, False],
            [True, False, True, True],
            [True, True, True, True],
        ]
    )
    out_m = model.forward_sequence(x_steady, cand_mask=cmask)
    kl_masked = s96.steady_kl_distillation_loss(
        out_m["logits"], z_v2, temperature=1.5, lambda_kl=1.0, cand_mask=cmask
    )
    assert torch.isfinite(kl_masked)

    # Backward pass updates GRU + SetAttention + logit_head
    y_hops = torch.randint(0, 4, (4, 60))
    ce_loss = F.cross_entropy(out["logits"].reshape(-1, 4), y_hops.reshape(-1))
    sw_loss = F.binary_cross_entropy_with_logits(out["switch_logit"], torch.zeros(4, 60))
    total = ce_loss + 0.5 * sw_loss + kl_loss
    total.backward()

    grad_norms = [p.grad.abs().sum().item() for p in model.parameters() if p.grad is not None]
    assert len(grad_norms) > 0
    assert sum(grad_norms) > 0.0


def test_unified_checkpoint_saving_loading_and_cli_smoke() -> None:
    s96 = _load_s96()
    rng = np.random.default_rng(19)
    n = 80  # 4 subjects x 4 trials x 5 windows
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
        tmp_p = Path(tmp)
        mh = tmp_p / "mh.npz"
        oof = tmp_p / "oof.npz"
        imu = tmp_p / "imu.npz"
        gaze = tmp_p / "gaze.npz"
        mf = tmp_p / "manifest.json"
        cm_dir = tmp_p / "cm_ckpts"
        out = tmp_p / "out"
        cm_dir.mkdir(parents=True, exist_ok=True)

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

        # Save a synthetic frozen V2 CrossModalDynamicAADNet teacher checkpoint for fold 0
        teacher = CrossModalDynamicAADNet(rel_dim=14, rel_seq_ch=11, imu_rel_seq_ch=8, use_switch_head=True)
        torch.save(teacher.state_dict(), cm_dir / "crossmodal_mh_s42_fold0.pt")

        rc = s96.main(
            [
                "--mh-oof", str(mh),
                "--oof-npz", str(oof),
                "--manifest", str(mf),
                "--imu-npz", str(imu),
                "--gaze-npz", str(gaze),
                "--cm-ckpt-dir", str(cm_dir),
                "--cm-seeds", "42",
                "--out-dir", str(out),
                "--lambda-kl", "1.0",
                "--kl-temp", "1.5",
                "--smoke",
            ]
        )
        assert rc == 0

        ckpt_path = out / "checkpoints" / "gru_unified_s42_fold0.pt"
        summary_path = out / "unified_gru_summary.json"
        assert ckpt_path.is_file()
        assert summary_path.is_file()

        loaded = CausalSwitchGRUHead()
        sd = torch.load(str(ckpt_path), map_location="cpu", weights_only=True)
        loaded.load_state_dict(sd, strict=True)
        loaded.eval()
        with torch.no_grad():
            probe_out = loaded.forward_sequence(torch.randn(2, 10, 4, 9))
        assert probe_out["logits"].shape == (2, 10, 4)

        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        assert summary["used_cm_teacher"] is True
        assert summary["lambda_kl"] == 1.0
        assert summary["kl_temp"] == 1.5
        assert summary["h_switch_range"] == [10, 50]
        assert summary["turn_dur_range_sec"] == [0.8, 2.2]
        metrics = summary["metrics"]
        for key in (
            "acc_4way_hop",
            "acc_2way_hop",
            "acc_4way_30s",
            "acc_2way_30s",
            "steady_false_alarm_rate",
            "switch_2_5s_post_4way",
            "switch_2_5s_post_2way",
            "switch_det_f1",
        ):
            assert key in metrics
            assert np.isfinite(metrics[key])
