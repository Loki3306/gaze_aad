"""Tests for V3RichLatentUnifiedNet and scripts/99_v3_unified_multimodal_train.py."""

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

from src.models.cross_modal_dynamic_aad import CrossModalDynamicAADNet
from src.models.v3_unified_multimodal import (
    V3_DOA_CONF_INDEX,
    V3_EEG_FEAT_INDICES,
    V3_GAZE_FEAT_INDICES,
    V3_GAZE_IMU_FEAT_INDICES,
    V3_HOP_FEATURE_DIM,
    V3_HOP_FEATURE_NAMES,
    V3_IMU_FEAT_INDICES,
    V3RichLatentUnifiedNet,
    apply_v3_modality_dropout,
    build_v3_hop_features_from_cache,
    build_v3_single_hop_features,
    sigmoid_focal_loss,
)
from src.preprocessing.candidate_relative_geometry import (
    MAESTRO_SPEAKER_AZIMUTH_DEG,
    azimuth_deg_to_head_unit_vec,
)


def _load_s99():
    spec = importlib.util.spec_from_file_location("s99", REPO_ROOT / "scripts" / "99_v3_unified_multimodal_train.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["s99"] = mod
    spec.loader.exec_module(mod)
    return mod


def test_parameter_count_and_strict_causality() -> None:
    assert V3_HOP_FEATURE_DIM == 26
    assert len(V3_HOP_FEATURE_NAMES) == 26
    torch.manual_seed(0)
    model = V3RichLatentUnifiedNet().eval()
    n_params = sum(p.numel() for p in model.parameters())
    assert 95_000 <= n_params <= 125_000, f"Expected ~110k params, got {n_params}"

    x1 = torch.randn(2, 12, 4, V3_HOP_FEATURE_DIM)
    x2 = x1.clone()
    x2[:, 7:, :, :] = torch.randn(2, 5, 4, V3_HOP_FEATURE_DIM) * 5.0

    with torch.no_grad():
        o1 = model.forward_sequence(x1)
        o2 = model.forward_sequence(x2)
    torch.testing.assert_close(o1["logits"][:, :7], o2["logits"][:, :7], atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(o1["switch_prob"][:, :7], o2["switch_prob"][:, :7], atol=1e-6, rtol=1e-6)


def test_forward_sequence_vs_step_equivalence() -> None:
    torch.manual_seed(3)
    model = V3RichLatentUnifiedNet().eval()
    bsz, t_hops, k = 3, 16, 4
    x = torch.randn(bsz, t_hops, k, V3_HOP_FEATURE_DIM)
    mask = torch.tensor(
        [
            [True, True, True, True],
            [True, False, True, False],
            [False, True, True, True],
        ]
    )

    for cm in (None, mask):
        with torch.no_grad():
            seq_out = model.forward_sequence(x, cand_mask=cm)
            h = None
            step_logits, step_probs, step_sw_lg, step_sw_p = [], [], [], []
            for t in range(t_hops):
                out_t, h = model.step(x[:, t], h_prev=h, cand_mask=cm)
                step_logits.append(out_t["logits"])
                step_probs.append(out_t["probs"])
                step_sw_lg.append(out_t["switch_logit"])
                step_sw_p.append(out_t["switch_prob"])

        diff_lg = float((torch.stack(step_logits, dim=1) - seq_out["logits"]).abs().max().item())
        diff_pr = float((torch.stack(step_probs, dim=1) - seq_out["probs"]).abs().max().item())
        diff_sl = float((torch.stack(step_sw_lg, dim=1) - seq_out["switch_logit"]).abs().max().item())
        diff_sp = float((torch.stack(step_sw_p, dim=1) - seq_out["switch_prob"]).abs().max().item())
        assert max(diff_lg, diff_pr, diff_sl, diff_sp) < 1e-5


def test_candidate_permutation_equivariance_and_mask_invariance() -> None:
    torch.manual_seed(5)
    model = V3RichLatentUnifiedNet().eval()
    x = torch.randn(2, 10, 4, V3_HOP_FEATURE_DIM)
    mask = torch.tensor([[True, True, True, False], [True, False, True, True]])
    perm = torch.tensor([2, 0, 3, 1], dtype=torch.long)

    with torch.no_grad():
        o1 = model.forward_sequence(x, cand_mask=mask)
        o2 = model.forward_sequence(x[:, :, perm, :], cand_mask=mask[:, perm])

        # Also check online step permutation equivariance
        h1 = h2 = None
        for t in range(4):
            s1, h1 = model.step(x[:, t], h_prev=h1, cand_mask=mask)
            s2, h2 = model.step(x[:, t, perm, :], h_prev=h2, cand_mask=mask[:, perm])
        torch.testing.assert_close(s2["logits"], s1["logits"][:, perm], atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(s2["probs"], s1["probs"][:, perm], atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(s2["switch_logit"], s1["switch_logit"], atol=1e-5, rtol=1e-5)

    torch.testing.assert_close(o2["logits"], o1["logits"][:, :, perm], atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(o2["probs"], o1["probs"][:, :, perm], atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(o2["switch_logit"], o1["switch_logit"], atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(o2["switch_prob"], o1["switch_prob"], atol=1e-5, rtol=1e-5)

    # Mask invariance K=2 vs K=4 with garbage in inactive slots
    x_k2 = torch.randn(2, 8, 2, V3_HOP_FEATURE_DIM)
    x_k4 = torch.randn(2, 8, 4, V3_HOP_FEATURE_DIM) * 10.0
    x_k4[:, :, 1, :] = x_k2[:, :, 0, :]
    x_k4[:, :, 3, :] = x_k2[:, :, 1, :]
    mask_k4 = torch.tensor([[False, True, False, True], [False, True, False, True]])

    with torch.no_grad():
        ok2 = model.forward_sequence(x_k2, cand_mask=None)
        ok4 = model.forward_sequence(x_k4, cand_mask=mask_k4)
    torch.testing.assert_close(ok4["logits"][:, :, [1, 3]], ok2["logits"], atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(ok4["probs"][:, :, [1, 3]], ok2["probs"], atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(ok4["switch_logit"], ok2["switch_logit"], atol=1e-5, rtol=1e-5)
    assert float(ok4["probs"][:, :, [0, 2]].abs().max().item()) == 0.0


def test_feature_builders_shape_and_equivariance() -> None:
    torch.manual_seed(9)
    bsz, t_buf, k = 2, 128, 4
    c_dirs = torch.from_numpy(azimuth_deg_to_head_unit_vec(np.array(MAESTRO_SPEAKER_AZIMUTH_DEG, dtype=np.float32)))
    c_dirs = c_dirs.unsqueeze(0).expand(bsz, k, 3)

    g_raw = torch.randn(bsz, t_buf, 3)
    g_dir = g_raw / torch.linalg.norm(g_raw, dim=-1, keepdim=True).clamp(min=1e-6)
    g_val = torch.ones(bsz, t_buf)
    doa_c = torch.ones(bsz, k)
    ig = torch.randn(bsz, t_buf, 3) * 0.2
    ia = torch.randn(bsz, t_buf, 3) * 0.1
    iv = torch.ones(bsz, t_buf)
    ry = torch.cumsum(ig[:, :, 1] / 64.0, dim=1)
    e2 = torch.randn(bsz, k)
    e5 = torch.randn(bsz, k)
    e10 = torch.randn(bsz, k)

    f1 = build_v3_single_hop_features(
        s_ea_2s=e2,
        s_ea_5s=e5,
        s_ea_10s=e10,
        gaze_dir_head=g_dir,
        gaze_valid=g_val,
        cand_dir_head=c_dirs,
        doa_conf=doa_c,
        imu_gyro_head=ig,
        imu_acc_head=ia,
        imu_valid=iv,
        imu_rel_yaw=ry,
    )
    assert f1.shape == (bsz, k, V3_HOP_FEATURE_DIM)
    assert torch.isfinite(f1).all()

    perm = torch.tensor([3, 1, 0, 2], dtype=torch.long)
    f2 = build_v3_single_hop_features(
        s_ea_2s=e2[:, perm],
        s_ea_5s=e5[:, perm],
        s_ea_10s=e10[:, perm],
        gaze_dir_head=g_dir,
        gaze_valid=g_val,
        cand_dir_head=c_dirs[:, perm],
        doa_conf=doa_c[:, perm],
        imu_gyro_head=ig,
        imu_acc_head=ia,
        imu_valid=iv,
        imu_rel_yaw=ry,
    )
    torch.testing.assert_close(f2, f1[:, perm, :], atol=1e-5, rtol=1e-5)

    # Cache builder check
    rng = np.random.default_rng(11)
    n = 4
    ea_np = {
        128: rng.normal(size=(n, 4)).astype(np.float32),
        320: rng.normal(size=(n, 4)).astype(np.float32),
        640: rng.normal(size=(n, 4)).astype(np.float32),
    }
    seq_c = rng.normal(size=(n, 640, 16)).astype(np.float32)
    imu_s = (rng.normal(size=(n, 640, 8)) * 0.1).astype(np.float32)
    imu_f = (rng.normal(size=(n, 640, 10)) * 0.05).astype(np.float32)
    has_imu = np.ones(n, dtype=bool)
    cached = build_v3_hop_features_from_cache(ea_np, seq_c, imu_s, imu_f, has_imu, validate_linear_acc=False)
    assert cached.shape == (n, 20, 4, V3_HOP_FEATURE_DIM)
    assert np.isfinite(cached).all()


def test_sigmoid_focal_loss_positivity_and_gradients() -> None:
    logits = torch.tensor([[0.2, -1.5, 2.0, -0.3]], dtype=torch.float32, requires_grad=True)
    targets = torch.tensor([[1.0, 0.0, 1.0, 0.0]], dtype=torch.float32)

    loss = sigmoid_focal_loss(logits, targets, alpha=0.75, gamma=2.0, pos_weight=8.0)
    assert loss.ndim == 0
    assert float(loss.item()) > 0.0
    assert torch.isfinite(loss)

    loss.backward()
    assert logits.grad is not None
    assert torch.isfinite(logits.grad).all()
    assert float(logits.grad.abs().sum().item()) > 0.0
    # Positive targets with logit < +inf get negative grad (pushing logit up); negatives get positive grad
    assert float(logits.grad[0, 0].item()) < 0.0
    assert float(logits.grad[0, 1].item()) > 0.0


def test_modality_dropout_zeroing_and_remaining_survival() -> None:
    torch.manual_seed(13)
    x = torch.randn(4, 10, 4, V3_HOP_FEATURE_DIM) + 2.0

    # 1. Drop EEG only -> EEG zeroed, Gaze & IMU & DOA survive intact
    x_no_eeg = apply_v3_modality_dropout(x, p_eeg=1.0, p_gaze=0.0, p_imu=0.0)
    assert float(x_no_eeg[..., list(V3_EEG_FEAT_INDICES)].abs().max().item()) == 0.0
    surv_non_eeg = list(V3_GAZE_FEAT_INDICES) + list(V3_IMU_FEAT_INDICES) + list(V3_GAZE_IMU_FEAT_INDICES) + [V3_DOA_CONF_INDEX]
    torch.testing.assert_close(x_no_eeg[..., surv_non_eeg], x[..., surv_non_eeg])

    # 2. Drop Gaze only -> Gaze + Gaze/IMU interaction zeroed, EEG + pure IMU + DOA survive intact
    x_no_gaze = apply_v3_modality_dropout(x, p_eeg=0.0, p_gaze=1.0, p_imu=0.0)
    assert float(x_no_gaze[..., list(V3_GAZE_FEAT_INDICES)].abs().max().item()) == 0.0
    assert float(x_no_gaze[..., list(V3_GAZE_IMU_FEAT_INDICES)].abs().max().item()) == 0.0
    surv_non_gaze = list(V3_EEG_FEAT_INDICES) + list(V3_IMU_FEAT_INDICES) + [V3_DOA_CONF_INDEX]
    torch.testing.assert_close(x_no_gaze[..., surv_non_gaze], x[..., surv_non_gaze])

    # 3. Drop IMU only -> IMU + Gaze/IMU interaction zeroed, EEG + pure Gaze + DOA survive intact
    x_no_imu = apply_v3_modality_dropout(x, p_eeg=0.0, p_gaze=0.0, p_imu=1.0)
    assert float(x_no_imu[..., list(V3_IMU_FEAT_INDICES)].abs().max().item()) == 0.0
    assert float(x_no_imu[..., list(V3_GAZE_IMU_FEAT_INDICES)].abs().max().item()) == 0.0
    surv_non_imu = list(V3_EEG_FEAT_INDICES) + list(V3_GAZE_FEAT_INDICES) + [V3_DOA_CONF_INDEX]
    torch.testing.assert_close(x_no_imu[..., surv_non_imu], x[..., surv_non_imu])

    # 4. Input tensor is never mutated in-place; stochastic guard never blinds all 3 simultaneously
    x_all = apply_v3_modality_dropout(
        torch.ones(32, 4, 4, V3_HOP_FEATURE_DIM),
        p_eeg=1.0,
        p_gaze=1.0,
        p_imu=1.0,
        generator=torch.Generator().manual_seed(42),
    )
    assert float(x_all[..., list(V3_EEG_FEAT_INDICES)].abs().min().item()) == 1.0


def test_trainer_smoke_cli_loto_and_loso() -> None:
    s99 = _load_s99()
    rng = np.random.default_rng(23)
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

        teacher = CrossModalDynamicAADNet(rel_dim=14, rel_seq_ch=11, imu_rel_seq_ch=8, use_switch_head=True)
        torch.save(teacher.state_dict(), cm_dir / "crossmodal_mh_s42_fold0.pt")

        rc = s99.main(
            [
                "--mh-oof", str(mh),
                "--oof-npz", str(oof),
                "--manifest", str(mf),
                "--imu-npz", str(imu),
                "--gaze-npz", str(gaze),
                "--cm-ckpt-dir", str(cm_dir),
                "--cm-seeds", "42",
                "--regime", "both",
                "--out-dir", str(out),
                "--smoke",
            ]
        )
        assert rc == 0

        ckpt_path = out / "checkpoints" / "v3_unified_s42_fold0.pt"
        loso_ckpt_path = out / "checkpoints" / "loso" / "v3_unified_s42_fold0.pt"
        summary_path = out / "v3_unified_summary.json"
        assert ckpt_path.is_file()
        assert loso_ckpt_path.is_file()
        assert summary_path.is_file()

        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        assert summary["model"] == "V3RichLatentUnifiedNet"
        assert summary["feature_dim"] == V3_HOP_FEATURE_DIM
        assert summary["used_cm_teacher"] is True
        assert "loto" in summary["regimes"]
        assert "loso" in summary["regimes"]
        for key in ("acc_4way_hop", "acc_4way_30s", "switch_2_5s_post_4way", "switch_det_f1"):
            assert key in summary["metrics"]

        reloaded = V3RichLatentUnifiedNet()
        reloaded.load_state_dict(torch.load(str(ckpt_path), map_location="cpu", weights_only=True))
        reloaded.eval()
        with torch.no_grad():
            o = reloaded.forward_sequence(torch.randn(2, 10, 4, V3_HOP_FEATURE_DIM))
        assert o["logits"].shape == (2, 10, 4)
