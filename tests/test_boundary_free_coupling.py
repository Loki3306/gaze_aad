"""Unit and CPU smoke tests for CONF-004 boundary-free centre-cropped coupling."""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.evaluation.boundary_free_coupling import (
    compute_confusion_matrix_rows,
    compute_file_sha256,
    crop_modalities_for_coupling,
    evaluate_boundary_free_conditions,
    verify_pooled_fold_consistency,
)
from src.evaluation.temporal_artifact_analysis import (
    inspect_dilated_encoder_layers,
    make_temporally_constant,
    score_coupling_stable,
    stable_pearson_corr,
)
from src.models.maestro_classification import CouplingHead
from src.models.wave1_aad import Wave1AADModel


def _load_script23():
    p = REPO_ROOT / "scripts" / "23_run_conf004_boundary_free.py"
    spec = importlib.util.spec_from_file_location("conf004_boundary_free_23", p)
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(mod)
    return mod


def test_crop_indices_alignment_and_578_length():
    n_t = 640
    rf = 63
    t_idx = torch.arange(n_t, dtype=torch.float32).view(1, n_t, 1).repeat(2, 1, 8)
    aud = [t_idx.clone() for _ in range(4)]

    b_c, a_c, bw = crop_modalities_for_coupling(t_idx, aud, receptive_field=rf)
    assert bw == 31
    assert b_c.shape == (2, 578, 8)
    assert float(b_c[0, 0, 0].item()) == 31.0
    assert float(b_c[0, -1, 0].item()) == 608.0
    for ak_c in a_c:
        assert torch.equal(ak_c, b_c)

    # Temporal mismatch must fail loudly
    bad_aud = [torch.zeros(2, 600, 8), *aud[1:]]
    with pytest.raises(AssertionError, match="Temporal length mismatch"):
        crop_modalities_for_coupling(t_idx, bad_aud, receptive_field=rf)


def test_stable_pearson_zero_on_constant_and_matches_coupling_head():
    torch.manual_seed(3)
    head = CouplingHead(d_common=16, init_tau=0.01)

    # Constant tensor (including non-dyadic 0.3 at T=640) -> exact 0.0
    b_const = make_temporally_constant(torch.full((4, 640, 16), 0.3))
    audio = [torch.randn(4, 640, 16) for _ in range(4)]
    for ak in audio:
        c_stb = stable_pearson_corr(b_const, ak)
        assert float(c_stb.abs().max().item()) == 0.0

    sc = score_coupling_stable(head, b_const, audio, np.array([0, 1, 2, 3]))
    assert float(np.max(np.abs(sc["couple_logits"]))) == 0.0
    assert sc["coupling_only_acc"] == pytest.approx(0.25)

    # Non-constant ordinary embeddings -> matches CouplingHead.corr within 1e-5
    b_real = torch.randn(6, 578, 16)
    a_real = torch.randn(6, 578, 16)
    c_ref = head.corr(b_real, a_real).double()
    c_stb = stable_pearson_corr(b_real, a_real)
    assert float((c_stb - c_ref).abs().max().item()) <= 1e-5


def test_pooled_fold_consistency_verification():
    fold_accs = [0.25, 0.50]
    fold_weights = [4, 8]
    preds = np.array([0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3])
    labels = np.array([0, 0, 0, 0, 0, 1, 2, 3, 1, 2, 3, 0])
    # Fold 0: 1/4 = 0.25; Fold 1: 4/8 = 0.50; Pooled: 5/12 = 0.416666...
    acc = verify_pooled_fold_consistency(fold_accs, fold_weights, preds, labels, "test_cond")
    assert acc == pytest.approx(5.0 / 12.0)

    with pytest.raises(AssertionError, match="mismatch"):
        verify_pooled_fold_consistency([0.30, 0.50], fold_weights, preds, labels, "bad_cond")


def test_layerwise_cumulative_receptive_fields():
    model = Wave1AADModel(n_eeg_ch=6)
    x_r = torch.randn(2, 128, 6)
    x_z = torch.zeros_like(x_r)
    rows, _ = inspect_dilated_encoder_layers(
        model.e0_base.encoders["eeg"],
        x_r,
        x_z,
        proj=model.e0_base.projs["eeg"],
        modality_name="eeg",
    )
    by_name = {f"{r['layer_name']}:{r['stage']}": r for r in rows}
    assert by_name["spatial_conv_1x1:post_spatial_conv"]["cumulative_rf"] == 1
    assert by_name["spatial_conv_1x1:post_spatial_conv"]["local_boundary_width"] == 0
    assert by_name["dilated_conv_0_d1:post_act"]["cumulative_rf"] == 3
    assert by_name["dilated_conv_0_d1:post_act"]["local_boundary_width"] == 1
    assert by_name["dilated_conv_1_d2:post_act"]["cumulative_rf"] == 7
    assert by_name["dilated_conv_1_d2:post_act"]["local_boundary_width"] == 3
    assert by_name["dilated_conv_2_d4:post_act"]["cumulative_rf"] == 15
    assert by_name["dilated_conv_2_d4:post_act"]["local_boundary_width"] == 7
    assert by_name["dilated_conv_3_d8:post_act"]["cumulative_rf"] == 31
    assert by_name["dilated_conv_3_d8:post_act"]["local_boundary_width"] == 15
    assert by_name["dilated_conv_4_d16:post_act"]["cumulative_rf"] == 63
    assert by_name["dilated_conv_4_d16:post_act"]["local_boundary_width"] == 31


def test_confusion_matrix_and_sha256(tmp_path):
    p = tmp_path / "dummy.bin"
    p.write_bytes(b"gaze_aad_conf004")
    digest = compute_file_sha256(p)
    assert len(digest) == 64

    yt = np.array([0, 0, 1, 2, 3])
    yp = np.array([0, 1, 1, 2, 0])
    cm = compute_confusion_matrix_rows(yt, yp, "cond", "pooled", n_classes=4)
    assert len(cm) == 4
    assert cm[0]["support"] == 2 and cm[0]["pred_0"] == 1 and cm[0]["pred_1"] == 1
    assert cm[3]["support"] == 1 and cm[3]["pred_0"] == 1


def test_evaluate_boundary_free_conditions_zero_eeg_constant_center():
    torch.manual_seed(9)
    model = Wave1AADModel(n_eeg_ch=6)
    model.eval()
    n_tot, n_t = 6, 128
    with torch.no_grad():
        z_real = model.encode({"eeg": torch.randn(n_tot, n_t, 6)})["eeg"]
        z_zero = model.encode({"eeg": torch.zeros(n_tot, n_t, 6)})["eeg"]
        z_shuf = z_real[torch.randperm(n_tot)]
        a_orig = [model.e0_base.audio_encoder(torch.randn(n_tot, n_t, 1)) for _ in range(4)]
        a_mis = [torch.roll(a, shifts=2, dims=0) for a in a_orig]

    res = evaluate_boundary_free_conditions(
        head=model.e0_base.head,
        z_real=z_real,
        z_zero=z_zero,
        z_shuf=z_shuf,
        a_orig=a_orig,
        a_mis=a_mis,
        labels=np.array([0, 1, 2, 3, 0, 1]),
        receptive_field=int(model.e0_base.encoders["eeg"].receptive_field),
    )
    assert res["zero_eeg_cropped"]["seq_len"] == 128 - 62
    assert float(np.max(np.abs(res["zero_eeg_cropped"]["stable"]["couple_logits"]))) == 0.0


def test_conf004_end_to_end_cpu_smoke(tmp_path, monkeypatch):
    s23 = _load_script23()
    torch.manual_seed(42)

    base_dir = tmp_path / "ref_b"
    base_dir.mkdir()
    model = Wave1AADModel(n_eeg_ch=6)
    torch.save(model.state_dict(), base_dir / "fold_01.pt")

    n_tot, n_t, k_cands = 8, 640, 4
    eeg = torch.randn(n_tot, n_t, 6)
    cands = torch.randn(n_tot, k_cands, n_t, 1)
    labels = torch.randint(0, k_cands, (n_tot,))
    perms = torch.stack([torch.randperm(k_cands) for _ in range(n_tot)], dim=0)
    win_content = np.array([f"eval_{i // 2:03d}" for i in range(n_tot)], dtype=object)
    win_subjects = np.array([1, 1, 2, 2, 3, 3, 4, 4], dtype=np.int64)

    class FakeSplitGPU:
        def __init__(self, _data, _bank, idx, device, train=False):
            idx_t = torch.as_tensor(idx, dtype=torch.long)
            self.N = len(idx)
            self.K = k_cands
            self.T = n_t
            self.device = device
            self.eeg = eeg[idx_t]
            self.eval_cands = cands[idx_t]
            self._labels = labels[idx_t]
            self._perms = perms[idx_t]

        def iter_eval_batches(self, batch_size: int):
            for s0 in range(0, self.N, batch_size):
                s1 = min(self.N, s0 + batch_size)
                yield (
                    self.eeg[s0:s1],
                    None,
                    None,
                    None,
                    [self.eval_cands[s0:s1, k] for k in range(self.K)],
                    self._labels[s0:s1],
                    self._perms[s0:s1],
                    None,
                    None,
                )

    monkeypatch.setattr(s23, "get_default_cache_dir", lambda cache_dir=None: tmp_path)
    monkeypatch.setattr(s23, "resolve_montage_channels", lambda _m: [f"C{i}" for i in range(6)])
    monkeypatch.setattr(s23, "_load_h16", lambda: SimpleNamespace(MultiViewGPUSplitTensors=FakeSplitGPU))
    monkeypatch.setattr(s23, "build_eeg_subset_dataset", lambda **_kw: {"n": n_tot})
    monkeypatch.setattr(s23, "make_candidate_bank", lambda _d, **_kw: {"k": k_cands})
    monkeypatch.setattr(s23, "content_per_window", lambda _d: win_content)
    monkeypatch.setattr(s23, "subject_per_window", lambda _d: win_subjects)
    monkeypatch.setattr(s23, "audio_only_probe", lambda _b, _c, seed=42: {"accuracy": 0.25, "n": n_tot})
    monkeypatch.setattr(s23, "load_within_splits", lambda cache_dir=None: [{"fold": 1}])
    monkeypatch.setattr(
        s23,
        "get_official_split_windows",
        lambda _d, _f: (np.arange(0, 2), np.arange(2, 8)),
    )

    out_dir = tmp_path / "outputs"
    args = s23.parse_args(
        [
            "--base-dir",
            str(base_dir),
            "--out-dir",
            str(out_dir),
            "--folds",
            "1",
            "--n-boot",
            "20",
            "--cpu",
        ]
    )
    summary = s23.run_conf_004(args)
    run_dir = Path(summary["run_dir"])

    expected = [
        "CONF_004_BOUNDARY_FREE_COUPLING_REPORT.md",
        "conf004_fold_metrics.csv",
        "conf004_pooled_metrics.csv",
        "conf004_per_window_predictions.csv",
        "conf004_confusion_matrices.csv",
        "conf004_subject_metrics.csv",
        "conf004_experiment_metadata.json",
    ]
    for fname in expected:
        fp = run_dir / fname
        assert fp.exists(), f"Missing CONF-004 output: {fname}"
        assert fp.stat().st_size > 0, f"Empty CONF-004 output: {fname}"

    meta = json.loads((run_dir / "conf004_experiment_metadata.json").read_text(encoding="utf-8"))
    assert meta["receptive_field"] == 63
    assert meta["boundary_width"] == 31
    assert meta["cropped_seq_len"] == 578
    assert meta["frozen_param_max_abs_drift"] == 0.0
