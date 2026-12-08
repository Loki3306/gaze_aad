"""Comprehensive CPU tests for CONF-001 confidence-aware AAD evaluation."""
from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from src.evaluation.confidence_aware import (
    aggregate_group_max_scores,
    apply_temperature,
    calibrate_grouped_conformal,
    compute_calibration_metrics,
    compute_risk_coverage_curve,
    evaluate_conformal_sets,
    fit_temperature,
    group_bootstrap_ci,
    nonconformity_aps,
    nonconformity_raps,
    nonconformity_thr,
    paired_group_bootstrap,
    predict_sets_raps,
    predict_sets_thr,
    score_margin,
    score_maxlogit_pnorm,
    score_msp,
    score_neg_entropy,
    softmax_stable,
)
from src.models.wave1_aad import Wave1AADModel


def test_hand_computed_msp_margin_entropy_and_pnorm() -> None:
    logits = np.array([[2.0, 1.0, 0.0, -1.0]], dtype=np.float64)
    probs = softmax_stable(logits)
    exp_z = np.exp([2.0, 1.0, 0.0, -1.0])
    expected_p = exp_z / exp_z.sum()
    assert np.allclose(probs[0], expected_p, atol=1e-12)

    msp = score_msp(logits)
    margin = score_margin(logits)
    neg_h = score_neg_entropy(logits)
    assert math.isclose(msp[0], expected_p[0], rel_tol=1e-12)
    assert math.isclose(margin[0], expected_p[0] - expected_p[1], rel_tol=1e-12)
    expected_h = -np.sum(expected_p * np.log(expected_p + 1e-12))
    assert math.isclose(neg_h[0], -expected_h, rel_tol=1e-12)

    zc = np.array([1.5, 0.5, -0.5, -1.5], dtype=np.float64)
    for p in (1.0, 2.0, 4.0, 8.0):
        expected_pn = 1.5 / (np.sum(np.abs(zc) ** p) ** (1.0 / p) + 1e-12)
        got_pn = score_maxlogit_pnorm(logits, p=p)[0]
        assert math.isclose(got_pn, expected_pn, rel_tol=1e-10)


def test_temperature_scaling_positive_and_preserves_argmax() -> None:
    rng = np.random.default_rng(7)
    logits = rng.normal(0.0, 3.0, size=(200, 4))
    labels = np.argmax(logits, axis=1)
    # Flip 25% of labels so optimal T > 1
    flip = rng.random(200) < 0.25
    labels[flip] = (labels[flip] + 1) % 4

    t_opt = fit_temperature(logits, labels)
    assert 0.05 <= t_opt <= 20.0
    assert t_opt > 1.0
    scaled = apply_temperature(logits, t_opt)
    assert np.array_equal(np.argmax(logits, axis=1), np.argmax(scaled, axis=1))


def test_thr_aps_raps_tied_logits_and_set_types() -> None:
    # Tied probabilities on row 1
    probs = np.array(
        [
            [0.80, 0.10, 0.06, 0.04],
            [0.40, 0.40, 0.10, 0.10],
            [0.25, 0.25, 0.25, 0.25],
        ],
        dtype=np.float64,
    )
    labels = np.array([0, 1, 2], dtype=np.int64)

    thr_s = nonconformity_thr(probs, labels)
    assert np.allclose(thr_s, [0.20, 0.60, 0.75])

    aps_s = nonconformity_aps(probs, labels)
    # Row 0: rank 1 -> 0.80; Row 1: class 1 is rank 2 (tie broken smallest index 0 first) -> 0.80; Row 2: rank 3 -> 0.75
    assert np.allclose(aps_s, [0.80, 0.80, 0.75])

    raps_s = nonconformity_raps(probs, labels, lam=0.05, k_reg=1)
    # Row 0: rank 1 (no penalty); Row 1: rank 2 -> +0.05; Row 2: rank 3 -> +0.10
    assert np.allclose(raps_s, [0.80, 0.85, 0.85])

    # Empty (q=0.10 -> row 0 empty since 1-0.8=0.2>0.1), singleton (q=0.25 -> row 0 singleton), multi-class (q=0.70 -> row 1 has {0,1})
    m_empty = predict_sets_thr(probs, q=0.10)
    assert m_empty[0].sum() == 0
    m_sing = predict_sets_thr(probs, q=0.25)
    assert m_sing[0].sum() == 1 and m_sing[0, 0]
    m_multi = predict_sets_thr(probs, q=0.70)
    assert m_multi[1].sum() == 2

    ev = evaluate_conformal_sets(m_sing, labels)
    assert 0.0 <= ev["singleton_rate"] <= 1.0
    assert 0.0 <= ev["empty_set_rate"] <= 1.0


def test_grouped_conformal_calibration_no_window_pseudoreplication() -> None:
    # 16 content groups, 5 overlapping windows each = 80 windows
    groups = np.repeat([f"t{i:02d}" for i in range(16)], 5)
    win_scores = np.linspace(0.01, 0.80, 80)
    u_g, g_max = aggregate_group_max_scores(win_scores, groups)
    assert len(u_g) == 16
    assert np.allclose(g_max, [win_scores[4 + 5 * i] for i in range(16)])

    # n_groups=16, alpha=0.10 -> ceil(17 * 0.90) = 16 -> max group score
    cal_10 = calibrate_grouped_conformal(win_scores, groups, alpha=0.10)
    assert cal_10["n_groups"] == 16
    assert cal_10["rank"] == 16
    assert math.isclose(cal_10["q"], float(np.max(g_max)))

    # n_groups=16, alpha=0.05 -> ceil(17 * 0.95) = 17 > 16 -> inf
    cal_05 = calibrate_grouped_conformal(win_scores, groups, alpha=0.05)
    assert cal_05["rank"] == 17
    assert math.isinf(cal_05["q"])


def test_calibration_rc_and_group_bootstrap() -> None:
    probs = np.array([[0.9, 0.05, 0.03, 0.02], [0.25, 0.25, 0.25, 0.25]] * 20)
    labels = np.array([0, 1] * 20)
    preds = np.argmax(probs, axis=1)
    confs = np.max(probs, axis=1)
    groups = np.repeat(np.arange(10), 4)

    cal = compute_calibration_metrics(probs, labels, n_bins=5)
    assert cal["nll"] > 0.0 and 0.0 <= cal["top_label_ece"] <= 1.0

    rc = compute_risk_coverage_curve(confs, preds, labels)
    assert rc["aurc"] >= rc["oracle_aurc"]
    assert rc["excess_aurc"] >= -1e-12

    ci = group_bootstrap_ci(
        lambda idx: float((preds[idx] == labels[idx]).mean()),
        groups,
        n_boot=50,
        seed=42,
    )
    assert ci["n_groups"] == 10 and ci["ci_low"] <= ci["mean"] <= ci["ci_high"]

    pb = paired_group_bootstrap(
        lambda idx: float((preds[idx] == labels[idx]).mean()),
        lambda idx: 0.25,
        groups,
        n_boot=50,
        seed=42,
    )
    assert pb["n_groups"] == 10 and 0.0 <= pb["p_two_sided"] <= 1.0


@pytest.mark.parametrize("protocol", ["exploratory", "independent"])
def test_conf001_runner_cpu_smoke(tmp_path, monkeypatch, protocol: str) -> None:
    import importlib.util
    from pathlib import Path

    spec = importlib.util.spec_from_file_location(
        "run_conf_001_20", Path("scripts/20_run_confidence_aware_aad.py")
    )
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(mod)

    rng = np.random.default_rng(123)
    n_trials = 16
    win_per_trial = 4
    n_win = n_trials * win_per_trial
    n_t = 128
    tids = [f"t{i % 8}" for i in range(n_trials)]
    data = {
        "eeg": rng.normal(0.0, 1.0, size=(n_win, n_t, 6)).astype(np.float32),
        "video": None,
        "gaze": None,
        "imu": None,
        "audio": [
            rng.normal(0.0, 1.0, size=(n_win, n_t, 1)).astype(np.float32)
            for _ in range(4)
        ],
        "att_idxs": np.repeat(np.arange(n_trials) % 4, win_per_trial).astype(np.int64),
        "trial_ids": np.repeat(np.arange(n_trials), win_per_trial).astype(np.int64),
        "trial_meta_ids": np.arange(n_trials, dtype=np.int64),
        "trial_meta_att_idx": (np.arange(n_trials) % 4).astype(np.int64),
        "trial_meta_subject": np.repeat([1, 2], n_trials // 2).astype(np.int64),
        "trial_meta_tid": np.array(tids, dtype=object),
        "selected_channels": ["FC5", "T7", "CP5", "FC6", "T8", "CP6"],
        "montage": "temporal_6ch_fc_cp",
    }
    folds = [
        {
            "fold": 0,
            "setting": "within",
            "train_trials": ["t0", "t1", "t2", "t3", "t4", "t5"],
            "test_trials": ["t6", "t7"],
        }
    ]
    base_dir = tmp_path / "ref_b"
    base_dir.mkdir()
    torch.save(Wave1AADModel(n_eeg_ch=6).state_dict(), base_dir / "fold_00.pt")

    monkeypatch.setattr(mod, "build_eeg_subset_dataset", lambda **kw: data)
    monkeypatch.setattr(mod, "load_within_splits", lambda **kw: folds)
    monkeypatch.setattr(
        mod,
        "audio_only_probe",
        lambda *a, **kw: {"accuracy": 0.25, "passed_shortcut_gate": True},
    )

    out_dir = tmp_path / "out"
    cli = [
        "--protocol",
        protocol,
        "--base-dir",
        str(base_dir),
        "--folds",
        "0",
        "--n-boot",
        "20",
        "--retrain-epochs",
        "1",
        "--batch-size",
        "4",
        "--out-dir",
        str(out_dir),
        "--cpu",
    ]
    summary = mod.run_conf_001(mod.parse_args(cli))
    assert summary["metadata"]["formal_conformal_guarantee"] is (protocol == "independent")

    run_dirs = list(out_dir.glob("conf001_*"))
    assert len(run_dirs) == 1
    rd = run_dirs[0]
    for expected_file in [
        "confidence_summary.json",
        "fold_metrics.csv",
        "window_predictions.csv",
        "group_calibration_scores.csv",
        "risk_coverage_curves.csv",
        "calibration_metrics.csv",
        "conformal_set_metrics.csv",
        "paired_method_comparisons.csv",
        "method_thresholds.json",
        "experiment_metadata.json",
        "CONF_001_COMPARATIVE_STUDY.md",
        "risk_coverage_comparison.png",
        "accuracy_vs_coverage.png",
        "selective_error_vs_coverage.png",
        "reliability_diagram.png",
        "confidence_score_distributions.png",
        "conformal_set_size_distribution.png",
        "coverage_by_class.png",
        "coverage_by_subject.png",
    ]:
        assert (rd / expected_file).exists(), f"Missing output: {expected_file}"
