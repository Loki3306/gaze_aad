"""Unit tests for bad-channel cohort filtering, paired comparison stats, and near-ear runner."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.evaluation.montage_comparison import (
    above_chance_retention,
    compare_summaries_paired,
    compute_per_subject_accuracy,
    paired_comparison_stats,
)
from src.preprocessing.montage import get_clean_cohort_subjects, parse_bad_channels_table

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_runner():
    path = REPO_ROOT / "scripts" / "13_run_near_ear_benchmark.py"
    spec = importlib.util.spec_from_file_location("near_ear_runner_13", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _sample_bad_channels_df() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {"subject_id": "S01", "bad_channels": "M1;M2"},
            {"subject_id": "S02", "bad_channels": "M2"},
            {"subject_id": "S03", "bad_channels": "Fp1"},
            {"subject_id": "S04", "bad_channels": ""},
            {"subject_id": "S05", "bad_channels": "M1"},
        ]
    )


def test_bad_channel_parsing_and_clean_cohort_filtering():
    df = _sample_bad_channels_df()
    parsed = parse_bad_channels_table(df)
    assert parsed["S01"] == {"M1", "M2"}
    assert parsed["S02"] == {"M2"}
    assert parsed["S03"] == {"Fp1"}
    assert parsed["S04"] == set()

    eligible, excluded = get_clean_cohort_subjects(
        df, required_channels=("M1", "M2"), all_subjects=["S01", "S02", "S03", "S04", "S05"]
    )
    assert eligible == ["S03", "S04"]
    assert excluded == {"S01": ["M1", "M2"], "S02": ["M2"], "S05": ["M1"]}


def test_runner_bad_mastoid_policy_enforced():
    runner = _load_runner()
    df = _sample_bad_channels_df()

    with pytest.raises(ValueError, match="mastoid channels"):
        runner.resolve_cohort_subjects("temporal_8ch_ring_proxy", "all", df, allow_bad_mastoids=False)

    with pytest.raises(ValueError, match="mastoid channels"):
        runner.resolve_cohort_subjects("peri_auricular_4ch", "all", df, allow_bad_mastoids=False)

    retained, excluded, policy = runner.resolve_cohort_subjects("temporal_8ch_ring_proxy", "clean_mastoid", df)
    assert "S01" in excluded and "S02" in excluded and "S05" in excluded
    assert "S03" in retained and "S04" in retained
    assert policy == "clean_mastoid_required_M1_M2_valid"

    retained_6ch, excluded_6ch, _ = runner.resolve_cohort_subjects("temporal_6ch_fc_cp", "all", df)
    assert len(retained_6ch) == 16
    assert excluded_6ch == {}


def test_per_subject_retention_and_paired_stats():
    y_true = np.array([0, 1, 2, 3, 0, 1])
    y_pred = np.array([0, 1, 0, 3, 1, 1])
    subj = np.array([1, 1, 1, 2, 2, 2])
    per_s = compute_per_subject_accuracy(y_true, y_pred, subj)
    assert per_s["S01"] == pytest.approx(2.0 / 3.0)
    assert per_s["S02"] == pytest.approx(2.0 / 3.0)

    assert above_chance_retention(0.45, 0.50, chance=0.25) == pytest.approx(80.0)
    assert above_chance_retention(0.30, 0.25, chance=0.25) is None

    st = paired_comparison_stats([0.45, 0.46, 0.44, 0.47, 0.43], [0.50, 0.52, 0.48, 0.53, 0.47], seed=42)
    assert st["n_pairs"] == 5
    assert st["mean_diff_a_minus_b"] == pytest.approx(-0.05)
    assert st["bootstrap_ci_95"][0] <= -0.05 <= st["bootstrap_ci_95"][1]
    assert st["small_sample_note"] is not None

    cmp_res = compare_summaries_paired(
        {"folds": {"0": {"accuracy": 0.45}, "1": {"accuracy": 0.47}}},
        {"folds": {"0": {"accuracy": 0.50}, "1": {"accuracy": 0.52}}},
    )
    assert cmp_res["matched_folds"] == ["0", "1"]
    assert cmp_res["above_chance_retention_pct"] == pytest.approx(((0.46 - 0.25) / (0.51 - 0.25)) * 100.0)


def test_run_near_ear_benchmark_end_to_end_synthetic(tmp_path: Path, monkeypatch):
    runner = _load_runner()
    rng = np.random.default_rng(7)

    # Tiny synthetic 2-subject, 6-trial (10 windows each = 60 windows) dataset for 6ch
    n_trials = 6
    win_per_trial = 4
    n_win = n_trials * win_per_trial
    t_samp = 320  # 5s @ 64Hz
    n_ch = 6

    tids = ["T00", "T01", "T02", "T00", "T01", "T02"]
    trial_ids = np.repeat(np.arange(n_trials), win_per_trial)
    att_idxs = np.tile(np.arange(4), n_win // 4)[:n_win]

    fake_data = {
        "eeg": rng.standard_normal((n_win, t_samp, n_ch)).astype(np.float32),
        "video": None,
        "gaze": None,
        "imu": None,
        "audio": [rng.standard_normal((n_win, t_samp, 1)).astype(np.float32) for _ in range(4)],
        "att_idxs": att_idxs.astype(np.int64),
        "trial_ids": trial_ids.astype(np.int64),
        "trial_meta_ids": np.arange(n_trials, dtype=np.int64),
        "trial_meta_att_idx": np.array([att_idxs[i * win_per_trial] for i in range(n_trials)], dtype=np.int64),
        "trial_meta_subject": np.array([3, 3, 3, 4, 4, 4], dtype=np.int64),
        "trial_meta_tid": np.array(tids, dtype=object),
    }
    fake_bank = {
        "A": rng.standard_normal((n_win, 4, t_samp)).astype(np.float32),
        "pos": att_idxs.astype(np.int64),
    }

    monkeypatch.setattr(
        runner,
        "load_metadata_bundle",
        lambda repo_id, cache_dir: {"bad_channels": _sample_bad_channels_df()},
    )
    monkeypatch.setattr(runner, "build_eeg_subset_dataset", lambda **kwargs: fake_data)
    monkeypatch.setattr(runner, "make_candidate_bank", lambda *args, **kwargs: fake_bank)
    monkeypatch.setattr(runner, "audio_only_probe", lambda *args, **kwargs: {"accuracy": 0.25})
    monkeypatch.setattr(
        runner,
        "load_within_splits",
        lambda repo_id, cache_dir: [
            {"fold": 0, "setting": "within", "train_trials": ["T00", "T01"], "test_trials": ["T02"]}
        ],
    )

    baseline_json = tmp_path / "baseline.json"
    baseline_json.write_text(json.dumps({"folds": {"0": {"accuracy": 0.50}}}), encoding="utf-8")

    summary = runner.run_near_ear_benchmark(
        montage="temporal_6ch_fc_cp",
        split_setting="within",
        window_sec=5.0,
        hop_sec=2.5,
        cohort="clean_mastoid",
        epochs=1,
        batch_size=4,
        seed=42,
        cache_dir=str(tmp_path),
        output_dir=tmp_path / "out",
        baseline_json=baseline_json,
    )

    assert summary["montage"] == "temporal_6ch_fc_cp"
    assert summary["n_eeg_ch"] == 6
    assert summary["selected_channels"] == ["FC5", "T7", "CP5", "FC6", "T8", "CP6"]
    assert summary["is_retrospective_proxy"] is True
    assert "0" in summary["folds"]
    assert set(summary["folds"]["0"]["per_subject_accuracy"].keys()) == {"S03", "S04"}
    assert "paired_vs_baseline" in summary
    saved = list((tmp_path / "out").glob("*/near_ear_summary.json"))
    assert len(saved) == 1
