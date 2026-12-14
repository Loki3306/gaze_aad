"""End-to-end synthetic smoke tests for Stage 3.8 scripts (Phases A, C, D, E, F)."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

from src.preprocessing.gaze_features import GAZE_FEATURE_NAMES, select_feature_groups
from src.preprocessing.gaze_preprocessing import CAUSAL_GAZE_CHANNELS

REPO_ROOT = Path(__file__).resolve().parent.parent


def _load_script(name: str):
    p = REPO_ROOT / "scripts" / name
    spec = importlib.util.spec_from_file_location(name.replace(".py", ""), p)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_phase_a_gaze_audit_synthetic(tmp_path: Path) -> None:
    s57 = _load_script("57_stage3_8_gaze_data_audit.py")
    data_root = tmp_path / "raw"
    out_dir = tmp_path / "audit_out"
    subjs, trials = s57._make_synthetic_audit_root(data_root, n_subjects=2, n_trials=3)
    summary = s57.run_gaze_audit(out_dir, subjects=subjs, trials=trials, local_root=data_root)

    assert summary["n_trials_expected"] == 6
    assert summary["n_trials_present"] == 5
    assert summary["n_missing"] == 1
    assert summary["max_trim_formula_err_sec"] < 1e-9
    for fname in (
        "gaze_data_audit.json",
        "gaze_schema.json",
        "gaze_trial_quality.csv",
        "gaze_subject_quality.csv",
        "gaze_missing_trials.csv",
        "gaze_coverage_by_subject.png",
        "gaze_nan_and_dt_distributions.png",
    ):
        assert (out_dir / fname).exists()


def test_phase_c_and_e_ocular_baselines_synthetic(tmp_path: Path) -> None:
    s58 = _load_script("58_stage3_8_ocular_baselines.py")
    data = s58._build_synthetic_gaze_dataset(n_subjects=3, n_contents=15)
    out_dir = tmp_path / "baselines_out"
    summary = s58.run_ocular_baselines(data, out_dir, tcn_epochs=2, run_loso=True)

    assert (out_dir / "stage3_8_ocular_baselines_summary.json").exists()
    assert (out_dir / "stage3_8_ocular_oof_predictions.npz").exists()
    assert (out_dir / "stage3_8_ocular_per_subject.csv").exists()
    assert summary["loso_secondary"] is not None
    assert "speaker_class_distribution" in summary
    assert "missing_modality_coverage" in summary

    by_name = {r["model"]: r for r in summary["results"]}
    # Planted spatial signal should make O1/O6 well above 0.25 chance, while shuffled control stays near chance
    assert by_name["O6_causal_G1_G5__logreg"]["acc_10s_valid"] > 0.60
    assert by_name["E_ctrl_shuffled_windows__logreg"]["acc_10s_valid"] < 0.40
    assert "E_ctrl_per_window_demeaned_G1_G5__logreg" in by_name
    assert "E_ctrl_trial_demeaned_G1_G5__logreg" not in by_name


def test_phase_d_ocular_speech_tracking_synthetic() -> None:
    s59 = _load_script("59_stage3_8_ocular_speech_tracking.py")
    d = s59._build_synthetic_trf_data(n_win=60)
    res = s59.run_trf_analysis(
        d["seq_causal"],
        d["aud_4spk"],
        d["y_all"],
        d["has_gaze"],
        d["folds"],
        lag_mode="causal",
        n_perm=200,
        targets=("gaze2d_x", "L_pupil", "R_pupil"),
    )
    gx = res["targets"]["gaze2d_x"]
    lp = res["targets"]["L_pupil"]
    rp = res["targets"]["R_pupil"]
    assert gx["att_minus_unatt_r"] > 0.05
    assert gx["perm_p_value"] < 0.05
    assert "negative_controls_trf_r" in gx
    assert gx["win_r_attended"] > abs(gx["negative_controls_trf_r"]["circular_shift"]) + 0.05
    assert lp["att_minus_unatt_r"] > 0.05
    assert rp["att_minus_unatt_r"] < 0.05


def test_phase_f_ocular_fusion_synthetic(tmp_path: Path) -> None:
    s60 = _load_script("60_stage3_8_ocular_fusion.py")
    s36, oc, folds = s60._build_synthetic_fusion_inputs(n_subjects=3, n_contents=15)
    out_dir = tmp_path / "fusion_out"
    summary = s60.run_ocular_fusion(s36, oc, folds, out_dir)

    assert (out_dir / "stage3_8_fusion_summary.json").exists()
    assert (out_dir / "stage3_8_fusion_per_subject.csv").exists()
    by_m = {m["model"]: m for m in summary["metrics"]}
    assert by_m["M4_eeg_imu_plus_ocular"]["acc_10s_all"] >= by_m["M0_stage3_6_eeg_imu"]["acc_10s_all"]


def test_b3_missing_pupil_nan_masking_imputer_and_tcn_norm() -> None:
    s58 = _load_script("58_stage3_8_ocular_baselines.py")
    data = s58._build_synthetic_gaze_dataset(n_subjects=2, n_contents=10, seed=3810)

    X_raw = data["features"].copy()
    lp_vf_idx = GAZE_FEATURE_NAMES.index("L_pupil_valid_frac")
    lp_mean_idx = GAZE_FEATURE_NAMES.index("L_pupil_mean")
    rp_mean_idx = GAZE_FEATURE_NAMES.index("R_pupil_mean")
    lr_diff_idx = GAZE_FEATURE_NAMES.index("LR_pupil_diff_mean")

    # Simulate half of the windows having 0 valid L_pupil samples (extract_window returns 0.0 mm)
    miss_l = np.zeros(len(X_raw), dtype=bool)
    miss_l[::2] = True
    X_raw[miss_l, lp_vf_idx] = 0.0
    X_raw[miss_l, lp_mean_idx] = 0.0
    X_raw[miss_l, lr_diff_idx] = 0.0

    X_masked = s58._mask_missing_modality_features(X_raw)
    assert np.all(np.isnan(X_masked[miss_l, lp_mean_idx]))
    assert np.all(np.isnan(X_masked[miss_l, lr_diff_idx]))
    # L_pupil_valid_frac itself remains finite (0.0), and R_pupil remains finite
    assert np.all(X_masked[miss_l, lp_vf_idx] == 0.0)
    assert np.all(np.isfinite(X_masked[miss_l, rp_mean_idx]))
    assert np.all(np.isfinite(X_masked[~miss_l, lp_mean_idx]))

    Xg, _ = select_feature_groups(X_masked, ["G5_pupillometry"])
    lg, pr, fa, cal_f = s58._fit_classical_oof(
        Xg,
        data["y_all"],
        data["has_gaze"],
        data["folds"],
        model_kind="logreg",
    )
    assert np.all(np.isfinite(lg))
    assert np.all(np.isfinite(pr))
    assert np.allclose(np.sum(pr, axis=1), 1.0, atol=1e-6)
    assert len(fa) == len(data["folds"])
    for f in data["folds"]:
        fk = f"f{int(f['fold'])}"
        assert cal_f[fk].shape == (len(f["calibration_gidx"]), 4)
        assert np.all(np.isfinite(cal_f[fk]))

    # Branched TCN normalization: 12-ch causal ignores invalid 0.0 timesteps and zero-masks them after norm
    seq_c = data["seq_causal"].copy()
    ch = {name: i for i, name in enumerate(CAUSAL_GAZE_CHANNELS)}
    seq_c[miss_l, :, ch["L_pupil"]] = 0.0
    seq_c[miss_l, :, ch["L_pupil_valid"]] = 0.0

    mu12, sd12, is_c12 = s58._compute_tcn_norm_stats(seq_c)
    assert is_c12 is True
    # Valid L_pupil mean is ~3.5 (must NOT be dragged toward ~1.75 by invalid 0.0 samples)
    assert mu12[0, 0, ch["L_pupil"]] > 3.0
    norm12 = s58._apply_tcn_norm(seq_c, mu12, sd12, is_c12)
    assert np.all(norm12[miss_l, :, ch["L_pupil"]] == 0.0)

    # _fit_tcn_oof works cleanly on both 12-ch seq_causal and 6-ch seq_offline without IndexError
    lg12, pr12, _, cal12 = s58._fit_tcn_oof(seq_c, data["y_all"], data["has_gaze"], data["folds"], causal=True, epochs=1)
    lg6, pr6, _, cal6 = s58._fit_tcn_oof(data["seq_offline"], data["y_all"], data["has_gaze"], data["folds"], causal=False, epochs=1)
    assert np.all(np.isfinite(lg12)) and np.allclose(np.sum(pr12, axis=1), 1.0, atol=1e-6)
    assert np.all(np.isfinite(lg6)) and np.allclose(np.sum(pr6, axis=1), 1.0, atol=1e-6)
    assert set(cal12.keys()) == set(cal6.keys()) == {f"f{k}" for k in range(len(data["folds"]))}


def test_b4_trf_sample_masking_single_eye_noncausal_trial_perm_and_missing_audio(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    s59 = _load_script("59_stage3_8_ocular_speech_tracking.py")
    ch = {name: i for i, name in enumerate(CAUSAL_GAZE_CHANNELS)}
    d = s59._build_synthetic_trf_data(n_win=75, seed=3811)
    seq = d["seq_causal"].copy()

    # 1) Single-eye missing R_pupil -> pupil_deriv must use L_pupil only (not 0.5 * dlp)
    seq[:, :, ch["R_pupil"]] = 0.0
    seq[:, :, ch["R_pupil_valid"]] = 0.0
    sig_map = s59.extract_ocular_response_signals(seq)
    mask_map = s59.extract_ocular_target_masks(seq)
    expected_dlp = np.diff(seq[:, :, ch["L_pupil"]].astype(np.float64), axis=1, prepend=seq[:, :1, ch["L_pupil"]].astype(np.float64)) * 64.0
    np.testing.assert_allclose(sig_map["pupil_deriv"][:, 1:], expected_dlp[:, 1:], atol=1e-6)
    assert np.all(mask_map["pupil_deriv"][:, 1:])

    # 2) Sample-level masking excludes invalid cliff samples and skips windows with < 32 valid samples
    seq_masked = d["seq_causal"].copy()
    # Mark 10 windows as having only 20 valid L_pupil samples (< 32)
    low_valid_idx = np.arange(0, 10)
    seq_masked[low_valid_idx, 20:, ch["L_pupil_valid"]] = 0.0
    seq_masked[low_valid_idx, 20:, ch["L_pupil"]] = 1e6  # huge invalid cliff must be ignored

    # Also inject invalid cliff in remaining windows on 50 timesteps
    seq_masked[10:, 100:150, ch["L_pupil_valid"]] = 0.0
    seq_masked[10:, 100:150, ch["L_pupil"]] = -1e6

    res_m = s59.run_trf_analysis(
        seq_masked,
        d["aud_4spk"],
        d["y_all"],
        d["has_gaze"],
        d["folds"],
        lag_mode="causal",
        n_perm=40,
        targets=("gaze2d_x", "L_pupil", "pupil_deriv"),
        trial_ids=d["trial_ids"],
        content_tid=d["content_tid"],
    )
    assert res_m["targets"]["gaze2d_x"]["n_windows_evaluated"] == 75
    assert res_m["targets"]["L_pupil"]["n_windows_evaluated"] == 65
    assert res_m["targets"]["L_pupil"]["att_minus_unatt_r"] > 0.05
    assert res_m["targets"]["pupil_deriv"]["n_windows_evaluated"] == 75

    # 3) lag_mode="noncausal_only" + trial-level permutation + BH-FDR + CI95
    res_nc = s59.run_trf_analysis(
        d["seq_causal"],
        d["aud_4spk"],
        d["y_all"],
        d["has_gaze"],
        d["folds"],
        lag_mode="noncausal_only",
        n_perm=40,
        targets=("gaze2d_x", "L_pupil", "R_pupil"),
        trial_ids=d["trial_ids"],
        content_tid=d["content_tid"],
    )
    assert all(lag_s < 0.0 for lag_s in res_nc["lags_sec"])
    for t_name in ("gaze2d_x", "L_pupil", "R_pupil"):
        tr = res_nc["targets"][t_name]
        assert tr["perm_unit"] == "trial"
        assert 0.0 <= tr["perm_p_value_fdr"] <= 1.0
        assert len(tr["att_minus_unatt_ci95"]) == 2
        assert tr["att_minus_unatt_ci95"][0] <= tr["att_minus_unatt_ci95"][1]

    # 4) Missing / empty audio-cache-dir must fail fast (no silent all-zero audio fallback)
    gaze_cache = tmp_path / "gaze_cache.npz"
    n_win = 20
    np.savez_compressed(
        gaze_cache,
        seq_causal=d["seq_causal"][:n_win],
        subjects=np.repeat(np.array([1], dtype=np.int64), n_win),
        content_tid=np.repeat(np.array(["eval_001", "eval_002", "eval_003", "eval_004"]), 5),
        trial_ids=np.repeat(np.arange(4, dtype=np.int64), 5),
        y_all=d["y_all"][:n_win],
        has_gaze=np.ones(n_win, dtype=bool),
    )
    manifest_p = tmp_path / "manifest.json"
    manifest_p.write_text(json.dumps({"folds": d["folds"]}), encoding="utf-8")

    empty_audio_dir = tmp_path / "empty_audio"
    empty_audio_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "59_stage3_8_ocular_speech_tracking.py",
            "--out-dir", str(tmp_path / "trf_out"),
            "--gaze-cache-npz", str(gaze_cache),
            "--split-manifest", str(manifest_p),
            "--audio-cache-dir", str(empty_audio_dir),
            "--n-perm", "10",
        ],
    )
    with pytest.raises(FileNotFoundError):
        s59.main()

    # Partial audio (< 95% completeness: 1/4 trials) must raise RuntimeError
    aud_dummy = np.zeros((5, d["seq_causal"].shape[1], 8), dtype=np.float32)
    np.savez_compressed(
        empty_audio_dir / "S01_eval_001.npz",
        aud_w_0=aud_dummy, aud_w_1=aud_dummy, aud_w_2=aud_dummy, aud_w_3=aud_dummy,
    )
    with pytest.raises(RuntimeError):
        s59.main()


def test_b5_fold_specific_cal_logits_and_m3_m3b_fusion(tmp_path: Path) -> None:
    s58 = _load_script("58_stage3_8_ocular_baselines.py")
    s60 = _load_script("60_stage3_8_ocular_fusion.py")

    data = s58._build_synthetic_gaze_dataset(n_subjects=3, n_contents=15, seed=3812)
    base_dir = tmp_path / "baselines"
    s58.run_ocular_baselines(data, base_dir, tcn_epochs=1, run_loso=False)

    oc_npz = dict(np.load(base_dir / "stage3_8_ocular_oof_predictions.npz", allow_pickle=False))
    for f in data["folds"]:
        k = int(f["fold"])
        assert f"cal_gidx_f{k}" in oc_npz
        assert np.array_equal(oc_npz[f"cal_gidx_f{k}"], np.asarray(f["calibration_gidx"], dtype=np.int64))
        cal_key = f"cal_logits_O6_causal_G1_G5__logreg_f{k}"
        assert cal_key in oc_npz
        assert oc_npz[cal_key].shape == (len(f["calibration_gidx"]), 4)

    # Construct matching s36 dict aligned to data
    rng = np.random.default_rng(3813)
    n_win = len(data["y_all"])
    lg_m0 = rng.normal(0, 0.5, size=(n_win, 4))
    lg_m0[np.arange(n_win), data["y_all"]] += 0.8
    s36 = {
        "y_all": data["y_all"],
        "subjects": data["subjects"],
        "trial_ids": data["trial_ids"],
        "content_tid": data["content_tid"],
        "probs_stage3_6_full": s60._softmax(lg_m0),
        "h1b_3seed_logits": lg_m0 * 0.6,
        "m1v2_5seed_logits": lg_m0 * 0.4,
        "warmjoint_af_logits": lg_m0 * 0.5,
    }
    fusion_dir = tmp_path / "fusion"
    summary = s60.run_ocular_fusion(s36, oc_npz, data["folds"], fusion_dir)

    assert summary["calibration_provenance"]["ocular_cal_source"] == "fold_specific_cal_logits_O6_causal_G1_G5__logreg"
    by_m = {m["model"]: m for m in summary["metrics"]}
    assert "M3_imu_only_plus_ocular" in by_m
    assert "M3b_warmjoint_plus_ocular" in by_m
    assert "M3_imu_only_plus_ocular" in summary["fold_weights"]
    assert "M3b_warmjoint_plus_ocular" in summary["fold_weights"]
    delta = summary["paired_delta_M4_minus_M0"]
    assert "delta_acc_valid_gaze" in delta
    assert "delta_acc_30s_all" in delta
    assert "mcnemar_p_value_valid_gaze" in delta
    assert "mcnemar_p_value_30s_trial" in delta


def test_b6_per_window_causal_demeaning_prefix_invariance() -> None:
    s58 = _load_script("58_stage3_8_ocular_baselines.py")
    ch = {name: i for i, name in enumerate(CAUSAL_GAZE_CHANNELS)}

    seq = np.zeros((2, 640, len(CAUSAL_GAZE_CHANNELS)), dtype=np.float32)
    # Window 0: valid indices [0..500), invalid [500..640)
    seq[0, :500, ch["gaze2d_valid"]] = 1.0
    seq[0, :500, ch["gaze2d_x"]] = np.linspace(0.1, 0.3, 500, dtype=np.float32)
    seq[0, :500, ch["gaze2d_y"]] = np.linspace(0.7, 0.9, 500, dtype=np.float32)
    seq[0, :500, ch["gaze3d_valid"]] = 1.0
    seq[0, :500, ch["gaze3d_x"]] = np.linspace(-0.4, -0.2, 500, dtype=np.float32)
    seq[0, :500, ch["gaze3d_y"]] = np.linspace(0.1, 0.3, 500, dtype=np.float32)
    seq[0, :500, ch["gaze3d_z"]] = 0.85

    # Window 1: totally different spatial offset
    seq[1, :, ch["gaze2d_valid"]] = 1.0
    seq[1, :, ch["gaze2d_x"]] = 0.9
    seq[1, :, ch["gaze2d_y"]] = 0.1
    seq[1, :, ch["gaze3d_valid"]] = 1.0
    seq[1, :, ch["gaze3d_x"]] = 0.6
    seq[1, :, ch["gaze3d_y"]] = -0.5
    seq[1, :, ch["gaze3d_z"]] = 0.9

    dem1 = s58._apply_per_window_causal_demeaning(seq)
    assert np.isclose(np.mean(dem1[0, :500, ch["gaze2d_x"]]), 0.5, atol=1e-5)
    assert np.isclose(np.mean(dem1[0, :500, ch["gaze2d_y"]]), 0.5, atol=1e-5)
    assert np.all(dem1[0, 500:, ch["gaze2d_x"]] == 0.0)
    assert np.all(dem1[0, 500:, ch["gaze2d_y"]] == 0.0)
    assert np.isclose(np.mean(dem1[0, :500, ch["gaze3d_x"]]), 0.0, atol=1e-5)
    assert np.isclose(np.mean(dem1[0, :500, ch["gaze3d_y"]]), 0.0, atol=1e-5)
    assert np.all(dem1[0, :500, ch["gaze3d_z"]] == 1.0)
    assert np.all(dem1[0, 500:, ch["gaze3d_z"]] == 0.0)

    # Strictly window-local: perturbing future window 1 must NOT alter window 0 bit-for-bit
    seq2 = seq.copy()
    seq2[1, :, ch["gaze2d_x"]] -= 5.0
    seq2[1, :, ch["gaze3d_x"]] += 3.0
    dem2 = s58._apply_per_window_causal_demeaning(seq2)
    np.testing.assert_allclose(dem1[0], dem2[0], atol=0.0, rtol=0.0)


def test_b7_cache_provenance_validation_and_rebuild(tmp_path: Path) -> None:
    s58 = _load_script("58_stage3_8_ocular_baselines.py")
    local_root = tmp_path / "local_gaze"

    # Write 2 synthetic trials (S01/eval_001, S01/eval_002) -> 10 windows
    t = np.arange(-0.5, 30.1, 0.02)
    n = len(t)
    g_dir = local_root / "data/gaze/subject=S01"
    g_dir.mkdir(parents=True, exist_ok=True)
    for tid, gx_bias in (("eval_001", 0.35), ("eval_002", 0.65)):
        df = pd.DataFrame({
            "t": t,
            "gaze2d_x": np.full(n, gx_bias),
            "gaze2d_y": np.full(n, 0.50),
            "gaze3d_x": np.full(n, gx_bias - 0.5),
            "gaze3d_y": np.zeros(n),
            "gaze3d_z": np.ones(n),
            "L_pupil": np.full(n, 3.5),
            "R_pupil": np.full(n, 3.5),
        })
        df.to_parquet(g_dir / f"trial={tid}.parquet", index=False)

    oof_p = tmp_path / "s36_oof.npz"
    np.savez_compressed(
        oof_p,
        y_all=np.array([0] * 5 + [1] * 5, dtype=np.int64),
        subjects=np.ones(10, dtype=np.int64),
        trial_ids=np.array([0] * 5 + [1] * 5, dtype=np.int64),
        content_tid=np.array(["eval_001"] * 5 + ["eval_002"] * 5),
        win_pos=np.tile(np.arange(5, dtype=np.int64), 2),
    )
    manifest_p = tmp_path / "manifest.json"
    manifest_p.write_text(
        json.dumps({
            "folds": [{
                "fold": 0,
                "train_gidx": [0, 1, 2, 3, 4],
                "inner_val_gidx": [5, 6],
                "calibration_gidx": [7, 8],
                "outer_test_gidx": [9],
            }]
        }),
        encoding="utf-8",
    )
    cache_p = tmp_path / "stage3_8_gaze_cache.npz"

    # 1) Initial build saves provenance fields
    d1 = s58._load_or_build_real_gaze_dataset(manifest_p, oof_p, cache_p, local_root=local_root)
    assert cache_p.exists()
    assert np.all(d1["has_gaze"])
    with np.load(cache_p, allow_pickle=True) as z:
        assert str(z["cache_version"].item()) == "stage3_8_gaze_v3"
        for gk in ("gaze2d_gap_sec", "gaze3d_gap_sec", "L_pupil_gap_sec", "R_pupil_gap_sec"):
            assert gk in z.files
            assert z[gk].shape == (10, 640)
            assert gk in d1 and d1[gk].shape == (10, 640)
        orig_params = str(z["params_json"].item())
        orig_y_sha = str(z["y_all_sha256"].item())

    # 2) Validated cache loads even when raw parquet files are temporarily moved away
    backup_pq = g_dir / "trial=eval_001.parquet"
    moved_pq = tmp_path / "eval_001.parquet.bak"
    backup_pq.rename(moved_pq)
    d2 = s58._load_or_build_real_gaze_dataset(manifest_p, oof_p, cache_p, local_root=local_root)
    np.testing.assert_allclose(d2["seq_causal"], d1["seq_causal"])
    moved_pq.rename(backup_pq)

    # 3) Corrupt params_json -> must reject stale cache and rebuild valid provenance
    with np.load(cache_p, allow_pickle=True) as z_old:
        z_dict = {k: z_old[k] for k in z_old.files}
    z_dict["params_json"] = np.array('{"max_hold_sec": 99.0}')
    z_dict["has_gaze"] = np.zeros(10, dtype=bool)
    np.savez_compressed(cache_p, **z_dict)

    d3 = s58._load_or_build_real_gaze_dataset(manifest_p, oof_p, cache_p, local_root=local_root)
    assert np.all(d3["has_gaze"])
    with np.load(cache_p, allow_pickle=True) as z:
        assert str(z["params_json"].item()) == orig_params

    # 4) Corrupt y_all_sha256 -> must also reject stale cache and rebuild
    with np.load(cache_p, allow_pickle=True) as z_old:
        z_dict = {k: z_old[k] for k in z_old.files}
    z_dict["y_all_sha256"] = np.array("deadbeef")
    z_dict["has_gaze"] = np.zeros(10, dtype=bool)
    np.savez_compressed(cache_p, **z_dict)

    d4 = s58._load_or_build_real_gaze_dataset(manifest_p, oof_p, cache_p, local_root=local_root)
    assert np.all(d4["has_gaze"])
    with np.load(cache_p, allow_pickle=True) as z:
        assert str(z["y_all_sha256"].item()) == orig_y_sha


def test_phase_f_no_outer_test_primary_selection() -> None:
    guide_text = (REPO_ROOT / "docs" / "STAGE3_8_KAGGLE_EXECUTION_GUIDE.md").read_text(encoding="utf-8")
    c12_start = guide_text.index("### Cell 12:")
    c13_start = guide_text.index("### Cell 13:")
    cell12 = guide_text[c12_start:c13_start]

    assert "probs_O6_causal_G1_G5__logreg" in cell12
    assert "acc_10s_valid" not in cell12
    assert "max(" not in cell12

    s60_text = (REPO_ROOT / "scripts" / "60_stage3_8_ocular_fusion.py").read_text(encoding="utf-8")
    assert 'default="probs_O6_causal_G1_G5__logreg"' in s60_text
    assert 'ocular_key: str = "probs_O6_causal_G1_G5__logreg"' in s60_text


def test_trf_target_masks_freshness_filter() -> None:
    s59 = _load_script("59_stage3_8_ocular_speech_tracking.py")
    ch = {name: i for i, name in enumerate(CAUSAL_GAZE_CHANNELS)}
    seq = np.zeros((1, 20, len(CAUSAL_GAZE_CHANNELS)), dtype=np.float32)
    seq[:, :, ch["gaze2d_valid"]] = 1.0
    seq[:, :, ch["L_pupil_valid"]] = 1.0
    seq[:, :, ch["R_pupil_valid"]] = 1.0

    # Mark stale ZOH holds (> 0.06s) even though *_valid == 1.0
    seq[0, 5:8, ch["gap_sec"]] = 0.25
    gaps = {
        "gaze2d_gap_sec": seq[:, :, ch["gap_sec"]].copy(),
        "L_pupil_gap_sec": np.zeros((1, 20), dtype=np.float32),
        "R_pupil_gap_sec": np.zeros((1, 20), dtype=np.float32),
    }
    gaps["L_pupil_gap_sec"][0, 10:13] = 0.20
    gaps["R_pupil_gap_sec"][0, 14:17] = 0.30

    masks = s59.extract_ocular_target_masks(seq, gap_sec_by_channel=gaps)
    assert not np.any(masks["gaze2d_x"][0, 5:8])
    assert not np.any(masks["gaze2d_y"][0, 5:8])
    # Pair masks exclude stale samples and the first post-stale transition sample
    assert not np.any(masks["gaze_speed"][0, 5:9])
    assert not np.any(masks["saccade_impulse"][0, 5:9])
    assert not np.any(masks["L_pupil"][0, 10:13])
    assert not np.any(masks["R_pupil"][0, 14:17])
    # pupil_deriv is (vl_pair | vr_pair), so only where BOTH eyes are stale/transitioning is it False
    assert np.all(masks["L_pupil"][0, :10])
    assert np.all(masks["R_pupil"][0, :14])


def test_trf_within_subject_blocked_trial_permutation() -> None:
    s59 = _load_script("59_stage3_8_ocular_speech_tracking.py")
    rng = np.random.default_rng(3815)

    # 3 subjects, 8 trials each, 5 windows per trial, uneven speaker counts per subject
    subj_trial_labels = {
        1: [0, 0, 0, 1, 1, 2, 2, 3],
        2: [1, 1, 1, 2, 2, 3, 3, 0],
        3: [3, 3, 2, 2, 0, 0, 1, 1],
    }
    y_list, tid_list, sub_list = [], [], []
    tid = 0
    for s, labels in subj_trial_labels.items():
        for lbl in labels:
            for _ in range(5):
                y_list.append(lbl)
                tid_list.append(tid)
                sub_list.append(s)
            tid += 1
    y_ev = np.array(y_list, dtype=np.int64)
    trial_ids_ev = np.array(tid_list, dtype=np.int64)
    subjects_ev = np.array(sub_list, dtype=np.int64)

    saw_different = False
    for _ in range(10):
        perm_y = s59._permute_labels_within_subject_trials(
            y_ev,
            rng=rng,
            trial_ids_ev=trial_ids_ev,
            subjects_ev=subjects_ev,
        )
        if not np.array_equal(perm_y, y_ev):
            saw_different = True

        # 1) Trial-consistency: all windows of a trial share the exact same permuted label
        for t in np.unique(trial_ids_ev):
            vals = perm_y[trial_ids_ev == t]
            assert np.all(vals == vals[0])

        # 2) Preserved per-subject speaker counts
        for s in (1, 2, 3):
            m = subjects_ev == s
            assert np.array_equal(
                np.bincount(perm_y[m], minlength=4),
                np.bincount(y_ev[m], minlength=4),
            )
    assert saw_different
