"""End-to-end unit tests for Stage 3.6 Split-Locked Confirmatory Freeze (`scripts/54_...`)."""
from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent


def _load_s36():
    p = REPO_ROOT / "scripts" / "54_stage3_6_confirmatory_audit_and_run.py"
    spec = importlib.util.spec_from_file_location("stage3_6_confirm_mod", p)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_uniform_52_12_16_20_split_manifest_exact_stratification() -> None:
    s36 = _load_s36()
    # 100 contents (25 per speaker), 2 subjects, 5 windows per trial -> 1,000 windows
    contents_100 = [f"eval_{i:03d}" for i in range(1, 101)]
    spk_of_c = {c: (i % 4) for i, c in enumerate(contents_100)}
    folds = []
    for f in range(5):
        te = [c for idx, c in enumerate(contents_100) if (idx // 4) % 5 == f]
        tr = [c for c in contents_100 if c not in set(te)]
        folds.append({"fold": f, "setting": "within", "train_trials": tr, "test_trials": te})

    ctid_list, y_list = [], []
    for _ in range(2):
        for c in contents_100:
            for _ in range(5):
                ctid_list.append(c)
                y_list.append(spk_of_c[c])
    ctid = np.array(ctid_list, dtype=str)
    y_all = np.array(y_list, dtype=np.int64)

    m1 = s36.build_confirmatory_split_manifest(folds, ctid, y_all, n_perm=5, base_seed=42)
    m2 = s36.build_confirmatory_split_manifest(folds, ctid, y_all, n_perm=5, base_seed=42)
    assert m1 == m2, "Manifest must be 100% deterministic!"

    for mf in m1["folds"]:
        assert mf["n_contents"] == {"train": 52, "inner_val": 12, "calibration": 16, "outer_test": 20}
        # Verify speaker balance in every split
        for key, expected_per_spk in (
            ("train_contents", 13),
            ("inner_val_contents", 3),
            ("calibration_contents", 4),
            ("outer_test_contents", 5),
        ):
            ys = [spk_of_c[c] for c in mf[key]]
            assert np.array_equal(np.bincount(ys, minlength=4), np.full(4, expected_per_spk))


def test_richeeg96_strictly_excludes_inner_val_calibration_and_test() -> None:
    s36 = _load_s36()
    rng = np.random.default_rng(7)
    contents = [f"eval_{i:03d}" for i in range(1, 21)]  # 20 contents
    folds = []
    for f in range(5):
        te = contents[f * 4 : (f + 1) * 4]
        tr = [c for c in contents if c not in set(te)]
        folds.append({"fold": f, "setting": "within", "train_trials": tr, "test_trials": te})

    n_win = 20 * 5
    ctid = np.repeat(contents, 5)
    y_clean = np.repeat(np.arange(20) % 4, 5).astype(np.int64)
    eeg = rng.standard_normal((n_win, 640, 6)).astype(np.float32)
    manifest = s36.build_confirmatory_split_manifest(folds, ctid, y_clean, n_perm=2, base_seed=42)

    res_clean = s36.fit_eval_richeeg96_split_locked(eeg, y_clean, manifest)

    # Poison non-train labels for Fold 0 individually to prove RichEEG96 never touches inner_val, cal, or test
    mf0 = manifest["folds"][0]
    y_poison = y_clean.copy()
    for key in ("inner_val_gidx", "calibration_gidx", "outer_test_gidx"):
        y_poison[np.asarray(mf0[key], dtype=np.int64)] = 999
    manifest_f0 = {**manifest, "folds": [mf0]}
    res_p0 = s36.fit_eval_richeeg96_split_locked(eeg, y_poison, manifest_f0)
    te0 = np.asarray(mf0["outer_test_gidx"], dtype=np.int64)
    assert np.allclose(res_clean["cal"][0]["spk"], res_p0["cal"][0]["spk"])
    assert np.allclose(res_clean["te"]["real"]["spk"][te0], res_p0["te"]["real"]["spk"][te0])


def test_end_to_end_confirmatory_workers_and_full_stack_permutation_null(tmp_path: Path) -> None:
    s36 = _load_s36()
    rng = np.random.default_rng(123)
    # 20 contents (5 per speaker), 2 subjects, 5 windows/trial = 200 windows
    contents = [f"eval_{i:03d}" for i in range(1, 21)]
    spk_of_c = {c: (i % 4) for i, c in enumerate(contents)}
    folds = []
    for f in range(5):
        te = [c for i, c in enumerate(contents) if (i // 4) == f]
        tr = [c for c in contents if c not in set(te)]
        folds.append({"fold": f, "setting": "within", "train_trials": tr, "test_trials": te})

    n_trials = 40
    n_win = n_trials * 5
    trial_meta_ids = np.arange(n_trials, dtype=np.int64)
    trial_meta_subj = np.array([1 if ti < 20 else 2 for ti in range(n_trials)], dtype=np.int64)
    trial_meta_tid = np.array([contents[ti % 20] for ti in range(n_trials)], dtype=str)
    trial_meta_att = np.array([spk_of_c[c] for c in trial_meta_tid], dtype=np.int64)

    trial_ids = np.repeat(trial_meta_ids, 5)
    win_pos = np.tile(np.arange(5, dtype=np.int64), n_trials)
    subjects = np.repeat(trial_meta_subj, 5)
    ctid = np.repeat(trial_meta_tid, 5)
    y_all = np.repeat(trial_meta_att, 5)

    eeg = rng.standard_normal((n_win, 640, 6)).astype(np.float32) * 0.5
    data = {
        "eeg": eeg,
        "audio": [rng.standard_normal((n_win, 640, 8)).astype(np.float32) for _ in range(4)],
        "att_idxs": y_all,
        "trial_ids": trial_ids,
        "trial_meta_ids": trial_meta_ids,
        "trial_meta_subject": trial_meta_subj,
        "trial_meta_tid": trial_meta_tid,
        "trial_meta_att_idx": trial_meta_att,
    }
    bank = {
        "A": rng.standard_normal((n_win, 4, 640, 8)).astype(np.float32),
        "pos": y_all.copy(),
        "spk_meaningful": True,
    }
    has_imu = np.ones(n_win, dtype=bool)
    has_imu[:5] = False  # Simulate 1 missing IMU trial -> tests exact zero fallback
    slow = rng.standard_normal((n_win, 640, 8)).astype(np.float32) * 0.2
    fast = rng.standard_normal((n_win, 640, 10)).astype(np.float32) * 0.2
    slow[~has_imu] = 0.0
    fast[~has_imu] = 0.0
    sv2, fv2 = s36.compute_world_yaw(slow, fast, has_imu, trial_ids, win_pos)

    manifest = s36.build_confirmatory_split_manifest(folds, ctid, y_all, n_perm=3, base_seed=42)
    dev = torch.device("cpu")

    # Run 2 H1b seeds & 2 Joint seeds on identical split manifest
    for hs in (42, 100):
        s36.train_eval_h1b_seed(
            data=data, bank=bank, manifest=manifest, seed=hs, device=dev,
            out_dir=tmp_path, epochs=1, patience=1, batch_size=32,
        )
    for idx_j, js in enumerate((42, 100)):
        s36.train_eval_joint_seed(
            eeg_all=eeg, sv2=sv2, fv2=fv2, has_imu=has_imu, y_all=y_all,
            manifest=manifest, seed=js, device=dev, out_dir=tmp_path,
            pre_ep_eeg=1, pre_ep_imu=1, ft_ep=1, patience=1, batch_size=64,
            also_train_lf_bieeg=(idx_j == 0),
        )
    r_res = s36.fit_eval_richeeg96_split_locked(eeg, y_all, manifest)

    # Aggregate both H1b seeds and verify identical calibration indices
    h1b_cal = {f: np.zeros((len(manifest["folds"][f]["calibration_gidx"]), 4)) for f in range(5)}
    h1b_te = {"real": np.zeros((n_win, 4)), "zero_eeg": np.zeros((n_win, 4)), "rev_eeg": np.zeros((n_win, 4)), "perms": np.zeros((3, n_win, 4))}
    for hs in (42, 100):
        zh = np.load(tmp_path / f"worker_h1b_s{hs}.npz", allow_pickle=True)
        assert float(zh["zero_couple_max"]) <= 1e-6
        h1b_te["real"] += zh["te_real"] / 2.0
        h1b_te["zero_eeg"] += zh["te_zero"] / 2.0
        h1b_te["rev_eeg"] += zh["te_rev"] / 2.0
        h1b_te["perms"] += zh["te_perms"] / 2.0
        for f in range(5):
            assert np.array_equal(zh[f"cal_gidx_f{f}"], np.asarray(manifest["folds"][f]["calibration_gidx"]))
            h1b_cal[f] += zh[f"cal_real_f{f}"] / 2.0

    e_cal = {f: {k: np.zeros((len(manifest["folds"][f]["calibration_gidx"]), 4 if k == "spk" else 2)) for k in ("spk", "hemi", "ecc")} for f in range(5)}
    i_cal = {f: {k: np.zeros((len(manifest["folds"][f]["calibration_gidx"]), 4 if k == "spk" else 2)) for k in ("spk", "hemi", "ecc")} for f in range(5)}
    j_cal = {f: {k: np.zeros((len(manifest["folds"][f]["calibration_gidx"]), 4 if k == "joint" else 2)) for k in ("joint", "hemi", "ecc")} for f in range(5)}
    e_te = {c: {"spk": np.zeros((n_win, 4)), "hemi": np.zeros((n_win, 2)), "ecc": np.zeros((n_win, 2))} for c in ("real", "rev_eeg")}
    i_te = {c: {"spk": np.zeros((n_win, 4)), "hemi": np.zeros((n_win, 2)), "ecc": np.zeros((n_win, 2))} for c in ("real", "rev_imu")}
    j_conds = ("real", "zero_both", "zero_eeg", "zero_imu", "shuf_eeg", "shuf_imu", "rev_imu", "rev_eeg")
    j_te = {c: {"joint": np.zeros((n_win, 4)), "hemi": np.zeros((n_win, 2)), "ecc": np.zeros((n_win, 2))} for c in j_conds}
    lf_hemi = None
    for js in (42, 100):
        zj = np.load(tmp_path / f"worker_joint_s{js}.npz", allow_pickle=True)
        assert float(zj["zero_max"]) <= 1e-6
        if bool(zj["also_train_lf_bieeg"]):
            lf_hemi = zj["lf_hemi_te"]
        for c in ("real", "rev_eeg"):
            for k in ("spk", "hemi", "ecc"):
                e_te[c][k] += zj[f"e_te_{c}_{k}"] / 2.0
        for c in ("real", "rev_imu"):
            for k in ("spk", "hemi", "ecc"):
                i_te[c][k] += zj[f"i_te_{c}_{k}"] / 2.0
        for c in j_conds:
            for k in ("joint", "hemi", "ecc"):
                j_te[c][k] += zj[f"j_te_{c}_{k}"] / 2.0
        for f in range(5):
            for k in ("spk", "hemi", "ecc"):
                e_cal[f][k] += zj[f"e_cal_f{f}_{k}"] / 2.0
                i_cal[f][k] += zj[f"i_cal_f{f}_{k}"] / 2.0
            for k in ("joint", "hemi", "ecc"):
                j_cal[f][k] += zj[f"j_cal_f{f}_{k}"] / 2.0

    eval_res = s36.fit_and_evaluate_confirmatory_system(
        manifest=manifest, y_all=y_all, has_imu=has_imu, trial_ids=trial_ids,
        win_pos=win_pos, content_tid=ctid, subjects=subjects,
        h1b_cal=h1b_cal, h1b_te=h1b_te, e_cal=e_cal, e_te=e_te,
        i_cal=i_cal, i_te=i_te, j_cal=j_cal, j_te=j_te,
        r_cal=r_res["cal"], r_te=r_res["te"], n_boot=50,
    )
    assert set(eval_res["negative_controls"].keys()) == {
        "zero_both", "zero_eeg", "zero_imu", "shuffled_eeg", "shuffled_imu", "time_rev_imu", "time_rev_eeg"
    }
    assert "STAGE3_6_FULL_FACTORIZED" in eval_res["maestro_recording_null_benchmark"]

    stat_frac = rng.uniform(0.5, 1.0, size=n_win)
    g_az = rng.uniform(-25.0, 25.0, size=n_win)
    g_vf = np.ones(n_win)
    strata = s36.compute_motion_and_gaze_strata_cis(
        real_probs=eval_res["real_probs"], e_hemi=e_te["real"]["hemi"], lf_hemi=lf_hemi,
        y_all=y_all, has_imu=has_imu, stat_frac=stat_frac, has_gaze=True,
        g_az=g_az, g_vf=g_vf, content_tid=ctid, trial_ids=trial_ids, n_boot=50,
    )
    assert len(strata) >= 4
    md = s36.format_confirmatory_report(
        manifest=manifest, manifest_sha="abcd" * 16, audio_probe_acc=0.2512,
        layout_info={"pinned_revision": s36.PINNED_REVISION, "sha256": "1234" * 16, "raw_parsed": {"S1": -67.5}},
        eval_res=eval_res, strata_rows=strata, h1b_seeds=[42, 100], joint_seeds=[42, 100],
        zero_couple_max=0.0, zero_af_max=0.0,
    )
    assert "Exact MAESTRO Full-Stack Recording-Permutation Benchmark" in md
    assert "magnetometer not used" in md
