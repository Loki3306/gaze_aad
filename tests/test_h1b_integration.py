"""Integration tests for optional gammatone8_modeq4_8_qmatch configuration (Exp H1b)."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from unittest.mock import patch

import numpy as np

from src.preprocessing.multiband_audio import make_multiband_candidate_bank

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_script_24():
    p = REPO_ROOT / "scripts" / "24_train_ref_c.py"
    spec = importlib.util.spec_from_file_location("train_ref_c_mod_h1b", p)
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(mod)
    return mod


def test_h1b_deterministic_finite_ordered_and_qmatch_equalized() -> None:
    rng = np.random.default_rng(17)
    N, K, T, M = 12, 4, 640, 8
    audio_list = [rng.normal(0.0, 1.0, size=(N, T, M)).astype(np.float32) for _ in range(K)]
    audio_list[0] *= 2.5  # asymmetric raw scale
    data_a = {"audio": [a.copy() for a in audio_list], "att_idxs": rng.integers(0, K, size=N)}
    data_b = {"audio": [a.copy() for a in audio_list], "att_idxs": (data_a["att_idxs"] + 1) % K}

    bank1 = make_multiband_candidate_bank(data_a, construction="qmatch", equalize_mod_4_8=True)
    bank2 = make_multiband_candidate_bank(data_a, construction="qmatch", equalize_mod_4_8=True)
    bank_diff_lbl = make_multiband_candidate_bank(data_b, construction="qmatch", equalize_mod_4_8=True)

    # 1. Deterministic & 2. Finite & 4. Shape
    assert bank1["A"].shape == (N, K, T, M)
    assert np.all(np.isfinite(bank1["A"]))
    assert np.array_equal(bank1["A"], bank2["A"])

    # 7. No label dependency (changing att_idxs leaves transformed audio bit-for-bit identical)
    assert np.array_equal(bank1["A"], bank_diff_lbl["A"])
    # 3. Candidate ordering preserved
    assert np.array_equal(bank1["pos"], data_a["att_idxs"])

    # 5. Qmatch equality after full transformation
    for i in range(N):
        for m in range(M):
            s_vals = np.sort(bank1["A"][i, :, :, m], axis=1)
            for k in range(1, K):
                assert np.allclose(s_vals[0], s_vals[k], atol=1e-4)

    # 8. No cross-window or cross-trial operation: modifying window 5 leaves window 0 identical
    data_mut = {"audio": [a.copy() for a in audio_list], "att_idxs": data_a["att_idxs"].copy()}
    data_mut["audio"][2][5] += 10.0
    bank_mut = make_multiband_candidate_bank(data_mut, construction="qmatch", equalize_mod_4_8=True)
    assert np.array_equal(bank1["A"][0], bank_mut["A"][0])

    # 10. Original gammatone8 bank remains unchanged and distinct from modeq4_8
    bank_orig_1 = make_multiband_candidate_bank(data_a, construction="qmatch", equalize_mod_4_8=False)
    bank_orig_2 = make_multiband_candidate_bank(data_a, construction="qmatch")
    assert np.array_equal(bank_orig_1["A"], bank_orig_2["A"])
    assert not np.allclose(bank1["A"], bank_orig_1["A"])


def test_h1b_cli_1fold_smoke_probe_and_model_share_bank(tmp_path: Path) -> None:
    mod = _load_script_24()
    rng = np.random.default_rng(123)
    n_trials, win_per_trial, T, C, K, M = 40, 2, 640, 6, 4, 8
    N = n_trials * win_per_trial

    fake_data = {
        "eeg": rng.normal(0.0, 1.0, size=(N, T, C)).astype(np.float32),
        "audio": [rng.normal(0.0, 1.0, size=(N, T, M)).astype(np.float32) for _ in range(K)],
        "att_idxs": np.repeat(np.arange(n_trials) % K, win_per_trial).astype(np.int64),
        "trial_ids": np.repeat(np.arange(n_trials), win_per_trial).astype(np.int64),
        "trial_meta_ids": np.arange(n_trials, dtype=np.int64),
        "trial_meta_att_idx": (np.arange(n_trials) % K).astype(np.int64),
        "trial_meta_subject": np.array([1 if i < 20 else 2 for i in range(n_trials)], dtype=np.int64),
        "trial_meta_tid": np.array([f"eval_{i + 1:03d}" for i in range(n_trials)], dtype=object),
    }
    fake_folds = [
        {
            "fold": 0,
            "setting": "within",
            "train_trials": [f"eval_{i + 1:03d}" for i in range(32)],
            "test_trials": [f"eval_{i + 1:03d}" for i in range(32, 40)],
        }
    ]

    with (
        patch.object(mod, "build_eeg_subset_dataset", return_value=fake_data) as mock_build,
        patch.object(mod, "load_within_splits", return_value=fake_folds),
        patch.object(mod, "collect_environment_metadata", return_value={"env": "test"}),
    ):
        res = mod.main([
            "--norm-mode", "group",
            "--n-segments", "5",
            "--lambda-nce", "0.3",
            "--loss-mode", "L3",
            "--audio-feature-type", "gammatone8_modeq4_8_qmatch",
            "--audio-n-bands", "8",
            "--epochs", "1",
            "--batch-size", "4",
            "--folds", "0",
            "--n-boot", "10",
            "--out-dir", str(tmp_path),
            "--cpu",
        ])

    assert mock_build.call_args.kwargs["audio_feature_type"] == "gammatone8_modeq4_8_qmatch"
    assert res["metadata"]["audio_feature_type"] == "gammatone8_modeq4_8_qmatch"
    assert res["metadata"]["audio_n_bands"] == 8
    assert res["metadata"]["audio_only_probe"]["construction"] == "qmatch_modeq4_8_mb8"
    assert res["metadata"]["audio_only_probe"]["accuracy"] <= 0.28
    assert res["fold_metrics"][0]["zero_couple_max_abs"] <= 1e-6


def test_h1b_cache_alias_reuses_gammatone8_cache_and_skips_reextraction(tmp_path: Path) -> None:
    import pandas as pd
    import src.data.maestro_builder as mb
    from src.data.hf_streaming import PINNED_REVISION

    cdir = tmp_path
    eeg_dir = cdir / "preprocessed_64hz_v2_temporal_6ch_fc_cp_good_subset_car"
    gt_dir = cdir / "preprocessed_64hz_mb_gammatone8"
    eeg_dir.mkdir(parents=True, exist_ok=True)
    gt_dir.mkdir(parents=True, exist_ok=True)

    T = 1920
    rng = np.random.default_rng(5)
    eeg = rng.normal(size=(T, 6)).astype(np.float32)
    aud_bb = [rng.normal(size=(T, 1)).astype(np.float32) for _ in range(4)]
    aud_mb = [rng.normal(size=(T, 8)).astype(np.float32) for _ in range(4)]

    np.savez_compressed(
        eeg_dir / "S01_eval_001.npz",
        eeg=eeg,
        **{f"aud_{k}": aud_bb[k] for k in range(4)},
        preproc_version=np.array("v2"),
        subject_id=np.array("S01"),
        trial_id=np.array("eval_001"),
        montage=np.array("temporal_6ch_fc_cp"),
        ref_mode=np.array("good_subset_car"),
        align_mode=np.array("legacy"),
        bad_ch_policy=np.array("keep"),
        timing_fingerprint=np.array("fp1"),
        hf_revision=np.array(PINNED_REVISION),
        detected_bads_json=np.array("[]"),
        bad_mask=np.zeros(6, dtype=np.int64),
    )
    np.savez_compressed(
        gt_dir / "S01_eval_001.npz",
        **{f"aud_{k}": aud_mb[k] for k in range(4)},
        preproc_version=np.array("v2"),
        audio_feature_type=np.array("gammatone8"),
        n_audio_bands=np.array(8, dtype=np.int64),
        gammatone_channels=np.array(28, dtype=np.int64),
        subject_id=np.array("S01"),
        trial_id=np.array("eval_001"),
        align_mode=np.array("legacy"),
        timing_fingerprint=np.array("fp1"),
        hf_revision=np.array(PINNED_REVISION),
    )

    fake_meta = {
        "trials": pd.DataFrame([{"trial_id": "eval_001", "kind": "main", "attended_speaker": 1}]),
        "audio_layout": {"speakers": [{"speaker": k, "attendable": True} for k in range(1, 5)]},
    }
    with (
        patch.object(mb, "load_metadata_bundle", return_value=fake_meta),
        patch.object(mb, "fetch_json_file", return_value={}),
        patch.object(mb, "extract_trial_multiband_envelopes", side_effect=AssertionError("should not extract")) as m_ext,
    ):
        d_alias = mb.build_eeg_subset_dataset(
            montage="temporal_6ch_fc_cp",
            subjects=["S01"],
            trial_ids=["eval_001"],
            window_sec=10.0,
            hop_sec=5.0,
            cache_dir=cdir,
            ref_mode="good_subset_car",
            align_mode="legacy",
            cache_version="v2_repaired",
            bad_ch_policy="keep",
            audio_feature_type="gammatone8_modeq4_8_qmatch",
            n_audio_bands=8,
        )
        d_gt = mb.build_eeg_subset_dataset(
            montage="temporal_6ch_fc_cp",
            subjects=["S01"],
            trial_ids=["eval_001"],
            window_sec=10.0,
            hop_sec=5.0,
            cache_dir=cdir,
            ref_mode="good_subset_car",
            align_mode="legacy",
            cache_version="v2_repaired",
            bad_ch_policy="keep",
            audio_feature_type="gammatone8",
            n_audio_bands=8,
        )
        d_bb = mb.build_eeg_subset_dataset(
            montage="temporal_6ch_fc_cp",
            subjects=["S01"],
            trial_ids=["eval_001"],
            window_sec=10.0,
            hop_sec=5.0,
            cache_dir=cdir,
            ref_mode="good_subset_car",
            align_mode="legacy",
            cache_version="v2_repaired",
            bad_ch_policy="keep",
            audio_feature_type="broadband",
        )
        assert m_ext.call_count == 0
    assert not (cdir / "preprocessed_64hz_mb_gammatone8_modeq4_8_qmatch").exists()
    for k in range(4):
        assert np.array_equal(d_alias["audio"][k], d_gt["audio"][k])
        assert d_bb["audio"][k].shape == (5, 640, 1)


def test_vectorized_multiband_coupling_matches_reference_loop() -> None:
    import torch
    from src.models.ref_c_aad import RefCAADModel

    torch.manual_seed(42)
    for n_seg in (1, 5):
        model = RefCAADModel(n_eeg_ch=6, norm_mode="group", n_segments=n_seg, audio_n_bands=8)
        with torch.no_grad():
            model.band_logits.copy_(torch.linspace(-0.5, 0.5, 8))
        model.eval()
        eeg = torch.randn(4, 640, 6)
        aud = [torch.randn(4, 640, 8) for _ in range(4)]

        with torch.no_grad():
            out_vec = model(eeg=eeg, audio=aud)
            brain_enc = out_vec["brain_enc"]
            encs_ref = [
                torch.stack([model.audio_encoder(a[:, :, m : m + 1]) for m in range(8)], dim=1)
                for a in aud
            ]
            w = torch.softmax(model.band_logits, dim=0)
            cand_scores = []
            for e_mb in encs_ref:
                bs = torch.stack(
                    [model.head.single_candidate_score(brain_enc, e_mb[:, m]) for m in range(8)],
                    dim=1,
                )
                cand_scores.append((bs * w.unsqueeze(0)).sum(dim=1))
            s_ref = torch.stack(cand_scores, dim=1)
            couple_ref = s_ref - s_ref.mean(dim=1, keepdim=True)

        assert torch.allclose(out_vec["couple_logits"], couple_ref, atol=1e-5)
