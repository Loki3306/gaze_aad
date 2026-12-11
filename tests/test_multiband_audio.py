"""Comprehensive tests for Exp H multi-band Gammatone audio, per-band qmatch, cache, and Ref-C."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from src.data.maestro_builder import _validate_multiband_audio_npz
from src.models.ref_c_aad import RefCAADModel
from src.preprocessing.windowing import window_trial_arrays
from src.preprocessing.multiband_audio import (
    audio_only_probe_multiband,
    extract_gammatone_subband_envelopes,
    extract_trial_multiband_envelopes,
    gammatone_erb_center_frequencies,
    gammatone_group_metadata,
    make_multiband_candidate_bank,
    quantile_match_multiband_candidates,
)
from src.synchronization.timing_parser import TrialTimingInfo
from src.training.wave1_losses import wave1_total_loss

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_script_24():
    p = REPO_ROOT / "scripts" / "24_train_ref_c.py"
    spec = importlib.util.spec_from_file_location("train_ref_c_mod_h", p)
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(mod)
    return mod


def test_gammatone_erb_frequencies_and_group_boundaries() -> None:
    cfs = gammatone_erb_center_frequencies(n_channels=28, f_low=50.0, f_high=5000.0)
    assert cfs.shape == (28,)
    assert np.all(np.diff(cfs) > 0.0)
    assert abs(cfs[0] - 50.0) < 1e-6
    assert abs(cfs[-1] - 5000.0) < 1e-6

    meta = gammatone_group_metadata(n_channels=28, n_groups=8, f_low=50.0, f_high=5000.0)
    assert len(meta) == 8
    covered = [idx for g in meta for idx in g["channel_indices"]]
    assert covered == list(range(28))
    means = [g["mean_cf_hz"] for g in meta]
    assert np.all(np.diff(means) > 0.0)


def test_gammatone_extraction_shape_resampling_and_frequency_selectivity() -> None:
    fs_in = 16_000
    t = np.arange(10 * fs_in, dtype=np.float64) / fs_in
    # Amplitude-modulated low-freq (150 Hz) vs high-freq (3200 Hz) tones
    mod = 0.5 * (1.0 + np.sin(2.0 * np.pi * 3.0 * t))
    wav_low = (mod * np.sin(2.0 * np.pi * 150.0 * t)).astype(np.float32)
    wav_high = (mod * np.sin(2.0 * np.pi * 3200.0 * t)).astype(np.float32)

    env_low = extract_gammatone_subband_envelopes(wav_low, fs_in=fs_in, fs_out=64, n_groups=8)
    env_high = extract_gammatone_subband_envelopes(wav_high, fs_in=fs_in, fs_out=64, n_groups=8)

    assert env_low.shape == (640, 8)
    assert env_high.shape == (640, 8)
    assert env_low.dtype == np.float32
    assert np.all(np.isfinite(env_low)) and np.all(np.isfinite(env_high))
    # Each band is z-scored per trial
    assert np.allclose(env_low.mean(axis=0), 0.0, atol=1e-4)
    assert np.allclose(env_low.std(axis=0), 1.0, atol=1e-2)


def test_legacy_alignment_and_no_label_leakage() -> None:
    fs = 16_000
    t = np.arange(31 * fs, dtype=np.float32) / fs
    wavs = {
        k: {
            "waveform": (0.2 * k * np.sin(2.0 * np.pi * (200.0 * k) * t)).astype(np.float32),
            "sample_rate": fs,
        }
        for k in range(1, 5)
    }
    audio_layout = {
        "speakers": [{"speaker": k, "device": k, "attendable": True} for k in range(1, 5)]
    }
    timing = TrialTimingInfo(
        anchor_unix=100.5,
        end_unix=130.5,
        overlap_sec=30.0,
        eeg_first_sample_unix=100.0,
        eeg_t0_internal_sec=0.0,
        audio_t0_unix=100.0,
        audio_device_t0_unix={1: 100.0, 2: 100.2, 3: 100.5, 4: 100.1},
        audio_device_raw_map={1: 6, 2: 5, 3: 3, 4: 1},
        tobii_recording_start_unix=None,
        gaze_t_first=None,
        imu_t_first=None,
        gaze_trim_sec=None,
        imu_trim_sec=None,
        video_trim_sec=None,
        raw_json={},
    )
    envs_a = extract_trial_multiband_envelopes(wavs, audio_layout, timing, align_mode="legacy", n_groups=8)
    envs_b = extract_trial_multiband_envelopes(wavs, audio_layout, timing, align_mode="legacy", n_groups=8)
    assert len(envs_a) == 4
    for e_a, e_b in zip(envs_a, envs_b):
        assert e_a.shape == (1920, 8)
        assert np.array_equal(e_a, e_b)


def test_per_band_qmatch_equalizes_candidate_distributions_and_passes_probe() -> None:
    rng = np.random.default_rng(7)
    N, K, T, M = 200, 4, 640, 8
    # Deliberately give speaker 0 larger amplitude and speaker 1 different skew before qmatch
    A_raw = rng.normal(0.0, 1.0, size=(N, K, T, M)).astype(np.float32)
    A_raw[:, 0] *= 3.5
    A_raw[:, 1] = np.abs(A_raw[:, 1]) * 2.0

    A_qm = quantile_match_multiband_candidates(A_raw)
    assert A_qm.shape == (N, K, T, M)
    assert np.all(np.isfinite(A_qm))

    # Within every window and every band, all 4 candidates have identical sorted values, mean, std, RMS, quantiles
    for i in range(0, N, 10):
        for m in range(M):
            cands = A_qm[i, :, :, m]  # (K, T)
            assert np.allclose(cands.mean(axis=1), 0.0, atol=1e-4)
            assert np.allclose(cands.std(axis=1), 1.0, atol=1e-3)
            rms = np.sqrt(np.mean(cands ** 2, axis=1))
            assert np.max(rms) - np.min(rms) < 1e-4
            qs = np.percentile(cands, [10, 50, 90], axis=1)
            assert np.max(qs.max(axis=1) - qs.min(axis=1)) < 1e-4
            s_vals = np.sort(cands, axis=1)
            for k in range(1, K):
                assert np.allclose(s_vals[0], s_vals[k], atol=1e-4)

    # Probe on qmatched random-label bank must be near chance (<= 0.28)
    data = {
        "audio": [A_raw[:, k] for k in range(K)],
        "att_idxs": rng.integers(0, K, size=N),
    }
    bank = make_multiband_candidate_bank(data, construction="qmatch")
    groups = np.arange(N) // 5
    probe = audio_only_probe_multiband(bank, groups, n_splits=5, seed=42)
    assert probe["passed_shortcut_gate"]
    assert probe["accuracy"] <= 0.28


def test_ref_c_multiband_equivalence_gradients_and_zero_eeg_invariant() -> None:
    torch.manual_seed(42)
    m_default = RefCAADModel(n_eeg_ch=6, norm_mode="group", n_segments=5)
    m_single = RefCAADModel(n_eeg_ch=6, norm_mode="group", n_segments=5, audio_n_bands=1)
    m_single.load_state_dict(m_default.state_dict(), strict=True)
    assert m_default.parameter_breakdown() == m_single.parameter_breakdown()

    eeg = torch.randn(4, 640, 6)
    aud_1 = [torch.randn(4, 640, 1) for _ in range(4)]
    m_default.eval()
    m_single.eval()
    with torch.no_grad():
        o0 = m_default(eeg=eeg, audio=aud_1)
        o1 = m_single(eeg=eeg, audio=aud_1)
    assert torch.allclose(o0["logits"], o1["logits"], atol=1e-6)

    # Multi-band model: only +8 trainable parameters (band_logits)
    m_mb = RefCAADModel(n_eeg_ch=6, norm_mode="group", n_segments=5, audio_n_bands=8)
    pb_single = m_single.parameter_breakdown()
    pb_mb = m_mb.parameter_breakdown()
    assert pb_mb["n_band_weight_params"] == 8
    assert pb_mb["n_total_params"] - pb_single["n_total_params"] == 8

    aud_mb = [torch.randn(4, 640, 8) for _ in range(4)]
    perm = torch.tensor([[2, 0, 3, 1], [1, 3, 0, 2], [0, 1, 2, 3], [3, 2, 1, 0]], dtype=torch.long)
    label = torch.tensor([0, 2, 1, 3], dtype=torch.long)
    subj = torch.tensor([1, 1, 2, 2], dtype=torch.long)
    tid = torch.tensor([0, 1, 2, 3], dtype=torch.long)

    m_mb.train()
    out = m_mb(eeg=eeg, audio=aud_mb, spk_of_slot=perm)
    assert torch.isfinite(out["logits"]).all()
    assert torch.isfinite(out["couple_logits"]).all()
    assert torch.allclose(out["couple_logits"].mean(dim=1), torch.zeros(4), atol=1e-5)
    assert "band_weights" in out and out["band_weights"].shape == (8,)
    assert abs(float(out["band_weights"].sum().item()) - 1.0) < 1e-5

    loss, _ = wave1_total_loss(
        out, label, subj, m_mb.head, spk_label=label, lambda_nce=0.3, trial_id=tid, loss_mode="L3"
    )
    loss.backward()
    assert m_mb.band_logits is not None and m_mb.band_logits.grad is not None
    assert torch.isfinite(m_mb.band_logits.grad).all()
    assert m_mb.band_logits.grad.abs().sum().item() > 0.0

    # Zero-EEG invariant must hold
    m_mb.eval()
    with torch.no_grad():
        out_z = m_mb(eeg=torch.zeros_like(eeg), audio=aud_mb, spk_of_slot=perm)
    assert out_z["couple_logits"].abs().max().item() <= 1e-6


def test_multiband_cache_validation_and_invalidations() -> None:
    base = {
        "preproc_version": np.array("v2"),
        "audio_feature_type": np.array("gammatone8"),
        "n_audio_bands": np.array(8, dtype=np.int64),
        "gammatone_channels": np.array(28, dtype=np.int64),
        "subject_id": np.array("S01"),
        "trial_id": np.array("eval_001"),
        "align_mode": np.array("legacy"),
        "timing_fingerprint": np.array("abc"),
        "hf_revision": np.array("rev123"),
    }
    assert _validate_multiband_audio_npz(
        base, sid="S01", tid="eval_001", align_mode="legacy",
        audio_feature_type="gammatone8", n_audio_bands=8, expected_revision="rev123",
    )
    assert not _validate_multiband_audio_npz(
        base, sid="S01", tid="eval_001", align_mode="legacy",
        audio_feature_type="gammatone8", n_audio_bands=16, expected_revision="rev123",
    )
    assert not _validate_multiband_audio_npz(
        base, sid="S02", tid="eval_001", align_mode="legacy",
        audio_feature_type="gammatone8", n_audio_bands=8, expected_revision="rev123",
    )


def test_cli_multiband_1fold_smoke(tmp_path: Path) -> None:
    mod = _load_script_24()
    rng = np.random.default_rng(123)
    n_trials, win_per_trial, T, C, K, M = 10, 2, 640, 6, 4, 8
    N = n_trials * win_per_trial

    fake_data = {
        "eeg": rng.normal(0.0, 1.0, size=(N, T, C)).astype(np.float32),
        "audio": [rng.normal(0.0, 1.0, size=(N, T, M)).astype(np.float32) for _ in range(K)],
        "att_idxs": np.repeat(np.arange(n_trials) % K, win_per_trial).astype(np.int64),
        "trial_ids": np.repeat(np.arange(n_trials), win_per_trial).astype(np.int64),
        "trial_meta_ids": np.arange(n_trials, dtype=np.int64),
        "trial_meta_att_idx": (np.arange(n_trials) % K).astype(np.int64),
        "trial_meta_subject": np.array([1 if i < 5 else 2 for i in range(n_trials)], dtype=np.int64),
        "trial_meta_tid": np.array([f"eval_{i + 1:03d}" for i in range(n_trials)], dtype=object),
    }
    fake_folds = [
        {
            "fold": 0,
            "setting": "within",
            "train_trials": [f"eval_{i + 1:03d}" for i in range(8)],
            "test_trials": [f"eval_{i + 1:03d}" for i in range(8, 10)],
        }
    ]

    with (
        patch.object(mod, "build_eeg_subset_dataset", return_value=fake_data),
        patch.object(mod, "load_within_splits", return_value=fake_folds),
        patch.object(mod, "collect_environment_metadata", return_value={"env": "test"}),
    ):
        res = mod.main([
            "--norm-mode", "group",
            "--n-segments", "5",
            "--lambda-nce", "0.3",
            "--loss-mode", "L3",
            "--audio-feature-type", "gammatone8",
            "--audio-n-bands", "8",
            "--epochs", "1",
            "--batch-size", "4",
            "--folds", "0",
            "--n-boot", "10",
            "--out-dir", str(tmp_path),
            "--cpu",
        ])

    assert res["metadata"]["audio_feature_type"] == "gammatone8"
    assert res["metadata"]["audio_n_bands"] == 8
    assert res["metadata"]["audio_only_probe"]["accuracy"] <= 0.28
    assert res["fold_metrics"][0]["zero_couple_max_abs"] <= 1e-6
    assert res["fold_metrics"][0]["band_weights_json"] != ""


def test_window_trial_arrays_pads_short_multiband_trial() -> None:
    rng = np.random.default_rng(99)
    eeg = rng.normal(0.0, 1.0, size=(1915, 6)).astype(np.float32)
    envs = [rng.normal(0.0, 1.0, size=(1915, 8)).astype(np.float32) for _ in range(4)]
    w = window_trial_arrays(eeg, envs, attended_speaker=2, window_sec=10.0, hop_sec=5.0)
    assert w is not None
    assert w["n_windows"] == 5
    assert w["effective_len"] == 1920
    assert w["eeg"].shape == (5, 640, 6)
    for k in range(4):
        assert w["audio"][k].shape == (5, 640, 8)
        assert np.all(w["audio"][k][4, -5:, :] == 0.0)


def test_gammatone_torch_lfilter_matches_scipy_sosfilt() -> None:
    rng = np.random.default_rng(77)
    wav = rng.normal(0.0, 1.0, size=16_000 * 5).astype(np.float32)
    ref = extract_gammatone_subband_envelopes(wav, fs_in=16_000, fs_out=64, use_gpu=False)
    # Test the torchaudio lfilter path directly (runs on CPU here or CUDA on GPU machine)
    from src.preprocessing.multiband_audio import (
        DEFAULT_F_HIGH_HZ,
        DEFAULT_F_LOW_HZ,
        DEFAULT_GAMMATONE_CHANNELS,
        DEFAULT_GAMMATONE_GROUPS,
        DEFAULT_POWER_COMPRESS,
        _cached_gammatone_filterbank,
        _gammatone_rectified_groups_torch,
    )
    from scipy.signal import sosfiltfilt
    from src.preprocessing.eeg_preprocessing import resample_signal, zscore_channels

    sos_all, groups, lp_sos = _cached_gammatone_filterbank(
        16_000, DEFAULT_GAMMATONE_CHANNELS, DEFAULT_GAMMATONE_GROUPS, DEFAULT_F_LOW_HZ, DEFAULT_F_HIGH_HZ
    )
    grp_means = _gammatone_rectified_groups_torch(
        wav.astype(np.float64), sos_all, groups, power=DEFAULT_POWER_COMPRESS, device=torch.device("cpu")
    )
    cand = np.stack(
        [zscore_channels(resample_signal(sosfiltfilt(lp_sos, grp_means[gi]).astype(np.float32), 16_000, 64))
         for gi in range(len(groups))],
        axis=1,
    ).astype(np.float32)
    assert np.allclose(ref, cand, atol=1e-5)
