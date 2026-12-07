"""Unit tests for configurable near-ear EEG montage selection and model compatibility."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from src.models.maestro_classification import AADModel
from src.synchronization.timing_parser import TrialTimingInfo
from src.preprocessing.montage import (
    MAESTRO_32_CHANNELS,
    MONTAGE_REGISTRY,
    filter_reference_subset_eeg,
    preprocess_subset_and_align_eeg,
    resolve_montage_channels,
    select_eeg_channels,
)
from src.preprocessing.windowing import window_trial_arrays


def test_maestro_32_channels_and_absent_near_ear_targets():
    assert len(MAESTRO_32_CHANNELS) == 32
    assert len(set(MAESTRO_32_CHANNELS)) == 32
    for absent in ("FT7", "TP7", "FT8", "TP8"):
        assert absent not in MAESTRO_32_CHANNELS
    for name, chs in MONTAGE_REGISTRY.items():
        assert len(chs) == len(set(chs)), f"Duplicate in {name}"
        assert all(c in MAESTRO_32_CHANNELS for c in chs), f"Invalid channel in {name}"


def test_select_eeg_channels_ordering_and_validation():
    rng = np.random.default_rng(0)
    eeg = rng.standard_normal((100, 32)).astype(np.float32)

    sub, names = select_eeg_channels(eeg, MAESTRO_32_CHANNELS, "temporal_6ch_fc_cp")
    assert names == ["FC5", "T7", "CP5", "FC6", "T8", "CP6"]
    assert sub.shape == (100, 6)
    idx_t7 = MAESTRO_32_CHANNELS.index("T7")
    np.testing.assert_array_equal(sub[:, 1], eeg[:, idx_t7])

    # Custom ordering preserved
    sub_rev, names_rev = select_eeg_channels(eeg, MAESTRO_32_CHANNELS, ["T8", "T7"])
    assert names_rev == ["T8", "T7"]
    np.testing.assert_array_equal(sub_rev[:, 0], eeg[:, MAESTRO_32_CHANNELS.index("T8")])
    np.testing.assert_array_equal(sub_rev[:, 1], eeg[:, MAESTRO_32_CHANNELS.index("T7")])

    with pytest.raises(ValueError, match="Unknown montage"):
        resolve_montage_channels("nonexistent_montage")
    with pytest.raises(ValueError, match="missing"):
        select_eeg_channels(eeg, MAESTRO_32_CHANNELS, ["FT7", "T7", "TP7"])
    with pytest.raises(ValueError, match="Duplicate"):
        select_eeg_channels(eeg, MAESTRO_32_CHANNELS, ["T7", "T7"])
    with pytest.raises(ValueError, match="empty"):
        select_eeg_channels(eeg, MAESTRO_32_CHANNELS, [])
    with pytest.raises(ValueError, match="does not match"):
        select_eeg_channels(eeg[:, :16], MAESTRO_32_CHANNELS, "temporal_6ch_fc_cp")


def test_subset_preprocessing_has_zero_excluded_channel_leakage():
    rng = np.random.default_rng(123)
    n_samp = 500 * 10
    eeg_clean = rng.standard_normal((n_samp, 32)).astype(np.float32)
    eeg_corrupt = eeg_clean.copy()

    keep = set(MONTAGE_REGISTRY["temporal_6ch_fc_cp"])
    for idx, ch in enumerate(MAESTRO_32_CHANNELS):
        if ch not in keep:
            eeg_corrupt[:, idx] = 1e6 + rng.standard_normal(n_samp).astype(np.float32) * 1e4

    t_sec = np.arange(n_samp, dtype=np.float64) / 500.0
    timing = TrialTimingInfo(
        anchor_unix=0.0,
        end_unix=10.0,
        overlap_sec=10.0,
        eeg_first_sample_unix=0.0,
        eeg_t0_internal_sec=0.0,
        audio_t0_unix=0.0,
        audio_device_t0_unix={},
        audio_device_raw_map={},
        tobii_recording_start_unix=None,
        gaze_t_first=None,
        imu_t_first=None,
        gaze_trim_sec=None,
        imu_trim_sec=None,
        video_trim_sec=None,
        raw_json={},
    )

    out_clean, ch_clean, _, ref_clean = filter_reference_subset_eeg(
        eeg_clean, MAESTRO_32_CHANNELS, "temporal_6ch_fc_cp"
    )
    out_corrupt, ch_corrupt, _, ref_corrupt = filter_reference_subset_eeg(
        eeg_corrupt, MAESTRO_32_CHANNELS, "temporal_6ch_fc_cp"
    )
    assert ch_clean == ch_corrupt
    assert ref_clean == ref_corrupt == "subset_car(6ch)"
    np.testing.assert_array_equal(out_clean, out_corrupt)

    aligned_clean, info_clean = preprocess_subset_and_align_eeg(
        eeg_clean, MAESTRO_32_CHANNELS, t_sec, timing, "temporal_6ch_fc_cp"
    )
    aligned_corrupt, _ = preprocess_subset_and_align_eeg(
        eeg_corrupt, MAESTRO_32_CHANNELS, t_sec, timing, "temporal_6ch_fc_cp"
    )
    assert aligned_clean.shape == (640, 6)
    assert info_clean["n_channels"] == 6
    np.testing.assert_array_equal(aligned_clean, aligned_corrupt)


@pytest.mark.parametrize("n_ch", [4, 6, 8, 32])
def test_windowing_and_aad_model_support_variable_eeg_channels(n_ch: int):
    rng = np.random.default_rng(n_ch)
    eeg = rng.standard_normal((64 * 15, n_ch)).astype(np.float32)
    envs = [rng.standard_normal((64 * 15, 1)).astype(np.float32) for _ in range(4)]

    win = window_trial_arrays(eeg, envs, attended_speaker=2, window_sec=5.0, hop_sec=2.5, target_fs=64)
    assert win is not None
    assert win["eeg"].shape == (5, 320, n_ch)

    model = AADModel(mode="eeg", n_eeg_ch=n_ch)
    assert model.n_eeg_ch == n_ch
    eeg_t = torch.from_numpy(win["eeg"][:2])  # (2, 320, n_ch)
    audio_t = [torch.from_numpy(a[:2]) for a in win["audio"]]
    out = model(eeg=eeg_t, audio=audio_t)
    assert out["logits"].shape == (2, 4)
    assert out["adv_logits"].shape == (2, 4)


def test_aad_model_defaults_to_32_channels():
    model = AADModel(mode="eeg")
    assert model.n_eeg_ch == 32
