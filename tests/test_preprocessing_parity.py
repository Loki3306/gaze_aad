"""Direct numerical parity tests against official MAESTRO_ref/scripts/dataloader.py."""

from __future__ import annotations

from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import numpy as np
import pytest

from src.preprocessing.audio_preprocessing import (
    extract_envelope,
    quantile_match_candidates,
    shape_features,
)
from src.preprocessing.eeg_preprocessing import detect_bad_channels, filter_reference_eeg

MAESTRO_DATALOADER = Path(__file__).resolve().parents[2] / "MAESTRO_ref" / "scripts" / "dataloader.py"


def _load_ref_dataloader():
    if not MAESTRO_DATALOADER.exists():
        pytest.skip("MAESTRO_ref/scripts/dataloader.py not present locally")
    import sys
    import types

    # Stub cv2 if local OpenCV has NumPy ABI mismatch (only used for video optical flow)
    if "cv2" not in sys.modules:
        try:
            import cv2  # noqa: F401
        except Exception:
            sys.modules["cv2"] = types.ModuleType("cv2")

    spec = spec_from_file_location("maestro_ref_dataloader", MAESTRO_DATALOADER)
    mod = module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_eeg_filter_and_bad_channel_parity():
    ref = _load_ref_dataloader()
    rng = np.random.default_rng(7)
    ch_names = [
        "Fp1", "Fpz", "Fp2", "F7", "F3", "Fz", "F4", "F8",
        "FC5", "FC1", "FC2", "FC6", "M1", "T7", "C3", "Cz",
        "C4", "T8", "M2", "CP5", "CP1", "CP2", "CP6", "P7",
        "P3", "Pz", "P4", "P8", "POz", "O1", "Oz", "O2",
    ]
    eeg_raw = rng.normal(0, 0.005, size=(500 * 5, 32)).astype(np.float32)
    eeg_raw[:, 0] = 0.0  # flat channel Fp1

    out_ref = ref.filter_reference_eeg(eeg_raw, ch_names, fs_in=500)
    out_ours, bads, _ = filter_reference_eeg(eeg_raw, ch_names, fs_in=500)
    assert "Fp1" in bads
    assert "Fp1" in detect_bad_channels(eeg_raw, ch_names)
    np.testing.assert_allclose(out_ours, out_ref, atol=1e-5)


def test_audio_envelope_qmatch_and_shape_features_parity():
    ref = _load_ref_dataloader()
    rng = np.random.default_rng(11)
    wav = rng.normal(0, 0.1, size=16000 * 5).astype(np.float32)

    e_ref = ref.extract_envelope(wav, fs_in=16000)
    e_ours = extract_envelope(wav, fs_in=16000)
    np.testing.assert_allclose(e_ours, e_ref, atol=1e-5)

    A = rng.normal(size=(8, 4, 320)).astype(np.float32)
    A[:, 0, :] = rng.laplace(size=(8, 320)).astype(np.float32)
    q_ref = ref.quantile_match_candidates(A)
    q_ours = quantile_match_candidates(A)
    np.testing.assert_allclose(q_ours, q_ref, atol=1e-6)

    s_ref = ref._shape_features(q_ref.reshape(-1, 320))
    s_ours = shape_features(q_ours.reshape(-1, 320))
    np.testing.assert_allclose(s_ours, s_ref, atol=1e-6)
