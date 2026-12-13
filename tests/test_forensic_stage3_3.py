"""Local unit/smoke test for Stage 3.3 forensic anti-cheating audit script."""
from __future__ import annotations

import importlib.util
from pathlib import Path
import sys

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def test_causal_lowpass_and_lf_features():
    p = REPO_ROOT / "scripts" / "50_forensic_stage3_3_cheat_audit.py"
    spec = importlib.util.spec_from_file_location("script50", p)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    t = np.arange(640) / 64.0
    # Mix of 10 Hz alpha + 25 Hz EMG-like tone
    sig = (np.sin(2.0 * np.pi * 10.0 * t) + 2.0 * np.sin(2.0 * np.pi * 25.0 * t)).astype(np.float32)
    eeg = np.repeat(sig[None, :, None], 6, axis=2)
    lf = mod.causal_lowpass_eeg(eeg, cutoff_hz=14.0, fs_hz=64.0, order=4)
    assert lf.shape == (1, 640, 6)
    assert np.all(np.isfinite(lf))
    # 25 Hz tone must be strongly attenuated by 14 Hz causal LP
    spec_raw = np.abs(np.fft.rfft(eeg[0, :, 0]))
    spec_lf = np.abs(np.fft.rfft(lf[0, :, 0]))
    f = np.fft.rfftfreq(640, d=1.0 / 64.0)
    i25 = int(np.argmin(np.abs(f - 25.0)))
    assert spec_lf[i25] < 0.1 * spec_raw[i25]

    feats = mod.compute_lf_alpha_theta_features(eeg, fs_hz=64.0)
    assert feats.shape == (1, 20)
    assert np.all(np.isfinite(feats))
