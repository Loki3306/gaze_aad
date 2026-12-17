"""Unit tests for scripts/85_local_stereo_room_sep.py."""

from __future__ import annotations

import importlib.util
from pathlib import Path
import sys
import unittest

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_PATH = REPO_ROOT / "scripts" / "85_local_stereo_room_sep.py"
SPEC = importlib.util.spec_from_file_location("s85", SCRIPT_PATH)
assert SPEC is not None and SPEC.loader is not None
s85 = importlib.util.module_from_spec(SPEC)
sys.modules["s85"] = s85
SPEC.loader.exec_module(s85)


class TestLocalStereoRoomSep(unittest.TestCase):
    def test_left_vs_right_separation_and_speed(self) -> None:
        sep = s85.StereoSpatialSeparator()
        sep.gain = 1.0
        sr = sep.cfg.sr_hz
        hop = sep.cfg.hop
        n_total = sr  # 1.0 s
        t = np.arange(n_total, dtype=np.float64) / sr

        # Left source (440 Hz): louder on ch0, leads ch1 by 6 samples (~12 cm mic spacing)
        s_left = 0.25 * np.sin(2.0 * np.pi * 440.0 * t)
        ch0 = s_left.copy()
        ch1 = 0.75 * np.roll(s_left, 6)

        sep.mode = "split"
        outs = []
        for i in range(0, n_total - hop, hop):
            outs.append(sep.process_hop(np.stack([ch0[i : i + hop], ch1[i : i + hop]], axis=1)))
        y = np.concatenate(outs, axis=0)[4096:]
        e_left_out = float(np.mean(y[:, 0] ** 2))
        e_right_out = float(np.mean(y[:, 1] ** 2))
        self.assertGreater(e_left_out, 5.0 * e_right_out)
        self.assertLess(sep.last_proc_ms, 5.0)


if __name__ == "__main__":
    unittest.main()
