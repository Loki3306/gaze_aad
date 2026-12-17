"""Tests for scripts/86_aad_visualizer_server.py."""

from __future__ import annotations

import asyncio
import importlib.util
import json
from pathlib import Path
import sys
import unittest

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_PATH = REPO_ROOT / "scripts" / "86_aad_visualizer_server.py"
SPEC = importlib.util.spec_from_file_location("s86", SCRIPT_PATH)
assert SPEC is not None and SPEC.loader is not None
s86 = importlib.util.module_from_spec(SPEC)
sys.modules["s86"] = s86
SPEC.loader.exec_module(s86)


class TestAADVisualizerServer(unittest.TestCase):
    def test_telemetry_schema_and_controls(self) -> None:
        eng = s86.AADTelemetryEngine(enable_audio=False)
        eng.apply_control({"type": "head_gaze", "euler_deg": [-30.0, 5.0, 2.0], "gaze_az_el_deg": [-15.0, 0.0]})
        eng.apply_control({"type": "set_speakers", "az_deg": [-45.0, 45.0], "target_spk": 0})
        pkt = eng.step_telemetry()
        self.assertEqual(pkt["v"], 1)
        self.assertEqual(len(pkt["head"]["quat"]), 4)
        self.assertEqual(pkt["eeg"]["channels"], ["FC5", "T7", "CP5", "FC6", "T8", "CP6"])
        self.assertEqual(len(pkt["eeg"]["samples_64hz"]), 6)
        self.assertEqual(len(pkt["audio"]["gammatone_8band"]), 2)
        self.assertEqual(len(pkt["aad"]["probs"]), 2)

        # Modality dropout zeroes s_gaze
        eng.apply_control({"type": "set_modalities", "gaze": False})
        pkt2 = eng.step_telemetry()
        self.assertEqual(pkt2["aad"]["s_gaze"], [0.0, 0.0])

    def test_websocket_broadcast_and_health(self) -> None:
        from aiohttp.test_utils import TestClient, TestServer

        async def _run() -> None:
            eng = s86.AADTelemetryEngine(enable_audio=False)
            app = s86.create_app(eng)
            async with TestClient(TestServer(app)) as client:
                h = await client.get("/api/health")
                self.assertEqual(h.status, 200)
                async with client.ws_connect("/ws/telemetry") as ws:
                    await ws.send_str(json.dumps({"type": "head_gaze", "euler_deg": [25.0, 0.0, 0.0]}))
                    raw = await asyncio.wait_for(ws.receive_str(), timeout=2.0)
                    pkt = json.loads(raw)
                    self.assertEqual(pkt["v"], 1)
                    self.assertAlmostEqual(pkt["head"]["euler_deg"][0], 25.0, places=1)

        asyncio.run(_run())


if __name__ == "__main__":
    unittest.main()
