"""Unit and integration tests for scripts/84_live_room_sep_server.py."""

from __future__ import annotations

import asyncio
import importlib.util
from pathlib import Path
import sys
import unittest

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_PATH = REPO_ROOT / "scripts" / "84_live_room_sep_server.py"
SPEC = importlib.util.spec_from_file_location("s84", SCRIPT_PATH)
assert SPEC is not None and SPEC.loader is not None
s84 = importlib.util.module_from_spec(SPEC)
sys.modules["s84"] = s84
SPEC.loader.exec_module(s84)


class TestLiveRoomSepServer(unittest.TestCase):
    def test_pack_unpack_roundtrip(self) -> None:
        s0 = np.linspace(-0.8, 0.8, 640, dtype=np.float64)
        s1 = np.linspace(0.5, -0.5, 640, dtype=np.float64)
        raw = np.linspace(-0.3, 0.3, 640, dtype=np.float64)
        pkt = s84.pack_separated_frame(seq=7, sep_ms=142.5, rtf=0.57, sep0=s0, sep1=s1, raw=raw)
        seq, sep_ms, rtf, u0, u1, ur = s84.unpack_separated_frame(pkt)
        self.assertEqual(seq, 7)
        self.assertAlmostEqual(sep_ms, 142.5, places=3)
        self.assertAlmostEqual(rtf, 0.57, places=3)
        np.testing.assert_allclose(u0, s0, atol=1e-4)
        np.testing.assert_allclose(u1, s1, atol=1e-4)
        np.testing.assert_allclose(ur, raw, atol=1e-4)

    def test_websocket_streaming_with_dummy_sep(self) -> None:
        try:
            from aiohttp.test_utils import TestClient, TestServer
        except ImportError as exc:
            self.skipTest(f"aiohttp not installed: {exc}")

        async def _run() -> None:
            app = s84.create_aiohttp_app(s84._dummy_separate_fn, model_sr_hz=8000)
            async with TestClient(TestServer(app)) as client:
                r = await client.get("/")
                self.assertEqual(r.status, 200)
                html = await r.text()
                self.assertIn("Live 2-Speaker Room Separator", html)

                async with client.ws_connect("/ws?role=both") as ws:
                    pcm = (np.sin(np.linspace(0, 20.0, 640)) * 10000.0).astype("<i2").tobytes()
                    await ws.send_bytes(pcm)
                    msg = await asyncio.wait_for(ws.receive(), timeout=2.0)
                    seq, _sep_ms, _rtf, u0, u1, ur = s84.unpack_separated_frame(msg.data)
                    self.assertEqual(seq, 1)
                    self.assertEqual(u0.shape, (640,))
                    self.assertEqual(u1.shape, (640,))
                    self.assertEqual(ur.shape, (640,))

        asyncio.run(_run())


if __name__ == "__main__":
    unittest.main()
