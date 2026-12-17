"""Live real-time 2-speaker room audio separation server (Kaggle GPU + Browser UI).

Designed for a real-world live demo:
  - Place Phone (Audio 1) on the left and Tablet (Audio 2) on the right.
  - Place Laptop in the center (using its built-in mic + wired earbuds),
    OR use Phone in the center as Mic Sender (?role=mic) and Laptop as Listener (?role=listen).
  - Streams 16 kHz mono mic PCM over WebSocket to `CausalOverlapNeuralSeparator`
    (SpeechBrain SepFormer on GPU) and streams separated Speaker 1 & Speaker 2
    back in real time with live mode switching (Mix / Voice 1 / Voice 2 / L-R Split).

Usage on Kaggle (T4 GPU):
  python -u scripts/84_live_room_sep_server.py --device cuda:0 --tunnel
"""

from __future__ import annotations

import argparse
import asyncio
from dataclasses import dataclass
import json
from pathlib import Path
import platform
import re
import shutil
import struct
import subprocess
import sys
import threading
import time
from typing import Any, Callable
import urllib.request

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.deployment.neural_separator import (  # noqa: E402
    CausalNeuralSeparatorConfig,
    CausalOverlapNeuralSeparator,
    make_speechbrain_sepformer_fn,
)

MODEL_PRESETS: dict[str, tuple[str, int]] = {
    "whamr": ("speechbrain/sepformer-whamr", 8000),
    "whamr16k": ("speechbrain/sepformer-whamr16k", 16000),
    "libri2mix": ("speechbrain/sepformer-libri2mix", 8000),
    "wsj02mix": ("speechbrain/sepformer-wsj02mix", 8000),
}

# Binary frame header: <Iff (uint32 seq, float32 sep_ms, float32 rtf) + int16[N] sep0 + int16[N] sep1 + int16[N] raw
FRAME_HDR_STRUCT = struct.Struct("<Iff")


def pack_separated_frame(
    seq: int,
    sep_ms: float,
    rtf: float,
    sep0: np.ndarray,
    sep1: np.ndarray,
    raw: np.ndarray | None = None,
) -> bytes:
    """Pack float64/float32 [-1, 1] streams (sep0, sep1, optional raw) into a binary WebSocket packet."""
    s0 = np.clip(np.asarray(sep0, dtype=np.float64), -1.0, 1.0)
    s1 = np.clip(np.asarray(sep1, dtype=np.float64), -1.0, 1.0)
    r = np.zeros_like(s0) if raw is None else np.clip(np.asarray(raw, dtype=np.float64), -1.0, 1.0)
    i0 = (s0 * 32767.0).astype("<i2", copy=False)
    i1 = (s1 * 32767.0).astype("<i2", copy=False)
    ir = (r * 32767.0).astype("<i2", copy=False)
    return FRAME_HDR_STRUCT.pack(int(seq), float(sep_ms), float(rtf)) + i0.tobytes() + i1.tobytes() + ir.tobytes()


def unpack_separated_frame(payload: bytes) -> tuple[int, float, float, np.ndarray, np.ndarray, np.ndarray]:
    """Unpack a binary frame produced by `pack_separated_frame` (used for tests/clients)."""
    seq, sep_ms, rtf = FRAME_HDR_STRUCT.unpack_from(payload, 0)
    pcm = np.frombuffer(payload, dtype="<i2", offset=FRAME_HDR_STRUCT.size)
    third = pcm.shape[0] // 3
    s0 = pcm[:third].astype(np.float32) / 32767.0
    s1 = pcm[third : 2 * third].astype(np.float32) / 32767.0
    raw = pcm[2 * third : 3 * third].astype(np.float32) / 32767.0
    return seq, sep_ms, rtf, s0, s1, raw


@dataclass
class SeparatorSession:
    """Per-session streaming separator state protected by an asyncio lock."""

    separator: CausalOverlapNeuralSeparator
    input_sr_hz: int = 16000
    step_sec: float = 0.25
    seq: int = 0

    def process_pcm16(self, pcm_bytes: bytes) -> bytes | None:
        if not pcm_bytes:
            return None
        x_i16 = np.frombuffer(pcm_bytes, dtype="<i2")
        if x_i16.size == 0:
            return None
        x_f64 = x_i16.astype(np.float64) / 32768.0
        t0 = time.perf_counter()
        out = self.separator.process_frame(x_f64)
        proc_ms = (time.perf_counter() - t0) * 1000.0
        last_sep_ms = self.separator.step_ms_log[-1] if self.separator.step_ms_log else proc_ms
        chunk_ms = 1000.0 * float(x_i16.size) / float(self.input_sr_hz)
        rtf = proc_ms / max(chunk_ms, 1e-6)
        self.seq += 1
        return pack_separated_frame(
            seq=self.seq,
            sep_ms=last_sep_ms,
            rtf=rtf,
            sep0=out["sep_0"],
            sep1=out["sep_1"],
            raw=x_f64,
        )


def _dummy_separate_fn(x_1d: np.ndarray) -> np.ndarray:
    """Fast deterministic CPU fallback for smoke tests without GPU."""
    return np.stack([0.6 * x_1d, 0.4 * x_1d], axis=0).astype(np.float64)


def ensure_cloudflared(bin_path: Path = Path("/tmp/cloudflared")) -> str:
    """Return path to `cloudflared`, downloading the Linux amd64 binary if absent."""
    existing = shutil.which("cloudflared")
    if existing:
        return existing
    if bin_path.exists():
        return str(bin_path)
    if platform.system().lower() != "linux":
        raise RuntimeError("Auto-download of cloudflared is only supported on Linux (Kaggle).")
    url = "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64"
    print(f"[tunnel] Downloading cloudflared to {bin_path} ...", flush=True)
    urllib.request.urlretrieve(url, str(bin_path))
    bin_path.chmod(0o755)
    return str(bin_path)


def start_cloudflared_tunnel(port: int, timeout_s: float = 25.0) -> tuple[subprocess.Popen[str], str]:
    """Start `cloudflared tunnel --url http://127.0.0.1:<port>` and return (proc, https_url)."""
    cf_bin = ensure_cloudflared()
    proc = subprocess.Popen(
        [cf_bin, "tunnel", "--no-autoupdate", "--url", f"http://127.0.0.1:{port}"],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    deadline = time.time() + timeout_s
    url_pat = re.compile(r"https://[a-zA-Z0-9.-]+\.trycloudflare\.com")
    found_url: str | None = None
    assert proc.stdout is not None
    while time.time() < deadline:
        line = proc.stdout.readline()
        if not line:
            if proc.poll() is not None:
                break
            time.sleep(0.05)
            continue
        m = url_pat.search(line)
        if m:
            found_url = m.group(0)
            break
    if not found_url:
        proc.terminate()
        raise RuntimeError("Timed out waiting for trycloudflare.com URL from cloudflared.")

    # Keep draining cloudflared output so the pipe buffer never blocks the tunnel
    def _drain() -> None:
        assert proc.stdout is not None
        for _ in proc.stdout:
            pass

    threading.Thread(target=_drain, daemon=True).start()
    time.sleep(3.0)  # allow trycloudflare.com DNS propagation
    return proc, found_url


INDEX_HTML = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>Live 2-Speaker Room Separator</title>
<style>
  :root { --bg:#0d1117; --card:#161b22; --bd:#30363d; --fg:#e6edf3; --mut:#8b949e; --acc:#2f81f7; --ok:#3fb950; --warn:#d29922; }
  * { box-sizing:border-box; font-family: system-ui, -apple-system, Segoe UI, Roboto, sans-serif; }
  body { margin:0; background:var(--bg); color:var(--fg); padding:16px; display:flex; justify-content:center; }
  .wrap { width:100%; max-width:560px; display:flex; flex-direction:column; gap:14px; }
  .card { background:var(--card); border:1px solid var(--bd); border-radius:12px; padding:16px; }
  h1 { font-size:1.15rem; margin:0 0 6px 0; }
  .mut { color:var(--mut); font-size:0.86rem; line-height:1.4; }
  label { display:block; font-size:0.82rem; color:var(--mut); margin-bottom:4px; margin-top:10px; }
  select, button { width:100%; padding:10px 12px; border-radius:8px; border:1px solid var(--bd); background:#0d1117; color:var(--fg); font-size:0.95rem; }
  button { cursor:pointer; font-weight:600; transition:0.15s; }
  button.primary { background:var(--acc); border-color:var(--acc); color:#fff; }
  button.stop { background:#da3633; border-color:#da3633; color:#fff; }
  .row { display:grid; grid-template-columns:1fr 1fr; gap:8px; margin-top:8px; }
  .mode-btn.active { background:var(--ok); border-color:var(--ok); color:#071109; }
  .stats { display:grid; grid-template-columns:repeat(3,1fr); gap:8px; text-align:center; margin-top:10px; }
  .stat { background:#0d1117; border:1px solid var(--bd); border-radius:8px; padding:8px; }
  .stat .v { font-size:1.05rem; font-weight:700; font-variant-numeric: tabular-nums; }
  .stat .k { font-size:0.72rem; color:var(--mut); }
  .pill { display:inline-block; padding:3px 9px; border-radius:999px; font-size:0.75rem; font-weight:600; background:#21262d; color:var(--mut); }
  .pill.live { background:rgba(63,185,80,0.18); color:var(--ok); }
</style>
</head>
<body>
<div class="wrap">
  <div class="card">
    <div style="display:flex;justify-content:space-between;align-items:center;">
      <h1>Live 2-Speaker Room Separator</h1>
      <span id="statusPill" class="pill">IDLE</span>
    </div>
    <div class="mut">
      Place Phone (Audio 1) on left, Tablet (Audio 2) on right, Laptop in center with wired earbuds.
      Pick your Laptop's <b>Internal Mic</b> below so the earbud inline mic isn't used.
    </div>

    <label for="roleSel">Device Role</label>
    <select id="roleSel">
      <option value="both">Laptop Center (Mic + Earbuds)</option>
      <option value="mic">Mic Sender Only (Phone in Center)</option>
      <option value="listen">Listener Only (Earbuds on Laptop)</option>
    </select>

    <label for="micSel">Microphone Input</label>
    <select id="micSel"><option value="">Default Microphone</option></select>

    <div style="margin-top:12px;">
      <button id="toggleBtn" class="primary">Start Live Separation</button>
    </div>
  </div>

  <div class="card">
    <div style="font-weight:600;margin-bottom:4px;">Earbud Output Mode</div>
    <div class="mut">Use <b>Raw Mic (Bypass)</b> first to verify clean mic audio, then switch to Split/Voice:</div>
    <div class="row">
      <button class="mode-btn" data-mode="raw">Raw Mic (Bypass)</button>
      <button class="mode-btn active" data-mode="split">Split L / R</button>
      <button class="mode-btn" data-mode="s1">Voice 1 Only</button>
      <button class="mode-btn" data-mode="s2">Voice 2 Only</button>
    </div>

    <label for="gainRange">Output Boost (<span id="gainVal">1.5x</span>)</label>
    <input id="gainRange" type="range" min="0.5" max="4.0" step="0.1" value="1.5" style="width:100%;" />

    <div class="stats">
      <div class="stat"><div id="sepMs" class="v">-</div><div class="k">SepFormer ms</div></div>
      <div class="stat"><div id="rtfVal" class="v">-</div><div class="k">RT Factor</div></div>
      <div class="stat"><div id="bufMs" class="v">-</div><div class="k">Playout Buf</div></div>
    </div>
  </div>
</div>

<script>
(() => {
  const TARGET_SR = 16000;
  const SEND_CHUNK = 4000; // 250 ms @ 16 kHz (matches SepFormer step_sec=0.25)

  const roleSel = document.getElementById("roleSel");
  const micSel = document.getElementById("micSel");
  const toggleBtn = document.getElementById("toggleBtn");
  const statusPill = document.getElementById("statusPill");
  const sepMsEl = document.getElementById("sepMs");
  const rtfEl = document.getElementById("rtfVal");
  const bufMsEl = document.getElementById("bufMs");
  const gainRange = document.getElementById("gainRange");
  const gainVal = document.getElementById("gainVal");

  const qRole = new URLSearchParams(location.search).get("role");
  if (qRole && ["both", "mic", "listen"].includes(qRole)) roleSel.value = qRole;

  let outMode = "split";
  let outGain = 1.5;
  gainRange.oninput = () => {
    outGain = parseFloat(gainRange.value);
    gainVal.textContent = outGain.toFixed(1) + "x";
  };

  document.querySelectorAll(".mode-btn").forEach(btn => {
    btn.onclick = () => {
      document.querySelectorAll(".mode-btn").forEach(b => b.classList.remove("active"));
      btn.classList.add("active");
      outMode = btn.dataset.mode;
    };
  });

  async function refreshMics() {
    try {
      const devs = await navigator.mediaDevices.enumerateDevices();
      const mics = devs.filter(d => d.kind === "audioinput");
      const cur = micSel.value;
      micSel.innerHTML = '<option value="">Default Microphone</option>';
      mics.forEach((m, idx) => {
        const o = document.createElement("option");
        o.value = m.deviceId;
        o.textContent = m.label || ("Microphone " + (idx + 1));
        micSel.appendChild(o);
      });
      if (cur) micSel.value = cur;
    } catch (_) {}
  }
  refreshMics();

  let running = false;
  let ws = null;
  let ctx = null;
  let mediaStream = null;
  let procNode = null;
  let nextPlayTime = 0;
  let txBuf = new Float32Array(0);
  let rsPhase = 0;

  // Continuous fractional linear resampler (zero dropped samples across callbacks)
  function resampleContinuous(input, inSr) {
    if (inSr === TARGET_SR) return input;
    const step = inSr / TARGET_SR;
    const out = [];
    while (rsPhase < input.length - 1) {
      const i0 = Math.floor(rsPhase);
      const frac = rsPhase - i0;
      out.push(input[i0] * (1 - frac) + input[i0 + 1] * frac);
      rsPhase += step;
    }
    rsPhase -= input.length;
    return new Float32Array(out);
  }

  function scheduleStereo(s0, s1, raw) {
    if (!ctx || s0.length === 0) return;
    const buf = ctx.createBuffer(2, s0.length, TARGET_SR);
    const L = buf.getChannelData(0);
    const R = buf.getChannelData(1);
    for (let i = 0; i < s0.length; i++) {
      let a = s0[i] * outGain;
      let b = s1[i] * outGain;
      let r0 = raw[i] * outGain;
      let l = 0, r = 0;
      if (outMode === "raw") { l = r = r0; }
      else if (outMode === "s1") { l = r = a; }
      else if (outMode === "s2") { l = r = b; }
      else { l = a; r = b; }
      L[i] = Math.max(-0.98, Math.min(0.98, l));
      R[i] = Math.max(-0.98, Math.min(0.98, r));
    }
    const now = ctx.currentTime;
    // 350 ms jitter buffer so 250 ms hop + ~150 ms GPU compute never underruns
    if (nextPlayTime < now + 0.015 || nextPlayTime > now + 1.50) {
      nextPlayTime = now + 0.35;
    }
    const src = ctx.createBufferSource();
    src.buffer = buf;
    src.connect(ctx.destination);
    src.start(nextPlayTime);
    nextPlayTime += buf.duration;
    bufMsEl.textContent = Math.round((nextPlayTime - now) * 1000) + "ms";
  }

  async function start() {
    const role = roleSel.value;
    try {
      ctx = new (window.AudioContext || window.webkitAudioContext)({ sampleRate: TARGET_SR });
    } catch (_) {
      ctx = new (window.AudioContext || window.webkitAudioContext)();
    }
    await ctx.resume();
    rsPhase = 0;
    nextPlayTime = ctx.currentTime + 0.35;

    const proto = location.protocol === "https:" ? "wss:" : "ws:";
    ws = new WebSocket(`${proto}//${location.host}/ws?role=${role}`);
    ws.binaryType = "arraybuffer";

    ws.onopen = async () => {
      statusPill.textContent = "LIVE (" + role.toUpperCase() + ")";
      statusPill.classList.add("live");
      if (role === "both" || role === "mic") {
        const audioCfg = {
          echoCancellation: false,
          noiseSuppression: false,
          autoGainControl: false,
          channelCount: 1
        };
        if (micSel.value) audioCfg.deviceId = { exact: micSel.value };
        mediaStream = await navigator.mediaDevices.getUserMedia({ audio: audioCfg, video: false });
        refreshMics();
        const src = ctx.createMediaStreamSource(mediaStream);
        procNode = ctx.createScriptProcessor(2048, 1, 1);
        const zeroGain = ctx.createGain();
        zeroGain.gain.value = 0.0;
        procNode.onaudioprocess = (ev) => {
          if (!ws || ws.readyState !== WebSocket.OPEN) return;
          const mono = resampleContinuous(ev.inputBuffer.getChannelData(0), ctx.sampleRate);
          const merged = new Float32Array(txBuf.length + mono.length);
          merged.set(txBuf, 0);
          merged.set(mono, txBuf.length);
          let off = 0;
          while (off + SEND_CHUNK <= merged.length) {
            const pcm = new Int16Array(SEND_CHUNK);
            for (let i = 0; i < SEND_CHUNK; i++) {
              const v = Math.max(-1, Math.min(1, merged[off + i]));
              pcm[i] = Math.round(v * 32767);
            }
            ws.send(pcm.buffer);
            off += SEND_CHUNK;
          }
          txBuf = merged.slice(off);
        };
        src.connect(procNode);
        procNode.connect(zeroGain);
        zeroGain.connect(ctx.destination);
      }
    };

    ws.onmessage = (ev) => {
      if (role === "mic") return;
      const dv = new DataView(ev.data);
      const sepMs = dv.getFloat32(4, true);
      const rtf = dv.getFloat32(8, true);
      sepMsEl.textContent = sepMs.toFixed(0) + "ms";
      rtfEl.textContent = rtf.toFixed(2) + "x";
      const n = (ev.data.byteLength - 12) / 6;
      const i16 = new Int16Array(ev.data, 12);
      const s0 = new Float32Array(n);
      const s1 = new Float32Array(n);
      const raw = new Float32Array(n);
      for (let i = 0; i < n; i++) {
        s0[i] = i16[i] / 32767.0;
        s1[i] = i16[n + i] / 32767.0;
        raw[i] = i16[2 * n + i] / 32767.0;
      }
      scheduleStereo(s0, s1, raw);
    };

    ws.onclose = () => stop();
    running = true;
    toggleBtn.textContent = "Stop";
    toggleBtn.classList.remove("primary");
    toggleBtn.classList.add("stop");
  }

  function stop() {
    running = false;
    if (procNode) { procNode.disconnect(); procNode = null; }
    if (mediaStream) { mediaStream.getTracks().forEach(t => t.stop()); mediaStream = null; }
    if (ws) { try { ws.close(); } catch (_) {} ws = null; }
    if (ctx) { try { ctx.close(); } catch (_) {} ctx = null; }
    txBuf = new Float32Array(0);
    statusPill.textContent = "IDLE";
    statusPill.classList.remove("live");
    toggleBtn.textContent = "Start Live Separation";
    toggleBtn.classList.remove("stop");
    toggleBtn.classList.add("primary");
  }

  toggleBtn.onclick = () => (running ? stop() : start());
})();
</script>
</body>
</html>
"""


def create_aiohttp_app(
    separate_fn: Callable[[np.ndarray], np.ndarray],
    *,
    model_sr_hz: int = 8000,
    context_sec: float = 1.6,
    step_sec: float = 0.25,
) -> Any:
    """Create the aiohttp HTTP + WebSocket application."""
    from aiohttp import WSMsgType, web

    cfg = CausalNeuralSeparatorConfig(
        n_sources=2,
        input_sr_hz=16000,
        model_sr_hz=model_sr_hz,
        context_sec=context_sec,
        step_sec=step_sec,
    )
    session = SeparatorSession(
        separator=CausalOverlapNeuralSeparator(separate_fn, cfg=cfg),
        input_sr_hz=16000,
        step_sec=step_sec,
    )
    sep_lock = asyncio.Lock()
    listeners: set[web.WebSocketResponse] = set()

    async def index_handler(_request: web.Request) -> web.Response:
        return web.Response(text=INDEX_HTML, content_type="text/html")

    async def health_handler(_request: web.Request) -> web.Response:
        return web.Response(
            text=json.dumps({"ok": True, "seq": session.seq, "listeners": len(listeners)}),
            content_type="application/json",
        )

    async def ws_handler(request: web.Request) -> web.WebSocketResponse:
        role = request.query.get("role", "both")
        ws = web.WebSocketResponse(max_msg_size=1024 * 1024)
        await ws.prepare(request)
        if role in ("both", "listen"):
            listeners.add(ws)
        try:
            async for msg in ws:
                if msg.type == WSMsgType.BINARY and role in ("both", "mic"):
                    async with sep_lock:
                        pkt = await asyncio.get_event_loop().run_in_executor(
                            None, session.process_pcm16, msg.data
                        )
                    if pkt is not None:
                        dead: list[web.WebSocketResponse] = []
                        for dst in list(listeners):
                            try:
                                await dst.send_bytes(pkt)
                            except Exception:
                                dead.append(dst)
                        for d in dead:
                            listeners.discard(d)
                elif msg.type == WSMsgType.ERROR:
                    break
        finally:
            listeners.discard(ws)
        return ws

    app = web.Application()
    app.router.add_get("/", index_handler)
    app.router.add_get("/health", health_handler)
    app.router.add_get("/ws", ws_handler)
    return app


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Live 2-speaker room audio separation server")
    p.add_argument("--sep-preset", choices=sorted(MODEL_PRESETS.keys()), default="whamr")
    p.add_argument("--sep-model", type=str, default=None, help="Override HuggingFace model ID")
    p.add_argument("--device", type=str, default="cuda:0")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--context-sec", type=float, default=1.6)
    p.add_argument("--step-sec", type=float, default=0.25)
    p.add_argument("--tunnel", action="store_true", help="Expose HTTPS URL via cloudflared")
    p.add_argument("--dummy-sep", action="store_true", help="Use CPU dummy separator for testing")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    from aiohttp import web

    model_id, model_sr = MODEL_PRESETS[args.sep_preset]
    if args.sep_model:
        model_id = args.sep_model

    if args.dummy_sep:
        print("[init] Using dummy CPU separator (--dummy-sep).", flush=True)
        sep_fn = _dummy_separate_fn
    else:
        print(f"[init] Loading {model_id} on {args.device} (model_sr={model_sr}Hz)...", flush=True)
        sep_fn = make_speechbrain_sepformer_fn(
            model_id=model_id,
            savedir=f"/kaggle/working/sb_{args.sep_preset}",
            device=args.device,
        )
        # Warm up CUDA kernels so first live hop is fast
        _ = sep_fn(np.zeros(int(round(args.context_sec * model_sr)), dtype=np.float32))
        print("[init] Warmup complete.", flush=True)

    app = create_aiohttp_app(
        sep_fn,
        model_sr_hz=model_sr,
        context_sec=args.context_sec,
        step_sec=args.step_sec,
    )

    cf_proc = None
    if args.tunnel:
        cf_proc, public_url = start_cloudflared_tunnel(args.port)
        print("\n" + "=" * 68, flush=True)
        print(f"  OPEN THIS ON YOUR LAPTOP:  {public_url}", flush=True)
        print("=" * 68 + "\n", flush=True)
    else:
        print(f"\n[server] Listening on http://127.0.0.1:{args.port}\n", flush=True)

    try:
        web.run_app(app, host="0.0.0.0", port=args.port, print=None)
    finally:
        if cf_proc is not None:
            cf_proc.terminate()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
