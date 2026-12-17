import React, { useCallback, useEffect, useRef, useState } from "react";
import { Scene3D } from "./components/Scene3D";
import { SignalScopes } from "./components/SignalScopes";
import { WebcamTracker } from "./components/WebcamTracker";
import { AppMode, AudioMonitorMode, MaestroTrialId, ReplayBundle, TelemetryFrame } from "./types";

const MAESTRO_TRIALS: MaestroTrialId[] = [
  "S04/eval_016",
  "S02/eval_007",
  "S06/eval_027",
  "S09/eval_002",
  "S13/eval_014",
];

function EvidenceBar({
  label,
  v0,
  v1,
  scale = 2.0,
}: {
  label: string;
  v0: number;
  v1: number;
  scale?: number;
}) {
  const pct0 = Math.min(100, (Math.abs(v0) / scale) * 100);
  const pct1 = Math.min(100, (Math.abs(v1) / scale) * 100);
  return (
    <div style={{ display: "flex", flexDirection: "column", gap: 3 }}>
      <div className="mono" style={{ display: "flex", justifyContent: "space-between", fontSize: "0.70rem" }}>
        <span style={{ color: "var(--mut)", fontWeight: 600 }}>{label}</span>
        <span>
          <span style={{ color: "var(--ch-a)" }}>S1 {v0 >= 0 ? "+" : ""}{v0.toFixed(2)}</span>
          {" · "}
          <span style={{ color: "var(--ch-b)" }}>S2 {v1 >= 0 ? "+" : ""}{v1.toFixed(2)}</span>
        </span>
      </div>
      <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 4 }}>
        <div className="bar-track" style={{ height: 5 }}>
          <div className="bar-fill" style={{ width: `${pct0}%`, background: "var(--ch-a)", opacity: v0 >= 0 ? 1 : 0.4 }} />
        </div>
        <div className="bar-track" style={{ height: 5 }}>
          <div className="bar-fill" style={{ width: `${pct1}%`, background: "var(--ch-b)", opacity: v1 >= 0 ? 1 : 0.4 }} />
        </div>
      </div>
    </div>
  );
}

export default function App() {
  const frameRef = useRef<TelemetryFrame | null>(null);
  const wsRef = useRef<WebSocket | null>(null);
  const modeRef = useRef<AppMode>("synthetic");

  const [connected, setConnected] = useState(false);
  const [snap, setSnap] = useState<TelemetryFrame | null>(null);
  const [mode, setMode] = useState<AppMode>("synthetic");
  const [yawSlider, setYawSlider] = useState(0);
  const [gazeSlider, setGazeSlider] = useState(-35);
  const [sharpness, setSharpness] = useState(8.0);
  const [gain, setGain] = useState(1.2);
  const [steerMode, setSteerMode] = useState("auto");

  // Synchronized MAESTRO Replay bundle + dual A/B HTMLAudioElements
  const [trialId, setTrialId] = useState<string>("S04/eval_016");
  const [bundle, setBundle] = useState<ReplayBundle | null>(null);
  const [bundleLoading, setBundleLoading] = useState(false);
  const [bundleError, setBundleError] = useState<string | null>(null);
  const [replayPlaying, setReplayPlaying] = useState(false);
  const [playTime, setPlayTime] = useState(0);
  const [audioMonitor, setAudioMonitor] = useState<AudioMonitorMode>("enhanced");

  const audioStateRef = useRef<{
    ctx: AudioContext | null;
    enhBuf: AudioBuffer | null;
    rawBuf: AudioBuffer | null;
    enhSrc: AudioBufferSourceNode | null;
    rawSrc: AudioBufferSourceNode | null;
    enhGain: GainNode | null;
    rawGain: GainNode | null;
    startCtxTime: number;
    offsetSec: number;
    playing: boolean;
  }>({
    ctx: null,
    enhBuf: null,
    rawBuf: null,
    enhSrc: null,
    rawSrc: null,
    enhGain: null,
    rawGain: null,
    startCtxTime: 0,
    offsetSec: 0,
    playing: false,
  });

  const stopAudioNodes = useCallback(() => {
    const st = audioStateRef.current;
    if (st.enhSrc) {
      try { st.enhSrc.stop(); } catch (_) {}
      st.enhSrc.disconnect();
      st.enhSrc = null;
    }
    if (st.rawSrc) {
      try { st.rawSrc.stop(); } catch (_) {}
      st.rawSrc.disconnect();
      st.rawSrc = null;
    }
    st.playing = false;
  }, []);

  const getReplayTime = useCallback(() => {
    const st = audioStateRef.current;
    if (!st.playing || !st.ctx) return st.offsetSec;
    return st.offsetSec + (st.ctx.currentTime - st.startCtxTime);
  }, []);

  const startAudioAt = useCallback((offset: number) => {
    const st = audioStateRef.current;
    if (!st.enhBuf || !st.rawBuf) return;
    if (!st.ctx || st.ctx.state === "closed") {
      st.ctx = new AudioContext();
    }
    if (st.ctx.state === "suspended") {
      void st.ctx.resume();
    }
    stopAudioNodes();
    if (!st.enhGain) {
      st.enhGain = st.ctx.createGain();
      st.enhGain.connect(st.ctx.destination);
    }
    if (!st.rawGain) {
      st.rawGain = st.ctx.createGain();
      st.rawGain.connect(st.ctx.destination);
    }
    st.enhGain.gain.value = audioMonitor === "enhanced" ? 1.0 : 0.0;
    st.rawGain.gain.value = audioMonitor === "raw_mix" ? 1.0 : 0.0;

    const enhSrc = st.ctx.createBufferSource();
    enhSrc.buffer = st.enhBuf;
    enhSrc.connect(st.enhGain);

    const rawSrc = st.ctx.createBufferSource();
    rawSrc.buffer = st.rawBuf;
    rawSrc.connect(st.rawGain);

    const t0 = st.ctx.currentTime + 0.02;
    const clamped = Math.max(0, Math.min(st.enhBuf.duration - 0.01, offset));
    enhSrc.start(t0, clamped);
    rawSrc.start(t0, clamped);
    st.enhSrc = enhSrc;
    st.rawSrc = rawSrc;
    st.startCtxTime = t0;
    st.offsetSec = clamped;
    st.playing = true;
  }, [audioMonitor, stopAudioNodes]);

  useEffect(() => {
    modeRef.current = mode;
  }, [mode]);

  const sendCtrl = useCallback((payload: Record<string, unknown>) => {
    const ws = wsRef.current;
    if (ws && ws.readyState === WebSocket.OPEN) {
      ws.send(JSON.stringify(payload));
    }
  }, []);

  // Telemetry WebSocket (drives synthetic / live_room, and detects initial server mode)
  useEffect(() => {
    const proto = location.protocol === "https:" ? "wss:" : "ws:";
    const ws = new WebSocket(`${proto}//${location.host}/ws/telemetry`);
    wsRef.current = ws;

    let lastUiUpdate = 0;
    let initDone = false;
    ws.onopen = () => setConnected(true);
    ws.onclose = () => setConnected(false);
    ws.onmessage = (ev) => {
      const data = JSON.parse(ev.data) as TelemetryFrame;
      if (!initDone) {
        initDone = true;
        setMode(data.mode);
        modeRef.current = data.mode;
        if (data.replay?.trial_id) {
          setTrialId(data.replay.trial_id);
        }
      }
      if (modeRef.current === "replay") return;
      frameRef.current = data;
      const now = performance.now();
      if (now - lastUiUpdate > 85) {
        lastUiUpdate = now;
        setSnap(data);
      }
    };
    return () => ws.close();
  }, []);

  // Fetch cached/computed ReplayBundle + decode WAV buffers into sample-locked WebAudio
  useEffect(() => {
    if (mode !== "replay") {
      stopAudioNodes();
      return;
    }
    let cancelled = false;
    stopAudioNodes();
    audioStateRef.current.enhBuf = null;
    audioStateRef.current.rawBuf = null;
    audioStateRef.current.offsetSec = 0;
    setBundleLoading(true);
    setBundleError(null);
    setReplayPlaying(false);
    setPlayTime(0);

    fetch(`/api/replay/bundle?trial_id=${encodeURIComponent(trialId)}`)
      .then(async (res) => {
        if (!res.ok) {
          const txt = await res.text();
          throw new Error(txt || `HTTP ${res.status}`);
        }
        return (await res.json()) as ReplayBundle;
      })
      .then(async (b) => {
        if (cancelled) return;
        const [rEnh, rRaw] = await Promise.all([
          fetch(`/api/replay/audio?trial_id=${encodeURIComponent(b.trial_id)}&track=enhanced`),
          fetch(`/api/replay/audio?trial_id=${encodeURIComponent(b.trial_id)}&track=raw`),
        ]);
        const [abEnh, abRaw] = await Promise.all([rEnh.arrayBuffer(), rRaw.arrayBuffer()]);
        if (cancelled) return;
        const st = audioStateRef.current;
        if (!st.ctx || st.ctx.state === "closed") {
          st.ctx = new AudioContext();
        }
        const [decEnh, decRaw] = await Promise.all([
          st.ctx.decodeAudioData(abEnh),
          st.ctx.decodeAudioData(abRaw),
        ]);
        if (cancelled) return;
        st.enhBuf = decEnh;
        st.rawBuf = decRaw;
        setBundle(b);
        if (b.frames.length > 0) {
          frameRef.current = b.frames[0];
          setSnap(b.frames[0]);
        }
        setBundleLoading(false);
      })
      .catch((err) => {
        if (cancelled) return;
        setBundleError(String(err));
        setBundleLoading(false);
      });

    return () => {
      cancelled = true;
    };
  }, [mode, trialId, stopAudioNodes]);

  // Click-free instant A/B gain switching
  useEffect(() => {
    const st = audioStateRef.current;
    if (st.enhGain) st.enhGain.gain.value = audioMonitor === "enhanced" ? 1.0 : 0.0;
    if (st.rawGain) st.rawGain.gain.value = audioMonitor === "raw_mix" ? 1.0 : 0.0;
  }, [audioMonitor]);

  // Hardware-clock 60 FPS animation loop driven by AudioContext clock
  useEffect(() => {
    if (mode !== "replay" || !bundle || bundle.frames.length === 0) return;
    let rafId = 0;
    let lastUi = 0;

    const tick = () => {
      rafId = requestAnimationFrame(tick);
      const t = Math.min(bundle.duration_sec, Math.max(0, getReplayTime()));
      const idx = Math.min(bundle.frames.length - 1, Math.max(0, Math.floor(t * bundle.fps)));
      const frame = bundle.frames[idx];
      frameRef.current = frame;

      const now = performance.now();
      if (now - lastUi > 65) {
        lastUi = now;
        setSnap(frame);
        setPlayTime(t);
        if (audioStateRef.current.playing && t >= bundle.duration_sec - 0.02) {
          stopAudioNodes();
          audioStateRef.current.offsetSec = bundle.duration_sec;
          setReplayPlaying(false);
        }
      }
    };
    tick();
    return () => cancelAnimationFrame(rafId);
  }, [mode, bundle, getReplayTime, stopAudioNodes]);

  const toggleReplayPlay = useCallback(() => {
    if (!bundle) return;
    const st = audioStateRef.current;
    if (!st.playing) {
      const startFrom = st.offsetSec >= bundle.duration_sec - 0.05 ? 0 : st.offsetSec;
      startAudioAt(startFrom);
      setReplayPlaying(true);
    } else {
      st.offsetSec = getReplayTime();
      stopAudioNodes();
      setReplayPlaying(false);
    }
  }, [bundle, getReplayTime, startAudioAt, stopAudioNodes]);

  const restartReplay = useCallback(() => {
    if (!bundle) return;
    audioStateRef.current.offsetSec = 0;
    setPlayTime(0);
    if (bundle.frames.length > 0) {
      frameRef.current = bundle.frames[0];
      setSnap(bundle.frames[0]);
    }
    startAudioAt(0);
    setReplayPlaying(true);
  }, [bundle, startAudioAt]);

  const seekReplay = useCallback(
    (tSec: number) => {
      audioStateRef.current.offsetSec = tSec;
      setPlayTime(tSec);
      if (bundle && bundle.frames.length > 0) {
        const idx = Math.min(bundle.frames.length - 1, Math.max(0, Math.floor(tSec * bundle.fps)));
        frameRef.current = bundle.frames[idx];
        setSnap(bundle.frames[idx]);
      }
      if (audioStateRef.current.playing) {
        startAudioAt(tSec);
      }
    },
    [bundle, startAudioAt]
  );

  const handleWebcamPose = useCallback(
    (euler: [number, number, number], gazeAzEl: [number, number], valid: boolean) => {
      sendCtrl({ type: "head_gaze", euler_deg: euler, gaze_az_el_deg: gazeAzEl, gaze_valid: valid });
    },
    [sendCtrl]
  );

  const p0Num = (snap?.aad.probs[0] ?? 0.5) * 100;
  const p1Num = (snap?.aad.probs[1] ?? 0.5) * 100;
  const p0 = p0Num.toFixed(1);
  const p1 = p1Num.toFixed(1);
  const activeSpk = snap?.aad.active_spk ?? 0;
  const confPct = Math.max(p0Num, p1Num).toFixed(1);
  const margin = snap?.aad.margin ?? 0;
  const targetSlot = bundle?.target_slot ?? snap?.replay?.target_slot;
  const isMatch = targetSlot !== undefined && targetSlot === activeSpk;

  return (
    <div className="app-shell">
      <header className="topbar">
        <div className="brand">
          <h1>Multimodal AAD Telemetry Workstation</h1>
          <span className={`status-dot ${connected ? "ok" : ""}`}>
            {mode === "replay"
              ? bundleLoading
                ? "COMPUTING TRIAL..."
                : replayPlaying
                ? "REPLAY SYNC"
                : "REPLAY READY"
              : connected
              ? "STREAM 30Hz"
              : "OFFLINE"}
          </span>
        </div>

        <div className="seg-group">
          {(
            [
              ["synthetic", "Simulator"],
              ["live_room", "Live 48kHz Room"],
              ["replay", "MAESTRO Replay"],
            ] as [AppMode, string][]
          ).map(([m, label]) => (
            <button
              key={m}
              className={`seg-btn ${mode === m ? "active" : ""}`}
              onClick={() => {
                setMode(m);
                modeRef.current = m;
                sendCtrl({ type: "set_mode", mode: m });
              }}
            >
              {label}
            </button>
          ))}
        </div>

        <div className="hud-pills">
          <div className="hud-chip">
            SEP <b>{snap?.latency.sep_ms.toFixed(1) ?? "-"}ms</b>
          </div>
          <div className="hud-chip">
            DSP <b>{snap?.latency.dsp_ms.toFixed(1) ?? "-"}ms</b>
          </div>
          <div className="hud-chip">
            NN <b>{snap?.latency.nn_ms.toFixed(1) ?? "-"}ms</b>
          </div>
          <div className="hud-chip">
            E2E <b>{snap?.latency.e2e_ms.toFixed(0) ?? "-"}ms</b>
          </div>
        </div>
      </header>

      <section className="main-grid">
        <div className="card">
          <div className="card-title">
            <span>Anatomical Head-Eye Spatial Stage</span>
            <span className="mono">
              S1 {snap?.audio.est_az_deg[0] ?? -45}° · S2 {snap?.audio.est_az_deg[1] ?? 45}°
            </span>
          </div>
          <Scene3D frameRef={frameRef} />
        </div>

        <div className="card" style={{ overflowY: "auto" }}>
          <div className="card-title">
            <span>
              {mode === "replay" ? "Real MAESTRO Model Decision & Output" : "Fusion & Acoustic Gain Controller"}
            </span>
            <span className="mono">MARGIN {margin.toFixed(3)}</span>
          </div>

          {mode === "replay" && (
            <div
              style={{
                background: "var(--panel-alt)",
                border: "1px solid var(--bd)",
                borderRadius: 5,
                padding: "8px 10px",
                display: "flex",
                flexDirection: "column",
                gap: 7,
              }}
            >
              <div style={{ display: "flex", alignItems: "center", gap: 6 }}>
                <select
                  aria-label="MAESTRO Trial"
                  value={trialId}
                  onChange={(e) => setTrialId(e.target.value)}
                  className="mono"
                  style={{
                    flex: 1,
                    minWidth: 0,
                    fontSize: "0.73rem",
                    padding: "4px 6px",
                    borderRadius: 4,
                    border: "1px solid var(--bd)",
                    background: "var(--panel)",
                    color: "var(--fg)",
                  }}
                >
                  {Array.from(
                    new Set([
                      ...(bundle?.trial_id ? [bundle.trial_id] : []),
                      ...(bundle?.available_trials ?? []),
                      ...MAESTRO_TRIALS,
                    ])
                  ).map((id) => (
                    <option key={id} value={id}>
                      {id}
                    </option>
                  ))}
                </select>

                <button
                  type="button"
                  disabled={bundleLoading || !bundle}
                  className={`btn ${replayPlaying ? "active" : "sage"}`}
                  style={{ padding: "4px 12px", fontSize: "0.74rem", fontWeight: 600 }}
                  onClick={toggleReplayPlay}
                >
                  {bundleLoading ? "Loading..." : replayPlaying ? "Pause" : "Play"}
                </button>

                <button
                  type="button"
                  disabled={bundleLoading || !bundle}
                  className="btn"
                  style={{ padding: "4px 10px", fontSize: "0.73rem" }}
                  onClick={restartReplay}
                >
                  Restart
                </button>
              </div>

              <div className="slider-box">
                <label>
                  <span className="mono">
                    t = {playTime.toFixed(1)}s / {(bundle?.duration_sec ?? 30).toFixed(1)}s · Fold{" "}
                    {bundle?.fold ?? 0} · {bundle?.sep_mode ?? "sepformer"}
                  </span>
                </label>
                <input
                  type="range"
                  min={0}
                  max={bundle?.duration_sec ?? 30}
                  step={0.1}
                  value={playTime}
                  onChange={(e) => seekReplay(Number(e.target.value))}
                />
              </div>

              <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", gap: 8 }}>
                <span style={{ fontSize: "0.72rem", color: "var(--mut)", fontWeight: 600 }}>Audio Output</span>
                <div className="seg-group" style={{ flex: 1, display: "grid", gridTemplateColumns: "repeat(3, 1fr)" }}>
                  {(
                    [
                      ["enhanced", "AAD Enhanced"],
                      ["raw_mix", "Raw 2-Spk Mix"],
                      ["mute", "Mute"],
                    ] as [AudioMonitorMode, string][]
                  ).map(([am, label]) => (
                    <button
                      key={am}
                      type="button"
                      className={`seg-btn ${audioMonitor === am ? "active" : ""}`}
                      style={{ fontSize: "0.70rem", padding: "4px 6px" }}
                      onClick={() => setAudioMonitor(am)}
                    >
                      {label}
                    </button>
                  ))}
                </div>
              </div>

              {bundleError && (
                <div className="mono" style={{ fontSize: "0.70rem", color: "var(--warn)" }}>
                  Error: {bundleError}
                </div>
              )}
            </div>
          )}

          {/* Prominent Model Confidence & Gain Decision Card */}
          <div
            style={{
              background: "var(--panel-alt)",
              border: "1px solid var(--bd)",
              borderRadius: 5,
              padding: "8px 10px",
              display: "flex",
              flexDirection: "column",
              gap: 6,
            }}
          >
            <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
              <div className="mono" style={{ fontSize: "0.78rem", fontWeight: 700 }}>
                PREDICTION:{" "}
                <span style={{ color: activeSpk === 0 ? "var(--ch-a)" : "var(--ch-b)" }}>
                  SPEAKER {activeSpk + 1} ({confPct}%)
                </span>
              </div>
              {targetSlot !== undefined && (
                <span
                  className="status-dot ok"
                  style={{
                    color: isMatch ? "var(--sage)" : "var(--warn)",
                    borderColor: isMatch ? "var(--sage)" : "var(--warn)",
                  }}
                >
                  GT: S{targetSlot + 1} · {isMatch ? "MATCH" : "MISS"}
                </span>
              )}
            </div>

            <div className="mono" style={{ display: "flex", justifyContent: "space-between", fontSize: "0.73rem" }}>
              <span style={{ color: "var(--ch-a)" }}>
                S1 {p0}% · Gain {snap?.aad.gains_db[0].toFixed(1) ?? "0.0"} dB
              </span>
              <span style={{ color: "var(--ch-b)" }}>
                S2 {p1}% · Gain {snap?.aad.gains_db[1].toFixed(1) ?? "0.0"} dB
              </span>
            </div>
            <div className="bar-track" style={{ display: "flex", height: 8 }}>
              <div className="bar-fill" style={{ width: `${p0}%`, background: "var(--ch-a)" }} />
              <div className="bar-fill" style={{ width: `${p1}%`, background: "var(--ch-b)" }} />
            </div>
          </div>

          {/* Per-Modality Contribution Breakdown */}
          <div
            style={{
              background: "var(--panel-alt)",
              border: "1px solid var(--bd)",
              borderRadius: 5,
              padding: "8px 10px",
              display: "flex",
              flexDirection: "column",
              gap: 6,
            }}
          >
            <EvidenceBar
              label="EEG-AUDIO COUPLING (s_EA)"
              v0={snap?.aad.s_ea[0] ?? 0}
              v1={snap?.aad.s_ea[1] ?? 0}
            />
            <EvidenceBar
              label={`EYE GAZE (α=${(snap?.aad.alpha_gaze ?? 0).toFixed(2)} · s_G)`}
              v0={snap?.aad.s_gaze[0] ?? 0}
              v1={snap?.aad.s_gaze[1] ?? 0}
            />
            <EvidenceBar
              label={`HEAD IMU (α=${(snap?.aad.alpha_imu ?? 0).toFixed(2)} · s_M)`}
              v0={snap?.aad.s_imu[0] ?? 0}
              v1={snap?.aad.s_imu[1] ?? 0}
            />
          </div>

          {mode !== "replay" && (
            <>
              <div style={{ display: "grid", gridTemplateColumns: "repeat(3,1fr)", gap: 6 }}>
                {(["eeg", "gaze", "imu"] as const).map((mod) => {
                  const on = snap?.aad.mod_enabled[mod] ?? true;
                  return (
                    <button
                      key={mod}
                      className={`btn ${on ? "sage" : ""}`}
                      onClick={() => sendCtrl({ type: "set_modalities", [mod]: !on })}
                    >
                      <div style={{ fontSize: "0.72rem", fontWeight: 600 }}>
                        {mod.toUpperCase()} · {on ? "ON" : "OFF"}
                      </div>
                    </button>
                  );
                })}
              </div>

              <div className="ctrl-row">
                <div className="slider-box">
                  <label>
                    <span>Head Yaw</span>
                    <span className="mono">{yawSlider}°</span>
                  </label>
                  <input
                    type="range"
                    min={-60}
                    max={60}
                    value={yawSlider}
                    onChange={(e) => {
                      const v = Number(e.target.value);
                      setYawSlider(v);
                      sendCtrl({ type: "head_gaze", euler_deg: [v, 0, 0] });
                    }}
                  />
                </div>
                <div className="slider-box">
                  <label>
                    <span>Eye Gaze Azimuth</span>
                    <span className="mono">{gazeSlider}°</span>
                  </label>
                  <input
                    type="range"
                    min={-45}
                    max={45}
                    value={gazeSlider}
                    onChange={(e) => {
                      const v = Number(e.target.value);
                      setGazeSlider(v);
                      sendCtrl({ type: "head_gaze", gaze_az_el_deg: [v, 0], gaze_valid: true });
                    }}
                  />
                </div>
              </div>

              <div style={{ borderTop: "1px solid var(--bd)", paddingTop: 8 }}>
                <div style={{ display: "flex", justifyContent: "space-between", fontSize: "0.72rem", color: "var(--mut)", marginBottom: 5 }}>
                  <span>48 kHz Spatial Routing</span>
                  <span className="mono">MODE: {(snap?.audio.sep_mode ?? "split").toUpperCase()}</span>
                </div>
                <div className="seg-group" style={{ width: "100%", display: "grid", gridTemplateColumns: "repeat(5,1fr)", marginBottom: 8 }}>
                  {(["auto", "split", "left", "right", "raw"] as const).map((sm) => (
                    <button
                      key={sm}
                      className={`seg-btn ${steerMode === sm ? "active" : ""}`}
                      style={{ fontSize: "0.70rem", padding: "4px 2px" }}
                      onClick={() => {
                        setSteerMode(sm);
                        sendCtrl({ type: "set_audio", steer_mode: sm });
                      }}
                    >
                      {sm.toUpperCase()}
                    </button>
                  ))}
                </div>
                <div className="ctrl-row">
                  <div className="slider-box">
                    <label>
                      <span>Spatial Sharpness</span>
                      <span className="mono">{sharpness}</span>
                    </label>
                    <input
                      type="range"
                      min={1}
                      max={20}
                      step={0.5}
                      value={sharpness}
                      onChange={(e) => {
                        const v = Number(e.target.value);
                        setSharpness(v);
                        sendCtrl({ type: "set_audio", sharpness: v });
                      }}
                    />
                  </div>
                  <div className="slider-box">
                    <label>
                      <span>Output Gain</span>
                      <span className="mono">{gain.toFixed(1)}x</span>
                    </label>
                    <input
                      type="range"
                      min={0.5}
                      max={5}
                      step={0.1}
                      value={gain}
                      onChange={(e) => {
                        const v = Number(e.target.value);
                        setGain(v);
                        sendCtrl({ type: "set_audio", gain: v });
                      }}
                    />
                  </div>
                </div>
              </div>

              <WebcamTracker onPose={handleWebcamPose} />
            </>
          )}
        </div>
      </section>

      <SignalScopes frameRef={frameRef} />
    </div>
  );
}
