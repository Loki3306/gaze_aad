import React, { useCallback, useEffect, useRef, useState } from "react";
import { Scene3D } from "./components/Scene3D";
import { SignalScopes } from "./components/SignalScopes";
import { WebcamTracker } from "./components/WebcamTracker";
import { AppMode, TelemetryFrame } from "./types";

export default function App() {
  const frameRef = useRef<TelemetryFrame | null>(null);
  const wsRef = useRef<WebSocket | null>(null);

  const [connected, setConnected] = useState(false);
  const [snap, setSnap] = useState<TelemetryFrame | null>(null);
  const [mode, setMode] = useState<AppMode>("synthetic");
  const [yawSlider, setYawSlider] = useState(0);
  const [gazeSlider, setGazeSlider] = useState(-35);
  const [sharpness, setSharpness] = useState(8.0);
  const [gain, setGain] = useState(1.2);
  const [steerMode, setSteerMode] = useState("auto");

  const sendCtrl = useCallback((payload: Record<string, unknown>) => {
    const ws = wsRef.current;
    if (ws && ws.readyState === WebSocket.OPEN) {
      ws.send(JSON.stringify(payload));
    }
  }, []);

  useEffect(() => {
    const proto = location.protocol === "https:" ? "wss:" : "ws:";
    const ws = new WebSocket(`${proto}//${location.host}/ws/telemetry`);
    wsRef.current = ws;

    let lastUiUpdate = 0;
    ws.onopen = () => setConnected(true);
    ws.onclose = () => setConnected(false);
    ws.onmessage = (ev) => {
      const data = JSON.parse(ev.data) as TelemetryFrame;
      frameRef.current = data;
      const now = performance.now();
      if (now - lastUiUpdate > 85) {
        lastUiUpdate = now;
        setSnap(data);
        setMode(data.mode);
      }
    };
    return () => ws.close();
  }, []);

  const handleWebcamPose = useCallback(
    (euler: [number, number, number], gazeAzEl: [number, number], valid: boolean) => {
      sendCtrl({ type: "head_gaze", euler_deg: euler, gaze_az_el_deg: gazeAzEl, gaze_valid: valid });
    },
    [sendCtrl]
  );

  const p0 = ((snap?.aad.probs[0] ?? 0.5) * 100).toFixed(1);
  const p1 = ((snap?.aad.probs[1] ?? 0.5) * 100).toFixed(1);

  return (
    <div className="app-shell">
      {/* Top Bar */}
      <header className="topbar">
        <div className="brand">
          <h1>Gaze-AAD Multimodal Visualizer</h1>
          <span className={`pill ${connected ? "ok" : "err"}`}>
            {connected ? "LIVE WS 30Hz" : "DISCONNECTED"}
          </span>
          {snap?.audio.audio_error && (
            <span className="pill err">Audio: {snap.audio.audio_error.slice(0, 32)}</span>
          )}
        </div>

        <div className="mode-tabs">
          {(
            [
              ["synthetic", "Interactive Simulator"],
              ["live_room", "Live Room 48kHz Audio"],
              ["replay", "MAESTRO Replay"],
            ] as [AppMode, string][]
          ).map(([m, label]) => (
            <button
              key={m}
              className={`btn ${mode === m ? "active" : ""}`}
              onClick={() => {
                setMode(m);
                sendCtrl({ type: "set_mode", mode: m });
              }}
            >
              {label}
            </button>
          ))}
        </div>

        <div className="hud-pills">
          <div className="hud-chip">
            Sep <b>{snap?.latency.sep_ms.toFixed(1) ?? "-"} ms</b>
          </div>
          <div className="hud-chip">
            DSP <b>{snap?.latency.dsp_ms.toFixed(1) ?? "-"} ms</b>
          </div>
          <div className="hud-chip">
            NN <b>{snap?.latency.nn_ms.toFixed(1) ?? "-"} ms</b>
          </div>
          <div className="hud-chip">
            E2E <b>{snap?.latency.e2e_ms.toFixed(0) ?? "-"} ms</b>
          </div>
        </div>
      </header>

      {/* Center: 3D Head/Eyes + Multimodal Fusion & Controls */}
      <section className="main-grid">
        <div className="card">
          <div className="card-title">
            <span>3D Head, Eye Gaze &amp; Acoustic Arena</span>
            <span style={{ color: "var(--green)" }}>
              Spk 1: {snap?.audio.est_az_deg[0] ?? -45}° | Spk 2: {snap?.audio.est_az_deg[1] ?? 45}°
            </span>
          </div>
          <Scene3D frameRef={frameRef} />
        </div>

        <div className="card" style={{ overflowY: "auto" }}>
          <div className="card-title">
            <span>Multimodal Attention &amp; Steering</span>
            <span>Margin: {snap?.aad.margin.toFixed(3) ?? "0.000"}</span>
          </div>

          {/* Attention Posterior */}
          <div>
            <div style={{ display: "flex", justifyContent: "space-between", fontSize: "0.78rem", marginBottom: 4 }}>
              <span style={{ color: "var(--cyan)" }}>
                Spk 1 (Phone/L): <b>{p0}%</b> ({snap?.aad.gains_db[0].toFixed(1) ?? "0.0"} dB)
              </span>
              <span style={{ color: "var(--amber)" }}>
                Spk 2 (Tab/R): <b>{p1}%</b> ({snap?.aad.gains_db[1].toFixed(1) ?? "0.0"} dB)
              </span>
            </div>
            <div className="bar-track" style={{ display: "flex" }}>
              <div className="bar-fill" style={{ width: `${p0}%`, background: "var(--cyan)" }} />
              <div className="bar-fill" style={{ width: `${p1}%`, background: "var(--amber)" }} />
            </div>
          </div>

          {/* Modality Logits & Dropout Toggles */}
          <div style={{ display: "grid", gridTemplateColumns: "repeat(3,1fr)", gap: 6 }}>
            {(["eeg", "gaze", "imu"] as const).map((mod) => {
              const on = snap?.aad.mod_enabled[mod] ?? true;
              const valArr =
                mod === "eeg" ? snap?.aad.s_ea : mod === "gaze" ? snap?.aad.s_gaze : snap?.aad.s_imu;
              return (
                <button
                  key={mod}
                  className={`btn ${on ? "good" : ""}`}
                  onClick={() => sendCtrl({ type: "set_modalities", [mod]: !on })}
                >
                  {mod.toUpperCase()} {on ? "ON" : "OFF"}
                  <div style={{ fontSize: "0.68rem", opacity: 0.85 }}>
                    [{valArr?.[0]?.toFixed(2) ?? "0"}, {valArr?.[1]?.toFixed(2) ?? "0"}]
                  </div>
                </button>
              );
            })}
          </div>

          {/* Manual Head & Eye Controls */}
          <div className="ctrl-row">
            <div className="slider-box">
              <label>
                <span>Head Yaw</span>
                <span>{yawSlider}°</span>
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
                <span>{gazeSlider}°</span>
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

          {/* Live Room Audio Controls */}
          <div style={{ borderTop: "1px solid var(--bd)", paddingTop: 8 }}>
            <div style={{ fontSize: "0.76rem", color: "var(--mut)", marginBottom: 4 }}>
              Live 48kHz Audio Routing ({snap?.audio.sep_mode ?? "split"}):
            </div>
            <div style={{ display: "grid", gridTemplateColumns: "repeat(5,1fr)", gap: 4, marginBottom: 6 }}>
              {(["auto", "split", "left", "right", "raw"] as const).map((sm) => (
                <button
                  key={sm}
                  className={`btn ${steerMode === sm ? "active" : ""}`}
                  style={{ padding: "4px 6px", fontSize: "0.72rem" }}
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
                  <span>Sharpness</span>
                  <span>{sharpness}</span>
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
                  <span>Gain</span>
                  <span>{gain.toFixed(1)}x</span>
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
        </div>
      </section>

      {/* Bottom: 60 FPS Signal Oscilloscopes */}
      <SignalScopes frameRef={frameRef} />
    </div>
  );
}
