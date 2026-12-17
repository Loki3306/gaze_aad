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
      <header className="topbar">
        <div className="brand">
          <h1>Multimodal AAD Telemetry Workstation</h1>
          <span className={`status-dot ${connected ? "ok" : ""}`}>
            {connected ? "STREAM 30Hz" : "OFFLINE"}
          </span>
          {snap?.audio.audio_error && (
            <span className="status-dot">Audio: {snap.audio.audio_error.slice(0, 32)}</span>
          )}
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
            <span>Fusion &amp; Acoustic Gain Controller</span>
            <span className="mono">MARGIN {snap?.aad.margin.toFixed(3) ?? "0.000"}</span>
          </div>

          <div>
            <div className="mono" style={{ display: "flex", justifyContent: "space-between", fontSize: "0.73rem", marginBottom: 4 }}>
              <span style={{ color: "var(--ch-a)" }}>
                S1 (LEFT) {p0}% · {snap?.aad.gains_db[0].toFixed(1) ?? "0.0"} dB
              </span>
              <span style={{ color: "var(--ch-b)" }}>
                S2 (RIGHT) {p1}% · {snap?.aad.gains_db[1].toFixed(1) ?? "0.0"} dB
              </span>
            </div>
            <div className="bar-track" style={{ display: "flex" }}>
              <div className="bar-fill" style={{ width: `${p0}%`, background: "var(--ch-a)" }} />
              <div className="bar-fill" style={{ width: `${p1}%`, background: "var(--ch-b)" }} />
            </div>
          </div>

          <div style={{ display: "grid", gridTemplateColumns: "repeat(3,1fr)", gap: 6 }}>
            {(["eeg", "gaze", "imu"] as const).map((mod) => {
              const on = snap?.aad.mod_enabled[mod] ?? true;
              const valArr =
                mod === "eeg" ? snap?.aad.s_ea : mod === "gaze" ? snap?.aad.s_gaze : snap?.aad.s_imu;
              return (
                <button
                  key={mod}
                  className={`btn ${on ? "sage" : ""}`}
                  onClick={() => sendCtrl({ type: "set_modalities", [mod]: !on })}
                >
                  <div style={{ fontSize: "0.72rem", fontWeight: 600 }}>
                    {mod.toUpperCase()} · {on ? "ON" : "OFF"}
                  </div>
                  <div className="mono" style={{ fontSize: "0.66rem", color: "var(--mut)", marginTop: 2 }}>
                    [{valArr?.[0]?.toFixed(2) ?? "0"}, {valArr?.[1]?.toFixed(2) ?? "0"}]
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
        </div>
      </section>

      <SignalScopes frameRef={frameRef} />
    </div>
  );
}
