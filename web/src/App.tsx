import React, { useCallback, useEffect, useRef, useState } from "react";
import { Scene3D } from "./components/Scene3D";
import { SignalScopes } from "./components/SignalScopes";
import { WebcamTracker } from "./components/WebcamTracker";
import { AppMode, AudioMonitorMode, MaestroTrialId, TelemetryFrame } from "./types";

const MAESTRO_TRIALS: MaestroTrialId[] = [
  "S02/eval_007",
  "S04/eval_016",
  "S06/eval_027",
  "S09/eval_002",
  "S13/eval_014",
];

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
  const [trialId, setTrialId] = useState<MaestroTrialId>("S02/eval_007");
  const [replayPlaying, setReplayPlaying] = useState(true);
  const [audioMonitor, setAudioMonitor] = useState<AudioMonitorMode>("mute");
  const audioMonitorRef = useRef<AudioMonitorMode>("mute");

  useEffect(() => {
    audioMonitorRef.current = audioMonitor;
  }, [audioMonitor]);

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

  const audioActive = mode === "replay" && audioMonitor !== "mute";

  useEffect(() => {
    if (!audioActive) return;

    const ctx = new AudioContext({ sampleRate: 16000 });
    if (ctx.state === "suspended") {
      void ctx.resume();
    }

    let nextPlayTime = 0;
    const proto = location.protocol === "https:" ? "wss:" : "ws:";
    const ws = new WebSocket(`${proto}//${location.host}/ws/maestro-audio`);
    ws.binaryType = "arraybuffer";

    ws.onmessage = (ev) => {
      if (!(ev.data instanceof ArrayBuffer)) return;
      const buf = ev.data;
      if (buf.byteLength <= 4 || (buf.byteLength - 4) % 4 !== 0) return;

      const selected = audioMonitorRef.current;
      if (selected === "mute") return;

      const n = (buf.byteLength - 4) / 4;
      // Packet layout: <I uint32 seq (4B) + int16[N] raw_mix + int16[N] enhanced
      const srcInt16 =
        selected === "raw_mix"
          ? new Int16Array(buf, 4, n)
          : new Int16Array(buf, 4 + n * 2, n);

      const audioBuf = ctx.createBuffer(1, n, 16000);
      const ch = audioBuf.getChannelData(0);
      for (let i = 0; i < n; i++) {
        ch[i] = Math.tanh((srcInt16[i] / 32768) * 2.2);
      }

      const now = ctx.currentTime;
      // 550 ms playout buffer so SepFormer (150ms) + AAD hop (160ms) + tunnel jitter never underrun
      if (nextPlayTime < now + 0.02 || nextPlayTime > now + 1.8) {
        nextPlayTime = now + 0.55;
      }

      const srcNode = ctx.createBufferSource();
      srcNode.buffer = audioBuf;
      srcNode.connect(ctx.destination);
      srcNode.start(nextPlayTime);
      nextPlayTime += audioBuf.duration;
    };

    return () => {
      ws.onopen = null;
      ws.onmessage = null;
      ws.onerror = null;
      ws.onclose = null;
      if (ws.readyState === WebSocket.OPEN || ws.readyState === WebSocket.CONNECTING) {
        ws.close();
      }
      if (ctx.state !== "closed") {
        void ctx.close();
      }
    };
  }, [audioActive]);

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
              <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 6 }}>
                <span
                  style={{
                    fontSize: "0.72rem",
                    fontWeight: 600,
                    color: "var(--mut)",
                    textTransform: "uppercase",
                    letterSpacing: "0.5px",
                  }}
                >
                  MAESTRO Replay
                </span>
                <span className="mono" style={{ fontSize: "0.69rem", color: "var(--mut)" }}>
                  {snap?.phase ?? "READY"} · t={snap?.t_sec.toFixed(1) ?? "0.0"}s
                </span>
              </div>

              <div style={{ display: "flex", alignItems: "center", gap: 6 }}>
                <select
                  aria-label="MAESTRO Trial"
                  value={trialId}
                  onChange={(e) => {
                    const next = e.target.value as MaestroTrialId;
                    setTrialId(next);
                    setReplayPlaying(true);
                    sendCtrl({ type: "replay_ctrl", action: "select_trial", trial_id: next });
                  }}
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
                  {MAESTRO_TRIALS.map((id) => (
                    <option key={id} value={id}>
                      {id}
                    </option>
                  ))}
                </select>

                <button
                  type="button"
                  className={`btn ${replayPlaying ? "active" : "sage"}`}
                  style={{ padding: "4px 10px", fontSize: "0.73rem" }}
                  onClick={() => {
                    const next = !replayPlaying;
                    setReplayPlaying(next);
                    sendCtrl({ type: "replay_ctrl", action: next ? "play" : "pause" });
                  }}
                >
                  {replayPlaying ? "Pause" : "Play"}
                </button>

                <button
                  type="button"
                  className="btn"
                  style={{ padding: "4px 10px", fontSize: "0.73rem" }}
                  onClick={() => {
                    setReplayPlaying(true);
                    sendCtrl({ type: "replay_ctrl", action: "restart" });
                  }}
                >
                  Restart
                </button>
              </div>

              <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", gap: 8 }}>
                <span style={{ fontSize: "0.71rem", color: "var(--mut)" }}>Audio Monitor</span>
                <div className="seg-group" style={{ flex: 1, display: "grid", gridTemplateColumns: "repeat(3, 1fr)" }}>
                  {(
                    [
                      ["mute", "Mute"],
                      ["enhanced", "Enhanced"],
                      ["raw_mix", "Raw Mix"],
                    ] as [AudioMonitorMode, string][]
                  ).map(([am, label]) => (
                    <button
                      key={am}
                      type="button"
                      className={`seg-btn ${audioMonitor === am ? "active" : ""}`}
                      style={{ fontSize: "0.70rem", padding: "3px 6px" }}
                      onClick={() => setAudioMonitor(am)}
                    >
                      {label}
                    </button>
                  ))}
                </div>
              </div>
            </div>
          )}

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
