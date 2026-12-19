import React, { useCallback, useEffect, useRef, useState } from "react";
import { PolarRadar } from "./components/PolarRadar";
import { RoomHardwarePage } from "./components/RoomHardwarePage";
import { Scene3D } from "./components/Scene3D";
import { SignalsPage } from "./components/SignalsPage";
import { GammatoneScope, SignalScopes } from "./components/SignalScopes";
import { TrialsLabPage } from "./components/TrialsLabPage";
import {
  AppMode,
  AudioMonitorMode,
  BenchmarkSummary,
  MaestroTrialId,
  PageTab,
  ReplayTrialItem,
  TelemetryFrame,
} from "./types";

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
    <div style={{ display: "flex", flexDirection: "column", gap: 2 }}>
      <div className="mono" style={{ display: "flex", justifyContent: "space-between", fontSize: "0.66rem" }}>
        <span style={{ color: "var(--mut)", fontWeight: 600 }}>{label}</span>
        <span>
          <span style={{ color: "var(--ch-a)" }}>
            S1 {v0 >= 0 ? "+" : ""}
            {v0.toFixed(2)}
          </span>
          {" · "}
          <span style={{ color: "var(--ch-b)" }}>
            S2 {v1 >= 0 ? "+" : ""}
            {v1.toFixed(2)}
          </span>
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

  const [page, setPage] = useState<PageTab>("overview");
  const [connected, setConnected] = useState(false);
  const [snap, setSnap] = useState<TelemetryFrame | null>(null);
  const [mode, setMode] = useState<AppMode>("synthetic");
  const [yawSlider, setYawSlider] = useState(0);
  const [gazeSlider, setGazeSlider] = useState(-35);
  const [sharpness, setSharpness] = useState(8.0);
  const [gain, setGain] = useState(1.2);
  const [steerMode, setSteerMode] = useState("auto");
  const [stageView, setStageView] = useState<"split" | "3d" | "radar">("split");

  // Live 1.0x MAESTRO Streaming Replay + searchable 1602-trial catalog + Benchmarks + WebAudio
  const [trialId, setTrialId] = useState<string>("S04/eval_016");
  const [trialQuery, setTrialQuery] = useState<string>("S04/eval_016");
  const [trialCatalog, setTrialCatalog] = useState<ReplayTrialItem[]>([]);
  const [benchmarks, setBenchmarks] = useState<BenchmarkSummary | null>(null);
  const [trialLoading, setTrialLoading] = useState(false);
  const [bundleError, setBundleError] = useState<string | null>(null);
  const [replayPlaying, setReplayPlaying] = useState(false);
  const [playTime, setPlayTime] = useState(0);
  const [audioMonitor, setAudioMonitor] = useState<AudioMonitorMode>("enhanced");

  const audioStateRef = useRef<{
    ctx: AudioContext | null;
    enhGain: GainNode | null;
    rawGain: GainNode | null;
    nextPlayTime: number;
    activeSources: AudioBufferSourceNode[];
    rawBatch: Float32Array[];
    enhBatch: Float32Array[];
    batchSamples: number;
  }>({
    ctx: null,
    enhGain: null,
    rawGain: null,
    nextPlayTime: 0,
    activeSources: [],
    rawBatch: [],
    enhBatch: [],
    batchSamples: 0,
  });

  const stopAudioNodes = useCallback(() => {
    const st = audioStateRef.current;
    for (const src of st.activeSources) {
      try {
        src.stop();
      } catch (_) {}
      try {
        src.disconnect();
      } catch (_) {}
    }
    st.activeSources = [];
    st.rawBatch = [];
    st.enhBatch = [];
    st.batchSamples = 0;
    st.nextPlayTime = 0;
  }, []);

  const ensureLiveAudioContext = useCallback(() => {
    const st = audioStateRef.current;
    if (!st.ctx || st.ctx.state === "closed") {
      st.ctx = new AudioContext();
    }
    if (st.ctx.state === "suspended") {
      void st.ctx.resume();
    }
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
    return st;
  }, [audioMonitor]);

  useEffect(() => {
    modeRef.current = mode;
  }, [mode]);

  const sendCtrl = useCallback((payload: Record<string, unknown>) => {
    const ws = wsRef.current;
    if (ws && ws.readyState === WebSocket.OPEN) {
      ws.send(JSON.stringify(payload));
    }
  }, []);

  // Persistent Telemetry WebSocket across all 4 tabs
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
          setTrialQuery(data.replay.trial_id);
        }
      }
      frameRef.current = data;
      const now = performance.now();
      if (now - lastUiUpdate > 65) {
        lastUiUpdate = now;
        setSnap(data);
        if (data.mode === "replay" && data.replay) {
          if (data.replay.trial_id) {
            setTrialId(data.replay.trial_id);
          }
          setReplayPlaying(Boolean(data.replay.playing));
          setPlayTime(Number(data.replay.t_trial_sec ?? 0));
          setTrialLoading(data.phase === "LOADING" || Boolean(data.replay.loading_trial));
          setBundleError(data.audio.audio_error ?? null);
        }
      }
    };
    return () => ws.close();
  }, []);

  // Fetch /api/benchmarks and /api/replay/trials on mount
  useEffect(() => {
    let cancelled = false;
    fetch("/api/benchmarks")
      .then((r) => (r.ok ? r.json() : null))
      .then((obj) => {
        if (!cancelled && obj) setBenchmarks(obj as BenchmarkSummary);
      })
      .catch(() => {});
    fetch("/api/replay/trials")
      .then((r) => (r.ok ? r.json() : null))
      .then((obj) => {
        if (!cancelled && obj?.trials) {
          setTrialCatalog(obj.trials as ReplayTrialItem[]);
        }
      })
      .catch(() => {});
    return () => {
      cancelled = true;
    };
  }, []);

  // Refresh catalog when switching to replay mode or Trials & Lab page if still empty
  useEffect(() => {
    if ((mode !== "replay" && page !== "trials") || trialCatalog.length > 0) return;
    let cancelled = false;
    fetch("/api/replay/trials")
      .then((r) => (r.ok ? r.json() : Promise.reject(new Error(`HTTP ${r.status}`))))
      .then((obj) => {
        if (cancelled) return;
        setTrialCatalog((obj?.trials ?? []) as ReplayTrialItem[]);
      })
      .catch(() => {});
    return () => {
      cancelled = true;
    };
  }, [mode, page, trialCatalog.length]);

  // Persistent binary PCM audio stream (/ws/maestro-audio) in replay mode
  useEffect(() => {
    if (mode !== "replay") {
      stopAudioNodes();
      return;
    }
    const proto = location.protocol === "https:" ? "wss:" : "ws:";
    const wsAud = new WebSocket(`${proto}//${location.host}/ws/maestro-audio`);
    wsAud.binaryType = "arraybuffer";

    wsAud.onmessage = (ev) => {
      if (!(ev.data instanceof ArrayBuffer) || ev.data.byteLength <= 4) return;
      const st = ensureLiveAudioContext();
      const ctx = st.ctx;
      if (!ctx || !st.enhGain || !st.rawGain) return;

      const pcm = new Int16Array(ev.data, 4);
      const n = pcm.length >> 1;
      if (n <= 0) return;

      const rPart = new Float32Array(n);
      const ePart = new Float32Array(n);
      for (let i = 0; i < n; i++) {
        rPart[i] = pcm[i] / 32768.0;
        ePart[i] = pcm[n + i] / 32768.0;
      }
      st.rawBatch.push(rPart);
      st.enhBatch.push(ePart);
      st.batchSamples += n;

      if (st.batchSamples < 960) return;
      const total = st.batchSamples;
      const rawBuf = ctx.createBuffer(1, total, 16000);
      const enhBuf = ctx.createBuffer(1, total, 16000);
      const rCh = rawBuf.getChannelData(0);
      const eCh = enhBuf.getChannelData(0);
      let off = 0;
      for (let k = 0; k < st.rawBatch.length; k++) {
        rCh.set(st.rawBatch[k], off);
        eCh.set(st.enhBatch[k], off);
        off += st.rawBatch[k].length;
      }
      st.rawBatch = [];
      st.enhBatch = [];
      st.batchSamples = 0;

      const now = ctx.currentTime;
      if (st.nextPlayTime < now + 0.015 || st.nextPlayTime > now + 0.90) {
        st.nextPlayTime = now + 0.08;
      }
      const startAt = st.nextPlayTime;
      st.nextPlayTime = startAt + total / 16000.0;

      const rSrc = ctx.createBufferSource();
      rSrc.buffer = rawBuf;
      rSrc.connect(st.rawGain);
      const eSrc = ctx.createBufferSource();
      eSrc.buffer = enhBuf;
      eSrc.connect(st.enhGain);

      rSrc.start(startAt);
      eSrc.start(startAt);
      st.activeSources.push(rSrc, eSrc);
      eSrc.onended = () => {
        st.activeSources = st.activeSources.filter((s) => s !== rSrc && s !== eSrc);
      };
    };

    return () => {
      wsAud.close();
      stopAudioNodes();
    };
  }, [mode, ensureLiveAudioContext, stopAudioNodes]);

  useEffect(() => {
    const st = audioStateRef.current;
    if (st.enhGain) st.enhGain.gain.value = audioMonitor === "enhanced" ? 1.0 : 0.0;
    if (st.rawGain) st.rawGain.gain.value = audioMonitor === "raw_mix" ? 1.0 : 0.0;
  }, [audioMonitor]);

  const toggleReplayPlay = useCallback(() => {
    if (replayPlaying) {
      stopAudioNodes();
      sendCtrl({ type: "replay_ctrl", action: "pause" });
      setReplayPlaying(false);
    } else {
      ensureLiveAudioContext();
      sendCtrl({ type: "replay_ctrl", action: "play" });
      setReplayPlaying(true);
    }
  }, [replayPlaying, ensureLiveAudioContext, sendCtrl, stopAudioNodes]);

  const restartReplay = useCallback(() => {
    stopAudioNodes();
    ensureLiveAudioContext();
    sendCtrl({ type: "replay_ctrl", action: "restart" });
    sendCtrl({ type: "replay_ctrl", action: "play" });
    setPlayTime(0);
    setReplayPlaying(true);
  }, [ensureLiveAudioContext, sendCtrl, stopAudioNodes]);

  const loadSelectedTrial = useCallback(
    (nextTid: string, tSwitchSec?: number, jumpToOverview = false) => {
      const cleaned = nextTid.trim();
      if (!cleaned) return;
      if (modeRef.current !== "replay") {
        setMode("replay");
        modeRef.current = "replay";
        sendCtrl({ type: "set_mode", mode: "replay" });
      }
      stopAudioNodes();
      ensureLiveAudioContext();
      setBundleError(null);
      setTrialLoading(true);
      setTrialId(cleaned);
      setTrialQuery(cleaned);
      const payload: Record<string, unknown> = {
        type: "replay_ctrl",
        action: "select_trial",
        trial_id: cleaned,
        autoplay: true,
      };
      if (tSwitchSec !== undefined) {
        payload.t_switch_sec = tSwitchSec;
      }
      sendCtrl(payload);
      if (jumpToOverview) setPage("overview");
    },
    [ensureLiveAudioContext, sendCtrl, stopAudioNodes]
  );

  const handleWebcamPose = useCallback(
    (euler: [number, number, number], gazeAzEl: [number, number], valid: boolean) => {
      sendCtrl({ type: "head_gaze", euler_deg: euler, gaze_az_el_deg: gazeAzEl, gaze_valid: valid });
    },
    [sendCtrl]
  );

  const setAudioMonitorAndSync = useCallback(
    (nextMode: AudioMonitorMode) => {
      setAudioMonitor(nextMode);
      if (modeRef.current === "live_room") {
        sendCtrl({ type: "set_audio", ab_monitor: nextMode });
      }
    },
    [sendCtrl]
  );

  const handleYawChange = useCallback(
    (v: number) => {
      setYawSlider(v);
      sendCtrl({ type: "head_gaze", euler_deg: [v, 0, 0] });
    },
    [sendCtrl]
  );

  const handleGazeChange = useCallback(
    (v: number) => {
      setGazeSlider(v);
      sendCtrl({ type: "head_gaze", gaze_az_el_deg: [v, 0], gaze_valid: true });
    },
    [sendCtrl]
  );

  const handleSharpnessChange = useCallback(
    (v: number) => {
      setSharpness(v);
      sendCtrl({ type: "set_audio", sharpness: v });
    },
    [sendCtrl]
  );

  const handleGainChange = useCallback(
    (v: number) => {
      setGain(v);
      sendCtrl({ type: "set_audio", gain: v });
    },
    [sendCtrl]
  );

  const handleSteerModeChange = useCallback(
    (sm: string) => {
      setSteerMode(sm);
      sendCtrl({ type: "set_audio", steer_mode: sm });
    },
    [sendCtrl]
  );

  // Hotkeys: B = instant A/B toggle, Space = Play/Pause in Replay
  useEffect(() => {
    const onKey = (ev: KeyboardEvent) => {
      const tag = (ev.target as HTMLElement | null)?.tagName;
      if (tag === "INPUT" || tag === "SELECT" || tag === "TEXTAREA") return;
      if (ev.key === "b" || ev.key === "B") {
        ev.preventDefault();
        setAudioMonitorAndSync(audioMonitor === "enhanced" ? "raw_mix" : "enhanced");
      } else if (ev.code === "Space" && modeRef.current === "replay") {
        ev.preventDefault();
        toggleReplayPlay();
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [audioMonitor, setAudioMonitorAndSync, toggleReplayPlay]);

  const p0Num = (snap?.aad.probs[0] ?? 0.5) * 100;
  const p1Num = (snap?.aad.probs[1] ?? 0.5) * 100;
  const p0 = p0Num.toFixed(1);
  const p1 = p1Num.toFixed(1);
  const activeSpk = snap?.aad.active_spk ?? 0;
  const confPct = Math.max(p0Num, p1Num).toFixed(1);
  const margin = snap?.aad.margin ?? 0;
  const targetSlot = snap?.replay?.target_slot;
  const switchTSec = snap?.replay?.t_switch_sec ?? null;
  const isMatch = targetSlot !== undefined && targetSlot === activeSpk;
  const switchState = snap?.aad.switch_state ?? (margin > 0.08 ? "LOCKED" : "WARMING");
  const cpProb = snap?.aad.changepoint_prob ?? 0;
  const spkVad = snap?.audio.spk_vad ?? [true, true];
  const backendLabel = snap?.aad.backend ?? (mode === "live_room" ? "live_room_guided" : "simulator");

  return (
    <div className="app-shell">
      <header className="topbar">
        <div className="brand">
          <h1>Gaze-AAD Cockpit</h1>
          <span className={`status-dot ${connected ? "ok" : ""}`}>
            {mode === "replay"
              ? trialLoading
                ? "FETCHING..."
                : replayPlaying
                ? "LIVE 1.0x"
                : "READY"
              : connected
              ? "STREAM 30Hz"
              : "OFFLINE"}
          </span>
        </div>

        {/* 4 Persistent Top-Bar Page Tabs */}
        <nav className="seg-group" aria-label="Dashboard Pages">
          {(
            [
              ["overview", "Overview"],
              ["signals", "Signals"],
              ["trials", "Trials & Lab"],
              ["room", "Room & Hardware"],
            ] as [PageTab, string][]
          ).map(([tab, label]) => (
            <button
              key={tab}
              type="button"
              className={`seg-btn ${page === tab ? "active" : ""}`}
              onClick={() => setPage(tab)}
            >
              {label}
            </button>
          ))}
        </nav>

        {/* Operating Mode Switch */}
        <div className="seg-group" aria-label="Operating Mode">
          {(
            [
              ["synthetic", "Sim"],
              ["live_room", "Live 48k"],
              ["replay", "MAESTRO"],
            ] as [AppMode, string][]
          ).map(([m, label]) => (
            <button
              key={m}
              type="button"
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

      <main className="min-h-0" style={{ height: "100%" }}>
        {page === "overview" && (
          <div className="overview-grid">
            {/* LEFT COLUMN: Spatial Stage (62%) + Gammatone & A/B Audio (38%) */}
            <div className="overview-left">
              <div className="card card-fill">
                <div className="card-title">
                  <span>Spatial Stage</span>
                  <div style={{ display: "flex", alignItems: "center", gap: 6 }}>
                    <span className="mono">
                      S1 {snap?.audio.est_az_deg[0] ?? -45}° · S2 {snap?.audio.est_az_deg[1] ?? 45}°
                    </span>
                    <div className="seg-group">
                      {(
                        [
                          ["split", "Split"],
                          ["3d", "3D"],
                          ["radar", "Radar"],
                        ] as ["split" | "3d" | "radar", string][]
                      ).map(([sv, lbl]) => (
                        <button
                          key={sv}
                          type="button"
                          className={`seg-btn ${stageView === sv ? "active" : ""}`}
                          style={{ fontSize: "0.62rem", padding: "1px 5px" }}
                          onClick={() => setStageView(sv)}
                        >
                          {lbl}
                        </button>
                      ))}
                    </div>
                  </div>
                </div>
                <div style={{ position: "relative", flex: 1, minHeight: 0, overflow: "hidden" }}>
                  <div
                    style={{
                      position: "absolute",
                      inset: 0,
                      display: "grid",
                      gridTemplateColumns: stageView === "split" ? "minmax(0, 1.25fr) minmax(0, 1fr)" : "minmax(0, 1fr)",
                      gridTemplateRows: "minmax(0, 1fr)",
                      gap: 6,
                    }}
                  >
                    {stageView !== "radar" && <Scene3D frameRef={frameRef} />}
                    {stageView !== "3d" && <PolarRadar frameRef={frameRef} />}
                  </div>
                </div>
              </div>

              <div className="card card-fill">
                <div className="card-title">
                  <span>Cochlear Gammatone · 8-Band ERB</span>
                  <span className="mono">
                    VAD:{" "}
                    <b style={{ color: spkVad[0] ? "var(--ch-a)" : "var(--mut)" }}>
                      S1 {spkVad[0] ? "TALK" : "IDLE"}
                    </b>
                    {" · "}
                    <b style={{ color: spkVad[1] ? "var(--ch-b)" : "var(--mut)" }}>
                      S2 {spkVad[1] ? "TALK" : "IDLE"}
                    </b>
                  </span>
                </div>
                <GammatoneScope frameRef={frameRef} />
                <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", gap: 6, flexShrink: 0 }}>
                  <span style={{ fontSize: "0.66rem", color: "var(--mut)", fontWeight: 600 }}>A/B [B]</span>
                  <div className="seg-group" style={{ flex: 1, display: "grid", gridTemplateColumns: "repeat(3, 1fr)" }}>
                    {(
                      [
                        ["enhanced", "AAD Enhanced"],
                        ["raw_mix", "Raw 2-Spk"],
                        ["mute", "Mute"],
                      ] as [AudioMonitorMode, string][]
                    ).map(([am, label]) => (
                      <button
                        key={am}
                        type="button"
                        className={`seg-btn ${audioMonitor === am ? "active" : ""}`}
                        style={{ fontSize: "0.65rem", padding: "2px 4px" }}
                        onClick={() => setAudioMonitorAndSync(am)}
                      >
                        {label}
                      </button>
                    ))}
                  </div>
                </div>
              </div>
            </div>

            {/* CENTER COLUMN: Compact 3-Scope Stack (EEG + IMU + Gaze) */}
            <div className="min-h-0" style={{ height: "100%" }}>
              <SignalScopes
                frameRef={frameRef}
                variant="compact"
                showGammatone={false}
                onExpand={() => setPage("signals")}
              />
            </div>

            {/* RIGHT COLUMN: Controls + Prediction + Modality Evidence */}
            <div className="card card-fill" style={{ overflowY: "auto" }}>
              <div className="card-title">
                <span>{mode === "replay" ? "MAESTRO Decision" : "Fusion Controller"}</span>
                <span className="mono">MARGIN {margin.toFixed(3)}</span>
              </div>

              {mode === "replay" ? (
                <div className="sub-panel">
                  <div style={{ display: "flex", alignItems: "center", gap: 4 }}>
                    <input
                      aria-label="MAESTRO Trial"
                      list="maestro-trials-list"
                      value={trialQuery}
                      placeholder="S01..S20/eval_001 or SWITCH::..."
                      onChange={(e) => {
                        const v = e.target.value;
                        setTrialQuery(v);
                        if (trialCatalog.some((t) => t.trial_id === v) || MAESTRO_TRIALS.includes(v as MaestroTrialId)) {
                          loadSelectedTrial(v);
                        }
                      }}
                      onKeyDown={(e) => {
                        if (e.key === "Enter") loadSelectedTrial(trialQuery);
                      }}
                      className="text-input mono"
                      style={{ flex: 1 }}
                    />
                    <datalist id="maestro-trials-list">
                      {Array.from(
                        new Set([
                          ...(trialCatalog.length > 0 ? trialCatalog.map((t) => t.trial_id) : []),
                          ...(snap?.replay?.available_trials ?? []),
                          ...MAESTRO_TRIALS,
                        ])
                      ).map((id) => (
                        <option key={id} value={id} />
                      ))}
                    </datalist>
                    <button
                      type="button"
                      disabled={trialLoading}
                      className="btn"
                      style={{ padding: "3px 6px", fontSize: "0.68rem" }}
                      onClick={() => loadSelectedTrial(trialQuery)}
                    >
                      Load
                    </button>
                  </div>
                  <div style={{ display: "flex", gap: 4 }}>
                    <button
                      type="button"
                      disabled={trialLoading}
                      className={`btn ${replayPlaying ? "active" : "sage"}`}
                      style={{ flex: 1, fontWeight: 600 }}
                      onClick={toggleReplayPlay}
                    >
                      {trialLoading ? "Fetching..." : replayPlaying ? "Pause [Space]" : "Play [Space]"}
                    </button>
                    <button
                      type="button"
                      disabled={trialLoading}
                      className="btn"
                      onClick={restartReplay}
                    >
                      Restart
                    </button>
                  </div>
                  <div className="mono" style={{ fontSize: "0.64rem", color: "var(--mut)" }}>
                    t={playTime.toFixed(1)}s / {(snap?.replay?.duration_sec ?? 30).toFixed(0)}s · F
                    {snap?.replay?.fold ?? 0} · {snap?.audio.sep_mode ?? "oracle"}
                    {switchTSec !== null ? ` · SW@${switchTSec.toFixed(1)}s` : ""}
                  </div>
                  <div className="bar-track" style={{ height: 5 }}>
                    <div
                      className="bar-fill"
                      style={{
                        width: `${Math.min(100, (playTime / Math.max(snap?.replay?.duration_sec ?? 30, 1)) * 100)}%`,
                        background: "var(--ch-a)",
                      }}
                    />
                  </div>
                  {bundleError && (
                    <div className="mono" style={{ fontSize: "0.65rem", color: "var(--warn)" }}>
                      Error: {bundleError}
                    </div>
                  )}
                </div>
              ) : (
                <div className="sub-panel">
                  <div style={{ display: "grid", gridTemplateColumns: "repeat(3,1fr)", gap: 4 }}>
                    {(["eeg", "gaze", "imu"] as const).map((mod) => {
                      const on = snap?.aad.mod_enabled[mod] ?? true;
                      return (
                        <button
                          key={mod}
                          type="button"
                          className={`btn ${on ? "sage" : ""}`}
                          style={{ padding: "3px 4px", fontSize: "0.66rem", fontWeight: 600 }}
                          onClick={() => sendCtrl({ type: "set_modalities", [mod]: !on })}
                        >
                          {mod.toUpperCase()} {on ? "ON" : "OFF"}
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
                        onChange={(e) => handleYawChange(Number(e.target.value))}
                      />
                    </div>
                    <div className="slider-box">
                      <label>
                        <span>Eye Gaze</span>
                        <span className="mono">{gazeSlider}°</span>
                      </label>
                      <input
                        type="range"
                        min={-45}
                        max={45}
                        value={gazeSlider}
                        onChange={(e) => handleGazeChange(Number(e.target.value))}
                      />
                    </div>
                  </div>
                </div>
              )}

              {/* Prediction & Switch State Card */}
              <div className="sub-panel">
                <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 4 }}>
                  <div className="mono" style={{ fontSize: "0.78rem", fontWeight: 700 }}>
                    <span style={{ color: activeSpk === 0 ? "var(--ch-a)" : "var(--ch-b)" }}>
                      S{activeSpk + 1} ({confPct}%)
                    </span>
                  </div>
                  <div style={{ display: "flex", gap: 4, flexWrap: "wrap", justifyContent: "flex-end" }}>
                    <span
                      className="status-dot ok"
                      style={{
                        fontSize: "0.61rem",
                        color:
                          switchState === "SWITCHING"
                            ? "var(--warn)"
                            : switchState === "FROZEN_SILENCE"
                            ? "var(--mut)"
                            : switchState === "LOCKED"
                            ? "var(--sage)"
                            : "var(--ch-b)",
                        borderColor:
                          switchState === "SWITCHING"
                            ? "var(--warn)"
                            : switchState === "FROZEN_SILENCE"
                            ? "var(--bd-strong)"
                            : switchState === "LOCKED"
                            ? "var(--sage)"
                            : "var(--ch-b)",
                      }}
                    >
                      {switchState.replace("_", " ")} · cp {cpProb.toFixed(2)}
                    </span>
                    {targetSlot !== undefined && (
                      <span
                        className="status-dot ok"
                        style={{
                          fontSize: "0.61rem",
                          color: isMatch ? "var(--sage)" : "var(--warn)",
                          borderColor: isMatch ? "var(--sage)" : "var(--warn)",
                        }}
                      >
                        GT S{targetSlot + 1} · {isMatch ? "MATCH" : "MISS"}
                      </span>
                    )}
                  </div>
                </div>

                <div className="mono" style={{ fontSize: "0.63rem", color: "var(--mut)" }}>
                  ENGINE: {backendLabel.toUpperCase()}
                </div>

                <div className="mono" style={{ display: "flex", justifyContent: "space-between", fontSize: "0.68rem" }}>
                  <span style={{ color: "var(--ch-a)" }}>
                    S1 {p0}% · {snap?.aad.gains_db[0].toFixed(1) ?? "0.0"} dB
                  </span>
                  <span style={{ color: "var(--ch-b)" }}>
                    S2 {p1}% · {snap?.aad.gains_db[1].toFixed(1) ?? "0.0"} dB
                  </span>
                </div>
                <div className="bar-track" style={{ display: "flex", height: 7 }}>
                  <div className="bar-fill" style={{ width: `${p0}%`, background: "var(--ch-a)" }} />
                  <div className="bar-fill" style={{ width: `${p1}%`, background: "var(--ch-b)" }} />
                </div>
              </div>

              {/* Per-Modality Contribution Breakdown */}
              <div className="sub-panel" style={{ gap: 6 }}>
                <EvidenceBar
                  label="EEG-AUDIO (s_EA)"
                  v0={snap?.aad.s_ea[0] ?? 0}
                  v1={snap?.aad.s_ea[1] ?? 0}
                />
                <EvidenceBar
                  label={`EYE GAZE (α=${(snap?.aad.alpha_gaze ?? 0).toFixed(2)})`}
                  v0={snap?.aad.s_gaze[0] ?? 0}
                  v1={snap?.aad.s_gaze[1] ?? 0}
                />
                <EvidenceBar
                  label={`HEAD IMU (α=${(snap?.aad.alpha_imu ?? 0).toFixed(2)})`}
                  v0={snap?.aad.s_imu[0] ?? 0}
                  v1={snap?.aad.s_imu[1] ?? 0}
                />
              </div>

              {/* Quick Info + Deep-Dive Page Links */}
              <div className="sub-panel" style={{ marginTop: "auto", gap: 4 }}>
                <div style={{ fontSize: "0.65rem", color: "var(--mut)", fontWeight: 600 }}>
                  DEEP-DIVE WORKSPACES
                </div>
                <div style={{ display: "grid", gridTemplateColumns: "repeat(3, 1fr)", gap: 4 }}>
                  <button
                    type="button"
                    className="btn"
                    style={{ fontSize: "0.65rem", padding: "4px 4px" }}
                    onClick={() => setPage("signals")}
                  >
                    Signals ↗
                  </button>
                  <button
                    type="button"
                    className="btn"
                    style={{ fontSize: "0.65rem", padding: "4px 4px" }}
                    onClick={() => setPage("trials")}
                  >
                    Trials &amp; Lab ↗
                  </button>
                  <button
                    type="button"
                    className="btn"
                    style={{ fontSize: "0.65rem", padding: "4px 4px" }}
                    onClick={() => setPage("room")}
                  >
                    Room/HW ↗
                  </button>
                </div>
              </div>
            </div>
          </div>
        )}

        {page === "signals" && <SignalsPage frameRef={frameRef} />}

        {page === "trials" && (
          <TrialsLabPage
            trials={trialCatalog}
            currentTrialId={trialId}
            benchmarks={benchmarks}
            onPlayTrial={(tid, tSw) => loadSelectedTrial(tid, tSw, true)}
          />
        )}

        {page === "room" && (
          <RoomHardwarePage
            snap={snap}
            yawSlider={yawSlider}
            gazeSlider={gazeSlider}
            sharpness={sharpness}
            gain={gain}
            steerMode={steerMode}
            audioMonitor={audioMonitor}
            onYawChange={handleYawChange}
            onGazeChange={handleGazeChange}
            onSharpnessChange={handleSharpnessChange}
            onGainChange={handleGainChange}
            onSteerModeChange={handleSteerModeChange}
            onAudioMonitorChange={setAudioMonitorAndSync}
            onSendCtrl={sendCtrl}
            onWebcamPose={handleWebcamPose}
          />
        )}
      </main>
    </div>
  );
}
