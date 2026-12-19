import React, { useState } from "react";
import { AudioMonitorMode, TelemetryFrame } from "../types";
import { WebcamTracker } from "./WebcamTracker";

interface RoomHardwarePageProps {
  snap: TelemetryFrame | null;
  yawSlider: number;
  gazeSlider: number;
  sharpness: number;
  gain: number;
  steerMode: string;
  audioMonitor: AudioMonitorMode;
  onYawChange: (v: number) => void;
  onGazeChange: (v: number) => void;
  onSharpnessChange: (v: number) => void;
  onGainChange: (v: number) => void;
  onSteerModeChange: (m: string) => void;
  onAudioMonitorChange: (m: AudioMonitorMode) => void;
  onSendCtrl: (payload: Record<string, unknown>) => void;
  onWebcamPose: (euler: [number, number, number], gazeAzEl: [number, number], valid: boolean) => void;
}

export const RoomHardwarePage: React.FC<RoomHardwarePageProps> = ({
  snap,
  yawSlider,
  gazeSlider,
  sharpness,
  gain,
  steerMode,
  audioMonitor,
  onYawChange,
  onGazeChange,
  onSharpnessChange,
  onGainChange,
  onSteerModeChange,
  onAudioMonitorChange,
  onSendCtrl,
  onWebcamPose,
}) => {
  const [swapMicLR, setSwapMicLR] = useState(false);
  const [autoLevel, setAutoLevel] = useState(true);
  const [webcamSteer, setWebcamSteer] = useState(true);

  const accel = snap?.head.accel_mps2 ?? [0, 0, 9.81];
  const omega = snap?.head.omega_dps ?? [0, 0, 0];

  return (
    <div className="page-grid-2">
      {/* Left: Webcam + Manual Head/Gaze + Modality Dropouts */}
      <div className="card card-fill" style={{ overflowY: "auto" }}>
        <div className="card-title">
          <span>Head, Gaze &amp; Modality Controls</span>
          <span className="mono">Live Sensors · Dropout Lab</span>
        </div>

        <WebcamTracker onPose={onWebcamPose} />

        <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", gap: 8 }}>
          <span style={{ fontSize: "0.72rem", color: "var(--mut)", fontWeight: 600 }}>
            Webcam Steering (Live 48kHz Room)
          </span>
          <button
            type="button"
            className={`btn ${webcamSteer ? "sage" : ""}`}
            onClick={() => {
              const next = !webcamSteer;
              setWebcamSteer(next);
              onSendCtrl({ type: "set_audio", webcam_steering: next });
            }}
          >
            {webcamSteer ? "ENABLED" : "BYPASSED"}
          </button>
        </div>

        <div className="sub-panel">
          <div style={{ fontSize: "0.69rem", color: "var(--mut)", fontWeight: 600, marginBottom: 4 }}>
            Manual Head Yaw &amp; Eye Gaze Injection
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
                onChange={(e) => onYawChange(Number(e.target.value))}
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
                onChange={(e) => onGazeChange(Number(e.target.value))}
              />
            </div>
          </div>
        </div>

        <div className="sub-panel">
          <div style={{ fontSize: "0.69rem", color: "var(--mut)", fontWeight: 600, marginBottom: 6 }}>
            Modality Dropout Switches (Live Ablation)
          </div>
          <div style={{ display: "grid", gridTemplateColumns: "repeat(3,1fr)", gap: 6 }}>
            {(["eeg", "gaze", "imu"] as const).map((mod) => {
              const on = snap?.aad.mod_enabled[mod] ?? true;
              return (
                <button
                  key={mod}
                  type="button"
                  className={`btn ${on ? "sage" : ""}`}
                  onClick={() => onSendCtrl({ type: "set_modalities", [mod]: !on })}
                >
                  <div style={{ fontSize: "0.72rem", fontWeight: 600 }}>
                    {mod.toUpperCase()} · {on ? "ON" : "OFF"}
                  </div>
                </button>
              );
            })}
          </div>
        </div>
      </div>

      {/* Right: 48 kHz StereoSpatialSeparator + Sensor/Latency Diagnostics */}
      <div className="min-h-0" style={{ display: "grid", gridTemplateRows: "auto 1fr", gap: 8 }}>
        <div className="card">
          <div className="card-title">
            <span>48 kHz StereoSpatialSeparator</span>
            <span className="mono">MODE: {(snap?.audio.sep_mode ?? "guided").toUpperCase()}</span>
          </div>

          <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", gap: 8 }}>
            <span style={{ fontSize: "0.72rem", color: "var(--mut)", fontWeight: 600 }}>Headphone A/B [B]</span>
            <div className="seg-group" style={{ flex: 1, display: "grid", gridTemplateColumns: "repeat(3, 1fr)" }}>
              {(
                [
                  ["enhanced", "AAD Enhanced"],
                  ["raw_mix", "Raw Room Mix"],
                  ["mute", "Mute"],
                ] as [AudioMonitorMode, string][]
              ).map(([am, label]) => (
                <button
                  key={am}
                  type="button"
                  className={`seg-btn ${audioMonitor === am ? "active" : ""}`}
                  style={{ fontSize: "0.69rem", padding: "3px 6px" }}
                  onClick={() => onAudioMonitorChange(am)}
                >
                  {label}
                </button>
              ))}
            </div>
          </div>

          <div className="seg-group" style={{ width: "100%", display: "grid", gridTemplateColumns: "repeat(5,1fr)" }}>
            {(["auto", "split", "left", "right", "raw"] as const).map((sm) => (
              <button
                key={sm}
                type="button"
                className={`seg-btn ${steerMode === sm ? "active" : ""}`}
                style={{ fontSize: "0.69rem", padding: "3px 2px" }}
                onClick={() => onSteerModeChange(sm)}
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
                onChange={(e) => onSharpnessChange(Number(e.target.value))}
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
                onChange={(e) => onGainChange(Number(e.target.value))}
              />
            </div>
          </div>

          <div className="ctrl-row">
            <button
              type="button"
              className={`btn ${swapMicLR ? "active" : ""}`}
              onClick={() => {
                const next = !swapMicLR;
                setSwapMicLR(next);
                onSendCtrl({ type: "set_audio", swap_mic_lr: next });
              }}
            >
              Mic L/R Swap: {swapMicLR ? "SWAPPED" : "NORMAL"}
            </button>
            <button
              type="button"
              className={`btn ${autoLevel ? "sage" : ""}`}
              onClick={() => {
                const next = !autoLevel;
                setAutoLevel(next);
                onSendCtrl({ type: "set_audio", auto_level: next });
              }}
            >
              Auto-Level AGC: {autoLevel ? "ON" : "OFF"}
            </button>
          </div>
        </div>

        <div className="card card-fill" style={{ overflowY: "auto" }}>
          <div className="card-title">
            <span>Sensor &amp; Latency Diagnostics</span>
            <span className="mono">{snap?.audio.audio_active ? "AUDIO ACTIVE" : "AUDIO IDLE"}</span>
          </div>

          <div className="diag-grid mono">
            <div className="diag-cell">
              <span>SEP</span>
              <b>{snap?.latency.sep_ms.toFixed(2) ?? "-"} ms</b>
            </div>
            <div className="diag-cell">
              <span>DSP</span>
              <b>{snap?.latency.dsp_ms.toFixed(2) ?? "-"} ms</b>
            </div>
            <div className="diag-cell">
              <span>NN</span>
              <b>{snap?.latency.nn_ms.toFixed(1) ?? "-"} ms</b>
            </div>
            <div className="diag-cell">
              <span>E2E</span>
              <b>{snap?.latency.e2e_ms.toFixed(0) ?? "-"} ms</b>
            </div>
            <div className="diag-cell">
              <span>pupil_mm</span>
              <b>{snap?.gaze.pupil_mm.toFixed(2) ?? "-"} mm</b>
            </div>
            <div className="diag-cell">
              <span>gaze_valid</span>
              <b style={{ color: snap?.gaze.valid ? "var(--sage)" : "var(--warn)" }}>
                {snap?.gaze.valid ? "TRUE" : "FALSE"}
              </b>
            </div>
            <div className="diag-cell">
              <span>audio_active</span>
              <b style={{ color: snap?.audio.audio_active ? "var(--sage)" : "var(--mut)" }}>
                {snap?.audio.audio_active ? "TRUE" : "FALSE"}
              </b>
            </div>
            <div className="diag-cell">
              <span>backend</span>
              <b>{snap?.aad.backend ?? "-"}</b>
            </div>
          </div>

          <div className="sub-panel mono" style={{ fontSize: "0.70rem" }}>
            <div>
              accel_mps2: [{accel[0].toFixed(2)}, {accel[1].toFixed(2)}, {accel[2].toFixed(2)}]
            </div>
            <div>
              omega_dps : [{omega[0].toFixed(1)}, {omega[1].toFixed(1)}, {omega[2].toFixed(1)}]
            </div>
            <div>
              audio_err :{" "}
              <span style={{ color: snap?.audio.audio_error ? "var(--warn)" : "var(--sage)" }}>
                {snap?.audio.audio_error ?? "none"}
              </span>
            </div>
          </div>
        </div>
      </div>
    </div>
  );
};
