import React, { useEffect, useRef } from "react";
import { TelemetryFrame } from "../types";

interface SignalScopesProps {
  frameRef: React.MutableRefObject<TelemetryFrame | null>;
}

const MAX_PTS = 240; // ~4s @ 60Hz

export const SignalScopes: React.FC<SignalScopesProps> = ({ frameRef }) => {
  const eegCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const imuCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const gazeCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const audCanvasRef = useRef<HTMLCanvasElement | null>(null);

  useEffect(() => {
    const eegBuf: number[][] = Array.from({ length: 6 }, () => new Array(MAX_PTS).fill(0));
    const imuBuf: number[][] = Array.from({ length: 4 }, () => new Array(MAX_PTS).fill(0)); // gx, gy, gz, yaw
    const gazeBuf: number[][] = Array.from({ length: 3 }, () => new Array(MAX_PTS).fill(0)); // az, el, world_az
    let lastSeq = -1;
    let rafId = 0;

    const pushSample = (buf: number[][], vals: number[]) => {
      for (let i = 0; i < buf.length; i++) {
        buf[i].shift();
        buf[i].push(vals[i] ?? 0);
      }
    };

    const drawTraces = (
      canvas: HTMLCanvasElement | null,
      series: number[][],
      labels: string[],
      colors: string[],
      scale: number
    ) => {
      if (!canvas) return;
      const ctx = canvas.getContext("2d");
      if (!ctx) return;
      const w = canvas.width;
      const h = canvas.height;
      ctx.clearRect(0, 0, w, h);

      // Grid lines
      ctx.strokeStyle = "#162133";
      ctx.lineWidth = 1;
      const rows = series.length;
      const rowH = h / rows;
      for (let r = 0; r < rows; r++) {
        const cy = (r + 0.5) * rowH;
        ctx.beginPath();
        ctx.moveTo(0, cy);
        ctx.lineTo(w, cy);
        ctx.stroke();

        // Trace
        ctx.strokeStyle = colors[r % colors.length];
        ctx.lineWidth = 1.4;
        ctx.beginPath();
        const arr = series[r];
        for (let i = 0; i < arr.length; i++) {
          const x = (i / (arr.length - 1)) * w;
          const y = cy - Math.max(-0.44, Math.min(0.44, arr[i] / scale)) * rowH;
          if (i === 0) ctx.moveTo(x, y);
          else ctx.lineTo(x, y);
        }
        ctx.stroke();

        // Label
        ctx.fillStyle = colors[r % colors.length];
        ctx.font = "10px Consolas, monospace";
        ctx.fillText(labels[r], 6, r * rowH + 12);
        ctx.strokeStyle = "#162133";
      }
    };

    const drawGammatone = (canvas: HTMLCanvasElement | null, f: TelemetryFrame | null) => {
      if (!canvas) return;
      const ctx = canvas.getContext("2d");
      if (!ctx) return;
      const w = canvas.width;
      const h = canvas.height;
      ctx.clearRect(0, 0, w, h);

      const g0 = f?.audio.gammatone_8band[0] ?? new Array(8).fill(0);
      const g1 = f?.audio.gammatone_8band[1] ?? new Array(8).fill(0);
      const barW = (w - 36) / 8;
      for (let b = 0; b < 8; b++) {
        const x = 18 + b * barW;
        const h0 = Math.min(1, g0[b] ?? 0) * (h - 32);
        const h1 = Math.min(1, g1[b] ?? 0) * (h - 32);
        ctx.fillStyle = "#38bdf8";
        ctx.fillRect(x + 2, h - 18 - h0, barW * 0.4, h0);
        ctx.fillStyle = "#f59e0b";
        ctx.fillRect(x + barW * 0.46, h - 18 - h1, barW * 0.4, h1);
        ctx.fillStyle = "#8b9bb4";
        ctx.font = "10px Consolas, monospace";
        ctx.fillText(`B${b + 1}`, x + barW * 0.25, h - 5);
      }
      ctx.fillStyle = "#38bdf8";
      ctx.font = "10px Consolas, monospace";
      ctx.fillText("Spk 1 (Phone/L)", 8, 12);
      ctx.fillStyle = "#f59e0b";
      ctx.fillText("Spk 2 (Tab/R)", 125, 12);
    };

    const render = () => {
      rafId = requestAnimationFrame(render);
      const f = frameRef.current;
      if (f && f.seq !== lastSeq) {
        lastSeq = f.seq;
        const nS = f.eeg.samples_64hz[0]?.length ?? 0;
        for (let s = 0; s < nS; s++) {
          pushSample(
            eegBuf,
            f.eeg.samples_64hz.map((ch) => ch[s] ?? 0)
          );
        }
        pushSample(imuBuf, [
          f.head.omega_dps[0] ?? 0,
          f.head.omega_dps[1] ?? 0,
          f.head.omega_dps[2] ?? 0,
          f.head.euler_deg[0] ?? 0,
        ]);
        pushSample(gazeBuf, [f.gaze.az_deg, f.gaze.el_deg, f.gaze.world_az_deg]);
      }

      drawTraces(
        eegCanvasRef.current,
        eegBuf,
        ["FC5", "T7", "CP5", "FC6", "T8", "CP6"],
        ["#38bdf8", "#38bdf8", "#38bdf8", "#f59e0b", "#f59e0b", "#f59e0b"],
        1.8
      );
      drawTraces(
        imuCanvasRef.current,
        imuBuf,
        ["ω_yaw(°/s)", "ω_pitch", "ω_roll", "Head Yaw(°)"],
        ["#a78bfa", "#38bdf8", "#34d399", "#f472b6"],
        90.0
      );
      drawTraces(
        gazeCanvasRef.current,
        gazeBuf,
        ["Eye Az(°)", "Eye El(°)", "World Gaze(°)"],
        ["#34d399", "#38bdf8", "#f59e0b"],
        75.0
      );
      drawGammatone(audCanvasRef.current, f);
    };
    render();
    return () => cancelAnimationFrame(rafId);
  }, [frameRef]);

  return (
    <div className="scopes-grid">
      <div className="card">
        <div className="card-title">
          <span>6-Channel Ear-EEG (64 Hz Causal)</span>
          <span style={{ color: "var(--cyan)" }}>FC5/T7/CP5 | FC6/T8/CP6</span>
        </div>
        <canvas ref={eegCanvasRef} width={640} height={165} className="scope-canvas" />
      </div>
      <div className="card">
        <div className="card-title">
          <span>6-Axis Head IMU &amp; World Yaw</span>
          <span style={{ color: "var(--purple)" }}>VQF6D @ 64 Hz</span>
        </div>
        <canvas ref={imuCanvasRef} width={640} height={165} className="scope-canvas" />
      </div>
      <div className="card">
        <div className="card-title">
          <span>3D Eye Gaze &amp; World Azimuth</span>
          <span style={{ color: "var(--green)" }}>Tobii / Webcam Iris</span>
        </div>
        <canvas ref={gazeCanvasRef} width={640} height={165} className="scope-canvas" />
      </div>
      <div className="card">
        <div className="card-title">
          <span>8-Band Gammatone Envelopes</span>
          <span style={{ color: "var(--amber)" }}>50–5000 Hz ERB</span>
        </div>
        <canvas ref={audCanvasRef} width={640} height={165} className="scope-canvas" />
      </div>
    </div>
  );
};
