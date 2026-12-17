import React, { useEffect, useRef } from "react";
import { TelemetryFrame } from "../types";

interface SignalScopesProps {
  frameRef: React.MutableRefObject<TelemetryFrame | null>;
}

const MAX_PTS = 240;

export const SignalScopes: React.FC<SignalScopesProps> = ({ frameRef }) => {
  const eegCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const imuCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const gazeCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const audCanvasRef = useRef<HTMLCanvasElement | null>(null);

  useEffect(() => {
    const eegBuf: number[][] = Array.from({ length: 6 }, () => new Array(MAX_PTS).fill(0));
    const imuBuf: number[][] = Array.from({ length: 4 }, () => new Array(MAX_PTS).fill(0));
    const gazeBuf: number[][] = Array.from({ length: 3 }, () => new Array(MAX_PTS).fill(0));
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

      // Vertical graticule
      ctx.strokeStyle = "#141820";
      ctx.lineWidth = 1;
      for (let gx = 0; gx < w; gx += 64) {
        ctx.beginPath();
        ctx.moveTo(gx, 0);
        ctx.lineTo(gx, h);
        ctx.stroke();
      }

      const rows = series.length;
      const rowH = h / rows;
      for (let r = 0; r < rows; r++) {
        const cy = (r + 0.5) * rowH;
        ctx.strokeStyle = "#181d26";
        ctx.lineWidth = 1;
        ctx.beginPath();
        ctx.moveTo(0, cy);
        ctx.lineTo(w, cy);
        ctx.stroke();

        ctx.strokeStyle = colors[r % colors.length];
        ctx.lineWidth = 1.25;
        ctx.beginPath();
        const arr = series[r];
        for (let i = 0; i < arr.length; i++) {
          const x = (i / (arr.length - 1)) * w;
          const y = cy - Math.max(-0.44, Math.min(0.44, arr[i] / scale)) * rowH;
          if (i === 0) ctx.moveTo(x, y);
          else ctx.lineTo(x, y);
        }
        ctx.stroke();

        ctx.fillStyle = "#8a94a6";
        ctx.font = "10px Consolas, monospace";
        ctx.fillText(labels[r], 6, r * rowH + 12);
      }
    };

    const drawGammatone = (canvas: HTMLCanvasElement | null, f: TelemetryFrame | null) => {
      if (!canvas) return;
      const ctx = canvas.getContext("2d");
      if (!ctx) return;
      const w = canvas.width;
      const h = canvas.height;
      ctx.clearRect(0, 0, w, h);

      ctx.strokeStyle = "#141820";
      ctx.lineWidth = 1;
      for (let y = 30; y < h - 20; y += 30) {
        ctx.beginPath();
        ctx.moveTo(0, y);
        ctx.lineTo(w, y);
        ctx.stroke();
      }

      const g0 = f?.audio.gammatone_8band[0] ?? new Array(8).fill(0);
      const g1 = f?.audio.gammatone_8band[1] ?? new Array(8).fill(0);
      const barW = (w - 40) / 8;
      for (let b = 0; b < 8; b++) {
        const x = 20 + b * barW;
        const h0 = Math.min(1, g0[b] ?? 0) * (h - 36);
        const h1 = Math.min(1, g1[b] ?? 0) * (h - 36);
        ctx.fillStyle = "#5b8fb9";
        ctx.fillRect(x + 4, h - 20 - h0, barW * 0.36, h0);
        ctx.fillStyle = "#b88b58";
        ctx.fillRect(x + barW * 0.44, h - 20 - h1, barW * 0.36, h1);
        ctx.fillStyle = "#7b8494";
        ctx.font = "10px Consolas, monospace";
        ctx.fillText(`ERB${b + 1}`, x + barW * 0.16, h - 6);
      }
      ctx.fillStyle = "#5b8fb9";
      ctx.font = "10px Consolas, monospace";
      ctx.fillText("CH-A (LEFT)", 10, 13);
      ctx.fillStyle = "#b88b58";
      ctx.fillText("CH-B (RIGHT)", 96, 13);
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
        ["#5b8fb9", "#5b8fb9", "#5b8fb9", "#b88b58", "#b88b58", "#b88b58"],
        1.8
      );
      drawTraces(
        imuCanvasRef.current,
        imuBuf,
        ["ω_YAW", "ω_PITCH", "ω_ROLL", "YAW_DEG"],
        ["#8d84b8", "#5b8fb9", "#4d9478", "#b88b58"],
        90.0
      );
      drawTraces(
        gazeCanvasRef.current,
        gazeBuf,
        ["EYE_AZ", "EYE_EL", "WORLD_AZ"],
        ["#4d9478", "#5b8fb9", "#b88b58"],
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
          <span>6-Channel Ear-EEG</span>
          <span className="mono">64 Hz · FC5/T7/CP5 | FC6/T8/CP6</span>
        </div>
        <canvas ref={eegCanvasRef} width={640} height={165} className="scope-canvas" />
      </div>
      <div className="card">
        <div className="card-title">
          <span>6-Axis Head IMU &amp; Orientation</span>
          <span className="mono">VQF6D · 64 Hz</span>
        </div>
        <canvas ref={imuCanvasRef} width={640} height={165} className="scope-canvas" />
      </div>
      <div className="card">
        <div className="card-title">
          <span>Ocular Gaze &amp; World Azimuth</span>
          <span className="mono">Head + Eye Vector</span>
        </div>
        <canvas ref={gazeCanvasRef} width={640} height={165} className="scope-canvas" />
      </div>
      <div className="card">
        <div className="card-title">
          <span>Cochlear Gammatone Envelopes</span>
          <span className="mono">8-Band ERB · 50–5000 Hz</span>
        </div>
        <canvas ref={audCanvasRef} width={640} height={165} className="scope-canvas" />
      </div>
    </div>
  );
};
