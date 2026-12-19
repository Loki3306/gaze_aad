import React, { useEffect, useRef } from "react";
import { TelemetryFrame } from "../types";

export interface SignalScopesProps {
  frameRef: React.MutableRefObject<TelemetryFrame | null>;
  variant?: "compact" | "full";
  showGammatone?: boolean;
  onExpand?: () => void;
}

const MAX_PTS = 240;

function syncCanvasSize(canvas: HTMLCanvasElement): { w: number; h: number; ctx: CanvasRenderingContext2D | null } {
  const rect = canvas.getBoundingClientRect();
  const cssW = Math.max(120, Math.floor(rect.width || canvas.clientWidth || 320));
  const cssH = Math.max(60, Math.floor(rect.height || canvas.clientHeight || 120));
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const pxW = Math.floor(cssW * dpr);
  const pxH = Math.floor(cssH * dpr);
  if (canvas.width !== pxW || canvas.height !== pxH) {
    canvas.width = pxW;
    canvas.height = pxH;
  }
  const ctx = canvas.getContext("2d");
  if (ctx) {
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  }
  return { w: cssW, h: cssH, ctx };
}

function drawGammatoneCanvas(canvas: HTMLCanvasElement | null, f: TelemetryFrame | null) {
  if (!canvas) return;
  const { w, h, ctx } = syncCanvasSize(canvas);
  if (!ctx) return;
  ctx.clearRect(0, 0, w, h);

  const topPad = 18;
  const botPad = 18;
  const plotH = Math.max(24, h - topPad - botPad);

  ctx.strokeStyle = "#e8edf4";
  ctx.lineWidth = 1;
  for (let i = 0; i <= 3; i++) {
    const y = topPad + (i / 3) * plotH;
    ctx.beginPath();
    ctx.moveTo(0, y);
    ctx.lineTo(w, y);
    ctx.stroke();
  }

  const g0 = f?.audio.gammatone_8band[0] ?? new Array(8).fill(0);
  const g1 = f?.audio.gammatone_8band[1] ?? new Array(8).fill(0);
  const sidePad = 10;
  const barW = (w - sidePad * 2) / 8;
  ctx.font = "9px Consolas, monospace";
  for (let b = 0; b < 8; b++) {
    const x = sidePad + b * barW;
    const h0 = Math.min(1, Math.max(0, g0[b] ?? 0)) * plotH;
    const h1 = Math.min(1, Math.max(0, g1[b] ?? 0)) * plotH;
    ctx.fillStyle = "#2b6cb0";
    ctx.fillRect(x + barW * 0.1, h - botPad - h0, Math.max(3, barW * 0.34), h0);
    ctx.fillStyle = "#b7791f";
    ctx.fillRect(x + barW * 0.48, h - botPad - h1, Math.max(3, barW * 0.34), h1);
    ctx.fillStyle = "#64748b";
    ctx.fillText(`E${b + 1}`, x + barW * 0.28, h - 5);
  }
  ctx.fillStyle = "#2b6cb0";
  ctx.fillText("S1 (LEFT)", 8, 12);
  ctx.fillStyle = "#b7791f";
  ctx.fillText("S2 (RIGHT)", 72, 12);
}

export const GammatoneScope: React.FC<{
  frameRef: React.MutableRefObject<TelemetryFrame | null>;
  className?: string;
}> = ({ frameRef, className }) => {
  const audCanvasRef = useRef<HTMLCanvasElement | null>(null);

  useEffect(() => {
    let rafId = 0;
    const render = () => {
      rafId = requestAnimationFrame(render);
      drawGammatoneCanvas(audCanvasRef.current, frameRef.current);
    };
    render();
    return () => cancelAnimationFrame(rafId);
  }, [frameRef]);

  return (
    <canvas
      ref={audCanvasRef}
      className={className ? `scope-canvas ${className}` : "scope-canvas scope-canvas-fill"}
    />
  );
};

export const SignalScopes: React.FC<SignalScopesProps> = ({
  frameRef,
  variant = "full",
  showGammatone = true,
  onExpand,
}) => {
  const eegCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const imuCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const gazeCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const audCanvasRef = useRef<HTMLCanvasElement | null>(null);

  useEffect(() => {
    const eegBuf: number[][] = Array.from({ length: 6 }, () => new Array(MAX_PTS).fill(0));
    const imuBuf: number[][] = Array.from({ length: 4 }, () => new Array(MAX_PTS).fill(0));
    const gazeBuf: number[][] = Array.from({ length: 3 }, () => new Array(MAX_PTS).fill(0));
    let lastSeq = -1;
    let lastTrialId: string | null = null;
    let lastTrialT = -1;
    let rafId = 0;

    const clearBuffers = () => {
      for (const b of [eegBuf, imuBuf, gazeBuf]) {
        for (const row of b) row.fill(0);
      }
    };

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
      const { w, h, ctx } = syncCanvasSize(canvas);
      if (!ctx) return;
      ctx.clearRect(0, 0, w, h);

      // Vertical graticule
      ctx.strokeStyle = "#e8edf4";
      ctx.lineWidth = 1;
      for (let gx = 0; gx < w; gx += 64) {
        ctx.beginPath();
        ctx.moveTo(gx, 0);
        ctx.lineTo(gx, h);
        ctx.stroke();
      }

      const rows = series.length;
      const rowH = h / rows;
      const fontSize = rowH < 22 ? 8 : 9.5;
      ctx.font = `600 ${fontSize}px Consolas, monospace`;
      for (let r = 0; r < rows; r++) {
        const cy = (r + 0.5) * rowH;
        ctx.strokeStyle = "#e2e8f0";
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

        ctx.fillStyle = "#475569";
        ctx.fillText(labels[r], 5, r * rowH + Math.min(11, rowH * 0.72));
      }
    };

    const render = () => {
      rafId = requestAnimationFrame(render);
      const f = frameRef.current;
      if (f && f.seq !== lastSeq) {
        lastSeq = f.seq;
        const curTid = f.replay?.trial_id ?? null;
        const curT = f.replay?.t_trial_sec ?? f.t_sec;
        if (curTid !== lastTrialId || (f.mode === "replay" && curT + 0.5 < lastTrialT)) {
          clearBuffers();
          lastTrialId = curTid;
          lastTrialT = curT;
        }

        const isPaused =
          f.phase === "PAUSED" ||
          f.phase === "LOADING" ||
          (f.mode === "replay" && (!f.replay?.playing || curT === lastTrialT));

        if (!isPaused) {
          lastTrialT = curT;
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
            (f.head.euler_deg[0] ?? 0) * 0.25,
          ]);
          pushSample(gazeBuf, [f.gaze.az_deg, f.gaze.el_deg, f.gaze.world_az_deg]);
        }
      }

      drawTraces(
        eegCanvasRef.current,
        eegBuf,
        ["FC5", "T7", "CP5", "FC6", "T8", "CP6"],
        ["#5b8fb9", "#5b8fb9", "#5b8fb9", "#b88b58", "#b88b58", "#b88b58"],
        2.5
      );
      drawTraces(
        imuCanvasRef.current,
        imuBuf,
        ["ω_YAW", "ω_PITCH", "ω_ROLL", "YAW/4"],
        ["#8d84b8", "#5b8fb9", "#4d9478", "#b88b58"],
        25.0
      );
      drawTraces(
        gazeCanvasRef.current,
        gazeBuf,
        ["EYE_AZ", "EYE_EL", "WORLD_AZ"],
        ["#4d9478", "#5b8fb9", "#b88b58"],
        75.0
      );
      if (showGammatone) {
        drawGammatoneCanvas(audCanvasRef.current, f);
      }
    };
    render();
    return () => cancelAnimationFrame(rafId);
  }, [frameRef, showGammatone]);

  const isCompact = variant === "compact";
  const expandBtn = onExpand ? (
    <button
      type="button"
      className="seg-btn"
      style={{ fontSize: "0.62rem", padding: "1px 6px", border: "1px solid var(--bd)", background: "var(--panel-alt)" }}
      onClick={onExpand}
    >
      Expand ↗
    </button>
  ) : null;

  return (
    <div className={isCompact ? "scopes-stack-compact" : "scopes-grid-fill"}>
      <div className="card card-fill">
        <div className="card-title">
          <span>6-Channel Ear-EEG</span>
          <div style={{ display: "flex", alignItems: "center", gap: 6 }}>
            <span className="mono">{isCompact ? "64 Hz" : "64 Hz · FC5/T7/CP5 | FC6/T8/CP6"}</span>
            {expandBtn}
          </div>
        </div>
        <canvas ref={eegCanvasRef} className="scope-canvas scope-canvas-fill" />
      </div>
      <div className="card card-fill">
        <div className="card-title">
          <span>6-Axis Head IMU &amp; Orientation</span>
          <span className="mono">VQF6D · 64 Hz</span>
        </div>
        <canvas ref={imuCanvasRef} className="scope-canvas scope-canvas-fill" />
      </div>
      <div className="card card-fill">
        <div className="card-title">
          <span>Ocular Gaze &amp; World Azimuth</span>
          <span className="mono">Head + Eye</span>
        </div>
        <canvas ref={gazeCanvasRef} className="scope-canvas scope-canvas-fill" />
      </div>
      {showGammatone && (
        <div className="card card-fill">
          <div className="card-title">
            <span>Cochlear Gammatone Envelopes</span>
            <span className="mono">8-Band ERB · 50–5000 Hz</span>
          </div>
          <canvas ref={audCanvasRef} className="scope-canvas scope-canvas-fill" />
        </div>
      )}
    </div>
  );
};
