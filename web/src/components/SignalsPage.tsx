import React, { useEffect, useRef } from "react";
import { TelemetryFrame } from "../types";
import { SignalScopes } from "./SignalScopes";

interface SignalsPageProps {
  frameRef: React.MutableRefObject<TelemetryFrame | null>;
}

const TIMELINE_PTS = 240;

function syncSize(canvas: HTMLCanvasElement): { w: number; h: number; ctx: CanvasRenderingContext2D | null } {
  const rect = canvas.getBoundingClientRect();
  const cssW = Math.max(160, Math.floor(rect.width || canvas.clientWidth || 640));
  const cssH = Math.max(80, Math.floor(rect.height || canvas.clientHeight || 140));
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const pxW = Math.floor(cssW * dpr);
  const pxH = Math.floor(cssH * dpr);
  if (canvas.width !== pxW || canvas.height !== pxH) {
    canvas.width = pxW;
    canvas.height = pxH;
  }
  const ctx = canvas.getContext("2d");
  if (ctx) ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  return { w: cssW, h: cssH, ctx };
}

export const SignalsPage: React.FC<SignalsPageProps> = ({ frameRef }) => {
  const timelineRef = useRef<HTMLCanvasElement | null>(null);

  useEffect(() => {
    const p0Buf = new Array<number>(TIMELINE_PTS).fill(0.5);
    const p1Buf = new Array<number>(TIMELINE_PTS).fill(0.5);
    const cpBuf = new Array<number>(TIMELINE_PTS).fill(0);
    const agBuf = new Array<number>(TIMELINE_PTS).fill(0.5);
    const amBuf = new Array<number>(TIMELINE_PTS).fill(0.5);
    const v0Buf = new Array<number>(TIMELINE_PTS).fill(0);
    const v1Buf = new Array<number>(TIMELINE_PTS).fill(0);
    let lastSeq = -1;
    let lastTrialId: string | null = null;
    let lastTrialT = -1;
    let rafId = 0;

    const resetBufs = () => {
      p0Buf.fill(0.5);
      p1Buf.fill(0.5);
      cpBuf.fill(0);
      agBuf.fill(0.5);
      amBuf.fill(0.5);
      v0Buf.fill(0);
      v1Buf.fill(0);
    };

    const push = (arr: number[], v: number) => {
      arr.shift();
      arr.push(v);
    };

    const render = () => {
      rafId = requestAnimationFrame(render);
      const f = frameRef.current;
      if (f && f.seq !== lastSeq) {
        lastSeq = f.seq;
        const curTid = f.replay?.trial_id ?? null;
        const curT = f.replay?.t_trial_sec ?? f.t_sec;
        if (curTid !== lastTrialId || (f.mode === "replay" && curT + 0.5 < lastTrialT)) {
          resetBufs();
          lastTrialId = curTid;
          lastTrialT = curT;
        }
        const isPaused =
          f.phase === "PAUSED" ||
          f.phase === "LOADING" ||
          (f.mode === "replay" && (!f.replay?.playing || curT === lastTrialT));

        if (!isPaused) {
          lastTrialT = curT;
          push(p0Buf, f.aad.probs[0] ?? 0.5);
          push(p1Buf, f.aad.probs[1] ?? 0.5);
          push(cpBuf, f.aad.changepoint_prob ?? 0);
          push(agBuf, Math.max(0, Math.min(1, f.aad.alpha_gaze ?? 0)));
          push(amBuf, Math.max(0, Math.min(1, f.aad.alpha_imu ?? 0)));
          push(v0Buf, f.audio.spk_vad?.[0] ? 1 : 0);
          push(v1Buf, f.audio.spk_vad?.[1] ? 1 : 0);
        }
      }

      const canvas = timelineRef.current;
      if (!canvas) return;
      const { w, h, ctx } = syncSize(canvas);
      if (!ctx) return;
      ctx.clearRect(0, 0, w, h);

      const vadH = 14;
      const padTop = 18;
      const padBot = vadH + 6;
      const plotH = Math.max(24, h - padTop - padBot);

      // Horizontal reference lines (0, 0.5, 1.0)
      ctx.strokeStyle = "#e2e8f0";
      ctx.lineWidth = 1;
      for (const lv of [0, 0.5, 1]) {
        const y = padTop + (1 - lv) * plotH;
        ctx.beginPath();
        ctx.moveTo(0, y);
        ctx.lineTo(w, y);
        ctx.stroke();
      }

      // Vertical graticule
      ctx.strokeStyle = "#edf2f7";
      for (let gx = 0; gx < w; gx += 64) {
        ctx.beginPath();
        ctx.moveTo(gx, padTop);
        ctx.lineTo(gx, padTop + plotH);
        ctx.stroke();
      }

      const drawLine = (arr: number[], color: string, lw = 1.6, dash: number[] = []) => {
        ctx.save();
        ctx.strokeStyle = color;
        ctx.lineWidth = lw;
        ctx.setLineDash(dash);
        ctx.beginPath();
        for (let i = 0; i < arr.length; i++) {
          const x = (i / (arr.length - 1)) * w;
          const y = padTop + (1 - Math.max(0, Math.min(1, arr[i]))) * plotH;
          if (i === 0) ctx.moveTo(x, y);
          else ctx.lineTo(x, y);
        }
        ctx.stroke();
        ctx.restore();
      };

      // Filled changepoint spike bars
      const barW = w / TIMELINE_PTS;
      ctx.fillStyle = "rgba(197, 48, 48, 0.16)";
      for (let i = 0; i < cpBuf.length; i++) {
        if (cpBuf[i] > 0.02) {
          const bh = Math.min(1, cpBuf[i]) * plotH;
          ctx.fillRect(i * barW, padTop + plotH - bh, Math.max(1.5, barW), bh);
        }
      }

      drawLine(p0Buf, "#2b6cb0", 1.8);
      drawLine(p1Buf, "#b7791f", 1.8);
      drawLine(cpBuf, "#c53030", 1.25);
      drawLine(agBuf, "#2f855a", 1.2, [4, 3]);
      drawLine(amBuf, "#6b46c1", 1.2, [2, 3]);

      // Bottom VAD strip
      const vadY = h - vadH;
      for (let i = 0; i < TIMELINE_PTS; i++) {
        const x = i * barW;
        if (v0Buf[i] > 0.5) {
          ctx.fillStyle = "rgba(43, 108, 176, 0.55)";
          ctx.fillRect(x, vadY, Math.max(1.5, barW + 0.5), 5);
        }
        if (v1Buf[i] > 0.5) {
          ctx.fillStyle = "rgba(183, 121, 31, 0.55)";
          ctx.fillRect(x, vadY + 7, Math.max(1.5, barW + 0.5), 5);
        }
      }

      // Legend header
      ctx.font = "600 9.5px Consolas, monospace";
      const items: [string, string][] = [
        ["P(S1)", "#2b6cb0"],
        ["P(S2)", "#b7791f"],
        ["cp_prob", "#c53030"],
        ["α_gaze", "#2f855a"],
        ["α_imu", "#6b46c1"],
        ["VAD(S1/S2)", "#475569"],
      ];
      let lx = 8;
      for (const [label, col] of items) {
        ctx.fillStyle = col;
        ctx.fillText(label, lx, 12);
        lx += label.length * 6.4 + 16;
      }

      ctx.fillStyle = "#64748b";
      ctx.font = "9px Consolas, monospace";
      ctx.fillText("1.0", w - 22, padTop + 9);
      ctx.fillText("0.5", w - 22, padTop + plotH * 0.5 + 3);
      ctx.fillText("0.0", w - 22, padTop + plotH - 2);
    };
    render();
    return () => cancelAnimationFrame(rafId);
  }, [frameRef]);

  return (
    <div className="signals-page-grid">
      <div className="min-h-0" style={{ display: "flex", flexDirection: "column" }}>
        <SignalScopes frameRef={frameRef} variant="full" showGammatone={true} />
      </div>
      <div className="card card-fill">
        <div className="card-title">
          <span>Fusion, Gates &amp; Switch Probability Timeline</span>
          <span className="mono">Rolling Window · P(S1/S2) · cp_prob · α_gaze · α_imu · VAD</span>
        </div>
        <canvas ref={timelineRef} className="scope-canvas scope-canvas-fill" />
      </div>
    </div>
  );
};
