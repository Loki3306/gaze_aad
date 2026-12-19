import React, { useEffect, useRef } from "react";
import { TelemetryFrame } from "../types";

interface PolarRadarProps {
  frameRef: React.MutableRefObject<TelemetryFrame | null>;
}

export const PolarRadar: React.FC<PolarRadarProps> = ({ frameRef }) => {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);

  useEffect(() => {
    let rafId = 0;
    const azToXY = (azDeg: number, r: number, cx: number, cy: number): [number, number] => {
      const rad = (azDeg * Math.PI) / 180.0;
      return [cx + r * Math.sin(rad), cy - r * Math.cos(rad)];
    };

    const draw = () => {
      rafId = requestAnimationFrame(draw);
      const canvas = canvasRef.current;
      if (!canvas) return;
      const ctx = canvas.getContext("2d");
      if (!ctx) return;

      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      const cssW = canvas.clientWidth || 300;
      const cssH = canvas.clientHeight || 220;
      if (canvas.width !== Math.round(cssW * dpr) || canvas.height !== Math.round(cssH * dpr)) {
        canvas.width = Math.round(cssW * dpr);
        canvas.height = Math.round(cssH * dpr);
      }
      ctx.save();
      ctx.scale(dpr, dpr);
      ctx.clearRect(0, 0, cssW, cssH);

      const cx = cssW * 0.5;
      const cy = cssH * 0.86;
      const maxR = Math.min(cssW * 0.39, cssH * 0.64);
      const f = frameRef.current;

      // Range semicircles
      ctx.strokeStyle = "#cbd5e1";
      ctx.lineWidth = 1;
      for (const frac of [0.35, 0.68, 1.0]) {
        ctx.beginPath();
        ctx.arc(cx, cy, maxR * frac, -Math.PI, 0, false);
        ctx.stroke();
      }

      // Degree spokes (-90..+90)
      ctx.font = "600 10px Consolas, monospace";
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      for (const deg of [-90, -60, -30, 0, 30, 60, 90]) {
        const [tx, ty] = azToXY(deg, maxR, cx, cy);
        ctx.strokeStyle = deg === 0 ? "#94a3b8" : "#e2e8f0";
        ctx.beginPath();
        ctx.moveTo(cx, cy);
        ctx.lineTo(tx, ty);
        ctx.stroke();
        const [lx, ly] = azToXY(deg, maxR + 13, cx, cy);
        ctx.fillStyle = "#64748b";
        ctx.fillText(`${deg > 0 ? "+" : ""}${deg}°`, lx, ly);
      }

      const yaw = f?.head.euler_deg[0] ?? 0;
      const worldGaze = f?.gaze.world_az_deg ?? yaw;
      const gazeValid = f?.gaze.valid ?? true;

      // Head Yaw Cone (+/-14 deg FOV)
      const yawCanvas = (yaw - 90) * (Math.PI / 180.0);
      const coneHalf = (14 * Math.PI) / 180.0;
      ctx.fillStyle = "rgba(100, 116, 139, 0.14)";
      ctx.beginPath();
      ctx.moveTo(cx, cy);
      ctx.arc(cx, cy, maxR * 0.92, yawCanvas - coneHalf, yawCanvas + coneHalf);
      ctx.closePath();
      ctx.fill();

      // Head centerline
      const [hx, hy] = azToXY(yaw, maxR * 0.92, cx, cy);
      ctx.strokeStyle = "#64748b";
      ctx.lineWidth = 1.6;
      ctx.setLineDash([4, 3]);
      ctx.beginPath();
      ctx.moveTo(cx, cy);
      ctx.lineTo(hx, hy);
      ctx.stroke();
      ctx.setLineDash([]);

      // World Gaze Needle
      if (gazeValid) {
        const [gx, gy] = azToXY(worldGaze, maxR * 0.96, cx, cy);
        ctx.strokeStyle = "#0891b2";
        ctx.lineWidth = 2.4;
        ctx.beginPath();
        ctx.moveTo(cx, cy);
        ctx.lineTo(gx, gy);
        ctx.stroke();
        ctx.fillStyle = "#0891b2";
        ctx.beginPath();
        ctx.arc(gx, gy, 3.5, 0, Math.PI * 2);
        ctx.fill();
      }

      // Listener origin
      ctx.fillStyle = "#1e293b";
      ctx.beginPath();
      ctx.arc(cx, cy, 5, 0, Math.PI * 2);
      ctx.fill();

      // Speakers S1 & S2
      const azs = f?.audio.est_az_deg ?? [-45, 45];
      const probs = f?.aad.probs ?? [0.5, 0.5];
      const gains = f?.aad.gains_db ?? [0.0, 0.0];
      const activeSpk = f?.aad.active_spk ?? 0;
      const margin = f?.aad.margin ?? 0.0;
      const vads = f?.audio.spk_vad ?? [true, true];
      const swState = f?.aad.switch_state ?? (margin > 0.08 ? "LOCKED" : "WARMING");
      const palette = ["#2b6cb0", "#b7791f"];

      for (let k = 0; k < Math.min(2, azs.length); k++) {
        const az = azs[k];
        const p = probs[k] ?? 0.5;
        const gDb = gains[k] ?? 0.0;
        const speaking = vads[k] ?? true;
        const isLocked = k === activeSpk && margin > 0.06;
        const [sx, sy] = azToXY(az, maxR * 0.76, cx, cy);

        // Pulsing VAD speech halo
        if (speaking && f?.phase !== "PAUSED") {
          const pulse = 13 + 3.0 * Math.sin(performance.now() * 0.008 + k);
          ctx.strokeStyle = k === 0 ? "rgba(43, 108, 176, 0.45)" : "rgba(183, 121, 31, 0.45)";
          ctx.lineWidth = 2.0;
          ctx.beginPath();
          ctx.arc(sx, sy, pulse, 0, Math.PI * 2);
          ctx.stroke();
        }

        // Confidence lock ring
        if (isLocked) {
          ctx.strokeStyle = swState === "FROZEN_SILENCE" ? "#64748b" : "#2f855a";
          ctx.lineWidth = 2.5;
          ctx.beginPath();
          ctx.arc(sx, sy, 16.5, -Math.PI * 0.5, -Math.PI * 0.5 + Math.PI * 2 * p);
          ctx.stroke();
        }

        // Speaker marker circle
        ctx.fillStyle = palette[k];
        ctx.globalAlpha = speaking ? 1.0 : 0.45;
        ctx.beginPath();
        ctx.arc(sx, sy, 9.0, 0, Math.PI * 2);
        ctx.fill();
        ctx.globalAlpha = 1.0;

        ctx.fillStyle = "#ffffff";
        ctx.font = "700 9px Consolas, monospace";
        ctx.fillText(`S${k + 1}`, sx, sy + 0.5);

        // Clear radial pill label outside marker ring (never overlaps circle)
        const [rawLx, rawLy] = azToXY(az, maxR * 0.76 + 26, cx, cy);
        const lx = Math.max(46, Math.min(cssW - 46, rawLx));
        const ly = Math.max(22, Math.min(cssH - 12, rawLy - (k === 1 && Math.abs(azs[0] - azs[1]) < 25 ? 12 : 0)));
        const tag = `${(p * 100).toFixed(0)}% ${gDb >= 0 ? "+" : ""}${gDb.toFixed(1)}dB`;
        ctx.fillStyle = "rgba(255, 255, 255, 0.88)";
        ctx.fillRect(lx - 40, ly - 7, 80, 14);
        ctx.fillStyle = "#1e293b";
        ctx.font = "600 9px Consolas, monospace";
        ctx.fillText(tag, lx, ly + 0.5);
      }

      // Corner legend pill
      ctx.textAlign = "left";
      ctx.fillStyle = "#475569";
      ctx.font = "600 9.5px Consolas, monospace";
      ctx.fillText(`GAZE ${worldGaze >= 0 ? "+" : ""}${worldGaze.toFixed(0)}°`, 8, 12);
      ctx.textAlign = "right";
      ctx.fillStyle =
        swState === "SWITCHING"
          ? "#c53030"
          : swState === "FROZEN_SILENCE"
          ? "#64748b"
          : swState === "LOCKED"
          ? "#2f855a"
          : "#b7791f";
      ctx.fillText(swState.replace("_", " "), cssW - 8, 12);

      ctx.restore();
    };

    draw();
    return () => cancelAnimationFrame(rafId);
  }, [frameRef]);

  return (
    <div style={{ position: "relative", width: "100%", height: "100%", minHeight: 0, overflow: "hidden", borderRadius: 4 }}>
      <canvas
        ref={canvasRef}
        style={{
          position: "absolute",
          inset: 0,
          width: "100%",
          height: "100%",
          display: "block",
          background: "var(--panel-alt)",
          borderRadius: 4,
        }}
      />
    </div>
  );
};
