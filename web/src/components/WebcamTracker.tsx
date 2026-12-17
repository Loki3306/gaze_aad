import React, { useEffect, useRef, useState } from "react";
import { FaceLandmarker, FilesetResolver } from "@mediapipe/tasks-vision";

interface WebcamTrackerProps {
  onPose: (eulerDeg: [number, number, number], gazeAzEl: [number, number], valid: boolean) => void;
}

export const WebcamTracker: React.FC<WebcamTrackerProps> = ({ onPose }) => {
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const [active, setActive] = useState(false);
  const [status, setStatus] = useState("Webcam Off (use sliders or enable)");
  const onPoseRef = useRef(onPose);
  onPoseRef.current = onPose;

  useEffect(() => {
    if (!active) return;
    let cancelled = false;
    let stream: MediaStream | null = null;
    let landmarker: FaceLandmarker | null = null;
    let rafId = 0;

    (async () => {
      try {
        setStatus("Loading MediaPipe FaceLandmarker...");
        const vision = await FilesetResolver.forVisionTasks(
          "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.18/wasm"
        );
        landmarker = await FaceLandmarker.createFromOptions(vision, {
          baseOptions: {
            modelAssetPath:
              "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task",
            delegate: "GPU",
          },
          runningMode: "VIDEO",
          numFaces: 1,
          outputFacialTransformationMatrixes: true,
        });
        if (cancelled) return;

        stream = await navigator.mediaDevices.getUserMedia({
          video: { width: 320, height: 240, facingMode: "user" },
          audio: false,
        });
        if (cancelled || !videoRef.current) return;
        videoRef.current.srcObject = stream;
        await videoRef.current.play();
        setStatus("Tracking Head + Eyes Live");

        let lastTs = -1;
        const loop = () => {
          if (cancelled) return;
          rafId = requestAnimationFrame(loop);
          const v = videoRef.current;
          if (!v || v.readyState < 2 || !landmarker) return;
          const now = performance.now();
          if (now === lastTs) return;
          lastTs = now;

          const res = landmarker.detectForVideo(v, now);
          const mat = res.facialTransformationMatrixes?.[0]?.data;
          const lms = res.faceLandmarks?.[0];
          if (mat && lms && lms.length >= 474) {
            // 4x4 column-major matrix -> extract yaw, pitch, roll in degrees
            const r00 = mat[0], r01 = mat[4], r02 = mat[8];
            const r12 = mat[9], r22 = mat[10];
            const pitch = -Math.asin(Math.max(-1, Math.min(1, r12))) * (180 / Math.PI);
            const yaw = Math.atan2(r02, r22) * (180 / Math.PI);
            const roll = Math.atan2(r01, r00) * (180 / Math.PI);

            // Iris horizontal/vertical offset relative to left eye corners (33, 133) & iris center (468)
            const cOut = lms[33], cIn = lms[133], iris = lms[468];
            const eyeW = Math.max(1e-4, Math.abs(cIn.x - cOut.x));
            const relX = (iris.x - 0.5 * (cOut.x + cIn.x)) / eyeW;
            const gazeAz = Math.max(-40, Math.min(40, -relX * 85));

            // Simple blink check using eyelid gap (159 vs 145)
            const lidGap = Math.abs(lms[159].y - lms[145].y) / eyeW;
            const valid = lidGap > 0.08;
            onPoseRef.current([yaw, pitch, roll], [gazeAz, 0], valid);
          }
        };
        loop();
      } catch (err) {
        setStatus(`Webcam error: ${String(err).slice(0, 60)}`);
        setActive(false);
      }
    })();

    return () => {
      cancelled = true;
      cancelAnimationFrame(rafId);
      if (stream) stream.getTracks().forEach((t) => t.stop());
      if (landmarker) landmarker.close();
    };
  }, [active]);

  return (
    <div style={{ display: "flex", alignItems: "center", gap: 10, background: "#0b111c", padding: 8, borderRadius: 8, border: "1px solid var(--bd)" }}>
      <video
        ref={videoRef}
        muted
        playsInline
        style={{
          width: 88,
          height: 66,
          borderRadius: 6,
          background: "#020617",
          objectFit: "cover",
          transform: "scaleX(-1)",
          display: active ? "block" : "none",
        }}
      />
      <div style={{ flex: 1 }}>
        <div style={{ fontSize: "0.78rem", fontWeight: 700 }}>Webcam Head &amp; Eye Tracker</div>
        <div style={{ fontSize: "0.72rem", color: "var(--mut)", marginBottom: 4 }}>{status}</div>
        <button className={`btn ${active ? "good" : ""}`} onClick={() => setActive((v) => !v)}>
          {active ? "Stop Webcam" : "Enable Webcam Tracking"}
        </button>
      </div>
    </div>
  );
};
