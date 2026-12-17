import React, { useEffect, useRef, useState } from "react";
import * as THREE from "three";
import { TelemetryFrame } from "../types";

interface Scene3DProps {
  frameRef: React.MutableRefObject<TelemetryFrame | null>;
}

/**
 * Builds an anatomical KEMAR-style mannequin bust + articulated head, jaw,
 * nose bridge, brow ridge, pinnae (ears), ear-EEG sensors, and articulated
 * eyes with eyelids and a subtle laser gaze frustum.
 */
function buildAnatomicalMannequin() {
  const root = new THREE.Group();

  const clayMat = new THREE.MeshStandardMaterial({
    color: 0xf4f6f9,
    roughness: 0.55,
    metalness: 0.04,
  });
  const torsoMat = new THREE.MeshStandardMaterial({
    color: 0x64748b,
    roughness: 0.68,
    metalness: 0.08,
  });
  const sensorMatL = new THREE.MeshStandardMaterial({
    color: 0x2b6cb0,
    emissive: 0x2b6cb0,
    emissiveIntensity: 0.18,
    roughness: 0.35,
  });
  const sensorMatR = new THREE.MeshStandardMaterial({
    color: 0xb7791f,
    emissive: 0xb7791f,
    emissiveIntensity: 0.18,
    roughness: 0.35,
  });

  // 1. Stationary Shoulders & Neck Base (reference frame for yaw)
  const bustGroup = new THREE.Group();
  const shoulders = new THREE.Mesh(new THREE.SphereGeometry(0.46, 36, 20), torsoMat);
  shoulders.scale.set(1.32, 0.42, 0.66);
  shoulders.position.set(0, -0.52, -0.02);
  bustGroup.add(shoulders);

  const neck = new THREE.Mesh(new THREE.CylinderGeometry(0.115, 0.135, 0.26, 28), clayMat);
  neck.position.set(0, -0.26, -0.02);
  bustGroup.add(neck);
  root.add(bustGroup);

  // 2. Articulated Head Group (rotates around C1/atlanto-occipital pivot)
  const headPivot = new THREE.Group();
  headPivot.position.set(0, -0.14, -0.01);
  root.add(headPivot);

  const headModel = new THREE.Group();
  headModel.position.set(0, 0.14, 0.01);
  headPivot.add(headModel);

  // Cranium (elongated anatomical skull vault)
  const cranium = new THREE.Mesh(new THREE.SphereGeometry(0.245, 40, 28), clayMat);
  cranium.scale.set(0.84, 1.04, 1.0);
  cranium.position.set(0, 0.06, -0.02);
  headModel.add(cranium);

  // Facial mask + Cheekbones
  const faceMask = new THREE.Mesh(new THREE.CylinderGeometry(0.175, 0.135, 0.24, 32), clayMat);
  faceMask.scale.set(0.95, 1.0, 0.85);
  faceMask.position.set(0, -0.02, 0.075);
  headModel.add(faceMask);

  // Tapered Jaw & Chin
  const jaw = new THREE.Mesh(new THREE.SphereGeometry(0.145, 28, 20), clayMat);
  jaw.scale.set(0.86, 0.92, 0.96);
  jaw.position.set(0, -0.12, 0.085);
  headModel.add(jaw);

  // Brow Ridge (gives realistic orbital depth)
  const brow = new THREE.Mesh(new THREE.BoxGeometry(0.26, 0.032, 0.09), clayMat);
  brow.position.set(0, 0.085, 0.185);
  headModel.add(brow);

  // Sculpted Nasal Bridge
  const nosePts = [
    new THREE.Vector2(0.0, 0.08),
    new THREE.Vector2(0.026, 0.04),
    new THREE.Vector2(0.034, -0.02),
    new THREE.Vector2(0.022, -0.045),
    new THREE.Vector2(0.0, -0.05),
  ];
  const nose = new THREE.Mesh(new THREE.LatheGeometry(nosePts, 16), clayMat);
  nose.scale.set(0.75, 1.0, 1.25);
  nose.rotation.x = 0.22;
  nose.position.set(0, 0.0, 0.225);
  headModel.add(nose);

  // Anatomical Pinnae (Ears) + Ear-EEG Sensor Pods
  [-1, 1].forEach((side) => {
    const ear = new THREE.Mesh(new THREE.TorusGeometry(0.048, 0.016, 12, 24, Math.PI * 1.4), clayMat);
    ear.rotation.y = side * (Math.PI / 2 - 0.18);
    ear.rotation.z = -Math.PI * 0.2;
    ear.position.set(side * 0.205, 0.0, -0.01);
    headModel.add(ear);
  });

  // Thin EEG Headband Arc
  const band = new THREE.Mesh(
    new THREE.TorusGeometry(0.222, 0.008, 10, 40, Math.PI),
    new THREE.MeshStandardMaterial({ color: 0x333b48, roughness: 0.5, metalness: 0.4 })
  );
  band.rotation.y = Math.PI / 2;
  band.position.set(0, 0.06, -0.01);
  headModel.add(band);

  // 6-ch Ear-EEG Electrodes (FC5, T7, CP5 left; FC6, T8, CP6 right)
  const eegCoords: [number, number, number, boolean][] = [
    [-0.195, 0.09, 0.08, true],
    [-0.212, 0.02, -0.01, true],
    [-0.195, 0.08, -0.09, true],
    [0.195, 0.09, 0.08, false],
    [0.212, 0.02, -0.01, false],
    [0.195, 0.08, -0.09, false],
  ];
  const eegMeshes: THREE.Mesh[] = [];
  eegCoords.forEach(([x, y, z, isLeft]) => {
    const m = new THREE.Mesh(
      new THREE.SphereGeometry(0.014, 14, 14),
      (isLeft ? sensorMatL : sensorMatR).clone()
    );
    m.position.set(x, y, z);
    headModel.add(m);
    eegMeshes.push(m);
  });

  // 3. Articulated Eyes + Eyelids (recessed beneath brow ridge)
  const makeEye = (xOffset: number) => {
    const socket = new THREE.Group();
    socket.position.set(xOffset, 0.042, 0.185);

    const eyeRot = new THREE.Group();
    socket.add(eyeRot);

    const sclera = new THREE.Mesh(
      new THREE.SphereGeometry(0.028, 22, 18),
      new THREE.MeshStandardMaterial({ color: 0xedf1f7, roughness: 0.18 })
    );
    const iris = new THREE.Mesh(
      new THREE.CircleGeometry(0.014, 24),
      new THREE.MeshBasicMaterial({ color: 0x3b6e8c })
    );
    iris.position.z = 0.0282;
    const pupil = new THREE.Mesh(
      new THREE.CircleGeometry(0.0065, 20),
      new THREE.MeshBasicMaterial({ color: 0x090b0e })
    );
    pupil.position.z = 0.0286;
    eyeRot.add(sclera, iris, pupil);

    // Upper eyelid cap (closes on blink / gaze invalid)
    const lid = new THREE.Mesh(
      new THREE.SphereGeometry(0.0305, 18, 12, 0, Math.PI * 2, 0, Math.PI * 0.52),
      clayMat
    );
    lid.rotation.x = -Math.PI * 0.38;
    socket.add(lid);

    headModel.add(socket);
    return { eyeRot, pupil, lid };
  };

  const leftEye = makeEye(-0.068);
  const rightEye = makeEye(0.068);

  // 4. Subtle Gaze Axis + 15° Wireframe Cone
  const gazePivot = new THREE.Group();
  gazePivot.position.set(0, 0.042, 0.20);
  const rayLen = 2.15;
  const rayLineMat = new THREE.LineBasicMaterial({ color: 0x4d9478, transparent: true, opacity: 0.75 });
  const rayLine = new THREE.Line(
    new THREE.BufferGeometry().setFromPoints([new THREE.Vector3(0, 0, 0), new THREE.Vector3(0, 0, rayLen)]),
    rayLineMat
  );
  const frustumGeo = new THREE.ConeGeometry(rayLen * Math.tan(THREE.MathUtils.degToRad(15)), rayLen, 24, 1, true);
  frustumGeo.translate(0, -rayLen / 2, 0);
  frustumGeo.rotateX(-Math.PI / 2);
  const frustumMat = new THREE.MeshBasicMaterial({
    color: 0x4d9478,
    transparent: true,
    opacity: 0.07,
    side: THREE.DoubleSide,
    depthWrite: false,
  });
  const frustum = new THREE.Mesh(frustumGeo, frustumMat);
  gazePivot.add(rayLine, frustum);
  headModel.add(gazePivot);

  return { root, headPivot, leftEye, rightEye, gazePivot, rayLineMat, frustumMat, eegMeshes };
}

export const Scene3D: React.FC<Scene3DProps> = ({ frameRef }) => {
  const mountRef = useRef<HTMLDivElement | null>(null);
  const [camPreset, setCamPreset] = useState<"shoulder" | "top" | "front">("shoulder");
  const camPresetRef = useRef(camPreset);
  camPresetRef.current = camPreset;

  const [hudText, setHudText] = useState("Head [0.0°, 0.0°, 0.0°] | Gaze [0.0°, 0.0°]");

  useEffect(() => {
    const container = mountRef.current;
    if (!container) return;

    const scene = new THREE.Scene();
    const camera = new THREE.PerspectiveCamera(42, container.clientWidth / container.clientHeight, 0.1, 50);
    camera.position.set(0, 1.35, -2.35);
    camera.lookAt(0, 0.0, 1.0);

    const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
    renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    renderer.setSize(container.clientWidth, container.clientHeight);
    container.appendChild(renderer.domElement);

    // Studio 3-point neutral lighting (bright clinical lab)
    scene.add(new THREE.AmbientLight(0xffffff, 0.82));
    const key = new THREE.DirectionalLight(0xfffaf2, 1.05);
    key.position.set(2.2, 3.8, 2.0);
    scene.add(key);
    const fill = new THREE.DirectionalLight(0xdbeafe, 0.55);
    fill.position.set(-2.5, 1.4, 1.5);
    scene.add(fill);
    const back = new THREE.DirectionalLight(0xcbd5e1, 0.45);
    back.position.set(0, 2.0, -3.0);
    scene.add(back);

    // Floor reference plane & polar azimuth ring (2.1 m radius, ticks every 15°)
    const grid = new THREE.GridHelper(6, 12, 0xc4cdd9, 0xdce3ec);
    grid.position.y = -0.68;
    scene.add(grid);

    const ringPts: THREE.Vector3[] = [];
    for (let deg = -90; deg <= 90; deg += 3) {
      const r = THREE.MathUtils.degToRad(deg);
      ringPts.push(new THREE.Vector3(2.1 * Math.sin(r), -0.67, 2.1 * Math.cos(r)));
    }
    scene.add(
      new THREE.Line(
        new THREE.BufferGeometry().setFromPoints(ringPts),
        new THREE.LineBasicMaterial({ color: 0x94a3b8 })
      )
    );
    for (let deg = -90; deg <= 90; deg += 15) {
      const r = THREE.MathUtils.degToRad(deg);
      const rIn = deg % 45 === 0 ? 1.94 : 2.02;
      const tick = new THREE.Line(
        new THREE.BufferGeometry().setFromPoints([
          new THREE.Vector3(rIn * Math.sin(r), -0.67, rIn * Math.cos(r)),
          new THREE.Vector3(2.1 * Math.sin(r), -0.67, 2.1 * Math.cos(r)),
        ]),
        new THREE.LineBasicMaterial({ color: deg % 45 === 0 ? 0x475569 : 0x94a3b8 })
      );
      scene.add(tick);
    }

    const mannequin = buildAnatomicalMannequin();
    scene.add(mannequin.root);

    // Minimalist directional acoustic transducers (speakers)
    const makeTransducer = (col: number) => {
      const grp = new THREE.Group();
      const body = new THREE.Mesh(
        new THREE.CylinderGeometry(0.11, 0.13, 0.18, 24),
        new THREE.MeshStandardMaterial({ color: 0x1e242e, roughness: 0.4, metalness: 0.5 })
      );
      body.rotation.x = Math.PI / 2;
      const faceRing = new THREE.Mesh(
        new THREE.RingGeometry(0.06, 0.095, 28),
        new THREE.MeshBasicMaterial({ color: col, side: THREE.DoubleSide })
      );
      faceRing.position.z = -0.092;
      const pulseRing = new THREE.Mesh(
        new THREE.RingGeometry(0.14, 0.155, 32),
        new THREE.MeshBasicMaterial({ color: col, side: THREE.DoubleSide, transparent: true, opacity: 0.45 })
      );
      pulseRing.rotation.x = -Math.PI / 2;
      pulseRing.position.y = -0.1;
      grp.add(body, faceRing, pulseRing);
      scene.add(grp);
      return { grp, pulseRing };
    };
    const spkNodes = [makeTransducer(0x5b8fb9), makeTransducer(0xb88b58)];

    // Thin attention vector line
    const beamGeo = new THREE.BufferGeometry().setFromPoints([new THREE.Vector3(), new THREE.Vector3(0, 0, 2)]);
    const beamLine = new THREE.Line(
      beamGeo,
      new THREE.LineBasicMaterial({ color: 0x4d9478, transparent: true, opacity: 0.7 })
    );
    scene.add(beamLine);

    const onResize = () => {
      if (!container) return;
      camera.aspect = container.clientWidth / Math.max(1, container.clientHeight);
      camera.updateProjectionMatrix();
      renderer.setSize(container.clientWidth, container.clientHeight);
    };
    window.addEventListener("resize", onResize);

    let rafId = 0;
    let lastHud = 0;
    const targetQuat = new THREE.Quaternion();

    const animate = () => {
      rafId = requestAnimationFrame(animate);

      const preset = camPresetRef.current;
      const desiredPos =
        preset === "top"
          ? new THREE.Vector3(0, 4.1, 0.9)
          : preset === "front"
          ? new THREE.Vector3(0, 0.35, 2.75)
          : new THREE.Vector3(0, 1.35, -2.35);
      camera.position.lerp(desiredPos, 0.12);
      camera.lookAt(0, -0.05, preset === "front" ? 0.0 : 0.95);

      const f = frameRef.current;
      if (f) {
        const [yaw, pitch, roll] = f.head.euler_deg;
        const eul = new THREE.Euler(
          THREE.MathUtils.degToRad(pitch),
          THREE.MathUtils.degToRad(-yaw),
          THREE.MathUtils.degToRad(-roll),
          "YXZ"
        );
        targetQuat.setFromEuler(eul);
        mannequin.headPivot.quaternion.slerp(targetQuat, 0.35);

        const gazYaw = THREE.MathUtils.degToRad(-f.gaze.az_deg);
        const gazPitch = THREE.MathUtils.degToRad(f.gaze.el_deg);
        mannequin.leftEye.eyeRot.rotation.set(gazPitch, gazYaw, 0, "YXZ");
        mannequin.rightEye.eyeRot.rotation.set(gazPitch, gazYaw, 0, "YXZ");
        mannequin.gazePivot.rotation.set(gazPitch, gazYaw, 0, "YXZ");

        // Eyelid blink animation
        const lidAngle = f.gaze.valid ? -Math.PI * 0.38 : Math.PI * 0.05;
        mannequin.leftEye.lid.rotation.x = lidAngle;
        mannequin.rightEye.lid.rotation.x = lidAngle;

        const pScale = THREE.MathUtils.clamp(f.gaze.pupil_mm / 3.4, 0.65, 1.45);
        mannequin.leftEye.pupil.scale.setScalar(pScale);
        mannequin.rightEye.pupil.scale.setScalar(pScale);

        mannequin.rayLineMat.color.setHex(f.gaze.valid ? 0x4d9478 : 0x475569);
        mannequin.frustumMat.color.setHex(f.gaze.valid ? 0x4d9478 : 0x475569);
        mannequin.frustumMat.opacity = f.gaze.valid ? 0.08 : 0.02;

        f.eeg.samples_64hz.forEach((chArr, idx) => {
          const val = chArr.length ? Math.abs(chArr[chArr.length - 1]) : 0;
          const mat = mannequin.eegMeshes[idx].material as THREE.MeshStandardMaterial;
          mat.emissiveIntensity = f.eeg.enabled ? 0.2 + Math.min(0.9, val * 0.8) : 0.02;
        });

        const active = f.aad.active_spk;
        f.audio.est_az_deg.slice(0, 2).forEach((azDeg, k) => {
          const rad = THREE.MathUtils.degToRad(azDeg);
          const x = 2.1 * Math.sin(rad);
          const z = 2.1 * Math.cos(rad);
          spkNodes[k].grp.position.set(x, -0.05, z);
          spkNodes[k].grp.lookAt(0, -0.05, 0);
          const rms = f.audio.spk_rms[k] ?? 0.02;
          spkNodes[k].pulseRing.scale.setScalar(1.0 + Math.min(1.1, rms * 10.0));
          spkNodes[k].grp.scale.setScalar(k === active ? 1.12 : 0.92);
        });

        const actAz = THREE.MathUtils.degToRad(f.audio.est_az_deg[active] ?? 0);
        const posArr = beamGeo.attributes.position as THREE.BufferAttribute;
        posArr.setXYZ(0, 0, 0.04, 0.2);
        posArr.setXYZ(1, 2.1 * Math.sin(actAz), -0.05, 2.1 * Math.cos(actAz));
        posArr.needsUpdate = true;

        const nowMs = performance.now();
        if (nowMs - lastHud > 100) {
          lastHud = nowMs;
          setHudText(
            `HEAD [${yaw.toFixed(1)}°, ${pitch.toFixed(1)}°, ${roll.toFixed(1)}°]  EYE [${f.gaze.az_deg.toFixed(1)}°, ${f.gaze.el_deg.toFixed(1)}°]  LOCK: S${active + 1}`
          );
        }
      }

      renderer.render(scene, camera);
    };
    animate();

    return () => {
      cancelAnimationFrame(rafId);
      window.removeEventListener("resize", onResize);
      renderer.dispose();
      if (renderer.domElement.parentNode === container) {
        container.removeChild(renderer.domElement);
      }
    };
  }, [frameRef]);

  return (
    <div className="scene-wrap" ref={mountRef}>
      <div className="scene-overlay">
        <div className="seg-group">
          {(["shoulder", "top", "front"] as const).map((p) => (
            <button
              key={p}
              className={`seg-btn ${camPreset === p ? "active" : ""}`}
              onClick={() => setCamPreset(p)}
            >
              {p === "shoulder" ? "3/4 View" : p === "top" ? "Top Polar" : "Front"}
            </button>
          ))}
        </div>
      </div>
      <div className="scene-stats">{hudText}</div>
    </div>
  );
};
