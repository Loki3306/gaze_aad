import React, { useEffect, useRef, useState } from "react";
import * as THREE from "three";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";
import { GLTFLoader } from "three/examples/jsm/loaders/GLTFLoader.js";
import { TelemetryFrame } from "../types";

interface Scene3DProps {
  frameRef: React.MutableRefObject<TelemetryFrame | null>;
}

function makeDegreeLabel(text: string): THREE.Sprite {
  const canvas = document.createElement("canvas");
  canvas.width = 128;
  canvas.height = 48;
  const ctx = canvas.getContext("2d")!;
  ctx.fillStyle = "#475569";
  ctx.font = "600 22px Consolas, monospace";
  ctx.textAlign = "center";
  ctx.textBaseline = "middle";
  ctx.fillText(text, 64, 24);
  const tex = new THREE.CanvasTexture(canvas);
  const mat = new THREE.SpriteMaterial({ map: tex, transparent: true });
  const sp = new THREE.Sprite(mat);
  sp.scale.set(0.32, 0.12, 1);
  return sp;
}

export const Scene3D: React.FC<Scene3DProps> = ({ frameRef }) => {
  const mountRef = useRef<HTMLDivElement | null>(null);
  const [camPreset, setCamPreset] = useState<"shoulder" | "top" | "front">("shoulder");
  const presetTriggerRef = useRef<{ preset: "shoulder" | "top" | "front"; version: number }>({
    preset: "shoulder",
    version: 0,
  });

  const [hudText, setHudText] = useState("HEAD [0.0°, 0.0°, 0.0°]  EYE [0.0°, 0.0°]");

  const selectPreset = (p: "shoulder" | "top" | "front") => {
    setCamPreset(p);
    presetTriggerRef.current = { preset: p, version: presetTriggerRef.current.version + 1 };
  };

  useEffect(() => {
    const container = mountRef.current;
    if (!container) return;

    const scene = new THREE.Scene();
    const camera = new THREE.PerspectiveCamera(40, container.clientWidth / container.clientHeight, 0.1, 50);
    camera.position.set(0.75, 0.95, -2.15);

    const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
    renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    renderer.setSize(container.clientWidth, container.clientHeight);
    renderer.toneMapping = THREE.ACESFilmicToneMapping;
    renderer.toneMappingExposure = 1.05;
    container.appendChild(renderer.domElement);

    const controls = new OrbitControls(camera, renderer.domElement);
    controls.enableDamping = true;
    controls.dampingFactor = 0.08;
    controls.target.set(0, 0.02, 0.75);
    controls.minDistance = 0.8;
    controls.maxDistance = 6.0;
    controls.maxPolarAngle = Math.PI * 0.52;
    controls.update();

    // Studio 3-point neutral lighting
    scene.add(new THREE.AmbientLight(0xffffff, 0.75));
    const key = new THREE.DirectionalLight(0xfff9f2, 1.25);
    key.position.set(2.4, 3.6, 2.2);
    scene.add(key);
    const fill = new THREE.DirectionalLight(0xdbeafe, 0.6);
    fill.position.set(-2.6, 1.4, 1.6);
    scene.add(fill);
    const rim = new THREE.DirectionalLight(0xcbd5e1, 0.55);
    rim.position.set(0, 1.8, -3.0);
    scene.add(rim);

    // Architectural studio floor & polar azimuth ring (2.0 m radius)
    const grid = new THREE.GridHelper(6, 12, 0xc8d1de, 0xe2e8f0);
    grid.position.y = -0.52;
    scene.add(grid);

    const R_ARC = 2.0;
    const ringPts: THREE.Vector3[] = [];
    for (let deg = -90; deg <= 90; deg += 2) {
      const r = THREE.MathUtils.degToRad(deg);
      ringPts.push(new THREE.Vector3(R_ARC * Math.sin(r), -0.51, R_ARC * Math.cos(r)));
    }
    scene.add(
      new THREE.Line(
        new THREE.BufferGeometry().setFromPoints(ringPts),
        new THREE.LineBasicMaterial({ color: 0x94a3b8 })
      )
    );
    for (let deg = -90; deg <= 90; deg += 15) {
      const r = THREE.MathUtils.degToRad(deg);
      const major = deg % 45 === 0;
      const rIn = major ? R_ARC - 0.14 : R_ARC - 0.07;
      scene.add(
        new THREE.Line(
          new THREE.BufferGeometry().setFromPoints([
            new THREE.Vector3(rIn * Math.sin(r), -0.51, rIn * Math.cos(r)),
            new THREE.Vector3(R_ARC * Math.sin(r), -0.51, R_ARC * Math.cos(r)),
          ]),
          new THREE.LineBasicMaterial({ color: major ? 0x475569 : 0x94a3b8 })
        )
      );
      if (major) {
        const lbl = makeDegreeLabel(`${deg > 0 ? "+" : ""}${deg}°`);
        lbl.position.set((R_ARC + 0.18) * Math.sin(r), -0.47, (R_ARC + 0.18) * Math.cos(r));
        scene.add(lbl);
      }
    }

    // Pedestal base under the scanned bust
    const pedestal = new THREE.Mesh(
      new THREE.CylinderGeometry(0.16, 0.21, 0.22, 36),
      new THREE.MeshStandardMaterial({ color: 0x64748b, roughness: 0.45, metalness: 0.35 })
    );
    pedestal.position.set(0, -0.41, 0);
    scene.add(pedestal);

    // Head pivot group (rotates smoothly with head quaternion)
    const headPivot = new THREE.Group();
    headPivot.position.set(0, -0.04, 0);
    scene.add(headPivot);

    // Real 3D Laser-Scanned Human Head (LeePerrySmith.glb)
    const loader = new GLTFLoader();
    const alabasterMat = new THREE.MeshStandardMaterial({
      color: 0xeef1f5,
      roughness: 0.48,
      metalness: 0.03,
    });
    loader.load("/models/head.glb", (gltf) => {
      const mesh = gltf.scene;
      mesh.traverse((obj) => {
        if ((obj as THREE.Mesh).isMesh) {
          (obj as THREE.Mesh).material = alabasterMat;
        }
      });
      const box = new THREE.Box3().setFromObject(mesh);
      const size = new THREE.Vector3();
      const center = new THREE.Vector3();
      box.getSize(size);
      box.getCenter(center);
      const scale = 0.56 / Math.max(size.y, 1e-3);
      mesh.scale.setScalar(scale);
      mesh.position.set(-center.x * scale, -center.y * scale + 0.04, -center.z * scale);
      headPivot.add(mesh);
    });

    // 6-ch ear-EEG sensors flush against temporal/mastoid regions of head.glb
    const eegCoords: [number, number, number, number][] = [
      [-0.118, 0.165, 0.035, 0x2b6cb0],
      [-0.128, 0.125, -0.006, 0x2b6cb0],
      [-0.118, 0.150, -0.048, 0x2b6cb0],
      [0.118, 0.165, 0.035, 0xb7791f],
      [0.128, 0.125, -0.006, 0xb7791f],
      [0.118, 0.150, -0.048, 0xb7791f],
    ];
    const eegMeshes: THREE.Mesh[] = [];
    eegCoords.forEach(([x, y, z, col]) => {
      const m = new THREE.Mesh(
        new THREE.SphereGeometry(0.009, 14, 14),
        new THREE.MeshStandardMaterial({ color: col, emissive: col, emissiveIntensity: 0.2 })
      );
      m.position.set(x, y, z);
      headPivot.add(m);
      eegMeshes.push(m);
    });

    // Sleek Eye Gaze Indicators aligned to exact orbital sockets of head.glb
    const makeEye = (xOffset: number) => {
      const rot = new THREE.Group();
      rot.position.set(xOffset, 0.126, 0.136);
      const sclera = new THREE.Mesh(
        new THREE.SphereGeometry(0.015, 20, 16),
        new THREE.MeshStandardMaterial({ color: 0xf8fafc, roughness: 0.2 })
      );
      const iris = new THREE.Mesh(
        new THREE.CircleGeometry(0.0085, 20),
        new THREE.MeshBasicMaterial({ color: 0x2b6cb0 })
      );
      iris.position.z = 0.0152;
      const pupil = new THREE.Mesh(
        new THREE.CircleGeometry(0.0042, 16),
        new THREE.MeshBasicMaterial({ color: 0x0f172a })
      );
      pupil.position.z = 0.0155;
      rot.add(sclera, iris, pupil);
      headPivot.add(rot);
      return { rot, pupil };
    };
    const leftEye = makeEye(-0.042);
    const rightEye = makeEye(0.042);

    // Subtle Gaze Vector + 15° Frustum originating at nasal bridge / eye plane
    const gazePivot = new THREE.Group();
    gazePivot.position.set(0, 0.126, 0.145);
    const rayLen = 2.0;
    const rayLineMat = new THREE.LineBasicMaterial({ color: 0x2f855a, transparent: true, opacity: 0.78 });
    const rayLine = new THREE.Line(
      new THREE.BufferGeometry().setFromPoints([new THREE.Vector3(0, 0, 0), new THREE.Vector3(0, 0, rayLen)]),
      rayLineMat
    );
    const frustumGeo = new THREE.ConeGeometry(rayLen * Math.tan(THREE.MathUtils.degToRad(15)), rayLen, 24, 1, true);
    frustumGeo.translate(0, -rayLen / 2, 0);
    frustumGeo.rotateX(-Math.PI / 2);
    const frustumMat = new THREE.MeshBasicMaterial({
      color: 0x2f855a,
      transparent: true,
      opacity: 0.06,
      side: THREE.DoubleSide,
      depthWrite: false,
    });
    gazePivot.add(rayLine, new THREE.Mesh(frustumGeo, frustumMat));
    headPivot.add(gazePivot);

    // Minimalist Studio Acoustic Transducers (Speakers)
    const makeTransducer = (col: number) => {
      const grp = new THREE.Group();
      const body = new THREE.Mesh(
        new THREE.CylinderGeometry(0.10, 0.12, 0.16, 24),
        new THREE.MeshStandardMaterial({ color: 0x1e293b, roughness: 0.4, metalness: 0.45 })
      );
      body.rotation.x = Math.PI / 2;
      const faceRing = new THREE.Mesh(
        new THREE.RingGeometry(0.055, 0.088, 28),
        new THREE.MeshBasicMaterial({ color: col, side: THREE.DoubleSide })
      );
      faceRing.position.z = -0.082;
      const pulseRing = new THREE.Mesh(
        new THREE.RingGeometry(0.13, 0.145, 32),
        new THREE.MeshBasicMaterial({ color: col, side: THREE.DoubleSide, transparent: true, opacity: 0.45 })
      );
      pulseRing.rotation.x = -Math.PI / 2;
      pulseRing.position.y = -0.10;
      grp.add(body, faceRing, pulseRing);
      scene.add(grp);
      return { grp, pulseRing };
    };
    const spkNodes = [makeTransducer(0x2b6cb0), makeTransducer(0xb7791f)];

    const beamGeo = new THREE.BufferGeometry().setFromPoints([new THREE.Vector3(), new THREE.Vector3(0, 0, 2)]);
    scene.add(
      new THREE.Line(
        beamGeo,
        new THREE.LineBasicMaterial({ color: 0x2f855a, transparent: true, opacity: 0.65 })
      )
    );

    const onResize = () => {
      if (!container) return;
      camera.aspect = container.clientWidth / Math.max(1, container.clientHeight);
      camera.updateProjectionMatrix();
      renderer.setSize(container.clientWidth, container.clientHeight);
    };
    window.addEventListener("resize", onResize);

    let rafId = 0;
    let lastHud = 0;
    let lastPresetVer = 0;
    let smoothGazYaw = 0;
    let smoothGazPitch = 0;
    const targetQuat = new THREE.Quaternion();

    const animate = () => {
      rafId = requestAnimationFrame(animate);

      if (presetTriggerRef.current.version !== lastPresetVer) {
        lastPresetVer = presetTriggerRef.current.version;
        const p = presetTriggerRef.current.preset;
        if (p === "top") {
          camera.position.set(0, 3.85, 0.75);
          controls.target.set(0, 0, 0.85);
        } else if (p === "front") {
          camera.position.set(0, 0.25, 2.55);
          controls.target.set(0, 0, 0);
        } else {
          camera.position.set(0.75, 0.95, -2.15);
          controls.target.set(0, 0.02, 0.75);
        }
      }
      controls.update();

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
        headPivot.quaternion.slerp(targetQuat, 0.14);

        const targetGazYaw = THREE.MathUtils.degToRad(-f.gaze.az_deg);
        const targetGazPitch = THREE.MathUtils.degToRad(f.gaze.el_deg);
        smoothGazYaw = THREE.MathUtils.lerp(smoothGazYaw, targetGazYaw, 0.18);
        smoothGazPitch = THREE.MathUtils.lerp(smoothGazPitch, targetGazPitch, 0.18);
        leftEye.rot.rotation.set(smoothGazPitch, smoothGazYaw, 0, "YXZ");
        rightEye.rot.rotation.set(smoothGazPitch, smoothGazYaw, 0, "YXZ");
        gazePivot.rotation.set(smoothGazPitch, smoothGazYaw, 0, "YXZ");

        const pScale = THREE.MathUtils.clamp(f.gaze.pupil_mm / 3.4, 0.65, 1.45);
        leftEye.pupil.scale.setScalar(pScale);
        rightEye.pupil.scale.setScalar(pScale);

        rayLineMat.color.setHex(f.gaze.valid ? 0x2f855a : 0x94a3b8);
        frustumMat.color.setHex(f.gaze.valid ? 0x2f855a : 0x94a3b8);
        frustumMat.opacity = f.gaze.valid ? 0.07 : 0.015;

        f.eeg.samples_64hz.forEach((chArr, idx) => {
          const val = chArr.length ? Math.abs(chArr[chArr.length - 1]) : 0;
          const mat = eegMeshes[idx].material as THREE.MeshStandardMaterial;
          mat.emissiveIntensity = f.eeg.enabled ? 0.15 + Math.min(0.85, val * 0.7) : 0.02;
        });

        const active = f.aad.active_spk;
        f.audio.est_az_deg.slice(0, 2).forEach((azDeg, k) => {
          const rad = THREE.MathUtils.degToRad(azDeg);
          const x = R_ARC * Math.sin(rad);
          const z = R_ARC * Math.cos(rad);
          spkNodes[k].grp.position.set(x, -0.04, z);
          spkNodes[k].grp.lookAt(0, -0.04, 0);
          const rms = f.audio.spk_rms[k] ?? 0.02;
          spkNodes[k].pulseRing.scale.setScalar(1.0 + Math.min(1.1, rms * 10.0));
          spkNodes[k].grp.scale.setScalar(k === active ? 1.12 : 0.92);
        });

        const actAz = THREE.MathUtils.degToRad(f.audio.est_az_deg[active] ?? 0);
        const posArr = beamGeo.attributes.position as THREE.BufferAttribute;
        posArr.setXYZ(0, 0, 0.126, 0.145);
        posArr.setXYZ(1, R_ARC * Math.sin(actAz), -0.04, R_ARC * Math.cos(actAz));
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
      controls.dispose();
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
              onClick={() => selectPreset(p)}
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
