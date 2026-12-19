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
    const initW = Math.max(1, container.clientWidth);
    const initH = Math.max(1, container.clientHeight);
    const camera = new THREE.PerspectiveCamera(40, initW / initH, 0.1, 50);
    camera.position.set(0.75, 0.95, -2.15);

    const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
    renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    renderer.setSize(initW, initH, false);
    renderer.domElement.style.position = "absolute";
    renderer.domElement.style.inset = "0";
    renderer.domElement.style.width = "100%";
    renderer.domElement.style.height = "100%";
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
      ringPts.push(new THREE.Vector3(-R_ARC * Math.sin(r), -0.51, R_ARC * Math.cos(r)));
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
            new THREE.Vector3(-rIn * Math.sin(r), -0.51, rIn * Math.cos(r)),
            new THREE.Vector3(-R_ARC * Math.sin(r), -0.51, R_ARC * Math.cos(r)),
          ]),
          new THREE.LineBasicMaterial({ color: major ? 0x475569 : 0x94a3b8 })
        )
      );
      if (major) {
        const lbl = makeDegreeLabel(`${deg > 0 ? "+" : ""}${deg}°`);
        lbl.position.set(-(R_ARC + 0.18) * Math.sin(r), -0.47, (R_ARC + 0.18) * Math.cos(r));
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

    // 6-ch ear-EEG mastoid pads (re-anchored flush to head.glb scaled Box3 on load)
    const eegDefaultCoords: [number, number, number, number][] = [
      [-0.118, 0.145, 0.025, 0x2b6cb0],
      [-0.122, 0.115, -0.015, 0x2b6cb0],
      [-0.118, 0.135, -0.055, 0x2b6cb0],
      [0.118, 0.145, 0.025, 0xb7791f],
      [0.122, 0.115, -0.015, 0xb7791f],
      [0.118, 0.135, -0.055, 0xb7791f],
    ];
    const eegMeshes: THREE.Mesh[] = [];
    eegDefaultCoords.forEach(([x, y, z, col]) => {
      const m = new THREE.Mesh(
        new THREE.SphereGeometry(0.0085, 14, 14),
        new THREE.MeshStandardMaterial({ color: col, emissive: col, emissiveIntensity: 0.2 })
      );
      m.scale.set(0.55, 1.0, 1.0);
      m.position.set(x, y, z);
      headPivot.add(m);
      eegMeshes.push(m);
    });

    // Dynamic emitter tracking dots (anchored inside the smart-glasses visor on GLB load)
    const eyeTrackerDots: THREE.Mesh[] = [];
    const emitterBaseOffsets: { x: number; y: number; z: number }[] = [];
    const beamOrigin = new THREE.Vector3(0, 0.086, 0.145);

    // Subtle Gaze Vector + 15° Frustum originating at visor eye plane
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

    // Real 3D Laser-Scanned Human Head (head.glb) + surface-aligned smart-glasses visor
    const loader = new GLTFLoader();
    const alabasterMat = new THREE.MeshStandardMaterial({
      color: 0xeef1f5,
      roughness: 0.48,
      metalness: 0.03,
    });
    let disposed = false;
    loader.load("/models/head.glb", (gltf) => {
      if (disposed) return;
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
      mesh.updateMatrixWorld(true);

      // Anchor smart-glasses visor, bridge, temple arms, emitters, gazePivot & mastoid pads to actual scaled Box3
      const scaledBox = new THREE.Box3().setFromObject(mesh);
      const sMin = scaledBox.min;
      const sMax = scaledBox.max;
      const sSize = new THREE.Vector3();
      scaledBox.getSize(sSize);

      const headCenterX = -0.005;
      const eyeY = sMin.y + sSize.y * 0.764;
      const frontZ = sMax.z * 0.89;
      const templeHalfW = sSize.x * 0.184;

      const glassesGrp = new THREE.Group();
      glassesGrp.position.x = headCenterX;
      const visorH = sSize.y * 0.056;
      const visorR = Math.max(templeHalfW * 1.28, 0.10);
      const visorArc = 1.46;
      const visorCenterZ = frontZ - visorR + 0.004;

      // Translucent dark-slate curved smart-glasses visor
      const visorGeo = new THREE.CylinderGeometry(
        visorR,
        visorR * 0.985,
        visorH,
        36,
        1,
        true,
        -visorArc * 0.5,
        visorArc
      );
      const visorMat = new THREE.MeshPhysicalMaterial({
        color: 0x0f172a,
        roughness: 0.14,
        metalness: 0.45,
        transparent: true,
        opacity: 0.62,
        side: THREE.DoubleSide,
      });
      const visorMesh = new THREE.Mesh(visorGeo, visorMat);
      visorMesh.position.set(0, eyeY, visorCenterZ);
      glassesGrp.add(visorMesh);

      // Brushed titanium brow bar
      const browGeo = new THREE.TorusGeometry(visorR + 0.002, 0.0042, 10, 40, visorArc + 0.06);
      const frameMat = new THREE.MeshStandardMaterial({
        color: 0x334155,
        roughness: 0.32,
        metalness: 0.78,
      });
      const browBar = new THREE.Mesh(browGeo, frameMat);
      browBar.rotation.x = Math.PI / 2;
      browBar.rotation.z = Math.PI * 0.5 - (visorArc + 0.06) * 0.5;
      browBar.position.set(0, eyeY + visorH * 0.52, visorCenterZ);
      glassesGrp.add(browBar);

      // Lower rim bar
      const rimGeo = new THREE.TorusGeometry(visorR * 0.986 + 0.002, 0.003, 8, 40, visorArc);
      const lowerRim = new THREE.Mesh(rimGeo, frameMat);
      lowerRim.rotation.x = Math.PI / 2;
      lowerRim.rotation.z = Math.PI * 0.5 - visorArc * 0.5;
      lowerRim.position.set(0, eyeY - visorH * 0.50, visorCenterZ);
      glassesGrp.add(lowerRim);

      // Nasal titanium bridge accent
      const bridge = new THREE.Mesh(new THREE.BoxGeometry(templeHalfW * 0.20, visorH * 0.26, 0.010), frameMat);
      bridge.position.set(0, eyeY - visorH * 0.10, frontZ + 0.004);
      glassesGrp.add(bridge);

      // Left & right temple arms flush from visor hinges over top of ears
      const hingeX = (visorR + 0.002) * Math.sin(visorArc * 0.5);
      const hingeZ = visorCenterZ + (visorR + 0.002) * Math.cos(visorArc * 0.5);
      [-1, 1].forEach((side) => {
        const pStart = new THREE.Vector3(side * hingeX, eyeY + visorH * 0.20, hingeZ);
        const pEnd = new THREE.Vector3(side * (templeHalfW + 0.004), eyeY - 0.008, -0.025);
        const armVec = new THREE.Vector3().subVectors(pEnd, pStart);
        const arm = new THREE.Mesh(new THREE.BoxGeometry(0.005, 0.0065, armVec.length()), frameMat);
        arm.position.copy(pStart).addScaledVector(armVec, 0.5);
        arm.lookAt(pEnd);
        glassesGrp.add(arm);
      });

      // Dual cyan optical gaze-tracker emitter rings + subtle pupil tracking dot
      const emMat = new THREE.MeshBasicMaterial({ color: 0x06b6d4, side: THREE.DoubleSide });
      const dotMat = new THREE.MeshBasicMaterial({ color: 0x67e8f9 });
      [-1, 1].forEach((side) => {
        const ex = side * templeHalfW * 0.34;
        const ez = frontZ + 0.002;
        const ring = new THREE.Mesh(new THREE.RingGeometry(0.006, 0.009, 24), emMat);
        ring.position.set(ex, eyeY, ez);
        glassesGrp.add(ring);

        const dot = new THREE.Mesh(new THREE.CircleGeometry(0.0028, 16), dotMat);
        dot.position.set(ex, eyeY, ez + 0.0012);
        glassesGrp.add(dot);
        eyeTrackerDots.push(dot);
        emitterBaseOffsets.push({ x: ex, y: eyeY, z: ez + 0.0012 });
      });

      headPivot.add(glassesGrp);

      // Reposition gaze vector origin and beam anchor
      gazePivot.position.set(headCenterX, eyeY, frontZ + 0.006);
      beamOrigin.set(headCenterX, eyeY + headPivot.position.y, frontZ + 0.006);

      // Reposition 6 temporal/mastoid ear-EEG pads flush against ear/mastoid contour
      const padYs = [
        sMin.y + sSize.y * 0.73,
        sMin.y + sSize.y * 0.69,
        sMin.y + sSize.y * 0.71,
      ];
      const padZs = [0.005, -0.014, -0.030];
      const padX = templeHalfW + 0.008;
      for (let i = 0; i < 3; i++) {
        eegMeshes[i]?.position.set(headCenterX - padX, padYs[i], padZs[i]);
        eegMeshes[i + 3]?.position.set(headCenterX + padX, padYs[i], padZs[i]);
      }
    });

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
      if (!container || container.clientWidth === 0 || container.clientHeight === 0) return;
      camera.aspect = container.clientWidth / Math.max(1, container.clientHeight);
      camera.updateProjectionMatrix();
      renderer.setSize(container.clientWidth, container.clientHeight, false);
    };
    window.addEventListener("resize", onResize);
    const resizeObs = new ResizeObserver(onResize);
    resizeObs.observe(container);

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
        gazePivot.rotation.set(smoothGazPitch, smoothGazYaw, 0, "YXZ");

        const pScale = THREE.MathUtils.clamp(f.gaze.pupil_mm / 3.4, 0.65, 1.45);
        eyeTrackerDots.forEach((dot, i) => {
          const base = emitterBaseOffsets[i];
          if (!base) return;
          dot.position.set(
            base.x + Math.sin(smoothGazYaw) * 0.0045,
            base.y + Math.sin(smoothGazPitch) * 0.0035,
            base.z
          );
          dot.scale.setScalar(pScale);
        });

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
          const x = -R_ARC * Math.sin(rad);
          const z = R_ARC * Math.cos(rad);
          spkNodes[k].grp.position.set(x, -0.04, z);
          spkNodes[k].grp.lookAt(0, -0.04, 0);
          const rms = f.audio.spk_rms[k] ?? 0.02;
          spkNodes[k].pulseRing.scale.setScalar(1.0 + Math.min(1.1, rms * 10.0));
          spkNodes[k].grp.scale.setScalar(k === active ? 1.12 : 0.92);
        });

        const actAz = THREE.MathUtils.degToRad(f.audio.est_az_deg[active] ?? 0);
        const posArr = beamGeo.attributes.position as THREE.BufferAttribute;
        posArr.setXYZ(0, beamOrigin.x, beamOrigin.y, beamOrigin.z);
        posArr.setXYZ(1, -R_ARC * Math.sin(actAz), -0.04, R_ARC * Math.cos(actAz));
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
      disposed = true;
      cancelAnimationFrame(rafId);
      window.removeEventListener("resize", onResize);
      resizeObs.disconnect();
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
