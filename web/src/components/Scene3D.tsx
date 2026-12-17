import React, { useEffect, useRef, useState } from "react";
import * as THREE from "three";
import { TelemetryFrame } from "../types";

interface Scene3DProps {
  frameRef: React.MutableRefObject<TelemetryFrame | null>;
}

export const Scene3D: React.FC<Scene3DProps> = ({ frameRef }) => {
  const mountRef = useRef<HTMLDivElement | null>(null);
  const [camPreset, setCamPreset] = useState<"shoulder" | "top" | "front">("shoulder");
  const camPresetRef = useRef(camPreset);
  camPresetRef.current = camPreset;

  const [hudText, setHudText] = useState("Yaw 0.0° | Gaze 0.0°");

  useEffect(() => {
    const container = mountRef.current;
    if (!container) return;

    const scene = new THREE.Scene();
    const camera = new THREE.PerspectiveCamera(46, container.clientWidth / container.clientHeight, 0.1, 50);
    camera.position.set(0, 1.55, -2.55);
    camera.lookAt(0, 0.15, 1.1);

    const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
    renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    renderer.setSize(container.clientWidth, container.clientHeight);
    container.appendChild(renderer.domElement);

    // Lighting
    scene.add(new THREE.AmbientLight(0x9bb5d6, 0.9));
    const keyLight = new THREE.DirectionalLight(0xffffff, 1.2);
    keyLight.position.set(2.5, 4.0, -2.0);
    scene.add(keyLight);
    const rimLight = new THREE.DirectionalLight(0x38bdf8, 0.65);
    rimLight.position.set(-2.5, 1.5, 3.0);
    scene.add(rimLight);

    // Acoustic floor radar grid
    const grid = new THREE.GridHelper(7, 14, 0x22304a, 0x131d2e);
    grid.position.y = -0.65;
    scene.add(grid);

    // Semicircular azimuth arc (2.2 m radius)
    const arcPts: THREE.Vector3[] = [];
    for (let deg = -90; deg <= 90; deg += 5) {
      const r = THREE.MathUtils.degToRad(deg);
      arcPts.push(new THREE.Vector3(2.2 * Math.sin(r), -0.64, 2.2 * Math.cos(r)));
    }
    const arcLine = new THREE.Line(
      new THREE.BufferGeometry().setFromPoints(arcPts),
      new THREE.LineBasicMaterial({ color: 0x334e75 })
    );
    scene.add(arcLine);

    // Head group (rotates with head quaternion)
    const headGroup = new THREE.Group();
    scene.add(headGroup);

    const headMesh = new THREE.Mesh(
      new THREE.SphereGeometry(0.32, 32, 24),
      new THREE.MeshStandardMaterial({ color: 0x1e293b, roughness: 0.45, metalness: 0.15 })
    );
    headMesh.scale.set(0.86, 1.05, 0.96);
    headGroup.add(headMesh);

    // Nose cone indicator (+Z forward)
    const nose = new THREE.Mesh(
      new THREE.ConeGeometry(0.055, 0.14, 16),
      new THREE.MeshStandardMaterial({ color: 0x475569, roughness: 0.5 })
    );
    nose.rotation.x = Math.PI / 2;
    nose.position.set(0, -0.02, 0.33);
    headGroup.add(nose);

    // 6-ch ear-EEG electrode markers (FC5, T7, CP5 left cyan; FC6, T8, CP6 right amber)
    const eegCoords: [number, number, number, number][] = [
      [-0.27, 0.11, 0.10, 0x38bdf8],  // FC5
      [-0.29, 0.00, 0.00, 0x38bdf8],  // T7
      [-0.27, 0.10, -0.11, 0x38bdf8], // CP5
      [0.27, 0.11, 0.10, 0xf59e0b],   // FC6
      [0.29, 0.00, 0.00, 0xf59e0b],   // T8
      [0.27, 0.10, -0.11, 0xf59e0b],  // CP6
    ];
    const eegSpheres: THREE.Mesh[] = [];
    eegCoords.forEach(([x, y, z, col]) => {
      const m = new THREE.Mesh(
        new THREE.SphereGeometry(0.026, 12, 12),
        new THREE.MeshStandardMaterial({ color: col, emissive: col, emissiveIntensity: 0.45 })
      );
      m.position.set(x, y, z);
      headGroup.add(m);
      eegSpheres.push(m);
    });

    // Articulated Left & Right Eyeballs
    const makeEye = (xOffset: number) => {
      const pivot = new THREE.Group();
      pivot.position.set(xOffset, 0.06, 0.25);
      const sclera = new THREE.Mesh(
        new THREE.SphereGeometry(0.048, 20, 16),
        new THREE.MeshStandardMaterial({ color: 0xf1f5f9, roughness: 0.2 })
      );
      const iris = new THREE.Mesh(
        new THREE.CircleGeometry(0.024, 20),
        new THREE.MeshBasicMaterial({ color: 0x0ea5e9 })
      );
      iris.position.z = 0.048;
      const pupil = new THREE.Mesh(
        new THREE.CircleGeometry(0.012, 16),
        new THREE.MeshBasicMaterial({ color: 0x020617 })
      );
      pupil.position.z = 0.049;
      pivot.add(sclera, iris, pupil);
      headGroup.add(pivot);
      return { pivot, pupil };
    };
    const leftEye = makeEye(-0.10);
    const rightEye = makeEye(0.10);

    // 3D Gaze Cone extending forward from cyclopean eye
    const gazePivot = new THREE.Group();
    gazePivot.position.set(0, 0.06, 0.26);
    const coneLen = 2.25;
    const coneGeo = new THREE.ConeGeometry(coneLen * Math.tan(THREE.MathUtils.degToRad(15)), coneLen, 28, 1, true);
    coneGeo.translate(0, -coneLen / 2, 0);
    coneGeo.rotateX(-Math.PI / 2);
    const gazeMat = new THREE.MeshBasicMaterial({
      color: 0x34d399,
      transparent: true,
      opacity: 0.16,
      side: THREE.DoubleSide,
      depthWrite: false,
    });
    const gazeCone = new THREE.Mesh(coneGeo, gazeMat);
    gazePivot.add(gazeCone);
    headGroup.add(gazePivot);

    // Speaker nodes (2 speakers on 2.2 m arc)
    const makeSpeaker = (col: number) => {
      const grp = new THREE.Group();
      const core = new THREE.Mesh(
        new THREE.SphereGeometry(0.15, 24, 18),
        new THREE.MeshStandardMaterial({ color: col, emissive: col, emissiveIntensity: 0.35 })
      );
      const ring = new THREE.Mesh(
        new THREE.RingGeometry(0.19, 0.24, 32),
        new THREE.MeshBasicMaterial({ color: col, side: THREE.DoubleSide, transparent: true, opacity: 0.65 })
      );
      ring.rotation.x = -Math.PI / 2;
      grp.add(core, ring);
      scene.add(grp);
      return { grp, core, ring };
    };
    const spkNodes = [makeSpeaker(0x38bdf8), makeSpeaker(0xf59e0b)];

    // Attention beam line from head to active speaker
    const beamMat = new THREE.LineBasicMaterial({ color: 0x34d399, transparent: true, opacity: 0.9 });
    const beamGeo = new THREE.BufferGeometry().setFromPoints([new THREE.Vector3(), new THREE.Vector3(0, 0, 2)]);
    const beamLine = new THREE.Line(beamGeo, beamMat);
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

      // Smooth camera preset
      const preset = camPresetRef.current;
      const desiredPos =
        preset === "top"
          ? new THREE.Vector3(0, 4.4, 0.85)
          : preset === "front"
          ? new THREE.Vector3(0, 0.55, 3.2)
          : new THREE.Vector3(0, 1.55, -2.55);
      camera.position.lerp(desiredPos, 0.12);
      camera.lookAt(0, 0.05, preset === "front" ? 0.0 : 1.0);

      const f = frameRef.current;
      if (f) {
        // Head quaternion [w, x, y, z] -> Three.js (x, y, z, w) with yaw negated for screen-left/right
        const [yaw, pitch, roll] = f.head.euler_deg;
        const eul = new THREE.Euler(
          THREE.MathUtils.degToRad(pitch),
          THREE.MathUtils.degToRad(-yaw),
          THREE.MathUtils.degToRad(-roll),
          "YXZ"
        );
        targetQuat.setFromEuler(eul);
        headGroup.quaternion.slerp(targetQuat, 0.35);

        // Eye rotation in head local frame
        const gazYaw = THREE.MathUtils.degToRad(-f.gaze.az_deg);
        const gazPitch = THREE.MathUtils.degToRad(f.gaze.el_deg);
        leftEye.pivot.rotation.set(gazPitch, gazYaw, 0, "YXZ");
        rightEye.pivot.rotation.set(gazPitch, gazYaw, 0, "YXZ");
        gazePivot.rotation.set(gazPitch, gazYaw, 0, "YXZ");

        const pScale = THREE.MathUtils.clamp(f.gaze.pupil_mm / 3.4, 0.65, 1.45);
        leftEye.pupil.scale.setScalar(pScale);
        rightEye.pupil.scale.setScalar(pScale);
        gazeMat.color.setHex(f.gaze.valid ? 0x34d399 : 0x64748b);
        gazeMat.opacity = f.gaze.valid ? 0.18 : 0.05;

        // EEG electrode pulse
        f.eeg.samples_64hz.forEach((chArr, idx) => {
          const val = chArr.length ? Math.abs(chArr[chArr.length - 1]) : 0;
          const mat = eegSpheres[idx].material as THREE.MeshStandardMaterial;
          mat.emissiveIntensity = f.eeg.enabled ? 0.3 + Math.min(1.5, val * 1.4) : 0.05;
        });

        // Speakers on 2.2 m arc
        const active = f.aad.active_spk;
        f.audio.est_az_deg.slice(0, 2).forEach((azDeg, k) => {
          const rad = THREE.MathUtils.degToRad(azDeg);
          const x = 2.2 * Math.sin(rad);
          const z = 2.2 * Math.cos(rad);
          spkNodes[k].grp.position.set(x, 0.0, z);
          const rms = f.audio.spk_rms[k] ?? 0.02;
          const ringScale = 1.0 + Math.min(1.4, rms * 14.0);
          spkNodes[k].ring.scale.setScalar(ringScale);
          const coreMat = spkNodes[k].core.material as THREE.MeshStandardMaterial;
          coreMat.emissiveIntensity = k === active ? 0.85 : 0.18;
          spkNodes[k].core.scale.setScalar(k === active ? 1.18 : 0.92);
        });

        // Attention beam
        const actAz = THREE.MathUtils.degToRad(f.audio.est_az_deg[active] ?? 0);
        const posArr = beamGeo.attributes.position as THREE.BufferAttribute;
        posArr.setXYZ(0, 0, 0.05, 0.25);
        posArr.setXYZ(1, 2.2 * Math.sin(actAz), 0.0, 2.2 * Math.cos(actAz));
        posArr.needsUpdate = true;

        const nowMs = performance.now();
        if (nowMs - lastHud > 100) {
          lastHud = nowMs;
          setHudText(
            `Head [${yaw.toFixed(1)}°, ${pitch.toFixed(1)}°, ${roll.toFixed(1)}°] | Gaze [${f.gaze.az_deg.toFixed(1)}°, ${f.gaze.el_deg.toFixed(1)}°] | Locked: Spk ${active + 1}`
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
        {(["shoulder", "top", "front"] as const).map((p) => (
          <button
            key={p}
            className={`btn ${camPreset === p ? "active" : ""}`}
            onClick={() => setCamPreset(p)}
          >
            {p === "shoulder" ? "Over-Shoulder" : p === "top" ? "Top Radar" : "Front"}
          </button>
        ))}
      </div>
      <div className="scene-stats">{hudText}</div>
    </div>
  );
};
