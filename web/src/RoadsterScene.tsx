import { useEffect, useRef } from "react";
import * as T from "three";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";
import { RoomEnvironment } from "three/examples/jsm/environments/RoomEnvironment.js";
import { createVapor } from "./roadsterVapor";
import { buildRoadster, poseRoadster } from "./roadsterModel";
import type { RoadsterConfig, RoadsterFrame } from "./roadsterTypes";

export default function RoadsterScene({
  config,
  frame,
  camera,
  trail,
  onCanvas,
  padDistance,
  quality,
  training,
  recording,
}: {
  quality: string;
  training: boolean;
  recording: boolean;
  padDistance: number;
  config: RoadsterConfig;
  frame: RoadsterFrame | null;
  camera: string;
  trail: boolean;
  onCanvas?: (canvas: HTMLCanvasElement | null) => void;
}) {
  const detail =
    quality === "performance"
      ? 0
      : quality === "auto" && training && !recording
        ? 1
        : 2;
  const host = useRef<HTMLDivElement>(null);
  const live = useRef({ frame, camera, trail, detail });
  live.current = { frame, camera, trail, detail };
  useEffect(() => {
    if (!host.current) return;
    const el = host.current,
      scene = new T.Scene();
    scene.background = new T.Color("#18242e");
    scene.fog = new T.FogExp2("#24323d", 0.0035);
    const renderer = new T.WebGLRenderer({
      antialias: true,
      preserveDrawingBuffer: true,
    });
    renderer.shadowMap.enabled = true;
    renderer.shadowMap.type = T.PCFSoftShadowMap;
    renderer.toneMapping = T.ACESFilmicToneMapping;
    renderer.toneMappingExposure = 0.95;
    el.appendChild(renderer.domElement);
    onCanvas?.(renderer.domElement);
    const cam = new T.PerspectiveCamera(43, 1, 0.1, 1400);
    cam.position.set(10, 5, 12);
    const orbit = new OrbitControls(cam, renderer.domElement);
    orbit.target.set(0, 0.6, 0);
    orbit.enableDamping = true;
    orbit.maxPolarAngle = Math.PI * 0.49;
    orbit.minDistance = 4;
    orbit.maxDistance = 130;
    const pmrem = new T.PMREMGenerator(renderer);
    const room = new RoomEnvironment();
    const env = pmrem.fromScene(room, 0.04);
    scene.environment = env.texture;
    room.dispose();
    scene.add(new T.HemisphereLight(0xb9dcff, 0x333b3e, 1.5));
    const sun = new T.DirectionalLight(0xfff0d6, 2.7);
    sun.position.set(-15, 45, 18);
    sun.castShadow = true;
    sun.shadow.mapSize.set(2048, 2048);
    Object.assign(sun.shadow.camera, {
      left: -70,
      right: 70,
      top: 65,
      bottom: -65,
      near: 1,
      far: 160,
    });
    sun.shadow.bias = -0.00015;
    sun.shadow.normalBias = 0.04;
    scene.add(sun);
    const rim = new T.DirectionalLight(0x84c8ff, 2);
    rim.position.set(20, 15, -30);
    scene.add(rim);
    const ground = new T.Mesh(
      new T.PlaneGeometry(1200, 1200),
      new T.MeshStandardMaterial({ color: 0x303a40, roughness: 0.95 }),
    );
    ground.rotation.x = -Math.PI / 2;
    ground.position.y = -0.13;
    ground.receiveShadow = true;
    scene.add(ground);
    const concrete = new T.MeshStandardMaterial({
      color: 0x263238,
      roughness: 0.85,
      metalness: 0.08,
    });
    const metal = new T.MeshStandardMaterial({
      color: 0x384550,
      metalness: 0.7,
      roughness: 0.4,
    });
    function box(size: number[], p: number[], mat: T.Material) {
      const m = new T.Mesh(
        new T.BoxGeometry(...(size as [number, number, number])),
        mat,
      );
      m.position.set(...(p as [number, number, number]));
      m.castShadow = true;
      m.receiveShadow = true;
      scene.add(m);
      return m;
    }
    box([90, 0.12, 26], [10, -0.06, 0], concrete);
    const grid = new T.GridHelper(100, 50, 0x8e999e, 0x59676e);
    grid.position.set(10, 0.005, 0);
    (grid.material as T.Material).transparent = true;
    (grid.material as T.Material).opacity = 0.25;
    scene.add(grid);
    const laneMat = new T.MeshBasicMaterial({ color: 0xa5b0ae });
    for (const z of [-4.3, 4.3])
      box([75, 0.008, 0.045], [2, 0.025, z], laneMat);
    for (let x = -25; x < 27; x += 4)
      box([1.5, 0.008, 0.055], [x, 0.03, 0], laneMat);
    const accent = new T.MeshStandardMaterial({
      color: 0xd8f99a,
      emissive: 0x90bd4c,
      emissiveIntensity: 1.2,
    });
    for (const z of [-4.8, 4.8])
      for (let x = -28; x < 28; x += 4)
        box([0.6, 0.04, 0.1], [x, 0.055, z], accent);
    const R = config.ramp_radius,
      A = (config.ramp_angle * Math.PI) / 180,
      start = config.ramp_start,
      width = config.ramp_width;
    const vertices: number[] = [],
      indices: number[] = [];
    for (let i = 0; i <= 160; i++) {
      const a = (i / 160) * A;
      for (const z of [-width / 2, width / 2])
        vertices.push(start + R * Math.sin(a), R * (1 - Math.cos(a)), z);
      if (i < 160) {
        const k = i * 2;
        indices.push(k, k + 2, k + 1, k + 1, k + 2, k + 3);
      }
    }
    const geom = new T.BufferGeometry();
    geom.setAttribute("position", new T.Float32BufferAttribute(vertices, 3));
    geom.setIndex(indices);
    geom.computeVertexNormals();
    const ramp = new T.Mesh(
      geom,
      new T.MeshStandardMaterial({
        color: 0x96a0a5,
        metalness: 0.55,
        roughness: 0.42,
        side: T.DoubleSide,
      }),
    );
    ramp.castShadow = true;
    ramp.receiveShadow = true;
    scene.add(ramp);
    // Match the physical 14 cm deck at the sides and the release lip.
    const shell: number[] = [],
      faces: number[] = [];
    for (let i = 0; i <= 160; i++) {
      const a = (i / 160) * A;
      for (const r of [R, R + 0.14])
        for (const z of [-width / 2, width / 2])
          shell.push(start + r * Math.sin(a), R - r * Math.cos(a), z);
      const k = 4 * i;
      if (i < 160)
        for (const [u, v] of [
          [0, 2],
          [2, 3],
          [3, 1],
        ])
          faces.push(k + u, k + v, k + u + 4, k + v, k + v + 4, k + u + 4);
      if (i === 0 || i === 160)
        faces.push(k, k + 1, k + 2, k + 1, k + 3, k + 2);
    }
    const backing = new T.BufferGeometry();
    backing.setAttribute("position", new T.Float32BufferAttribute(shell, 3));
    backing.setIndex(faces);
    backing.computeVertexNormals();
    const deck = new T.Mesh(
      backing,
      new T.MeshStandardMaterial({
        color: 0x566777,
        metalness: 0.5,
        roughness: 0.45,
        side: T.DoubleSide,
      }),
    );
    deck.castShadow = true;
    deck.receiveShadow = true;
    scene.add(deck);
    function beam(a: T.Vector3, b: T.Vector3, r = 0.075) {
      const delta = b.clone().sub(a);
      const m = new T.Mesh(
        new T.CylinderGeometry(r, r, delta.length(), 8),
        metal,
      );
      m.position.copy(a).add(b).multiplyScalar(0.5);
      m.quaternion.setFromUnitVectors(
        new T.Vector3(0, 1, 0),
        delta.normalize(),
      );
      m.castShadow = true;
      scene.add(m);
    }
    for (const z of [-width / 2 - 0.25, width / 2 + 0.25]) {
      const curve: T.Vector3[] = [];
      for (let i = 0; i <= 100; i++) {
        const a = (i / 100) * A;
        curve.push(
          new T.Vector3(
            start + (R + 0.15) * Math.sin(a),
            R - (R + 0.15) * Math.cos(a),
            z,
          ),
        );
      }
      const rail = new T.Mesh(
        new T.TubeGeometry(new T.CatmullRomCurve3(curve), 100, 0.1, 8, false),
        metal,
      );
      scene.add(rail);
      const line = curve.map(
        (p) =>
          new T.Vector3(
            start + (p.x - start) * ((R - 0.025) / (R + 0.15)),
            R + (p.y - R) * ((R - 0.025) / (R + 0.15)),
            Math.sign(z) * (width / 2 - 0.055),
          ),
      );
      scene.add(
        new T.Mesh(
          new T.TubeGeometry(
            new T.CatmullRomCurve3(line),
            100,
            0.024,
            6,
            false,
          ),
          accent,
        ),
      );
      for (let i = 2; i <= 12; i++) {
        const a = (i / 12) * A,
          p = new T.Vector3(
            start + (R + 0.25) * Math.sin(a),
            R - (R + 0.25) * Math.cos(a),
            z,
          );
        beam(p, new T.Vector3(start + R + 3, 0.05, z), 0.08);
      }
      beam(
        new T.Vector3(start - 2, 0.1, z),
        new T.Vector3(start + R + 4, 0.1, z),
        0.15,
      );
    }
    for (let i = 1; i < 14; i++) {
      const a = (i / 14) * A;
      beam(
        new T.Vector3(
          start + (R + 0.12) * Math.sin(a),
          R - (R + 0.12) * Math.cos(a),
          -width / 2,
        ),
        new T.Vector3(
          start + (R + 0.12) * Math.sin(a),
          R - (R + 0.12) * Math.cos(a),
          width / 2,
        ),
        0.06,
      );
    }
    function label(text: string, pos: T.Vector3, size: number, flat = false) {
      const canvas = document.createElement("canvas");
      canvas.width = 1024;
      canvas.height = 256;
      const ctx = canvas.getContext("2d")!;
      ctx.font = "500 72px sans-serif";
      ctx.fillStyle = "#dce3d9";
      ctx.textAlign = "center";
      ctx.fillText(text, 512, 150);
      const tex = new T.CanvasTexture(canvas);
      tex.colorSpace = T.SRGBColorSpace;
      const m = new T.Mesh(
        new T.PlaneGeometry(size, size / 4),
        new T.MeshBasicMaterial({
          map: tex,
          transparent: true,
          depthWrite: false,
          side: T.DoubleSide,
        }),
      );
      m.position.copy(pos);
      if (flat) m.rotation.x = -Math.PI / 2;
      scene.add(m);
    }
    label("R O A D S T E R", new T.Vector3(4, 0.04, -8), 17, true);
    label("01  /  FLIGHT TEST", new T.Vector3(23, 0.04, 8), 12, true);
    const padX = start - padDistance;
    const pad = new T.MeshBasicMaterial({
      color: 0xd6efad,
      side: T.DoubleSide,
    });
    for (const side of [-1, 1]) {
      box([8, 0.01, 0.075], [padX, 0.04, side * 3], pad);
      box([0.075, 0.01, 6], [padX + side * 4, 0.04, 0], pad);
    }
    // Paired road markings point along the return lane after touchdown.
    for (const side of [-1, 1])
      for (const offset of [6, 9, 12]) {
        for (const arm of [-1, 1]) {
          const stripe = box(
            [0.75, 0.008, 0.09],
            [padX - offset, 0.04, side * 2.8 + arm * 0.19],
            pad,
          );
          stripe.rotation.y = -arm * 0.55;
        }
      }
    // Distant terrain is visual only; the test pad is the collision surface.
    for (let i = 0; i < 34; i++) {
      const angle = (i / 34) * Math.PI * 2,
        rad = 260 + Math.sin(i * 13) * 30;
      const m = new T.Mesh(
        new T.ConeGeometry(65 + Math.sin(i) * 14, 9 + Math.cos(i * 2) * 5, 12),
        new T.MeshStandardMaterial({ color: 0x263640, roughness: 1 }),
      );
      m.position.set(Math.cos(angle) * rad, 0, Math.sin(angle) * rad);
      scene.add(m);
    }
    for (const x of [-30, 48])
      for (const z of [-18, 18]) {
        box([0.16, 13, 0.16], [x, 6.5, z], metal);
        box([2, 0.3, 0.5], [x, 13, z], laneMat);
        const bulb = box(
          [1.7, 0.09, 0.4],
          [x, 12.8, z],
          new T.MeshBasicMaterial({ color: 0xffebcc }),
        );
        bulb.castShadow = false;
      }
    const updateVapor = createVapor(scene, config);
    const car = buildRoadster(config);
    scene.add(car);
    car.position.y = config.cg_height;
    const trailGeo = new T.BufferGeometry(),
      capacity = 6000;
    const path = new T.BufferAttribute(
      new Float32Array(capacity * 3),
      3,
    ).setUsage(T.DynamicDrawUsage);
    trailGeo.setAttribute("position", path);
    trailGeo.setDrawRange(0, 0);
    const trailLine = new T.Line(
      trailGeo,
      new T.LineBasicMaterial({
        color: 0xd8f99a,
        transparent: true,
        opacity: 0.7,
      }),
    );
    trailLine.frustumCulled = false;
    scene.add(trailLine);
    let count = 0,
      lastDetail = -1,
      dirty = true;
    orbit.addEventListener("change", () => {
      dirty = true;
    });
    function setDetail(level: number) {
      lastDetail = level;
      dirty = true;
      renderer.setPixelRatio(Math.min(devicePixelRatio, [1, 1.25, 2][level]));
      renderer.shadowMap.enabled = level !== 0;
      const size = level === 2 ? 2048 : 1024;
      if (sun.shadow.mapSize.x !== size) {
        sun.shadow.mapSize.set(size, size);
        sun.shadow.map?.dispose();
        sun.shadow.map = null;
      }
      sun.shadow.autoUpdate = false;
      sun.shadow.needsUpdate = true;
    }
    let animation = 0,
      lastTime = -1,
      lastCamera = "",
      lastWall = performance.now();
    const displayP = new T.Vector3(0, config.cg_height, 0),
      displayQ = new T.Quaternion();
    const resize = new ResizeObserver(() => {
      const { width, height } = el.getBoundingClientRect();
      dirty = true;
      renderer.setSize(width, height);
      cam.aspect = width / Math.max(height, 1);
      cam.updateProjectionMatrix();
    });
    resize.observe(el);
    function animate() {
      animation = requestAnimationFrame(animate);
      const { frame: f, camera: mode, trail: showTrail } = live.current;
      const now = performance.now(),
        dt = Math.min((now - lastWall) / 1000, 0.1);
      lastWall = now;
      if (lastDetail !== live.current.detail) setDetail(live.current.detail);
      if (f && f.time !== lastTime) {
        displayP.fromArray(f.position);
        displayQ.fromArray(f.quaternion);
        car.position.copy(displayP);
        car.quaternion.copy(displayQ);
        poseRoadster(car, f);
        updateVapor(f, lastDetail);
        if (f.time < lastTime) count = 0;
        if (count === capacity) {
          path.array.copyWithin(0, capacity * 1.5);
          count = capacity / 2;
          path.clearUpdateRanges();
        } else if (showTrail && trailLine.visible) {
          path.clearUpdateRanges();
          path.addUpdateRange(count * 3, 3);
        }
        path.setXYZ(count++, displayP.x, displayP.y, displayP.z);
        if (!showTrail || !trailLine.visible) path.clearUpdateRanges();
        path.needsUpdate = true;
        trailGeo.setDrawRange(0, count);
        lastTime = f.time;
        dirty = true;
        sun.shadow.needsUpdate = true;
      }
      if (trailLine.visible !== showTrail) {
        dirty = true;
        trailLine.visible = showTrail;
        path.clearUpdateRanges();
        path.needsUpdate = true;
      }
      if (mode !== lastCamera) {
        if (mode === "overview") {
          cam.position.set(start - 30, 24, 42);
          orbit.target.set(start / 2, 8, 0);
        }
        if (mode === "inspect") {
          cam.position.copy(displayP).add(new T.Vector3(5.8, 2.4, 6.3));
          orbit.target.copy(displayP);
        }
        dirty = true;
        lastCamera = mode;
      }
      orbit.enabled = mode !== "follow";
      if (mode === "follow") {
        cam.position.copy(displayP).add(new T.Vector3(9, 5, 13));
        orbit.target.copy(displayP).add(new T.Vector3(0, 0.5, 0));
        cam.lookAt(orbit.target);
      } else orbit.update(dt);
      if (dirty) {
        renderer.render(scene, cam);
        dirty = false;
      }
    }
    animate();
    return () => {
      cancelAnimationFrame(animation);
      resize.disconnect();
      orbit.dispose();
      scene.traverse((o) => {
        if (o instanceof T.Mesh || o instanceof T.Line) {
          o.geometry.dispose();
          for (const m of Array.isArray(o.material)
            ? o.material
            : [o.material]) {
            for (const value of Object.values(m))
              if (value instanceof T.Texture) value.dispose();
            m.dispose();
          }
        }
      });
      env.dispose();
      pmrem.dispose();
      renderer.dispose();
      renderer.domElement.remove();
      onCanvas?.(null);
    };
  }, [config, onCanvas, padDistance]);
  return (
    <div
      className="rs-scene"
      ref={host}
      aria-label="Interactive 3D Roadster physics viewport"
    />
  );
}
