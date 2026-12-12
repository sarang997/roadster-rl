import * as T from "three";
import type { RoadsterConfig, RoadsterFrame } from "./roadsterTypes";

const wheelNames = ["FL", "FR", "RL", "RR"];
type Rig = { carrier: T.Group; rotor: T.Group; rest: number };
const rigs = new WeakMap<T.Group, Rig[]>();

export function poseRoadster(car: T.Group, frame: RoadsterFrame) {
  rigs.get(car)?.forEach(({ carrier, rotor, rest }, i) => {
    carrier.position.y = rest + (frame.suspension?.[i] ?? 0);
    carrier.rotation.y = -(frame.steer?.[i] ?? 0);
    rotor.rotation.z = -(frame.wheel_angle?.[i] ?? 0);
  });
}

/** Original exterior, in metres. Body axes are X forward, Y up and Z right. */
export function buildRoadster(c: RoadsterConfig) {
  const car = new T.Group();
  const paint = new T.MeshPhysicalMaterial({
    color: 0xeeeae3,
    metalness: 0.42,
    roughness: 0.21,
    clearcoat: 1,
  });
  const glass = new T.MeshPhysicalMaterial({
    color: 0x362c27,
    metalness: 0.68,
    roughness: 0.1,
    clearcoat: 1,
  });
  const black = new T.MeshStandardMaterial({
    color: 0x181b20,
    roughness: 0.37,
    metalness: 0.52,
  });
  const tire = new T.MeshStandardMaterial({ color: 0x19191a, roughness: 0.86 });
  const silver = new T.MeshStandardMaterial({
    color: 0xb9bbbc,
    roughness: 0.24,
    metalness: 0.84,
  });
  const brake = new T.MeshStandardMaterial({
    color: 0xa43a28,
    metalness: 0.42,
    roughness: 0.35,
  });
  const led = new T.MeshStandardMaterial({
    color: 0xf4ffff,
    emissive: 0xc6ecff,
    emissiveIntensity: 2,
  });
  const tail = new T.MeshStandardMaterial({
    color: 0xfa2b27,
    emissive: 0xff1814,
    emissiveIntensity: 2,
  });
  const vec = (x: number, y: number, z: number) => new T.Vector3(x, y, z);
  function mesh(g: T.BufferGeometry, m: T.Material, parent: T.Object3D = car) {
    const o = new T.Mesh(g, m);
    o.castShadow = true;
    o.receiveShadow = true;
    parent.add(o);
    return o;
  }
  function strip(
    points: T.Vector3[],
    radius: number,
    mat: T.Material,
    parent: T.Object3D = car,
  ) {
    return mesh(
      new T.TubeGeometry(
        new T.CatmullRomCurve3(points),
        Math.max(8, points.length * 4),
        radius,
        8,
        false,
      ),
      mat,
      parent,
    );
  }
  function profile(
    stations: number[][],
    ring: (v: number[]) => number[][],
    mat: T.Material,
  ) {
    const p: number[] = [],
      idx: number[] = [];
    let count = 0;
    // Smooth station interpolation while preserving crease lines across the hood and shoulders.
    for (let i = 0; i <= 144; i++) {
      const x = T.MathUtils.lerp(stations[0][0], stations.at(-1)![0], i / 144);
      let k = 0;
      while (k < stations.length - 2 && stations[k + 1][0] < x) k++;
      const a = stations[k],
        b = stations[k + 1],
        t = (x - a[0]) / (b[0] - a[0]),
        v = [x];
      for (let j = 1; j < a.length; j++) {
        const prev = stations[Math.max(0, k - 1)],
          next = stations[Math.min(stations.length - 1, k + 2)];
        const d1 = (b[j] - prev[j]) / (b[0] - prev[0]),
          d2 = (next[j] - a[j]) / (next[0] - a[0]);
        v.push(
          (1 - t) * a[j] +
            t * b[j] +
            t *
              (1 - t) *
              ((1 - t) * (d1 * (b[0] - a[0]) - (b[j] - a[j])) +
                t * (b[j] - a[j] - d2 * (b[0] - a[0]))),
        );
      }
      const r = ring(v);
      count = r.length;
      for (const [y, z] of r)
        p.push(
          (x * c.length) / 4.65,
          (y * c.height) / 1.12,
          (z * c.width) / 2.02,
        );
      if (i)
        for (let j = 0; j < count; j++) {
          const a = (i - 1) * count + j,
            b = (i - 1) * count + ((j + 1) % count);
          idx.push(a, b, a + count, b, b + count, a + count);
        }
    }
    for (const end of [0, 144]) {
      const start = end * count,
        mid = p.length / 3;
      const center = vec(0, 0, 0);
      for (let j = 0; j < count; j++)
        center.add(
          vec(
            ...(p.slice((start + j) * 3, (start + j) * 3 + 3) as [
              number,
              number,
              number,
            ]),
          ),
        );
      p.push(...center.multiplyScalar(1 / count).toArray());
      for (let j = 0; j < count; j++) {
        const a = start + j,
          b = start + ((j + 1) % count);
        idx.push(mid, end ? a : b, end ? b : a);
      }
    }
    const g = new T.BufferGeometry();
    g.setAttribute("position", new T.Float32BufferAttribute(p, 3));
    g.setIndex(idx);
    g.computeVertexNormals();
    return mesh(g, mat);
  }
  // Each side wraps inward at the arch lip; the centre undertray stays continuous.
  profile(
    [
      [-2.3, 0.83, 0.18, 0.2],
      [-2.02, 0.96, 0.26, 0.29],
      [-1.42, 1.01, 0.3, 0.34],
      [-0.72, 0.96, 0.23, 0.24],
      [0.26, 0.935, 0.22, 0.2],
      [1.35, 1, 0.27, 0.16],
      [1.93, 0.955, 0.135, 0.07],
      [2.32, 0.82, -0.03, -0.055],
    ],
    ([x, w, belt, deck]) => {
      const dx = Math.min(
        ...[-1, 1].map((s) =>
          Math.abs((x * c.length) / 4.65 - (s * c.wheelbase) / 2),
        ),
      );
      const rr = c.wheel_radius + 0.075;
      const arch =
        dx < rr
          ? ((-c.cg_height + c.wheel_radius + Math.sqrt(rr * rr - dx * dx)) *
              1.12) /
            c.height
          : -0.31;
      const low = Math.max(-0.31, arch),
        shoulder = Math.max(belt, low + 0.026);
      const half = [
        [-0.32, 0.6],
        [low, 0.91 * w],
        [low + 0.012, 0.99 * w],
        [shoulder, w],
        [shoulder + 0.025, 0.91 * w],
        [deck + 0.026, 0.67 * w],
        [deck, 0.48 * w],
      ];
      return [...half.map(([y, z]) => [y, -z]), ...half.reverse()];
    },
    paint,
  );
  profile(
    [
      [-1.65, 0.61, 0.27, 0.295],
      [-1.23, 0.69, 0.27, 0.38],
      [-0.73, 0.765, 0.265, 0.545],
      [-0.32, 0.78, 0.255, 0.595],
      [0.12, 0.77, 0.24, 0.585],
      [0.51, 0.73, 0.22, 0.5],
      [1.16, 0.63, 0.18, 0.216],
    ],
    ([, w, b, t]) => [
      [b, -w],
      [b + 0.018, -w],
      [t - 0.032, -w * 0.81],
      [t, -w * 0.61],
      [t + 0.008, 0],
      [t, w * 0.61],
      [t - 0.032, w * 0.81],
      [b + 0.018, w],
      [b, w],
    ],
    glass,
  );
  for (const sign of [-1, 1]) {
    strip(
      [
        vec(-1.58, 0.29, sign * 0.63),
        vec(-0.74, 0.54, sign * 0.625),
        vec(-0.29, 0.593, sign * 0.59),
        vec(0.16, 0.58, sign * 0.59),
        vec(0.55, 0.48, sign * 0.6),
        vec(1.14, 0.215, sign * 0.63),
      ],
      0.021,
      paint,
    );
    strip(
      [
        vec(-1.54, 0.28, sign * 0.64),
        vec(-0.76, 0.268, sign * 0.755),
        vec(0.15, 0.23, sign * 0.77),
        vec(1.13, 0.19, sign * 0.64),
      ],
      0.016,
      black,
    );
    strip(
      [
        vec(-0.63, 0.26, sign * 0.77),
        vec(-0.52, 0.4, sign * 0.7),
        vec(-0.42, 0.57, sign * 0.63),
      ],
      0.015,
      black,
    );
    strip(
      [
        vec(-0.93, -0.252, sign * 0.93),
        vec(-0.42, -0.3, sign * 0.95),
        vec(0.32, -0.29, sign * 0.94),
        vec(0.94, -0.24, sign * 0.94),
      ],
      0.043,
      black,
    );
    strip(
      [
        vec(-0.91, 0.22, sign * 0.965),
        vec(-0.79, 0.12, sign * 0.964),
        vec(-0.66, -0.19, sign * 0.94),
        vec(0.64, -0.2, sign * 0.93),
        vec(0.81, 0.17, sign * 0.958),
      ],
      0.006,
      black,
    );
    strip(
      [
        vec(2.22, 0.012, sign * 0.66),
        vec(2.13, 0.06, sign * 0.765),
        vec(1.94, 0.135, sign * 0.9),
      ],
      0.028,
      black,
    );
    strip(
      [
        vec(2.21, 0.034, sign * 0.68),
        vec(2.12, 0.083, sign * 0.77),
        vec(1.96, 0.153, sign * 0.885),
      ],
      0.009,
      led,
    );
  }
  strip(
    [
      vec(-2.3, 0.15, -0.8),
      vec(-2.312, 0.166, -0.52),
      vec(-2.315, 0.176, 0),
      vec(-2.312, 0.166, 0.52),
      vec(-2.3, 0.15, 0.8),
    ],
    0.017,
    tail,
  );
  profile(
    [
      [-2.3, 0.82, -0.25, -0.12],
      [-2.17, 0.88, -0.29, -0.21],
      [-1.88, 0.79, -0.31, -0.26],
    ],
    ([, w, b, t]) => [
      [b, -w],
      [t, -w],
      [t, w],
      [b, w],
    ],
    black,
  );
  profile(
    [
      [2.12, 0.84, -0.27, -0.16],
      [2.32, 0.83, -0.25, -0.15],
      [2.35, 0.79, -0.235, -0.215],
    ],
    ([, w, b, t]) => [
      [b, -w],
      [t, -w],
      [t, w],
      [b, w],
    ],
    black,
  );
  const rig: Rig[] = [];
  for (let i = 0; i < 4; i++) {
    const sign = i % 2 ? 1 : -1,
      r = c.wheel_radius;
    const carrier = new T.Group(),
      rotor = new T.Group();
    carrier.name = "Carrier_" + wheelNames[i];
    rotor.name = "Rotor_" + wheelNames[i];
    carrier.position.set(
      ((i < 2 ? 1 : -1) * c.wheelbase) / 2,
      r - c.cg_height,
      (sign * c.track) / 2,
    );
    car.add(carrier);
    carrier.add(rotor);
    rig.push({ carrier, rotor, rest: carrier.position.y });
    // Revolved tire section with rounded shoulders and circumferential tread channels.
    const section = [
      [0.74, -0.104],
      [0.83, -0.127],
      [0.92, -0.123],
      [0.978, -0.107],
      [1, -0.078],
      [1, -0.059],
      [0.989, -0.055],
      [1, -0.051],
      [1, -0.021],
      [0.985, -0.017],
      [1, -0.013],
      [1, 0.013],
      [0.985, 0.017],
      [1, 0.021],
      [1, 0.051],
      [0.989, 0.055],
      [1, 0.059],
      [1, 0.078],
      [0.978, 0.107],
      [0.92, 0.123],
      [0.83, 0.127],
      [0.74, 0.104],
      [0.74, -0.104],
    ];
    mesh(
      new T.LatheGeometry(
        section.map(([rad, y]) => new T.Vector2(rad * r, y)),
        64,
      ),
      tire,
      rotor,
    ).rotation.x = Math.PI / 2;
    for (const [rad, tube, z, mat] of [
      [0.755, 0.019, 0.117, silver],
      [0.81, 0.003, 0.126, tire],
    ] as const) {
      mesh(new T.TorusGeometry(rad * r, tube, 8, 64), mat, rotor).position.z =
        sign * z;
    }
    const disc = mesh(
      new T.CylinderGeometry(0.66 * r, 0.66 * r, 0.03, 48),
      black,
      rotor,
    );
    disc.rotation.x = Math.PI / 2;
    disc.position.z = sign * 0.052;
    for (let j = 0; j < 5; j++)
      for (const branch of [-1, 1]) {
        const pts = [
          [0.14, 0, 0.141],
          [0.43, 0.005, 0.115],
          [0.75, 0.15 * branch, 0.12],
        ].map(([rad, offset, z]) => {
          const theta = (j * 2 * Math.PI) / 5 + 0.22 + offset;
          return vec(
            r * rad * Math.cos(theta),
            r * rad * Math.sin(theta),
            sign * z,
          );
        });
        strip(pts, 0.014, silver, rotor);
      }
    const hub = mesh(
      new T.CylinderGeometry(0.064, 0.068, 0.045, 24),
      silver,
      rotor,
    );
    hub.rotation.x = Math.PI / 2;
    hub.position.z = sign * 0.126;
    const valve = mesh(new T.SphereGeometry(0.012, 8, 6), black, rotor);
    valve.position.set(0.21, 0.12, sign * 0.137);
    const caliper = mesh(
      new T.BoxGeometry(0.071, 0.132, 0.042),
      brake,
      carrier,
    );
    caliper.position.set(-0.18, 0.07, sign * 0.083);
  }
  rigs.set(car, rig);
  return car;
}
