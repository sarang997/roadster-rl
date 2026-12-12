import * as T from "three";
import type { RoadsterConfig, RoadsterFrame } from "./roadsterTypes";

// Normalized outputs in the simulator's body axes. Older captures have
// regulated pressure until exhaustion but no partial final-step telemetry.
export function jetLevels(f: RoadsterFrame) {
  const scale = f.jet_scale ?? (f.gas > 0 ? 1 : 0);
  return f.action.slice(4, 9).map((value, i) => {
    if ((i === 0 && !f.config.lift_force) || (i === 4 && !f.config.boost_force))
      return 0;
    return T.MathUtils.clamp(value * scale, -1, 1);
  });
}

// Same force and torque allocation as Vehicle._integrate. jetLevels already
// accounts for partial delivery on the final interval before an empty tank.
export function gasFlow(f: RoadsterFrame, levels = jetLevels(f)) {
  const [lift, roll, yaw, pitch, boost] = levels;
  const c = f.config;
  const linear =
    (lift * c.lift_force + boost * c.boost_force) / c.exhaust_velocity;
  const attitude =
    ((Math.abs(roll) + Math.abs(yaw) + Math.abs(pitch)) * c.control_torque) /
    (1.2 * c.exhaust_velocity);
  return { linear, attitude, total: linear + attitude };
}

export function createVapor(scene: T.Scene, c: RoadsterConfig) {
  const jets: {
    origin: T.Vector3;
    axis: T.Vector3;
    channel: number;
    sign: number;
    carry: number;
  }[] = [];
  function nozzle(
    x: number,
    y: number,
    z: number,
    dx: number,
    dy: number,
    dz: number,
    channel: number,
    sign = 1,
  ) {
    jets.push({
      origin: new T.Vector3(
        (x * c.length) / 4.65,
        (y * c.height) / 1.12,
        (z * c.width) / 2.02,
      ),
      axis: new T.Vector3(dx, dy, dz),
      channel,
      sign,
      carry: 0,
    });
  }
  // The model applies a net force and torque. Paired opposing exhausts
  // depict each pure torque without suggesting a lateral translation.
  for (const side of [-1, 1]) {
    nozzle(-2.32, -0.08, side * 0.52, -1, 0, 0, 4);
    for (const end of [-1, 1]) {
      nozzle(end * 1.04, -0.33, side * 0.55, 0, -1, 0, 0);
      nozzle(end * 1.85, 0.015, side * 0.98, 0, 0, side, 2, end * side);
      nozzle(0, side > 0 ? 0.28 : -0.31, end * 0.91, 0, side, 0, 1, end * side);
      nozzle(
        end * 1.94,
        side > 0 ? (end > 0 ? 0.1 : 0.31) : -0.32,
        0,
        0,
        side,
        0,
        3,
        -end * side,
      );
    }
  }
  // One instanced draw for both the fast jet and the slower entrained mist.
  const capacity = 4800;
  const cloud = Array.from({ length: capacity }, () => ({
    p: new T.Vector3(),
    v: new T.Vector3(),
    age: 1,
    life: 0,
    power: 0,
    seed: 0,
    spread: 0,
    wall: false,
  }));
  const buffer = (n: number) =>
    new T.InstancedBufferAttribute(new Float32Array(capacity * n), n).setUsage(
      T.DynamicDrawUsage,
    );
  const positions = buffer(3),
    data = buffer(4),
    motion = buffer(3);
  const quad = new T.PlaneGeometry(1, 1);
  const geo = new T.InstancedBufferGeometry();
  geo.setIndex(quad.index);
  geo.setAttribute("position", quad.attributes.position);
  geo.setAttribute("center", positions);
  geo.setAttribute("vapor", data);
  geo.setAttribute("flow", motion);
  geo.instanceCount = 0;
  // Tileable noise shared by all puffs. Sample at several frequencies so
  // edges break into wisps without a per-pixel procedural noise loop.
  let seed = 1;
  const random = () => {
    seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
    return seed / 4294967296;
  };
  const noise = new T.DataTexture(
    Uint8Array.from({ length: 128 * 128 }, () => random() * 256),
    128,
    128,
    T.RedFormat,
  );
  noise.wrapS = noise.wrapT = T.RepeatWrapping;
  noise.magFilter = T.LinearFilter;
  noise.minFilter = T.LinearMipmapLinearFilter;
  noise.generateMipmaps = true;
  noise.needsUpdate = true;
  const mat = new T.ShaderMaterial({
    transparent: true,
    depthWrite: false,
    uniforms: { carView: { value: new T.Vector3() }, grain: { value: noise } },
    vertexShader: `
      uniform vec3 carView;
      varying float veil;
      attribute vec3 center;
      attribute vec3 flow;
      attribute vec4 vapor;
      varying vec2 xy;
      varying vec3 state;
      varying float altitude;
      void main(){
        xy=position.xy*2.;
        state=vapor.yzw;
        vec4 view=modelViewMatrix*vec4(center,1.);
        // Leave a soft window through nearby foreground mist for the car.
        vec3 rel=(modelViewMatrix*vec4(center-carView,0.)).xyz;
        veil=mix(1.,.09,smoothstep(-.3,1.,rel.z)*(1.-smoothstep(1.35,3.1,length(rel.xy))));
        vec2 velocity=(modelViewMatrix*vec4(flow,0.)).xy;
        float speed=length(velocity);
        vec2 along=speed>.001?velocity/speed:vec2(1.,0.);
        vec2 across=vec2(-along.y,along.x);
        float stretch=min(.65,speed*.026)*(1.-smoothstep(.0,.31,state.x));
        vec2 offset=along*position.x*(vapor.x+stretch)+across*position.y*vapor.x;
        altitude=center.y+dot(offset,viewMatrix[1].xy);
        view.xy+=offset;
        gl_Position=projectionMatrix*view;
      }`,
    fragmentShader: `
      uniform sampler2D grain; varying float veil;
      varying vec2 xy;
      varying vec3 state;
      varying float altitude;
      float sampleNoise(vec2 p){return texture2D(grain,p/128.).r;}
      void main(){
        float t=state.x,power=state.y;
        float r2=dot(xy,xy);
        if(r2>=1.||altitude<=0.)discard;
        float swirl=state.z+(1.3+3.*r2)*t;
        vec2 dir=vec2(cos(swirl),sin(swirl));
        vec2 p=mat2(dir,vec2(-dir.y,dir.x))*xy*(1.5+t)+state.z;
        float eddy=sampleNoise(p+vec2(t,-t));
        float detail=sampleNoise(p*2.9+eddy+t);
        float mist=.59*eddy+.29*detail+.12*sampleNoise(p*7.3+detail);
        float core=1.-smoothstep(.0,.16,t);
        float density=smoothstep(.06,.84,1.-r2+(mist-.53)*.78)*(1.-smoothstep(.64,1.,r2));
        float alpha=veil*density*(.24+.94*mist)*(.117+.26*power)
                    *pow(1.-t,1.25)*(.78+.9*core)*smoothstep(0.,.07,altitude);
        vec3 shade=mix(vec3(.12,.19,.27),vec3(.94,.98,1.),clamp(.44+mist*.65+xy.y*.29-t*.52,0.,1.));
        gl_FragColor=vec4(mix(shade,vec3(.94,.98,1.),core),alpha);
        #include <colorspace_fragment>
      }`,
  });
  mat.addEventListener("dispose", () => noise.dispose());
  const mesh = new T.Mesh(geo, mat);
  mesh.frustumCulled = false;
  mesh.renderOrder = 3;
  scene.add(mesh);
  let cursor = 0,
    previous: RoadsterFrame | undefined;
  const origin = new T.Vector3(),
    axis = new T.Vector3(),
    q = new T.Quaternion(),
    startQ = new T.Quaternion();
  const carP = new T.Vector3(),
    startP = new T.Vector3(),
    carQ = new T.Quaternion();
  const normal = new T.Vector3(),
    tangent = new T.Vector3(),
    sideways = new T.Vector3();
  const spin = new T.Vector3(),
    outletSpeed = new T.Vector3();
  const rampArc = (c.ramp_angle * Math.PI) / 180;
  function deflect(puff: (typeof cloud)[number]) {
    const { p, v } = puff;
    let clearance = p.y;
    normal.set(0, 1, 0);
    const x = p.x - c.ramp_start,
      y = p.y - c.ramp_radius;
    if (Math.abs(p.z) < c.ramp_width * 0.5 && (x >= 0 || rampArc > Math.PI)) {
      const radius = Math.sqrt(x * x + y * y),
        gap = c.ramp_radius - radius;
      if (radius > 0.01 && gap < clearance && gap > -0.6) {
        const angle = Math.atan2(x, -y);
        if ((angle < 0 ? angle + 2 * Math.PI : angle) <= rampArc) {
          clearance = gap;
          normal.set(-x / radius, -y / radius, 0);
        }
      }
    }
    if (clearance >= 0.065) return;
    p.addScaledVector(normal, 0.065 - clearance);
    const impact = -v.dot(normal);
    if (impact <= 0) return;
    // Redirect the jet into a radial sheet. Keep its tangential momentum.
    v.addScaledVector(normal, impact * 1.035);
    if (!puff.wall) {
      puff.wall = true;
      tangent.set(-normal.y, normal.x, 0);
      sideways.crossVectors(normal, tangent);
      v.addScaledVector(tangent, 0.66 * impact * Math.cos(puff.seed));
      v.addScaledVector(sideways, 0.66 * impact * Math.sin(puff.seed));
    }
  }
  function advance(dt: number, time: number) {
    const drag = Math.exp(-4.5 * dt),
      surfaceDrag = Math.exp(-3.6 * dt);
    for (const puff of cloud) {
      if (puff.age >= puff.life) continue;
      puff.age += dt;
      const { p, v } = puff;
      p.addScaledVector(v, dt);
      v.multiplyScalar(puff.wall ? surfaceDrag : drag);
      // Neighbouring puffs roll together as the fast exhaust slows down.
      const mix = Math.min(1, puff.age * 6) * dt;
      v.x += mix * (2.3 * Math.sin(p.z * 3.1 + time * 2.5) + 0.65);
      v.z += mix * (2.6 * Math.cos(p.x * 2.7 - time * 2.1) + 0.8);
      v.y += mix * (1.9 * Math.sin(p.x * 2.7 + p.z * 2.3 - time * 2.4) + 1.28);
      deflect(puff);
    }
  }
  return (f: RoadsterFrame, detail: number) => {
    mat.uniforms.carView.value.fromArray(f.position);
    const before = previous ?? f,
      dt = f.time - before.time;
    previous = f;
    if (dt === 0) return;
    if (dt < 0 || dt > 0.5) {
      for (const p of cloud) p.life = 0;
      for (const jet of jets) jet.carry = 0;
      geo.instanceCount = 0;
      cursor = 0;
      seed = 1;
      if (dt < 0) return;
    }
    // Work in replay seconds, independent of display frame rate.
    const jump = dt > 0.5,
      span = jump ? 0.025 : dt,
      steps = Math.min(12, Math.ceil(span * [60, 90, 120][detail]));
    const density = [0.38, 0.68, 1][detail];
    const levels = jetLevels(f);
    carP.fromArray(f.position);
    carQ.fromArray(f.quaternion);
    startP.fromArray(before.position);
    startQ.fromArray(before.quaternion);
    for (let n = 1; n <= steps; n++) {
      const a = jump ? 1 : n / steps,
        step = span / steps;
      advance(step, f.time - span + n * step);
      q.slerpQuaternions(startQ, carQ, a);
      spin.fromArray(f.angular_velocity).applyQuaternion(q);
      for (const jet of jets) {
        const i = jet.channel;
        const power = levels[i] * jet.sign;
        if (power < 0.01) continue;
        const main = i === 0 || i === 4;
        const strength = Math.sqrt(power);
        jet.carry += step * density * (39 + (main ? 176 : 127) * strength);
        if (jet.carry < 1) continue;
        axis.copy(jet.axis).applyQuaternion(q);
        origin.copy(jet.origin).applyQuaternion(q);
        outletSpeed.crossVectors(spin, origin);
        origin.addScaledVector(startP, 1 - a).addScaledVector(carP, a);
        while (jet.carry >= 1) {
          jet.carry--;
          const puff = cloud[cursor++ % capacity];
          const fringe = random() < 0.32;
          puff.power =
            Math.min(1, power / Math.sqrt(density)) *
            (fringe ? 0.62 : 1) *
            (main ? 1 : 0.83);
          puff.life =
            (1.1 + 1.6 * strength + 0.58 * random()) *
            (main ? 1 : 0.86) *
            [0.56, 0.76, 1][detail];
          puff.age = 0;
          puff.seed = random() * 100;
          puff.wall = false;
          puff.spread =
            (1.18 + 1.96 * strength) * (fringe ? 1.28 : 0.9) * (main ? 1 : 0.8);
          const speed =
            (5 + strength * (main ? 20 : 13)) *
            (fringe ? 0.56 + 0.25 * random() : 0.9 + 0.18 * random());
          puff.p.copy(origin).addScaledVector(axis, random() * speed * step);
          puff.v
            .fromArray(f.velocity)
            .add(outletSpeed)
            .addScaledVector(axis, speed);
          const cone = speed * (fringe ? 0.56 : 0.17);
          puff.v.x += (random() - 0.5) * cone;
          puff.v.y += (random() - 0.5) * cone;
          puff.v.z += (random() - 0.5) * cone;
          deflect(puff);
        }
      }
    }
    let count = 0;
    for (const puff of cloud) {
      if (puff.age >= puff.life) continue;
      const t = puff.age / puff.life;
      if (t > 0.91) continue;
      const width =
        0.105 +
        0.09 * puff.power +
        puff.spread * (1 - Math.exp(-3.35 * t)) * (puff.wall ? 1.18 : 1);
      positions.setXYZ(count, puff.p.x, puff.p.y, puff.p.z);
      motion.setXYZ(count, puff.v.x, puff.v.y, puff.v.z);
      data.setXYZW(count++, width, t, puff.power, puff.seed);
    }
    geo.instanceCount = count;
    for (const attr of [positions, motion, data]) {
      attr.clearUpdateRanges();
      if (count) attr.addUpdateRange(0, count * attr.itemSize);
      attr.needsUpdate = true;
    }
  };
}
