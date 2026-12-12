"""SI rigid-body dynamics, Y up, X forward, XYZW body-to-world quaternion.

Four compliant contact patches, friction-circle tires, surface-limited fan,
quadratic drag and a shared, depleting cold-gas impulse budget. No pose rails.
This is a tunable research surrogate, not Tesla engineering data.
"""

import math
from dataclasses import asdict, dataclass

import numpy as np

DT = 1 / 240
CONTROL_DT = 1 / 40
ACTIONS = ["drive", "steer", "brake", "fan", "lift", "roll", "yaw", "pitch", "boost"]


@dataclass
class RoadsterConfig:
    dry_mass: float = 1750
    gas_mass: float = 250
    length: float = 4.65
    width: float = 2.02
    height: float = 1.12
    wheelbase: float = 2.78
    track: float = 1.72
    cg_height: float = 0.52
    wheel_radius: float = 0.35
    drive_force: float = 22000
    motor_power: float = 800000
    fan_force: float = 42000
    lift_force: float = 52000
    boost_force: float = 24000
    control_torque: float = 9500
    exhaust_velocity: float = 500
    friction: float = 1.35
    spring: float = 240000
    damping: float = 13000
    drag_area: float = 0.68
    ramp_radius: float = 10
    ramp_angle: float = 180
    ramp_width: float = 8
    ramp_start: float = 28
    max_time: float = 25
    randomize: bool = False

    def __post_init__(self):
        bounds = {
            "dry_mass": (500, 3500),
            "gas_mass": (1, 500),
            "length": (3, 6),
            "width": (1.4, 3),
            "height": (0.7, 2),
            "wheelbase": (2, 3.5),
            "track": (1.2, 2.5),
            "cg_height": (0.35, 0.8),
            "wheel_radius": (0.25, 0.5),
            "drive_force": (1000, 60000),
            "motor_power": (100000, 2000000),
            "fan_force": (0, 100000),
            "lift_force": (0, 100000),
            "boost_force": (0, 100000),
            "control_torque": (100, 30000),
            "exhaust_velocity": (100, 1000),
            "friction": (0.3, 2.5),
            "spring": (100000, 500000),
            "damping": (5000, 30000),
            "drag_area": (0.2, 2),
            "ramp_radius": (6, 20),
            "ramp_angle": (100, 185),
            "ramp_width": (5, 15),
            "ramp_start": (20, 60),
            "max_time": (5, 60),
        }
        for key, (lo, hi) in bounds.items():
            value = getattr(self, key)
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
                or not lo <= value <= hi
            ):
                raise ValueError(f"{key} must be finite and between {lo} and {hi}")
        if not isinstance(self.randomize, bool):
            raise ValueError("randomize must be boolean")


def matrix(q):
    x, y, z, w = q
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


def cross(a, b):
    return np.array(
        [
            a[1] * b[2] - a[2] * b[1],
            a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0],
        ]
    )


class Vehicle:
    def __init__(self, config=None):
        self.c = config or RoadsterConfig()
        c = self.c
        self.p = np.array([0.0, c.cg_height, 0.0])
        self.v = np.zeros(3)
        self.q = np.array([0.0, 0.0, 0.0, 1.0])
        self.w = np.zeros(3)
        self.gas = c.gas_mass
        self.time = 0.0
        self.action = np.zeros(9)
        self.jet_scale = 0.0
        self.wheels = np.array(
            [
                [x, c.wheel_radius - c.cg_height, z]
                for x in [c.wheelbase / 2, -c.wheelbase / 2]
                for z in [-c.track / 2, c.track / 2]
            ]
        )
        self.wheel_angle = np.zeros(4)  # unwrapped radians, positive rolls forward
        self.wheel_speed = np.zeros(4)
        self.compression = np.zeros(4)
        self.wheel_steer = np.zeros(4)
        self.loads = np.zeros(4)
        self.floor_loads = np.zeros(4)
        self.floor_contact = False
        self.fan = 0.0
        self.thrust = 0.0
        self.impact = 0.0
        self.body_contact = False
        self.floor_contact = False
        self.crashed = False
        self.released = False
        self.max_angle = 0.0
        self.airtime = 0.0
        self.corners = np.array(
            [
                [x, y, z]
                for x in [-c.length * 0.44, c.length * 0.44]
                for y in [-0.27, c.height - c.cg_height]
                for z in [-c.width * 0.44, c.width * 0.44]
            ]
        )
        self.on_ramp = False
        self.inertia = np.array([0.23, 0.95, 0.87]) * c.dry_mass
        self.progress = 0.0
        self.phase = "approach"

    def _contacts(self, points, *, tire=False):
        """Distance and outward normal of the nearest floor or ramp surface.

        The driving face is the inner arc. The back face is 14 cm farther
        out. A tire approaching the side meets the rounded contact region
        around the deck edge, even before its hub crosses the boundary.
        """
        c = self.c
        d = points[:, 1].copy()
        n = np.tile([0.0, 1.0, 0.0], (len(points), 1))
        dx = points[:, 0] - c.ramp_start
        dy = points[:, 1] - c.ramp_radius
        rho = np.maximum(np.hypot(dx, dy), 1e-9)
        angle = np.arctan2(dx, -dy)
        angle = np.where(angle < 0, angle + 2 * math.pi, angle)
        rd = c.ramp_radius - rho
        half = c.ramp_width / 2
        side = np.abs(points[:, 2]) - half
        arc = angle <= math.radians(c.ramp_angle)
        # An out-of-bounds wheel can swing under the thin deck. Always push
        # away from its nearest face, never pull it back through the road.
        back = -0.14 - rd
        front = rd >= back
        radial = np.maximum(rd, back)
        valid = arc & (side <= 0)
        use = valid & (radial < d)
        d[use] = radial[use]
        sign = np.where(front, 1.0, -1.0)
        n[use, 0] = -dx[use] / rho[use] * sign[use]
        n[use, 1] = -dy[use] / rho[use] * sign[use]
        # Inside the shell the nearest exit may instead be lateral.
        rim = use & (side > radial)
        if np.any(rim):
            d[rim] = side[rim]
            n[rim, :2] = 0.0
            n[rim, 2] = np.sign(points[rim, 2])
        if tire and np.any(side > 0):
            # Closest point on the finite side wall or one of its two edges.
            # Keep the flat road beyond the ramp as a separate candidate.
            outside = arc & (side > 0) & (side < c.wheel_radius + 0.015)
            if np.any(outside):
                gap = np.maximum(radial, 0.0)
                dist = np.hypot(gap, side)
                hit = outside & (dist < d) & (dist < c.wheel_radius + 0.015)
                scale = sign[hit] * gap[hit] / dist[hit] / rho[hit]
                n[hit, 0] = -dx[hit] * scale
                n[hit, 1] = -dy[hit] * scale
                n[hit, 2] = np.sign(points[hit, 2]) * side[hit] / dist[hit]
                d[hit] = dist[hit]
                use[hit] = True
        return d, n, use

    def surfaces(self, points):
        return self._contacts(points)[:2]

    def step(self, action):
        self.advance(action)
        return self.snapshot()

    def advance(self, action):
        a = np.asarray(action, dtype=float)
        if a.shape != (9,) or not np.all(np.isfinite(a)):
            raise ValueError("Expected nine finite actions")
        low = np.array([0, -1, 0, 0, 0, -1, -1, -1, 0])
        self.action = np.clip(a, low, 1)
        self.impact = 0.0
        self.body_contact = False
        self.floor_contact = False
        self.jet_scale = 0.0
        for _ in range(6):
            self._integrate(DT)

    def _integrate(self, dt):
        c = self.c
        a = self.action
        R = matrix(self.q)
        mass = c.dry_mass + self.gas
        r = self.wheels @ R.T
        points = self.p + r
        d, n, ramp_patch = self._contacts(points, tire=True)
        d = d - c.wheel_radius
        body_omega = R @ self.w
        velocity = self.v + np.cross(np.broadcast_to(body_omega, r.shape), r)
        vn = np.sum(velocity * n, axis=1)
        loads = np.where(d < 0.015, np.maximum(0, -c.spring * d - c.damping * vn), 0)
        loads = np.minimum(loads, 180000)
        self.loads = loads
        floor_patch = ~ramp_patch
        self.floor_loads = np.where(floor_patch, loads, 0)
        if np.any(self.floor_loads > 100):
            self.floor_contact = True
        contact = loads > 10
        if np.any(contact):
            self.impact = max(self.impact, float(np.max(np.where(contact, -vn, 0))))
        force = np.array([0.0, -9.81 * mass, 0.0])
        torque = np.zeros(3)
        # Adhesion averages skirt proximity and body-down surface alignment.
        alignment = n @ R[:, 1]
        seal = np.clip(1 - np.maximum(d, 0) / 0.18, 0, 1) * np.clip(alignment, 0, 1)
        self.fan = c.fan_force * a[3] * float(np.mean(seal))
        force -= R[:, 1] * self.fan
        self.compression = np.clip(-d / np.maximum(alignment, 0.35), 0, 0.15)
        self.wheel_steer[:2] = a[1] * 0.42
        radius = c.wheel_radius
        inertia = (
            1.55 * (radius / 0.35) ** 2
        )  # assumed effective rotational inertia per wheel
        for i, steer in enumerate(self.wheel_steer):
            forward = R @ np.array([math.cos(steer), 0.0, math.sin(steer)])
            forward -= n[i] * np.dot(forward, n[i])
            forward /= max(np.linalg.norm(forward), 1e-8)
            lateral = cross(n[i], forward)
            speed = float(np.dot(velocity[i], forward))
            omega = self.wheel_speed[i]
            motor = (
                0.25
                * a[0]
                * min(c.drive_force * radius, c.motor_power / max(abs(omega), 1.0))
            )
            brake_limit = a[2] * 18000 * radius
            # Implicit slip solve avoids chatter at walking speed. Enforce the
            # friction circle before feeding tire reaction torque back to the hub.
            capacity = c.friction * loads[i]
            side = np.clip(-14000 * np.dot(velocity[i], lateral), -capacity, capacity)
            limit = math.sqrt(max(0.0, capacity**2 - side**2))
            stiffness = 42000 / max(2.0, abs(speed))
            resistance = (
                160 * radius * math.tanh(omega * radius)
                if contact[i]
                else 0.012 * omega
            )
            free = omega + dt * (motor - resistance) / inertia
            locked_force = np.clip(-stiffness * speed, -limit, limit)
            required_brake = free * inertia / dt - radius * locked_force
            brake = np.clip(required_brake, -brake_limit, brake_limit)
            free -= brake * dt / inertia
            longitudinal = (
                stiffness
                * (radius * free - speed)
                / (1 + stiffness * radius**2 * dt / inertia)
            )
            longitudinal = np.clip(longitudinal, -limit, limit)
            self.wheel_speed[i] = free - dt * radius * longitudinal / inertia
            self.wheel_angle[i] += dt * (omega + self.wheel_speed[i]) * 0.5
            f = n[i] * loads[i] + forward * longitudinal + lateral * side
            force += f
            torque += R.T @ cross(r[i], f)
        # The rocker/body shell collides with both the floor and ramp. Use
        # compliant corner contacts so bad landings tumble and settle physically.
        body_r = self.corners @ R.T
        body_points = self.p + body_r
        body_d, body_n, body_ramp = self._contacts(body_points)
        body_velocity = self.v + np.cross(
            np.broadcast_to(body_omega, body_r.shape), body_r
        )
        body_vn = np.sum(body_velocity * body_n, axis=1)
        body_loads = np.where(
            body_d < 0, np.maximum(0, -650000 * body_d - 32000 * body_vn), 0
        )
        body_loads = np.minimum(body_loads, 300000)
        body_tangent = body_velocity - body_n * body_vn[:, None]
        body_friction = -18000 * body_tangent
        friction_norm = np.linalg.norm(body_friction, axis=1)
        friction_limit = 0.65 * body_loads
        friction_scale = np.minimum(1, friction_limit / np.maximum(friction_norm, 1e-9))
        body_friction *= friction_scale[:, None]
        body_force = body_n * body_loads[:, None] + body_friction
        force += np.sum(body_force, axis=0)
        torque += np.sum(np.cross(body_r, body_force) @ R, axis=0)
        body_impact = np.where(body_loads > 0, -body_vn, 0)
        if np.any(body_loads > 0):
            self.body_contact = True
            if np.any((~body_ramp) & (body_loads > 100)):
                self.floor_contact = True
            self.impact = max(self.impact, float(np.max(body_impact)))
        if np.min(body_d) < -0.08 or self.impact > 8:
            self.crashed = True
        # Abstract wrench allocator. Attitude torque consumes propellant too.
        commanded = np.array([a[5], a[6], a[7]]) * c.control_torque
        body_force = np.array([a[8] * c.boost_force, a[4] * c.lift_force, 0.0])
        demand = float(np.sum(np.abs(body_force)) + np.sum(np.abs(commanded)) / 1.2)
        flow = demand / c.exhaust_velocity
        scale = min(1.0, self.gas / max(flow * dt, 1e-12))
        self.jet_scale += scale / 6  # mean delivered fraction over the control interval
        self.gas = max(0.0, self.gas - flow * dt * scale)
        force += R @ body_force * scale
        torque += commanded * scale
        self.thrust = float(np.linalg.norm(body_force)) * scale
        force -= 0.5 * 1.225 * c.drag_area * np.linalg.norm(self.v) * self.v
        torque -= self.w * 80
        self.v += force / mass * dt
        self.p += self.v * dt
        torque_norm = float(np.linalg.norm(torque))
        if torque_norm > 500000:
            torque *= 500000 / torque_norm
        self.w += (torque - cross(self.w, self.inertia * self.w)) / self.inertia * dt
        self.w = np.nan_to_num(self.w, nan=0.0, posinf=0.0, neginf=0.0)
        angular_speed = float(np.linalg.norm(self.w))
        if angular_speed > 40:
            self.w *= 40 / angular_speed
        x, y, z, w = self.q
        ox, oy, oz = self.w
        self.q += (
            0.5
            * dt
            * np.array(
                [
                    w * ox + y * oz - z * oy,
                    w * oy + z * ox - x * oz,
                    w * oz + x * oy - y * ox,
                    -x * ox - y * oy - z * oz,
                ]
            )
        )
        self.q /= np.linalg.norm(self.q)
        self.time += dt
        angle = math.atan2(self.p[0] - c.ramp_start, c.ramp_radius - self.p[1])
        self.on_ramp = bool(np.any(contact & ramp_patch))
        if self.on_ramp:
            face = n[:, 0] * (c.ramp_start - points[:, 0]) + n[:, 1] * (
                c.ramp_radius - points[:, 1]
            )
            self.on_ramp = bool(np.any(contact & ramp_patch & (face > 0)))
        if self.on_ramp and not self.released:
            if angle < 0 and self.p[1] > c.ramp_radius:
                angle += 2 * math.pi
            self.max_angle = max(self.max_angle, min(angle, math.radians(c.ramp_angle)))
        supported = bool(np.any(contact) or np.any(body_loads > 0))
        self.airtime = 0.0 if supported else self.airtime + dt
        if not self.released:
            if (
                self.max_angle >= math.radians(c.ramp_angle - 5)
                and not supported
                and self.p[1] > c.ramp_radius
            ):
                self.released = True
            if self.on_ramp or np.any(self.floor_loads > 100):
                distance = (
                    min(self.p[0], c.ramp_start)
                    if not self.on_ramp
                    else c.ramp_start + c.ramp_radius * self.max_angle
                )
                self.progress = max(self.progress, distance)
        self.phase = (
            "airborne"
            if self.released and self.p[1] > 1.1
            else "landing"
            if self.released
            else "inverted"
            if self.max_angle > 2.3
            else "climb"
            if self.p[1] > 1
            else "approach"
        )
        if self.crashed:
            self.phase = "crashed"

    def snapshot(self):
        return {
            "time": self.time,
            "position": self.p.tolist(),
            "quaternion": self.q.tolist(),
            "wheel_angle": self.wheel_angle.tolist(),
            "wheel_speed": self.wheel_speed.tolist(),
            "suspension": self.compression.tolist(),
            "steer": self.wheel_steer.tolist(),
            "velocity": self.v.tolist(),
            "angular_velocity": self.w.tolist(),
            "speed": float(np.linalg.norm(self.v)),
            "gas": self.gas,
            "fan": self.fan,
            "thrust": self.thrust,
            "loads": self.loads.tolist(),
            "floor_loads": self.floor_loads.tolist(),
            "floor_contact": self.floor_contact,
            "action": self.action.tolist(),
            "jet_scale": self.jet_scale,
            "phase": self.phase,
            "crashed": self.crashed,
            "impact": self.impact,
            "body_contact": self.body_contact,
            "ramp_angle": math.degrees(self.max_angle),
            "released": self.released,
            "config": asdict(self.c),
        }
