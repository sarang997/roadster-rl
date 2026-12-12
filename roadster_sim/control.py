"""Target tracking for the optional high-level PPO action space.

No clocks, reference trajectories or pose corrections. Commands are converted
to the same nine limited actuators as the direct policy and human reference.
"""

import math

import numpy as np
from gymnasium import ActionWrapper, spaces

from .physics import matrix


def targets(env, command):
    v = env.vehicle
    c = v.c
    R = matrix(v.q)
    u = np.asarray(command, dtype=float)
    if u.shape != (9,) or not np.isfinite(u).all():
        raise ValueError("Expected nine finite targets")
    u = np.clip(u, -1.0, 1.0)
    a = np.zeros(9)
    mass = c.dry_mass + v.gas
    forward = float(v.v @ R[:, 0])
    if not env.flight or env.lesson == "drive":
        # Pedal control includes slope compensation. Steering tracks a lateral
        # setpoint, leaving the agent room to explore both sides of the track.
        speed = 6.3 + 4 * u[0]
        if env.lesson == "drive":
            speed = min(speed, max(0.0, (env.target[0] - v.p[0]) * 1.35))
        acceleration = (speed - forward) * (3.0 + 1.5 * u[2]) + 9.81 * R[1, 0]
        a[0] = max(0.0, mass * acceleration / c.drive_force)
        a[2] = max(0.0, -mass * acceleration / 72000)
        a[1] = 0.16 * (u[1] * 1.6 - v.p[2]) - 0.24 * v.v[2] - 0.55 * R[2, 0]
        # Fan setpoint slews over ~0.28 s to avoid on/off chatter at 40 Hz.
        requested = float(np.clip(0.345 + 0.655 * u[3], 0.0, 1.0))
        a[3] = v.action[3] + 0.085 * (requested - v.action[3])
    elif env.touchdown_time is not None:
        # Let the tires settle and roll before slowing down. At the reversed
        # heading, positive steering points toward negative world Z.
        speed = max(0.0, 4.5 + 2 * u[0] - 0.9 * max(0.0, env.rollout_distance - 6))
        pedal = (speed - forward) * (1.5 + 0.6 * u[2])
        a[0] = mass * max(0.0, pedal) / c.drive_force
        a[2] = mass * max(0.0, -pedal) / 72000
        a[1] = 0.12 * u[1] + 0.12 * v.v[2] + 0.06 * v.p[2] + 0.55 * R[2, 0]
        a[3] = 0.15 + 0.15 * u[3]
    else:
        # Body attitude error to upright with reversed heading. q and -q
        # encode the same orientation. Pick one roll direction at inversion.
        x, y, z, w = v.q
        sign = math.copysign(1.0, y if abs(y) > 0.03 else z)
        error = sign * np.array([z, w, -x])
        h = max(0.0, v.p[1] - c.cg_height)
        # A limited descent envelope leaves distance for a flare. PPO sets
        # descent rate, flare acceleration, tilt, yaw and forward thrust.
        sink = min(
            6.3 + 3.3 * u[0],
            math.sqrt((0.85 + 0.65 * u[2]) ** 2 + 2 * (3.1 + 2.5 * u[4]) * h),
        )
        remaining = v.p[0] - env.target[0]
        if remaining > 0:
            clearance = (0.8 + 0.3 * u[2]) * min(1.0, remaining / 4)
            descent = (
                0.0 if remaining > 4 else clearance * max(0.0, -v.v[0]) / remaining
            )
            sink = min(sink, max(-1.0, descent + 2.5 * (h - clearance)))
        desired_up = 9.81 + 8 * (-sink - v.v[1])
        if R[1, 1] > 0.45:
            blend = min(1.0, h / 5)
            error[0] += blend * (0.05 * v.v[2] + 0.018 * v.p[2] + 0.12 * u[5])
            error[1] += 0.09 * u[6]
            error[2] += blend * (
                -0.045 * (v.v[0] + 5.65)
                - 0.006 * (v.p[0] - env.target[0] - h)
                + 0.11 * u[7]
            )
        a[5:8] = error * (10.0 + 3 * u[1]) - v.w * (1.55 + 0.4 * u[3])
        if R[1, 1] > 0.86 and c.lift_force > 0:
            a[4] = mass * desired_up / (c.lift_force * R[1, 1])
            a[8] = 0.25 * max(0.0, u[8])
    return np.clip(a, [0, -1, 0, 0, 0, -1, -1, -1, 0], 1.0)


class TargetControl(ActionWrapper):
    """PPO chooses normalized targets. Physics always receives actuator inputs."""

    def __init__(self, env):
        super().__init__(env)
        self.action_space = spaces.Box(-1.0, 1.0, (9,), dtype=np.float32)

    def action(self, action):
        return targets(self.env, action)
