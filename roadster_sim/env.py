"""Gymnasium contract shared by PPO, replay and the viewer."""

import math
from copy import deepcopy
from dataclasses import asdict, replace

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from .physics import CONTROL_DT, RoadsterConfig, Vehicle, matrix

LESSONS = ["drive", "landing", "recovery", "ramp"]
SCHEMA = "roadster-v4-obs42-act9"
PAD_DISTANCE = 24.0
MIN_ROLLOUT = 5.0


class RoadsterEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, config=None, lesson="ramp", capture=True):
        super().__init__()
        self.capture = capture
        if lesson not in LESSONS:
            raise ValueError("Unknown lesson")
        self.config = config or RoadsterConfig()
        self.lesson = lesson
        self.action_space = spaces.Box(
            np.array([0, -1, 0, 0, 0, -1, -1, -1, 0], dtype=np.float32),
            1,
            dtype=np.float32,
        )
        self.observation_space = spaces.Box(-10, 10, (42,), dtype=np.float32)
        self.reset()

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        c = replace(self.config)
        if c.randomize:
            c.dry_mass *= self.np_random.uniform(0.92, 1.08)
            c.friction *= self.np_random.uniform(0.9, 1.1)
            c.fan_force *= self.np_random.uniform(0.92, 1.08)
            c.lift_force *= self.np_random.uniform(0.92, 1.08)
        self.vehicle = Vehicle(c)
        v = self.vehicle
        self.target = np.array([c.ramp_start - PAD_DISTANCE, c.cg_height, 0.0])
        if self.lesson == "drive":
            self.target[0] = 18
        if self.lesson in ("landing", "recovery"):
            # Keep the whole car clear of the finite ramp, including arcs past 180°.
            rng = self.np_random
            lip = c.ramp_start + min(
                0.0, c.ramp_radius * math.sin(math.radians(c.ramp_angle))
            )
            x = lip - c.length * 0.6 - rng.uniform(0.0, 1.0)
            height = rng.uniform(16.0, 20.0)
            v.p = np.array([x, height, rng.uniform(-0.45, 0.45)])
            v.v = np.array(
                [
                    -rng.uniform(5.0, 6.5),
                    rng.uniform(-1.0, 0.4),
                    rng.uniform(-0.25, 0.25),
                ]
            )
            v.wheel_speed[:] = -v.v[0] / c.wheel_radius
            v.released = True
            v.max_angle = math.pi
            v.phase = "airborne"
            # Rotation about the reversed heading preserves forward travel.
            angle = (
                rng.uniform(2.2, math.pi)
                if self.lesson == "recovery"
                else rng.uniform(-0.08, 0.08)
            )
            v.q = np.array([0.0, math.cos(angle / 2), math.sin(angle / 2), 0.0])
        self.road_gas = self.rollout_gas = 0.0
        self.total_reward = 0.0
        self.stable = 0.0
        self.done = False
        self.success = False
        self.reason = ""
        self.touchdown_time = None
        self.touchdown_success = False
        self.glide_remaining = 10.0
        self.glide_metres = 0.0
        self.touchdown_position = None
        self.rollout_distance = 0.0
        self.last_rollout_x = None
        self.max_drift = 0.0
        self.heading_error = 0.0
        self.last_progress = v.progress
        self.max_height = v.p[1]
        self.flight = v.released
        self.touchdown_impact = 0.0
        self.entry_speed = None
        self.clean_entry = False
        self.clean_angle = 0.0
        self.entry_lateral = None
        self.entry_offset = None
        self.last_motion_time = 0.0
        self.motion_anchor = v.progress
        self.last_landing_potential = None
        self.lowest_height = None
        self.recovered_height = None
        self.air_steps = 0
        self.lift_sum = 0.0
        self.peak_sink = 0.0
        self.contact_upright = False
        return self._obs(), self._info()

    def _obs(self):
        v = self.vehicle
        c = v.c
        R = matrix(v.q)
        d, n = v.surfaces(v.p[None, :])
        phase = [
            float(v.phase == p)
            for p in ["approach", "climb", "inverted", "airborne", "landing"]
        ]
        vals = np.concatenate(
            [
                v.p / 50,
                v.v / 30,
                R.reshape(-1),
                v.w / 6,
                [
                    v.gas / c.gas_mass,
                    v.max_angle / math.pi,
                    float(v.released),
                    v.time / c.max_time,
                ],
                (self.target - v.p) / 50,
                v.loads / 50000,
                [d[0] / 10],
                n[0],
                v.action[[0, 1, 3]],
                phase,
                [LESSONS.index(self.lesson) / 3],
            ]
        )
        return np.clip(vals, -10, 10).astype(np.float32)

    def frame(self):
        frame = self.vehicle.snapshot()
        frame.update(pad_distance=PAD_DISTANCE, glide_metres=self.glide_metres)
        if self.touchdown_time is not None and self.vehicle.released:
            frame.update(
                rollout_distance=self.rollout_distance,
                max_drift=self.max_drift,
                heading_error_deg=math.degrees(self.heading_error),
            )
        return frame

    def _info(self):
        v = self.vehicle
        return {
            "success": self.success,
            "reason": self.reason,
            "reward": self.total_reward,
            "road_gas": self.road_gas,
            "rollout_gas": self.rollout_gas,
            "lesson": self.lesson,
            "frame": self.frame() if self.capture else None,
            "angle_deg": math.degrees(v.max_angle),
            "released": bool(v.released),
            "touchdown": self.touchdown_time is not None,
            "touchdown_impact": self.touchdown_impact,
            "entry_speed": self.entry_speed,
            "clean_entry": self.clean_entry,
            "clean_angle": self.clean_angle,
            "entry_lateral": self.entry_lateral,
            "entry_offset": self.entry_offset,
            "recovered_height": self.recovered_height,
            "peak_sink": self.peak_sink,
            "air_lift": self.lift_sum / max(1, self.air_steps),
            "contact_upright": self.contact_upright,
            "glide_metres": self.glide_metres,
            "rollout_distance": self.rollout_distance,
            "max_drift": self.max_drift,
            "heading_error_deg": math.degrees(self.heading_error),
        }

    def _glide_reward(self, R):
        # Only pay for new ground covered toward the pad. Hovering in place,
        # reversing and crossing the same stretch twice earn no extra credit.
        v = self.vehicle
        remaining = max(0.0, v.p[0] - self.target[0])
        advance = max(0.0, self.glide_remaining - remaining)
        self.glide_remaining -= advance
        if not advance or v.floor_contact or v.crashed:
            return 0.0
        height = v.p[1] - v.c.cg_height
        if not 0.15 < height < 2.5 or -v.v[0] < 2 or R[1, 1] < 0.9 or R[0, 0] > -0.9:
            return 0.0
        # Level about 80 cm above the road, then ease down inside the box.
        clearance = 0.8 * min(1.0, remaining / 4)
        sink = 0.9 if remaining < 4 else 0.15
        quality = math.exp(
            -(((height - clearance) / 0.85) ** 2)
            - ((v.v[1] + sink) / 1.6) ** 2
            - ((v.v[0] + 6) / 3) ** 2
            - (v.v[2] / 1.5) ** 2
            - (v.p[2] / 3) ** 2
            - 8 * R[2, 0] ** 2
        )
        if abs(v.v[1]) < 1.5 and height < 1.6:
            self.glide_metres += advance
        return 2.5 * advance * quality

    def _rollout_reward(self, R, steady):
        v = self.vehicle
        if steady:
            self.rollout_distance += float(self.last_rollout_x - v.p[0])
        self.last_rollout_x = v.p[0]
        self.max_drift = max(
            self.max_drift, abs(float(v.p[2] - self.touchdown_position[2]))
        )
        self.heading_error = math.atan2(abs(R[2, 0]), -R[0, 0])
        # Keep rewarding small corrections even if touchdown already failed.
        straight = math.exp(
            -((self.heading_error / 0.22) ** 2)
            - (v.v[2] / 1.2) ** 2
            - (v.p[2] / 3) ** 2
        )
        forward = max(0.0, -v.v[0])
        pace = min(1.0, forward / 4) * math.exp(-((max(0.0, forward - 8) / 3) ** 2))
        return (
            0.035 * int(steady)
            + 0.15 * int(steady) * straight * pace
            - 0.065 * (1 - straight)
            - 0.03 * min(1.0, np.linalg.norm(v.w))
            - 0.025 * v.action[1] ** 2
        )

    def _recovery_reward(self, R):
        """Credit controlled descent once per vertical metre, never repeated hops."""
        v = self.vehicle
        height = max(0.0, float(v.p[1]) - v.c.cg_height)
        if self.lowest_height is None:
            self.lowest_height = height
        drop = max(0.0, self.lowest_height - height)
        self.lowest_height = min(self.lowest_height, height)
        sink = max(0.0, -float(v.v[1]))
        self.peak_sink = max(self.peak_sink, sink)
        self.air_steps += 1
        self.lift_sum += float(v.action[4] * v.jet_scale)
        up = float(R[1, 1])
        spin = float(np.linalg.norm(v.w))
        aligned = max(0.0, min(1.0, up)) ** 2
        reward = 0.0
        if (
            not v.crashed
            and not v.floor_contact
            and up > 0.90
            and spin < 1.5
            and self.recovered_height is None
        ):
            self.recovered_height = height
            reward += 5 * min(1.0, height / 8)
        # Aim to ease from a steady descent to a gentle flare near the road.
        target = min(6.0, 0.8 + 1.25 * height)
        tracking = math.exp(-(((float(v.v[1]) + target) / 3.5) ** 2))
        if not v.crashed:
            reward += (
                drop * aligned * (0.48 + 1.15 * tracking) * math.exp(-0.12 * spin**2)
            )
        # Score the resulting attitude and descent, independent of jet use.
        reward -= 0.035 * (1 - up) + 0.022 * min(spin, 5.0)
        reward -= 0.026 * min(20.0, max(0.0, sink - target)) + 0.04 * max(
            0.0, float(v.v[1])
        )
        return reward

    def _flight_value(self, R):
        v = self.vehicle
        height = max(0.0, v.p[1] - v.c.cg_height)
        # Bound every term. Reducing sink rate matters most near the pad.
        sink = min(6.0, 0.9 + 1.15 * height)
        return (
            6 * R[1, 1]
            - 2 * R[0, 0]
            - 3 * math.tanh(np.linalg.norm(v.w) / 4)
            - 5 * math.tanh(abs(v.v[1] + sink) / 6)
            - 2 * math.tanh(abs(v.v[2]) / 3)
            - 4 * math.tanh(height / 15)
            - 3 * math.tanh(abs(v.p[2]) / 3)
            - 3 * math.tanh(abs(v.p[0] - self.target[0]) / 10)
        )

    def _course_reward(self, R, progress, speed):
        v = self.vehicle
        forward = float(v.v @ R[:, 0])
        lateral = abs(float(v.v[2]))
        offset = abs(float(v.p[2]))
        heading = abs(float(R[2, 0]))
        centered = math.exp(-0.42 * offset**2 - 0.45 * lateral**2 - 10 * heading**2)
        pace = math.exp(-(((forward - 6.6) / 2.5) ** 2))
        climbing = v.on_ramp and v.max_angle > 0.1
        # Only new contact distance pays. A sideways or very fast entry can
        # no longer outscore a controlled one just by covering more ground.
        distance = (
            min(0.6, max(0.0, progress)) if (v.floor_contact or v.on_ramp) else 0.0
        )
        reward = (
            distance * centered * (0.28 + 1.45 * pace) * (1.45 if climbing else 1.0)
        )
        reward -= 0.035 * (1 - centered) + 0.02 * v.action[1] ** 2
        reward -= 0.014 * max(0.0, speed - 8) + 0.022 * min(5.0, lateral)
        reward -= 0.025 * min(v.action[0], v.action[2])
        if not v.on_ramp:
            if forward < 3:
                reward -= 0.05 * v.action[2] + 0.015 * max(0.0, 1 - forward / 3)
            return reward
        if self.entry_speed is None:
            self.entry_speed = speed
            self.entry_lateral = lateral
            self.entry_offset = offset
            self.clean_entry = bool(
                5.5 <= forward <= 8.5
                and lateral <= 1
                and offset <= 1.25
                and R[0, 0] > 0.96
                and not v.crashed
            )
            reward += 8 * centered * pace + (5 if self.clean_entry else -3)
        load = (v.c.dry_mass + v.gas) * 9.81
        needed = load * (0.35 + 0.85 * max(0.0, -R[1, 1]))
        reward -= 0.12 * min(1.0, max(0.0, needed - v.fan) / load)
        angle = math.atan2(v.p[0] - v.c.ramp_start, v.c.ramp_radius - v.p[1])
        if angle < 0 and v.p[1] > v.c.ramp_radius:
            angle += 2 * math.pi
        tangent = math.cos(angle) * R[0, 0] + math.sin(angle) * R[1, 0]
        if (
            not self.flight
            and not v.crashed
            and 0 < forward < 11
            and tangent > 0.94
            and offset < min(1.6, v.c.ramp_width / 2 - v.c.track / 2)
            and lateral < 2
            and heading < 0.25
        ):
            angle = math.degrees(min(angle, v.max_angle))
            for gate in (45, 90, 135):
                if self.clean_angle < gate <= angle:
                    reward += 6
            self.clean_angle = max(self.clean_angle, angle)
        return reward

    def step(self, action):
        if self.done:
            raise RuntimeError("Reset before stepping a finished episode")
        v = self.vehicle
        c = v.c
        was_released = v.released
        was_crashed = v.crashed
        previous_gas = v.gas
        v.advance(action)
        R = matrix(v.q)
        self.max_height = max(self.max_height, v.p[1])
        speed = float(np.linalg.norm(v.v))
        ground = (
            np.count_nonzero(v.floor_loads > 100) >= 3 and v.p[1] < c.cg_height + 0.35
        )
        upright = R[1, 1] > 0.94
        terminated = truncated = False
        progress = v.progress - self.last_progress
        self.last_progress = v.progress
        gas_used = float(previous_gas - v.gas)
        reward = -0.008
        # Charge delivered propellant, including attitude jets. Leave the
        # curved ramp, airborne recovery and initial touchdown transient alone.
        if (
            self.lesson in ("drive", "ramp")
            and not self.flight
            and not v.released
            and ground
            and upright
            and not v.on_ramp
            and v.p[0] < c.ramp_start
        ):
            self.road_gas += gas_used
            reward -= 0.20 * gas_used
        if self.lesson == "drive":
            reward += 0.2 * progress - 0.02 * min(abs(v.p[2]), 5)
            stopped = (
                ground
                and upright
                and speed < 1.5
                and abs(v.p[0] - 18) < 3
                and abs(v.p[2]) < 1.5
            )
            self.stable = self.stable + CONTROL_DT if stopped else 0.0
            self.success = bool(self.stable >= 0.5 and not v.crashed)
            terminated = bool(
                v.crashed or self.success or abs(v.p[2]) > 25 or abs(v.p[0]) > 150
            )
            if terminated:
                self.reason = (
                    "Stopped in target zone"
                    if self.success
                    else "Crash or departed course"
                )
                reward += 30 if self.success else -10
            elif v.time >= c.max_time:
                truncated = True
                self.reason = "Drive time limit"
        else:
            if (
                self.lesson == "ramp"
                and not was_released
                and self.touchdown_time is None
            ):
                # Reward new distance along the actual contact path only. A
                # detached car cannot build up progress by flying past the ramp.
                if not self.flight:
                    reward += self._course_reward(R, progress, speed)
                if v.progress > self.motion_anchor + 0.25:
                    self.motion_anchor = v.progress
                    self.last_motion_time = v.time
                if v.released:
                    reward += 12
                if not self.flight and (
                    v.released
                    or v.airtime >= 0.15
                    or (v.max_angle > 0.15 and not v.on_ramp and v.floor_contact)
                ):
                    self.flight = True
                if not self.flight and (v.floor_contact or (v.on_ramp and speed < 0.5)):
                    if v.time - self.last_motion_time > 5 or v.time >= c.max_time:
                        truncated = True
                        reward -= 8
                        self.reason = (
                            "Stalled on course"
                            if v.time < c.max_time
                            else "Course time limit"
                        )
                    elif v.floor_contact and (abs(v.p[2]) > 25 or abs(v.p[0]) > 150):
                        terminated = True
                        reward -= 10
                        self.reason = "Departed course on ground"

            if self.flight and self.touchdown_time is None:
                if v.released:
                    value = self._flight_value(R)
                    reward += self._recovery_reward(R)
                    reward += self._glide_reward(R)
                    if self.last_landing_potential is not None:
                        reward += value - self.last_landing_potential
                    self.last_landing_potential = value
                if v.floor_contact:
                    self.touchdown_time = v.time
                    self.contact_upright = bool(upright)
                    self.touchdown_position = v.p.copy()
                    self.last_rollout_x = v.p[0]
                    self.touchdown_impact = v.impact
                    dx, dz = abs(v.p[0] - self.target[0]), abs(v.p[2] - self.target[2])
                    aligned = R[0, 0] < -0.75 and abs(v.v[2]) < 3
                    rolling = 2.0 <= -v.v[0] <= 14.0 and np.linalg.norm(v.w) < 2.5
                    # Score the first contact once. Allow the second axle to
                    # load during rollout instead of requiring simultaneous contact.
                    self.touchdown_success = bool(
                        v.released
                        and dx <= 4
                        and dz <= 3
                        and upright
                        and aligned
                        and rolling
                        and v.impact <= 4.5
                        and not v.body_contact
                        and not v.crashed
                    )
                    if v.released:
                        reward += float(
                            9 * R[1, 1]
                            + 8 * math.exp(-v.impact / 3)
                            + 6 * math.exp(-dx / 4 - dz / 3)
                            - 6 * math.tanh(v.impact / 6)
                            - 3 * math.tanh(abs(v.v[0] + 6) / 5)
                            - 3 * math.tanh(abs(v.v[2]) / 2)
                        )
                        if self.touchdown_success:
                            reward += 12
                        reward += 5 * math.exp(
                            -10 * R[2, 0] ** 2 - ((v.v[0] + 6) / 3) ** 2
                        )
                    else:
                        reward -= 10

            if self.touchdown_time is not None:
                elapsed = v.time - self.touchdown_time
                steady = (
                    ground and upright and abs(v.v[1]) < 1 and np.linalg.norm(v.w) < 1
                )
                self.stable = self.stable + CONTROL_DT if steady else 0.0
                if elapsed < 0.25:
                    previous_impact = self.touchdown_impact
                    self.touchdown_impact = max(self.touchdown_impact, v.impact)
                    if v.body_contact or v.impact > 4.5:
                        self.touchdown_success = False
                if v.released:
                    reward += self._rollout_reward(R, steady)
                    if elapsed >= 0.25 and ground and upright:
                        self.rollout_gas += gas_used
                        reward -= 0.175 * gas_used
                    if elapsed < 0.25:
                        # A soft first wheel must not hide a hard second axle.
                        reward -= 2 * max(0.0, self.touchdown_impact - previous_impact)
                # No timer reset on bounce and no mid-air cut on the next jump.
                if elapsed >= 2.5 and v.floor_contact:
                    terminated = True
                    settled = (
                        self.touchdown_success and self.stable >= 0.5 and not v.crashed
                    )
                    straight = (
                        self.max_drift <= 2
                        and abs(v.p[2]) <= 3
                        and self.heading_error <= math.radians(12)
                        and abs(v.v[2]) <= 1
                    )
                    self.success = bool(
                        settled and straight and self.rollout_distance >= MIN_ROLLOUT
                    )
                    if settled:
                        reward += 12
                    if self.success:
                        reward += 23
                        self.reason = "Controlled touchdown and straight rollout"
                    elif not v.released:
                        self.reason = "Returned to floor before ramp release"
                    elif v.crashed:
                        self.reason = "Hard impact or chassis damage"
                    elif not self.touchdown_success:
                        self.reason = "Missed pad or unstable touchdown"
                    elif settled and not straight:
                        self.reason = "Turned or drifted during rollout"
                    elif settled:
                        self.reason = "Rolled forward less than 5 m"
                    else:
                        self.reason = "Unstable rollout"
            if not terminated and v.time >= 60:
                truncated = True
                reward -= 10
                self.reason = "60 second flight limit"
        if v.crashed and not was_crashed:
            reward -= 12
        self.total_reward += float(reward)
        self.done = bool(terminated or truncated)
        info = self._info()
        if self.done and self.capture:
            coast = deepcopy(v)
            passive = np.zeros(9)
            info["settle_frames"] = [coast.step(passive) for _ in range(80)]
            for frame in info["settle_frames"]:
                # Freeze the scored metrics during passive replay.
                for key in (
                    "pad_distance",
                    "glide_metres",
                    "rollout_distance",
                    "max_drift",
                    "heading_error_deg",
                ):
                    if key in info["frame"]:
                        frame[key] = info["frame"][key]
        return self._obs(), float(reward), bool(terminated), bool(truncated), info


def baseline(env):
    """Explicit fixed targets for comparison. Never called by the PPO policy."""
    from .control import targets

    command = np.zeros(9)
    if not env.flight:
        command[3] = 0.62
    else:
        command[0] = 0.21
        command[4] = 0.24
    return targets(env, command)


def rollout(
    config=None,
    lesson="ramp",
    controller="baseline",
    seed=42,
    model=None,
    control="direct",
    capture=True,
):
    env = RoadsterEnv(config, lesson, capture=capture)
    obs, info = env.reset(seed=seed)
    frames = [info["frame"]] if capture else []
    rng = np.random.default_rng(seed)
    while not env.done:
        if controller == "baseline":
            action = baseline(env)
        elif controller == "random":
            action = rng.uniform(env.action_space.low, env.action_space.high)
        elif controller == "ppo" and model is not None:
            action, _ = model.predict(obs, deterministic=True)
            if control == "targets":
                from .control import targets

                action = targets(env, action)
        else:
            raise ValueError("Requested controller is unavailable")
        obs, reward, terminated, truncated, info = env.step(action)
        if capture:
            frame = info["frame"]
            frame["reward"] = env.total_reward
            frames.append(frame)
    if info.get("settle_frames"):
        frames.extend(info["settle_frames"])
    return {
        "schema": SCHEMA,
        "controller": controller,
        "control": control,
        "config": asdict(env.vehicle.c),
        "lesson": lesson,
        "seed": seed,
        "frames": frames,
        "success": info["success"],
        "reason": info["reason"],
        "road_gas": env.road_gas,
        "rollout_gas": env.rollout_gas,
        "reward": env.total_reward,
        "max_height": env.max_height,
        "clean_entry": env.clean_entry,
        "clean_angle": env.clean_angle,
        "released": bool(env.vehicle.released),
    }
