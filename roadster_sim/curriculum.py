"""Training only. Evaluation and policy playback always start from rest."""

import math
from collections import deque

from .env import RoadsterEnv

RECOVERY = (
    "Flare",
    "Level descent",
    "Bank recovery",
    "Side recovery",
    "Inverted recovery",
)
# Initial height, distance remaining to pad, roll angle in degrees, sink rate.
STARTS = (
    ((3.0, 5.0), (7.0, 10.0), (0.0, 6.0), (2.0, 4.0)),
    ((7.0, 10.0), (12.0, 16.0), (0.0, 20.0), (1.0, 3.0)),
    ((11.0, 15.0), (15.0, 19.0), (20.0, 65.0), (0.0, 2.0)),
    ((15.0, 19.0), (18.0, 21.0), (60.0, 125.0), (0.0, 1.0)),
)


def goals(config):
    # Leave room for detachment on short custom arcs.
    return [angle for angle in (45, 90, 135) if angle < config.ramp_angle - 5]


class RampPractice(RoadsterEnv):
    def __init__(self, config, capture, stage, level=0):
        self.next_stage = stage
        self.next_level = level
        super().__init__(config, "ramp", capture)

    def set_stage(self, stage, level=0):
        # Parallel simulators may be mid-attempt. Apply only at reset.
        self.next_stage = stage
        self.next_level = level

    def reset(self, *, seed=None, options=None):
        self.stage = self.next_stage
        self.level = self.next_level
        self.drill = self.stage
        self.from_rest = False
        self.lesson = "ramp"
        super().reset(seed=seed, options=options)
        rng = self.np_random
        roll = rng.random()
        if self.stage == "Efficiency":
            self.drill = "Full sequence" if roll < 0.8 else "Recovery"
        elif self.stage == "Full sequence":
            self.drill = (
                "Full sequence"
                if roll < 0.70
                else "Recovery"
                if roll < 0.90
                else "Release"
            )
        elif self.stage == "Recovery":
            self.drill = (
                "Recovery"
                if roll < 0.65
                else "Full sequence"
                if roll < 0.90
                else "Release"
            )
        elif roll < 0.18:
            self.drill = "Full sequence"
        elif roll < 0.33:
            self.drill = "Recovery"
        elif self.stage != "Approach" and roll < 0.43:
            self.drill = "Approach"

        self.goal_angle = None
        self.from_rest = self.drill == "Full sequence"
        if self.drill == "Recovery":
            # Learn the same observation as after release in the full course.
            self.lesson = "recovery"
            super().reset()
            self.lesson = "ramp"
            if self.stage == "Recovery" and self.level < len(STARTS):
                height, distance, tilt, sink = STARTS[self.level]
                v = self.vehicle
                v.p[0] = min(v.p[0], self.target[0] + rng.uniform(*distance))
                self.glide_remaining = min(10.0, max(0.0, v.p[0] - self.target[0]))
                v.p[1] = self.max_height = rng.uniform(*height)
                v.v[1] = -rng.uniform(*sink)
                angle = math.radians(rng.uniform(*tilt))
                v.q[:] = (0.0, math.cos(angle / 2), math.sin(angle / 2), 0.0)
        elif self.drill != "Full sequence":
            v = self.vehicle
            if self.drill == "Approach":
                # Include real launches as well as shorter approaches.
                self.from_rest = rng.random() < 0.55
                if not self.from_rest:
                    v.p[0] = v.c.ramp_start - rng.uniform(9.0, 16.0)
            else:
                if self.drill.startswith("Climb"):
                    self.goal_angle = int(self.drill.split()[1][:-1])
                # Rolling start on the flat with physically matching wheel spin.
                v.p[0] = v.c.ramp_start - rng.uniform(4.0, 8.0)
                v.v[0] = rng.uniform(5.8, 7.4)
                v.wheel_speed[:] = v.v[0] / v.c.wheel_radius
                v.p[2] = rng.uniform(-0.2, 0.2)
            v.progress = self.last_progress = self.motion_anchor = float(v.p[0])
        return self._obs(), self._info()

    def frame(self):
        frame = super().frame()
        frame["drill"] = (
            RECOVERY[self.level]
            if self.drill == "Recovery" and self.stage == "Recovery"
            else self.drill
        )
        return frame

    def _info(self):
        info = super()._info()
        info.update(
            drill=self.drill,
            stage=self.stage,
            from_rest=self.from_rest,
            recovery_level=self.level,
        )
        return info

    def step(self, action):
        obs, reward, done, truncated, info = super().step(action)
        v = self.vehicle
        # Only shorten supported ground exercises. A failed climb, flight
        # or release continues through the normal touchdown and rollout.
        if not (done or truncated or self.flight or v.crashed) and v.on_ramp:
            approach = self.drill == "Approach" and self.entry_speed is not None
            climb = self.goal_angle and self.clean_angle >= self.goal_angle
            if approach or climb:
                self.success = self.clean_entry
                self.reason = (
                    "Centered ramp entry" if approach else self.drill + " complete"
                )
                if not self.success:
                    self.reason = "Missed entry corridor"
                self.done = done = True
                info = self._info()
        return obs, reward, done, truncated, info


class Curriculum:
    """Aggregate completed attempts across workers, with one shared stage."""

    def __init__(self, config, saved=None):
        self.angles = goals(config)
        self.stages = [
            "Approach",
            *[f"Climb {a}°" for a in self.angles],
            "Release",
            "Recovery",
            "Efficiency",
            "Full sequence",
        ]
        self.road_limit = 1.5 * config.ramp_start
        self.rollout_limit = 10.0
        saved = saved or {}
        if saved.get("stage") == "Full sequence" and not saved.get("efficiency_passed"):
            saved = dict(saved, stage="Efficiency", window=[])
        self.stage = saved.get("stage", "Approach")
        if self.stage not in self.stages:
            self.stage = "Approach"
        self.level = saved.get("recovery_level", 0)
        old_recovery = self.stage == "Recovery" and "recovery_level" not in saved
        self.window = deque([] if old_recovery else saved.get("window", []), maxlen=40)
        self.full = deque(maxlen=50)
        self.recovery = deque(maxlen=50)
        self.transitions = []

    def checkpoint(self):
        return dict(
            stage=self.stage,
            recovery_level=self.level,
            window=list(self.window),
            efficiency_passed=self.stage == "Full sequence",
        )

    def record(self, info, step):
        drill = info["drill"]
        if drill == "Full sequence":
            self.full.append(info["episode"])
        if (
            drill == "Recovery"
            and info["stage"] == self.stage
            and info["recovery_level"] == self.level
        ):
            self.recovery.append(info["episode"])
        if self.stage == "Full sequence" or info["stage"] != self.stage:
            return False
        if self.stage == "Approach":
            if not info["from_rest"]:
                return False
            passed = info["clean_entry"]
        elif self.stage == "Recovery":
            if drill != "Recovery" or info["recovery_level"] != self.level:
                return False
            if self.level == len(RECOVERY) - 1:
                passed = info["success"]
            else:
                limit = (4.5, 5.0, 5.5, 6.0)[self.level]
                passed = (
                    info["touchdown"]
                    and info["contact_upright"]
                    and info["touchdown_impact"] <= limit
                    and info["recovered_height"] is not None
                    and info["reason"] != "Hard impact or chassis damage"
                )
        elif drill not in (self.stage, "Full sequence"):
            return False
        elif self.stage == "Efficiency":
            if drill != "Full sequence":
                return False
            passed = (
                info["success"]
                and info["clean_entry"]
                and info["road_gas"] <= self.road_limit
                and info["rollout_gas"] <= self.rollout_limit
            )
        elif self.stage == "Release":
            passed = (
                info["released"]
                and info["clean_entry"]
                and info["clean_angle"] >= self.angles[-1]
            )
        else:
            passed = info["clean_entry"] and info["clean_angle"] >= int(
                self.stage.split()[1][:-1]
            )
        self.window.append(bool(passed))
        if (
            len(self.window) < 30
            or sum(self.window) / len(self.window) < self.threshold
        ):
            return False
        if self.stage == "Recovery" and self.level < len(RECOVERY) - 1:
            self.level += 1
        else:
            self.stage = self.stages[self.stages.index(self.stage) + 1]
        self.recovery.clear()
        self.transitions.append(
            dict(step=step, stage=self.stage, recovery_level=self.level)
        )
        self.window.clear()
        return True

    @property
    def threshold(self):
        if self.stage == "Recovery":
            return (0.55, 0.50, 0.45, 0.35, 0.25)[self.level]
        return {"Approach": 0.60, "Release": 0.35, "Efficiency": 0.25}.get(
            self.stage, 0.50
        )

    def status(self):
        def rate(values):
            return sum(values) / len(values) if values else None

        def average(key):
            return rate([row[key] for row in self.recovery])

        return dict(
            stage=self.stage,
            stages=self.stages,
            threshold=self.threshold,
            recovery_drill=RECOVERY[self.level],
            recovery_level=self.level + 1,
            recovery_count=len(self.recovery),
            recovery_impact=average("touchdown_impact"),
            recovery_lift=average("air_lift"),
            recovery_upright=average("contact_upright"),
            attempts=len(self.window),
            pass_rate=rate(self.window),
            road_limit=self.road_limit,
            rollout_limit=self.rollout_limit,
            road_gas=rate(
                [r["road_gas"] for r in self.full if r["entry_speed"] is not None]
            ),
            rollout_gas=rate([r["rollout_gas"] for r in self.full if r["success"]]),
            full_count=len(self.full),
            recovery_rate=average("success"),
            entry_rate=rate([row["clean_entry"] for row in self.full]),
            climbs={
                str(a): rate([row["clean_angle"] >= a for row in self.full])
                for a in self.angles
            },
            transitions=self.transitions,
        )
