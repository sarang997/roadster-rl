"""Episodic policy search on the full Roadster task, from a parked start.

The cross-entropy method fits a distribution over feedback-policy weights
using whole-episode returns. No reference actions, demonstration frames,
reference speeds, or target release times are used.
"""

import argparse
import json
import math
import os
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path

import numpy as np

from .env import RoadsterEnv
from .physics import RoadsterConfig, matrix
from .train import atomic_json

POLICY = "cem-ramp-feedback-v2"
DIM = 18


def action_for(vehicle, weights):
    """Straight-ramp policy class. Inputs are scaled measurements.

    Drive/brake share a signed output. In flight the roll target is upright
    with reversed heading. The sign convention fixes one of two equivalent
    roll directions at exactly inverted attitude.
    """
    w = weights
    a = np.zeros(9)
    v = vehicle
    rot = matrix(v.q)
    if not v.released:
        forward_speed = v.v @ rot[:, 0]
        # Search over speed setpoint, feedback strength, slope feed-forward and fan.
        pedal = (abs(w[0]) * 12 - forward_speed) * abs(w[1]) + w[2] * rot[1, 0]
        a[0], a[2] = max(0, pedal), max(0, -pedal)
        a[3] = abs(w[3])
    else:
        x, y, z, real = v.q
        sign = 1 if y >= 0 else -1
        error = np.array([z, real, -x]) * sign
        a[5] = (
            6 * abs(w[4]) * error[0]
            - abs(w[5]) * v.w[0]
            + w[6] * v.v[2] / 5
            + w[7] * v.p[2] / 8
        )
        a[6] = 6 * abs(w[8]) * error[1] - abs(w[9]) * v.w[1]
        a[7] = 6 * abs(w[10]) * error[2] - abs(w[11]) * v.w[2]
        # Learn the tilt at ignition, vertical speed feedback and flare.
        if rot[1, 1] > math.tanh(w[13]):
            a[4] = w[12] - abs(w[14]) * v.v[1] / 5 - abs(w[15]) * v.p[1] / 10
        if v.p[1] < abs(w[16]):
            a[4] = 0
            a[2] = abs(w[17])
    return a


def episode(
    weights, seed=42, randomized=False, frames=False, config=None, on_frame=None
):
    config = config or RoadsterConfig(randomize=randomized)
    env = RoadsterEnv(config, "ramp")
    _, info = env.reset(seed=seed)
    v = env.vehicle
    trajectory = [info["frame"]] if frames else []
    release_speed = None
    entry_speed = None

    while not env.done:
        act = action_for(v, weights)
        _, _, _, _, info = env.step(act)
        if frames:
            trajectory.append(info["frame"])
            if info.get("settle_frames"):
                trajectory.extend(info["settle_frames"])
        if on_frame is not None:
            on_frame(info["frame"])
        if entry_speed is None and v.p[0] >= config.ramp_start:
            entry_speed = float(np.linalg.norm(v.v))
        if v.released:
            if release_speed is None:
                release_speed = float(np.linalg.norm(v.v))
    touchdown = env.touchdown_impact if env.touchdown_time is not None else None
    score = env.total_reward
    if env.success:
        score += 150 + v.gas * 0.04 - 5 * (touchdown or 0)
    row = dict(
        score=float(score),
        success=bool(env.success),
        reason=env.reason or "Stalled",
        steps=round(v.time * 40),
        entry_speed=entry_speed,
        release_speed=release_speed,
        angle_deg=math.degrees(v.max_angle),
        peak_height=env.max_height,
        gas_used=config.gas_mass - v.gas,
        touchdown_impact=touchdown,
        seed=seed,
    )
    if frames:
        row["replay"] = dict(
            controller="cem",
            schema=POLICY,
            lesson="ramp",
            seed=seed,
            config=asdict(v.c),
            frames=trajectory,
            success=row["success"],
            reason=row["reason"],
            reward=row["score"],
            max_height=env.max_height,
        )
    return row


def train(
    out,
    seed,
    generations,
    population,
    workers,
    warm_start=None,
    status_file=None,
    realtime=False,
):
    out.mkdir(parents=True, exist_ok=False)
    rng = np.random.default_rng(seed)
    mean = np.zeros(DIM)
    deviation = np.ones(DIM)
    if warm_start:
        source = json.loads(warm_start.read_text())
        if source["schema"] != POLICY or len(source["weights"]) != DIM:
            raise ValueError("Incompatible search policy")
        mean = np.array(source["weights"])
        deviation[:] = 0.23
    history = []
    budget = 0
    best_score = -math.inf
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for generation in range(generations):
            candidates = rng.normal(mean, deviation, (population, DIM))
            if warm_start:
                candidates[0] = mean
            sample_index = int(rng.integers(population))
            remaining = [i for i in range(population) if i != sample_index]
            results = [None] * population

            def publish(frame, budget=budget, generation=generation):
                if status_file is not None:
                    atomic_json(
                        status_file,
                        {
                            "algorithm": "cem",
                            "status": "running",
                            "total_steps": budget,
                            "generation": generation + 1,
                            "generations": generations,
                            "lesson": "ramp",
                            "frame": frame,
                        },
                    )
                if realtime:
                    time.sleep(1 / 40)

            sample = episode(
                candidates[sample_index],
                seed + generation,
                frames=not realtime,
                on_frame=publish if realtime else None,
            )
            results[sample_index] = sample
            if status_file is not None and not realtime:
                atomic_json(
                    status_file,
                    {
                        "algorithm": "cem",
                        "status": "running",
                        "total_steps": budget,
                        "generation": generation + 1,
                        "generations": generations,
                        "lesson": "ramp",
                        "sample_id": generation + 1,
                        "sample": sample["replay"],
                    },
                )
            for index, row in zip(
                remaining,
                pool.map(episode, candidates[remaining], [seed + i for i in remaining]),
            ):
                results[index] = row
            if warm_start:
                # Common random numbers within each generation. Selection always
                # includes the nominal course as well as two fresh variations.
                scores_by_domain = [np.array([r["score"] for r in results])]
                for k in range(2):
                    seeds = [seed + 20000 + 2 * generation + k] * population
                    variants = list(
                        pool.map(episode, candidates, seeds, [True] * population)
                    )
                    scores_by_domain.append(np.array([r["score"] for r in variants]))
                    budget += sum(r["steps"] for r in variants)
                for i, row in enumerate(results):
                    scores_i = [domain[i] for domain in scores_by_domain]
                    row["score"] = float(0.7 * min(scores_i) + 0.3 * np.mean(scores_i))
            if generation == 0:
                atomic_json(
                    out / "first_policy.json",
                    dict(schema=POLICY, weights=candidates[1].tolist()),
                )

            scores = np.array([row["score"] for row in results])
            order = np.argsort(scores)[::-1]
            elite = candidates[order[: max(3, population // 5)]]
            mean = 0.15 * mean + 0.85 * elite.mean(axis=0)
            deviation = np.maximum(0.12, 0.25 * deviation + 0.75 * elite.std(axis=0))
            budget += sum(row["steps"] for row in results)
            winner = results[order[0]]
            history.append(
                dict(
                    generation=generation + 1,
                    best=winner,
                    median=float(np.median(scores)),
                    successes=sum(r["success"] for r in results),
                    steps=budget,
                )
            )
            if winner["score"] > best_score:
                best_score = winner["score"]
                atomic_json(
                    out / "policy.json",
                    dict(
                        schema=POLICY,
                        weights=candidates[order[0]].tolist(),
                        seed=seed,
                        generation=generation + 1,
                        steps=budget,
                        training=winner,
                        parent=str(warm_start) if warm_start else None,
                    ),
                )
            atomic_json(out / "history.json", history)
            print(
                generation + 1,
                round(best_score, 2),
                winner["success"],
                round(winner["angle_deg"]),
                flush=True,
            )
            if (out.parent / "stop-requested").exists():
                return
            if (
                winner["success"]
                and generation >= 4
                and (not warm_start or best_score > 305)
            ):
                break
    evaluate(out, workers)


def evaluate(out, workers):
    policy = json.loads((out / "policy.json").read_text())
    weights = policy["weights"]
    nominal = episode(weights, frames=True)
    atomic_json(out / "replay.json", nominal.pop("replay"))
    seeds = list(range(5001, 5041))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        held = list(
            pool.map(episode, [weights] * len(seeds), seeds, [True] * len(seeds))
        )
    atomic_json(
        out / "evaluation.json",
        dict(
            nominal=nominal,
            held_out=held,
            randomized_successes=sum(r["success"] for r in held),
            episodes=len(held),
        ),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--seed", type=int, default=17)
    p.add_argument("--generations", type=int, default=40)
    p.add_argument("--population", type=int, default=24)
    p.add_argument("--workers", type=int, default=min(os.cpu_count() or 1, 4))
    p.add_argument("--warm-start", type=Path)
    p.add_argument("--status-file", type=Path)
    p.add_argument("--real-time", action="store_true")
    args = p.parse_args()
    if min(args.generations, args.workers) < 1 or args.population < 4:
        p.error("Provide at least 1 generation, 1 worker and 4 candidates.")
    train(
        args.out,
        args.seed,
        args.generations,
        args.population,
        args.workers,
        args.warm_start,
        args.status_file,
        args.real_time,
    )


if __name__ == "__main__":
    main()
