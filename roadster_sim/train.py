"""Isolated, restartable PPO worker; atomic checkpoint and status publication."""

import argparse
import hashlib
import json
import os
import platform
import signal
import time
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

from .control import TargetControl
from .curriculum import Curriculum, RampPractice
from .env import SCHEMA, RoadsterEnv, rollout
from .physics import RoadsterConfig


def atomic_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, allow_nan=False))
    os.replace(tmp, path)


def train(
    directory,
    config,
    lesson,
    steps,
    seed=42,
    resume=None,
    checkpoint_interval=2048,
    control="targets",
    workers=1,
):
    import torch
    from stable_baselines3 import PPO
    from stable_baselines3.common.callbacks import BaseCallback
    from stable_baselines3.common.monitor import Monitor, ResultsWriter
    from stable_baselines3.common.vec_env import SubprocVecEnv

    torch.set_num_threads(1)
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    if control not in ("direct", "targets"):
        raise ValueError("Unknown control mode")
    if workers not in (1, 2, 4, 8):
        raise ValueError("Invalid worker count")
    fields = (
        "success",
        "reason",
        "angle_deg",
        "released",
        "touchdown",
        "touchdown_impact",
        "entry_speed",
        "road_gas",
        "rollout_gas",
        "glide_metres",
        "rollout_distance",
        "max_drift",
        "heading_error_deg",
    )
    course = None
    if lesson == "ramp":
        saved_stage = None
        if resume:
            source = Path(resume)
            snapshot = source.with_suffix(".curriculum.json")
            if snapshot.is_file():
                saved_stage = json.loads(snapshot.read_text())
                if saved_stage.get("ramp_angle") != config.ramp_angle:
                    saved_stage = None
        course = Curriculum(config, saved_stage)
        fields += (
            "drill",
            "stage",
            "from_rest",
            "clean_entry",
            "clean_angle",
            "entry_lateral",
            "entry_offset",
            "recovery_level",
            "recovered_height",
            "peak_sink",
            "air_lift",
            "contact_upright",
        )
    metadata = {
        "schema": SCHEMA,
        "control": control,
        "config": asdict(config),
        "lesson": lesson,
        "seed": seed,
        "steps_requested": steps,
        "python": platform.python_version(),
        "numpy": np.__version__,
        "torch": torch.__version__,
        "source_sha256": {
            name: hashlib.sha256(
                Path(__file__).with_name(name).read_bytes()
            ).hexdigest()
            for name in [
                "physics.py",
                "env.py",
                "train.py",
                "control.py",
                "curriculum.py",
                "recovery_policy.py",
            ]
        },
    }
    metadata.update(workers=workers, resumed_from=str(resume) if resume else None)
    if course:
        metadata.update(curriculum=course.stages, initial_stage=course.stage)
    atomic_json(directory / "metadata.json", metadata)
    stop = False

    def request_stop(*_):
        nonlocal stop
        stop = True

    signal.signal(signal.SIGTERM, request_stop)
    signal.signal(signal.SIGINT, request_stop)
    initial_stage = course.stage if course else None
    initial_level = course.level if course else 0

    def factory(rank):
        def make():
            env = (
                RampPractice(config, rank == 0, initial_stage, initial_level)
                if initial_stage
                else RoadsterEnv(config, lesson, capture=rank == 0)
            )
            return Monitor(
                TargetControl(env) if control == "targets" else env,
                info_keywords=fields,
            )

        return make

    monitored = (
        factory(0)()
        if workers == 1
        else SubprocVecEnv([factory(i) for i in range(workers)], start_method="spawn")
    )
    writer = ResultsWriter(
        str(directory / "episodes"),
        header={"t_start": time.time(), "env_id": "Roadster"},
        extra_keys=fields,
    )
    # Each update still contains 512 transitions across all simulations.
    horizon = 512 // workers
    frame = None
    start = time.monotonic()
    initial = 0
    history = []
    episodes = 0
    successes = []
    sample_frames = []
    sample_id = 0
    if resume:
        meta = json.loads(Path(resume).with_name("metadata.json").read_text())
        if meta["schema"] != SCHEMA or meta["control"] != control:
            raise ValueError("Checkpoint schema mismatch")
        model = PPO.load(resume, env=monitored, device="cpu", n_steps=horizon)
        model.set_random_seed(seed)
        initial = model.num_timesteps
    else:
        model = PPO(
            "MlpPolicy",
            monitored,
            learning_rate=1.5e-4,
            n_steps=horizon,
            batch_size=128,
            n_epochs=5,
            gamma=0.998,
            gae_lambda=0.98,
            ent_coef=0.001,
            target_kl=0.02,
            policy_kwargs={"net_arch": [128, 128], "log_std_init": -0.9},
            seed=seed,
            device="cpu",
            verbose=0,
        )
        if course and control == "direct":
            # Equal Gaussian pedal noise produces much more braking than drive
            # (72 kN vs 22 kN). Bias a fresh actor toward moving off the line.
            # All nine outputs remain trainable, including jets on the ground.
            with torch.no_grad():
                bias = model.policy.action_net.bias
                bias.copy_(
                    bias.new_tensor(
                        [0.38, 0.0, -0.32, 0.55, -0.2, 0.0, 0.0, 0.0, -0.28]
                    )
                )
                model.policy.log_std[1] = -1.85
                model.policy.log_std[2] = -1.35
    saved = False
    releases = []
    impacts = []
    last_reason = ""
    best = None

    def save_stage(name):
        if course:
            atomic_json(
                directory / (name + ".curriculum.json"),
                dict(**course.checkpoint(), ramp_angle=config.ramp_angle),
            )

    def evaluate():
        nonlocal best
        # A fixed panel gives comparable results across checkpoints. The first
        # course is nominal and the other two vary mass, friction, fan and lift.
        seeds = [seed + 100 + i for i in range(3)]
        outcomes = []
        for i, trial_seed in enumerate(seeds):
            if stop:
                return
            trial = replace(config, randomize=i > 0)
            result = rollout(
                trial, lesson, "ppo", trial_seed, model, control, capture=False
            )
            outcomes.append(
                {
                    k: result[k]
                    for k in (
                        "success",
                        "reward",
                        "reason",
                        "clean_entry",
                        "clean_angle",
                        "released",
                        "road_gas",
                        "rollout_gas",
                    )
                }
            )
        rate = sum(r["success"] for r in outcomes) / len(outcomes)
        rewards = [r["reward"] for r in outcomes]
        record = {
            "episodes": len(outcomes),
            "seeds": seeds,
            "randomized": [False, True, True],
            "step": model.num_timesteps - initial,
            "success_rate": rate,
            "nominal_success": outcomes[0]["success"],
            "rewards": rewards,
            "reasons": [r["reason"] for r in outcomes],
        }
        if course:
            record.update(stage=course.stage, full_runs=outcomes)

        def rank(row):
            milestones = ()
            if course:
                trials = row["full_runs"]
                milestones = (
                    sum(t["released"] for t in trials),
                    sum(t["clean_entry"] for t in trials),
                    sum(int(t["clean_angle"] // 15) for t in trials),
                )
            return (
                row["nominal_success"],
                row["success_rate"],
                *milestones,
                np.mean(row["rewards"]),
            )

        if best is None or rank(record) > rank(best):
            model.save(directory / "best.pending.zip")
            os.replace(directory / "best.pending.zip", directory / "best.zip")
            save_stage("best")
            best = record
            atomic_json(directory / "best.json", best)
        atomic_json(directory / "evaluation.json", record)
        with (directory / "evaluations.jsonl").open("a") as log:
            log.write(json.dumps(record, allow_nan=False) + "\n")

    def save():
        nonlocal saved
        model.save(directory / "checkpoint.pending.zip")
        os.replace(directory / "checkpoint.pending.zip", directory / "checkpoint.zip")
        save_stage("checkpoint")
        saved = True

    def status(state="running", error=None, sample=None):
        # Full attempts can exceed a megabyte. Publish once per episode,
        # independently of the small live telemetry updates.
        if sample is not None:
            atomic_json(
                directory / "sample.json", {"sample_id": sample_id, "sample": sample}
            )
        elapsed = time.monotonic() - start
        count = model.num_timesteps - initial
        visible = frame
        if frame and not all(
            np.all(np.isfinite(value))
            for value in [
                frame["position"],
                frame["quaternion"],
                frame["velocity"],
                frame["angular_velocity"],
                frame["wheel_angle"],
                frame["wheel_speed"],
                frame["loads"],
            ]
        ):
            visible = None
        atomic_json(
            directory / "status.json",
            {
                "status": state,
                "steps": count,
                "total_steps": steps,
                "lifetime_steps": model.num_timesteps,
                "episodes": episodes,
                "elapsed": elapsed,
                "steps_per_second": count / max(elapsed, 0.001),
                "mean_reward": float(np.mean(history[-50:])) if history else 0,
                "success_rate": float(np.mean(successes[-50:])) if successes else 0,
                "control": control,
                "last_reason": last_reason,
                "curriculum": course.status() if course else None,
                "best_rate": best["success_rate"] if best else None,
                "best_step": best["step"] if best else None,
                "release_rate": float(np.mean(releases[-50:])) if releases else 0.0,
                "last_impact": impacts[-1] if impacts else None,
                "history": history[-120:],
                "model_available": saved,
                "lesson": lesson,
                "error": error,
                "frame": visible,
                "workers": workers,
                "sample_id": sample_id,
                "run_id": directory.name,
            },
        )

    class Progress(BaseCallback):
        def __init__(self):
            super().__init__()
            self.last = 0.0
            self.last_save = initial

        def _on_rollout_start(self):
            # Change policy only between batches, before any actions/log
            # probabilities are recorded for the next PPO optimization.
            # Train the flat-road jet corrections alongside recovery drills.
            # The original driving and climb actor stays frozen.
            if (
                course
                and course.stage in ("Recovery", "Efficiency", "Full sequence")
                and control == "direct"
            ):
                from .recovery_policy import enable_efficiency

                enable_efficiency(model)

        def _on_step(self):
            nonlocal episodes, sample_id, sample_frames, last_reason, frame
            completed_sample = None
            for info in self.locals["infos"]:
                if info.get("frame"):
                    frame = info["frame"]
                    sample_frames.append(frame)
                if "episode" in info:
                    writer.write_row(
                        {**info["episode"], "t": round(time.monotonic() - start, 6)}
                    )
                    episodes += 1
                    history.append(float(info["episode"]["r"]))
                    if course and course.record(info, self.num_timesteps - initial):
                        self.training_env.env_method(
                            "set_stage", course.stage, course.level
                        )
                    if not course or info["drill"] == "Full sequence":
                        successes.append(bool(info.get("success")))
                        releases.append(info["released"])
                    last_reason = (info["drill"] + " · " if course else "") + info[
                        "reason"
                    ]
                    impacts.append(
                        info["touchdown_impact"] if info["touchdown"] else None
                    )
                    if not info.get("frame"):
                        continue
                    sample_frames.extend(info.get("settle_frames", []))
                    sample_id += 1
                    completed_sample = {
                        "schema": SCHEMA,
                        "control": control,
                        "controller": "ppo-training",
                        "config": info["frame"]["config"],
                        "lesson": lesson,
                        "drill": info.get("drill"),
                        "seed": seed,
                        "frames": sample_frames,
                        "success": bool(info.get("success")),
                        "reason": info.get("reason", "Episode ended"),
                        "reward": float(info["episode"]["r"]),
                        "max_height": max(
                            (f["position"][1] for f in sample_frames), default=0
                        ),
                    }
                    sample_frames = []
            if completed_sample is not None or time.monotonic() - self.last > 0.08:
                status(sample=completed_sample)
                self.last = time.monotonic()
            if self.num_timesteps - self.last_save >= checkpoint_interval:
                save()
                self.last_save = self.num_timesteps
            if (
                not stop
                and (self.num_timesteps - initial) % (8192 * workers) == 0
                and self.num_timesteps - initial < steps
            ):
                evaluate()
            return not stop

    try:
        status()
        model.learn(
            total_timesteps=steps, callback=Progress(), reset_num_timesteps=False
        )
        save()
        if not stop:
            evaluate()
        status("stopped" if stop else "completed")
    except Exception as exc:
        status("error", str(exc))
        raise
    finally:
        writer.close()
        monitored.close()


def main():
    p = argparse.ArgumentParser(
        description="Train the Roadster research surrogate with PPO"
    )
    p.add_argument("--run-dir", type=Path, required=True)
    p.add_argument("--config", type=Path)
    p.add_argument(
        "--lesson", choices=["drive", "landing", "recovery", "ramp"], default="drive"
    )
    p.add_argument("--steps", type=int, default=300000)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--control", choices=["targets", "direct"], default="targets")
    p.add_argument("--resume", type=Path)
    p.add_argument("--workers", type=int, choices=[1, 2, 4, 8], default=1)
    a = p.parse_args()
    if a.steps < 256 or a.steps > 10000000:
        p.error("--steps must be 256–10000000")
    train(
        a.run_dir,
        RoadsterConfig(**json.loads(a.config.read_text()))
        if a.config
        else RoadsterConfig(),
        a.lesson,
        a.steps,
        a.seed,
        a.resume,
        control=a.control,
        workers=a.workers,
    )


if __name__ == "__main__":
    main()
