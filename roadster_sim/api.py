"""Roadster training, checkpoint and replay endpoints."""

import csv
import json
import re
import subprocess
import sys
import threading
import uuid
from dataclasses import asdict
from functools import lru_cache
from pathlib import Path
from typing import Literal

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, ConfigDict, Field, model_validator

from .env import LESSONS, PAD_DISTANCE, SCHEMA, rollout
from .physics import ACTIONS, RoadsterConfig
from .train import atomic_json


class Request(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    config: dict = Field(default_factory=dict)
    lesson: Literal["drive", "landing", "recovery", "ramp"] = "ramp"
    controller: Literal[
        "baseline", "random", "ppo", "best", "example", "cem", "search"
    ] = "baseline"
    seed: int = Field(default=42, ge=0, le=2**32 - 1)
    steps: int = Field(default=300000, ge=256, le=10000000)
    resume: bool = False
    run_id: str | None = Field(default=None, pattern=r"^[0-9a-f]{12}$")
    checkpoint: Literal["checkpoint", "best"] = "checkpoint"
    workers: Literal[1, 2, 4, 8] = 1
    control: Literal["targets", "direct"] = "targets"
    algorithm: Literal["ppo", "cem"] = "ppo"
    generations: int = Field(default=12, ge=1, le=100)
    realtime: bool = True

    @model_validator(mode="after")
    def validate_config(self):
        try:
            config = RoadsterConfig(**self.config)
        except (ValueError, TypeError) as exc:
            raise ValueError(str(exc)) from exc
        if self.algorithm == "cem" and (
            self.lesson != "ramp" or self.resume or config != RoadsterConfig()
        ):
            raise ValueError(
                "Full-episode search uses the default full ramp course with a fresh population."
            )
        return self


@lru_cache(maxsize=32)
def previous_rewards(root, run):
    """Join only uninterrupted latest-checkpoint continuations of one lesson."""
    parts = []
    seen = set()
    while run not in seen:
        seen.add(run)
        try:
            meta = json.loads((run / "metadata.json").read_text())
            path = Path(meta.get("resumed_from") or "")
            if path.name != "checkpoint.zip" or not re.fullmatch(
                "[0-9a-f]{12}", path.parent.name
            ):
                break
            parent = root / path.parent.name
            if parent.is_symlink() or parent in seen:
                break
            prior = json.loads((parent / "metadata.json").read_text())
            if any(
                meta.get(k) != prior.get(k) for k in ("lesson", "control", "schema")
            ):
                break
            with (parent / "episodes.monitor.csv").open(newline="") as file:
                next(file, None)
                parts.append(
                    [float(r["r"]) for r in csv.DictReader(file) if r.get("r")]
                )
            run = parent
        except (OSError, ValueError, TypeError):
            break
    return [v for part in reversed(parts) for v in part]


class RoadsterService:
    def __init__(self, root):
        self.root = Path(root) / "roadster"
        self.process = None
        self.lock = threading.Lock()
        self.current = None
        pointer = self.root / "latest.json"
        if pointer.is_file():
            try:
                candidate = self.root / json.loads(pointer.read_text())["run_id"]
                if (
                    candidate.resolve().is_relative_to(self.root.resolve())
                    and candidate.is_dir()
                ):
                    self.current = candidate
            except (ValueError, KeyError, OSError):
                pass

    def status(self, seen=None, *, history=True, replay=True):
        s = {
            "status": "idle",
            "steps": 0,
            "total_steps": 0,
            "episodes": 0,
            "history": [],
            "model_available": False,
            "error": None,
        }
        if self.current:
            worker_alive = self.process is not None and self.process.poll() is None
            if not worker_alive and not (self.current / "checkpoint.zip").exists():
                fallback = self.current / "resume-source.json"
                if fallback.is_file():
                    source = json.loads(fallback.read_text())
                    parent = self.root / source["run_id"]
                    if (parent / "checkpoint.zip").is_file() and parent != self.current:
                        self.current = parent
                        atomic_json(self.root / "latest.json", source)
                        restored = self.status(seen)
                        restored["error"] = (
                            "Training stopped before its first save. Restored the previous checkpoint."
                        )
                        return restored
            try:
                s.update(json.loads((self.current / "status.json").read_text()))
            except (OSError, ValueError):
                pass
            checkpoint = self.current / "checkpoint.zip"
            metadata = self.current / "metadata.json"
            if metadata.is_file():
                try:
                    meta = json.loads(metadata.read_text())
                    s["model_available"] = (
                        checkpoint.is_file() and meta.get("schema") == SCHEMA
                    )
                    s["control"] = meta.get("control", "direct")
                    s["legacy"] = meta.get("schema") != SCHEMA
                    if not s["legacy"]:
                        s["settings"] = {
                            key: meta[key]
                            for key in ("lesson", "control", "seed", "config")
                        }
                        s["settings"]["workers"] = meta.get("workers", 1)
                        # Resume starts a new budget. Never turn a paused run's
                        # small remainder into the default for future runs.
                        budget = meta["steps_requested"]
                        s["settings"]["steps"] = (
                            budget if budget >= 100_000 else 1_000_000
                        )
                    if s["legacy"]:
                        s.pop("sample", None)
                        s.pop("frame", None)
                except (OSError, ValueError, KeyError):
                    s["model_available"] = False
            # Monitor writes every completed episode, including earlier parts of
            # a long run; status.json only contains a recent rolling window.
            monitor = self.current / "episodes.monitor.csv"
            if history and monitor.is_file():
                try:
                    with monitor.open(newline="") as file:
                        next(file, None)
                        rewards = [
                            float(row["r"])
                            for row in csv.DictReader(file)
                            if row.get("r")
                        ]
                    if rewards:
                        s["history"] = rewards
                except (OSError, ValueError, KeyError, csv.Error):
                    pass
            if history and s.get("settings"):
                prior = previous_rewards(self.root, self.current)
                if prior:
                    s["history"] = prior + s["history"]
                s["history_episodes"] = len(s["history"])
            s["run_id"] = self.current.name
            if not history:
                s["history"] = []
            if (
                replay
                and not s.get("legacy")
                and s.get("sample_id")
                and seen != f"{self.current.name}-{s['sample_id']}"
            ):
                path = self.current / "sample.json"
                if path.is_file():
                    try:
                        sample = json.loads(path.read_text())
                        if sample["sample_id"] == s["sample_id"]:
                            s["sample"] = sample["sample"]
                    except (OSError, ValueError, KeyError):
                        pass
            if s.get("algorithm") == "cem":
                search = self.current / "search"
                if (search / "history.json").is_file():
                    history = json.loads((search / "history.json").read_text())
                    s.update(
                        steps=history[-1]["steps"],
                        episodes=len(history) * 24,
                        generation=len(history),
                        history=[h["median"] for h in history],
                        success_rate=history[-1]["successes"] / 24,
                    )
                s["search_available"] = (search / "policy.json").is_file()
                if (search / "evaluation.json").is_file():
                    s["status"] = "completed"
                elif (self.current / "stop-requested").exists() and not worker_alive:
                    s["status"] = "stopped"

            # A final checkpoint can be on disk while the worker is still exiting.
            # Keep the UI in the running state until the next run can start.
            if worker_alive and s["status"] in ("completed", "stopped", "error"):
                s["status"] = "running"
            elif s["status"] == "running" and not worker_alive:
                s["status"] = "interrupted"
                s["error"] = (
                    "Worker exited. Resume the saved checkpoint or start a new run."
                )
        return s

    def policies(self):
        rows = []
        for run in self.root.glob("*"):
            if not re.fullmatch("[0-9a-f]{12}", run.name) or run.is_symlink():
                continue
            try:
                meta = json.loads((run / "metadata.json").read_text())
                if meta.get("schema") != SCHEMA:
                    continue
                state = json.loads((run / "status.json").read_text())
                for kind in ("best", "checkpoint"):
                    path = run / (kind + ".zip")
                    if not path.is_file() or path.is_symlink():
                        continue
                    best = kind == "best"
                    rows.append(
                        dict(
                            run_id=run.name,
                            checkpoint=kind,
                            lesson=meta["lesson"],
                            control=meta["control"],
                            steps=state.get("best_step" if best else "steps") or 0,
                            rate=state.get("best_rate" if best else "success_rate"),
                            created=(run / "metadata.json").stat().st_mtime,
                        )
                    )
            except (OSError, ValueError, KeyError):
                continue
        return sorted(rows, key=lambda row: row["created"], reverse=True)

    def model(self, run_id=None, kind="checkpoint"):
        run = self.root / run_id if run_id else self.current
        if not run or run.is_symlink() or not (run / (kind + ".zip")).is_file():
            raise ValueError(
                "No Roadster checkpoint yet. Train a policy before selecting PPO."
            )
        path = run / (kind + ".zip")
        if path.is_symlink():
            raise ValueError("Invalid checkpoint")
        meta = json.loads((run / "metadata.json").read_text())
        if meta.get("schema") != SCHEMA:
            raise ValueError("Incompatible checkpoint schema")
        return path, meta

    def start(self, body):
        with self.lock:
            if self.process and self.process.poll() is None:
                raise ValueError("Roadster training is already running")
            resume = None
            if body.resume:
                resume, meta = self.model(body.run_id, body.checkpoint)
                if meta["control"] != body.control:
                    raise ValueError(
                        "Choose the saved control mode to resume this policy."
                    )
            run = self.root / uuid.uuid4().hex[:12]
            run.mkdir(parents=True)
            if resume and resume.name == "checkpoint.zip":
                atomic_json(run / "resume-source.json", {"run_id": resume.parent.name})
            atomic_json(run / "config.json", body.config)
            atomic_json(
                run / "status.json",
                {
                    "status": "running",
                    "steps": 0,
                    "total_steps": body.steps,
                    "lesson": body.lesson,
                },
            )
            cmd = [
                sys.executable,
                "-m",
                "roadster_sim.train",
                "--run-dir",
                str(run),
                "--config",
                str(run / "config.json"),
                "--control",
                body.control,
                "--lesson",
                body.lesson,
                "--steps",
                str(body.steps),
                "--seed",
                str(body.seed),
                "--workers",
                str(body.workers),
            ]
            if body.algorithm == "cem":
                cmd = [
                    sys.executable,
                    "-m",
                    "roadster_sim.search",
                    "--out",
                    str((run / "search").resolve()),
                    "--generations",
                    str(body.generations),
                    "--seed",
                    str(body.seed),
                    "--population",
                    "24",
                    "--status-file",
                    str(run / "status.json"),
                ]
                if body.realtime:
                    cmd.append("--real-time")
                atomic_json(
                    run / "status.json",
                    {
                        "algorithm": "cem",
                        "status": "running",
                        "total_steps": 0,
                        "generations": body.generations,
                        "lesson": "ramp",
                    },
                )
            if resume:
                cmd += ["--resume", str(resume)]
            with (run / "worker.log").open("w") as log:
                self.process = subprocess.Popen(
                    cmd,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    cwd=Path(__file__).resolve().parents[1],
                )
            self.current = run
            atomic_json(self.root / "latest.json", {"run_id": run.name})
            return self.status()

    def stop(self):
        with self.lock:
            if self.process and self.process.poll() is None:
                if self.current and self.status().get("algorithm") == "cem":
                    (self.current / "stop-requested").touch()
                else:
                    self.process.terminate()
        return self.status()

    def close(self):
        self.stop()
        if self.process:
            try:
                self.process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()


def create_router(root):
    service = RoadsterService(root)
    router = APIRouter(prefix="/api/roadster")

    @router.get("/config")
    def config():
        return {
            "config": asdict(RoadsterConfig()),
            "pad_distance": PAD_DISTANCE,
            "actions": ACTIONS,
            "lessons": LESSONS,
            "schema": SCHEMA,
        }

    @router.get("/training")
    def status(seen: str | None = None, history: bool = True, replay: bool = True):
        return service.status(seen, history=history, replay=replay)

    @router.get("/policies")
    def policies():
        return service.policies()

    @router.post("/train")
    def start(body: Request):
        try:
            return service.start(body)
        except ValueError as exc:
            raise HTTPException(409, str(exc)) from exc

    @router.post("/stop")
    def stop():
        return service.stop()

    @router.post("/rollout")
    def replay(body: Request):
        try:
            model = None
            if body.controller in ("cem", "search"):
                from .search import POLICY, episode

                if body.lesson != "ramp":
                    raise ValueError(
                        "The learned ramp policy requires the full ramp lesson."
                    )
                path = (
                    Path(__file__).resolve().parents[1]
                    / "examples"
                    / "roadster-learned"
                    / "policy-v4.json"
                )
                if body.controller == "search":
                    if service.current is None:
                        raise ValueError("Train a search policy first.")
                    path = service.current / "search" / "policy.json"
                if not path.is_file():
                    raise ValueError("Learned ramp weights are unavailable.")
                policy = json.loads(path.read_text())
                if policy["schema"] != POLICY:
                    raise ValueError("Incompatible ramp policy")
                result = episode(
                    policy["weights"],
                    body.seed,
                    frames=True,
                    config=RoadsterConfig(**body.config),
                )
                replay = result.pop("replay")
                return {**replay, "metrics": result, "training_seed": policy["seed"]}
            if body.controller in ("ppo", "best", "example"):
                from stable_baselines3 import PPO

                if body.controller == "example":
                    if body.lesson != "ramp":
                        raise ValueError("The example PPO policy uses the full ramp.")
                    path = (
                        Path(__file__).resolve().parents[1]
                        / "examples"
                        / "roadster-assisted"
                        / "best.zip"
                    )
                    meta = json.loads(path.with_name("metadata.json").read_text())
                    if meta["schema"] != SCHEMA or not path.is_file():
                        raise ValueError(
                            "Example checkpoint is unavailable for this version."
                        )
                else:
                    path, meta = service.model(
                        body.run_id,
                        "best" if body.controller == "best" else body.checkpoint,
                    )
                model = PPO.load(path, device="cpu")
            return rollout(
                RoadsterConfig(**body.config),
                body.lesson,
                "ppo" if model else body.controller,
                body.seed,
                model,
                meta["control"] if model else "direct",
            )
        except ValueError as exc:
            raise HTTPException(409, str(exc)) from exc

    @router.get("/artifacts")
    def artifacts():
        if not service.current:
            return {"metadata": None, "evaluation": None}
        result = {}
        for name in ["metadata", "evaluation"]:
            path = service.current / f"{name}.json"
            result[name] = json.loads(path.read_text()) if path.is_file() else None
        return result

    return router, service
