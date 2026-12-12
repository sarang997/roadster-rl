# Roadster RL

Train a car to climb a half-loop, release upside down, recover in midair and land on a marked road. Watch attempts in a Three.js viewport and compare touchdown speed, propellant use and forward travel.

![Roadster recovering above the ramp in the simulator](docs/roadster.jpg)

This independent simulation takes inspiration from Tesla’s Roadster demonstration. The vehicle geometry, propulsion and contact forces are estimates. See the [model assumptions and limitations](public/docs/roadster-research.md).

## Run locally

Install [uv](https://docs.astral.sh/uv/) and Node.js 22.12 or newer with npm. From the checkout, run

```sh
uv sync --locked --extra dev
npm ci
npm run build
uv run python -m roadster_sim.server
```

Open [the lab](http://127.0.0.1:8000). In **Mission**, select **Example PPO · assisted** and click **Run experiment**. Switch to **Arena** for the full ramp. The example uses a trained network and a feedback controller.

For frontend development, leave the Python server running and run `npm run dev` in a second terminal. API documentation is available at [API docs](http://127.0.0.1:8000/api/docs).

## Train a policy

**Train → Start training** runs the assisted full-course curriculum with four workers. Open the advanced controls to choose a lesson, resume an older policy or train direct PPO with all nine actuators. Direct control is harder and can take millions of steps. The other comparison modes are a scripted reference, random actions and cross-entropy search. The bundled search example has speed and braking parameters calibrated for the current pad.

The browser shows sampled episodes. Training runs in a separate process while the server stays open. Use **Stop & save** before shutting down. Checkpoints and metrics stay in `runs/roadster/`. Resume with the same control mode.

For a separate headless experiment, run

```sh
uv run roadster-train --run-dir runs/experiments/recovery-01 --lesson recovery --control direct --steps 300000 --seed 42
```

Use a fresh output directory and pass `--resume runs/experiments/recovery-01/checkpoint.zip` to continue. The UI manages its own run history.

## Project layout

| Directory | Contents |
| --- | --- |
| [roadster_sim](roadster_sim) | Rigid-body dynamics, Gymnasium environment, curriculum, trainers and FastAPI service |
| [web/src](web/src) | React controls, procedural car, cameras, replay and exhaust rendering |
| [examples](examples) | Assisted PPO checkpoint and CEM feedback weights |
| [tests](tests) | Contact physics, rewards, API behaviour and worker integration tests |

## Verify changes

```sh
uv run --extra dev python -m pytest -q
uvx ruff@0.17.8 check
uvx ruff@0.17.8 format --check
npm run build
```

Use one server process per run directory. This is a local, single-user application. Keep it on loopback and only load trusted checkpoints. The service has no remote authentication or job isolation.
