# Roadster RL

[**Watch the demo on X ↗**](https://x.com/BhatnagarSarang/status/2132206200871936458?s=20)

Train a simulated Roadster to climb a half-loop, flip upright in midair and land on the road. The demo shows selected attempts from direct PPO training and replay, including the failures.

[![Roadster recovering above the ramp](web/public/roadster.jpg)](https://x.com/BhatnagarSarang/status/2132206200871936458?s=20)

## Run locally

Install [uv](https://docs.astral.sh/uv/) and Node.js 22.12+ with npm. From the repository root, run

```sh
uv sync --locked
npm --prefix web ci
npm --prefix web run build
uv run python -m roadster_sim.server
```

Open [the lab](http://127.0.0.1:8000). Select **Mission → Example PPO · assisted → Run experiment** to try the bundled controller. Choose **Arena** to see the whole ramp.

## Train

**Train → Start training** uses assisted PPO with a feedback controller. For the control mode shown in the video, choose **Direct** in the advanced training settings. The policy controls all nine actuators. The selected run in the video used a 500 kg gas budget.

Use **Stop & save** before closing the server. Resume with the same control mode. The browser shows sampled episodes and stores runs locally in `runs/roadster/`.

## Development

- [roadster_sim/](roadster_sim/) — Python physics, Gymnasium environment, training and API
- [web/](web/) — React and Three.js viewer. Run `npm --prefix web run dev` alongside the API for live edits.
- [policies/](policies/) — assisted PPO and cross-entropy search examples
- [tests/](tests/) — run `uv run --extra dev python -m pytest -q`

This independent simulation uses [estimated vehicle and ramp parameters](web/public/docs/roadster-research.md). Keep the single-user server on localhost and load only trusted checkpoints.
