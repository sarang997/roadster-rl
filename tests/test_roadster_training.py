"""End-to-end worker save, load, resume and stop in temporary directories."""

import json
import time

import pytest

from roadster_sim.api import Request, RoadsterService
from roadster_sim.env import SCHEMA, RoadsterEnv


def wait_until(service, predicate, timeout=90):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        status = service.status()
        if predicate(status):
            return status
        time.sleep(0.1)
    pytest.fail(f"Worker did not reach expected state: {service.status()}")


def test_real_ppo_checkpoint_resume_and_stop(tmp_path):
    from stable_baselines3 import PPO

    service = RoadsterService(tmp_path)
    try:
        service.start(Request(lesson="drive", steps=512))
        with pytest.raises(ValueError, match="already running"):
            service.start(Request(lesson="drive", steps=512))
        result = wait_until(
            service, lambda s: s["status"] in ("completed", "error", "interrupted")
        )
        assert result["status"] == "completed", result
        assert result["steps"] == 512 and result["model_available"]
        assert result["sample"]["frames"] and result["last_reason"]
        key = f"{result['run_id']}-{result['sample_id']}"
        assert "sample" not in service.status(seen=key)
        old = service.current
        model = PPO.load(old / "checkpoint.zip")
        obs, _ = RoadsterEnv(lesson="drive").reset(seed=123)
        action, _ = model.predict(obs, deterministic=True)
        assert action.shape == (9,)
        assert json.loads((old / "metadata.json").read_text())["schema"] == SCHEMA
        assert json.loads((old / "evaluation.json").read_text())["episodes"] == 3
        service.start(Request(lesson="drive", steps=100000, resume=True))
        wait_until(service, lambda s: s["steps"] >= 100)
        service.stop()
        final = wait_until(
            service, lambda s: s["status"] in ("stopped", "error", "interrupted")
        )
        assert final["status"] == "stopped", final
        assert final["model_available"] and final["lifetime_steps"] > 512
        assert service.current != old and (old / "checkpoint.zip").is_file()
        restored = RoadsterService(tmp_path)
        assert restored.model()[0] == service.model()[0]
    finally:
        service.close()


def test_search_worker_publishes_replayable_policy(tmp_path):
    service = RoadsterService(tmp_path)
    try:
        service.start(Request(algorithm="cem", generations=1, realtime=False))
        state = wait_until(
            service,
            lambda s: s.get("search_available") or s["status"] == "interrupted",
            timeout=180,
        )
        assert state["search_available"]
        assert state["episodes"] == 24 and state["steps"] > 0
        assert (service.current / "search" / "policy.json").is_file()
    finally:
        service.close()


def test_target_policy_save_and_replay_match_evaluation(tmp_path):
    from fastapi.testclient import TestClient

    from roadster_sim.server import create_app

    with TestClient(create_app(run_dir=tmp_path)) as client:
        service = client.app.state.roadster
        service.start(Request(steps=512, lesson="ramp", control="targets"))
        state = wait_until(service, lambda s: s["status"] != "running")
        assert state["status"] == "completed", state.get("error")
        assert state["best_step"] == 512
        assert client.post(
            "/api/roadster/rollout", json={"controller": "example"}
        ).json()["success"]
        record = json.loads((service.current / "best.json").read_text())
        assert record["randomized"] == [False, True, True]
        result = client.post(
            "/api/roadster/rollout", json={"controller": "best", "lesson": "ramp"}
        ).json()
        assert result["reward"] == pytest.approx(record["rewards"][0])
        assert result["success"] == record["nominal_success"]
        assert result["control"] == "targets"
        assert all(
            f["action"][4:] == [0.0] * 5 for f in result["frames"] if f["time"] < 2
        )
        with pytest.raises(ValueError, match="control mode"):
            service.start(Request(steps=512, resume=True, control="direct"))


@pytest.mark.parametrize(
    "requested,completed,expected",
    [
        (6428, 6656, 1_000_000),
        (500_000, 493572, 500_000),
        (2_000_000, 2_000_128, 2_000_000),
    ],
)
def test_resume_budget_independent_of_remainder(
    tmp_path, requested, completed, expected
):
    service = RoadsterService(tmp_path)
    run = service.root / "test"
    run.mkdir(parents=True)
    service.current = run
    (run / "checkpoint.zip").touch()
    (run / "metadata.json").write_text(
        json.dumps(
            dict(
                schema=SCHEMA,
                control="direct",
                lesson="ramp",
                seed=42,
                config={"gas_mass": 500},
                workers=4,
                steps_requested=requested,
            )
        )
    )
    (run / "status.json").write_text(
        json.dumps(
            dict(
                status="completed" if completed >= requested else "stopped",
                steps=completed,
                total_steps=requested,
            )
        )
    )
    settings = service.status(history=False, replay=False)["settings"]
    assert settings["steps"] == expected
    assert settings["config"]["gas_mass"] == 500
