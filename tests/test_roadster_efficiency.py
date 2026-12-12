import numpy as np
import torch
from stable_baselines3 import PPO

from roadster_sim.curriculum import Curriculum, RampPractice
from roadster_sim.physics import RoadsterConfig
from roadster_sim.recovery_policy import enable_efficiency, enable_recovery


def test_efficiency_resume_and_routing(tmp_path):
    env = RampPractice(RoadsterConfig(), False, "Efficiency")
    model = PPO(
        "MlpPolicy", env, n_steps=16, batch_size=16, n_epochs=1, seed=1, device="cpu"
    )
    enable_recovery(model)
    obs = env.reset(seed=1)[0]
    batch = np.stack([obs] * 3)
    batch[1, 19] = 0.2
    batch[2, 20] = 1.0
    before = model.predict(batch, deterministic=True)[0]
    enable_efficiency(model)
    np.testing.assert_array_equal(before, model.predict(batch, deterministic=True)[0])
    with torch.no_grad():
        model.policy.road_delta.bias[1] += 0.5
    after = model.predict(batch, deterministic=True)[0]
    assert before[0, 5] != after[0, 5]
    np.testing.assert_array_equal(before[1:], after[1:])
    np.testing.assert_array_equal(before[:, :4], after[:, :4])
    model.learn(16)
    assert model.policy.road_delta.weight.abs().sum() > 0
    model.save(tmp_path / "policy")
    restored = PPO.load(tmp_path / "policy", env=env)
    np.testing.assert_array_equal(
        model.predict(batch, deterministic=True)[0],
        restored.predict(batch, deterministic=True)[0],
    )
    restored.learn(16, reset_num_timesteps=False)


def test_efficiency_requires_clean_economical_success():
    course = Curriculum(RoadsterConfig(), {"stage": "Full sequence"})
    info = dict(
        stage="Efficiency",
        drill="Full sequence",
        episode={},
        success=False,
        clean_entry=True,
        road_gas=0.0,
        rollout_gas=0.0,
    )
    for step in range(40):
        assert not course.record(info, step)
    info.update(success=True, road_gas=course.road_limit + 1)
    for step in range(40):
        assert not course.record(info, step)
    info.update(road_gas=0.0)
    for step in range(10):
        course.record(info, step)
    assert Curriculum(RoadsterConfig(), course.checkpoint()).stage == "Full sequence"


def test_ground_gas_tracks_real_consumption():
    env = RampPractice(RoadsterConfig(), False, "Efficiency")
    env.reset(seed=1)
    action = np.zeros(9)
    for _ in range(10):
        env.step(action)
    gas = env.vehicle.gas
    action[6] = 0.25
    info = env.step(action)[-1]
    assert info["road_gas"] == gas - env.vehicle.gas > 0
    assert info["rollout_gas"] == 0
    assert env.reset(seed=1)[1]["road_gas"] == 0


def test_gas_cost_only_on_flat_ground(monkeypatch):
    from roadster_sim.env import RoadsterEnv

    # Hold the trajectory fixed so the only difference is propellant spent.
    def score(phase, spent):
        env = RoadsterEnv(lesson="ramp", capture=False)
        v = env.vehicle
        v.floor_contact = phase in ("road", "rollout", "touchdown")
        v.floor_loads[:] = 4000 if v.floor_contact else 0
        v.on_ramp = phase == "climb"
        if v.on_ramp:
            v.p[0] = v.c.ramp_start + 1
        v.released = env.flight = phase in ("air", "rollout", "touchdown")
        if phase == "air":
            v.p[1] = 5.0
        if phase == "rollout":
            env.touchdown_time = 0.0
            v.time = 0.5
            env.touchdown_position = v.p.copy()
            env.last_rollout_x = v.p[0]
        monkeypatch.setattr(
            v, "advance", lambda action: setattr(v, "gas", v.gas - spent)
        )
        return env.step(np.zeros(9))[1]

    for phase, cost in [
        ("road", 0.20),
        ("climb", 0.0),
        ("air", 0.0),
        ("touchdown", 0.0),
        ("rollout", 0.175),
    ]:
        assert np.isclose(score(phase, 0.0) - score(phase, 1.0), cost)
