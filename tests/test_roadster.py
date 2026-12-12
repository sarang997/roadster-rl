"""Physical invariants and end-to-end RL/API contracts, not visual snapshots."""

import math

import numpy as np
import pytest
from fastapi.testclient import TestClient
from gymnasium.utils.env_checker import check_env

from roadster_sim.env import SCHEMA, RoadsterEnv, rollout
from roadster_sim.physics import CONTROL_DT, RoadsterConfig, Vehicle, matrix
from roadster_sim.server import create_app


def test_free_fall_and_unit_quaternion():
    v = Vehicle()
    v.p[:] = [0, 30, 0]
    for _ in range(20):
        v.step(np.zeros(9))
    assert v.v[1] == pytest.approx(-9.81 * 0.5, abs=0.02)
    assert np.linalg.norm(v.q) == pytest.approx(1, abs=1e-12)
    assert v.fan == 0 and np.sum(v.loads) == 0
    assert v.p[1] == pytest.approx(30 - 0.5 * 9.81 * 0.5**2, abs=0.02)


def test_no_gas_means_no_air_actuation():
    a = np.zeros(9)
    a[4:] = 1
    v = Vehicle()
    v.p[1] = 30
    v.gas = 0
    v.step(a)
    assert v.thrust == 0 and np.linalg.norm(v.w) == 0
    assert v.v[1] < 0


def test_gas_conservation_and_fan_not_airborne_lift():
    v = Vehicle()
    v.p[1] = 30
    a = np.zeros(9)
    a[3] = 1
    a[4] = 0.5
    a[5] = 0.2
    demand = 0.5 * v.c.lift_force + 0.2 * v.c.control_torque / 1.2
    v.step(a)
    assert v.gas == pytest.approx(
        v.c.gas_mass - demand / v.c.exhaust_velocity * CONTROL_DT
    )
    assert v.fan == 0
    assert v.w[0] > 0


def test_traction_requires_contact():
    v = Vehicle()
    v.p[1] = 30
    a = np.zeros(9)
    a[0] = 1
    v.step(a)
    assert v.v[0] == 0


def test_ramp_surface_normals_and_width():
    v = Vehicle()
    c = v.c
    points = np.array(
        [
            [c.ramp_start + c.ramp_radius, c.ramp_radius, 0],
            [c.ramp_start, 2 * c.ramp_radius, 0],
            [c.ramp_start + c.ramp_radius, c.ramp_radius, 100],
        ]
    )
    d, n = v.surfaces(points)
    np.testing.assert_allclose(n, [[-1, 0, 0], [0, -1, 0], [0, 1, 0]], atol=1e-8)
    np.testing.assert_allclose(d, [0, 0, c.ramp_radius], atol=1e-8)


def test_resting_contact_stable():
    v = Vehicle()
    for _ in range(160):
        v.step(np.zeros(9))
    assert v.p[1] == pytest.approx(
        v.c.cg_height - (v.c.dry_mass + v.gas) * 9.81 / (4 * v.c.spring), abs=0.002
    )
    assert np.linalg.norm(v.v) < 0.01 and not v.crashed


def test_observation_contract_and_seeded_randomization():
    check_env(RoadsterEnv(), skip_render_check=True)
    a = RoadsterEnv(RoadsterConfig(randomize=True), "recovery")
    b = RoadsterEnv(RoadsterConfig(randomize=True), "recovery")
    oa, _ = a.reset(seed=12)
    ob, _ = b.reset(seed=12)
    np.testing.assert_array_equal(oa, ob)
    for _ in range(10):
        oa, *_ = a.step(np.zeros(9))
        ob, *_ = b.step(np.zeros(9))
        np.testing.assert_array_equal(oa, ob)
    assert oa.shape == (42,) and oa.dtype == np.float32


def test_reference_completes_physical_ramp_sequence():
    r = rollout()
    assert r["success"], r["reason"]
    assert r["max_height"] > 18
    frames = r["frames"]
    assert any(f["phase"] == "inverted" for f in frames)
    assert any(f["released"] and max(f["loads"]) == 0 for f in frames)
    assert frames[-1]["gas"] < frames[0]["gas"]
    assert frames[-1]["speed"] < 1.5 and frames[-1]["ramp_angle"] > 165
    assert not any(f["crashed"] for f in frames)


def test_removed_fan_prevents_reference_stunt():
    r = rollout(RoadsterConfig(fan_force=0))
    assert not r["success"]


def test_invalid_inputs_rejected():
    for kw in [
        {"gas_mass": float("nan")},
        {"ramp_radius": 0},
        {"dry_mass": True},
        {"randomize": 1},
    ]:
        with pytest.raises(ValueError):
            RoadsterConfig(**kw)
    v = Vehicle()
    with pytest.raises(ValueError):
        v.step([0] * 8)
    with pytest.raises(ValueError):
        v.step([float("nan")] * 9)


def test_api_isolated_and_explicit_missing_checkpoint(tmp_path):
    with TestClient(create_app(run_dir=tmp_path)) as client:
        assert client.get("/api/roadster/config").json()["schema"] == SCHEMA
        assert client.get("/api/roadster/training").json()["status"] == "idle"
        r = client.post("/api/roadster/rollout", json={"controller": "ppo"})
        assert r.status_code == 409 and "No Roadster checkpoint" in r.json()["detail"]
        assert (
            client.post(
                "/api/roadster/train", json={"config": {"mass_typo": 2}}
            ).status_code
            == 422
        )
        assert client.post("/api/roadster/train", json={"steps": -1}).status_code == 422
        r = client.post("/api/roadster/rollout", json={"lesson": "drive"})
        assert r.status_code == 200 and r.json()["success"]


@pytest.mark.parametrize("lesson", ["drive", "landing", "recovery"])
def test_reference_preparatory_lessons(lesson):
    result = rollout(lesson=lesson)
    assert result["success"], result["reason"]


def test_airborne_shortcut_cannot_claim_ramp_progress():
    v = Vehicle()
    v.p[:] = [v.c.ramp_start + 0.1, 2 * v.c.ramp_radius - 2, 0]
    v.step(np.zeros(9))
    assert v.max_angle == 0 and not v.released


def test_saved_search_policy_lands_from_rest_without_reference(tmp_path, monkeypatch):
    from roadster_sim import env as environment

    def no_teacher(*args):
        raise AssertionError("The learned controller called the reference controller")

    monkeypatch.setattr(environment, "baseline", no_teacher)
    with TestClient(create_app(run_dir=tmp_path)) as client:
        response = client.post("/api/roadster/rollout", json={"controller": "cem"})
        assert response.status_code == 200
        replay = response.json()
        assert replay["frames"][0]["speed"] == 0
        assert replay["success"] and replay["metrics"]["angle_deg"] > 165
        assert replay["metrics"]["gas_used"] > 0
        assert (
            client.post(
                "/api/roadster/rollout", json={"controller": "search"}
            ).status_code
            == 409
        )


def test_wheel_torque_slip_and_brake_in_free_flight():
    car = Vehicle()
    car.p[1] = 30
    action = np.zeros(9)
    action[0] = 0.25
    car.step(action)
    assert np.all(car.wheel_speed > 0) and np.all(car.wheel_angle > 0)
    assert abs(car.v[0]) < 1e-12
    before = car.wheel_speed.copy()
    angle = car.wheel_angle.copy()
    car.step(np.zeros(9))
    assert np.all(car.wheel_angle > angle)
    assert np.all(car.wheel_speed <= before)
    action[0], action[2] = 0, 1
    car.step(action)
    np.testing.assert_allclose(car.wheel_speed, 0, atol=1e-8)


def test_ground_drive_rolls_and_loads_suspension():
    car = Vehicle()
    action = np.zeros(9)
    action[0] = 0.15
    for _ in range(80):
        car.step(action)
    assert car.v[0] > 1 and np.all(car.compression > 0)
    np.testing.assert_allclose(car.wheel_speed * car.c.wheel_radius, car.v[0], rtol=0.1)
    car.step([0, 0.5, 0, 0, 0, 0, 0, 0, 0])
    np.testing.assert_allclose(car.wheel_steer, [0.21, 0.21, 0, 0])


def test_wheel_spin_cannot_create_a_chassis_impact():
    # A stationary body just touches the floor while the hubs spin.
    v = Vehicle()
    v.p[1] = 0.265
    v.wheel_speed[:] = 50
    v.step(np.zeros(9))
    assert v.body_contact and v.impact < 1 and not v.crashed


def test_airtime_is_continuous_and_floor_extends_beyond_the_ramp():
    v = Vehicle()
    v.p[:] = [v.c.ramp_start + 20, 2, 0]
    for _ in range(10):
        v.step(np.zeros(9))
    assert v.airtime > 0.2
    for _ in range(40):
        v.step(np.zeros(9))
    assert v.floor_contact and v.airtime == 0 and not v.on_ramp


@pytest.mark.parametrize("lesson", ["landing", "recovery"])
def test_airborne_resets_are_clear_and_facing_the_pad(lesson):
    for arc in [180, 185]:
        env = RoadsterEnv(RoadsterConfig(ramp_angle=arc), lesson)
        for seed in range(12):
            env.reset(seed=seed)
            v = env.vehicle
            R = matrix(v.q)
            assert v.v @ R[:, 0] > 0
            assert min(v.surfaces(v.corners @ R.T + v.p)[0]) > 0
            assert min(v.surfaces(v.wheels @ R.T + v.p)[0]) > v.c.wheel_radius


def test_failed_climb_keeps_control_through_floor_and_rollout():
    from roadster_sim.control import targets

    env = RoadsterEnv(RoadsterConfig(fan_force=0))
    env.reset(seed=42)
    v = env.vehicle
    seen_flight = False
    while not env.done:
        _, reward, _, _, info = env.step(targets(env, np.zeros(9)))
        assert abs(reward) < 60
        if not env.flight:
            assert not np.any(v.action[4:])
        seen_flight |= env.flight
    assert seen_flight and not env.success and not v.released
    assert v.floor_contact and v.time - env.touchdown_time >= 2.5
    assert info["reason"] == "Returned to floor before ramp release"


def test_tumbling_midair_is_not_a_terminal_crash():
    env = RoadsterEnv()
    v = env.vehicle
    v.p[:] = [0, 8, 0]
    v.crashed = True
    for _ in range(10):
        _, _, terminated, truncated, _ = env.step(np.zeros(9))
        assert not (terminated or truncated)
    assert env.flight and not v.floor_contact


def test_ramp_tire_rolls_around_side_and_exits_under_deck():
    v = Vehicle()
    c = v.c
    x = c.ramp_start + c.ramp_radius
    edge = c.ramp_width / 2
    for side in [-1, 1]:
        points = np.array(
            [
                [x - 0.21, c.ramp_radius, side * (edge + 0.12)],
                [x + 0.05, c.ramp_radius, side * (edge + 0.12)],
                [x + 0.34, c.ramp_radius, side * (edge + 0.12)],
                [x + 0.34, c.ramp_radius, side * (edge - 0.02)],
            ]
        )
        d, n, patch = v._contacts(points, tire=True)
        assert patch.all()
        np.testing.assert_allclose(np.linalg.norm(n, axis=1), 1)
        np.testing.assert_allclose(
            d, [math.hypot(0.21, 0.12), 0.12, math.hypot(0.20, 0.12), 0.20]
        )
        assert n[0, 0] < 0 and n[2, 0] > 0 and n[3, 0] > 0
        np.testing.assert_allclose(n[1], [0, 0, side])


def test_ramp_backside_does_not_pull_car_through_deck():
    v = Vehicle()
    c = v.c
    p = np.array([[c.ramp_start + c.ramp_radius + 0.63, c.ramp_radius, 0.0]])
    d, n, ramp = v._contacts(p, tire=True)
    assert ramp[0] and d[0] > c.wheel_radius
    np.testing.assert_allclose(n, [[1.0, 0.0, 0.0]])


def test_local_service_boundary(tmp_path):
    with TestClient(create_app(run_dir=tmp_path)) as client:
        assert client.get("/api/health").json() == {"status": "ok"}
        assert (
            client.get("/roadster", follow_redirects=False).headers["location"] == "/"
        )
        assert (
            client.get("/api/health", headers={"host": "external.invalid"}).status_code
            == 400
        )
        assert (
            client.post("/api/roadster/train", json={"run_id": "../bad"}).status_code
            == 422
        )
