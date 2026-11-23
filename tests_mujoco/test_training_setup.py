"""Training integration checks that forbid MuJoCo physics integration."""
from dataclasses import replace
import json
from pathlib import Path

import mujoco
import numpy as np
import pytest

from drone_code import path_sac_config, sim_config
from drone_code.path_reference import TimedReference
from mujoco_drone import training
from mujoco_drone.config import ExperimentConfig, PhysicsConfig, WindConfig, WIND_PROFILES
from mujoco_drone.controllers import controller_gains
from mujoco_drone.env import DroneEnv
from mujoco_drone.physics import DroneSimulation
from mujoco_drone.planning import read_geometry


@pytest.fixture(autouse=True)
def forbid_physics_steps(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("This setup check must not advance the MuJoCo simulation")
    monkeypatch.setattr(mujoco, "mj_step", forbidden)


def test_current_pid_uses_x2_mass_inertia_and_limits():
    sim = DroneSimulation()
    try:
        assert sim.config.controller == "isaac_pid"
        assert sim.config.max_tilt_degrees == 45
        assert sim.config.planning_tilt_degrees == 10
        gains = controller_gains(sim)
        inertia = np.diag(sim.audit()["inertia_body_kg_m2"])
        np.testing.assert_allclose(gains["attitude"]["kp"], inertia*[100, 100, 11.88])
        np.testing.assert_allclose(gains["attitude"]["kd"], inertia*[16, 16, 5.4])
        assert gains["height"]["kp"] == pytest.approx(sim_config.PID["height"]["kp"]*sim.total_mass/1.62)
        assert gains["xy"] == sim_config.PID["xy"]
        envelope = sim.thrust_envelope()
        assert envelope.max_total_thrust == 52
        assert envelope.horizontal_limit(0) == pytest.approx(9.81)
        assert envelope.vertical_limits() == (-5, 4)
        assert sim.data.time == 0
    finally:
        sim.close()


def test_mixer_preserves_feasible_torque_and_reports_authority_loss():
    sim = DroneSimulation()
    try:
        command = np.array([52., .8, -.4, .1])
        _, controls, saturated = sim.mix(command)
        assert saturated and sim.torque_fits
        delivered = sim.allocation_matrix @ controls
        np.testing.assert_allclose(delivered[1:], command[1:], atol=1e-12)
        assert delivered[0] < command[0]
        np.testing.assert_allclose(sim.mix([sim.total_mass*9.81, 0, 0, 0])[1], sim.total_mass*9.81/4)
        sim.mix([20, 100, 0, 0])
        assert not sim.torque_fits
        sim.reset()
        assert sim.torque_fits
    finally:
        sim.close()


@pytest.mark.parametrize("profile", list(WIND_PROFILES))
def test_all_profiles_reset_with_reproducible_wind_and_observations(profile):
    config = ExperimentConfig(protocol="isaac_path", wind=WindConfig(scenario=profile))
    env = DroneEnv(config)
    try:
        first, info = env.reset(seed=300002)
        second, repeated = env.reset(seed=300002)
        np.testing.assert_array_equal(first, second)
        assert info["wind_realization"] == repeated["wind_realization"]
        if "swing_degrees_range" in WIND_PROFILES[profile]:
            assert env.core.swing is not None
            mean_speed = np.linalg.norm(env.sim.wind.mean_wind[:2])
            intensity = info["wind_realization"]["turbulence_intensity"]
            assert env.sim.wind.gust_std[0] == pytest.approx(mean_speed*intensity)
            trace = np.array([env.core.swing.step(env.sim.dt) for _ in range(12)])
            env.reset(seed=300002)
            replay = np.array([env.core.swing.step(env.sim.dt) for _ in range(12)])
            np.testing.assert_array_equal(trace, replay)
        else:
            assert env.core.swing is None
        assert env.sim.data.time == 0
    finally:
        env.close()


def test_curriculum_boundaries_and_wind_state_survive_reset():
    env = DroneEnv(training=True)
    try:
        for step, name, bounds in [(0, "short_slow", (10, 14)), (150000, "turns", (12, 17)),
                                   (400000, "climbs_loops", (14, 20)), (800000, "full", (16, 22))]:
            env.training_step = step
            observation, info = env.reset(seed=17)
            assert info["stage"] == name
            assert env.observation_space.contains(observation)
            assert bounds[0] <= np.linalg.norm(env.sim.wind.mean_wind[:2]) <= bounds[1]
            assert env.core.swing is not None
        env.core.authority_lost_seconds = 1
        state = env.sim.read_drone_state()
        assert env.core.failure_reason(state, state["position"], path_sac_config.FAILURE) == "lost_authority"
        env.reset(seed=17)
        assert env.core.authority_lost_seconds == 0
        assert env.core.failure_reason(env.sim.read_drone_state(), env.core.sample().position, path_sac_config.FAILURE) is None
    finally:
        env.close()


def test_core_wires_controller_and_authority_counter_without_physics(monkeypatch):
    env = DroneEnv()
    try:
        env.reset(seed=3)
        def command_stub(state, *args, **kwargs):
            env.sim.torque_fits = False
            return np.zeros(4), True, np.zeros(3), np.zeros(3)
        monkeypatch.setattr(env.sim, "step_command", command_stub)
        env.core.apply_action(np.zeros(4))
        for _ in range(61):
            env.core.step(env.sim.read_drone_state())
        assert env.core.authority_lost_seconds > .5
        assert env.core.failure_reason(env.sim.read_drone_state(), env.core.sample().position,
                                       path_sac_config.FAILURE) == "lost_authority"
    finally:
        env.close()


def test_planning_clearance_uses_its_own_tilt_limit():
    sim = DroneSimulation()
    try:
        before = read_geometry(sim)[0].drone_half_size
        sim.config = replace(sim.config, max_tilt_degrees=50)
        np.testing.assert_array_equal(read_geometry(sim)[0].drone_half_size, before)
        sim.config = replace(sim.config, planning_tilt_degrees=15)
        assert np.all(read_geometry(sim)[0].drone_half_size > before)
        reference = TimedReference([[0, 0, 1.5], [2, 0, 2.5]], 100, 100, 100, 100,
                                   envelope=sim.thrust_envelope())
        for time in np.linspace(0, reference.duration, 30):
            sample = reference.sample(time)
            if np.linalg.norm(sample.velocity) > .05:
                assert np.linalg.norm(sample.velocity) <= sim.thrust_envelope().planning_speed(sample.velocity)+1e-8
    finally:
        sim.close()


def test_environment_applies_authority_failure_without_physics(monkeypatch):
    env = DroneEnv()
    try:
        env.reset(seed=3)
        def command_stub(state, *args, **kwargs):
            env.sim.torque_fits = False
            return np.zeros(4), True, np.zeros(3), np.zeros(3)
        monkeypatch.setattr(env.sim, "step_command", command_stub)
        for _ in range(6):
            _, reward, terminated, truncated, info = env.step(np.zeros(4))
            if terminated:
                break
        assert terminated and not truncated
        assert info["failure_reason"] == "lost_authority"
        assert np.isfinite(reward)
        assert env.sim.data.time == 0
    finally:
        env.close()


def test_extended_recorder_columns_are_finite_without_physics(tmp_path):
    import csv
    from mujoco_drone.recording import FlightRecorder
    env = DroneEnv()
    recorder = FlightRecorder(tmp_path/"schema.csv")
    try:
        env.reset(seed=3)
        command = env.core.pid.read(env.sim.read_drone_state(), env.core.sample(), False)
        requested, controls, saturated = env.sim.mix(command)
        env.sim.last = dict(command=command, requested=requested, controls=controls, saturated=saturated,
                            force=np.zeros(3), torque=np.zeros(3), wind=env.sim.wind.point_winds,
                            point_forces=np.zeros_like(env.sim.wind.point_winds), interval_start=0, interval_end=0)
        recorder.record(env, env.sim.read_drone_state(), env.core.sample())
    finally:
        recorder.close()
        env.close()
    with (tmp_path/"schema.csv").open() as file:
        row = next(csv.DictReader(file))
    for key in ("pid_xy_integral_m_s2_x", "pid_height_integral_N", "torque_fits",
                "authority_lost_seconds", "pid_limit_max_xy_acceleration", "delivered_thrust_N"):
        assert key in row
    assert all(np.isfinite(float(value)) for value in row.values())


@pytest.mark.parametrize("preset", training.TRAIN_RUNS)
def test_preflight_validates_curriculum_network_and_checkpoint_without_flight(tmp_path, preset):
    path = training.preflight(tmp_path/preset, buffer_size=512, run_name=preset)
    result = json.loads(path.read_text())
    assert result["status"] == "passed"
    assert result["physics_steps"] == result["training_decisions"] == result["gradient_updates"] == 0
    assert result["checkpoint_roundtrip"]
    assert len(result["curriculum_checks"]) == 21
    assert result["network_architecture"] == path_sac_config.TRAIN_RUNS[preset]["net_arch"]
    assert bool(result["continual_backprop"]) == (preset == "flight6_cbp")
    assert not list(path.parent.glob("*.zip"))
    assert result["policy"]["version"] == 3
    assert "drone_code/thrust_envelope.py" in result["policy"]["source_sha256"]


@pytest.mark.parametrize("preset", training.TRAIN_RUNS)
def test_training_gradient_updates_checkpoint_and_resume_on_synthetic_transitions(tmp_path, monkeypatch, preset):
    class SyntheticTransitions(DroneEnv):
        """Exercise SB3 orchestration; these transitions are not drone experience."""
        def reset(self, **kwargs):
            self.synthetic_steps = 0
            return super().reset(**kwargs)

        def step(self, action):
            self.synthetic_steps += 1
            info = dict(costs={"position": .1}, position_error=.1, residual_norm=float(np.linalg.norm(action)),
                        saturated_steps=0, physics_steps=0, failure_reason=None, completed=False,
                        route_type=self.route_type, stage=self.stage_name)
            return np.zeros(128, dtype=np.float32), -.1, False, self.synthetic_steps == 2, info

    monkeypatch.setattr(training, "DroneEnv", SyntheticTransitions)
    first = training.train(tmp_path/(preset+"_first"), steps=8, checkpoint_interval=4,
                           learning_starts=4, buffer_size=512, run_name=preset)
    saved = json.loads(first.with_suffix(".contract.json").read_text())
    assert saved["total_timesteps"] == 8 and saved["gradient_updates"] == 4
    assert saved["training"]["train_run"] == preset
    resumed = training.train(tmp_path/(preset+"_resume"), steps=4, resume=first,
                             learning_starts=4, buffer_size=512, run_name=preset)
    result = json.loads((resumed.parent/"training_result.json").read_text())
    assert result["timesteps"] == 12 and result["gradient_updates"] == 8
    assert (resumed.parent/"progress.csv").is_file()
    assert (resumed.parent/"episodes.csv.monitor.csv").is_file()
    env = DroneEnv()
    try:
        observation, _ = env.reset(seed=2)
        model = training.load_policy(resumed, env)
        assert env.action_space.contains(model.predict(observation, deterministic=True)[0])
        env.sim.config = replace(env.sim.config, max_tilt_degrees=50)
        env.config = replace(env.config, physics=env.sim.config)
        with pytest.raises(ValueError, match="incompatible"):
            training.validate_checkpoint(resumed, env)
    finally:
        env.close()


def test_every_active_json_config_loads():
    root = Path(__file__).resolve().parents[1]
    for path in (root/"configs").glob("*.json"):
        config = ExperimentConfig.load(path)
        assert config.physics.controller == "isaac_pid"
        assert config.physics.planning_tilt_degrees == 10


@pytest.mark.parametrize("error_type,stem", [(KeyboardInterrupt, "interrupted_model"), (RuntimeError, "crashed_model")])
def test_training_stop_preserves_model_buffer_contract_and_status(tmp_path, monkeypatch, error_type, stem):
    cls = training._model_class(path_sac_config.continual_backprop_settings("flight6_cbp"))
    def stopped(*args, **kwargs):
        raise error_type("controlled setup-test interruption")
    monkeypatch.setattr(cls, "learn", stopped)
    output = tmp_path/stem
    with pytest.raises(error_type):
        training.train(output, steps=8, buffer_size=512, run_name="flight6_cbp")
    for suffix in (".zip", ".replay.pkl", ".contract.json"):
        assert (output/(stem+suffix)).is_file()
    result = json.loads((output/"training_result.json").read_text())
    assert result["status"] == stem.removesuffix("_model")
    assert result["timesteps"] == result["gradient_updates"] == 0
    assert (output/"run.json").is_file()


def test_old_controller_selection_is_rejected():
    with pytest.raises(ValueError, match="updated"):
        PhysicsConfig(controller="original_adapted")
