"""Residual SAC setup, non-flight preflight, and recorded checkpoint/resume."""
from copy import deepcopy
from dataclasses import replace
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import tempfile
import time

import numpy as np

from drone_code import path_sac_config, sim_config
from .config import ExperimentConfig, WindConfig
from .env import DroneEnv
from .experiments import json_write, source_state, versions


TRAIN_RUNS = ("flight6_cbp", "flight6_nocbp")
ISAAC_SOURCE_COMMIT = "bc51a08"


def canonical(value):
    return json.dumps(value, sort_keys=True)


def sha256(path):
    with Path(path).open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def policy_contract(env):
    source = source_state()["sha256"]
    required = ["mujoco_drone/physics.py", "mujoco_drone/weather.py", "mujoco_drone/controllers.py",
                "mujoco_drone/core.py", "mujoco_drone/env.py", "mujoco_drone/references.py",
                "mujoco_drone/config.py", "drone_code/controller.py", "drone_code/hover_task.py",
                "drone_code/wind.py", "drone_code/path_sac_policy.py", "drone_code/path_sac_config.py",
                "drone_code/sim_config.py", "drone_code/thrust_envelope.py",
                "drone_code/state_estimation.py", "drone_code/path_reference.py",
                "mujoco_drone/scenes.py", "mujoco_drone/planning.py", "drone_code/navigation.py",
                "drone_code/mapping.py", "drone_code/grid_map.py"]
    return dict(simulator="mujoco", algorithm="sac_residual", version=3,
                state_source="ground_truth_body_origin", observation_size=env.observation_space.shape[0],
                action_size=4, history_length=path_sac_config.HISTORY_LENGTH,
                rl_rate_hz=path_sac_config.RL_RATE_HZ,
                physics=env.config.to_dict()["physics"],
                pid_gains=env.core.pid.pid.gains, thrust_envelope=sim_config.THRUST_ENVELOPE,
                mixer="collective_desaturation_about_com", model=env.sim.audit(),
                mujoco_version=versions()["mujoco"],
                aerodynamics=dict(air_density=env.sim.wind.air_density,
                                  drag_coefficient=env.sim.wind.drag_coefficient,
                                  effective_area=env.sim.wind.effective_area,
                                  offsets=env.sim.wind.offsets.tolist(),
                                  area_weights=env.sim.wind.area_weights.tolist()),
                observation_scales=path_sac_config.OBSERVATION_SCALES,
                observation_clip=path_sac_config.OBSERVATION_CLIP,
                residual_limits=env.core.limits.tolist(),
                source_sha256={key: source[key] for key in required})


def validate_checkpoint(path, env, training=False):
    path = Path(path)
    sidecar = path.with_suffix(".contract.json")
    if not path.is_file() or not sidecar.is_file():
        raise ValueError("A MuJoCo SAC .zip and matching .contract.json are required. Isaac checkpoints require separate transfer validation.")
    saved = json.loads(sidecar.read_text())
    expected = policy_contract(env)
    different = [key for key, value in expected.items()
                 if canonical(saved.get("policy", {}).get(key)) != canonical(value)]
    if different:
        raise ValueError("Checkpoint incompatible with this MuJoCo backend: "+", ".join(different))
    if saved.get("model_sha256") != sha256(path):
        raise ValueError("Checkpoint hash does not match its contract")
    if training and canonical(saved.get("training", {}).get("environment")) != canonical(env.config.to_dict()):
        raise ValueError("Resume environment differs from the training configuration")
    return saved


def load_policy(path, env):
    validate_checkpoint(path, env)
    from stable_baselines3 import SAC
    model = SAC.load(str(path), device="cpu")
    if model.observation_space != env.observation_space or model.action_space != env.action_space:
        raise ValueError("Saved policy spaces do not match the flight environment")
    return model


def save_checkpoint(model, path, env, training):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    partial_model = path.with_suffix(".partial.zip")
    partial_buffer = path.with_suffix(".partial.pkl")
    model.save(str(partial_model))
    model.save_replay_buffer(str(partial_buffer))
    partial_model.replace(path)
    buffer = path.with_suffix(".replay.pkl")
    partial_buffer.replace(buffer)
    state = dict(policy=policy_contract(env), training=training,
                 total_timesteps=model.num_timesteps, gradient_updates=model._n_updates,
                 model_sha256=sha256(path), replay_sha256=sha256(buffer))
    partial_contract = path.with_suffix(".partial.json")
    json_write(partial_contract, state)
    partial_contract.replace(path.with_suffix(".contract.json"))


def _setup(config, seed, run_name, learning_starts, buffer_size):
    run_name = run_name or path_sac_config.TRAIN_RUN
    if run_name not in TRAIN_RUNS:
        raise ValueError("Choose an updated training preset: "+", ".join(TRAIN_RUNS))
    config = replace(config or ExperimentConfig(max_seconds=60, protocol="isaac_path",
                     wind=WindConfig(scenario="curriculum")), seed=seed)
    settings = deepcopy(path_sac_config.sac_settings(run_name))
    settings["device"] = "cpu"
    settings["policy_kwargs"]["use_sde"] = False
    if learning_starts is not None:
        if learning_starts < 0:
            raise ValueError("learning_starts cannot be negative")
        settings["learning_starts"] = learning_starts
    if buffer_size is not None:
        if buffer_size < 256:
            raise ValueError("buffer_size must be >= 256")
        settings["buffer_size"] = buffer_size
    cbp = path_sac_config.continual_backprop_settings(run_name)
    return config, run_name, settings, cbp


def _training_contract(env, run_name, settings, cbp):
    source = source_state()["sha256"]
    return dict(environment=env.config.to_dict(), sac=deepcopy(settings),
                train_run=run_name, continual_backprop=cbp,
                reward=env.reward_config, curriculum=path_sac_config.curriculum(run_name),
                episode=path_sac_config.EPISODE, failure=path_sac_config.FAILURE,
                completion=path_sac_config.COMPLETION,
                reference="shared Isaac TimedReference curriculum",
                source_sha256={name: source[name] for name in
                    ("mujoco_drone/training.py", "drone_code/continual_backprop.py")})


def _model_class(cbp):
    if cbp is not None:
        from drone_code.continual_backprop import ContinualBackpropSAC
        return ContinualBackpropSAC
    from stable_baselines3 import SAC
    return SAC


def _run_record(env, run_name, settings, cbp, seed, resume, steps, checkpoint_interval):
    return dict(created_utc=datetime.now(timezone.utc).isoformat(),
                training=_training_contract(env, run_name, settings, cbp),
                additional_steps=steps, seed=seed, resume=str(resume) if resume else None,
                checkpoint_interval=checkpoint_interval,
                isaac_source_commit=ISAAC_SOURCE_COMMIT,
                versions=versions(), source=source_state())


def preflight(output, seed=0, learning_starts=None, buffer_size=None, config=None,
              run_name=None):
    """Compile/reset and verify policy/checkpoints; never call mj_step or learn."""
    import torch
    torch.set_num_threads(1)
    config, run_name, settings, cbp = _setup(config, seed, run_name, learning_starts, buffer_size)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    env = None
    try:
        env = DroneEnv(config, training=True, training_run=run_name)
        training = _training_contract(env, run_name, settings, cbp)
        checks = []
        for stage in path_sac_config.curriculum(run_name):
            for route, weight in stage["route"]["weights"].items():
                if weight <= 0:
                    continue
                observation, info = env.reset(seed=seed, options={"stage": stage["name"], "route_type": route})
                if not env.observation_space.contains(observation):
                    raise ValueError("Invalid curriculum observation")
                if env.core.swing is None:
                    raise ValueError("Training wind swing was lost during reset")
                state = env.sim.read_drone_state()
                command = env.core.pid.read(state, env.core.sample(), False)
                desired = env.core.pid.desired_attitude(state, command)
                env.core.pid.acceleration_capped()
                env.core.pid.integrate(state, env.core.sample(), env.sim.dt, False)
                _, controls, saturated = env.sim.mix(command)
                if not np.all(np.isfinite(controls)) or not np.all(np.isfinite(desired)):
                    raise ValueError("Controller/mixer produced nonfinite output")
                checks.append(dict(stage=stage["name"], route=route, route_seconds=info["route_seconds"],
                                   wind=info["wind_realization"], saturated=bool(saturated)))
        if env.sim.data.time != 0 or env.core.time != 0:
            raise RuntimeError("Preflight advanced the simulation")
        model = _model_class(cbp)("MlpPolicy", env, seed=seed, verbose=0, **deepcopy(settings))
        if cbp is not None:
            model.attach_continual_backprop(cbp)
        action = model.predict(observation, deterministic=True)[0]
        if not env.action_space.contains(action):
            raise ValueError("Policy produced an invalid action")
        with tempfile.TemporaryDirectory(prefix="mujoco_preflight_") as temp:
            checkpoint = Path(temp)/"untrained.zip"
            save_checkpoint(model, checkpoint, env, training)
            restored = load_policy(checkpoint, env)
            np.testing.assert_array_equal(action, restored.predict(observation, deterministic=True)[0])
            if restored.num_timesteps != 0:
                raise RuntimeError("Preflight checkpoint contains training steps")
        result = dict(status="passed", execution="training_preflight", physics_steps=0,
                      training_decisions=0, gradient_updates=0, train_run=run_name,
                      observation_size=env.observation_space.shape[0], action_size=env.action_space.shape[0],
                      network_architecture=settings["policy_kwargs"]["net_arch"], continual_backprop=cbp,
                      checkpoint_roundtrip=True, curriculum_checks=checks, policy=policy_contract(env))
        json_write(output/"run.json", _run_record(env, run_name, settings, cbp, seed, None, 0, None))
        json_write(output/"preflight.json", result)
        return output/"preflight.json"
    except Exception as error:
        json_write(output/"error.json", dict(type=type(error).__name__, message=str(error)))
        raise
    finally:
        if env:
            env.close()


def train(output, steps=None, seed=0, resume=None, checkpoint_interval=50_000,
          learning_starts=None, buffer_size=None, config=None, run_name=None):
    config, run_name, settings, cbp = _setup(config, seed, run_name, learning_starts, buffer_size)
    steps = path_sac_config.TRAIN_RUNS[run_name]["total_timesteps"] if steps is None else steps
    if steps < 1 or checkpoint_interval < 1:
        raise ValueError("steps and checkpoint_interval must be positive")
    from stable_baselines3.common.callbacks import BaseCallback
    from stable_baselines3.common.monitor import Monitor
    from stable_baselines3.common.logger import configure
    import torch

    torch.set_num_threads(1)
    torch.manual_seed(seed)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    env = None
    monitored = None
    model = None
    try:
        env = DroneEnv(config, training=True, training_run=run_name)
        monitored = Monitor(env, str(output/"episodes.csv"),
                            info_keywords=("failure_reason", "completed", "route_type", "stage", "position_error"))
        training = _training_contract(env, run_name, settings, cbp)

        class TrainingCallback(BaseCallback):
            def _on_step(self):
                env.training_step = self.num_timesteps
                for info, done in zip(self.locals["infos"], self.locals["dones"]):
                    self.logger.record_mean("flight/position_error", info["position_error"])
                    self.logger.record_mean("flight/saturation_rate", info["saturated_steps"]/max(info["physics_steps"], 1))
                    self.logger.record_mean("flight/residual_norm", info["residual_norm"])
                    for key, value in info["costs"].items():
                        self.logger.record_mean("cost/"+key, value)
                    self.logger.record("curriculum/stage", info["stage"])
                    if done:
                        self.logger.record_mean("flight/failure_rate", float(info["failure_reason"] is not None))
                        self.logger.record_mean("flight/completion_rate", float(info["completed"]))
                if self.num_timesteps % checkpoint_interval == 0:
                    save_checkpoint(self.model, output/"checkpoints"/f"sac_{self.num_timesteps}.zip", env, training)
                    self.logger.dump(self.num_timesteps)
                    print(f"Saved checkpoint at {self.num_timesteps} decisions", flush=True)
                return True

        cls = _model_class(cbp)
        if resume:
            saved = validate_checkpoint(resume, env, training=True)
            if canonical(saved["training"]) != canonical(training):
                raise ValueError("Resume training/reward/curriculum settings differ")
            buffer = Path(resume).with_suffix(".replay.pkl")
            if not buffer.is_file() or sha256(buffer) != saved["replay_sha256"]:
                raise ValueError("Matching replay buffer is required to resume")
            model = cls.load(str(resume), env=monitored, device="cpu")
            model.load_replay_buffer(str(buffer))
            env.training_step = model.num_timesteps
            # SB3 does not checkpoint every RNG; resume is not bitwise replay.
            model.set_random_seed(seed+model.num_timesteps+1)
        else:
            model = cls("MlpPolicy", monitored, seed=seed, verbose=1, **deepcopy(settings))
        if cbp is not None:
            # As upstream, neuron ages/utilities restart on resume.
            model.attach_continual_backprop(cbp)
        model.set_logger(configure(str(output), ["stdout", "csv"]))
        json_write(output/"run.json", _run_record(env, run_name, settings, cbp, seed, resume, steps, checkpoint_interval))
        started = time.monotonic()
        try:
            model.learn(total_timesteps=steps, callback=TrainingCallback(), reset_num_timesteps=not bool(resume), log_interval=10)
        except (KeyboardInterrupt, Exception) as error:
            stem = "interrupted_model" if isinstance(error, KeyboardInterrupt) else "crashed_model"
            save_checkpoint(model, output/(stem+".zip"), env, training)
            json_write(output/"training_result.json", dict(status=stem.removesuffix("_model"),
                timesteps=model.num_timesteps, gradient_updates=model._n_updates,
                elapsed_seconds=time.monotonic()-started, checkpoint=str(output/(stem+".zip"))))
            raise
        final = output/"final_model.zip"
        save_checkpoint(model, final, env, training)
        model.logger.dump(model.num_timesteps)
        json_write(output/"training_result.json", dict(status="completed", timesteps=model.num_timesteps,
                   gradient_updates=model._n_updates, elapsed_seconds=time.monotonic()-started,
                   final_model=str(final), train_run=run_name))
        return final
    except Exception as error:
        json_write(output/"error.json", dict(type=type(error).__name__, message=str(error)))
        raise
    finally:
        if monitored:
            monitored.close()
        elif env:
            env.close()
