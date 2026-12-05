"""Train the PPO flight residual on top of PID. Run with Isaac Sim's python.bat.

    /c/isaacsim/python.bat drone_code/train_path_ppo.py

Takes no arguments: set path_ppo_config.TRAIN_RUN (and RESUME to continue one)
first. The task is the SAC workflow's, from the run's setup entry in
path_sac_config.TRAIN_RUNS: same environment, observation, residual limits,
reward, failure limits, and curriculum (chosen by total decisions, so a resume
continues it).

PPO collects a rollout of n_steps decisions with its current policy, trains on
it for n_epochs, and discards it. Every rollout logs dormant units per layer;
runs with continual_backprop also replace low-utility neurons.

To stop: create the file STOP in the run folder (or press Ctrl+C). Both save
interrupted_model.zip; set RESUME = "latest" to continue.

Saves under runs/flight_ppo/<run_name>/: checkpoints/ppo_N_steps.zip with
ppo_N_steps_cbp.pt and ppo_state_N_steps.json, final_* or interrupted_* or
crashed_*, TensorBoard logs, logs/progress_<time>.csv, logs/log_<time>.txt,
ppo_contract.json (also in checkpoints/), and config_snapshot_<time>.json.
"""
import json
import time
from pathlib import Path

from isaacsim import SimulationApp

import path_sac_config
import path_ppo_config as config


try:
    run = config.train_settings()
    config.activate(run["run_name"])
except ValueError as error:
    raise SystemExit(str(error))

project_dir = Path(__file__).resolve().parents[1]
run_dir = project_dir / config.RUN_DIR / run["run_name"]
checkpoint_dir = run_dir / "checkpoints"
stop_path = run_dir / run["stop_file"]

checkpoint = None

if path_sac_config.uses_planned_routes() and path_sac_config.route_bank_digest() is None:
    raise SystemExit(
        f"{run['run_name']} flies planned routes, but "
        f"{path_sac_config.ROUTE_BANK['file']} is missing. Build it first:\n"
        "    /c/isaacsim/python.bat drone_code/build_route_bank.py"
    )

if run["mode"] == "resume":
    checkpoint = project_dir / run["resume_model"]

    if not checkpoint.is_file():
        raise SystemExit(f"Checkpoint not found: {checkpoint}")

    if not config.cbp_state_path(checkpoint).is_file():
        raise SystemExit(
            f"No {config.cbp_state_path(checkpoint).name} next to {checkpoint}: "
            "a resume needs its Continual Backprop state."
        )

    problem = config.incompatibility(
        checkpoint, run_name=run["run_name"], check_training=True
    )

    if problem:
        raise SystemExit(problem)
else:
    existing = [
        *run_dir.glob("*_model.zip"),
        *checkpoint_dir.glob("ppo_*_steps.zip"),
    ]

    if existing:
        raise SystemExit(
            f"{run_dir} already holds a model. Set RESUME = \"latest\" to "
            "continue it, or copy its TRAIN_RUNS entry under a new name."
        )

if stop_path.exists():
    raise SystemExit(f"Delete {stop_path} first: it would stop training at once.")

# SimulationApp must exist before any omni, pxr, or isaacsim.core import.
simulation_app = SimulationApp({"headless": not run["gui"]})


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2), encoding="utf-8")


def main():
    import torch
    from stable_baselines3.common.callbacks import BaseCallback
    from stable_baselines3.common.logger import Logger, make_output_format
    from stable_baselines3.common.monitor import Monitor
    from stable_baselines3.common.vec_env import DummyVecEnv

    from hover_env import SimulationClosed
    from path_sac_env import make_path_sac_env
    from ppo_continual_backprop import ContinualBackpropPPO

    cbp_settings = config.continual_backprop_settings(run["run_name"])

    def save_all(model, stem):
        """Write complete files, then move them into place, so a crash during a
        save cannot leave a damaged model under the real name."""
        model_path = stem.with_name(f"{stem.name}.zip")
        cbp_path = config.cbp_state_path(model_path)
        partial_model = stem.with_name(f"{stem.name}_partial.zip")
        partial_cbp = stem.with_name(f"{stem.name}_partial_cbp.pt")

        model.save(str(partial_model))
        torch.save(model.layer_set.state_dict(), partial_cbp)

        partial_model.replace(model_path)
        partial_cbp.replace(cbp_path)

    class PathCallback(BaseCallback):
        """Advance the curriculum; log costs; save checkpoints; watch for the
        stop file."""

        stopped = False

        def _on_step(self):
            env.set_training_step(self.num_timesteps)

            for info, done in zip(self.locals["infos"], self.locals["dones"]):
                for name, value in info["costs"].items():
                    self.logger.record_mean(f"cost/{name}", value)

                self.logger.record_mean(
                    "flight/position_error", info["position_error"]
                )
                self.logger.record_mean(
                    "flight/residual_norm", info["residual_norm"]
                )
                self.logger.record_mean(
                    "flight/saturation_rate",
                    info["saturated_steps"] / max(info["physics_steps"], 1),
                )
                self.logger.record("flight/stage", info["stage"])

                if done:
                    failed = float(info["failure_reason"] is not None)
                    self.logger.record_mean("flight/failure_rate", failed)
                    self.logger.record_mean(
                        "flight/completion_rate", float(info["completed"])
                    )
                    self.logger.record_mean(
                        f"route_failure/{info['route_type']}", failed
                    )

            if self.num_timesteps % run["checkpoint_interval"] == 0:
                self.save_checkpoint()

            if stop_path.exists():
                print(f"Found {stop_path.name}: stopping.", flush=True)
                self.stopped = True
                return False

            return True

        def save_checkpoint(self):
            steps = self.num_timesteps
            save_all(self.model, checkpoint_dir / f"ppo_{steps}_steps")

            write_json(checkpoint_dir / f"ppo_state_{steps}_steps.json", {
                "timesteps": steps,
                "stage": path_sac_config.stage_for_step(steps)["name"],
                "run": run,
            })

            print(f"Checkpoint saved at {steps} steps.", flush=True)

    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    env = make_path_sac_env(
        simulation_app,
        render_sim=run["gui"],
        disturbance=path_sac_config.disturbance_settings(),
        residual_limits=path_sac_config.residual_limits(),
    )

    # Next to every model, where the evaluation looks for it.
    config.write_contract(run_dir, run["run_name"])
    config.write_contract(checkpoint_dir, run["run_name"])

    stamp = time.strftime("%Y%m%d_%H%M%S")
    write_json(run_dir / f"config_snapshot_{stamp}.json", {
        "run": run,
        "contract": config.contract(run["run_name"]),
    })

    venv = DummyVecEnv([lambda: Monitor(env)])

    try:
        if checkpoint is not None:
            model = ContinualBackpropPPO.load(
                str(checkpoint), env=venv, device=config.PPO["device"]
            )
            layers = model.attach_layers(cbp_settings, config.DORMANT_TAUS)
            layers.load_state_dict(
                torch.load(str(config.cbp_state_path(checkpoint)), weights_only=True)
            )

            # Generators are not saved, so draw from a new stream, not a repeat.
            model.set_random_seed(config.resume_seed(model.num_timesteps))

            print(
                f"Resumed {checkpoint} at {model.num_timesteps} steps, "
                "curriculum stage "
                f"{path_sac_config.stage_for_step(model.num_timesteps)['name']}.",
                flush=True,
            )
        else:
            model = ContinualBackpropPPO(
                config.POLICY, venv, verbose=1, **config.model_kwargs()
            )
            layers = model.attach_layers(cbp_settings, config.DORMANT_TAUS)
            print(
                "Started a new randomly initialized PPO model, "
                f"{sum(p.numel() for p in model.policy.parameters()):,} "
                "parameters.",
                flush=True,
            )

        print(
            f"Residual limits {path_sac_config.residual_limits()}; "
            f"Continual Backprop rate {cbp_settings['replacement_rate']} on "
            f"{len(layers.layers)} hidden layers.",
            flush=True,
        )

        env.set_training_step(model.num_timesteps)
        remaining = run["total_timesteps"] - model.num_timesteps

        if remaining <= 0:
            print(f"Already at {model.num_timesteps} steps; nothing to do.", flush=True)
            return

        # A new file set per launch, so a resume keeps the earlier history.
        log_dir = run_dir / "logs"
        log_dir.mkdir(exist_ok=True)

        model.set_logger(Logger(
            folder=str(log_dir),
            output_formats=[
                make_output_format("stdout", str(log_dir)),
                make_output_format("csv", str(log_dir), f"_{stamp}"),
                make_output_format("log", str(log_dir), f"_{stamp}"),
                make_output_format(
                    "tensorboard", str(run_dir / "tensorboard" / f"flight_{stamp}")
                ),
            ],
        ))

        callback = PathCallback()

        try:
            model.learn(
                total_timesteps=remaining,
                callback=callback,
                reset_num_timesteps=False,
            )

            if callback.stopped:
                save_all(model, run_dir / "interrupted_model")
                stop_path.unlink(missing_ok=True)
                print(f"Stopped by {stop_path.name}; saved in {run_dir}", flush=True)
            else:
                save_all(model, run_dir / "final_model")
                print(f"Saved final model in {run_dir}", flush=True)

        except (KeyboardInterrupt, SimulationClosed) as stop:
            save_all(model, run_dir / "interrupted_model")
            print(f"Stopped ({type(stop).__name__}); saved in {run_dir}", flush=True)

        except Exception:
            save_all(model, run_dir / "crashed_model")
            print(f"Training failed; saved crashed_* in {run_dir}", flush=True)
            raise

    finally:
        venv.close()


try:
    main()
finally:
    simulation_app.close()
