"""Train the TD-MPC2 flight residual on top of PID. Run with Isaac Sim's python.bat.

    /c/isaacsim/python.bat drone_code/train_path_tdmpc.py

Takes no arguments: set path_tdmpc_config.TRAIN_RUN (and RESUME to continue
one) first. The task is the SAC workflow's, from the run's setup entry in
path_sac_config.TRAIN_RUNS: same environment, observation, residual limits,
reward, failure limits, and curriculum (chosen by total decisions, so a resume
continues it).

The first seed_steps decisions are uniformly random; then the agent does
seed_steps updates at once and one update per decision from there on, acting
by MPPI planning with exploration noise.

Saves under runs/flight_tdmpc/<run_name>/: checkpoints/tdmpc_N_steps.pt with
tdmpc_buffer_N_steps.npz and tdmpc_state_N_steps.json, final_* or
interrupted_* (Ctrl+C) or crashed_*, TensorBoard logs, logs/progress_<time>.csv,
logs/log_<time>.txt, tdmpc_contract.json, and config_snapshot_<time>.json.
"""
import json
import time
from pathlib import Path

from isaacsim import SimulationApp

import path_sac_config
import path_tdmpc_config as config


try:
    run = config.train_settings()
    config.activate(run["run_name"])
except ValueError as error:
    raise SystemExit(str(error))

project_dir = Path(__file__).resolve().parents[1]
run_dir = project_dir / config.RUN_DIR / run["run_name"]
checkpoint_dir = run_dir / "checkpoints"

checkpoint = None
buffer_path = None

if path_sac_config.uses_planned_routes() and path_sac_config.route_bank_digest() is None:
    raise SystemExit(
        f"{run['run_name']} flies planned routes, but "
        f"{path_sac_config.ROUTE_BANK['file']} is missing. Build it first:\n"
        "    /c/isaacsim/python.bat drone_code/build_route_bank.py"
    )

if run["mode"] == "resume":
    checkpoint = project_dir / run["resume_model"]
    buffer_path = config.replay_buffer_path_for(checkpoint)

    if not checkpoint.is_file():
        raise SystemExit(f"Checkpoint not found: {checkpoint}")

    problem = config.incompatibility(
        checkpoint, run_name=run["run_name"], check_training=True
    )

    if problem:
        raise SystemExit(problem)

    if not buffer_path.is_file() and not run["allow_empty_replay_buffer"]:
        raise SystemExit(
            f"Replay buffer not found: {buffer_path}\n"
            "Set allow_empty_replay_buffer in TRAIN_COMMON to continue with an "
            "empty one."
        )
else:
    existing = [
        *run_dir.glob("*_model.pt"),
        *checkpoint_dir.glob("tdmpc_*_steps.pt"),
    ]

    if existing:
        raise SystemExit(
            f"{run_dir} already holds a model. Set RESUME = \"latest\" to "
            "continue it, or copy its TRAIN_RUNS entry under a new name."
        )

# SimulationApp must exist before any omni, pxr, or isaacsim.core import.
simulation_app = SimulationApp({"headless": not run["gui"]})


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2), encoding="utf-8")


def main():
    import numpy as np
    import torch
    from stable_baselines3.common.logger import Logger, make_output_format

    from hover_env import SimulationClosed
    from path_sac_env import make_path_sac_env
    from path_tdmpc_agent import TDMPC2, SegmentBuffer, resolve_device

    settings = config.tdmpc_settings(run["run_name"])
    cbp_settings = config.continual_backprop_settings(run["run_name"])
    device = resolve_device(settings["device"])

    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    env = make_path_sac_env(
        simulation_app,
        render_sim=run["gui"],
        disturbance=path_sac_config.disturbance_settings(),
        residual_limits=path_sac_config.residual_limits(),
    )

    obs_dim = env.observation_space.shape[0]
    action_dim = env.action_space.shape[0]
    buffer = SegmentBuffer(settings["buffer_size"], obs_dim, action_dim)

    step = 0
    episode = 0

    if checkpoint is not None:
        agent, extra = TDMPC2.load(checkpoint, device, settings=settings)
        step = int(extra["timesteps"])

        if buffer_path.is_file():
            buffer.load(buffer_path)
            print(f"Replay buffer restored: {buffer.size} transitions.", flush=True)
        else:
            print("WARNING: resuming with an empty replay buffer.", flush=True)

        episode = max(int(extra.get("episodes", 0)), buffer.last_episode() + 1)
        print(
            f"Resumed {checkpoint} at {step} steps, curriculum stage "
            f"{path_sac_config.stage_for_step(step)['name']}.",
            flush=True,
        )
    else:
        torch.manual_seed(run["seed"])
        agent = TDMPC2(obs_dim, action_dim, settings, device)
        print(
            "Started a new randomly initialized TD-MPC2 model, "
            f"{sum(p.numel() for p in agent.model.parameters() if p.requires_grad):,} "
            f"trainable parameters, on {device}.",
            flush=True,
        )

    if cbp_settings is not None:
        layers = agent.attach_continual_backprop(cbp_settings)
        print(f"Continual Backprop on {layers} hidden layers.", flush=True)

    # Generators are not saved, so a resume draws from a new stream.
    rng = np.random.default_rng(run["seed"] + step + 1)
    torch.manual_seed(run["seed"] + step + 1)

    config.write_contract(run_dir, run["run_name"])

    stamp = time.strftime("%Y%m%d_%H%M%S")
    write_json(run_dir / f"config_snapshot_{stamp}.json", {
        "run": run,
        "contract": {
            "policy": config.policy_contract(run["run_name"]),
            "training": config.training_contract(run["run_name"]),
        },
    })

    if step >= run["total_timesteps"]:
        print(f"Already at {step} steps; nothing to do.", flush=True)
        env.close()
        return

    log_dir = run_dir / "logs"
    log_dir.mkdir(exist_ok=True)

    logger = Logger(
        folder=str(log_dir),
        output_formats=[
            make_output_format("stdout", str(log_dir)),
            make_output_format("csv", str(log_dir), f"_{stamp}"),
            make_output_format("log", str(log_dir), f"_{stamp}"),
            make_output_format(
                "tensorboard", str(run_dir / "tensorboard" / f"flight_{stamp}")
            ),
        ],
    )

    def save_all(stem, buffer_stem, steps):
        """Write complete files, then move them into place."""
        model_path = stem.with_name(f"{stem.name}.pt")
        partial_model = stem.with_name(f"{stem.name}_partial.pt")
        final_buffer = buffer_stem.with_name(f"{buffer_stem.name}.npz")
        partial_buffer = buffer_stem.with_name(f"{buffer_stem.name}_partial.npz")

        agent.save(partial_model, extra={"timesteps": steps, "episodes": episode})
        buffer.save(partial_buffer)

        partial_model.replace(model_path)
        partial_buffer.replace(final_buffer)

    def save_checkpoint(steps):
        save_all(
            checkpoint_dir / f"tdmpc_{steps}_steps",
            checkpoint_dir / f"tdmpc_buffer_{steps}_steps",
            steps,
        )
        write_json(checkpoint_dir / f"tdmpc_state_{steps}_steps.json", {
            "timesteps": steps,
            "episodes": episode,
            "stage": path_sac_config.stage_for_step(steps)["name"],
            "run": run,
        })

        buffers = sorted(
            checkpoint_dir.glob("tdmpc_buffer_*_steps.npz"),
            key=lambda path: int(path.stem.split("_")[-2]),
        )

        for old in buffers[:-max(run["keep_replay_buffers"], 1)]:
            old.unlink()

        print(f"Checkpoint saved at {steps} steps.", flush=True)

    seed_steps = settings["seed_steps"]
    horizon = settings["horizon"]
    batch_size = settings["batch_size"]

    env.set_training_step(step)
    obs, _ = env.reset(seed=int(rng.integers(2**31 - 1)))
    t0 = True
    episode_step = 0
    episode_return = 0.0
    started = time.time()
    started_step = step

    try:
        while step < run["total_timesteps"]:
            env.set_training_step(step)

            if step < seed_steps:
                action = rng.uniform(-1.0, 1.0, action_dim).astype(np.float32)
            else:
                action = agent.act(obs, t0=t0, eval_mode=False)

            next_obs, reward, terminated, truncated, info = env.step(action)

            buffer.add(
                obs, action, reward, next_obs, terminated, episode, episode_step
            )

            step += 1
            episode_step += 1
            episode_return += reward
            t0 = False

            for name, value in info["costs"].items():
                logger.record_mean(f"cost/{name}", value)

            logger.record_mean("flight/position_error", info["position_error"])
            logger.record_mean("flight/residual_norm", info["residual_norm"])
            logger.record_mean(
                "flight/saturation_rate",
                info["saturated_steps"] / max(info["physics_steps"], 1),
            )
            logger.record("flight/stage", info["stage"])

            if terminated or truncated:
                failed = info["failure_reason"] is not None
                logger.record_mean("flight/failure_rate", float(failed))
                logger.record_mean("flight/completion_rate", float(info["completed"]))
                logger.record_mean(f"route_failure/{info['route_type']}", float(failed))
                logger.record_mean("rollout/ep_rew_mean", episode_return)
                logger.record_mean("rollout/ep_len_mean", episode_step)

                episode += 1
                episode_step = 0
                episode_return = 0.0
                t0 = True
                env.set_training_step(step)
                obs, _ = env.reset()
            else:
                obs = next_obs

            # An empty buffer after a resume refills before updates restart.
            if step >= seed_steps and buffer.size >= batch_size:
                updates = (
                    seed_steps if step == seed_steps
                    else settings["updates_per_step"]
                )

                if step == seed_steps:
                    print(f"Seed phase done; {updates} updates.", flush=True)

                for _ in range(updates):
                    losses = agent.update(
                        buffer.sample(batch_size, horizon, rng)
                    )

                for name, value in losses.items():
                    if name.startswith("cbp/"):
                        logger.record(name, value)
                    else:
                        logger.record_mean(name, value)

            if step % run["log_interval"] == 0:
                elapsed = max(time.time() - started, 1e-9)
                logger.record("time/total_timesteps", step)
                logger.record("time/episodes", episode)
                logger.record("time/fps", (step - started_step) / elapsed)
                logger.record("time/updates", agent.updates)
                logger.dump(step)

            if step % run["checkpoint_interval"] == 0:
                save_checkpoint(step)

        save_all(run_dir / "final_model", run_dir / "final_buffer", step)
        print(f"Saved final model in {run_dir}", flush=True)

    except (KeyboardInterrupt, SimulationClosed) as stop:
        save_all(run_dir / "interrupted_model", run_dir / "interrupted_buffer", step)
        print(f"Stopped ({type(stop).__name__}); saved in {run_dir}", flush=True)

    except Exception:
        save_all(run_dir / "crashed_model", run_dir / "crashed_buffer", step)
        print(f"Training failed; saved crashed_* in {run_dir}", flush=True)
        raise

    finally:
        env.close()


try:
    main()
finally:
    simulation_app.close()
