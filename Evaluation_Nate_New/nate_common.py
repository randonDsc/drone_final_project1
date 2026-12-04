"""What every eval_*.py in this folder shares: the model and run from
nate_eval_settings.EVAL, the environment it flies in, and where results go.

Import this first in an eval script: it puts drone_code on sys.path, so the
project modules (path_sac_config, path_sac_env, ...) are main's own.
"""
import sys
from pathlib import Path

EVAL_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = EVAL_DIR.parent
DRONE_CODE = PROJECT_ROOT / "drone_code"

if str(DRONE_CODE) not in sys.path:
    sys.path.insert(0, str(DRONE_CODE))

import path_sac_config  # noqa: E402

import nate_eval_settings as settings  # noqa: E402


def _settings():
    """EVAL, or a reward-sweep variant when sweep_path_sac.py runs us."""
    run = dict(settings.EVAL)
    variant = path_sac_config.sweep_variant()

    if variant is not None:
        name = f"{path_sac_config.PATH_SWEEP['base_run_name']}_{variant}"
        run.update(
            name=name, title=name, algorithm="sac", run_name=name, model=None,
            pid_only=False, include_dijkstra=False,
        )

    if run["algorithm"] not in ("sac", "tdmpc", "ppo"):
        raise SystemExit(
            f"Unknown algorithm {run['algorithm']!r}: use 'sac', 'tdmpc' or 'ppo'."
        )

    return run


run = _settings()
NAME = run["name"]
TDMPC = run["algorithm"] == "tdmpc"
PPO = run["algorithm"] == "ppo"

# The model's controller name in results ("pid_sac", "pid_tdmpc", ...).
RL = settings.controller_name(run)

# Experiments 02-06: profile -> folder suffix ("training_range" -> "old_wind").
WIND_NAMES = settings.wind_names()
PROFILES = tuple(WIND_NAMES)

if TDMPC:
    import path_tdmpc_config as tdmpc_config  # noqa: E402

    try:
        # Sets path_sac_config's task to the one the TD-MPC2 run trained on.
        _setup = tdmpc_config.activate(run["run_name"])
    except ValueError as error:
        raise SystemExit(str(error))

    _run_dir = PROJECT_ROOT / tdmpc_config.RUN_DIR / run["run_name"]
    model_path = PROJECT_ROOT / (run["model"] or _run_dir / "final_model.pt")
else:
    _setup = run["run_name"]
    _run_dir = PROJECT_ROOT / path_sac_config.RUN_DIR / run["run_name"]
    model_path = PROJECT_ROOT / (run["model"] or _run_dir / "final_model.zip")

if not run["pid_only"]:
    if not model_path.is_file():
        raise SystemExit(
            f"Model not found: {model_path}\n"
            "Set model (or pid_only) in nate_eval_settings.EVAL."
        )

    _problem = (
        tdmpc_config.incompatibility(model_path, run_name=run["run_name"])
        if TDMPC
        else path_sac_config.incompatibility(model_path, run_name=run["run_name"])
    )

    if _problem:
        raise SystemExit(_problem)

# The run's observation and residual limits; PID-only ignores them.
disturbance = path_sac_config.disturbance_settings(_setup)
residual_limits = path_sac_config.residual_limits(_setup)

seeds = path_sac_config.EVAL_SEEDS

if run["episodes"] is not None:
    seeds = seeds[:run["episodes"]]


def comparison_dir(*parts):
    """data/<name>_comparison/<parts>: summaries of both winds together."""
    return EVAL_DIR / "data" / f"{NAME}_comparison" / Path(*parts)


def wind_dir(profile, *parts):
    """data/<name>_<old_wind|new_wind>/<parts>: one wind's time series."""
    return EVAL_DIR / "data" / f"{NAME}_{WIND_NAMES[profile]}" / Path(*parts)


def timeseries_prefix(profile):
    """Start of a time-series file name, e.g. "new_sac_flight1_old_wind_"."""
    return f"{NAME}_{WIND_NAMES[profile]}_"


def new_output_dir(path):
    """Create an experiment's results folder; refuse to reuse one."""
    if path.exists():
        raise SystemExit(
            f"{path} already exists. Delete it to run this experiment again, "
            "or set a new name in nate_eval_settings.EVAL."
        )

    path.mkdir(parents=True)


def controllers():
    """{"pid_only": None, RL: policy}; policy(observation) -> action."""
    result = {"pid_only": None}

    if run["pid_only"]:
        return result

    if TDMPC:
        from path_tdmpc_agent import TDMPCPolicy

        result[RL] = TDMPCPolicy(model_path, use_planner=run["planner"])
    elif PPO:
        result[RL] = _load_ppo(model_path)
    else:
        from path_sac_policy import load_path_policy

        result[RL] = load_path_policy(model_path)

    return result


def _load_ppo(path):
    """A stable-baselines3 PPO model (Claire's), frozen and deterministic: the
    mean action, clipped to [-1, 1] by predict."""
    from stable_baselines3 import PPO as PPOModel

    model = PPOModel.load(str(path), device="cpu")

    def policy(observation):
        action, _ = model.predict(observation, deterministic=True)
        return action

    return policy


def reset_policy(policy, seed):
    """Before each flight: TD-MPC2's planner seeds its sampling per flight."""
    if TDMPC and policy is not None:
        policy.reset(seed)


def make_env(simulation_app):
    """The open-scene environment, with the run's observation and limits."""
    from path_sac_env import make_path_sac_env

    return make_path_sac_env(
        simulation_app, render_sim=run["gui"], disturbance=disturbance,
        residual_limits=residual_limits,
    )


def make_navigation_core(sim):
    """The Dijkstra route's flight loop, with the run's observation and limits."""
    from path_navigation import make_core

    return make_core(sim, disturbance=disturbance, residual_limits=residual_limits)
