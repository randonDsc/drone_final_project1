"""Settings for the path-following PPO residual workflow (Claire's residual PPO).

PPO (Schulman et al. 2017) in place of SAC, on the SAC workflow's task: the
same environment (path_sac_env.PathSacEnv), observation, reward, failure
limits, curriculum, and evaluation. Each TRAIN_RUNS entry names a "setup": the
path_sac_config TRAIN_RUNS entry whose task it trains on, which also holds the
run's residual limits. activate() makes that entry the active one in
path_sac_config, so every shared module reads it exactly as SAC training does.

Ported from Claire's residual_ppo/ on branch claire/drone-simulation (her
milestone 10, "newpid" arm, prespec amendment A12). Her hyperparameters,
network, and dormant-unit logging are kept as she trained them; the command-line
flags and run bookkeeping became this config file, as in the other workflows.

The scripts take no arguments: edit this file, then run from the project folder:

    /c/isaacsim/python.bat drone_code/train_path_ppo.py

Evaluate with Evaluation_Nate_New/eval_path_sac.py: in
Evaluation_Nate_New/nate_eval_settings.py use algorithm "ppo", run_name = the
run's setup, and model = runs/flight_ppo/<run_name>/final_model.zip.

Runs are saved under runs/flight_ppo/<run_name>/. Standard library plus
path_sac_config, so scripts can check settings before Isaac Sim starts.
"""
import json
import math
from pathlib import Path

import path_sac_config


RUN_DIR = "runs/flight_ppo"

# Next to every saved model (run folder and checkpoints/), where the evaluation
# looks for it. Same name and layout as Claire's models in models/.
CONTRACT_FILE = path_sac_config.PPO_CONTRACT_FILE

# ---------- What to run ----------

# Each entry:
#   mode: always "fresh"; RESUME below chooses a resume.
#   setup: the path_sac_config.TRAIN_RUNS entry whose task this trains on: its
#       curriculum, observation, and residual limits.
#   total_timesteps: decisions to reach, 10 per simulated second. PPO collects
#       whole rollouts, so it stops at the first multiple of n_steps past this
#       (1,500,000 -> 733 rollouts = 1,501,184).
#   continual_backprop: True replaces low-utility neurons (CONTINUAL_BACKPROP
#       below). False uses the same code at replacement rate 0, which only logs
#       dormant units and trains exactly as plain PPO.
TRAIN_RUNS = {
    # Claire's model in models/residual_ppo_newpid/ppo_newpid_s0_1p5m/, trained
    # 2026-11-28 on her branch (commit 6e28ca1): new pole-placement PID, her
    # residual limits (setup claire_ppo_newpid_s0_1p5m: 2.0134 N, 0.0665 /
    # 0.065 / 0.0327 N m, half the training-wind p95 of |PID - hover|), 512x512
    # networks, curriculum base, seed 0, Continual Backprop off.
    "ppo_newpid_s0_1p5m": {
        "mode": "fresh",
        "setup": "claire_ppo_newpid_s0_1p5m",
        "total_timesteps": 1_500_000,
        "continual_backprop": False,
    },

    # The same with Continual Backprop on: her planned comparison, not trained.
    "ppo_newpid_cbp_s0_1p5m": {
        "mode": "fresh",
        "setup": "claire_ppo_newpid_s0_1p5m",
        "total_timesteps": 1_500_000,
        "continual_backprop": True,
    },
}

TRAIN_RUN = "ppo_newpid_s0_1p5m"

# To continue TRAIN_RUN after a stop: "latest" picks the newest of its
# interrupted_*, crashed_*, final_*, and checkpoints that still has its
# Continual Backprop state (<model>_cbp.pt); or give a model path such as
# "runs/flight_ppo/ppo_newpid_s0_1p5m/checkpoints/ppo_400000_steps.zip".
# None starts TRAIN_RUN fresh. PPO keeps no replay buffer: a resume starts a
# new rollout, and the unfinished one is dropped.
RESUME = None

TRAIN_COMMON = {
    "checkpoint_interval": 50_000,      # [decisions]

    # Creating this file in the run folder stops training at the next decision
    # and saves interrupted_model.zip. Ctrl+C does the same, but Claire found
    # that under Isaac Sim on Windows a console Ctrl+C can kill the process
    # without saving; the stop file always works.
    "stop_file": "STOP",

    "gui": False,
}

# ---------- PPO ----------

# stable-baselines3 PPO keyword arguments, Claire's values. SB3 defaults are
# written out so a later SB3 version cannot change a run.
PPO = {
    "learning_rate": 3e-4,
    "n_steps": 2048,                # decisions per rollout (one environment)
    "batch_size": 256,              # 8 minibatches per epoch
    "n_epochs": 10,

    # Must equal SAC's: the failure penalty, cost_cap / (1 - gamma), is exact
    # only for this value.
    "gamma": path_sac_config.SAC["gamma"],

    "gae_lambda": 0.95,
    "clip_range": 0.2,
    "clip_range_vf": None,
    "normalize_advantage": True,
    "ent_coef": 0.001,
    "vf_coef": 0.5,
    "max_grad_norm": 0.5,
    "use_sde": False,

    # SB3 stops a rollout's epochs once the approximate KL passes 1.5 x this.
    "target_kl": 0.02,

    # Small MLPs train faster on the CPU than on the GPU with PPO.
    "device": "cpu",
    "seed": 0,
}

POLICY = "MlpPolicy"

# Separate actor and critic. ReLU like the SAC actor (SB3 PPO's default is
# Tanh); initial standard deviation exp(-1) = 0.37, since SB3's default of 1.0
# clips about a third of the action components at the start.
POLICY_KWARGS = {
    "net_arch": {"pi": [512, 512], "vf": [512, 512]},
    "activation_fn": "ReLU",
    "log_std_init": -1.0,
    "ortho_init": True,
}

# Continual Backprop for runs with continual_backprop True: path_sac_config's
# settings at Claire's rate. PPO takes about 80 optimizer steps per 2,048
# decisions (SAC takes 2,048), so the same per-step rate acts far less often.
CONTINUAL_BACKPROP = {
    **path_sac_config.CONTINUAL_BACKPROP,
    "replacement_rate": 1e-3,
}

# Dormant-unit shares logged every rollout, in every run: units whose mean
# |activation| / the layer's mean is at most this (0 = silent, a dead ReLU).
DORMANT_TAU_PRIMARY = 0.0
DORMANT_TAUS = (0.025, 0.1)

assert PPO["n_steps"] % PPO["batch_size"] == 0, "n_steps must be a multiple of batch_size"

# ---------- Derived ----------


def train_run():
    if TRAIN_RUN not in TRAIN_RUNS:
        raise ValueError(
            f"Unknown PPO run {TRAIN_RUN}; choose from {', '.join(TRAIN_RUNS)}."
        )

    return TRAIN_RUN


def run_entry(run_name=None):
    name = run_name or train_run()

    if name not in TRAIN_RUNS:
        raise ValueError(f"Unknown PPO run {name}.")

    return TRAIN_RUNS[name]


def setup_name(run_name=None):
    setup = run_entry(run_name)["setup"]

    if setup not in path_sac_config.TRAIN_RUNS:
        raise ValueError(f"Setup {setup} is not in path_sac_config.TRAIN_RUNS.")

    return setup


def activate(run_name=None):
    """Make the run's setup the active path_sac_config run, so the shared env,
    curriculum, and contracts read it. Returns the setup's name."""
    setup = setup_name(run_name)
    path_sac_config.TRAIN_RUN = setup

    return setup


def policy_kwargs():
    """SB3 policy_kwargs (imports torch for the activation)."""
    import torch

    return {
        **POLICY_KWARGS,
        "net_arch": {k: list(v) for k, v in POLICY_KWARGS["net_arch"].items()},
        "activation_fn": getattr(torch.nn, POLICY_KWARGS["activation_fn"]),
    }


def model_kwargs():
    """Everything passed to PPO(POLICY, env, ...)."""
    return {**PPO, "policy_kwargs": policy_kwargs()}


def continual_backprop_settings(run_name=None):
    """The run's CBP settings; replacement rate 0 (logging only) when off."""
    if run_entry(run_name).get("continual_backprop", False):
        return dict(CONTINUAL_BACKPROP)

    return {**CONTINUAL_BACKPROP, "replacement_rate": 0.0}


def rollouts(total):
    return math.ceil(total / PPO["n_steps"])


def train_settings():
    name = train_run()
    entry = TRAIN_RUNS[name]

    settings = {
        **TRAIN_COMMON,
        "mode": entry["mode"],
        "resume_model": None,
        "run_name": name,
        "setup": entry["setup"],
        "total_timesteps": entry["total_timesteps"],
        "seed": PPO["seed"],
    }

    if RESUME is not None:
        model = RESUME

        if RESUME == "latest":
            model = latest_model(Path(RUN_DIR) / name)

            if model is None:
                raise ValueError(
                    f'RESUME is "latest", but {RUN_DIR}/{name} has no model '
                    "with its Continual Backprop state."
                )

        settings.update(mode="resume", resume_model=str(model))

    return settings


def resume_seed(steps):
    """The seed a resume at `steps` continues with: a new stream, never one of
    the evaluation seeds, so no training flight repeats an evaluation flight."""
    seed = PPO["seed"] + steps + 1

    while seed in path_sac_config.EVAL_SEEDS:
        seed += len(path_sac_config.EVAL_SEEDS)

    return seed


def policy_contract(run_name=None):
    """What a saved model needs in order to fly: its setup's policy contract.
    The evaluation compares it with path_sac_config.policy_contract(setup)."""
    return path_sac_config.policy_contract(setup_name(run_name))


def continual_backprop_record(run_name=None):
    return {
        **continual_backprop_settings(run_name),
        "dormant_tau_primary": DORMANT_TAU_PRIMARY,
        "dormant_taus_descriptive": list(DORMANT_TAUS),
    }


def training_contract(run_name=None):
    """What must also stay the same for training to continue. Call after
    activate(run_name). reward, failure, episode, and curriculum are the
    settings the evaluation checks against main's (PPO_SHARED_TRAINING)."""
    contract = {
        "algorithm": "PPO",
        "setup": setup_name(run_name),
        "ppo": PPO,
        "policy": POLICY,
        "policy_kwargs": POLICY_KWARGS,
        "total_decisions": run_entry(run_name)["total_timesteps"],
        "reward": path_sac_config.reward_settings(),
        "failure": path_sac_config.FAILURE,
        "episode": path_sac_config.EPISODE,
        "curriculum": path_sac_config.curriculum(),
        "continual_backprop": continual_backprop_record(run_name),
    }

    if path_sac_config.uses_planned_routes():
        contract["route_bank"] = path_sac_config.route_bank_digest()

    return contract


def contract(run_name=None):
    return {
        "policy": policy_contract(run_name),
        "training": training_contract(run_name),
    }


def write_contract(folder, run_name=None):
    (Path(folder) / CONTRACT_FILE).write_text(
        json.dumps(contract(run_name), indent=2), encoding="utf-8"
    )


def incompatibility(model_path, run_name=None, check_training=False):
    """Why this model cannot be used here, or None if it can. Reads the
    contract next to the model."""
    path = Path(model_path).parent / CONTRACT_FILE

    if not path.is_file():
        return (
            f"{model_path}\n"
            f"has no {CONTRACT_FILE} next to it, so it is not a model from "
            "train_path_ppo.py."
        )

    saved = json.loads(path.read_text(encoding="utf-8"))
    groups = [("policy", policy_contract(run_name))]

    if check_training:
        groups.append(("training", training_contract(run_name)))

    different = []

    for group, expected in groups:
        expected = json.loads(json.dumps(expected))
        stored = saved.get(group, {})
        different += sorted(
            f"{group}.{name}"
            for name in set(expected) | set(stored)
            if stored.get(name) != expected.get(name)
            # Recorded, but raising it to train longer is a valid resume.
            and (group, name) != ("training", "total_decisions")
        )

    if different:
        return (
            f"{model_path}\n"
            f"does not match the current settings: {', '.join(different)}.\n"
            "Train a new model, or restore the settings it was trained with."
        )

    return None


def cbp_state_path(model_path):
    """The Continual Backprop state saved next to a model (not in the zip)."""
    model_path = Path(model_path)
    return model_path.with_name(f"{model_path.stem}_cbp.pt")


def latest_model(run_dir):
    """The newest resumable model in a run folder, relative to the project
    folder, or None. A model counts only if its CBP state exists."""
    root = Path(__file__).resolve().parents[1]
    folder = root / run_dir

    candidates = [
        *(folder / f"{prefix}_model.zip"
          for prefix in ("interrupted", "crashed", "final")),
        *(folder / "checkpoints").glob("ppo_*_steps.zip"),
    ]
    candidates = [
        path for path in candidates
        if path.is_file() and cbp_state_path(path).is_file()
    ]

    if not candidates:
        return None

    newest = max(candidates, key=lambda path: path.stat().st_mtime)

    try:
        return newest.relative_to(root).as_posix()
    except ValueError:
        return newest.as_posix()
