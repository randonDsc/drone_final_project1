"""Settings for the path-following TD-MPC2 residual workflow.

TD-MPC2 (Hansen, Su, Wang, ICLR 2024) in place of SAC, on exactly the SAC
workflow's task: the same environment (path_sac_env.PathSacEnv), observation,
residual limits, reward, failure limits, curriculum, and evaluation. Only the
learner differs. Each TRAIN_RUNS entry names a "setup": the path_sac_config
TRAIN_RUNS entry whose task it trains on. activate() makes that entry the active
one in path_sac_config, so every shared module (env, curriculum, reward, route
bank) reads it exactly as SAC training did.

The scripts take no arguments: edit this file, then run them from the project
folder:

    /c/isaacsim/python.bat drone_code/train_path_tdmpc.py
    /c/isaacsim/python.bat drone_code/eval_path_tdmpc.py

Runs are saved under runs/flight_tdmpc/<run_name>/. Standard library plus
path_sac_config, so scripts can check settings before Isaac Sim starts.
"""
import json
from pathlib import Path

import model_contract
import path_sac_config


RUN_DIR = "runs/flight_tdmpc"
CONTRACT_FILE = "tdmpc_contract.json"

# Bump when the meaning of a saved TD-MPC2 model changes.
VERSION = 1

# ---------- What to run ----------

# Each entry:
#   mode: "fresh" (refuses a folder that already holds a model) or "resume"
#       is chosen by RESUME below; entries are always written as "fresh".
#   setup: the path_sac_config.TRAIN_RUNS entry whose task this trains on: its
#       curriculum, disturbance observation, and residual limits.
#   total_timesteps: decisions to reach, 10 per simulated second.
#   continual_backprop: True runs path_sac_config.CONTINUAL_BACKPROP on every
#       hidden layer of the world model and policy; optional, False otherwise.
#   tdmpc: optional overrides of TDMPC below for this run only, so earlier runs
#       keep their own settings and stay resumable.
TRAIN_RUNS = {
    # TD-MPC2 on flight1_entfloor_dist_rp_cbp_plan's setup, set up 2026-11-26:
    # curriculum "base_planned" (base stages plus Dijkstra routes from the route
    # bank), the disturbance-force observation (140 values), roll/pitch residual
    # limits 0.45 N m and yaw 0.05 N m, 2,000,000 steps, and Continual Backprop.
    # The SAC entropy floor has no TD-MPC2 counterpart: its policy prior uses a
    # fixed entropy coefficient (TDMPC["entropy_coef"]), and the planner adds
    # its own exploration noise.
    "tdmpc_cbp_plan": {
        "mode": "fresh",
        "setup": "flight1_entfloor_dist_rp_cbp_plan",
        "total_timesteps": 2_000_000,
        "continual_backprop": True,
    },

    # tdmpc_cbp_plan without Continual Backprop: TD-MPC2 as published. Its
    # LayerNorm and SimNorm already keep units active (tdmpc_cbp_plan's silent
    # share was 0 at 22k steps while CBP kept resetting world-model neurons,
    # which shifts the model the planner relies on). Set up 2026-11-26;
    # tdmpc_cbp_plan was paused at that point to train this one first.
    "tdmpc_plan": {
        "mode": "fresh",
        "setup": "flight1_entfloor_dist_rp_cbp_plan",
        "total_timesteps": 2_000_000,
        "continual_backprop": False,
    },

    # tdmpc_plan with a 33x smaller entropy coefficient for the policy prior,
    # set up 2026-11-30. In tdmpc_plan the prior's log-std climbed steadily
    # (-1.2 at 100k, +0.45 at 990k, +1.10 at 1.63M; the cap is +2): Q is
    # divided by its running scale, and one residual action barely moves a
    # whole flight's return, so the entropy term outweighed Q's pull on the
    # action. Training error stopped improving from about 1.2M (about 0.24 m
    # while SAC cbp_plan reached 0.22-0.23), plausibly because the planner
    # values each plan's end with an action sampled from that near-random
    # prior. tdmpc_plan was halted at about 1.63M. Only entropy_coef differs.
    "tdmpc_plan_ent3e6": {
        "mode": "fresh",
        "setup": "flight1_entfloor_dist_rp_cbp_plan",
        "total_timesteps": 2_000_000,
        "continual_backprop": False,
        "tdmpc": {"entropy_coef": 3e-6},
    },
}

TRAIN_RUN = "tdmpc_plan_ent3e6"

# To continue TRAIN_RUN after a stop: "latest" picks the newest of its
# interrupted_*, crashed_*, final_*, and checkpoints that still has a replay
# buffer; or give a model path such as
# "runs/flight_tdmpc/tdmpc_cbp_plan/checkpoints/tdmpc_400000_steps.pt".
# None starts TRAIN_RUN fresh. Stop training with Ctrl+C, which saves
# interrupted_*.
RESUME = "latest"

TRAIN_COMMON = {
    # True: resume with an empty replay buffer if its .npz is missing. The
    # random seed phase is not repeated.
    "allow_empty_replay_buffer": False,

    "seed": 0,
    "checkpoint_interval": 50_000,      # [decisions]
    "log_interval": 2_000,              # [decisions] between log lines

    # Each buffer is about 570 MB on disk. Older ones are deleted from the
    # checkpoints folder; models are all kept.
    "keep_replay_buffers": 2,

    "gui": False,
}

# ---------- TD-MPC2 ----------

# The paper's defaults for its 5M-parameter model, except where noted. Rewards
# here are about -0.01 to -1 per decision and -100 on failure, inside the
# two-hot range: symlog(1000) is about 6.9, under vmax = 10.
TDMPC = {
    # World model.
    "latent_dim": 512,
    "mlp_dim": 512,
    "enc_dim": 256,
    "num_enc_layers": 2,
    "num_q": 5,
    "simnorm_dim": 8,
    "dropout": 0.01,               # Q networks' first layer
    "num_bins": 101,
    "vmin": -10.0,                 # two-hot range, symlog space
    "vmax": 10.0,

    # Optimization.
    "lr": 3e-4,
    "enc_lr_scale": 0.3,
    "grad_clip_norm": 20.0,
    "tau": 0.01,                   # target Q Polyak rate, and the Q scale's
    "rho": 0.5,                    # temporal weight of later horizon steps
    "consistency_coef": 20.0,
    "reward_coef": 0.1,
    "value_coef": 0.1,
    "termination_coef": 1.0,       # episodic: failures end episodes
    "entropy_coef": 1e-4,
    "log_std_min": -10.0,
    "log_std_max": 2.0,

    # Fixed at SAC's gamma, not TD-MPC2's episode-length heuristic: the
    # failure penalty, cost_cap / (1 - gamma), is exact only for this value.
    "discount": path_sac_config.SAC["gamma"],

    # MPPI planning.
    "horizon": 3,
    "iterations": 6,
    "num_samples": 512,
    "num_elites": 64,
    "num_pi_trajs": 24,
    "min_std": 0.05,
    "max_std": 2.0,
    "temperature": 0.5,

    # Data. The buffer matches SAC's 500,000 (the paper uses 1M); 5,000 random
    # decisions first, as SAC's learning_starts, then that many updates at once
    # (as the paper's seed phase), then one per decision.
    "batch_size": 256,
    "buffer_size": 500_000,
    "seed_steps": 5_000,
    "updates_per_step": 1,

    "device": "auto",
}

# ---------- Evaluation ----------

# The SAC workflow's evaluation, unchanged: path_sac_config.EVAL_SEEDS (10),
# EVAL_SCENARIOS (hover, straight, turns, altitude, circle, figure-eight) and
# the Dijkstra route, each in all 8 EVAL_WIND_PROFILES: 560 flights per
# controller, the same realizations the SAC runs were evaluated on.
PATH_EVAL = {
    "run_name": "tdmpc_plan_ent3e6",

    # Model .pt, or None for the run's final_model.pt.
    "model": None,

    # True: fly PID only too, on the same seeds, as eval_path_sac.py does.
    "include_pid": True,

    # True: act by MPPI planning, as TD-MPC2 does. False: the policy prior's
    # mean alone, which is faster but not TD-MPC2's controller.
    "planner": True,

    # Use only the first N of EVAL_SEEDS, or None for all.
    "episodes": None,

    # False skips the Dijkstra route, which loads a different scene.
    "include_dijkstra": True,

    "gui": False,
}


# ---------- Derived ----------


def train_run():
    if TRAIN_RUN not in TRAIN_RUNS:
        raise ValueError(
            f"Unknown TD-MPC2 run {TRAIN_RUN}; choose from {', '.join(TRAIN_RUNS)}."
        )

    return TRAIN_RUN


def run_entry(run_name=None):
    name = run_name or train_run()

    if name not in TRAIN_RUNS:
        raise ValueError(f"Unknown TD-MPC2 run {name}.")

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


def tdmpc_settings(run_name=None):
    """TDMPC with the run's own "tdmpc" overrides applied."""
    return {**TDMPC, **run_entry(run_name).get("tdmpc", {})}


def continual_backprop_settings(run_name=None):
    if run_entry(run_name).get("continual_backprop", False):
        return dict(path_sac_config.CONTINUAL_BACKPROP)

    return None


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
    }

    if RESUME is not None:
        model = RESUME

        if RESUME == "latest":
            model = latest_model(Path(RUN_DIR) / name)

            if model is None:
                raise ValueError(
                    f'RESUME is "latest", but {RUN_DIR}/{name} has no model '
                    "with its replay buffer."
                )

        settings.update(mode="resume", resume_model=str(model))

    return settings


def policy_contract(run_name=None):
    """What a saved model needs in order to fly: the setup's SAC policy
    contract (rates, history, scales, limits, PID), marked as TD-MPC2."""
    contract = path_sac_config.policy_contract(setup_name(run_name))
    contract["workflow"] = "flight_tdmpc"
    contract["tdmpc_version"] = VERSION

    return contract


def training_contract(run_name=None):
    """What must also stay the same for training to continue. Call after
    activate(run_name)."""
    contract = {
        "setup": setup_name(run_name),
        "reward": path_sac_config.reward_settings(),
        "failure": path_sac_config.FAILURE,
        "episode": path_sac_config.EPISODE,
        "curriculum": path_sac_config.curriculum(),
        "tdmpc": tdmpc_settings(run_name),
    }
    cbp = continual_backprop_settings(run_name)

    if cbp is not None:
        contract["continual_backprop"] = cbp

    if path_sac_config.uses_planned_routes():
        contract["route_bank"] = path_sac_config.route_bank_digest()

    return contract


def write_contract(run_dir, run_name=None):
    (Path(run_dir) / CONTRACT_FILE).write_text(
        json.dumps(
            {
                "policy": policy_contract(run_name),
                "training": training_contract(run_name),
            },
            indent=2,
        ),
        encoding="utf-8",
    )


def incompatibility(model_path, run_name=None, check_training=False):
    """Why this model cannot be used here, or None if it can."""
    path = model_contract.run_folder(model_path) / CONTRACT_FILE

    if not path.is_file():
        return (
            f"{model_path}\n"
            f"has no {CONTRACT_FILE} in its run folder, so it is not a model "
            "from train_path_tdmpc.py."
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
        )

    if different:
        return (
            f"{model_path}\n"
            f"does not match the current settings: {', '.join(different)}.\n"
            "Train a new model, or restore the settings it was trained with."
        )

    return None


def replay_buffer_path_for(model_path):
    """The replay buffer saved with a model."""
    model_path = Path(model_path)
    name = model_path.stem

    if name.endswith("_model"):
        prefix = name.removesuffix("_model")
        return model_path.with_name(f"{prefix}_buffer.npz")

    steps = name.rsplit("_", 2)[1]
    return model_path.with_name(f"tdmpc_buffer_{steps}_steps.npz")


def latest_model(run_dir):
    """The newest resumable model in a run folder, relative to the project
    folder, or None. A model counts only if its replay buffer exists."""
    root = Path(__file__).resolve().parents[1]
    folder = root / run_dir

    candidates = [
        *(folder / f"{prefix}_model.pt"
          for prefix in ("interrupted", "crashed", "final")),
        *(folder / "checkpoints").glob("tdmpc_*_steps.pt"),
    ]
    candidates = [
        path for path in candidates
        if path.is_file() and replay_buffer_path_for(path).is_file()
    ]

    if not candidates:
        return None

    newest = max(candidates, key=lambda path: path.stat().st_mtime)

    try:
        return newest.relative_to(root).as_posix()
    except ValueError:
        return newest.as_posix()
