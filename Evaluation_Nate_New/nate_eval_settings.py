"""The one place to choose what the evaluation in this folder runs on.

Every eval_*.py, analyze_*.py and plot_*.py here reads EVAL. To evaluate a
different model, edit EVAL (or copy one of the examples below over it) and run
the scripts again. Results go to data/<name>_*/ and figures/<name>_*/, so each
model keeps its own folders and nothing is overwritten.

Everything else (PID, residual limits, wind profiles, seeds, routes) comes from
main's drone_code/path_sac_config.py. This file has no project imports, so the
analysis scripts can read it with plain Python.
"""

EVAL = {
    # Folder prefix: data/<name>_old_wind/, data/<name>_comparison/, ...
    "name": "new_sac_flight1",

    # Shown in figure titles.
    "title": "New SAC Flight1",

    # "sac" (stable-baselines3 .zip) or "tdmpc" (TD-MPC2 .pt).
    "algorithm": "sac",

    # The run's TRAIN_RUNS entry (path_sac_config, or path_tdmpc_config for
    # TD-MPC2). It sets the model's observation and residual limits.
    "run_name": "flight1",

    # Model file, relative to the project root. None: the run's final model,
    # runs/flight_sac/<run_name>/final_model.zip (or runs/flight_tdmpc/... .pt).
    "model": "models_new_sac_nate/new_sac/flight1/final_model.zip",

    # TD-MPC2 only: True plans with MPPI, False flies the policy prior alone.
    "planner": True,

    # True: fly PID only, with no model.
    "pid_only": False,

    # Use only the first N of path_sac_config.EVAL_SEEDS, or None for all 10.
    "episodes": None,

    # eval_path_sac.py (the full evaluation) only: also fly the Dijkstra route
    # in the warehouse. The other experiments are open-scene only.
    "include_dijkstra": True,

    "gui": False,
}

# Experiments 02-06 fly these two wind profiles (names from
# path_sac_config.EVAL_WIND_PROFILES): folder suffix -> (profile, label).
# The full evaluation (eval_path_sac.py) flies every profile.
WINDS = {
    "old_wind": ("training_range", "Old Wind (2-7 m/s)"),
    "new_wind": ("gusty_top", "New Wind (18-22 m/s)"),
}

# Examples: copy one over EVAL above.
EXAMPLES = {
    "cbp_plan": {
        "name": "sac_cbp_plan",
        "title": "SAC cbp_plan",
        "algorithm": "sac",
        "run_name": "flight1_entfloor_dist_rp_cbp_plan",
        "model": None,
        "planner": True,
        "pid_only": False,
        "episodes": None,
        "include_dijkstra": True,
        "gui": False,
    },
    "tdmpc_plan_ent3e6": {
        "name": "tdmpc_plan_ent3e6",
        "title": "TD-MPC2 tdmpc_plan_ent3e6",
        "algorithm": "tdmpc",
        "run_name": "tdmpc_plan_ent3e6",
        # A checkpoint, until the run has its final model.
        "model": "runs/flight_tdmpc/tdmpc_plan_ent3e6/checkpoints/tdmpc_1600000_steps.pt",
        "planner": True,
        "pid_only": False,
        "episodes": None,
        "include_dijkstra": True,
        "gui": False,
    },
}


def controller_name(run=None):
    """The model's controller name in every results file."""
    run = EVAL if run is None else run

    if run["algorithm"] == "tdmpc":
        return "pid_tdmpc" if run["planner"] else "pid_tdmpc_prior"

    return "pid_sac"


def controller_label(run=None):
    """The model's name in figure legends."""
    run = EVAL if run is None else run

    if run["algorithm"] == "tdmpc":
        return "PID+TD-MPC2" if run["planner"] else "PID+TD-MPC2 prior"

    return "PID+SAC"


def wind_labels():
    """Folder suffix -> label, e.g. "old_wind" -> "Old Wind (2-7 m/s)"."""
    return {name: label for name, (_, label) in WINDS.items()}


def wind_names():
    """Profile -> folder suffix, e.g. "training_range" -> "old_wind"."""
    return {profile: name for name, (profile, _) in WINDS.items()}
