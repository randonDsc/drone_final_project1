"""The one place to choose what the evaluation in this folder runs on.

Every eval_*.py, analyze_*.py and plot_*.py here reads EVAL. To evaluate a
different model, edit EVAL (or copy one of the examples below over it) and run
the scripts again. Results go to data/<name>_*/ and figures/<name>_*/, so each
model keeps its own folders and nothing is overwritten.

Everything else (PID, residual limits, wind profiles, seeds, routes) comes from
main's drone_code/path_sac_config.py. This file has no project imports, so the
analysis scripts can read it with plain Python.
"""
import os

EVAL = {
    # Folder prefix: data/<name>_old_wind/, data/<name>_comparison/, ...
    "name": "new_sac_flight1",

    # Shown in figure titles.
    "title": "New SAC Flight1",

    # "sac" (stable-baselines3 SAC .zip), "ppo" (stable-baselines3 PPO .zip,
    # checked against its ppo_contract.json) or "tdmpc" (TD-MPC2 .pt).
    "algorithm": "sac",

    # The run's TRAIN_RUNS entry (path_sac_config, or path_tdmpc_config for
    # TD-MPC2). It sets the model's observation and residual limits.
    "run_name": "flight1",

    # Model file, relative to the project root. None: the run's final model,
    # runs/flight_sac/<run_name>/final_model.zip (or runs/flight_tdmpc/... .pt).
    "model": None,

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

# analyze_statistics.py (07): paired statistics on experiment 01's flights.
# Each flight is paired with the baseline's flight on the same route, wind and
# seed; see nate_statistics.py for the methods.
STATISTICS = {
    # What the model is compared against: None for PID only, or a MODELS name
    # (e.g. "new_sac_flight1"), whose experiment 01 must be done.
    "baseline": None,

    # Holm families for the per-condition (route x wind) tests:
    #   "wind_profile": one family per wind, 7 routes each;
    #   "all": one family of all 56 conditions.
    # With 10 seeds the smallest possible exact p is 2/2^10 = 0.00195, above
    # 0.05/56 = 0.00089, so "all" can never reject anything. The tables also
    # give the all-56 adjustment as a sensitivity column (*_holm_all).
    "family": "wind_profile",

    "bootstrap_resamples": 50000,
    "resampling_seed": 20261114,
    "confidence_level": 0.95,
    "alpha": 0.05,

    # Routes, wind profiles and seeds are main's (path_sac_config.EVAL_*), and
    # the flights must be exactly those. Extra seed-block benchmarks over
    # several winds (every wind also gets its own): name -> mean wind speed
    # range [m/s]; a group takes every profile whose mean speed range lies
    # inside it.
    "wind_groups": {
        "light_wind": (0.0, 7.0),
        "strong_wind": (10.0, 25.0),
    },

    # Setup checks run before any statistics; see analyze_statistics.py.
}


# plot_report_figures.py: the report's figures, with PID only and these models
# in the same figure. MODELS name -> legend label; every model needs
# experiments 01-07 done. PID only comes from the first model (the PID-only
# flights are the same for every model, which the script checks).
REPORT = {
    "models": {
        "new_sac_flight1": "PID + SAC flight1",
        "sac_entfloor_dist_rp": "PID + SAC entfloor_dist_rp",
        "tdmpc_plan_1600k": "PID + TD-MPC2",
        "ppo_claire_newpid": "PID + PPO",
    },
    "pid_label": "PID only",
    # Okabe-Ito colors: PID, then one per model, in order.
    "colors": ["#555555", "#E69F00", "#009E73", "#0072B2", "#CC79A7"],
}


def _model(name, title, algorithm, run_name, model=None):
    return {**EVAL, "name": name, "title": title, "algorithm": algorithm,
            "run_name": run_name, "model": model}


# Every trained model, by name. Copy one over EVAL above, or select one for a
# single command with the environment variable NATE_EVAL_MODEL, e.g.
#     set NATE_EVAL_MODEL=sac_cbp_plan
# run_all_models.py uses this to evaluate them all.
MODELS = {
    "new_sac_flight1": dict(EVAL),
    "sac_flight6_cbp": _model(
        "sac_flight6_cbp", "SAC flight6_cbp", "sac", "flight6_cbp"),
    "sac_entfloor_dist_rp": _model(
        "sac_entfloor_dist_rp", "SAC entfloor_dist_rp", "sac",
        "flight1_entfloor_dist_rp"),
    "sac_cbp_plan": _model(
        "sac_cbp_plan", "SAC cbp_plan", "sac",
        "flight1_entfloor_dist_rp_cbp_plan"),
    # Colin's, from Hugging Face (capstone2026d17A/colin-drone-sac-new-pid).
    "sac_colin_new_pid_v1": _model(
        "sac_colin_new_pid_v1", "SAC colin_sac_new_pid_v1 (Colin)", "sac",
        "colin_sac_new_pid_v1"),
    # Claire's PID + PPO residual, from her claire/drone-simulation branch
    # (also on Hugging Face: capstone2026d17A/claire-drone-residual-ppo).
    # A PPO trained here with drone_code/train_path_ppo.py: the same, with run_name
    # its setup (path_ppo_config.TRAIN_RUNS[run]["setup"]) and model
    # "runs/flight_ppo/<run>/final_model.zip".
    "ppo_claire_newpid": _model(
        "ppo_claire_newpid", "PPO ppo_newpid_s0_1p5m (Claire)", "ppo",
        "claire_ppo_newpid_s0_1p5m",
        "models/residual_ppo_newpid/ppo_newpid_s0_1p5m/ppo_v2_newpid_s0_1p5m.zip"),
    # TD-MPC2: halted at 1.63M; its last checkpoint.
    "tdmpc_plan_1600k": _model(
        "tdmpc_plan_1600k", "TD-MPC2 tdmpc_plan (1.6M)", "tdmpc", "tdmpc_plan",
        "runs/flight_tdmpc/tdmpc_plan/checkpoints/tdmpc_1600000_steps.pt"),
    # TD-MPC2: still training; a checkpoint until it has its final model.
    "tdmpc_plan_ent3e6_1200k": _model(
        "tdmpc_plan_ent3e6_1200k", "TD-MPC2 tdmpc_plan_ent3e6 (1.2M)", "tdmpc",
        "tdmpc_plan_ent3e6",
        "runs/flight_tdmpc/tdmpc_plan_ent3e6/checkpoints/tdmpc_1200000_steps.pt"),
}

MODEL_VARIABLE = "NATE_EVAL_MODEL"

if os.environ.get(MODEL_VARIABLE):
    if os.environ[MODEL_VARIABLE] not in MODELS:
        raise SystemExit(
            f"{MODEL_VARIABLE}={os.environ[MODEL_VARIABLE]!r} is not in MODELS: "
            + ", ".join(MODELS)
        )

    EVAL = dict(MODELS[os.environ[MODEL_VARIABLE]])

# Overrides STATISTICS["baseline"] for one command: "pid" or a MODELS name.
BASELINE_VARIABLE = "NATE_STATS_BASELINE"

if os.environ.get(BASELINE_VARIABLE):
    _baseline = os.environ[BASELINE_VARIABLE]

    if _baseline != "pid" and _baseline not in MODELS:
        raise SystemExit(f"{BASELINE_VARIABLE}={_baseline!r} is neither 'pid' nor in MODELS")

    STATISTICS["baseline"] = None if _baseline == "pid" else _baseline


def controller_name(run=None):
    """The model's controller name in every results file."""
    run = EVAL if run is None else run

    if run["algorithm"] == "tdmpc":
        return "pid_tdmpc" if run["planner"] else "pid_tdmpc_prior"

    if run["algorithm"] == "ppo":
        return "pid_ppo"

    return "pid_sac"


def controller_label(run=None):
    """The model's name in figure legends."""
    run = EVAL if run is None else run

    if run["algorithm"] == "tdmpc":
        return "PID+TD-MPC2" if run["planner"] else "PID+TD-MPC2 prior"

    if run["algorithm"] == "ppo":
        return "PID+PPO"

    return "PID+SAC"


def wind_labels():
    """Folder suffix -> label, e.g. "old_wind" -> "Old Wind (2-7 m/s)"."""
    return {name: label for name, (_, label) in WINDS.items()}


def wind_names():
    """Profile -> folder suffix, e.g. "training_range" -> "old_wind"."""
    return {profile: name for name, (profile, _) in WINDS.items()}
