"""Nate's evaluation settings, applied on top of main's drone_code/path_sac_config.py.

This replaces the local copy of path_sac_config.py this folder used to have. That
copy was main's config from 2026-11-22 with these PATH_EVAL values and flight1's
residual limits. The limits are main's defaults now (RESIDUAL_LIMITS: 3.0 N,
0.3 / 0.3 / 0.1 N m), so only the evaluation settings are kept here, and every
other setting (PID, wind profiles, seeds, routes) comes from main.
"""

NATE_EVAL = {
    # Not a TRAIN_RUNS entry, so main uses its default observation and residual
    # limits for it: the ones flight1 was trained with.
    "run_name": "new_sac_flight1",
    "model": "models_new_sac_nate/new_sac/flight1/final_model.zip",
    "pid_only": False,
    "episodes": 10,
    "include_dijkstra": False,
    "gui": False,
}


def apply(path_sac_config):
    """Use NATE_EVAL as main's PATH_EVAL, so eval_settings() returns it."""
    path_sac_config.PATH_EVAL.update(NATE_EVAL)
