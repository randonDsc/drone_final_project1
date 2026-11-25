"""Run layout and run ids for the residual PPO on the NEW PID (M10). Same rules as config/experiment_config.py
(checkpoint interval, smoke override, checkpoint naming, trained-on formula, forbidden seeds); the folder, the run ids
and the Continual Backprop switch differ.

Run ids (Claire, 2026-11-25). CBP is a property of the run id, so a CBP run and a plain run can never resume into
each other (the CBP settings are part of the training contract):
    ppo_newpid_s0_1p5m          main, CBP off (rate 0: dormant-unit logging only)
    ppo_newpid_cbp_s0_1p5m      main, CBP on (rate 1e-3)
    smoke_newpid_s0_<n>         smoke, CBP off
    smoke_newpid_cbp_s0_<n>     smoke, CBP on
Folder: residual_ppo/runs/ppo_newpid/<run_id>/.
"""
import re
from pathlib import Path

from config import experiment_config as _residual
from config import newpid_ppo_config as ppo_config
from config.experiment_config import (  # noqa: F401  (same rules, re-exported for the training script / audit)
    CHECKPOINT_DIR, CHECKPOINT_INTERVAL, CHECKPOINT_NAME, CONTRACT_FILE, FINAL_MODEL, LEARNING_CURVE_CHECKPOINTS,
    LOG_DIR, RESIDUAL_DIR, RUN_META_FILE, SMOKE_OVERRIDE, STATUS_FILE, STOP_FILE, SUMMARY_FILE, checkpoint_name,
    checkpoint_steps, decisions_trained_on, forbidden_reset_seeds)

ARM = "newpid"
RUNS_DIR = Path("runs") / "ppo_newpid"
MAIN_RUNS = {"ppo_newpid_s0_1p5m": False, "ppo_newpid_cbp_s0_1p5m": True}     # run id -> CBP on
SMOKE_PREFIXES = {"smoke_newpid_s0_": False, "smoke_newpid_cbp_s0_": True}
CBP_FILE_SUFFIX = "_cbp.pt"                     # <model stem>_cbp.pt next to every saved model (CBP state)

assert ppo_config.PPO["n_steps"] == _residual.ppo_config.PPO["n_steps"]   # decisions_trained_on uses it


def _smoke_cbp(run_id):
    for prefix, cbp in SMOKE_PREFIXES.items():
        if re.fullmatch(re.escape(prefix) + r"\d+", run_id):
            return cbp
    return None


def is_smoke(run_id):
    return _smoke_cbp(run_id) is not None


def run_settings(run_id, curriculum_offset=0):
    """Only the ids above. Smoke override and curriculum offset are smoke-only. settings["cbp"] = CBP settings."""
    if run_id in MAIN_RUNS:
        if curriculum_offset:
            raise ValueError("--curriculum-offset is smoke-only")
        on = MAIN_RUNS[run_id]
        return {"run_id": run_id, "smoke": False, "total_decisions": ppo_config.TOTAL_DECISIONS,
                "checkpoint_interval": CHECKPOINT_INTERVAL, "curriculum_offset": 0,
                "cbp": dict(ppo_config.CBP_ON if on else ppo_config.CBP_OFF)}
    on = _smoke_cbp(run_id)
    if on is not None:
        return {"run_id": run_id, "smoke": True, "total_decisions": SMOKE_OVERRIDE["total_decisions"],
                "checkpoint_interval": SMOKE_OVERRIDE["checkpoint_interval"],
                "curriculum_offset": int(curriculum_offset),
                "cbp": dict(ppo_config.CBP_ON if on else ppo_config.CBP_OFF)}
    raise ValueError(f"run id {run_id!r} not allowed for the newpid arm: use one of {sorted(MAIN_RUNS)} or "
                     f"{'<n> / '.join(SMOKE_PREFIXES)}<n>")


def run_contract(settings):
    contract = ppo_config.contract(settings["cbp"])
    if settings["smoke"]:
        contract["training"]["smoke_override"] = {"total_decisions": settings["total_decisions"],
                                                  "checkpoint_interval": settings["checkpoint_interval"],
                                                  "curriculum_offset": settings["curriculum_offset"]}
    return contract


def run_dir(run_id):
    return RESIDUAL_DIR / RUNS_DIR / run_id


def cbp_state_path(model_path):
    model_path = Path(model_path)
    return model_path.with_name(f"{model_path.stem}{CBP_FILE_SUFFIX}")
