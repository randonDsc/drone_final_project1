"""PPO for the residual on the NEW PID (team main f0ea730; M10, decided by Claire 2026-11-25, prespec A12).

Same API as config/ppo_config.py, so the training script and the audit take either module. Differences from the
M6 residual arm, all decided by Claire (docs/milestone10_newpid_plan.md, section 8):
  - Residual limits = option (c): 50% of the training-wind p95 of |PID - hover| per axis (part C,
    results/newpid/pid_validation/summary.json), rounded to 4 decimals: 2.0134 N / 0.0665 / 0.0650 / 0.0327 N m.
  - Rotor-correction budget fraction 0.04 (team: path_sac_config.ROTOR_CORRECTION_FRACTION = 0.02; option (c)
    needs >= 0.03625). OUR value: the team module and its constants are not edited or patched. PathCore checks the
    TEAM limits against the TEAM budget when it is built; apply_limits() then replaces core.limits and re-checks
    with our fraction (newpid_budget()).
  - net_arch 512x512 for actor and critic (every M10 arm uses the same size).
  - Continual Backprop: an on/off switch per run (config/newpid_experiment_config.py); CBP_ON = rate 1e-3.
    Dormant units are logged in every run (CBP off = rate 0, logging only).
Everything else (PPO keyword arguments incl. seed 0 and target_kl 0.02, ReLU, log_std_init -1.0, budget 1.5M,
curriculum "base", reward, failure, episode) is the residual arm's.

Importable without Isaac and without torch.
"""
import math

import numpy as np

import hover_task
import path_sac_config
import path_sac_policy
from config import ppo_config as _residual

ARM = "newpid"
POLICY = _residual.POLICY
PPO = dict(_residual.PPO)
PROVISIONAL = _residual.PROVISIONAL

NET_ARCH = {"pi": [512, 512], "vf": [512, 512]}
ACTIVATION_FN = _residual.ACTIVATION_FN         # ReLU
LOG_STD_INIT = _residual.LOG_STD_INIT           # -1.0
ORTHO_INIT = _residual.ORTHO_INIT

TOTAL_DECISIONS = _residual.TOTAL_DECISIONS     # 1,500,000 (733 rollouts = 1,501,184)
CURRICULUM_NAME = _residual.CURRICULUM_NAME     # "base"

# ---------- residual limits, option (c) ----------
# p95 of |PID - hover| over the 4 training-stage winds (448k physics steps, validation seeds 400000-400009):
# 4.026829 N, 0.133057 / 0.129923 / 0.065314 N m; 50% of each, rounded to 4 decimals.
RESIDUAL_LIMITS = {
    "thrust": 2.0134,          # [N]
    "roll_torque": 0.0665,     # [N m]
    "pitch_torque": 0.0650,    # [N m]
    "yaw_torque": 0.0327,      # [N m]
}
ROTOR_CORRECTION_FRACTION = 0.04
LIMITS_BASIS = "0.5 x training-wind p95 of |PID - hover| per axis (part C), rounded to 4 decimals"

# ---------- Continual Backprop ----------
CBP_RATE = 1e-3
_CBP_COMMON = {"maturity": 50, "decay": 0.99, "bias_correction": True}   # team module defaults (path_sac_config)
CBP_OFF = {"replacement_rate": 0.0, **_CBP_COMMON}
CBP_ON = {"replacement_rate": CBP_RATE, **_CBP_COMMON}
DORMANT_TAU_PRIMARY = 0.0                       # pre-registered (A12): silent share, mean |activation| == 0
DORMANT_TAUS_DESCRIPTIVE = (0.025, 0.1)         # descriptive extras only (A12)

assert PPO == _residual.PPO
assert PPO["gamma"] == path_sac_config.SAC["gamma"]
assert set(RESIDUAL_LIMITS) == set(path_sac_config.RESIDUAL_LIMITS)


def limits_array():
    """RESIDUAL_LIMITS in the order PathCore uses (hover_task.residual_limits_array)."""
    return hover_task.residual_limits_array(RESIDUAL_LIMITS)


def rotor_budget(total_mass, fraction=ROTOR_CORRECTION_FRACTION):
    """The team's budget formula with OUR fraction: fraction * ROTOR_LIMIT_MASS_FACTOR * m * g [N per rotor]."""
    return fraction * path_sac_config.ROTOR_LIMIT_MASS_FACTOR * total_mass * hover_task.GRAVITY


def newpid_budget(allocation_matrix, com_offset, total_mass, limits=None, fraction=ROTOR_CORRECTION_FRACTION):
    """The team's check (PathCore.check_residual_budget) with our limits and fraction, as a record.

    Reuses path_sac_policy.rotor_correction_bound unchanged. ok = no rotor bound above the budget."""
    limits = limits_array() if limits is None else np.asarray(limits, dtype=float)
    bound = path_sac_policy.rotor_correction_bound(np.asarray(allocation_matrix, dtype=float), limits,
                                                   np.asarray(com_offset, dtype=float))
    budget = rotor_budget(total_mass, fraction)
    return {"limits": [float(v) for v in limits], "fraction": float(fraction), "budget_N": float(budget),
            "worst_rotor_bound_N": [float(v) for v in bound], "worst_N": float(np.max(bound)),
            "worst_over_budget": float(np.max(bound) / budget), "ok": bool(np.all(bound <= budget))}


class BudgetRefused(ValueError):
    """Our limits exceed our rotor-correction budget."""


def apply_limits(core, log=print, com_offset=None):
    """Replace PathCore's limits by ours (after PathCore.__init__ ran the team check on the team limits), re-run the
    budget check with our fraction, log it, and refuse if it fails. Returns the budget record.

    com_offset: None = read it from the simulation (drone_diagnostics, needs Isaac), as PathCore does."""
    sim = core.sim
    if com_offset is None:
        from drone_diagnostics import read_total_com_in_body_frame
        com_offset = read_total_com_in_body_frame(sim.body, sim.vehicle_bodies)
    team = [float(v) for v in core.limits]
    record = newpid_budget(sim.allocation_matrix, com_offset, sim.total_mass)
    record.update(team_limits=team, team_fraction=float(path_sac_config.ROTOR_CORRECTION_FRACTION),
                  com_offset_m=[float(v) for v in com_offset], total_mass_kg=float(sim.total_mass),
                  max_rotor_thrust_N=float(sim.max_rotor_thrust),
                  worst_over_max_rotor=float(record["worst_N"] / sim.max_rotor_thrust))
    log(f"Residual (newpid override): limits {record['limits']} (team {team}); worst rotor correction "
        f"{np.round(record['worst_rotor_bound_N'], 4)} N; budget {record['budget_N']:.4f} N (fraction "
        f"{record['fraction']}, team {record['team_fraction']}); worst / budget {record['worst_over_budget']:.3f}; "
        f"worst / rotor limit {record['worst_over_max_rotor']:.3f} ({sim.max_rotor_thrust:.2f} N)")
    if not record["ok"]:
        raise BudgetRefused(f"newpid residual limits exceed the rotor budget: worst {record['worst_N']:.4f} N "
                            f"against {record['budget_N']:.4f} N")
    core.limits = limits_array()
    return record


def policy_kwargs():
    """SB3 policy_kwargs (imports torch)."""
    import torch

    return {"net_arch": {k: list(v) for k, v in NET_ARCH.items()},
            "activation_fn": getattr(torch.nn, ACTIVATION_FN),
            "log_std_init": LOG_STD_INIT,
            "ortho_init": ORTHO_INIT}


def policy_kwargs_record():
    return {"net_arch": {k: list(v) for k, v in NET_ARCH.items()}, "activation_fn": ACTIVATION_FN,
            "log_std_init": LOG_STD_INIT, "ortho_init": ORTHO_INIT}


def model_kwargs():
    return {**PPO, "policy_kwargs": policy_kwargs()}


rollouts = _residual.rollouts
planned_decisions = _residual.planned_decisions
minibatches_per_rollout = _residual.minibatches_per_rollout
max_gradient_steps = _residual.max_gradient_steps
curriculum = _residual.curriculum


def initial_std():
    return math.exp(LOG_STD_INIT)


def expected_initial_clip(sigma=None, dims=4):
    return _residual.expected_initial_clip(initial_std() if sigma is None else sigma, dims)


def policy_contract():
    """The team policy contract with OUR limits and fraction: anything that expects the team's limits (the frozen
    pid_ppo adapter, path_sac_config.incompatibility) refuses a newpid model."""
    return {**path_sac_config.policy_contract(), "residual_limits": dict(RESIDUAL_LIMITS),
            "rotor_correction_fraction": ROTOR_CORRECTION_FRACTION}


def cbp_record(cbp):
    """What the training contract stores about CBP (settings + the dormant thresholds logged)."""
    return {**dict(cbp), "dormant_tau_primary": DORMANT_TAU_PRIMARY,
            "dormant_taus_descriptive": list(DORMANT_TAUS_DESCRIPTIVE)}


def training_contract(cbp):
    return {
        "algorithm": "PPO",
        "arm": ARM,
        "ppo": PPO,
        "policy": POLICY,
        "policy_kwargs": policy_kwargs_record(),
        "total_decisions": TOTAL_DECISIONS,
        "reward": path_sac_config.reward_settings(),
        "failure": path_sac_config.FAILURE,
        "episode": path_sac_config.EPISODE,
        "curriculum": curriculum(),
        "continual_backprop": cbp_record(cbp),
    }


def contract(cbp):
    """ppo_contract.json content for a newpid model."""
    return {"policy": policy_contract(), "training": training_contract(cbp)}
