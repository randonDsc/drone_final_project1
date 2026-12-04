"""Settings for the path-following SAC residual workflow. See PATH_SAC.md.

The path scripts take no arguments: edit this file, then run them. Nothing here
is read by the hover SAC, hover PPO, or navigation workflows.

Units: meters, seconds, Newtons, radians unless named degrees. Values are project
defaults chosen for this drone, not values from any paper. Standard library plus
sim_config, so scripts can check it before Isaac Sim starts.
"""
import json
import os
from pathlib import Path

import model_contract
import sim_config


# Saved files keep this workflow's earlier name, "flight", so runs trained
# before the rename still load and resume: this folder, the contract file, the
# "workflow" value in policy_contract(), and flight_sac_* checkpoint names.
RUN_DIR = "runs/flight_sac"
CONTRACT_FILE = "flight_contract.json"

# Bump when the meaning of an observation, the PID adapter, or the reference
# convention changes.
VERSION = 1

# ---------- What to run ----------

# train_path_sac.py trains TRAIN_RUN, one of TRAIN_RUNS. Every model this project
# has trained or plans to train is listed, so any of them can be reproduced by
# changing TRAIN_RUN alone. TRAINING_RUNS.md records what each one produced.
#
# Each entry:
#   mode: "fresh" starts a new randomly initialized model, and refuses a run
#       folder that already holds one. "finetune" continues resume_model's
#       weights, replay buffer, and step count in this run's own folder, under
#       this run's curriculum; only the policy contract must match.
#   resume_model: the model "finetune" starts from, or None.
#   curriculum: a name from CURRICULA.
#   total_timesteps: decisions to reach, 10 per simulated second, counted from
#       the first step of the model's history (so a fine-tune's count includes
#       the model it started from).
#   net_arch: hidden layer sizes; optional, SAC's policy_kwargs otherwise.
#   continual_backprop: True runs CONTINUAL_BACKPROP; optional, False otherwise.
#   disturbance_observation: True adds DISTURBANCE_OBSERVATION's estimated
#       external force to every observation frame; optional, False otherwise.
#   ent_coef_min: lower limit on SAC's automatic entropy coefficient; optional,
#       none otherwise.
#   residual_limits: replaces RESIDUAL_LIMITS for this run; optional.
#
# The folder is runs/flight_sac/<name>/. To train a second copy beside an
# existing one, copy its entry under a new name.
TRAIN_RUNS = {
    # Path following with the pole-placement PID, thrust envelope, swinging gusty
    # 10-22 m/s wind, and the 2026-11-19 failure limits. Same algorithm and
    # schedule as the original flight1 (0-7 m/s, old PID, trained 2026-11-01 to
    # 11-03), whose files were moved to runs/flight_sac/archive/flight1_oldpid.
    # A first 150k-step attempt with the old, too small residual limits is in
    # archive/flight1_smallresidual (flight6_cbp's in flight6_cbp_smallresidual).
    "flight1": {
        "mode": "fresh",
        "resume_model": None,
        "curriculum": "base",
        "total_timesteps": 1_500_000,
    },

    # flight1 continued into 2 to 14 m/s wind. Trained 2026-11-08 to 11-10.
    # Its "strong_wind" curriculum was removed with the old stages (2026-11-19);
    # this entry now points at "base" only so the config stays valid.
    "flight2": {
        "mode": "finetune",
        "resume_model": "runs/flight_sac/flight1/final_model.zip",
        "curriculum": "base",
        "total_timesteps": 2_500_000,
    },

    # flight1's wind and schedule, with different layer sizes and Continual
    # Backprop. Retrained 2026-11-19 with the new PID, wind, and failure limits;
    # the old-PID run is in runs/flight_sac/archive/flight6_cbp_oldpid.
    "flight6_cbp": {
        "mode": "fresh",
        "resume_model": None,
        "curriculum": "base",
        "total_timesteps": 1_500_000,
        "net_arch": {"pi": [64, 128, 256, 64], "qf": [128, 256, 256, 128]},
        "continual_backprop": True,
    },

    # flight6_cbp without Continual Backprop: the control for it. Comparing the
    # two separates the effect of CBP from the effect of the layer sizes. The
    # old-PID run is in runs/flight_sac/archive/flight6_nocbp_oldpid.
    "flight6_nocbp": {
        "mode": "fresh",
        "resume_model": None,
        "curriculum": "base",
        "total_timesteps": 1_500_000,
        "net_arch": {"pi": [64, 128, 256, 64], "qf": [128, 256, 256, 128]},
        "continual_backprop": False,
    },

    # flight1 plus three changes, set up 2026-11-21:
    #   disturbance_observation: the policy sees the estimated external (wind)
    #       force directly, instead of inferring it from four frames.
    #   ent_coef_min 0.003: flight1's automatic coefficient fell to about 0.0006
    #       in short_slow (100k-300k steps) and recovered to 0.002-0.005 by itself
    #       in the later stages. 0.003 keeps stage 1 exploring. At the target
    #       entropy of -4 it is worth about 0.012 per decision, a third of
    #       short_slow's cost per decision (about 0.037) and under a tenth of
    #       full's (about 0.14). 0.01 would outweigh short_slow's cost.
    #   residual_limits: roll/pitch 0.3 -> 0.45 N m (about 5 -> 8 degrees of held
    #       tilt against the attitude loop), yaw 0.1 -> 0.05. In flight1's final
    #       replay buffer pitch was beyond 0.9 of its limit 22% of the time and
    #       roll 18%, yaw only 7%. Thrust unchanged.
    # And 2,000,000 steps instead of 1,500,000: 1.2M of them in "full".
    # All change at once, so a gain against flight1 cannot be split between them.
    "flight1_entfloor_dist_rp": {
        "mode": "fresh",
        "resume_model": None,
        "curriculum": "base",
        "total_timesteps": 2_000_000,
        "disturbance_observation": True,
        "ent_coef_min": 0.003,
        "residual_limits": {
            "thrust": 3.0,             # [N]
            "roll_torque": 0.45,       # [N m]
            "pitch_torque": 0.45,      # [N m]
            "yaw_torque": 0.05,        # [N m]
        },
    },

    # flight1_entfloor_dist_rp plus two changes, set up 2026-11-22:
    #   continual_backprop: on flight1's own 256-256 network. The dormant-neuron
    #       analysis found 27% (actor) / 32% (critics) of flight1's hidden units
    #       dormant by the end, rising through training; the entfloor run is on the
    #       same path. CBP kept them at about 5% / 13% in flight6_cbp.
    #   curriculum "base_planned": the base stages plus Dijkstra routes from
    #       ROUTE_BANK (planned offline in the warehouse and forest, flown in the
    #       open scene), at the planner's speeds and accelerations. Navigation
    #       flies those; base training never did (0.6 vs 1.2 m/s^2).
    # Against flight1_entfloor_dist_rp, the gain cannot be split between the two.
    "flight1_entfloor_dist_rp_cbp_plan": {
        "mode": "fresh",
        "resume_model": None,
        "curriculum": "base_planned",
        "total_timesteps": 2_000_000,
        "continual_backprop": True,
        "disturbance_observation": True,
        "ent_coef_min": 0.003,
        "residual_limits": {
            "thrust": 3.0,             # [N]
            "roll_torque": 0.45,       # [N m]
            "pitch_torque": 0.45,      # [N m]
            "yaw_torque": 0.05,        # [N m]
        },
    },

    # flight1 fine-tuned on light wind: curriculum "light", the original flight1's
    # 0-7 m/s speeds with the current gusts and swinging direction. Starts from
    # flight1's final model and replay buffer at 1.5M steps, so it goes straight
    # into the light "full" stage (2-7 m/s, 10% calm); the earlier stages are
    # skipped. The buffer's strong-wind transitions are replaced as it fills.
    # Set up 2026-11-24.
    "flight1_light": {
        "mode": "finetune",
        "resume_model": "runs/flight_sac/flight1/final_model.zip",
        "curriculum": "light",
        "total_timesteps": 2_000_000,
    },

    # Colin's run, trained on his colin_training branch (new PID, curriculum
    # base, seed 730000, 1.5M steps) and published on Hugging Face as
    # capstone2026d17A/colin-drone-sac-new-pid. Listed here so it can be
    # evaluated: it was trained with that branch's smaller residual limits.
    "colin_sac_new_pid_v1": {
        "mode": "fresh",
        "resume_model": None,
        "curriculum": "base",
        "total_timesteps": 1_500_000,
        "residual_limits": {
            "thrust": 0.8,             # [N]
            "roll_torque": 0.05,       # [N m]
            "pitch_torque": 0.03,      # [N m]
            "yaw_torque": 0.02,        # [N m]
        },
    },

    # Claire's PID + PPO residual, trained on her claire/drone-simulation
    # branch (new PID, curriculum base, seed 0, 1.5M decisions) with her own
    # residual limits and rotor budget (her A12 amendment). Its model and
    # ppo_contract.json are in models/residual_ppo_newpid/; listed here so it
    # can be evaluated. Her budget fraction (0.04) is only recorded: these
    # limits also pass main's larger ROTOR_CORRECTION_FRACTION.
    "claire_ppo_newpid_s0_1p5m": {
        "algorithm": "ppo",
        "mode": "fresh",
        "resume_model": None,
        "curriculum": "base",
        "total_timesteps": 1_500_000,
        "residual_limits": {
            "thrust": 2.0134,          # [N]
            "roll_torque": 0.0665,     # [N m]
            "pitch_torque": 0.065,     # [N m]
            "yaw_torque": 0.0327,      # [N m]
        },
        "rotor_correction_fraction": 0.04,
    },
}

TRAIN_RUN = "flight1_light"

# To continue TRAIN_RUN after a stop: "latest" picks the newest of its
# interrupted_*, crashed_*, final_*, and checkpoints that still has a replay
# buffer; or give a model path such as
# "runs/flight_sac/flight6_cbp/checkpoints/flight_sac_400000_steps.zip".
# None starts TRAIN_RUN as its entry says. A resume must match the run's saved
# contract exactly. Stop training with Ctrl+C, which saves interrupted_*;
# closing the window loses everything since the last checkpoint.
RESUME = None

# The same for every run.
TRAIN_COMMON = {
    # True: resume with an empty replay buffer if its .pkl is missing.
    "allow_empty_replay_buffer": False,

    "seed": 0,
    "checkpoint_interval": 50_000,      # [decisions], about 50 minutes

    # Each buffer can reach about 520 MB; see SAC below. Older ones are deleted
    # from this run's checkpoints folder. Models are all kept.
    "keep_replay_buffers": 2,

    "gui": False,
}

# Evaluation settings (model, run, seeds, winds) are in
# Evaluation_Nate_New/nate_eval_settings.py.

# navigate_path_sac.py
PATH_NAV = {
    # Lists of equal length, one entry per approach, flown in order on the same
    # route and wind; the traces stay on screen in one color per approach.
    # mode: "pid" or "pid_sac". pid_sac stops with an error if the model is
    # missing or incompatible; it never quietly flies PID only. "pid" ignores
    # run_name and model (use None). model: a .zip, or None for the run's
    # final_model.zip. A single value instead of a list is one approach.
    "mode": ["pid", "pid_sac", "pid_sac", "pid_sac", "pid_sac", "pid_sac"],
    "run_name": [None, "flight1", "flight6_cbp", "flight1_entfloor_dist_rp",
                 "flight1_entfloor_dist_rp_cbp_plan", "flight1_light"],
    "model": [None, None, None, None, None, None],

    # A name from EVAL_WIND_PROFILES or NAV_WIND_PROFILES.
    "wind_profile": "gusty_20",
    "seed": 8,

    # True skips the takeoff: start where the launch ends, hovering on the
    # reference with the motors spinning, as every training episode starts, with
    # the residual on from the first step. False starts on the pad, motors off,
    # PID only until the launch ends. Saved results get an "_airborne" suffix.
    "airborne_start": True,

    "gui": True,
}

# watch_path_sac.py: fly several approaches one after another on the same route,
# start, and wind, with every trace kept on screen in its approach's color.
# mode, run_name, and model are lists of equal length, one entry per approach,
# flown in order. mode "pid" ignores run_name and model; "pid_sac" uses the run's
# observation and its model .zip, or the run's final_model.zip for None.
# A failure is marked and printed, but the flight keeps going to the route's end.
PATH_WATCH = {
    "mode": ["pid", "pid_sac"],
    "run_name": [None, "flight1"],
    "model": [None, None],

    # "open": a route of route_type from route_stage in the open scene, starting
    # airborne at hover, as in training. "dijkstra": the warehouse route of
    # PATH_NAV, from the launch pad; the residual starts after the launch.
    "scene": "open",
    "route_type": "figure_eight",   # a value of EVAL_SCENARIOS, for "open"
    "route_stage": "full",          # a curriculum stage name, for "open"

    # A name from EVAL_WIND_PROFILES or NAV_WIND_PROFILES.
    "wind_profile": "gusty_top",
    "seed": 8,
}

# sweep_path_sac.py. Each variant is a separately trained model, in its own
# folder, multiplying the nominal outer weights. Rescoring one model would not
# test what training on those weights does.
PATH_SWEEP = {
    "base_run_name": "sweep",

    # The TRAIN_RUNS entry whose curriculum, layers, and CBP setting every
    # variant uses. Its mode and model are not used: variants always start fresh.
    "train_run": "flight1",

    "total_timesteps": 500_000,
    "variants": {
        "nominal": {"lambda_v": 1.0, "lambda_a": 1.0},
        "v0.5": {"lambda_v": 0.5, "lambda_a": 1.0},
        "v2": {"lambda_v": 2.0, "lambda_a": 1.0},
        "a0.5": {"lambda_v": 1.0, "lambda_a": 0.5},
        "a2": {"lambda_v": 1.0, "lambda_a": 2.0},
    },
}

# Set by sweep_path_sac.py for the process it launches.
SWEEP_VARIANT_VARIABLE = "PATH_SAC_SWEEP_VARIANT"

# ---------- Timing ----------

# Must match drone_sim.PHYSICS_DT. PID runs at this rate.
PHYSICS_RATE_HZ = 120

# The policy decides at this rate and its correction is held in between.
# PHYSICS_RATE_HZ / RL_RATE_HZ must be a whole number of physics steps.
RL_RATE_HZ = 10

# ---------- Residual ----------

# Per-rotor budget: |delta_T_i| <= ROTOR_CORRECTION_FRACTION * T_lim, with
# T_lim = 1.5 * m * g. A related method used 0.02 (0.48 N per rotor here); that was
# sized for a soft PID. Raised to 0.1 (2.38 N per rotor) on 2026-11-19 with the
# limits below. Hover is 3.97 N per rotor and the rotor maximum 7.07 N, so even
# the worst case stays between 1.9 and 6.1 N. Raised to 0.11 (2.62 N) on
# 2026-11-21 for flight1_entfloor_dist_rp's larger roll/pitch limits (worst case
# 2.31-2.41 N, so every rotor stays between 1.5 and 6.4 N). Only this startup
# check reads it; no saved contract does.
ROTOR_CORRECTION_FRACTION = 0.11
ROTOR_LIMIT_MASS_FACTOR = 1.5

# Correction at action = +-1, added after the PID, before the mixer.
#
# The pole-placement attitude loop (kp about 3.3 N m/rad roll/pitch, 0.75 yaw)
# pushes back on any added torque, so a held correction is worth only
# torque / kp of tilt. The old limits (0.05 / 0.03 / 0.02 N m, 0.8 N) were worth
# about 0.5 degree, too little to change the reward: flight1 and flight6_cbp
# trained 150k steps on them (2026-11-19) without improving on random actions.
# Raised about 8x: 0.3 N m is about 5 degrees roll/pitch, 0.1 N m about 8 degrees
# yaw, 3 N about 1.9 m/s^2.
#
# One rotor receives approximately
#
#     thrust / 4  +  roll / (4 * 0.21)  +  pitch / (4 * 0.13)  +  yaw / (4 * 0.06)
#
# with all four at their limits: 0.75 + 0.36 + 0.58 + 0.42 = 2.1 N. path_sac_policy
# checks the exact sum against the real allocation matrix at startup, and refuses
# to run if any rotor can exceed the budget.
#
# A TRAIN_RUNS entry may replace these with its own residual_limits.
RESIDUAL_LIMITS = {
    "thrust": 3.0,             # [N]
    "roll_torque": 0.3,        # [N m]
    "pitch_torque": 0.3,       # [N m]
    "yaw_torque": 0.1,         # [N m]
}

# ---------- Observation ----------

# Frames stacked, oldest first: 4 frames at 10 Hz is 0.3 s of past.
HISTORY_LENGTH = 4

# Each raw value is divided by its scale, then clipped to +-OBSERVATION_CLIP. With
# the 1 m position scale that passes +-10 m, far past the failure limit, so tracking
# error is never capped the way the hover policy's input was in flight.
OBSERVATION_SCALES = {
    "position_error": 1.0,         # [m]
    "velocity_error": 1.0,         # [m/s]
    "reference_velocity": 2.0,     # [m/s]
    "reference_acceleration": 1.0, # [m/s^2]
    "attitude_error": 0.35,        # [rad]
    "angular_velocity": 2.0,       # [rad/s]
    "pid_thrust": 5.0,             # [N], offset from hover thrust
    "pid_torque": 0.1,             # [N m]
}

OBSERVATION_CLIP = 10.0

# For runs with disturbance_observation. The external force, world frame:
#
#     d = m * a_measured - R * (0, 0, T_rotors) + m * g * (0, 0, 1)
#
# a_measured is the change in velocity over each physics step, standing in for an
# accelerometer; T_rotors is the thrust the motors actually gave after the mixer's
# clipping, not the PID's command. In calm air d is about zero; in wind it is the
# drag. Low-pass filtered, then divided by scale and appended to every frame.
# Real drones can compute this from their IMU and motor speeds. The simulator's
# wind force itself is never observed.
#
# Holding 22 m/s takes about 9 N, so a 5 N scale keeps it near 2.
# Kept out of OBSERVATION_SCALES so runs without it keep their saved contracts.
DISTURBANCE_OBSERVATION = {
    "scale": 5.0,            # [N]
    "time_constant": 0.05,   # [s], first-order low-pass, about 3 Hz
}

# ---------- Reward ----------

# r = -scale * min(sum of costs, cost_cap)  (and the failure penalty on failure)
#
# Each tracking error is divided by its scale first, which makes the terms
# dimensionless and comparable, then goes through the Huber loss. So with delta = 1
# a term turns from quadratic to linear when the error reaches its scale.
REWARD = {
    # Nominal outer weights, from the reference method.
    "lambda_v": 1.0,
    "lambda_a": 1.0,

    # Project choices from here on.
    "position": {"scale": 0.25, "delta": 1.0},     # [m]
    "speed": {"scale": 0.5, "delta": 1.0},         # [m/s]
    "direction": {"scale": 1.0, "delta": 1.0},     # already dimensionless
    "attitude": {"scale": 0.2, "delta": 1.0},      # [rad], about 11 degrees
    "rate": {"scale": 1.0, "delta": 1.0},          # [rad/s]

    # w_dir = direction_weight * g(|v_ref|) * g(|v|), g = smoothstep(x / threshold).
    # The direction of a nearly stopped vector means nothing, so this fades out.
    "direction_weight": 1.0,
    "direction_speed_threshold": 0.3,              # [m/s]
    "direction_epsilon": 1e-6,                     # [m/s], guards the unit vectors

    # Largest desired body rate kept in omega_ref, per axis [rad/s].
    "reference_rate_limit": 1.0,

    # Added costs, applied outside the outer weights.
    "action": 0.005,                   # |normalized action|^2
    "action_rate": 0.02,               # |change in normalized action|^2
    "saturation": 0.5,                 # share of this decision's steps saturated
    "persistent_saturation": 2.0,      # per decision, once persistent
    "unsafe_tilt": 1.0,                # ((tilt - soft) / soft)^2 above soft
    "unsafe_rate": 0.5,                # ((rate - soft) / soft)^2 above soft
    "route_deviation": 1.0,            # ((error - soft) / soft)^2 above soft

    # Was 20. In 16-22 m/s wind the drone needs 15-29 degrees just to hold
    # position, so the cost starts above that.
    "soft_tilt_degrees": 35.0,
    "soft_rate": 3.0,                  # [rad/s]
    "soft_deviation": 1.0,             # [m]

    # Per-decision cost ceiling. It bounds the cost of any surviving flight, which
    # is what lets the failure penalty below be exact and still a usable size.
    "cost_cap": 10.0,

    # Constant multiplier on the reward SAC sees. Logged costs stay unscaled.
    "scale": 0.1,
}

# Fully saturated decisions in a row before persistent_saturation applies.
PERSISTENT_SATURATION_DECISIONS = 5

# Crossing any limit ends the episode as a failure. Failure costs
# cost_cap / (1 - gamma), the most any continued flight could ever cost, so
# crashing can never beat continuing. There is no contact sensor: in the open scene
# the only thing to hit is the ground, so min_height stands in for a crash.
#
# Failure is judged by what happens to the drone, not by effort: touching the
# controller's 80% thrust envelope is normal in gusts and only costs (saturation).
# Changed 2026-11-19 for the pole-placement PID: tilt 45 -> 60 degrees (the
# controller itself may now ask for 45; past 60 is beyond its cap and beyond the
# 55.8 degrees that still holds height), the fixed 7 m/s speed limit removed (it
# matched the old 5 m/s request cap; out-of-bounds catches being blown away), and
# loss of control authority added: the mixer unable to deliver the requested
# torque at any total thrust (thrust_envelope.mix) for this long without a break.
FAILURE = {
    "max_position_error": 3.0,     # [m] from the reference point
    "min_height": 0.5,             # [m] world Z
    "max_tilt_degrees": 60.0,
    "max_angular_speed": 6.0,      # [rad/s]
    "max_authority_loss_seconds": 0.5,
}

# Arrival: within these of the final point for dwell seconds.
COMPLETION = {
    "radius": 0.15,                # [m]
    "speed": 0.2,                  # [m/s]
    "dwell": 0.5,                  # [s]
}

# ---------- Episodes ----------

# Fixed for all episodes. Spacing is the reference's arc-length step.
EPISODE = {
    "settle_seconds": 3.0,         # hold at the end, part of every episode
    "max_seconds": 60.0,           # time limit, a truncation
    "spacing": 0.05,               # [m]
    "start_xy": 3.0,               # route start, +- this in x and y [m]
    "height_range": (1.2, 4.8),    # routes stay inside this world Z [m]

    # Uniform in +-range around the first reference point.
    "initial_position_range": (0.1, 0.1, 0.1),
    "initial_velocity_range": (0.1, 0.1, 0.1),
    "initial_angle_range_degrees": (3.0, 3.0, 5.0),   # roll, pitch, yaw
    "initial_angular_velocity_range": (0.1, 0.1, 0.1),
}

# The hover scene with the warehouse removed; wind.py's drag at every physics step.
BASE_WIND = {
    "enabled": True,
    "mean_wind": (0.0, 0.0, 0.0),
    "gust_std": (1.0, 1.0, 0.35),          # [m/s], multiplied by gust scale
    "local_gust_std": (0.3, 0.3, 0.15),    # [m/s], multiplied by gust scale
}

# Training wind, sized for the pole-placement PID and thrust envelope (2026-11-19).
# Measured PID-only (Isaac Sim): route RMSE about 5 cm at 6 m/s, 11 cm at 10,
# 21 cm at 14, no failures, and a slowly turning wind is easy for it (its integral
# follows anything slower than about 0.4 rad/s). So training uses no calm or light
# wind, and the more realistic wind of hover_task.sample_wind_extras:
#   turbulence_intensity: gust std as a share of the mean speed, so gusts grow
#       with the wind (open country about 0.1, around obstacles 0.2-0.3). It
#       replaces gust_scale_range, which is still drawn but not used.
#   swing: the wind keeps a central direction and swings left and right around it
#       (std in degrees, changing every timescale seconds), fast: 0.3-1.5 s.
#       direction_rate stays 0.
# Mean wind rises to 22 m/s. Holding 22 m/s steady takes about 5.5 m/s^2, inside
# the PID's integral (6 m/s^2, about 23 m/s) and the thrust envelope (9.8 m/s^2,
# about 29 m/s); with 25% gusts the strongest moments (about 30+ m/s) go past
# both, so the top stages include moments no controller here can fully hold.
# Earlier stages (old PID, 0-14 m/s, slowly turning wind) are in git history;
# models trained on them are refused by the PID contract anyway.
#
# A stage applies until the total training step reaches until_step.
# Route limits of the "full" stage.
FULL_ROUTE = {
    "weights": {
        "hover": 0.05, "straight": 0.15, "altitude": 0.15,
        "waypoints": 0.3, "circle": 0.175, "figure_eight": 0.175,
    },
    "speed_range": (1.0, 2.0),
    "acceleration_range": (0.5, 0.6),
    "lateral_acceleration": 0.6,
    "vertical_speed": 1.0,
    "length_range": (4.0, 16.0),
    "height_change_range": (0.0, 2.5),
    "waypoint_count_range": (3, 6),
    "turn_degrees_range": (30.0, 150.0),
    "corner_radius_range": (0.0, 1.0),
    "loop_radius_range": (2.0, 4.0),
    "hover_seconds_range": (2.0, 5.0),
}

STAGES = (
    {
        "name": "short_slow",
        "until_step": 150_000,
        "route": {
            "weights": {
                "hover": 0.2, "straight": 0.45, "altitude": 0.25,
                "waypoints": 0.1, "circle": 0.0, "figure_eight": 0.0,
            },
            "speed_range": (0.3, 0.7),
            "acceleration_range": (0.3, 0.4),
            "lateral_acceleration": 0.3,
            "vertical_speed": 0.4,
            "length_range": (1.0, 3.0),
            "height_change_range": (0.0, 0.5),
            "waypoint_count_range": (3, 3),
            "turn_degrees_range": (20.0, 60.0),
            "corner_radius_range": (0.2, 0.5),
            "loop_radius_range": (1.0, 1.5),
            "hover_seconds_range": (4.0, 8.0),
        },
        "wind": {
            "no_wind_probability": 0.0,
            "mean_speed_range": (10.0, 14.0),
            "gust_scale_range": (0.0, 0.0),
            "direction_rate_range": (0.0, 0.0),
            "turbulence_intensity_range": (0.1, 0.2),
            "swing_degrees_range": (5.0, 15.0),
            "swing_timescale_range": (0.6, 1.5),
        },
    },
    {
        "name": "turns",
        "until_step": 400_000,
        "route": {
            "weights": {
                "hover": 0.1, "straight": 0.25, "altitude": 0.15,
                "waypoints": 0.35, "circle": 0.15, "figure_eight": 0.0,
            },
            "speed_range": (0.5, 1.2),
            "acceleration_range": (0.4, 0.5),
            "lateral_acceleration": 0.4,
            "vertical_speed": 0.6,
            "length_range": (2.0, 6.0),
            "height_change_range": (0.0, 1.0),
            "waypoint_count_range": (3, 4),
            "turn_degrees_range": (30.0, 90.0),
            "corner_radius_range": (0.0, 0.6),
            "loop_radius_range": (1.0, 2.5),
            "hover_seconds_range": (3.0, 6.0),
        },
        "wind": {
            "no_wind_probability": 0.0,
            "mean_speed_range": (12.0, 17.0),
            "gust_scale_range": (0.0, 0.0),
            "direction_rate_range": (0.0, 0.0),
            "turbulence_intensity_range": (0.15, 0.2),
            "swing_degrees_range": (10.0, 20.0),
            "swing_timescale_range": (0.5, 1.2),
        },
    },
    {
        "name": "climbs_loops",
        "until_step": 800_000,
        "route": {
            "weights": {
                "hover": 0.05, "straight": 0.15, "altitude": 0.15,
                "waypoints": 0.3, "circle": 0.2, "figure_eight": 0.15,
            },
            "speed_range": (0.8, 1.6),
            "acceleration_range": (0.5, 0.6),
            "lateral_acceleration": 0.5,
            "vertical_speed": 0.8,
            "length_range": (3.0, 10.0),
            "height_change_range": (0.0, 1.5),
            "waypoint_count_range": (3, 5),
            "turn_degrees_range": (30.0, 120.0),
            "corner_radius_range": (0.0, 0.8),
            "loop_radius_range": (1.5, 3.5),
            "hover_seconds_range": (2.0, 5.0),
        },
        "wind": {
            "no_wind_probability": 0.0,
            "mean_speed_range": (14.0, 20.0),
            "gust_scale_range": (0.0, 0.0),
            "direction_rate_range": (0.0, 0.0),
            "turbulence_intensity_range": (0.15, 0.25),
            "swing_degrees_range": (10.0, 25.0),
            "swing_timescale_range": (0.4, 1.0),
        },
    },
    {
        "name": "full",
        "until_step": None,
        "route": FULL_ROUTE,
        "wind": {
            "no_wind_probability": 0.0,
            "mean_speed_range": (16.0, 22.0),
            "gust_scale_range": (0.0, 0.0),
            "direction_rate_range": (0.0, 0.0),
            "turbulence_intensity_range": (0.15, 0.25),
            "swing_degrees_range": (10.0, 25.0),
            "swing_timescale_range": (0.3, 0.8),
        },
    },
)

# ---------- Planned (Dijkstra) routes ----------

# build_route_bank.py plans random start -> goal routes with the navigation
# planner (navigation.plan_flight on the scene's occupancy grid, corners rounded as
# in path_navigation.plan_route) and saves their polylines here. Training flies them
# in the open scene as route type "planned": moved to the episode's start, turned
# and possibly mirrored about the vertical, and fitted into EPISODE's height range.
ROUTE_BANK = {
    "file": "drone_code/route_bank.json",
    "scenes": ("original", "forest"),       # names in NAVIGATION_SCENES
    "routes_per_scene": 150,
    "seed": 0,

    # Random start and goal: free cells at these heights [m], this far apart
    # horizontally [m]. Kept only if the planned route is this long [m], climbs
    # through at most max_height_span (so it fits EPISODE's height range), and
    # has at least one corner.
    "height_range": (1.2, 4.4),
    "distance_range": (6.0, 30.0),
    "length_range": (6.0, 40.0),
    "max_height_span": 3.4,
    "min_waypoints": 3,

    # navigation's own corner rounding radius, checked against the grid [m].
    "corner_radius": 0.4,
}


def _with_planned(stage, weight, planned, wind=None):
    """A copy of a stage that also flies planned routes, weight of the time.

    The other route types keep their proportions. planned: speed_range,
    acceleration_range, lateral_acceleration, vertical_speed for those routes.
    wind: a profile used instead of the stage's for planned routes only.
    """
    route = dict(stage["route"])
    route["weights"] = {
        **{name: value * (1.0 - weight) for name, value in route["weights"].items()},
        "planned": weight,
    }
    route["planned"] = planned
    result = dict(stage, route=route)

    if wind is not None:
        result["planned_wind"] = wind

    return result


# The planner's limits are 2 m/s and 1.2 m/s^2 (NAVIGATION). Holding 20 m/s of
# wind already takes about 5 m/s^2 of the thrust envelope, so planned routes at the
# full limits fly in at most 12-17 m/s (the turns stage's wind) instead.
PLANNED_WIND = {
    "no_wind_probability": 0.0,
    "mean_speed_range": (12.0, 17.0),
    "gust_scale_range": (0.0, 0.0),
    "direction_rate_range": (0.0, 0.0),
    "turbulence_intensity_range": (0.15, 0.25),
    "swing_degrees_range": (10.0, 25.0),
    "swing_timescale_range": (0.3, 1.0),
}

PLANNED_STAGES = (
    STAGES[0],
    _with_planned(STAGES[1], 0.15, {
        "speed_range": (0.8, 1.2),
        "acceleration_range": (0.4, 0.6),
        "lateral_acceleration": 0.6,
        "vertical_speed": 0.6,
    }),
    _with_planned(STAGES[2], 0.25, {
        "speed_range": (1.2, 1.8),
        "acceleration_range": (0.6, 1.0),
        "lateral_acceleration": 0.9,
        "vertical_speed": 1.0,
    }, PLANNED_WIND),
    _with_planned(STAGES[3], 0.3, {
        "speed_range": (1.5, 2.0),
        "acceleration_range": (0.8, 1.2),
        "lateral_acceleration": 1.2,
        "vertical_speed": 1.2,
    }, PLANNED_WIND),
)

# ---------- Light wind (added 2026-11-24) ----------

# Every model trained on STAGES flies light wind worse than PID only (about 2x the
# RMSE below 10 m/s), since training starts at 10 m/s. LIGHT_STAGES are STAGES
# with each stage's mean wind speed and calm share put back to the original
# flight1 curriculum's (old PID, before 2026-11-19; values from git history).
# Everything else is the current one: routes, speed-scaled gusts
# (turbulence_intensity) and the swinging direction. At 2-7 m/s, 15-25% gusts give
# about 0.3-1.75 m/s std, close to the old fixed 0.5-1.0 m/s.
# (calm share, mean wind speed [m/s]) per stage, in STAGES order.
OLD_WIND_SPEEDS = (
    (0.5, (0.0, 2.0)),      # short_slow
    (0.2, (0.0, 4.0)),      # turns
    (0.1, (1.0, 6.0)),      # climbs_loops
    (0.1, (2.0, 7.0)),      # full
)

LIGHT_STAGES = tuple(
    dict(stage, wind={
        **stage["wind"],
        "no_wind_probability": calm,
        "mean_speed_range": speeds,
    })
    for stage, (calm, speeds) in zip(STAGES, OLD_WIND_SPEEDS)
)

# Named in TRAIN_RUNS. Saved contracts store the stages in full, so changing one
# here makes resuming a run trained on it refuse; add a new curriculum instead.
CURRICULA = {
    # The four stages above; "full" never ends.
    "base": STAGES,

    # base, with planned routes from turns on (15%, 25%, 30%).
    "base_planned": PLANNED_STAGES,

    # base in light wind: see LIGHT_STAGES.
    "light": LIGHT_STAGES,
}

# ---------- SAC ----------

# stable-baselines3 SAC: twin critics, target networks, automatic temperature.
SAC = {
    "learning_rate": 3e-4,

    # At 10 Hz, 0.99 looks about 10 s ahead, long enough to see braking.
    "gamma": 0.99,

    "tau": 0.005,
    "batch_size": 256,

    # Holds the last 14 simulated hours. About 520 MB in memory and on disk per
    # buffer: 500,000 * 2 * 128 values * 4 bytes, plus actions and rewards.
    "buffer_size": 500_000,

    "learning_starts": 5_000,

    # One gradient update per environment step.
    "train_freq": 1,
    "gradient_steps": 1,

    "ent_coef": "auto",
    "target_entropy": -4.0,            # minus the action size, SAC's usual choice

    # Hidden layers. A TRAIN_RUNS entry may replace net_arch; nothing else here
    # changes per run.
    "policy_kwargs": {"net_arch": {"pi": [256, 256], "qf": [256, 256]}},

    # The RTX 4070 SUPER. The simulator's own load is what limits the rate.
    "device": "auto",
}

# Continual Backprop (Dohare et al., Nature 2024), for runs that set
# continual_backprop. continual_backprop.py runs it after every gradient update,
# on every hidden layer of the actor and both critics:
#
#   utility = decay * utility + (1 - decay) * mean|h| * sum|outgoing weights|
#
# measured on the training batches. A neuron older than maturity updates is
# eligible; each update, replacement_rate of a layer's eligible neurons (counted
# fractionally until one is due) with the lowest utility are replaced: incoming
# weights and bias redrawn as at initialization, outgoing weights zeroed, Adam's
# moments for those weights zeroed, age and utility reset. The target critics
# receive the same reset.
CONTINUAL_BACKPROP = {
    # Share of eligible neurons per layer per update. At 256 neurons that is one
    # neuron about every 40 updates.
    "replacement_rate": 1e-4,

    # Updates a new neuron is protected for.
    "maturity": 50,

    # Utility running average, per update.
    "decay": 0.99,

    # True: before zeroing a replaced neuron's outgoing weights, add its mean
    # contribution to the next layer's bias, so the network's average output does
    # not jump. As in the paper's version.
    "bias_correction": True,
}

# ---------- Evaluation ----------

# Used by both modes, separate from training seeds. A seed fixes route, start, and
# wind, so PID-only and PID + SAC fly the same realization.
EVAL_SEEDS = tuple(range(300_000, 300_010))

# Scenario -> route type, drawn with the limits of EVAL_ROUTE_STAGE.
EVAL_SCENARIOS = {
    "hover": "hover",
    "straight": "straight",
    "turns": "waypoints",
    "altitude": "altitude",
    "circle": "circle",
    "figure_eight": "figure_eight",
}

EVAL_ROUTE_STAGE = "full"

# The first three are flight1's, unchanged so its results stay comparable.
# training_range: new seeds from flight1's final ("full") training distribution.
# unseen_gusts: faster, stronger gusts than training ever used.
# outside_range: mean wind above anything flight1 trained on (inside flight2's).
# strong_range: the top of the old "strong" stage, on new seeds.
# beyond_strong: mean wind above anything in the old "strong" stage.
EVAL_WIND_PROFILES = {
    "training_range": {
        "no_wind_probability": 0.0,
        "mean_speed_range": (2.0, 7.0),
        "gust_scale_range": (0.5, 1.0),
        "direction_rate_range": (0.0, 0.2),
    },
    "unseen_gusts": {
        "no_wind_probability": 0.0,
        "mean_speed_range": (2.0, 6.0),
        "gust_scale_range": (1.2, 1.5),
        "direction_rate_range": (0.1, 0.3),
        "gust_timescale": 0.7,
        "local_gust_timescale": 0.15,
    },
    "outside_range": {
        "no_wind_probability": 0.0,
        "mean_speed_range": (8.0, 10.0),
        "gust_scale_range": (0.5, 1.0),
        "direction_rate_range": (0.0, 0.2),
    },
    "strong_range": {
        "no_wind_probability": 0.0,
        "mean_speed_range": (10.0, 14.0),
        "gust_scale_range": (0.5, 1.0),
        "direction_rate_range": (0.0, 0.2),
    },
    "beyond_strong": {
        "no_wind_probability": 0.0,
        "mean_speed_range": (14.0, 16.0),
        "gust_scale_range": (0.5, 1.0),
        "direction_rate_range": (0.0, 0.2),
    },
    # training_range with the mean wind's direction held fixed for the whole
    # flight. Gusts still vary around it.
    "steady_direction": {
        "no_wind_probability": 0.0,
        "mean_speed_range": (2.0, 7.0),
        "gust_scale_range": (0.5, 1.0),
        "direction_rate_range": (0.0, 0.0),
    },
    # The top of the current training wind, and past it. Same swinging,
    # speed-scaled gusty wind as the training stages.
    "gusty_top": {
        "no_wind_probability": 0.0,
        "mean_speed_range": (18.0, 22.0),
        "gust_scale_range": (0.0, 0.0),
        "direction_rate_range": (0.0, 0.0),
        "turbulence_intensity_range": (0.15, 0.25),
        "swing_degrees_range": (10.0, 25.0),
        "swing_timescale_range": (0.3, 0.8),
    },
    "beyond_gusty": {
        "no_wind_probability": 0.0,
        "mean_speed_range": (22.0, 25.0),
        "gust_scale_range": (0.0, 0.0),
        "direction_rate_range": (0.0, 0.0),
        "turbulence_intensity_range": (0.15, 0.25),
        "swing_degrees_range": (10.0, 25.0),
        "swing_timescale_range": (0.3, 0.8),
    },
}

# Wind profiles for navigate_path_sac.py only. The evaluation does not loop over
# these, so adding one here does not change the evaluation set.
NAV_WIND_PROFILES = {
    # Exactly 4 m/s mean wind, direction fixed for the flight, normal gusts on top.
    "fixed_4": {
        "no_wind_probability": 0.0,
        "mean_speed_range": (4.0, 4.0),
        "gust_scale_range": (0.5, 1.0),
        "direction_rate_range": (0.0, 0.0),
    },
    # 10 m/s from one central direction, swinging about +-20 degrees and changing
    # every 1.5 s, with gusts of 20% of the wind speed (2 m/s std).
    "gusty_10": {
        "no_wind_probability": 0.0,
        "mean_speed_range": (10.0, 10.0),
        "gust_scale_range": (0.0, 0.0),
        "direction_rate_range": (0.0, 0.0),
        "turbulence_intensity_range": (0.2, 0.2),
        "swing_degrees_range": (20.0, 20.0),
        "swing_timescale_range": (1.5, 1.5),
    },
    # 12-17 m/s, the "turns" stage's wind: 15-20% gusts, swinging 10-20 degrees
    # every 0.5-1.2 s.
    "gusty_12_17": {
        "no_wind_probability": 0.0,
        "mean_speed_range": (12.0, 17.0),
        "gust_scale_range": (0.0, 0.0),
        "direction_rate_range": (0.0, 0.0),
        "turbulence_intensity_range": (0.15, 0.2),
        "swing_degrees_range": (10.0, 20.0),
        "swing_timescale_range": (0.5, 1.2),
    },
    # gusty_10 at 15 m/s: gusts 3 m/s std.
    "gusty_15": {
        "no_wind_probability": 0.0,
        "mean_speed_range": (15.0, 15.0),
        "gust_scale_range": (0.0, 0.0),
        "direction_rate_range": (0.0, 0.0),
        "turbulence_intensity_range": (0.2, 0.2),
        "swing_degrees_range": (20.0, 20.0),
        "swing_timescale_range": (1.5, 1.5),
    },
    # Exactly 20 m/s, otherwise the `full` stage's wind (as gusty_top): gusts
    # 15-25% of the wind speed (3-5 m/s std), swinging 10-25 degrees every
    # 0.3-0.8 s.
    "gusty_20": {
        "no_wind_probability": 0.0,
        "mean_speed_range": (20.0, 20.0),
        "gust_scale_range": (0.0, 0.0),
        "direction_rate_range": (0.0, 0.0),
        "turbulence_intensity_range": (0.15, 0.25),
        "swing_degrees_range": (10.0, 25.0),
        "swing_timescale_range": (0.3, 0.8),
    },
    # The old (pre-curriculum) wind at its top speed: exactly 7 m/s mean, normal
    # gusts, direction turning slowly (training_range's style).
    "old_7": {
        "no_wind_probability": 0.0,
        "mean_speed_range": (7.0, 7.0),
        "gust_scale_range": (0.5, 1.0),
        "direction_rate_range": (0.0, 0.2),
    },
}


def wind_profile(name):
    """A wind profile by name, from EVAL_WIND_PROFILES or NAV_WIND_PROFILES."""
    profiles = {**EVAL_WIND_PROFILES, **NAV_WIND_PROFILES}

    if name not in profiles:
        raise KeyError(f"Unknown wind profile: {name}")

    return profiles[name]

# ---------- Dijkstra route ----------

# Scene and destination of the obstacle route. motor_physics.py flies the same
# one. Results are saved as scenario "dijkstra" whichever scene is chosen, so
# keep warehouse and forest evaluations in separate run folders.
NAVIGATION_SCENES = {
    "original": {
        "scene": "sim_scene/dij3d_boxes.usd",
        # Far end of the warehouse: about 41 m, climbing over the racks to 6.6 m.
        # The earlier, short destination was (5.93, 1.12) at 1.12 m.
        "goal_offset_xy": (-2.0, 20.0),    # from the USD start [m]
        "goal_height": 1.2,                # world Z [m]
    },
    "forest": {
        # Built by sim_scene/build_forest_scene.py. Straight through the trees:
        # about 20.7 m, weaving between trunks and branches at 1.2 m.
        "scene": "sim_scene/forest.usd",
        "goal_offset_xy": (20.0, 0.0),
        "goal_height": 1.2,
    },
}

NAVIGATION_SCENE = "original"

NAVIGATION = {
    **NAVIGATION_SCENES[NAVIGATION_SCENE],

    # Requested route limits. The planner also trims them to the thrust envelope's
    # planning budget (1.98 m/s^2 combined, 1.40 each along / across the path);
    # these stay under it. Earlier: 0.8 m/s, 0.5, 0.5, 0.5.
    "speed": 2.0,                      # [m/s]
    "acceleration": 1.2,               # [m/s^2]
    "lateral_acceleration": 1.2,       # [m/s^2]
    "vertical_speed": 1.2,             # [m/s]

    # Corners are rounded by up to this, and only where every chord passes the
    # planner's own line_of_sight check. Otherwise the corner stays sharp, and the
    # speed profile nearly stops there [m].
    "corner_radius": 0.4,

    "start_hold": 1.0,                 # [s]
    "settle_seconds": 5.0,             # [s]

    # Stops the flight with a failure. Tighter than training: walls are close.
    "max_position_error": 1.0,         # [m]

    # The policy never trained with ground contact, so its correction stays zero
    # until the launch departure has been flown.
    "residual_after_launch": True,

    # Half-size around the body origin that counts as touching an obstacle [m].
    # Tighter than the planner's conservative clearance, which is reported apart.
    "collision_half_size": (0.25, 0.25, 0.06),
}

# ---------- Derived ----------

# In controller.py; horizontal demand above this is cut [m/s^2].
PID_ACCELERATION_CAP = 1.5


def physics_steps_per_decision():
    steps = PHYSICS_RATE_HZ / RL_RATE_HZ

    if abs(steps - round(steps)) > 1e-9:
        raise ValueError("RL_RATE_HZ must divide PHYSICS_RATE_HZ exactly.")

    return int(round(steps))


def train_run():
    """The active TRAIN_RUNS entry's name: the sweep's while a sweep runs."""
    name = PATH_SWEEP["train_run"] if sweep_variant() is not None else TRAIN_RUN

    if name not in TRAIN_RUNS:
        raise ValueError(
            f"Unknown training run {name}; choose from {', '.join(TRAIN_RUNS)}."
        )

    return name


def curriculum():
    """The active run's stages."""
    return CURRICULA[TRAIN_RUNS[train_run()]["curriculum"]]


def sac_settings():
    """SAC with the active run's net_arch."""
    entry = TRAIN_RUNS[train_run()]
    settings = dict(SAC)

    if "net_arch" in entry:
        settings["policy_kwargs"] = {"net_arch": entry["net_arch"]}

    return settings


def continual_backprop_settings():
    """CONTINUAL_BACKPROP if the active run uses it, otherwise None."""
    if TRAIN_RUNS[train_run()].get("continual_backprop", False):
        return dict(CONTINUAL_BACKPROP)

    return None


def run_entry(run_name=None):
    """The TRAIN_RUNS entry for a run folder name; None is the active run.

    Sweep variants use PATH_SWEEP's train_run. Names that are not listed, such
    as archived runs, get an empty entry: the default observation.
    """
    if run_name is None:
        return TRAIN_RUNS[train_run()]

    if run_name in TRAIN_RUNS:
        return TRAIN_RUNS[run_name]

    if run_name.startswith(f"{PATH_SWEEP['base_run_name']}_"):
        return TRAIN_RUNS[PATH_SWEEP["train_run"]]

    return {}


def disturbance_settings(run_name=None):
    """DISTURBANCE_OBSERVATION if the run observes it, otherwise None."""
    if run_entry(run_name).get("disturbance_observation", False):
        return dict(DISTURBANCE_OBSERVATION)

    return None


def entropy_floor():
    """The active run's lower limit on the entropy coefficient, or None."""
    return run_entry().get("ent_coef_min")


def residual_limits(run_name=None):
    """The run's residual limits: its own, or RESIDUAL_LIMITS."""
    return dict(run_entry(run_name).get("residual_limits", RESIDUAL_LIMITS))


def uses_planned_routes():
    """Whether the active run's curriculum flies planned routes."""
    return any(
        stage["route"]["weights"].get("planned", 0.0) > 0.0
        for stage in curriculum()
    )


_route_bank = None


def route_bank():
    """ROUTE_BANK's routes, loaded once: a list of (N, 3) point lists."""
    global _route_bank

    if _route_bank is None:
        path = Path(__file__).resolve().parents[1] / ROUTE_BANK["file"]

        if not path.is_file():
            raise FileNotFoundError(
                f"{path} is missing. Build it first with "
                "drone_code/build_route_bank.py."
            )

        data = json.loads(path.read_text(encoding="utf-8"))
        _route_bank = [route["points"] for route in data["routes"]]

    return _route_bank


def route_bank_digest():
    """A hash of the route bank file, so a resume notices a rebuilt bank."""
    import hashlib

    path = Path(__file__).resolve().parents[1] / ROUTE_BANK["file"]

    if not path.is_file():
        return None

    return hashlib.sha256(path.read_bytes()).hexdigest()


def stage_by_name(name):
    for stage in curriculum():
        if stage["name"] == name:
            return stage

    names = ", ".join(stage["name"] for stage in curriculum())
    raise ValueError(f"Unknown curriculum stage {name}; choose from {names}.")


def stage_for_step(step):
    for stage in curriculum():
        limit = stage["until_step"]

        if limit is None or step < limit:
            return stage

    return curriculum()[-1]


def sweep_variant():
    """The active sweep variant's name, or None for an ordinary run."""
    name = os.environ.get(SWEEP_VARIANT_VARIABLE)

    if name is not None and name not in PATH_SWEEP["variants"]:
        raise ValueError(f"Unknown sweep variant: {name}")

    return name


def train_settings():
    """What train_path_sac.py runs: TRAIN_RUN with TRAIN_COMMON and RESUME
    applied, or a sweep variant, which is always fresh in its own folder."""
    name = train_run()
    entry = TRAIN_RUNS[name]

    settings = {
        **TRAIN_COMMON,
        "mode": entry["mode"],
        "resume_model": entry["resume_model"],
        "run_name": name,
        "total_timesteps": entry["total_timesteps"],
    }
    variant = sweep_variant()

    if variant is not None:
        settings.update(
            mode="fresh",
            resume_model=None,
            run_name=f"{PATH_SWEEP['base_run_name']}_{variant}",
            total_timesteps=PATH_SWEEP["total_timesteps"],
        )
    elif RESUME is not None:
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


def latest_model(run_dir):
    """The newest resumable model in a run folder, relative to the project
    folder, or None. A model counts only if its replay buffer exists."""
    root = Path(__file__).resolve().parents[1]
    folder = root / run_dir

    candidates = [
        *(folder / f"{prefix}_model.zip"
          for prefix in ("interrupted", "crashed", "final")),
        *(folder / "checkpoints").glob("flight_sac_*_steps.zip"),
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


def reward_settings():
    """REWARD with the active sweep variant's multipliers."""
    reward = dict(REWARD)
    variant = sweep_variant()

    if variant is not None:
        factors = PATH_SWEEP["variants"][variant]
        reward["lambda_v"] = REWARD["lambda_v"] * factors["lambda_v"]
        reward["lambda_a"] = REWARD["lambda_a"] * factors["lambda_a"]

    return reward


def policy_contract(run_name=None):
    """What a saved policy needs in order to fly. Any change needs a new model.

    run_name picks whose observation (see run_entry); None is the active run. A
    run without the disturbance observation has no "disturbance_observation"
    entry, so contracts saved before it existed still match.
    """
    contract = {
        "workflow": "flight_sac",
        "version": VERSION,
        "rl_rate_hz": RL_RATE_HZ,
        "physics_rate_hz": PHYSICS_RATE_HZ,
        "history_length": HISTORY_LENGTH,
        "observation_scales": OBSERVATION_SCALES,
        "observation_clip": OBSERVATION_CLIP,
        "residual_limits": residual_limits(run_name),
        "pid": sim_config.PID,
    }
    disturbance = disturbance_settings(run_name)

    if disturbance is not None:
        contract["disturbance_observation"] = disturbance

    # Only runs that record their own rotor budget (Claire's PPO) have it.
    fraction = run_entry(run_name).get("rotor_correction_fraction")

    if fraction is not None:
        contract["rotor_correction_fraction"] = fraction

    return contract


def training_contract():
    """What must also stay the same for training to continue. A run without
    Continual Backprop has no "continual_backprop" entry, so the contracts of
    runs trained before it existed still match."""
    contract = {
        "reward": reward_settings(),
        "failure": FAILURE,
        "episode": EPISODE,
        "curriculum": curriculum(),
        "sac": sac_settings(),
    }
    cbp = continual_backprop_settings()

    if cbp is not None:
        contract["continual_backprop"] = cbp

    floor = entropy_floor()

    if floor is not None:
        contract["ent_coef_min"] = floor

    if uses_planned_routes():
        contract["route_bank"] = route_bank_digest()

    return contract


def write_contract(run_dir):
    (Path(run_dir) / CONTRACT_FILE).write_text(
        json.dumps(
            {"policy": policy_contract(), "training": training_contract()},
            indent=2,
        ),
        encoding="utf-8",
    )


PPO_CONTRACT_FILE = "ppo_contract.json"

# Training settings a PPO run shares with main's SAC runs; the rest of a PPO
# contract (its algorithm settings) has no SAC counterpart.
PPO_SHARED_TRAINING = ("reward", "failure", "episode", "curriculum")


def incompatibility(model_path, check_training=False, run_name=None):
    """Why this model cannot be used here, or None if it can. run_name picks
    whose observation to expect (see run_entry); None is the active run.

    A run whose TRAIN_RUNS entry has "algorithm": "ppo" (Claire's) is checked
    against the ppo_contract.json next to its model, and its training against
    PPO_SHARED_TRAINING only."""
    ppo = run_entry(run_name).get("algorithm") == "ppo"
    path = (
        Path(model_path).parent / PPO_CONTRACT_FILE
        if ppo
        else model_contract.run_folder(model_path) / CONTRACT_FILE
    )

    if not path.is_file():
        return (
            f"{model_path}\n"
            f"has no {path.name} in its run folder, so it is not a flight "
            "model from train_path_sac.py. Hover SAC and PPO models are refused."
        )

    saved = json.loads(path.read_text(encoding="utf-8"))
    groups = [("policy", policy_contract(run_name))]

    if ppo:
        # Its algorithm and network, not settings to compare with main's.
        saved = {
            "policy": saved.get("policy", {}),
            "training": {
                name: value
                for name, value in saved.get("training", {}).items()
                if name in PPO_SHARED_TRAINING
            },
        }

    if check_training:
        training = training_contract()

        if ppo:
            training = {name: training[name] for name in PPO_SHARED_TRAINING}

        groups.append(("training", training))

    different = []

    for group, expected in groups:
        expected = json.loads(json.dumps(expected))
        stored = saved.get(group, {})

        # Models from the colin_training branch also record the thrust
        # envelope; it must then equal the current one.
        if group == "policy" and "thrust_envelope" in stored:
            expected["thrust_envelope"] = json.loads(
                json.dumps(sim_config.THRUST_ENVELOPE)
            )

        # Both ways, so a setting the model has and the config lacks (such as
        # continual_backprop) also counts.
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
    """The replay buffer saved with a model, by this workflow's names."""
    model_path = Path(model_path)
    name = model_path.stem

    if name.endswith("_model"):
        prefix = name.removesuffix("_model")
        return model_path.with_name(f"{prefix}_replay_buffer.pkl")

    steps = name.rsplit("_", 2)[1]
    return model_path.with_name(f"flight_replay_buffer_{steps}_steps.pkl")
