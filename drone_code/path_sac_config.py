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
WIND_TRAINING = None  # Optional legacy event mixture; new baseline uses upstream swinging wind.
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
#
# The folder is runs/flight_sac/<name>/. To train a second copy beside an
# existing one, copy its entry under a new name.
TRAIN_RUNS = {
    # Path following in 0 to 7 m/s wind. Trained 2026-11-01 to 11-03.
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
    # Backprop. Not trained yet.
    "flight6_cbp": {
        "mode": "fresh",
        "resume_model": None,
        "curriculum": "base",
        "total_timesteps": 1_500_000,
        "net_arch": {"pi": [64, 128, 256, 64], "qf": [128, 256, 256, 128]},
        "continual_backprop": True,
    },

    # flight6_cbp without Continual Backprop: the control for it. Comparing the
    # two separates the effect of CBP from the effect of the layer sizes.
    "flight6_nocbp": {
        "mode": "fresh",
        "resume_model": None,
        "curriculum": "base",
        "total_timesteps": 1_500_000,
        "net_arch": {"pi": [64, 128, 256, 64], "qf": [128, 256, 256, 128]},
        "continual_backprop": False,
    },
}

TRAIN_RUNS["colin_sac_new_pid_v1"] = {
    "mode": "fresh", "resume_model": None, "curriculum": "base",
    "total_timesteps": 1_500_000, "continual_backprop": False,
    "seed": 730000, "checkpoint_interval": 10_000,
    "net_arch": {"pi": [256, 256], "qf": [256, 256]},
}
# Matched fresh runs: change only the automatic entropy target.
# -2 requests higher differential entropy than the four-action default -4.
# This is an exploration hypothesis, not a guarantee of better tracking.
for name, overrides in {
    "colin_sac_entropy_control": {},
    "colin_sac_entropy_target2": {"target_entropy": -2.0},
}.items():
    TRAIN_RUNS[name] = {
        **TRAIN_RUNS["colin_sac_new_pid_v1"],
        "seed": 730001,
        "sac_overrides": overrides,
    }

TRAIN_RUN = "colin_sac_new_pid_v1"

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
    "checkpoint_interval": 50_000,      # [decisions]

    # Each buffer can reach about 520 MB; see SAC below. Older ones are deleted
    # from this run's checkpoints folder. Models are all kept.
    "keep_replay_buffers": 2,

    "gui": False,
}

# eval_path_sac.py
PATH_EVAL = {
    "run_name": "flight1",

    # Model .zip, or None for the run's final_model.zip.
    "model": None,

    # True: fly PID only, with no model.
    "pid_only": False,

    # Use only the first N of EVAL_SEEDS, or None for all.
    "episodes": None,

    # False skips the Dijkstra route, which loads a different scene.
    "include_dijkstra": True,

    "gui": False,
}

# navigate_path_sac.py
PATH_NAV = {
    # "pid" or "pid_sac". pid_sac stops with an error if the model is missing or
    # incompatible; it never quietly flies PID only.
    "mode": "pid",

    "run_name": "flight1",

    # Model .zip, or None for the run's final_model.zip.
    "model": None,

    # A name from EVAL_WIND_PROFILES or NAV_WIND_PROFILES.
    "wind_profile": "gusty_top",
    "seed": 8,

    "gui": True,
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

# Reference scale from a related method, per rotor: |delta_T_i| <= 0.02 * T_lim,
# with T_lim = 1.5 * m * g. For this 1.62 kg drone that is 0.48 N per rotor. It is
# used here only as the budget for the check below.
ROTOR_CORRECTION_FRACTION = 0.02
ROTOR_LIMIT_MASS_FACTOR = 1.5

# Correction at action = +-1, before the mixer. One rotor receives approximately
#
#     thrust / 4  +  roll / (4 * 0.21)  +  pitch / (4 * 0.13)  +  yaw / (4 * 0.06)
#
# with all four at their limits: 0.20 + 0.06 + 0.06 + 0.08 = 0.40 N. That leaves
# margin below 0.48 N for the uneven arms and COM shift. path_sac_policy checks the
# exact sum against the real allocation matrix at startup, and refuses to run if
# any rotor can exceed the budget.
RESIDUAL_LIMITS = {
    "thrust": 0.8,             # [N]
    "roll_torque": 0.05,       # [N m]
    "pitch_torque": 0.03,      # [N m]
    "yaw_torque": 0.02,        # [N m]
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
# Route limits of the last three stages, which differ only in wind.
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

# Named in TRAIN_RUNS. Saved contracts store the stages in full, so changing one
# here makes resuming a run trained on it refuse; add a new curriculum instead.
CURRICULA = {
    # The four stages above; "full" never ends.
    "base": STAGES,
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

# Wind profiles for navigate_path_sac.py only. eval_path_sac.py does not loop over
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
    # The same at 15 m/s: gusts 3 m/s std.
    "gusty_15": {
        "no_wind_probability": 0.0,
        "mean_speed_range": (15.0, 15.0),
        "gust_scale_range": (0.0, 0.0),
        "direction_rate_range": (0.0, 0.0),
        "turbulence_intensity_range": (0.2, 0.2),
        "swing_degrees_range": (20.0, 20.0),
        "swing_timescale_range": (1.5, 1.5),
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
    overrides = entry.get("sac_overrides", {})
    allowed = {"target_entropy", "ent_coef", "learning_rate", "batch_size",
               "learning_starts", "train_freq", "gradient_steps", "tau", "gamma"}
    unknown = set(overrides) - allowed
    if unknown:
        raise ValueError(f"Unsupported SAC overrides: {sorted(unknown)}")
    settings.update(overrides)

    if "net_arch" in entry:
        settings["policy_kwargs"] = {"net_arch": entry["net_arch"]}

    return settings


def continual_backprop_settings():
    """CONTINUAL_BACKPROP if the active run uses it, otherwise None."""
    if TRAIN_RUNS[train_run()].get("continual_backprop", False):
        return dict(CONTINUAL_BACKPROP)

    return None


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
    for key in ("seed", "checkpoint_interval"):
        if key in entry:
            settings[key] = entry[key]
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


def eval_settings():
    settings = dict(PATH_EVAL)
    variant = sweep_variant()

    if variant is not None:
        settings.update(
            model=None,
            pid_only=False,
            include_dijkstra=False,
            run_name=f"{PATH_SWEEP['base_run_name']}_{variant}",
        )

    return settings


def reward_settings():
    """REWARD with the active sweep variant's multipliers."""
    reward = dict(REWARD)
    variant = sweep_variant()

    if variant is not None:
        factors = PATH_SWEEP["variants"][variant]
        reward["lambda_v"] = REWARD["lambda_v"] * factors["lambda_v"]
        reward["lambda_a"] = REWARD["lambda_a"] * factors["lambda_a"]

    return reward


def policy_contract():
    """What a saved policy needs in order to fly. Any change needs a new model."""
    return {
        "workflow": "flight_sac",
        "version": VERSION,
        "rl_rate_hz": RL_RATE_HZ,
        "physics_rate_hz": PHYSICS_RATE_HZ,
        "history_length": HISTORY_LENGTH,
        "observation_scales": OBSERVATION_SCALES,
        "observation_clip": OBSERVATION_CLIP,
        "residual_limits": RESIDUAL_LIMITS,
        "pid": sim_config.PID,
        "thrust_envelope": sim_config.THRUST_ENVELOPE,
    }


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

    if WIND_TRAINING is not None:
        contract["wind_training"] = WIND_TRAINING
    return contract


def write_contract(run_dir):
    (Path(run_dir) / CONTRACT_FILE).write_text(
        json.dumps(
            {"policy": policy_contract(), "training": training_contract()},
            indent=2,
        ),
        encoding="utf-8",
    )


def incompatibility(model_path, check_training=False):
    """Why this model cannot be used here, or None if it can."""
    path = model_contract.run_folder(model_path) / CONTRACT_FILE

    if not path.is_file():
        return (
            f"{model_path}\n"
            f"has no {CONTRACT_FILE} in its run folder, so it is not a flight "
            "model from train_path_sac.py. Hover SAC and PPO models are refused."
        )

    saved = json.loads(path.read_text(encoding="utf-8"))
    groups = [("policy", policy_contract())]

    if check_training:
        groups.append(("training", training_contract()))

    different = []

    for group, expected in groups:
        expected = json.loads(json.dumps(expected))
        stored = saved.get(group, {})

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
