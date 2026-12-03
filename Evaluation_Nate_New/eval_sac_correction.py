"""Experiment 06, correction vs PID integral: what the model adds and what
the PID's integrators hold, on the straight route in a fixed-direction wind.

    set NATE_WIND_DIRECTION=crosswind   (the direction used so far)
    C:\\isaacsim\\python.bat Evaluation_Nate_New\\eval_sac_correction.py

Logs the model's thrust and torque corrections and the PID's xy, height and
attitude integrals at every decision. Model and winds from nate_eval_settings.
analyze_sac_correction.py computes the metrics and correlations.
"""
import csv
import json
import os
import subprocess
import sys
from pathlib import Path

# main's project code and Nate's settings (nate_eval_settings.EVAL).
import nate_common as common

import path_sac_config  # noqa: E402  (main's, via nate_common)

from export_correction_timeseries import save_timeseries

WIND_DIRECTION = os.environ.get(
    "NATE_WIND_DIRECTION", "headwind"
)

if WIND_DIRECTION not in (
    "headwind", "tailwind", "crosswind"
):
    raise ValueError(f"Invalid direction: {WIND_DIRECTION}")

PART_VARIABLE = "PATH_SAC_EVAL_PART"

run = common.run
seeds = common.seeds
output_dir = common.comparison_dir("06_sac_correction", WIND_DIRECTION, "summary_v1")


def write_csv(path, rows):
    names = []

    for row in rows:
        names += [name for name in row if name not in names]

    with open(path, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=names)
        writer.writeheader()
        writer.writerows(rows)


def run_parts():
    """Launch each part in its own process; merge what they saved."""
    common.new_output_dir(output_dir)

    parts = ["open"]  # open-scene routes only
    flights = []

    for part in parts:
        result = subprocess.run(
            [sys.executable, str(Path(__file__).resolve())],
            env={**os.environ, PART_VARIABLE: part},
        )

        if result.returncode != 0:
            raise SystemExit(f"Evaluation part '{part}' failed.")

        flights += json.loads(
            (output_dir / f"flights_{part}.json").read_text(encoding="utf-8")
        )

    # Isaac Sim is not needed to summarize.
    from path_sac_policy import summarize

    groups = {}

    for flight in flights:
        key = (flight["scenario"], flight["wind_profile"], flight["controller"])
        groups.setdefault(key, []).append(flight)

    summary = [
        {
            "scenario": scenario,
            "wind_profile": profile,
            "controller": controller,
            **summarize(rows),
        }
        for (scenario, profile, controller), rows in groups.items()
    ]

    (output_dir / "results.json").write_text(
        json.dumps({"summary": summary, "flights": flights}, indent=2),
        encoding="utf-8",
    )
    write_csv(output_dir / "flights.csv", flights)
    write_csv(output_dir / "summary.csv", summary)

    print(
        f"\n{'scenario':14}{'wind':16}{'mode':10}{'RMSE':>7}{'cross':>7}"
        f"{'max':>7}{'done':>6}{'fail':>6}{'sat':>7}{'|a|':>7}{'|da|':>7}"
    )

    for s in summary:
        print(
            f"{s['scenario']:14}{s['wind_profile']:16}{s['controller']:10}"
            f"{s['position_rmse']:7.3f}{s['cross_track_rmse']:7.3f}"
            f"{s['max_deviation']:7.2f}{s['completion_rate']:6.2f}"
            f"{s['failure_rate']:6.2f}{s['saturation_rate']:7.3f}"
            f"{s['residual_norm']:7.3f}{s['residual_change']:7.3f}"
        )

    print(f"\nSaved results in {output_dir}", flush=True)


def run_open_part(simulation_app):
    import numpy as np

    env = common.make_env(simulation_app)

    def fly(seed, scenario, route_type, profile, policy):
        common.reset_policy(policy, seed)

        observation, info = env.reset(seed=seed, options={
            "route_stage": path_sac_config.EVAL_ROUTE_STAGE,
            "route_type": route_type,
            "wind_profile": profile,
        })

        reason = None
        timeseries_rows = []
        # Determine the horizontal direction of the route.
        path = env.core.reference.path

        flight_direction = np.array(
            path[-1] - path[0], dtype=float
        )

        flight_direction[2] = 0.0

        length = np.linalg.norm(flight_direction)

        if length < 1e-9:
            raise ValueError("Invalid horizontal flight direction")

        flight_direction /= length

        # Preserve the sampled background wind speed.
        wind_speed = float(
            np.linalg.norm(env.sim.wind.mean_wind)
        )

        # Disable rotation and OU direction swing.
        env.core.direction_rate = 0.0
        env.core.swing = None

        if WIND_DIRECTION == "headwind":

            wind_direction = -flight_direction

        elif WIND_DIRECTION == "tailwind":

            wind_direction = flight_direction.copy()

        else:

            wind_direction = np.array([
                -flight_direction[1],
                flight_direction[0],
                0.0
            ])

        env.sim.wind.mean_wind = (
            wind_speed * wind_direction
        )

        print(
            f"Seed {seed} | {profile} | "
            f"{WIND_DIRECTION} | "
            f"Wind speed: {wind_speed:.3f} m/s",
            flush=True
        )

        while True:
            action = (
                np.zeros(4, dtype=np.float32)
                if policy is None
                else policy(observation)
            )

            observation, _, terminated, truncated, step_info = env.step(action)
            reason = step_info["failure_reason"]

            pid = env.core.pid.pid

            correction = np.asarray(
                step_info["residual"], dtype=float
            )

            xy_integral = np.asarray(
                pid.xy_integral, dtype=float
            )

            attitude_integral = np.asarray(
                pid.attitude_integral, dtype=float
            )

            timeseries_rows.append({
                "scenario": scenario,
                "wind_profile": profile,
                "seed": int(seed),
                "controller": "pid_only" if policy is None else common.RL,
                "time": float(env.core.time),
                "position_error": step_info["position_error"],
                "residual_norm": step_info["residual_norm"],
                "correction_thrust": float(correction[0]),
                "correction_roll": float(correction[1]),
                "correction_pitch": float(correction[2]),
                "correction_yaw": float(correction[3]),

                "pid_xy_integral_x": float(xy_integral[0]),
                "pid_xy_integral_y": float(xy_integral[1]),
                "pid_xy_integral_norm": float(
                    np.linalg.norm(xy_integral)
                ),
                "pid_integral_against_wind": float(
                    np.dot(
                        xy_integral,
                        -wind_direction[:2]
                    )
                ),

                "pid_height_integral": float(
                    pid.height_integral
                ),

                "pid_attitude_integral_roll": float(attitude_integral[0]),
                "pid_attitude_integral_pitch": float(attitude_integral[1]),
                "pid_attitude_integral_yaw": float(attitude_integral[2]),

                "wind_direction": WIND_DIRECTION,
                "wind_speed": float(np.linalg.norm(env.sim.wind.mean_wind)),

                "mean_wind_x": float(env.sim.wind.mean_wind[0]),
                "mean_wind_y": float(env.sim.wind.mean_wind[1]),
                "mean_wind_z": float(env.sim.wind.mean_wind[2]),

                "flight_direction_x": float(flight_direction[0]),
                "flight_direction_y": float(flight_direction[1]),

                "relative_wind_angle": float(np.degrees(np.arccos(
                    np.clip(
                        np.dot(
                            env.sim.wind.mean_wind,
                            flight_direction
                        ) / max(
                            np.linalg.norm(env.sim.wind.mean_wind),
                            1e-9
                        ),
                        -1.0,
                        1.0
                    )
                ))),
            })

            if terminated or truncated:
                break
        controller_name = (
            "pid_only" if policy is None else common.RL
        )

        timeseries_dir = (
            common.wind_dir(profile)
            / "06_sac_correction"
            / WIND_DIRECTION
            / "timeseries_10seeds_v1"
        )

        filename = (
            f"{common.timeseries_prefix(profile)}"
            f"{WIND_DIRECTION}_"
            f"{scenario}_{controller_name}_seed{seed}.csv"
        )

        file_path = timeseries_dir / filename

        if file_path.exists():
            raise FileExistsError(f"Refusing to overwrite: {file_path}")

        save_timeseries(timeseries_rows, file_path)
        return {
            "scenario": scenario,
            "wind_profile": profile,
            "seed": int(seed),
            "wind_speed": float(np.linalg.norm(info["wind_mean"])),
            "wind_seed": info["wind_seed"],
            "route_seconds": info["route_seconds"],
            **env.trace.metrics(
                env.core.reference.path,
                reason,
                reason == "too_low",
                env.core.completion,
            ),
        }

    try:
        policies = common.controllers()
        flights = []

        for scenario, route_type in path_sac_config.EVAL_SCENARIOS.items():
            if scenario != "straight":
                continue

            for profile in common.PROFILES:
                baseline = {}

                for name, policy in policies.items():
                    for seed in seeds:
                        row = fly(seed, scenario, route_type, profile, policy)
                        row["controller"] = name

                        # Both modes must have flown the same realization.
                        matched = (
                            row["wind_speed"], row["wind_seed"],
                            row["route_seconds"],
                        )

                        if baseline.setdefault(seed, matched) != matched:
                            raise RuntimeError(f"Flight differs on seed {seed}.")

                        flights.append(row)

                print(f"Finished {scenario} / {profile}", flush=True)

        return flights

    finally:
        env.close()


part = os.environ.get(PART_VARIABLE)

if part is None:
    run_parts()
    sys.exit(0)

from isaacsim import SimulationApp

# SimulationApp must exist before any omni, pxr, or isaacsim.core import.
simulation_app = SimulationApp({"headless": not run["gui"]})

try:
    flights = run_open_part(simulation_app)

    (output_dir / f"flights_{part}.json").write_text(
        json.dumps(flights, indent=2),
        encoding="utf-8",
    )
finally:
    simulation_app.close()
