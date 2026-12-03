"""Compare PID-only with PID + flight SAC. Run with Isaac Sim's python.bat.

    /c/isaacsim/python.bat drone_code/eval_path_sac.py

Takes no arguments: set path_sac_config.PATH_EVAL first. The policy is frozen and
deterministic. Each seed fixes route, start, and wind, and both modes fly it.

The open-scene routes and the Dijkstra route need different scenes, so this script
launches itself once for each and then merges the results. Writes
runs/flight_sac/<run_name>/evaluation/<model>/: results.json, flights.csv, and
summary.csv. Failed flights stay in every number. See PATH_SAC.md for metrics.
"""
import csv
import json
import os
import subprocess
import sys
from pathlib import Path

# Load shared modules from the new GitHub main.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DRONE_CODE = PROJECT_ROOT / "drone_code"
sys.path.insert(0, str(DRONE_CODE))

# main's config, with Nate's evaluation settings (nate_eval_settings.py).
import path_sac_config
import nate_eval_settings

nate_eval_settings.apply(path_sac_config)
from export_correction_timeseries import save_timeseries

WIND_DIRECTION = os.environ.get(
    "NATE_WIND_DIRECTION", "headwind"
)

if WIND_DIRECTION not in (
    "headwind", "tailwind", "crosswind"
):
    raise ValueError(f"Invalid direction: {WIND_DIRECTION}")

PART_VARIABLE = "PATH_SAC_EVAL_PART"

run = path_sac_config.eval_settings()

project_dir = PROJECT_ROOT
run_dir = project_dir / path_sac_config.RUN_DIR / run["run_name"]
model_path = project_dir / (run["model"] or run_dir / "final_model.zip")
output_dir = (
    PROJECT_ROOT
    / "Evaluation_Nate_New"
    / "data"
    / "new_sac_flight1_comparison"
    / "06_sac_correction"
    / WIND_DIRECTION
    / "summary_v1"
)

if not run["pid_only"]:
    if not model_path.is_file():
        raise SystemExit(
            f"Model not found: {model_path}\n"
            "Set pid_only in PATH_EVAL for the baseline alone."
        )

    problem = path_sac_config.incompatibility(model_path, run_name=run["run_name"])

    if problem:
        raise SystemExit(problem)

seeds = path_sac_config.EVAL_SEEDS

if run["episodes"] is not None:
    seeds = seeds[:run["episodes"]]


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
    output_dir.mkdir(parents=True, exist_ok=False)

    parts = ["open"] + (["dijkstra"] if run["include_dijkstra"] else [])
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


def controllers():
    from path_sac_policy import load_path_policy

    result = {"pid_only": None}

    if not run["pid_only"]:
        result["pid_sac"] = load_path_policy(model_path)

    return result


def run_open_part(simulation_app):
    import numpy as np

    from path_sac_env import make_path_sac_env

    env = make_path_sac_env(simulation_app, render_sim=run["gui"])

    def fly(seed, scenario, route_type, profile, policy):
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
                "controller": "pid_only" if policy is None else "pid_sac",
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
        wind_name = (
            "old_wind" if profile == "training_range"
            else "new_wind"
        )

        controller_name = (
            "pid_only" if policy is None else "pid_sac"
        )

        timeseries_dir = (
            PROJECT_ROOT
            / "Evaluation_Nate_New"
            / "data"
            / f"new_sac_flight1_{wind_name}"
            / "06_sac_correction"
            / WIND_DIRECTION
            / "timeseries_10seeds_v1"
        )

        filename = (
            f"new_sac_flight1_{wind_name}_"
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
        policies = controllers()
        flights = []

        for scenario, route_type in path_sac_config.EVAL_SCENARIOS.items():
            if scenario != "straight":
                continue

            for profile in ("training_range", "gusty_top"):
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


def run_dijkstra_part(simulation_app):
    from path_navigation import (
        draw_wind,
        fly_route,
        load_navigation_sim,
        make_core,
        plan_route,
    )

    sim = load_navigation_sim(simulation_app)

    try:
        route = plan_route(sim, simulation_app)
        core = make_core(sim)
        policies = controllers()
        flights = []

        view = None

        if run["gui"]:
            from trace_view import TraceView

            view = TraceView()

        for profile_name, profile in path_sac_config.EVAL_WIND_PROFILES.items():
            for name, policy in policies.items():
                for seed in seeds:
                    wind = draw_wind(seed, profile_name)

                    flights.append({
                        "scenario": "dijkstra",
                        "wind_profile": profile_name,
                        "seed": int(seed),
                        "wind_seed": wind["seed"],
                        "route_seconds": route.reference.duration,
                        "controller": name,
                        **fly_route(
                            core, route, policy, wind, profile, run["gui"],
                            view=view,
                        ),
                    })

            print(f"Finished dijkstra / {profile_name}", flush=True)

        return flights

    finally:
        sim.close()


part = os.environ.get(PART_VARIABLE)

if part is None:
    run_parts()
    sys.exit(0)

from isaacsim import SimulationApp

# SimulationApp must exist before any omni, pxr, or isaacsim.core import.
simulation_app = SimulationApp({"headless": not run["gui"]})

try:
    flights = (
        run_open_part(simulation_app)
        if part == "open"
        else run_dijkstra_part(simulation_app)
    )

    (output_dir / f"flights_{part}.json").write_text(
        json.dumps(flights, indent=2),
        encoding="utf-8",
    )
finally:
    simulation_app.close()
