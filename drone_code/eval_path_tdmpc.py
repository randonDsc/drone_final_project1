"""Compare PID-only with PID + TD-MPC2. Run with Isaac Sim's python.bat.

    /c/isaacsim/python.bat drone_code/eval_path_tdmpc.py

Takes no arguments: set path_tdmpc_config.PATH_EVAL first. The SAC workflow's
evaluation set, unchanged: path_sac_config.EVAL_SEEDS, the six open-scene
EVAL_SCENARIOS (hover, straight, turns, altitude, circle, figure-eight) and the
Dijkstra route, each in all EVAL_WIND_PROFILES. A seed fixes route, start, and
wind, so these are the realizations the SAC runs flew, and their results can be
compared row by row. The model is frozen; the planner's sampling is seeded per
flight, so a flight is reproducible.

The open-scene routes and the Dijkstra route need different scenes, so this
script launches itself once for each and then merges the results. Writes
runs/flight_tdmpc/<run_name>/evaluation/<model>/: results.json, flights.csv,
and summary.csv, in eval_path_sac.py's format. Controller names: "pid_only",
and "pid_tdmpc" (planner) or "pid_tdmpc_prior" (policy prior only).
"""
import csv
import json
import os
import subprocess
import sys
from pathlib import Path

import path_sac_config
import path_tdmpc_config as config


PART_VARIABLE = "PATH_TDMPC_EVAL_PART"

run = config.PATH_EVAL

try:
    setup = config.activate(run["run_name"])
except ValueError as error:
    raise SystemExit(str(error))

project_dir = Path(__file__).resolve().parents[1]
run_dir = project_dir / config.RUN_DIR / run["run_name"]
model_path = project_dir / (run["model"] or run_dir / "final_model.pt")
output_dir = run_dir / "evaluation" / (
    model_path.stem + ("" if run["planner"] else "_prior")
)
controller_name = "pid_tdmpc" if run["planner"] else "pid_tdmpc_prior"

if not model_path.is_file():
    raise SystemExit(f"Model not found: {model_path}")

problem = config.incompatibility(model_path, run_name=run["run_name"])

if problem:
    raise SystemExit(problem)

disturbance = path_sac_config.disturbance_settings(setup)
residual_limits = path_sac_config.residual_limits(setup)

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
    output_dir.mkdir(parents=True, exist_ok=True)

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

    # Every flight of each controller, as one line.
    by_controller = {}

    for flight in flights:
        by_controller.setdefault(flight["controller"], []).append(flight)

    overall = [
        {"controller": controller, **summarize(rows)}
        for controller, rows in by_controller.items()
    ]

    (output_dir / "results.json").write_text(
        json.dumps(
            {"overall": overall, "summary": summary, "flights": flights},
            indent=2,
        ),
        encoding="utf-8",
    )
    write_csv(output_dir / "flights.csv", flights)
    write_csv(output_dir / "summary.csv", summary)

    print(
        f"\n{'scenario':14}{'wind':16}{'mode':17}{'RMSE':>7}{'cross':>7}"
        f"{'max':>7}{'done':>6}{'fail':>6}{'sat':>7}{'|a|':>7}{'|da|':>7}"
    )

    for s in summary:
        print(
            f"{s['scenario']:14}{s['wind_profile']:16}{s['controller']:17}"
            f"{s['position_rmse']:7.3f}{s['cross_track_rmse']:7.3f}"
            f"{s['max_deviation']:7.2f}{s['completion_rate']:6.2f}"
            f"{s['failure_rate']:6.2f}{s['saturation_rate']:7.3f}"
            f"{s['residual_norm']:7.3f}{s['residual_change']:7.3f}"
        )

    print("\nAll flights:")

    for s in overall:
        failures = round(s["failure_rate"] * s["flights"])
        print(
            f"  {s['controller']:17} {s['flights']} flights, RMSE "
            f"{s['position_rmse']:.3f} m, {failures} failures, completion "
            f"{100 * s['completion_rate']:.1f}%"
        )

    print(f"\nSaved results in {output_dir}", flush=True)


def controllers():
    from path_tdmpc_agent import TDMPCPolicy

    result = {}

    if run["include_pid"]:
        result["pid_only"] = None

    result[controller_name] = TDMPCPolicy(model_path, use_planner=run["planner"])

    return result


def run_open_part(simulation_app):
    import numpy as np

    from path_sac_env import make_path_sac_env

    env = make_path_sac_env(
        simulation_app, render_sim=run["gui"], disturbance=disturbance,
        residual_limits=residual_limits,
    )

    def fly(seed, scenario, route_type, profile, policy):
        if policy is not None:
            policy.reset(seed)

        observation, info = env.reset(seed=seed, options={
            "route_stage": path_sac_config.EVAL_ROUTE_STAGE,
            "route_type": route_type,
            "wind_profile": profile,
        })

        reason = None

        while True:
            action = (
                np.zeros(4, dtype=np.float32)
                if policy is None
                else policy(observation)
            )

            observation, _, terminated, truncated, step_info = env.step(action)
            reason = step_info["failure_reason"]

            if terminated or truncated:
                break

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
            for profile in path_sac_config.EVAL_WIND_PROFILES:
                baseline = {}

                for name, policy in policies.items():
                    for seed in seeds:
                        row = fly(seed, scenario, route_type, profile, policy)
                        row["controller"] = name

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
        core = make_core(
            sim, disturbance=disturbance, residual_limits=residual_limits
        )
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

                    if policy is not None:
                        policy.reset(seed)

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
