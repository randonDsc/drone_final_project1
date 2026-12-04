"""Experiment 01, overall performance: the full evaluation of one model.

    C:\\isaacsim\\python.bat Evaluation_Nate_New\\eval_path_sac.py

The model, run and output name come from nate_eval_settings.EVAL; SAC and
TD-MPC2 models both work. PID-only and PID + the model fly every combination of:

    path_sac_config.EVAL_SEEDS (10) x EVAL_SCENARIOS (hover, straight, turns,
    altitude, circle, figure_eight) x every EVAL_WIND_PROFILES (8)

plus the Dijkstra route in the warehouse in every profile (include_dijkstra):
560 flights per controller. Each seed fixes route, start and wind, so both
controllers, and every model, fly the same realizations. The policy is frozen
and deterministic (TD-MPC2's planner is seeded per flight). Failed flights stay
in every number; see drone_code/PATH_SAC.md for the metrics.

The open-scene routes and the Dijkstra route need different scenes, so this
script launches itself once for each and merges the results into
data/<name>_comparison/01_overall_performance/full_v1/: results.json,
flights.csv and summary.csv. plot_new_sac_comparison.py makes the figures.

This replaces drone_code/eval_path_sac.py and eval_path_tdmpc.py, whose output
format it keeps.
"""
import csv
import json
import os
import subprocess
import sys
from pathlib import Path

import nate_common as common

import path_sac_config  # noqa: E402  (main's, via nate_common)


PART_VARIABLE = "PATH_SAC_EVAL_PART"

# Set NATE_EVAL_WORKERS=N (N > 1) to split the open-scene routes over N
# processes, with at most N running at once; the Dijkstra part starts when one
# finishes. Every flight is seeded on its own, so the merged results are the
# same as with one process.
WORKERS_VARIABLE = "NATE_EVAL_WORKERS"

run = common.run
output_dir = common.comparison_dir("01_overall_performance", "full_v1")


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

    workers = int(os.environ.get(WORKERS_VARIABLE, "1"))
    open_parts = (
        ["open"] if workers <= 1
        else [f"open_{i}" for i in range(min(workers, len(path_sac_config.EVAL_SCENARIOS)))]
    )
    parts = open_parts + (["dijkstra"] if run["include_dijkstra"] else [])

    def launch(part):
        return subprocess.Popen(
            [sys.executable, str(Path(__file__).resolve())],
            env={**os.environ, PART_VARIABLE: part,
                 "NATE_EVAL_PART_COUNT": str(len(open_parts))},
        )

    # At most `workers` parts at a time (each Isaac Sim needs about 10 GB of
    # committed memory); the next part starts when one finishes.
    import time

    waiting, running, codes = list(parts), {}, {}

    while waiting or running:
        while waiting and len(running) < max(workers, 1):
            part = waiting.pop(0)
            running[part] = launch(part)

        for part, process in list(running.items()):
            if process.poll() is not None:
                codes[part] = process.returncode
                del running[part]

        time.sleep(2)

    failed = [part for part, code in codes.items() if code != 0]

    if failed:
        raise SystemExit(f"Evaluation part(s) {', '.join(failed)} failed.")

    # In part order, which is the order one process would have flown them.
    flights = []

    for part in parts:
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
            {
                "settings": {**run, "model": str(common.model_path)},                "overall": overall,
                "summary": summary,
                "flights": flights,
            },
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


def open_scenarios(part):
    """The EVAL_SCENARIOS this open part flies: all for "open"; for "open_i",
    the i-th of NATE_EVAL_PART_COUNT consecutive slices."""
    scenarios = list(path_sac_config.EVAL_SCENARIOS.items())

    if part == "open":
        return scenarios

    index = int(part.split("_")[1])
    count = int(os.environ["NATE_EVAL_PART_COUNT"])
    size, extra = divmod(len(scenarios), count)
    start = index * size + min(index, extra)
    return scenarios[start:start + size + (index < extra)]


def run_open_part(simulation_app, part):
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
        policies = common.controllers()
        flights = []

        for scenario, route_type in open_scenarios(part):
            for profile in path_sac_config.EVAL_WIND_PROFILES:
                baseline = {}

                for name, policy in policies.items():
                    for seed in common.seeds:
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
        plan_route,
    )

    sim = load_navigation_sim(simulation_app)

    try:
        route = plan_route(sim, simulation_app)
        core = common.make_navigation_core(sim)
        policies = common.controllers()
        flights = []

        view = None

        if run["gui"]:
            from trace_view import TraceView

            view = TraceView()

        for profile_name, profile in path_sac_config.EVAL_WIND_PROFILES.items():
            for name, policy in policies.items():
                for seed in common.seeds:
                    wind = draw_wind(seed, profile_name)
                    common.reset_policy(policy, seed)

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

from isaacsim import SimulationApp  # noqa: E402

# SimulationApp must exist before any omni, pxr, or isaacsim.core import.
simulation_app = SimulationApp({"headless": not run["gui"]})

try:
    flights = (
        run_dijkstra_part(simulation_app)
        if part == "dijkstra"
        else run_open_part(simulation_app, part)
    )

    (output_dir / f"flights_{part}.json").write_text(
        json.dumps(flights, indent=2),
        encoding="utf-8",
    )
finally:
    simulation_app.close()
