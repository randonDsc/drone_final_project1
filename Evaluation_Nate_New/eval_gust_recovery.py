"""Experiment 03, gust recovery: hover with an added gust, against a control.

    set NATE_GUST_SPEED=2.0 (default; 0 flies the no-gust control)
    C:\\isaacsim\\python.bat Evaluation_Nate_New\\eval_gust_recovery.py

The mean wind keeps its sampled direction (no swing) and NATE_GUST_SPEED m/s is
added along world x from 2.0 to 2.5 s; turbulence stays on. Run once with the
gust and once with 0 for the matched control. Model and winds from
nate_eval_settings. analyze_gust_recovery.py compares the two.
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

from export_gust_timeseries import save_gust_timeseries
GUST_START = 2.0
GUST_END = 2.5

GUST_SPEED = float(
    os.environ.get("NATE_GUST_SPEED", "2.0")
)

GUST_CONDITION = (
    "gust" if GUST_SPEED > 0 else "no_gust"
)

PART_VARIABLE = "PATH_SAC_EVAL_PART"

run = common.run
seeds = common.seeds
output_dir = common.comparison_dir("03_gust_recovery", f"{GUST_CONDITION}_summary_v1")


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
        base_mean_wind = env.sim.wind.mean_wind.copy()

        # Keep background mean wind direction fixed.
        env.core.direction_rate = 0.0
        env.core.swing = None

        gust_vector = np.array([GUST_SPEED, 0.0, 0.0])

        while True:
            current_time = float(env.core.time)

            gust_active = (
                GUST_SPEED > 0
                and GUST_START - 1e-6 <= current_time
                and current_time < GUST_END - 1e-6
            )

            env.sim.wind.mean_wind = (
                base_mean_wind + gust_vector
                if gust_active
                else base_mean_wind.copy()
            )
            action = (
                np.zeros(4, dtype=np.float32)
                if policy is None
                else policy(observation)
            )

            observation, _, terminated, truncated, step_info = env.step(action)
            reason = step_info["failure_reason"]
            timeseries_rows.append({
                "scenario": scenario,
                "wind_profile": profile,
                "seed": int(seed),
                "controller": "pid_only" if policy is None else common.RL,
                "time": float(env.core.time),
                "position_error": step_info["position_error"],
                "residual_norm": step_info["residual_norm"],
                "gust_active": gust_active,
                "gust_added_x": GUST_SPEED if gust_active else 0.0,
                "mean_wind_x": float(env.sim.wind.mean_wind[0]),
            })

            if terminated or truncated:
                break
        controller_name = (
            "pid_only" if policy is None else common.RL
        )

        timeseries_dir = (
            common.wind_dir(profile)
            / "03_gust_recovery"
            / f"{GUST_CONDITION}_10seeds_v1"
        )

        filename = (
            f"{common.timeseries_prefix(profile)}"
            f"{GUST_CONDITION}_"
            f"{scenario}_{controller_name}_seed{seed}.csv"
        )

        file_path = timeseries_dir / filename

        if file_path.exists():
            raise FileExistsError(f"Refusing to overwrite: {file_path}")

        save_gust_timeseries(timeseries_rows, file_path)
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
            if scenario != "hover":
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
