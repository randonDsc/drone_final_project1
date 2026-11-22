"""Fly the Dijkstra route with the flight model. Run with Isaac Sim's python.bat.

    /c/isaacsim/python.bat drone_code/navigate_path_sac.py

Takes no arguments: set path_sac_config.PATH_NAV first. Its mode, run_name, and
model lists give one approach per index, flown in that order on the same route
and the same wind (one seed). mode "pid" flies PID only. mode "pid_sac" stops with
an error if the model is missing or incompatible; it never falls back on its own.
motor_physics.py and its modes are not involved.

Uses the same reference, observations, action scaling, and timing as training,
through path_sac_policy.PathCore. A failure is marked in red and logged, and the
flight keeps going to the route's end.

With gui, every approach's trace stays on screen in its own color (listed in the
console), and the timeline buttons work:
    Stop (the square)   skips to the next approach at once. On the last one, or
                        after every flight has finished, it starts again from the
                        first approach with the traces cleared.
    Pause               holds the flight; Play resumes it.
Close the window to exit. Without gui each approach flies once.

With airborne_start the takeoff is skipped: each flight starts where the launch
ends, hovering with the motors spinning, as training episodes do.

Each finished flight is saved as runs/flight_sac/<run_name>/navigation/
<mode>_<wind_profile>[_airborne].json; PID-only flights without a run_name go
under pid_only.
"""
import json
from pathlib import Path

from isaacsim import SimulationApp

import path_sac_config


run = path_sac_config.PATH_NAV
project_dir = Path(__file__).resolve().parents[1]

# Trace colors (RGBA) by approach index. Not green (planned route), red
# (failures), or yellow (the reference point).
COLORS = (
    ("blue", (0.1, 0.55, 1.0, 1.0)),
    ("orange", (1.0, 0.55, 0.05, 1.0)),
    ("magenta", (0.9, 0.2, 0.9, 1.0)),
    ("cyan", (0.2, 0.95, 0.95, 1.0)),
    ("white", (0.95, 0.95, 0.95, 1.0)),
    ("pink", (1.0, 0.6, 0.75, 1.0)),
)


def as_list(value):
    return list(value) if isinstance(value, (list, tuple)) else [value]


def read_approaches():
    """The approaches in PATH_NAV, checked before Isaac Sim starts."""
    modes = as_list(run["mode"])
    runs = as_list(run["run_name"])
    models = as_list(run["model"])

    if not (len(modes) == len(runs) == len(models)) or not modes:
        raise SystemExit(
            "PATH_NAV mode, run_name, and model must be lists of the same, "
            "non-zero length."
        )

    approaches = []

    for index, (mode, run_name, model) in enumerate(zip(modes, runs, models)):
        color_name, color = COLORS[index % len(COLORS)]

        if mode not in ("pid", "pid_sac"):
            raise SystemExit(
                f'Approach {index}: mode must be "pid" or "pid_sac", not {mode!r}.'
            )

        folder = run_name or "pid_only"
        run_dir = project_dir / path_sac_config.RUN_DIR / folder

        approach = {
            "mode": mode,
            "run_name": run_name,
            "run_dir": run_dir,
            "model_path": None,
            "disturbance": None,
            "residual_limits": None,
            "color_name": color_name,
            "color": color,
            "label": "PID only",
        }

        if mode == "pid_sac":
            if not run_name:
                raise SystemExit(f'Approach {index}: "pid_sac" needs a run_name.')

            model_path = project_dir / (model or run_dir / "final_model.zip")

            if not model_path.is_file():
                raise SystemExit(
                    f"Approach {index}: model not found: {model_path}\n"
                    'Train one, set its model in PATH_NAV, or use mode "pid".'
                )

            problem = path_sac_config.incompatibility(
                model_path, run_name=run_name
            )

            if problem:
                raise SystemExit(f"Approach {index}: {problem}")

            approach.update(
                model_path=model_path,
                disturbance=path_sac_config.disturbance_settings(run_name),
                residual_limits=path_sac_config.residual_limits(run_name),
                label=f"{run_name} PID + SAC ({model_path.name})",
            )

        approaches.append(approach)

    return approaches


approaches = read_approaches()

try:
    path_sac_config.wind_profile(run["wind_profile"])
except KeyError as error:
    raise SystemExit(str(error))

# SimulationApp must exist before any omni, pxr, or isaacsim.core import.
simulation_app = SimulationApp({"headless": not run["gui"]})


def save(approach, metrics):
    output = approach["run_dir"] / "navigation"
    output.mkdir(parents=True, exist_ok=True)

    suffix = "_airborne" if run.get("airborne_start", False) else ""
    path = output / f"{approach['mode']}_{run['wind_profile']}{suffix}.json"
    path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    print(f"Saved {path}", flush=True)


def print_results(results):
    print(
        f"\n{'color':9}{'RMSE':>7}{'cross':>7}{'max':>7}{'done':>6}  "
        "failure          approach"
    )

    for index, approach in enumerate(approaches):
        if index not in results:
            print(f"{approach['color_name']:9}{'skipped':>27}{'':19}"
                  f"{approach['label']}")
            continue

        m = results[index]
        print(
            f"{approach['color_name']:9}{m['position_rmse']:7.3f}"
            f"{m['cross_track_rmse']:7.3f}{m['max_deviation']:7.2f}"
            f"{str(m['completed']):>6}  {str(m['failure_reason'] or '-'):17}"
            f"{approach['label']}"
        )


def main():
    from path_navigation import (
        STOPPED,
        draw_wind,
        fly_route,
        load_navigation_sim,
        make_core,
        plan_route,
        restart_after_stop,
        wait_for_stop,
    )
    from path_sac_policy import load_path_policy

    sim = load_navigation_sim(simulation_app)

    try:
        route = plan_route(sim, simulation_app)

        for approach in approaches:
            approach["core"] = make_core(
                sim,
                disturbance=approach["disturbance"],
                residual_limits=approach["residual_limits"],
            )
            approach["policy"] = (
                load_path_policy(approach["model_path"])
                if approach["model_path"] is not None
                else None
            )

        profile = path_sac_config.wind_profile(run["wind_profile"])

        # Planned route (green) and one flown trace per approach.
        view = None

        if run["gui"]:
            from trace_view import TraceView

            view = TraceView()

        start = (
            f"airborne at {route.launch_end:.1f} s, after the launch"
            if run.get("airborne_start", False)
            else "on the pad"
        )
        print(
            f"\nWind {run['wind_profile']}, seed {run['seed']}, route "
            f"{route.reference.duration:.1f} s, starting {start}. "
            "Approaches in order:",
            flush=True,
        )

        for approach in approaches:
            print(f"  {approach['color_name']:8} {approach['label']}", flush=True)

        if run["gui"]:
            print(
                "Stop (square button) skips to the next approach; on the last "
                "one it starts again from the first.",
                flush=True,
            )

        results = {}
        index = 0
        last = len(approaches) - 1

        while sim.is_running():
            approach = approaches[index]

            if index == 0:
                results = {}

            print(f"\nFlying {index}: {approach['label']}", flush=True)

            # The same seed gives every approach the same gusts.
            metrics = fly_route(
                approach["core"],
                route,
                approach["policy"],
                draw_wind(run["seed"], run["wind_profile"]),
                profile,
                run["gui"],
                view=view,
                keep_flying=True,
                color=approach["color"] if run["gui"] else None,
                clear_view=index == 0,
                watch_timeline=run["gui"],
                airborne_start=run.get("airborne_start", False),
            )

            if metrics == STOPPED:
                if index == last:
                    print("Stopped; starting again from the first.", flush=True)
                else:
                    print("Stopped; skipping to the next.", flush=True)

                restart_after_stop(sim)
                index = 0 if index == last else index + 1
                continue

            # While the window closes, physics readings are not a real flight.
            if not sim.is_running():
                return

            results[index] = metrics
            save(approach, metrics)

            if index < last:
                index += 1
                continue

            print_results(results)

            if not run["gui"]:
                return

            print(
                "\nAll flights done. Stop (square button) flies them all again; "
                "close the window to exit.",
                flush=True,
            )

            # Keep the traces on screen without moving the drone.
            sim.world.pause()

            if not wait_for_stop(sim):
                return

            restart_after_stop(sim)
            index = 0

    finally:
        sim.close()


try:
    main()
finally:
    simulation_app.close()
