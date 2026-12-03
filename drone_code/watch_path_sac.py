"""Watch several approaches fly the same route in the same wind, one after another.

    /c/isaacsim/python.bat drone_code/watch_path_sac.py

Takes no arguments: set path_sac_config.PATH_WATCH first. Its mode, run_name, and
model lists give one approach per index, flown in that order. Before each flight
the drone is reset to the same start and the wind restarts from the same seed, so
every approach meets exactly the same gusts. Traces are never cleared: each
approach keeps its own color, listed in the console, and the planned route stays
green. A failure is marked in red and printed, but the flight keeps going to the
route's end; only a non-finite state stops it early.

Timeline buttons:
    Stop (the square)   skips to the next approach at once. On the last one, or
                        after every flight has finished, it starts again from the
                        first approach with the traces cleared.
    Pause               holds the flight; Play resumes it.

Flies through path_sac_policy.PathCore, the same loop as training and evaluation.
Nothing is saved. Close the window to exit.
"""
import copy
from pathlib import Path

import numpy as np

from isaacsim import SimulationApp

import path_sac_config


watch = path_sac_config.PATH_WATCH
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


def read_approaches():
    """The approaches in PATH_WATCH, checked before Isaac Sim starts."""
    modes, runs, models = watch["mode"], watch["run_name"], watch["model"]

    if not (len(modes) == len(runs) == len(models)) or not modes:
        raise SystemExit(
            "PATH_WATCH mode, run_name, and model must be lists of the same, "
            "non-zero length."
        )

    approaches = []

    for index, (mode, run_name, model) in enumerate(zip(modes, runs, models)):
        color_name, color = COLORS[index % len(COLORS)]
        approach = {
            "mode": mode,
            "run_name": run_name,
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

            run_dir = project_dir / path_sac_config.RUN_DIR / run_name
            model_path = project_dir / (model or run_dir / "final_model.zip")

            if not model_path.is_file():
                raise SystemExit(f"Approach {index}: model not found: {model_path}")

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
        elif mode != "pid":
            raise SystemExit(
                f'Approach {index}: mode must be "pid" or "pid_sac", not {mode!r}.'
            )

        approaches.append(approach)

    return approaches


approaches = read_approaches()

if watch["scene"] not in ("open", "dijkstra"):
    raise SystemExit('PATH_WATCH scene must be "open" or "dijkstra".')

try:
    profile = path_sac_config.wind_profile(watch["wind_profile"])

    if watch["scene"] == "open":
        stage = path_sac_config.stage_by_name(watch["route_stage"])
except (KeyError, ValueError) as error:
    raise SystemExit(str(error))

if (
    watch["scene"] == "open"
    and watch["route_type"] not in path_sac_config.EVAL_SCENARIOS.values()
):
    raise SystemExit(
        f"Unknown route_type {watch['route_type']}; choose from "
        f"{', '.join(sorted(set(path_sac_config.EVAL_SCENARIOS.values())))}."
    )

# SimulationApp must exist before any omni, pxr, or isaacsim.core import.
simulation_app = SimulationApp({"headless": False})


def open_flight(sim):
    """Route, wind, and airborne start for the open scene, drawn as training
    draws an episode: wind, then route, then start, from one generator."""
    import hover_task

    from path_reference import sample_reference

    rng = np.random.default_rng(watch["seed"])
    wind = hover_task.sample_stage_wind(rng, profile)

    _, reference = sample_reference(
        rng, stage["route"], path_sac_config.EPISODE, watch["route_type"]
    )

    task = dict(path_sac_config.EPISODE)
    task["target_position"] = reference.path[0]
    initial = hover_task.sample_initial_state(rng, task)

    return {
        "reference": reference,
        "wind": wind,
        "start": (
            initial["position"],
            initial["orientation"],
            initial["linear_velocity"],
            initial["angular_velocity"],
        ),
        "hover_motors": True,
        "launch_end": 0.0,
        "monitor": None,
        "limits": dict(path_sac_config.FAILURE),
        "duration": min(
            reference.duration, path_sac_config.EPISODE["max_seconds"]
        ),
    }


def dijkstra_flight(sim):
    """PATH_NAV's warehouse route from the launch pad, motors off."""
    from path_navigation import ObstacleMonitor, draw_wind, plan_route

    settings = path_sac_config.NAVIGATION
    route = plan_route(sim, simulation_app)

    limits = dict(path_sac_config.FAILURE)
    limits["max_position_error"] = settings["max_position_error"]
    limits["min_height"] = -np.inf

    return {
        "reference": route.reference,
        "wind": draw_wind(watch["seed"], watch["wind_profile"]),
        "start": (
            route.start, sim.initial_orientations[0], np.zeros(3), np.zeros(3)
        ),
        "hover_motors": False,
        "launch_end": (
            route.launch_end if settings["residual_after_launch"] else 0.0
        ),
        "monitor": ObstacleMonitor(route.geometry, route.occupancy),
        "limits": limits,
        "duration": route.reference.duration,
    }


STOPPED = "stopped"


def hold_while_paused(sim):
    """Idle while paused. True if Stop was pressed, False on Play or close."""
    while sim.is_running() and not sim.world.is_playing():
        if sim.world.is_stopped():
            return True

        simulation_app.update()

    return False


def wait_for_stop(sim):
    """After the last flight: idle until Stop (True) or the window closes."""
    while sim.is_running():
        if sim.world.is_stopped():
            return True

        simulation_app.update()

    return False


def restart_after_stop(sim):
    """Back to a playing world after the GUI's Stop."""
    sim.reset_after_stop()
    sim.world.play()


def fly(sim, approach, flight, view, first):
    """One approach over the whole route. Returns its metrics, STOPPED if the
    timeline's Stop was pressed, or None if the window was closed."""
    import hover_task

    from path_sac_policy import PathTrace

    core = approach["core"]
    policy = approach["policy"]
    reference = flight["reference"]

    motors = (
        np.full(4, core.hover_motor_speed)
        if flight["hover_motors"]
        else np.zeros(4)
    )
    sim.teleport(*flight["start"], motors)

    core.begin(reference)
    core.apply_wind(copy.deepcopy(flight["wind"]), profile)
    view.begin(reference.path, clear=first)

    trace = PathTrace()
    failure = None
    failure_time = None
    collided = False

    state = sim.read_drone_state()
    final_step = int(np.ceil(flight["duration"] / sim.dt))

    for step in range(final_step):
        if not sim.is_running():
            return None

        if not sim.world.is_playing():
            if hold_while_paused(sim):
                return STOPPED

            if not sim.is_running():
                return None

            # Physics did not move while paused, but read again to be safe.
            state = sim.read_drone_state()

        if not hover_task.state_is_valid(state):
            failure = failure or "invalid_state"
            break

        if step % core.decimation == 0:
            sample = core.sample()
            observation = core.observe(state)

            trace.record(
                state["position"],
                np.linalg.norm(sample.position - state["position"]),
                core.action,
                core.previous_action,
            )

            core.apply_action(
                policy(observation)
                if policy is not None and core.time >= flight["launch_end"]
                else np.zeros(4, dtype=np.float32)
            )

        trace.saturated_steps += int(core.step(state, render=True))
        trace.physics_steps += 1

        # A button clicked during that render: handle it before reading physics,
        # whose views a Stop invalidates.
        if not sim.world.is_playing():
            continue

        state = sim.read_drone_state()

        if not hover_task.state_is_valid(state):
            failure = failure or "invalid_state"
            break

        sample = core.sample()
        view.record(state["position"], sample.position, approach["color"])

        core.completion.update(
            state, sample, reference.final_position, sim.dt, core.time
        )

        if failure is not None:
            continue

        # Only the first failure is reported; the flight carries on.
        reason = core.failure_reason(state, sample.position, flight["limits"])

        if (
            reason is None
            and flight["monitor"] is not None
            and core.time >= flight["launch_end"]
            and flight["monitor"].collided(np.asarray(state["position"]))
        ):
            reason = "collision"
            collided = True

        if reason is not None:
            failure = reason
            failure_time = core.time
            view.mark_failure(state["position"])
            print(
                f"  {approach['label']}: {reason} at t={core.time:.2f} s, "
                "still flying",
                flush=True,
            )

    metrics = trace.metrics(reference.path, failure, collided, core.completion)
    metrics["failure_time"] = failure_time

    return metrics


def main():
    from path_sac_policy import PathCore, load_path_policy
    from trace_view import TraceView

    if watch["scene"] == "open":
        from hover_env import make_hover_sim

        sim = make_hover_sim(simulation_app, path_sac_config.BASE_WIND)
        flight = open_flight(sim)
    else:
        from path_navigation import load_navigation_sim

        sim = load_navigation_sim(simulation_app)
        flight = dijkstra_flight(sim)

    try:
        for approach in approaches:
            approach["core"] = PathCore(
                sim,
                disturbance=approach["disturbance"],
                residual_limits=approach["residual_limits"],
            )
            approach["policy"] = (
                load_path_policy(approach["model_path"])
                if approach["model_path"] is not None
                else None
            )

        sim.world.play()
        view = TraceView()

        wind = flight["wind"]
        print(
            f"\nScene {watch['scene']}, wind {watch['wind_profile']} "
            f"(mean {np.linalg.norm(wind['mean_wind']):.1f} m/s), "
            f"seed {watch['seed']}, route {flight['reference'].duration:.1f} s",
            flush=True,
        )

        for approach in approaches:
            print(f"  {approach['color_name']:8} {approach['label']}", flush=True)

        print(
            "\nStop (square button) skips to the next approach; on the last one "
            "it starts again from the first.",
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

            # The first approach of each round clears the earlier round's traces.
            metrics = fly(sim, approach, flight, view, first=index == 0)

            if metrics is None:
                return

            if metrics == STOPPED:
                if index == last:
                    print("Stopped; starting again from the first.", flush=True)
                else:
                    print("Stopped; skipping to the next.", flush=True)

                restart_after_stop(sim)
                index = 0 if index == last else index + 1
                continue

            results[index] = metrics

            if index < last:
                index += 1
                continue

            print_results(results)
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


def print_results(results):
    print(
        f"\n{'color':9}{'RMSE':>7}{'cross':>7}{'max':>7}{'done':>6}  "
        "failure            approach"
    )

    for index, approach in enumerate(approaches):
        if index not in results:
            print(f"{approach['color_name']:9}{'skipped':>27}{'':27}"
                  f"{approach['label']}")
            continue

        m = results[index]
        failure = (
            f"{m['failure_reason']} @ {m['failure_time']:.1f} s"
            if m["failure_time"] is not None
            else (m["failure_reason"] or "-")
        )
        print(
            f"{approach['color_name']:9}{m['position_rmse']:7.3f}"
            f"{m['cross_track_rmse']:7.3f}{m['max_deviation']:7.2f}"
            f"{str(m['completed']):>6}  {failure:19}{approach['label']}"
        )


try:
    main()
finally:
    simulation_app.close()
