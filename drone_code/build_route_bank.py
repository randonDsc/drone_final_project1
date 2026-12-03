"""Plan random Dijkstra routes for training. Run with Isaac Sim's python.bat.

    /c/isaacsim/python.bat drone_code/build_route_bank.py

Takes no arguments: see path_sac_config.ROUTE_BANK. For each scene listed there it
loads the scene, builds the occupancy grid once, then repeatedly draws a random
free start and goal and plans between them with the navigation planner
(navigation.plan_flight, unchanged). Corners are rounded as path_navigation does,
only where the planner's own line_of_sight check passes. Routes that are too short,
too long, climb too much, or have no corner are skipped.

Each scene runs in its own process (one scene per Isaac Sim launch), then the
results are merged into ROUTE_BANK["file"]. Training flies them in the open scene
as route type "planned" (path_reference.place_planned); no physics runs here.
"""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

import path_sac_config


SCENE_VARIABLE = "ROUTE_BANK_SCENE"

settings = path_sac_config.ROUTE_BANK
project_dir = Path(__file__).resolve().parents[1]
output = project_dir / settings["file"]


def part_path(scene):
    return output.with_name(f"{output.stem}_{scene}.json")


def run_scenes():
    routes = []

    for scene in settings["scenes"]:
        result = subprocess.run(
            [sys.executable, str(Path(__file__).resolve())],
            env={**os.environ, SCENE_VARIABLE: scene},
        )

        if result.returncode != 0:
            raise SystemExit(f"Route bank for scene '{scene}' failed.")

        routes += json.loads(part_path(scene).read_text(encoding="utf-8"))

    output.write_text(
        json.dumps({"settings": settings, "routes": routes}),
        encoding="utf-8",
    )

    for scene in settings["scenes"]:
        part_path(scene).unlink()

    lengths = [route["length"] for route in routes]
    print(
        f"\nSaved {len(routes)} routes to {output}: length "
        f"{min(lengths):.1f}-{max(lengths):.1f} m, median {np.median(lengths):.1f} m",
        flush=True,
    )


def path_length(points):
    return float(np.sum(np.linalg.norm(np.diff(points, axis=0), axis=1)))


def plan_scene(simulation_app, scene):
    import sim_config

    from drone_sim import DroneSim
    from mapping import build_occupancy_map, read_scene_geometry
    from navigation import line_of_sight, plan_flight
    from path_reference import round_corners

    scene_settings = path_sac_config.NAVIGATION_SCENES[scene]

    wind_config = dict(sim_config.WIND)
    wind_config.update(path_sac_config.BASE_WIND)

    sim = DroneSim(
        simulation_app,
        project_dir / scene_settings["scene"],
        wind_config=wind_config,
    )

    try:
        sim.world.pause()
        positions, _ = sim.body.get_world_poses()
        pad = np.asarray(positions[0], dtype=float).copy()

        # One grid for the whole scene: its bounds already cover every obstacle.
        goal = np.array([
            pad[0] + scene_settings["goal_offset_xy"][0],
            pad[1] + scene_settings["goal_offset_xy"][1],
            scene_settings["goal_height"],
        ])
        geometry = read_scene_geometry(sim.stage, pad)
        occupancy = build_occupancy_map(geometry, pad, goal)

        low_xy = occupancy.origin[:2] + 1.0
        high_xy = occupancy.upper[:2] - 1.0
        print(
            f"{scene}: grid {occupancy.grid.shape}, x {low_xy[0]:.1f}..{high_xy[0]:.1f}, "
            f"y {low_xy[1]:.1f}..{high_xy[1]:.1f}",
            flush=True,
        )

        rng = np.random.default_rng(
            settings["seed"] + list(settings["scenes"]).index(scene)
        )

        def free_point():
            for _ in range(1000):
                point = np.array([
                    *rng.uniform(low_xy, high_xy),
                    rng.uniform(*settings["height_range"]),
                ])

                if occupancy.grid[occupancy.index(point)] == 0:
                    return point

            raise RuntimeError(f"No free point found in {scene}.")

        def progress(expanded):
            simulation_app.update()

            if not simulation_app.is_running():
                raise RuntimeError("Simulation closed during planning.")

        routes = []
        tries = 0
        started = time.monotonic()

        while len(routes) < settings["routes_per_scene"]:
            tries += 1

            if tries > 20 * settings["routes_per_scene"]:
                print(f"{scene}: stopping after {tries} tries.", flush=True)
                break

            start = free_point()
            end = free_point()
            distance = np.linalg.norm(end[:2] - start[:2])

            if not settings["distance_range"][0] <= distance <= settings["distance_range"][1]:
                continue

            try:
                plan = plan_flight(occupancy, geometry, start, end, progress=progress)
            except (ValueError, RuntimeError) as error:
                if "closed" in str(error):
                    raise
                continue

            waypoints = np.asarray(plan.waypoints, dtype=float)
            length = path_length(waypoints)
            span = float(np.ptp(waypoints[:, 2]))

            if (
                len(waypoints) < settings["min_waypoints"]
                or not settings["length_range"][0] <= length <= settings["length_range"][1]
                or span > settings["max_height_span"]
            ):
                continue

            points = round_corners(
                waypoints,
                settings["corner_radius"],
                spacing=path_sac_config.EPISODE["spacing"],
                is_safe=lambda a, b: line_of_sight(occupancy, a, b),
            )

            routes.append({
                "scene": scene,
                "start": start.tolist(),
                "goal": end.tolist(),
                "waypoints": waypoints.tolist(),
                "points": np.round(points, 4).tolist(),
                "length": length,
                "height_span": span,
            })

            print(
                f"{scene}: {len(routes)}/{settings['routes_per_scene']} "
                f"({length:.1f} m, {len(waypoints)} waypoints, "
                f"{time.monotonic() - started:.0f} s)",
                flush=True,
            )

        return routes

    finally:
        sim.close()


scene = os.environ.get(SCENE_VARIABLE)

if scene is None:
    run_scenes()
    sys.exit(0)

from isaacsim import SimulationApp

# SimulationApp must exist before any omni, pxr, or isaacsim.core import.
simulation_app = SimulationApp({"headless": True})

try:
    part_path(scene).write_text(
        json.dumps(plan_scene(simulation_app, scene)),
        encoding="utf-8",
    )
finally:
    simulation_app.close()
