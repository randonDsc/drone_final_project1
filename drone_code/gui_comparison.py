"""Optional presentation helpers; never modify physics or controller state."""
import time
import numpy as np


def camera_pose(path, position, mode, distance):
    position = np.asarray(position, dtype=float)
    if mode == 'route':
        path = np.asarray(path, dtype=float)
        target = (path.min(axis=0) + path.max(axis=0)) / 2
        distance = max(distance, 1.5 * float(np.linalg.norm(np.ptp(path, axis=0))))
    else:
        target = position
    direction = np.array([1., -1., .8])
    direction /= np.linalg.norm(direction)
    return target + distance * direction, target


class ComparisonView:
    def __init__(self, path, mode, distance, speed):
        self.path, self.mode, self.distance, self.speed = path, mode, distance, speed
        self.started = time.perf_counter()

    def camera(self, position):
        if self.mode == 'manual' or not np.isfinite(position).all():
            return
        from omni.kit.viewport.utility import get_active_viewport
        from isaacsim.core.utils.viewports import set_camera_view
        viewport = get_active_viewport()
        if viewport is None:
            raise RuntimeError('No active viewport available for comparison camera')
        eye, target = camera_pose(self.path, position, self.mode, self.distance)
        set_camera_view(eye=eye, target=target, camera_prim_path=str(viewport.camera_path), viewport_api=viewport)

    def pace(self, simulation_time):
        if self.speed > 0:
            remaining = simulation_time / self.speed - (time.perf_counter() - self.started)
            if remaining > 0:
                time.sleep(remaining)

    @staticmethod
    def baseline_trace(points, draw):
        points = np.asarray(points, dtype=float)
        if len(points) < 2:
            return
        valid = np.isfinite(points[:-1]).all(axis=1) & np.isfinite(points[1:]).all(axis=1)
        starts, ends = points[:-1][valid], points[1:][valid]
        draw.draw_lines([tuple(p) for p in starts], [tuple(p) for p in ends],
                        [(1., .55, .05, 1.)] * len(starts), [3.] * len(starts))
