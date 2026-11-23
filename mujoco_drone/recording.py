"""Streaming flight logs, with explicit frames, units, and control intervals."""
import csv
from pathlib import Path

import numpy as np

from .sensors import read_imu


def columns(row, prefix, values, axes="xyz"):
    for name, value in zip(axes, np.asarray(values).ravel()):
        row[f"{prefix}_{name}"] = float(value)


class FlightRecorder:
    def __init__(self, path):
        self.file = Path(path).open("w", newline="")
        self.writer = None

    def record(self, env, state, sample):
        sim, core = env.sim, env.core
        last = sim.last
        row = dict(time_s=float(sim.data.time),
                   control_interval_start_s=last["interval_start"],
                   control_interval_end_s=last["interval_end"],
                   any_motor_saturated=int(last["saturated"]),
                   torque_fits=int(sim.torque_fits),
                   authority_lost_seconds=core.authority_lost_seconds)
        for prefix, values, axes in (
            ("truth_origin_position_m", state["position"], "xyz"),
            ("truth_quaternion", state["orientation"], "wxyz"),
            ("truth_origin_velocity_m_s", state["linear_velocity"], "xyz"),
            ("truth_origin_acceleration_m_s2", state["origin_acceleration"], "xyz"),
            ("truth_com_position_m", state["com_position"], "xyz"),
            ("truth_com_velocity_m_s", state["com_velocity"], "xyz"),
            ("truth_com_acceleration_m_s2", state["com_acceleration"], "xyz"),
            ("truth_angular_velocity_world_rad_s", state["angular_velocity"], "xyz"),
            ("truth_angular_velocity_body_rad_s", state["body_angular_velocity"], "xyz"),
            ("reference_position_m", sample.position, "xyz"),
            ("reference_velocity_m_s", sample.velocity, "xyz"),
            ("reference_acceleration_m_s2", sample.acceleration, "xyz"),
            ("wind_mean_world_m_s", sim.wind.mean_wind, "xyz"),
            ("wind_shared_gust_m_s", sim.wind.shared_gust, "xyz"),
            ("wind_area_mean_world_m_s", sim.wind.area_weights @ last["wind"], "xyz"),
            ("drag_force_world_N", last["force"], "xyz"),
            ("drag_torque_world_about_com_Nm", last["torque"], "xyz"),
        ):
            columns(row, prefix, values, axes)
        for prefix, values in read_imu(sim).items():
            columns(row, "sensor_"+prefix, values)
        pid = core.pid.pid
        columns(row, "pid_xy_integral_m_s2", pid.xy_integral, "xy")
        columns(row, "pid_attitude_integral_Nm", pid.attitude_integral)
        row["pid_height_integral_N"] = float(pid.height_integral)
        for name, value in (pid.limits or {}).items():
            if np.ndim(value) == 0:
                row["pid_limit_"+name] = float(value)
        delivered = sim.allocation_matrix @ last["controls"]
        row["delivered_thrust_N"] = float(delivered[0])
        columns(row, "delivered_torque_body_Nm", delivered[1:])
        for i in range(4):
            row[f"motor_{i+1}_requested_N"] = float(last["requested"][i])
            row[f"motor_{i+1}_command_N"] = float(last["controls"][i])
            row[f"motor_{i+1}_actuator_force_N"] = float(sim.data.actuator_force[sim.rotor_ids[i]])
            row[f"motor_{i+1}_saturated"] = int(abs(last["requested"][i]-last["controls"][i]) > 1e-10)
            row[f"motor_{i+1}_at_limit"] = int(last["controls"][i] <= 1e-9 or last["controls"][i] >= sim.control_range[i, 1]-1e-9)
            row[f"action_{i}"] = float(core.action[i])
            row[f"pid_command_{i}"] = float(last["command"][i]-core.correction[i])
            row[f"residual_{i}"] = float(core.correction[i])
        for i, name in enumerate(sim.wind.point_names):
            columns(row, f"wind_{name}_world_m_s", last["wind"][i])
            columns(row, f"drag_{name}_world_N", last["point_forces"][i])
        if env.navigation:
            for name, value in env.navigation.snapshot.items():
                row["navigation_"+name] = int(value) if isinstance(value, (bool, np.bool_)) else value
            row["navigation_contact_pairs"] = len(sim.contacts())
            if env.navigation.reference_mode == "isaac_waypoints":
                row["navigation_waypoint_index"] = env.navigation.reference.follower.index
        if self.writer is None:
            self.writer = csv.DictWriter(self.file, fieldnames=list(row))
            self.writer.writeheader()
        self.writer.writerow(row)

    def close(self):
        self.file.close()
