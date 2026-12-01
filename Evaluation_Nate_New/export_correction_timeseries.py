import csv
from pathlib import Path


def save_timeseries(rows, output_path):

    output_path = Path(output_path)
    output_path.parent.mkdir(
        parents=True, exist_ok=True
    )

    columns = [
        "scenario",
        "wind_profile",
        "seed",
        "controller",
        "time",
        "position_error",
        "residual_norm",
        "correction_thrust",
        "correction_roll",
        "correction_pitch",
        "correction_yaw",
        "pid_xy_integral_x",
        "pid_xy_integral_y",
        "pid_xy_integral_norm",
        "pid_height_integral",
        "pid_attitude_integral_roll",
        "pid_attitude_integral_pitch",
        "pid_attitude_integral_yaw",
        "wind_direction",
        "wind_speed",
        "mean_wind_x",
        "mean_wind_y",
        "mean_wind_z",
        "flight_direction_x",
        "flight_direction_y",
        "relative_wind_angle",
        "pid_integral_against_wind",
    ]

    with output_path.open(
        "x", newline="", encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=columns
        )

        writer.writeheader()
        writer.writerows(rows)

    print(f"Saved: {output_path}")