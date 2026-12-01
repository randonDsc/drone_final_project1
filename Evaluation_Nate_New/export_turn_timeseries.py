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
        "turn_time",
        "turn_curvature",
        "relative_time",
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