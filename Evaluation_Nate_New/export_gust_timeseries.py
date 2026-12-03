
import csv
from pathlib import Path


def save_gust_timeseries(rows, output_path):
    """Save gust recovery experiment time-series data."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    columns = [
        "scenario",
        "wind_profile",
        "seed",
        "controller",
        "time",
        "position_error",
        "residual_norm",
        "gust_active",
        "gust_added_x",
        "mean_wind_x",
    ]

    with output_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=columns,
            extrasaction="ignore"
        )
        writer.writeheader()
        writer.writerows(rows)

    print(f"Saved gust time-series data to: {output_path}")
