from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import nate_eval_settings as settings


# The model and winds of nate_eval_settings.EVAL.
NAME = settings.EVAL["name"]
TITLE = settings.EVAL["title"]
RL = settings.controller_name()
LABEL = settings.controller_label()


ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
FIG_DIR = ROOT / "figures"

SEED = 300000
SEEDS = set(range(300000, 300010))

WINDS = settings.wind_labels()

MODES = {
    "pid_only": ("PID-only", "tab:blue"),
    RL: (LABEL, "tab:orange"),
}


def load_data(wind):
    folder = (
        DATA_DIR
        / f"{NAME}_{wind}"
        / "02_position_error_over_time"
        / "timeseries_10seeds_v1"
    )

    files = sorted(folder.glob("*_hover_*_seed*.csv"))

    if len(files) != 20:
        raise ValueError(f"{wind}: expected 20 CSV files")

    df = pd.concat(
        [pd.read_csv(file) for file in files],
        ignore_index=True
    )

    # Align observations to the 10 Hz decision grid.
    df["tick"] = np.rint(df["time"] * 10).astype(int)

    for mode in MODES:
        sub = df[df["controller"] == mode]

        if set(sub["seed"]) != SEEDS:
            raise ValueError(f"Missing seeds: {wind}, {mode}")

    if df.duplicated(["controller", "seed", "tick"]).any():
        raise ValueError(f"Duplicate time points: {wind}")

    return df


def save_figure(fig, wind, filename):
    folder = (
    FIG_DIR
    / f"{NAME}_{wind}"
    / "02_position_error_over_time"
    )
    folder.mkdir(parents=True, exist_ok=True)

    path = folder / filename

    if path.exists():
        plt.close(fig)
        raise FileExistsError(f"Refusing to overwrite: {path}")

    fig.tight_layout()
    fig.savefig(path, dpi=300)
    plt.close(fig)

    print(f"Saved: {path}")


def format_plot(ax, wind, title):
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Position Error (m)")
    ax.set_title(
        f"{title}\n{TITLE} - {WINDS[wind]}"
    )
    ax.set_ylim(bottom=0)
    ax.grid(alpha=0.3)
    ax.legend()


def plot_single_seed(df, wind):
    fig, ax = plt.subplots(figsize=(11, 6))

    for mode, (label, color) in MODES.items():
        sub = df[
            (df["seed"] == SEED)
            & (df["controller"] == mode)
        ].sort_values("time")

        ax.plot(
            sub["time"],
            sub["position_error"],
            label=label,
            color=color,
            linewidth=1.8
        )

    format_plot(
        ax, wind,
        f"Hover Position Error - Seed {SEED}"
    )

    save_figure(
        fig, wind,
        f"07_position_error_seed{SEED}_{wind}.png"
    )


def plot_mean(df, wind, show_sd=False):
    fig, ax = plt.subplots(figsize=(11, 6))

    # Keep only time points available for all 20 flights.
    coverage = df.groupby("tick").size()
    common_ticks = coverage[coverage == 20].index

    if len(common_ticks) == 0:
        raise ValueError(f"No common time points: {wind}")

    df = df[df["tick"].isin(common_ticks)]

    for mode, (label, color) in MODES.items():
        sub = df[df["controller"] == mode]

        stats = (
            sub.groupby("tick")["position_error"]
            .agg(["mean", "std"])
            .reset_index()
        )

        t = stats["tick"].to_numpy() / 10
        mean = stats["mean"].to_numpy()
        sd = stats["std"].to_numpy()

        ax.plot(
            t, mean,
            label=label,
            color=color,
            linewidth=2
        )

        if show_sd:
            ax.fill_between(
                t,
                np.maximum(0, mean - sd),
                mean + sd,
                color=color,
                alpha=0.18
            )

    if show_sd:
        title = "Hover Position Error - Mean +/- SD (10 Seeds)"
        filename = f"09_position_error_mean_sd_{wind}.png"
    else:
        title = "Mean Hover Position Error (10 Seeds)"
        filename = f"08_position_error_mean_{wind}.png"

    format_plot(ax, wind, title)

    save_figure(fig, wind, filename)


def main():
    for wind in WINDS:
        df = load_data(wind)

        print(f"\nProcessing: {WINDS[wind]}")
        print(f"Total observations: {len(df)}")

        plot_single_seed(df, wind)
        plot_mean(df, wind)
        plot_mean(df, wind, show_sd=True)

    print("\nAll 6 time-series figures saved successfully.")


if __name__ == "__main__":
    main()