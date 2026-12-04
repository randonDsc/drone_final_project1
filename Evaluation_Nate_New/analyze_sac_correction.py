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
# The model's algorithm in figure text: "SAC" or "TD-MPC2".
ALGORITHM = {"tdmpc": "TD-MPC2", "ppo": "PPO"}.get(settings.EVAL["algorithm"], "SAC")


ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
FIGURES = ROOT / "figures"

SEEDS = range(300000, 300010)

WINDS = settings.wind_labels()

MODES = {
    "pid_only": ("PID-only", "tab:blue"),
    RL: (LABEL, "tab:orange"),
}

CORRECTIONS = {
    "correction_thrust": ("Thrust", "N"),
    "correction_roll": ("Roll Torque", "N m"),
    "correction_pitch": ("Pitch Torque", "N m"),
    "correction_yaw": ("Yaw Torque", "N m"),
}

INTEGRALS = {
    "pid_xy_integral_norm": (
        "Horizontal Integral Norm", "m/s^2"
    ),
    "pid_integral_against_wind": (
        "Against-wind Integral", "m/s^2"
    ),
    "pid_height_integral": (
        "Height Integral", "N"
    ),
}


def load_flights():

    frames = []

    for wind in WINDS:
        for mode in MODES:
            for seed in SEEDS:

                folder = (
                    DATA
                    / f"{NAME}_{wind}"
                    / "06_sac_correction"
                    / "crosswind"
                    / "timeseries_10seeds_v1"
                )

                filename = (
                    f"{NAME}_{wind}_"
                    f"crosswind_straight_{mode}_seed{seed}.csv"
                )

                df = pd.read_csv(folder / filename)
                df["wind"] = wind

                frames.append(df)

    return pd.concat(frames, ignore_index=True)


def calculate_metrics(data):

    rows = []

    for (wind, mode, seed), df in data.groupby(
        ["wind", "controller", "seed"]
    ):

        row = {
            "wind": wind,
            "controller": mode,
            "seed": seed,
            "wind_speed": df["wind_speed"].iloc[0],
            "duration": df["time"].max(),
            "position_rmse": np.sqrt(
                np.mean(df["position_error"] ** 2)
            ),
            "mean_action_norm": df["residual_norm"].mean(),
            "mean_xy_integral": df["pid_xy_integral_norm"].mean(),
            "mean_against_wind": df["pid_integral_against_wind"].mean(),
            "mean_abs_height_integral": df["pid_height_integral"].abs().mean(),
        }

        for col in CORRECTIONS:

            row[f"mean_abs_{col}"] = df[col].abs().mean()

        for axis in ["roll", "pitch", "yaw"]:

            a = df[f"correction_{axis}"]
            b = df[f"pid_attitude_integral_{axis}"]

            row[f"correlation_{axis}"] = (
                a.corr(b)
                if a.std() > 0 and b.std() > 0
                else np.nan
            )

        rows.append(row)

    return pd.DataFrame(rows)


def save_csv(df, filename):

    folder = (
        DATA
        / f"{NAME}_comparison"
        / "06_sac_correction"
        / "analysis_v1"
    )

    folder.mkdir(parents=True, exist_ok=True)

    path = folder / filename

    df.to_csv(path, index=False, mode="x")

    print(f"Saved: {path}")


def save_figure(fig, wind, filename):

    folder = (
        FIGURES
        / f"{NAME}_{wind}"
        / "06_sac_correction"
    )

    folder.mkdir(parents=True, exist_ok=True)

    path = folder / filename

    if path.exists():
        plt.close(fig)
        raise FileExistsError(path)

    fig.tight_layout()
    fig.savefig(path, dpi=300)
    plt.close(fig)

    print(f"Saved: {path}")


def plot_corrections(data, wind):

    df = data[
        (data["wind"] == wind)
        & (data["controller"] == RL)
        & (data["seed"] == 300000)
    ]

    fig, axes = plt.subplots(4, 1, figsize=(12, 13))

    for ax, (col, (label, unit)) in zip(
        axes, CORRECTIONS.items()
    ):

        ax.plot(df["time"], df[col], color="tab:orange")
        ax.axhline(0, color="gray", linestyle="--")
        ax.set_ylabel(unit)
        ax.set_title(label)
        ax.grid(alpha=0.3)

    axes[-1].set_xlabel("Time (s)")

    fig.suptitle(
        f"{ALGORITHM} Correction Components - Seed 300000\n"
        f"{TITLE} - Crosswind - {WINDS[wind]}"
    )

    save_figure(
        fig, wind,
        f"20_sac_correction_components_{wind}.png"
    )


def plot_integrals(data, wind):

    df = data[
        (data["wind"] == wind)
        & (data["seed"] == 300000)
    ]

    fig, axes = plt.subplots(3, 1, figsize=(12, 11))

    for ax, (col, (label, unit)) in zip(
        axes, INTEGRALS.items()
    ):

        for mode, (name, color) in MODES.items():

            sub = df[df["controller"] == mode]

            ax.plot(
                sub["time"],
                sub[col],
                label=name,
                color=color
            )

        ax.set_title(label)
        ax.set_ylabel(unit)
        ax.grid(alpha=0.3)
        ax.legend()

    axes[-1].set_xlabel("Time (s)")

    fig.suptitle(
        f"PID Integral Comparison - Seed 300000\n"
        f"{TITLE} - Crosswind - {WINDS[wind]}"
    )

    save_figure(
        fig, wind,
        f"21_pid_integral_timeseries_{wind}.png"
    )


def plot_seed_integrals(metrics, wind):

    df = metrics[metrics["wind"] == wind]

    items = [
        ("mean_xy_integral", "Horizontal Integral", "m/s^2"),
        ("mean_against_wind", "Against-wind Integral", "m/s^2"),
        ("mean_abs_height_integral", "Absolute Height Integral", "N"),
    ]

    fig, axes = plt.subplots(3, 1, figsize=(12, 12))

    x = np.arange(10)
    width = 0.35

    for ax, (col, title, unit) in zip(axes, items):

        for i, (mode, (label, color)) in enumerate(
            MODES.items()
        ):

            sub = df[
                df["controller"] == mode
            ].sort_values("seed")

            ax.bar(
                x + (i - 0.5) * width,
                sub[col],
                width,
                color=color,
                label=label
            )

        ax.set_title(title)
        ax.set_ylabel(unit)
        ax.set_xticks(x)
        ax.set_xticklabels(list(SEEDS), rotation=45)
        ax.grid(axis="y", alpha=0.3)
        ax.legend()

    fig.suptitle(
        f"Paired PID Integral Comparison - 10 Seeds\n"
        f"{TITLE} - Crosswind - {WINDS[wind]}"
    )

    save_figure(
        fig, wind,
        f"22_paired_pid_integral_{wind}.png"
    )


def plot_torque_relationship(data, wind):

    df = data[
        (data["wind"] == wind)
        & (data["controller"] == RL)
        & (data["seed"] == 300000)
    ]

    fig, axes = plt.subplots(3, 1, figsize=(12, 11))

    for ax, axis in zip(axes, ["roll", "pitch", "yaw"]):

        ax.plot(
            df["time"],
            df[f"correction_{axis}"],
            label=f"{ALGORITHM} Correction",
            color="tab:orange"
        )

        ax.plot(
            df["time"],
            df[f"pid_attitude_integral_{axis}"],
            label="PID Attitude Integral",
            color="tab:blue"
        )

        ax.axhline(0, color="gray", linestyle="--")
        ax.set_title(axis.capitalize())
        ax.set_ylabel("Torque (N m)")
        ax.grid(alpha=0.3)
        ax.legend()

    axes[-1].set_xlabel("Time (s)")

    fig.suptitle(
        f"{ALGORITHM} Torque and PID Attitude Integral\n"
        f"Seed 300000 - Crosswind - {WINDS[wind]}"
    )

    save_figure(
        fig, wind,
        f"23_sac_pid_torque_relationship_{wind}.png"
    )


def plot_action_vs_wind(metrics):

    df = metrics[metrics["controller"] == RL]

    fig, ax = plt.subplots(figsize=(10, 6))

    for wind, color in [
        ("old_wind", "tab:blue"),
        ("new_wind", "tab:orange")
    ]:

        sub = df[df["wind"] == wind]

        ax.scatter(
            sub["wind_speed"],
            sub["mean_action_norm"],
            color=color,
            s=65,
            label=WINDS[wind]
        )

    ax.set_xlabel("Mean Wind Speed (m/s)")
    ax.set_ylabel(f"Mean {ALGORITHM} Action Norm")
    ax.set_title(
        f"{ALGORITHM} Action Magnitude vs Wind Speed\n"
        f"{TITLE} - Crosswind"
    )

    ax.grid(alpha=0.3)
    ax.legend()

    save_figure(
        fig, "comparison",
        "24_sac_action_vs_wind_speed.png"
    )


def main():

    data = load_flights()
    metrics = calculate_metrics(data)

    assert len(metrics) == 40

    summary = (
        metrics.groupby(["wind", "controller"])
        .mean(numeric_only=True)
        .drop(columns="seed")
        .reset_index()
    )

    correlations = metrics[
        metrics["controller"] == RL
    ][[
        "wind",
        "seed",
        "correlation_roll",
        "correlation_pitch",
        "correlation_yaw"
    ]]

    save_csv(metrics, "sac_correction_seed_metrics.csv")
    save_csv(summary, "sac_correction_summary.csv")
    save_csv(correlations, "sac_pid_torque_correlations.csv")

    for wind in WINDS:

        plot_corrections(data, wind)
        plot_integrals(data, wind)
        plot_seed_integrals(metrics, wind)
        plot_torque_relationship(data, wind)

    plot_action_vs_wind(metrics)

    print("\n===== SAC CORRECTION SUMMARY =====")

    print(summary[[
        "wind",
        "controller",
        "position_rmse",
        "mean_action_norm",
        "mean_xy_integral",
        "mean_against_wind",
        "mean_abs_height_integral"
    ]].to_string(index=False))

    print("\n===== SAC-PID TORQUE CORRELATIONS =====")

    print(
        correlations.groupby("wind")
        .mean(numeric_only=True)
        .drop(columns="seed")
        .to_string()
    )


if __name__ == "__main__":
    main()