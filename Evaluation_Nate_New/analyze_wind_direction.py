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
DATA = ROOT / "data"
FIGURES = ROOT / "figures"

DIRECTIONS = ["headwind", "tailwind", "crosswind"]

WINDS = settings.wind_labels()

PROFILES = settings.wind_names()

MODES = {
    "pid_only": ("PID-only", "tab:blue"),
    RL: (LABEL, "tab:orange"),
}

SEEDS = range(300000, 300010)

COMPARISON = (
    DATA
    / f"{NAME}_comparison"
    / "05_wind_direction"
)


def load_summary():

    frames = []

    for direction in DIRECTIONS:

        path = (
            COMPARISON
            / direction
            / "summary_v1"
            / "summary.csv"
        )

        df = pd.read_csv(path)
        df["direction"] = direction
        df["wind"] = df["wind_profile"].map(PROFILES)

        frames.append(df)

    return pd.concat(frames, ignore_index=True)


def load_seed_metrics():

    rows = []

    for wind in WINDS:
        for direction in DIRECTIONS:
            for mode in MODES:
                for seed in SEEDS:

                    path = (
                        DATA
                        / f"{NAME}_{wind}"
                        / "05_wind_direction"
                        / direction
                        / "timeseries_10seeds_v1"
                        / (
                            f"{NAME}_{wind}_"
                            f"{direction}_straight_"
                            f"{mode}_seed{seed}.csv"
                        )
                    )

                    df = pd.read_csv(path)

                    error = df["position_error"].to_numpy()

                    rows.append({
                        "wind": wind,
                        "direction": direction,
                        "controller": mode,
                        "seed": seed,
                        "wind_speed": df["wind_speed"].iloc[0],
                        "position_rmse": np.sqrt(
                            np.mean(error ** 2)
                        ),
                        "mean_position_error": error.mean(),
                        "max_position_error": error.max(),
                        "duration": df["time"].max(),
                        "samples": len(df),
                    })

    return pd.DataFrame(rows)


def save_csv(df, filename):

    folder = COMPARISON / "analysis_v1"
    folder.mkdir(parents=True, exist_ok=True)

    path = folder / filename

    df.to_csv(path, index=False, mode="x")

    print(f"Saved: {path}")


def save_figure(fig, wind, filename):

    folder = (
        FIGURES
        / f"{NAME}_{wind}"
        / "05_wind_direction"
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


def draw_bars(ax, df, metric, ylabel, percent=False):

    x = np.arange(len(DIRECTIONS))
    width = 0.35

    for i, (mode, (label, color)) in enumerate(MODES.items()):

        sub = (
            df[df["controller"] == mode]
            .set_index("direction")
            .reindex(DIRECTIONS)
        )

        values = sub[metric].to_numpy()

        if percent:
            values = values * 100

        bars = ax.bar(
            x + (i - 0.5) * width,
            values,
            width,
            label=label,
            color=color,
        )

        labels = [
            f"{v:.0f}%" if percent else f"{v:.3f}"
            for v in values
        ]

        ax.bar_label(bars, labels=labels, padding=3)

    ax.set_xticks(x)
    ax.set_xticklabels([d.capitalize() for d in DIRECTIONS])
    ax.set_ylabel(ylabel)
    ax.set_xlabel("Wind Direction")
    ax.grid(axis="y", alpha=0.3)
    ax.legend()
    ax.margins(y=0.18)


def plot_summary(df, wind):

    for number, metric, title, ylabel in [
        ("16", "position_rmse", "Position RMSE", "RMSE (m)"),
        ("17", "max_deviation", "Maximum Deviation", "Deviation (m)"),
    ]:

        fig, ax = plt.subplots(figsize=(10, 6))

        draw_bars(ax, df, metric, ylabel)

        ax.set_title(
            f"{title} by Wind Direction\n"
            f"{TITLE} - {WINDS[wind]}"
        )

        save_figure(
            fig, wind,
            f"{number}_{metric}_{wind}.png"
        )


def plot_outcomes(df, wind):

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    draw_bars(
        axes[0], df,
        "completion_rate",
        "Completion Rate (%)",
        percent=True
    )

    draw_bars(
        axes[1], df,
        "failure_rate",
        "Failure Rate (%)",
        percent=True
    )

    axes[0].set_title("Completion Rate")
    axes[1].set_title("Failure Rate")

    for ax in axes:
        ax.set_ylim(0, 120)

    fig.suptitle(
        f"Flight Outcomes - {TITLE}\n"
        f"{WINDS[wind]}"
    )

    save_figure(
        fig, wind,
        f"18_flight_outcomes_{wind}.png"
    )


def plot_seeds(df, wind):

    fig, axes = plt.subplots(
        3, 1, figsize=(12, 13)
    )

    x = np.arange(10)
    width = 0.35

    for ax, direction in zip(axes, DIRECTIONS):

        for i, (mode, (label, color)) in enumerate(MODES.items()):

            sub = df[
                (df["direction"] == direction)
                & (df["controller"] == mode)
            ].sort_values("seed")

            ax.bar(
                x + (i - 0.5) * width,
                sub["position_rmse"],
                width,
                color=color,
                label=label
            )

        ax.set_title(direction.capitalize())
        ax.set_xticks(x)
        ax.set_xticklabels(list(SEEDS), rotation=45)
        ax.set_ylabel("RMSE (m)")
        ax.grid(axis="y", alpha=0.3)
        ax.legend()

    fig.suptitle(
        f"Paired Seed RMSE Comparison\n"
        f"{TITLE} - {WINDS[wind]}"
    )

    save_figure(
        fig, wind,
        f"19_paired_seed_rmse_{wind}.png"
    )


def main():

    summary = load_summary()
    metrics = load_seed_metrics()

    assert len(summary) == 12
    assert len(metrics) == 120

    paired = metrics.pivot(
        index=["wind", "direction", "seed"],
        columns="controller",
        values="position_rmse"
    ).reset_index()

    paired["rmse_reduction_percent"] = (
        (paired["pid_only"] - paired[RL])
        / paired["pid_only"] * 100
    )

    comparison = summary.pivot(
        index=["wind", "direction"],
        columns="controller",
        values="position_rmse"
    ).reset_index()

    comparison["rmse_reduction_percent"] = (
        (comparison["pid_only"] - comparison[RL])
        / comparison["pid_only"] * 100
    )

    save_csv(summary, "wind_direction_summary.csv")
    save_csv(metrics, "wind_direction_seed_metrics.csv")
    save_csv(paired, "wind_direction_paired_metrics.csv")
    save_csv(comparison, "wind_direction_comparison.csv")

    for wind in WINDS:

        sub_summary = summary[summary["wind"] == wind]
        sub_metrics = metrics[metrics["wind"] == wind]

        plot_summary(sub_summary, wind)
        plot_outcomes(sub_summary, wind)
        plot_seeds(sub_metrics, wind)

    print("\n===== WIND DIRECTION COMPARISON =====")
    print(comparison.to_string(index=False))

    print("\n===== SEED WIN COUNTS =====")

    paired["sac_better"] = (
        paired[RL] < paired["pid_only"]
    )

    print(
        paired.groupby(
            ["wind", "direction"]
        )["sac_better"].sum().to_string()
    )


if __name__ == "__main__":
    main()