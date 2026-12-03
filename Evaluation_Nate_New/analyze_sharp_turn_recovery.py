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

SEEDS = range(300000, 300010)

THRESHOLD = 0.1
HOLD_TIME = 1.0
DT = 0.1

GRID = np.arange(-20, 51) / 10

WINDS = settings.wind_labels()

MODES = {
    "pid_only": ("PID-only", "tab:blue"),
    RL: (LABEL, "tab:orange"),
}


def load_flight(wind, mode, seed):

    folder = (
        DATA_DIR
        / f"{NAME}_{wind}"
        / "04_sharp_turn_recovery"
        / "timeseries_10seeds_v1"
    )

    filename = (
        f"{NAME}_{wind}_"
        f"sharp_turn_{mode}_seed{seed}.csv"
    )

    df = pd.read_csv(folder / filename)
    df = df.sort_values("relative_time")

    t = df["relative_time"].to_numpy()
    error = df["position_error"].to_numpy()

    if not np.isfinite(t).all():
        raise ValueError(f"Invalid time: {filename}")

    if not np.isfinite(error).all():
        raise ValueError(f"Invalid error: {filename}")

    if not np.all(np.diff(t) > 0):
        raise ValueError(f"Invalid time order: {filename}")

    if t.min() > GRID.min() or t.max() < GRID.max():
        raise ValueError(f"Insufficient coverage: {filename}")

    # Align every flight to the same relative-time grid.
    aligned_error = np.interp(GRID, t, error)

    return pd.DataFrame({
        "wind": wind,
        "controller": mode,
        "seed": seed,
        "relative_time": GRID,
        "position_error": aligned_error,
        "turn_time": df["turn_time"].iloc[0],
        "turn_curvature": df["turn_curvature"].iloc[0],
    })


def calculate_metrics(df):

    t = df["relative_time"].to_numpy()
    e = df["position_error"].to_numpy()

    pre = (t >= -2) & (t < 0)
    peak_window = (t >= 0) & (t <= 2)
    post = (t > 0) & (t <= 5)

    peak_indices = np.flatnonzero(peak_window)
    peak_idx = peak_indices[np.argmax(e[peak_window])]

    peak_error = float(e[peak_idx])
    peak_time = float(t[peak_idx])

    recovery_time = np.nan

    if np.all(e[t >= 0] <= THRESHOLD):

        status = "minimal"

    else:

        status = "not_recovered"

        for i in range(peak_idx, len(t)):

            if t[-1] - t[i] < HOLD_TIME - 1e-6:
                break

            if np.all(e[i:] <= THRESHOLD):

                recovery_time = float(t[i] - peak_time)
                status = "recovered"
                break

    return {
        "wind": df["wind"].iloc[0],
        "controller": df["controller"].iloc[0],
        "seed": int(df["seed"].iloc[0]),
        "turn_time": df["turn_time"].iloc[0],
        "turn_curvature": df["turn_curvature"].iloc[0],
        "pre_turn_error": float(e[pre].mean()),
        "peak_turn_error": peak_error,
        "peak_time": peak_time,
        "post_turn_error": float(e[post].mean()),
        "recovery_time": recovery_time,
        "recovery_status": status,
    }


def save_csv(df, path):

    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, mode="x")

    print(f"Saved: {path}")


def save_figure(fig, wind, filename):

    folder = (
        FIG_DIR
        / f"{NAME}_{wind}"
        / "04_sharp_turn_recovery"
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


def format_plot(ax, wind, title):

    ax.axvline(
        0,
        color="black",
        linestyle="--",
        label="Sharpest turn"
    )

    ax.axhline(
        THRESHOLD,
        color="gray",
        linestyle=":",
        label="Recovery threshold (0.1 m)"
    )

    ax.set_title(
        f"{title}\n{TITLE} - {WINDS[wind]}"
    )

    ax.set_xlabel("Time Relative to Turn (s)")
    ax.set_ylabel("Position Error (m)")
    ax.set_ylim(bottom=0)
    ax.grid(alpha=0.3)
    ax.legend()


def plot_single_seed(df, wind):

    fig, ax = plt.subplots(figsize=(11, 6))

    sub = df[df["seed"] == 300000]

    for mode, (label, color) in MODES.items():

        rows = sub[sub["controller"] == mode]

        ax.plot(
            rows["relative_time"],
            rows["position_error"],
            color=color,
            label=label,
            linewidth=2
        )

    format_plot(
        ax, wind,
        "Sharp Turn Position Error - Seed 300000"
    )

    save_figure(
        fig, wind,
        f"13_sharp_turn_seed300000_{wind}.png"
    )


def plot_mean(df, wind):

    fig, ax = plt.subplots(figsize=(11, 6))

    for mode, (label, color) in MODES.items():

        stats = (
            df[df["controller"] == mode]
            .groupby("relative_time")["position_error"]
            .agg(["mean", "std"])
            .reset_index()
        )

        t = stats["relative_time"].to_numpy()
        mean = stats["mean"].to_numpy()
        sd = stats["std"].to_numpy()

        ax.plot(
            t, mean,
            color=color,
            label=label,
            linewidth=2
        )

        ax.fill_between(
            t,
            np.maximum(0, mean - sd),
            mean + sd,
            color=color,
            alpha=0.18
        )

    format_plot(
        ax, wind,
        "Sharp Turn Position Error - Mean +/- SD (10 Seeds)"
    )

    save_figure(
        fig, wind,
        f"14_sharp_turn_mean_sd_{wind}.png"
    )


def plot_peak(metrics, wind):

    fig, ax = plt.subplots(figsize=(11, 6))

    x = np.arange(10)
    width = 0.35

    for i, (mode, (label, color)) in enumerate(MODES.items()):

        sub = metrics[
            metrics["controller"] == mode
        ].sort_values("seed")

        ax.bar(
            x + (i - 0.5) * width,
            sub["peak_turn_error"],
            width,
            color=color,
            label=label
        )

    ax.set_xticks(x)
    ax.set_xticklabels(list(SEEDS), rotation=45)

    ax.set_xlabel("Seed")
    ax.set_ylabel("Peak Position Error (m)")

    ax.set_title(
        f"Peak Turn Error (10 Seeds)\n"
        f"{TITLE} - {WINDS[wind]}"
    )

    ax.grid(axis="y", alpha=0.3)
    ax.legend()

    save_figure(
        fig, wind,
        f"15_sharp_turn_peak_error_{wind}.png"
    )


def main():

    all_metrics = []

    for wind in WINDS:

        flights = []
        metrics = []

        for mode in MODES:
            for seed in SEEDS:

                df = load_flight(wind, mode, seed)

                flights.append(df)
                metrics.append(calculate_metrics(df))

        aligned = pd.concat(flights, ignore_index=True)
        metrics_df = pd.DataFrame(metrics)

        output = (
            DATA_DIR
            / f"{NAME}_{wind}"
            / "04_sharp_turn_recovery"
            / "analysis_v1"
        )

        save_csv(
            aligned,
            output / "aligned_timeseries.csv"
        )

        save_csv(
            metrics_df,
            output / "turn_recovery_metrics.csv"
        )

        plot_single_seed(aligned, wind)
        plot_mean(aligned, wind)
        plot_peak(metrics_df, wind)

        all_metrics.append(metrics_df)

    final = pd.concat(all_metrics, ignore_index=True)

    summary = (
        final.groupby(["wind", "controller"])
        .agg(
            flights=("seed", "count"),
            mean_pre_turn_error=("pre_turn_error", "mean"),
            mean_peak_turn_error=("peak_turn_error", "mean"),
            sd_peak_turn_error=("peak_turn_error", "std"),
            mean_post_turn_error=("post_turn_error", "mean"),
            mean_recovery_time=("recovery_time", "mean"),
            recovered=("recovery_status",
                       lambda x: (x == "recovered").sum()),
            minimal=("recovery_status",
                      lambda x: (x == "minimal").sum()),
            not_recovered=("recovery_status",
                            lambda x: (x == "not_recovered").sum()),
        )
        .reset_index()
    )

    output = (
        DATA_DIR
        / f"{NAME}_comparison"
        / "04_sharp_turn_recovery"
        / "analysis_v1"
    )

    save_csv(
        final,
        output / "all_turn_metrics.csv"
    )

    save_csv(
        summary,
        output / "turn_recovery_summary.csv"
    )

    print("\n===== SHARP TURN RECOVERY SUMMARY =====")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()