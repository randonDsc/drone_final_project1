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

GUST_START = 2.0
GUST_END = 2.5
THRESHOLD = 0.01
HOLD_TIME = 1.0
RATE = 10

SEEDS = range(300000, 300010)

WINDS = settings.wind_labels()

MODES = {
    "pid_only": ("PID-only", "tab:blue"),
    RL: (LABEL, "tab:orange"),
}


def load_pair(wind, mode, seed):

    folder = (
        DATA_DIR
        / f"{NAME}_{wind}"
        / "03_gust_recovery"
    )

    prefix = f"{NAME}_{wind}"

    gust_file = (
        folder / "gust_10seeds_v1"
        / f"{prefix}_gust_hover_{mode}_seed{seed}.csv"
    )

    control_file = (
        folder / "no_gust_10seeds_v1"
        / f"{prefix}_no_gust_hover_{mode}_seed{seed}.csv"
    )

    gust = pd.read_csv(gust_file)
    control = pd.read_csv(control_file)

    for df in [gust, control]:
        df["tick"] = np.rint(df["time"] * RATE).astype(int)

        if df["tick"].duplicated().any():
            raise ValueError("Duplicate time points")

    paired = gust[["tick", "position_error"]].merge(
        control[["tick", "position_error"]],
        on="tick",
        suffixes=("_gust", "_control"),
        validate="one_to_one"
    ).sort_values("tick").reset_index(drop=True)

    if paired.empty:
        raise ValueError("No matched time points")

    if not np.all(np.diff(paired["tick"]) == 1):
        raise ValueError("Missing time points")

    paired["time"] = paired["tick"] / RATE

    paired["additional_error"] = (
        paired["position_error_gust"]
        - paired["position_error_control"]
    ).abs()

    paired["wind"] = wind
    paired["controller"] = mode
    paired["seed"] = seed

    return paired


def calculate_recovery(df):

    event = df[df["time"] > GUST_START]

    if event.empty:
        raise ValueError("No observations after gust onset")

    peak_idx = event["additional_error"].idxmax()

    peak_error = float(df.loc[peak_idx, "additional_error"])
    peak_time = float(df.loc[peak_idx, "time"])

    search_start = max(GUST_END, peak_time)

    post = df[df["time"] >= search_start]

    end_time = float(df["time"].iloc[-1])

    recovery_time = np.nan
    recovery_from_gust_end = np.nan

    if end_time - search_start < HOLD_TIME - 1e-6:

        status = "insufficient"

    elif peak_error <= THRESHOLD:

        status = "minimal"

    else:

        status = "not_recovered"

        for idx in post.index:

            t = float(df.loc[idx, "time"])

            if end_time - t < HOLD_TIME - 1e-6:
                break

            remaining = df.loc[idx:, "additional_error"]

            if (remaining <= THRESHOLD).all():

                recovery_time = t - peak_time
                recovery_from_gust_end = t - GUST_END
                status = "recovered"
                break

    pre = df[df["time"] <= GUST_START]

    return {
        "wind": df["wind"].iloc[0],
        "controller": df["controller"].iloc[0],
        "seed": int(df["seed"].iloc[0]),
        "peak_additional_error": peak_error,
        "peak_time": peak_time,
        "time_to_peak": peak_time - GUST_START,
        "recovery_time": recovery_time,
        "recovery_from_gust_end": recovery_from_gust_end,
        "recovery_status": status,
        "observation_end": end_time,
        "pre_gust_max_difference": (
            float(pre["additional_error"].max())
        ),
    }


def save_csv(df, path):

    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, mode="x")

    print(f"Saved: {path}")


def save_figure(fig, wind, filename):

    folder = (
        FIG_DIR
        / f"{NAME}_{wind}"
        / "03_gust_recovery"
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

    ax.set_title(
        f"{title}\n{TITLE} - {WINDS[wind]}"
    )

    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Position Error (m)")

    ax.axvspan(
        GUST_START,
        GUST_END,
        color="gray",
        alpha=0.2,
        label="Gust interval"
    )

    ax.set_ylim(bottom=0)
    ax.grid(alpha=0.3)
    ax.legend()


def plot_single_seed(df, wind):

    fig, ax = plt.subplots(figsize=(11, 6))

    sub = df[df["seed"] == 300000]

    for mode, (label, color) in MODES.items():

        rows = sub[
            sub["controller"] == mode
        ].sort_values("time")

        ax.plot(
            rows["time"],
            rows["position_error_gust"],
            color=color,
            label=f"{label} - Gust"
        )

        ax.plot(
            rows["time"],
            rows["position_error_control"],
            color=color,
            linestyle="--",
            label=f"{label} - No Gust"
        )

    format_plot(
        ax, wind,
        "Gust vs No Gust - Seed 300000"
    )

    save_figure(
        fig, wind,
        f"10_gust_vs_control_seed300000_{wind}.png"
    )


def plot_mean_additional_error(df, wind):

    fig, ax = plt.subplots(figsize=(11, 6))

    # Use time points shared by all 20 paired flights.
    counts = df.groupby("tick").size()
    common = counts[counts == 20].index

    if len(common) == 0:
        raise ValueError("No common time points")

    sub = df[df["tick"].isin(common)]

    for mode, (label, color) in MODES.items():

        stats = (
            sub[sub["controller"] == mode]
            .groupby("tick")["additional_error"]
            .agg(["mean", "std"])
            .reset_index()
        )

        t = stats["tick"].to_numpy() / RATE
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

    ax.axhline(
        THRESHOLD,
        color="black",
        linestyle=":",
        label="Recovery threshold (0.01 m)"
    )

    format_plot(
        ax, wind,
        "Additional Position Error - Mean +/- SD"
    )

    ax.set_ylabel("Absolute Additional Error (m)")

    save_figure(
        fig, wind,
        f"11_gust_additional_error_mean_sd_{wind}.png"
    )


def plot_peak_errors(metrics, wind):

    fig, ax = plt.subplots(figsize=(11, 6))

    x = np.arange(10)
    width = 0.35

    for i, (mode, (label, color)) in enumerate(MODES.items()):

        sub = metrics[
            metrics["controller"] == mode
        ].sort_values("seed")

        ax.bar(
            x + (i - 0.5) * width,
            sub["peak_additional_error"],
            width,
            color=color,
            label=label
        )

    ax.set_xticks(x)
    ax.set_xticklabels(list(SEEDS), rotation=45)

    ax.set_xlabel("Seed")
    ax.set_ylabel("Peak Additional Error (m)")

    ax.set_title(
        f"Peak Gust-Induced Error (10 Seeds)\n"
        f"{TITLE} - {WINDS[wind]}"
    )

    ax.grid(axis="y", alpha=0.3)
    ax.legend()

    save_figure(
        fig, wind,
        f"12_gust_peak_error_{wind}.png"
    )


def main():

    all_metrics = []

    for wind in WINDS:

        pairs = []
        metrics = []

        for mode in MODES:
            for seed in SEEDS:

                paired = load_pair(wind, mode, seed)

                pairs.append(paired)
                metrics.append(calculate_recovery(paired))

        paired_df = pd.concat(pairs, ignore_index=True)
        metrics_df = pd.DataFrame(metrics)

        output = (
            DATA_DIR
            / f"{NAME}_{wind}"
            / "03_gust_recovery"
            / "analysis_v1"
        )

        save_csv(
            paired_df,
            output / "paired_timeseries.csv"
        )

        save_csv(
            metrics_df,
            output / "recovery_metrics.csv"
        )

        plot_single_seed(paired_df, wind)
        plot_mean_additional_error(paired_df, wind)
        plot_peak_errors(metrics_df, wind)

        all_metrics.append(metrics_df)

    final = pd.concat(all_metrics, ignore_index=True)

    summary = (
        final.groupby(["wind", "controller"])
        .agg(
            flights=("seed", "count"),
            mean_peak_error=("peak_additional_error", "mean"),
            sd_peak_error=("peak_additional_error", "std"),
            mean_recovery_time=("recovery_time", "mean"),
            recovered=("recovery_status",
                       lambda x: (x == "recovered").sum()),
            minimal=("recovery_status",
                     lambda x: (x == "minimal").sum()),
            not_recovered=("recovery_status",
                           lambda x: (x == "not_recovered").sum()),
            insufficient=("recovery_status",
                          lambda x: (x == "insufficient").sum()),
            max_pre_gust_difference=("pre_gust_max_difference", "max"),
        )
        .reset_index()
    )

    output = (
        DATA_DIR
        / f"{NAME}_comparison"
        / "03_gust_recovery"
        / "analysis_v1"
    )

    save_csv(final, output / "all_recovery_metrics.csv")
    save_csv(summary, output / "recovery_summary.csv")

    print("\n===== GUST RECOVERY SUMMARY =====")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()