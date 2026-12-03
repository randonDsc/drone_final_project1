"""Figures for experiment 01, overall performance.

    python Evaluation_Nate_New/plot_new_sac_comparison.py

Reads the full evaluation of nate_eval_settings.EVAL's model,
data/<name>_comparison/01_overall_performance/full_v1/flights.csv (every wind
profile, every route, the Dijkstra route). Figures 01-06 compare the two
nate_eval_settings.WINDS on the six open-scene routes, as before; figure 07
covers every wind profile.

Results made before the full evaluation existed (flight1's) are two folders,
data/<name>_old_wind/ and data/<name>_new_wind/ .../official_10seeds_v1/; they
are read when there is no full_v1, and figure 07 is then skipped.
"""
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

import nate_eval_settings as settings


# The model and winds of nate_eval_settings.EVAL.
NAME = settings.EVAL["name"]
TITLE = settings.EVAL["title"]
RL = settings.controller_name()
LABEL = settings.controller_label()
WIND_NAMES = settings.wind_names()

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
FIG_DIR = (
    BASE_DIR
    / "figures"
    / f"{NAME}_comparison"
    / "01_overall_performance"
)

FULL_RUN = (
    DATA_DIR
    / f"{NAME}_comparison"
    / "01_overall_performance"
    / "full_v1"
)

# Before full_v1: one folder per wind.
RUNS = {
    wind_name: (
        DATA_DIR
        / f"{NAME}_{wind_name}"
        / "01_overall_performance"
        / "official_10seeds_v1"
    )
    for wind_name in settings.WINDS
}

def wind_fig_dir(wind_name):
    """figures/<name>_<wind>/01_overall_performance/, for figures 04 and 05."""
    folder = BASE_DIR / "figures" / f"{NAME}_{wind_name}" / "01_overall_performance"
    folder.mkdir(parents=True, exist_ok=True)
    return folder


OPEN_SCENARIOS = ["hover", "straight", "turns", "altitude", "circle", "figure_eight"]

MODE_LABELS = {
    "pid_only": "PID-only",
    RL: LABEL,
}


def parse_bool(x):
    if isinstance(x, bool):
        return x
    if pd.isna(x):
        return False
    return str(x).strip().lower() in {"true", "1", "yes"}


def read_flights(path):
    if not path.exists():
        raise FileNotFoundError(f"Missing file: {path}")

    df = pd.read_csv(path)

    # normalize expected columns
    needed = ["scenario", "wind_profile", "seed", "controller", "position_rmse", "failed", "completed"]
    missing = [c for c in needed if c not in df.columns]
    if missing:
        raise ValueError(f"{path} is missing columns: {missing}")

    df["controller_label"] = df["controller"].map(MODE_LABELS).fillna(df["controller"])

    df["seed"] = pd.to_numeric(df["seed"], errors="coerce")
    df["position_rmse"] = pd.to_numeric(df["position_rmse"], errors="coerce")
    df["failed"] = df["failed"].apply(parse_bool)
    df["completed"] = df["completed"].apply(parse_bool)

    return df


def load_full():
    """Every flight of the full evaluation, or None if it was not run."""
    path = FULL_RUN / "flights.csv"

    return read_flights(path) if path.exists() else None


def load_all(full=None):
    """The two WINDS on the open-scene routes, as figures 01-06 use them."""
    if full is not None:
        df = full[
            full["wind_profile"].isin(WIND_NAMES)
            & full["scenario"].isin(OPEN_SCENARIOS)
        ].copy()
        df["wind_name"] = df["wind_profile"].map(WIND_NAMES)
        return df

    frames = []
    for wind_name, folder in RUNS.items():
        df = read_flights(folder / "flights.csv")
        df["wind_name"] = wind_name
        frames.append(df)
    return pd.concat(frames, ignore_index=True)


def save_grouped_bar(x_labels, series_dict, title, ylabel, out_path):
    x = np.arange(len(x_labels))
    width = 0.35

    fig, ax = plt.subplots(figsize=(10, 6))

    items = list(series_dict.items())
    offsets = np.linspace(-width / 2, width / 2, len(items))

    for offset, (name, values) in zip(offsets, items):
        ax.bar(x + offset, values, width / max(len(items), 1), label=name)

    ax.set_xticks(x)
    ax.set_xticklabels(x_labels, rotation=0)
    ax.set_title(title)
    ax.set_ylabel(ylabel)
    ax.legend()
    ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()


def plot_mean_rmse(df):
    grouped = (
        df.groupby(["wind_name", "controller_label"])["position_rmse"]
        .mean()
        .reset_index()
    )

    winds = list(settings.WINDS)
    x_labels = winds

    pid_only_vals = []
    pid_sac_vals = []

    for wind in winds:
        pid_only_vals.append(
            grouped.loc[
                (grouped["wind_name"] == wind) &
                (grouped["controller_label"] == "PID-only"),
                "position_rmse"
            ].mean()
        )
        pid_sac_vals.append(
            grouped.loc[
                (grouped["wind_name"] == wind) &
                (grouped["controller_label"] == LABEL),
                "position_rmse"
            ].mean()
        )

    save_grouped_bar(
        x_labels=x_labels,
        series_dict={
            "PID-only": pid_only_vals,
            LABEL: pid_sac_vals,
        },
        title=f"Mean Position RMSE: {TITLE} under Old vs New Wind",
        ylabel="Position RMSE",
        out_path=FIG_DIR / "01_mean_rmse_comparison.png",
    )


def plot_completion_failure(df):
    summary = (
        df.groupby(["wind_name", "controller_label"])
        .agg(
            completion_rate=("completed", "mean"),
            failure_rate=("failed", "mean"),
        )
    )

    winds = list(settings.WINDS)
    x = np.arange(len(winds))
    width = 0.30

    for metric, filename, title in [
        (
            "completion_rate",
            "02_completion_rate_v2.png",
            "Flight Completion Rate"
        ),
        (
            "failure_rate",
            "03_failure_rate_v2.png",
            "Flight Failure Rate"
        ),
    ]:
        fig, ax = plt.subplots(figsize=(10, 6))

        for i, controller in enumerate(["PID-only", LABEL]):
            values = [
                summary.loc[(wind, controller), metric] * 100
                for wind in winds
            ]

            bars = ax.bar(
                x + (i - 0.5) * width,
                values,
                width,
                label=controller
            )

            ax.bar_label(
                bars,
                labels=[f"{v:.2f}%" for v in values],
                padding=5,
                fontsize=11
            )

        ax.set_xticks(x)
        ax.set_xticklabels([settings.wind_labels()[wind] for wind in winds])

        ax.set_ylim(0, 110)
        ax.set_yticks(np.arange(0, 101, 20))
        ax.set_ylabel("Percentage (%)")
        ax.set_title(f"{title}\n{TITLE}")
        ax.legend()
        ax.grid(axis="y", alpha=0.3)

        plt.tight_layout()
        plt.savefig(FIG_DIR / filename, dpi=300)
        plt.close()

def plot_seed_rmse(df, wind_name):
    sub = df[df["wind_name"] == wind_name].copy()

    pivot = (
        sub.pivot_table(
            index="seed",
            columns="controller_label",
            values="position_rmse",
            aggfunc="mean"
        )
        .reset_index()
        .sort_values("seed")
    )

    fig, ax = plt.subplots(figsize=(10, 6))

    if "PID-only" in pivot.columns:
        ax.plot(pivot["seed"], pivot["PID-only"], marker="o", label="PID-only")
    if LABEL in pivot.columns:
        ax.plot(pivot["seed"], pivot[LABEL], marker="o", label=LABEL)

    ax.set_title(f"Seed-by-Seed Position RMSE ({wind_name})")
    ax.set_xlabel("Seed")
    ax.set_ylabel("Position RMSE")
    ax.grid(True, alpha=0.3)
    ax.legend()

    plt.tight_layout()
    plt.savefig(wind_fig_dir(wind_name) / f"04_seed_rmse_{wind_name}.png", dpi=200)
    plt.close()


def plot_scenario_rmse(df):
    grouped = (
        df.groupby(["wind_name", "scenario", "controller_label"])["position_rmse"]
        .mean()
        .reset_index()
    )

    scenarios = OPEN_SCENARIOS

    for wind_name in settings.WINDS:
        sub = grouped[grouped["wind_name"] == wind_name]

        pid_only_vals = []
        pid_sac_vals = []

        for scenario in scenarios:
            pid_only_vals.append(
                sub.loc[
                    (sub["scenario"] == scenario) &
                    (sub["controller_label"] == "PID-only"),
                    "position_rmse"
                ].mean()
            )
            pid_sac_vals.append(
                sub.loc[
                    (sub["scenario"] == scenario) &
                    (sub["controller_label"] == LABEL),
                    "position_rmse"
                ].mean()
            )

        save_grouped_bar(
            x_labels=scenarios,
            series_dict={
                "PID-only": pid_only_vals,
                LABEL: pid_sac_vals,
            },
            title=f"Scenario RMSE Comparison ({wind_name})",
            ylabel="Position RMSE",
            out_path=wind_fig_dir(wind_name) / f"05_scenario_rmse_{wind_name}.png",
        )


def print_quick_summary(df):
    print("\n===== QUICK SUMMARY =====")
    for wind_name in settings.WINDS:
        sub = df[df["wind_name"] == wind_name]
        print(f"\n{wind_name}")
        print(f"Flights: {len(sub)}")
        print(f"Seeds: {sub['seed'].nunique()}")
        print(f"Failed: {int(sub['failed'].sum())}")
        print(f"Completed: {int(sub['completed'].sum())}")

        grouped = (
            sub.groupby("controller_label")
            .agg(
                mean_rmse=("position_rmse", "mean"),
                failure_rate=("failed", "mean"),
                completion_rate=("completed", "mean"),
            )
            .reset_index()
        )
        print(grouped.to_string(index=False))

def plot_flight_outcomes(df):
    labels = []
    completed = []
    incomplete = []
    failed = []

    for wind in settings.WINDS:
        for mode in ["PID-only", LABEL]:

            sub = df[
                (df["wind_name"] == wind) &
                (df["controller_label"] == mode)
            ]

            n = len(sub)

            if n == 0:
                raise ValueError(f"No data: {wind}, {mode}")

            if (sub["failed"] & sub["completed"]).any():
                raise ValueError("Conflicting flight outcomes")

            c = int(sub["completed"].sum())
            f = int(sub["failed"].sum())
            u = n - c - f

            wind_label = settings.wind_labels()[wind].split(" (")[0]

            labels.append(f"{wind_label}\n{mode}")
            completed.append(c)
            incomplete.append(u)
            failed.append(f)

    x = np.arange(len(labels))

    c = np.array(completed)
    u = np.array(incomplete)
    f = np.array(failed)

    fig, ax = plt.subplots(figsize=(11, 6))

    groups = [
        ax.bar(x, c, label="Completed", color="#2E8B57"),
        ax.bar(x, u, bottom=c,
               label="Incomplete", color="#E5A33D"),
        ax.bar(x, f, bottom=c + u,
               label="Failed", color="#D9534F")
    ]

    for bars in groups:
        ax.bar_label(
            bars,
            labels=[
                str(int(bar.get_height()))
                if bar.get_height() > 0 else ""
                for bar in bars
            ],
            label_type="center",
            fontsize=11,
            fontweight="bold"
        )

    for i in range(len(labels)):
        ax.text(
            i, c[i] + u[i] + f[i] + 1,
            f"Total: {c[i] + u[i] + f[i]}",
            ha="center"
        )

    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Number of Flights")
    ax.set_ylim(0, max(c + u + f) * 1.18)
    ax.set_title(f"Flight Outcomes: {TITLE}")
    ax.legend(loc="upper center", ncol=3)
    ax.grid(axis="y", alpha=0.2)

    plt.tight_layout()
    plt.savefig(
        FIG_DIR / "06_flight_outcomes_v2.png",
        dpi=300
    )
    plt.close()


def plot_all_winds(full):
    """Figure 07: every wind profile, all seven routes (with Dijkstra)."""
    profiles = list(dict.fromkeys(full["wind_profile"]))

    table = (
        full.groupby(["wind_profile", "controller_label"])
        .agg(
            rmse=("position_rmse", "mean"),
            failures=("failed", "sum"),
            flights=("failed", "size"),
        )
    )

    print("\n===== ALL WIND PROFILES (all routes) =====")
    print(table.reindex(profiles, level=0).to_string())

    fig, axes = plt.subplots(2, 1, figsize=(12, 9), sharex=True)
    x = np.arange(len(profiles))
    width = 0.38

    for i, mode in enumerate(["PID-only", LABEL]):
        rows = [table.loc[(p, mode)] for p in profiles]
        offset = (i - 0.5) * width
        axes[0].bar(x + offset, [r["rmse"] for r in rows], width, label=mode)
        axes[1].bar(x + offset, [r["failures"] for r in rows], width, label=mode)

    axes[0].set_ylabel("Mean position RMSE [m]")
    axes[1].set_ylabel("Failed flights")
    axes[0].set_title(f"Every Wind Profile, All Routes: {TITLE}")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(profiles, rotation=20)

    for ax in axes:
        ax.legend()
        ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    plt.savefig(FIG_DIR / "07_all_wind_profiles.png", dpi=300)
    plt.close()

    overall = full.groupby("controller_label").agg(
        flights=("failed", "size"),
        rmse=("position_rmse", "mean"),
        failures=("failed", "sum"),
        completion=("completed", "mean"),
    )
    print("\n===== ALL FLIGHTS =====")
    print(overall.to_string())


def main():
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    full = load_full()
    df = load_all(full)
    print_quick_summary(df)

    plot_mean_rmse(df)
    plot_completion_failure(df)
    for wind_name in settings.WINDS:
        plot_seed_rmse(df, wind_name)
    plot_scenario_rmse(df)
    plot_flight_outcomes(df)

    if full is not None:
        plot_all_winds(full)
    else:
        print(f"\nNo full evaluation in {FULL_RUN}; figure 07 skipped.")

    print("\nNew figures saved successfully:")
    print(FIG_DIR.resolve())


if __name__ == "__main__":
    main()
