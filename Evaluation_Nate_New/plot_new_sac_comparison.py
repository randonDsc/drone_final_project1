from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt


BASE_DIR = Path("Evaluation_Nate_New")
DATA_DIR = BASE_DIR / "data"
FIG_DIR = (
    BASE_DIR
    / "figures"
    / "new_sac_flight1_comparison"
    / "01_overall_performance"
)

FIG_DIR.mkdir(parents=True, exist_ok=True)

RUNS = {
    "old_wind": (
    DATA_DIR
    / "new_sac_flight1_old_wind"
    / "01_overall_performance"
    / "official_10seeds_v1"
    ),
    "new_wind": (
        DATA_DIR
        / "new_sac_flight1_new_wind"
        / "01_overall_performance"
        / "official_10seeds_v1"
    ),
}

MODE_LABELS = {
    "pid_only": "PID-only",
    "pid_sac": "PID+SAC",
}


def parse_bool(x):
    if isinstance(x, bool):
        return x
    if pd.isna(x):
        return False
    return str(x).strip().lower() in {"true", "1", "yes"}


def load_flights(wind_name, folder):
    path = folder / "flights.csv"
    if not path.exists():
        raise FileNotFoundError(f"Missing file: {path}")

    df = pd.read_csv(path)

    # normalize expected columns
    needed = ["scenario", "wind_profile", "seed", "controller", "position_rmse", "failed", "completed"]
    missing = [c for c in needed if c not in df.columns]
    if missing:
        raise ValueError(f"{path} is missing columns: {missing}")

    df["wind_name"] = wind_name
    df["controller_label"] = df["controller"].map(MODE_LABELS).fillna(df["controller"])

    df["seed"] = pd.to_numeric(df["seed"], errors="coerce")
    df["position_rmse"] = pd.to_numeric(df["position_rmse"], errors="coerce")
    df["failed"] = df["failed"].apply(parse_bool)
    df["completed"] = df["completed"].apply(parse_bool)

    return df


def load_all():
    frames = []
    for wind_name, folder in RUNS.items():
        frames.append(load_flights(wind_name, folder))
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

    winds = ["old_wind", "new_wind"]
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
                (grouped["controller_label"] == "PID+SAC"),
                "position_rmse"
            ].mean()
        )

    save_grouped_bar(
        x_labels=x_labels,
        series_dict={
            "PID-only": pid_only_vals,
            "PID+SAC": pid_sac_vals,
        },
        title="Mean Position RMSE: New SAC under Old vs New Wind",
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

    winds = ["old_wind", "new_wind"]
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

        for i, controller in enumerate(["PID-only", "PID+SAC"]):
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
        ax.set_xticklabels([
            "Old Wind (2-7 m/s)",
            "New Wind (18-22 m/s)"
        ])

        ax.set_ylim(0, 110)
        ax.set_yticks(np.arange(0, 101, 20))
        ax.set_ylabel("Percentage (%)")
        ax.set_title(title + "\nNew SAC Flight1")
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
    if "PID+SAC" in pivot.columns:
        ax.plot(pivot["seed"], pivot["PID+SAC"], marker="o", label="PID+SAC")

    ax.set_title(f"Seed-by-Seed Position RMSE ({wind_name})")
    ax.set_xlabel("Seed")
    ax.set_ylabel("Position RMSE")
    ax.grid(True, alpha=0.3)
    ax.legend()

    plt.tight_layout()
    plt.savefig(FIG_DIR / f"04_seed_rmse_{wind_name}.png", dpi=200)
    plt.close()


def plot_scenario_rmse(df):
    grouped = (
        df.groupby(["wind_name", "scenario", "controller_label"])["position_rmse"]
        .mean()
        .reset_index()
    )

    scenarios = ["hover", "straight", "turns", "altitude", "circle", "figure_eight"]

    for wind_name in ["old_wind", "new_wind"]:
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
                    (sub["controller_label"] == "PID+SAC"),
                    "position_rmse"
                ].mean()
            )

        save_grouped_bar(
            x_labels=scenarios,
            series_dict={
                "PID-only": pid_only_vals,
                "PID+SAC": pid_sac_vals,
            },
            title=f"Scenario RMSE Comparison ({wind_name})",
            ylabel="Position RMSE",
            out_path=FIG_DIR / f"05_scenario_rmse_{wind_name}.png",
        )


def print_quick_summary(df):
    print("\n===== QUICK SUMMARY =====")
    for wind_name in ["old_wind", "new_wind"]:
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

    for wind in ["old_wind", "new_wind"]:
        for mode in ["PID-only", "PID+SAC"]:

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

            wind_label = (
                "Old Wind" if wind == "old_wind"
                else "New Wind"
            )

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
    ax.set_title("Flight Outcomes: New SAC Flight1")
    ax.legend(loc="upper center", ncol=3)
    ax.grid(axis="y", alpha=0.2)

    plt.tight_layout()
    plt.savefig(
        FIG_DIR / "06_flight_outcomes_v2.png",
        dpi=300
    )
    plt.close()

def main():
    df = load_all()
    print_quick_summary(df)

    plot_completion_failure(df)
    plot_flight_outcomes(df)

    print("\nNew figures saved successfully:")
    print(FIG_DIR.resolve())


if __name__ == "__main__":
    main()