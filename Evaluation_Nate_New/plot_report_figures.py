"""The report's figures, with PID only and several models in the same figure.

    python Evaluation_Nate_New\\plot_report_figures.py

The models, their legend labels and colors are nate_eval_settings.REPORT. The
figures are the report draft's figures 1-11 (experiments 01-06), drawn again
from the data those experiments saved, plus two statistics figures from
experiment 07. Every model needs experiments 01-07 done; Isaac Sim is not
needed.

PID only comes from the first model. Its PID-only flights are the same as every
other model's (same routes, winds and seeds), and the script checks that
before plotting.

Figures go to figures/report/, which is never overwritten: delete it to redo.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

import nate_eval_settings as settings  # noqa: E402

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
OUT = ROOT / "figures" / "report"

sys.path.insert(0, str(ROOT.parent / "drone_code"))

import path_sac_config  # noqa: E402

REPORT = settings.REPORT
NAMES = list(REPORT["models"])
RUNS = {name: settings.MODELS[name] for name in NAMES}
CONTROLLER = {name: settings.controller_name(RUNS[name]) for name in NAMES}

# Every line in the figures: (key, label, color); key "pid" or a model name.
LINES = [("pid", REPORT["pid_label"], REPORT["colors"][0])] + [
    (name, REPORT["models"][name], color)
    for name, color in zip(NAMES, REPORT["colors"][1:])
]
SHORT = {key: label.replace("PID + ", "") for key, label, _ in LINES}

WINDS = settings.wind_labels()                       # old_wind -> label
PROFILE = {suffix: profile for suffix, (profile, _) in settings.WINDS.items()}
OPEN_ROUTES = list(path_sac_config.EVAL_SCENARIOS)
SEEDS = list(path_sac_config.EVAL_SEEDS)
DIRECTIONS = ["headwind", "tailwind", "crosswind"]

GUST_START, GUST_END, GUST_THRESHOLD = 2.0, 2.5, 0.01
TURN_THRESHOLD = 0.1
TURN_GRID = np.arange(-20, 51) / 10
RATE = 10


# ------------------------------------------------------------------ data

def mode(key):
    """The controller name in a model's files for one line."""
    return "pid_only" if key == "pid" else CONTROLLER[key]


def owner(key):
    """Whose files a line's data come from: PID only is the first model's."""
    return NAMES[0] if key == "pid" else key


def check_same_pid(frames, keys, columns, what):
    """The PID-only rows of every model must be the same flights."""
    first = frames[0].set_index(keys).sort_index()

    for name, frame in zip(NAMES[1:], frames[1:]):
        other = frame.set_index(keys).sort_index()

        if not first.index.equals(other.index) or not np.allclose(
                first[columns].to_numpy(float), other[columns].to_numpy(float),
                rtol=0, atol=1e-9, equal_nan=True):
            raise SystemExit(f"{what}: {name}'s PID-only flights differ from {NAMES[0]}'s.")


def table(relpath, keys, columns):
    """One analysis table for every line, with a "line" column."""
    frames, pid = [], []

    for name in NAMES:
        df = pd.read_csv(DATA / f"{name}_comparison" / relpath)
        pid.append(df[df["controller"] == "pid_only"])
        frames.append(df[df["controller"] == CONTROLLER[name]].assign(line=name))

    check_same_pid(pid, keys, columns, relpath)
    return pd.concat([pid[0].assign(line="pid")] + frames, ignore_index=True)


def overall_flights():
    """Experiment 01's open-scene flights in the two winds of 02-06."""
    frames, pid = [], []

    for name in NAMES:
        path = DATA / f"{name}_comparison" / "01_overall_performance" / "full_v1" / "results.json"
        df = pd.DataFrame(json.loads(path.read_text(encoding="utf-8"))["flights"])
        df = df[df["scenario"].isin(OPEN_ROUTES) & df["wind_profile"].isin(PROFILE.values())]
        df["wind"] = df["wind_profile"].map({p: s for s, p in PROFILE.items()})
        pid.append(df[df["controller"] == "pid_only"])
        frames.append(df[df["controller"] == CONTROLLER[name]].assign(line=name))

    check_same_pid(pid, ["scenario", "wind_profile", "seed"], ["position_rmse"], "experiment 01")
    return pd.concat([pid[0].assign(line="pid")] + frames, ignore_index=True)


def seed_file(key, wind, folder, pattern, seed):
    name = owner(key)
    return (DATA / f"{name}_{wind}" / folder
            / pattern.format(prefix=f"{name}_{wind}", mode=mode(key), seed=seed))


def hover_curves(wind):
    """key -> DataFrame(seed, tick, value): hover position error."""
    result = {}

    for key, _, _ in LINES:
        frames = []

        for seed in SEEDS:
            df = pd.read_csv(seed_file(
                key, wind, "02_position_error_over_time/timeseries_10seeds_v1",
                "{prefix}_hover_{mode}_seed{seed}.csv", seed))
            frames.append(pd.DataFrame({"seed": seed, "tick": np.rint(df["time"] * RATE).astype(int),
                                        "value": df["position_error"]}))

        result[key] = pd.concat(frames, ignore_index=True)

    return result


def gust_curves(wind):
    """key -> DataFrame(seed, tick, value): |error with gust - error without|."""
    result = {}

    for key, _, _ in LINES:
        frames = []

        for seed in SEEDS:
            pair = []

            for kind in ("gust", "no_gust"):
                df = pd.read_csv(seed_file(
                    key, wind, f"03_gust_recovery/{kind}_10seeds_v1",
                    "{prefix}_" + kind + "_hover_{mode}_seed{seed}.csv", seed))
                df["tick"] = np.rint(df["time"] * RATE).astype(int)
                pair.append(df[["tick", "position_error"]])

            merged = pair[0].merge(pair[1], on="tick", suffixes=("_gust", "_control"),
                                   validate="one_to_one")
            frames.append(pd.DataFrame({
                "seed": seed, "tick": merged["tick"],
                "value": (merged["position_error_gust"] - merged["position_error_control"]).abs(),
            }))

        result[key] = pd.concat(frames, ignore_index=True)

    return result


def turn_curves(wind):
    """key -> DataFrame(seed, tick, value): error around the sharpest turn,
    on the -2 to 5 s grid (tick = tenths of a second from the turn)."""
    result = {}

    for key, _, _ in LINES:
        frames = []

        for seed in SEEDS:
            df = pd.read_csv(seed_file(
                key, wind, "04_sharp_turn_recovery/timeseries_10seeds_v1",
                "{prefix}_sharp_turn_{mode}_seed{seed}.csv", seed)).sort_values("relative_time")
            frames.append(pd.DataFrame({
                "seed": seed, "tick": np.rint(TURN_GRID * RATE).astype(int),
                "value": np.interp(TURN_GRID, df["relative_time"], df["position_error"]),
            }))

        result[key] = pd.concat(frames, ignore_index=True)

    return result


# ------------------------------------------------------------------ plotting

def save(fig, name):
    fig.savefig(OUT / f"{name}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {OUT / name}.png")


def mean_sd_lines(ax, curves, ylabel, threshold=None):
    """Mean +- SD per line, over the time points every flight has."""
    counts = pd.concat(curves.values()).groupby("tick").size()
    common = counts[counts == len(curves) * len(SEEDS)].index

    for key, label, color in LINES:
        stats = (curves[key][curves[key]["tick"].isin(common)]
                 .groupby("tick")["value"].agg(["mean", "std"]).reset_index())
        t = stats["tick"].to_numpy() / RATE
        ax.plot(t, stats["mean"], color=color, label=label, linewidth=2)
        ax.fill_between(t, np.maximum(0, stats["mean"] - stats["std"]),
                        stats["mean"] + stats["std"], color=color, alpha=.12, linewidth=0)

    if threshold is not None:
        ax.axhline(threshold, color="black", linestyle=":", linewidth=1.2,
                   label=f"Recovery threshold ({threshold} m)")

    ax.set_xlabel("Time (s)")
    ax.set_ylabel(ylabel)
    ax.set_ylim(bottom=0)
    ax.grid(alpha=.3)


def grouped_bars(ax, groups, values, labels=True, fmt="{:.3f}"):
    """values[key] = one value per group; one bar per line in each group."""
    width = .8 / len(LINES)
    x = np.arange(len(groups))

    for i, (key, label, color) in enumerate(LINES):
        bars = ax.bar(x + (i - (len(LINES) - 1) / 2) * width, values[key], width,
                      color=color, label=label)

        if labels:
            ax.bar_label(bars, labels=[fmt.format(v) for v in values[key]],
                         padding=2, fontsize=7, rotation=90)

    ax.set_xticks(x, groups)
    ax.grid(axis="y", alpha=.3)
    ax.margins(y=.15)


def two_winds(figsize=(16, 5.5)):
    fig, axes = plt.subplots(1, 2, figsize=figsize)
    return fig, dict(zip(WINDS, axes))


def legend_below(fig, axes, extra=0):
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=len(labels), frameon=False,
               bbox_to_anchor=(.5, -.06 - extra))


# ------------------------------------------------------------------ figures

def figure_01_02(flights):
    groups = [WINDS[w] for w in WINDS]

    fig, ax = plt.subplots(figsize=(11, 6))
    values = {key: [flights[(flights["line"] == key) & (flights["wind"] == w)]["position_rmse"].mean()
                    for w in WINDS] for key, _, _ in LINES}
    grouped_bars(ax, groups, values)
    ax.set_ylabel("Mean position RMSE (m)")
    ax.set_title("Mean position RMSE, six open-scene routes x 10 seeds (60 flights each)")
    ax.legend(loc="upper left")
    save(fig, "01_mean_rmse")

    fig, axes = plt.subplots(1, 2, figsize=(16, 6), sharey=True)

    for ax, wind in zip(axes, WINDS):
        x = np.arange(len(LINES))
        sub = flights[flights["wind"] == wind]
        completed = np.array([sub[sub["line"] == k]["completed"].astype(bool).sum() for k, _, _ in LINES])
        failed = np.array([sub[sub["line"] == k]["failed"].astype(bool).sum() for k, _, _ in LINES])
        total = np.array([(sub["line"] == k).sum() for k, _, _ in LINES])
        incomplete = total - completed - failed

        for bottom, count, color, label in (
                (0, completed, "#2E8B57", "Completed"),
                (completed, incomplete, "#E3A33C", "Incomplete"),
                (completed + incomplete, failed, "#D9534F", "Failed")):
            bars = ax.bar(x, count, .6, bottom=bottom, color=color, label=label)
            ax.bar_label(bars, labels=[str(c) if c else "" for c in count], label_type="center",
                         fontweight="bold")

        ax.set_xticks(x, [SHORT[k] for k, _, _ in LINES], rotation=15)
        ax.set_title(WINDS[wind])
        ax.grid(axis="y", alpha=.3)

    axes[0].set_ylabel("Number of flights")
    axes[0].legend(loc="upper center", ncol=3, bbox_to_anchor=(1.05, 1.16), frameon=False)
    fig.suptitle("Flight outcomes, six open-scene routes x 10 seeds", y=1.08)
    save(fig, "02_flight_outcomes")


def figure_03_to_07():
    fig, axes = two_winds()

    for wind, ax in axes.items():
        mean_sd_lines(ax, hover_curves(wind), "Position error (m)")
        ax.set_title(f"Hover, {WINDS[wind]}")

    legend_below(fig, list(axes.values()))
    fig.suptitle("Hover position error over time, mean +- SD over 10 seeds")
    save(fig, "03_hover_error_over_time")

    fig, axes = two_winds()

    for wind, ax in axes.items():
        mean_sd_lines(ax, gust_curves(wind), "Additional position error (m)", GUST_THRESHOLD)
        ax.axvspan(GUST_START, GUST_END, color="gray", alpha=.2, label="Gust interval")
        ax.set_title(WINDS[wind])

    legend_below(fig, list(axes.values()))
    fig.suptitle("Additional position error after a 2 m/s gust (gust minus no-gust flight), "
                 "mean +- SD over 10 seeds")
    save(fig, "04_gust_additional_error")

    metrics = table("03_gust_recovery/analysis_v1/all_recovery_metrics.csv",
                    ["wind", "seed"], ["peak_additional_error"])
    seed_bars(metrics, "peak_additional_error", "Peak additional error (m)",
              "Peak additional error after the gust, by seed", "05_gust_peak_by_seed")

    fig, axes = two_winds()

    for wind, ax in axes.items():
        mean_sd_lines(ax, turn_curves(wind), "Position error (m)", TURN_THRESHOLD)
        ax.axvline(0, color="black", linestyle="--", linewidth=1, label="Sharpest turn")
        ax.set_xlabel("Time from the sharpest turn (s)")
        ax.set_title(WINDS[wind])

    legend_below(fig, list(axes.values()))
    fig.suptitle("Position error around the sharpest turn, mean +- SD over 10 seeds")
    save(fig, "06_sharp_turn_error")

    metrics = table("04_sharp_turn_recovery/analysis_v1/all_turn_metrics.csv",
                    ["wind", "seed"], ["peak_turn_error"])
    seed_bars(metrics, "peak_turn_error", "Peak position error (m)",
              "Peak position error in the 2 s after the sharpest turn, by seed",
              "07_sharp_turn_peak_by_seed")


def seed_bars(metrics, column, ylabel, title, name, winds=None):
    winds = winds or list(WINDS)
    fig, axes = plt.subplots(len(winds), 1, figsize=(16, 4.5 * len(winds)), squeeze=False)

    for ax, wind in zip(axes[:, 0], winds):
        sub = metrics[metrics["wind"] == wind]
        values = {key: sub[sub["line"] == key].set_index("seed").reindex(SEEDS)[column].to_numpy()
                  for key, _, _ in LINES}
        grouped_bars(ax, [str(s) for s in SEEDS], values, labels=False)
        ax.set_ylabel(ylabel)
        ax.set_title(WINDS[wind])

    axes[0, 0].legend(ncol=len(LINES), loc="upper left", fontsize=9)
    axes[-1, 0].set_xlabel("Seed")
    fig.suptitle(title)
    fig.tight_layout()
    save(fig, name)


def figure_08_09():
    summary = table("05_wind_direction/analysis_v1/wind_direction_summary.csv",
                    ["direction", "wind"], ["position_rmse", "completion_rate", "failure_rate"])
    groups = [d.capitalize() for d in DIRECTIONS]

    def values(wind, column, scale=1):
        sub = summary[summary["wind"] == wind]
        return {key: [scale * sub[(sub["line"] == key) & (sub["direction"] == d)][column].iloc[0]
                      for d in DIRECTIONS] for key, _, _ in LINES}

    fig, axes = two_winds()

    for wind, ax in axes.items():
        grouped_bars(ax, groups, values(wind, "position_rmse"))
        ax.set_ylabel("Position RMSE (m)")
        ax.set_title(WINDS[wind])

    legend_below(fig, list(axes.values()))
    fig.suptitle("Straight-route position RMSE by wind direction (10 seeds each)")
    save(fig, "08_wind_direction_rmse")

    fig, axes = plt.subplots(1, 2, figsize=(16, 5.5), sharey=True)

    for ax, column, title in zip(axes, ("completion_rate", "failure_rate"), ("Completion rate", "Failure rate")):
        grouped_bars(ax, groups, values("new_wind", column, 100), fmt="{:.0f}%")
        ax.set_title(title)
        ax.set_ylim(bottom=0)

    axes[0].set_ylabel("Flights (%)")
    legend_below(fig, list(axes))
    fig.suptitle(f"Flight outcomes by wind direction, {WINDS['new_wind']}")
    save(fig, "09_wind_direction_outcomes")


def figure_10_11():
    metrics = table("06_sac_correction/analysis_v1/sac_correction_seed_metrics.csv",
                    ["wind", "seed"], ["mean_xy_integral", "mean_against_wind", "mean_abs_height_integral"])

    fig, ax = plt.subplots(figsize=(11, 6))

    for key, label, color in LINES[1:]:
        for wind, marker in zip(WINDS, ("o", "s")):
            sub = metrics[(metrics["line"] == key) & (metrics["wind"] == wind)]
            ax.scatter(sub["wind_speed"], sub["mean_action_norm"], color=color, marker=marker,
                       s=45, alpha=.85, label=f"{label}, {WINDS[wind]}")

    ax.set_xlabel("Mean wind speed (m/s)")
    ax.set_ylabel("Mean correction size (normalized action norm)")
    ax.set_title("Correction size vs wind speed, straight route in crosswind (one point per seed)")
    ax.grid(alpha=.3)
    ax.legend(fontsize=8, ncol=2)
    save(fig, "10_correction_vs_wind_speed")

    fig, axes = plt.subplots(3, 1, figsize=(16, 13))
    sub = metrics[metrics["wind"] == "new_wind"]

    for ax, column, title, unit in zip(axes, (
            "mean_xy_integral", "mean_against_wind", "mean_abs_height_integral"), (
            "Horizontal integral", "Against-wind integral", "Absolute height integral"), (
            "m/s^2", "m/s^2", "N")):
        values = {key: sub[sub["line"] == key].set_index("seed").reindex(SEEDS)[column].to_numpy()
                  for key, _, _ in LINES}
        grouped_bars(ax, [str(s) for s in SEEDS], values, labels=False)
        ax.set_title(title)
        ax.set_ylabel(unit)

    axes[0].legend(ncol=len(LINES), loc="upper left", fontsize=9)
    axes[-1].set_xlabel("Seed")
    fig.suptitle(f"PID integral terms by seed, straight route in crosswind, {WINDS['new_wind']}")
    fig.tight_layout()
    save(fig, "11_paired_pid_integral")


def statistics_figures():
    """Experiment 07: seed-block benchmarks, every model against PID, and the
    other models against the first."""
    for name, baseline, models in (
            ("12_statistics_vs_pid", "pid", NAMES),
            ("13_statistics_vs_first_model", NAMES[0], NAMES[1:])):
        tag = "vs_pid_v1" if baseline == "pid" else f"vs_{baseline}_v1"
        tables = {m: pd.read_csv(DATA / f"{m}_comparison" / "07_statistics" / tag
                                 / "seed_block_overview.csv") for m in models}
        benchmarks = list(tables[models[0]]["benchmark"])
        lines = [(k, label, color) for k, label, color in LINES if k in models]
        fig, ax = plt.subplots(figsize=(11, 8))
        step = .7 / max(len(lines), 1)

        for i, (key, label, color) in enumerate(lines):
            rows = tables[key].set_index("benchmark").reindex(benchmarks)
            y = np.arange(len(benchmarks)) + (i - (len(lines) - 1) / 2) * step
            ax.hlines(y, rows["mean_difference_ci_low"], rows["mean_difference_ci_high"],
                      color=color, linewidth=2)
            significant = rows["wilcoxon_reject_holm"].astype(str).str.lower() == "true"
            ax.scatter(rows["mean_difference"], y, color=color, zorder=3, s=30, label=label)
            ax.scatter(rows["mean_difference"][~significant], y[~significant.to_numpy()],
                       color="white", edgecolor=color, zorder=4, s=30)

        counts = tables[models[0]].set_index("benchmark")["paired_cases"]
        ax.set_yticks(range(len(benchmarks)), [f"{b} ({counts[b]})" for b in benchmarks])
        ax.invert_yaxis()
        ax.axvline(0, color="black", linestyle="--", linewidth=1)
        ax.set_xlabel("Mean position RMSE difference (m); negative = model better")
        against = REPORT["pid_label"] if baseline == "pid" else REPORT["models"][baseline]
        ax.set_title(f"Paired difference against {against}, 95% BCa interval over 10 seed blocks\n"
                     "filled = Holm-adjusted Wilcoxon p <= 0.05; (flights per benchmark)")
        ax.grid(axis="x", alpha=.3)
        ax.legend(loc="lower left", fontsize=9)
        save(fig, name)


def main():
    OUT.mkdir(parents=True)  # refuses an existing folder
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})

    figure_01_02(overall_flights())
    figure_03_to_07()
    figure_08_09()
    figure_10_11()
    statistics_figures()


if __name__ == "__main__":
    main()
