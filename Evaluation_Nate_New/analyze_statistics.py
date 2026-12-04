"""Experiment 07, statistics: paired tests on experiment 01's flights.

    python Evaluation_Nate_New\\analyze_statistics.py

Alan's statistical analysis (branch alan/mujoco, analysis/), on the new
pipeline. The model is nate_eval_settings.EVAL, the baseline and methods come
from nate_eval_settings.STATISTICS (baseline: PID only by default, or another
model), and the statistics are in nate_statistics.py. Every flight of
experiment 01 (7 routes x 8 winds x 10 seeds) is paired with the baseline's
flight on the same route, wind and seed. Isaac Sim is not needed.

Before any statistics it checks that everything is main's current setup, and
stops otherwise:
- each model's flight contract matches main's settings for its run: policy
  (PID gains, residual limits, observation) and training (wind curriculum,
  reward, failure limits, episodes, algorithm settings);
- the routes, wind profiles and seeds are exactly main's
  (path_sac_config.EVAL_*), and every flight's mean wind is inside its
  profile's range;
- the PID-only flights are identical across every model in MODELS that has
  experiment 01 results. They depend only on the setup (PID, wind, routes,
  thrust envelope, failure limits, physics), not on the model, so a dataset
  flown with an older setup would differ from the rest.

Tables go to data/<name>_comparison/07_statistics/vs_<baseline>_v1/ and
figures to figures/<name>_comparison/07_statistics/vs_<baseline>/. Neither is
overwritten: delete the folder to redo it.

    primary_rmse.csv       position RMSE per route and wind: effect, 95% BCa
                           interval, Wilcoxon and sign tests, Holm-adjusted
    secondary_metrics.csv  the same for cross-track RMSE, max deviation, max
                           cross-track error and motor saturation
    sensitivity_rmse.csv   position RMSE over pairs where neither failed and
                           both flew the same number of decisions
    paired_outcomes.csv    completion, failure and collision: exact McNemar
    seed_block_overview.csv benchmarks over many conditions (all flights,
                           open air, Dijkstra, each wind, wind groups), with
                           the 10 seeds as the resampling unit
    seed_block_values.csv  the per-seed means behind them
    paired_flights.csv     every pair, with its differences
    observed_lengths.csv, control_effort.csv   diagnostics
    summary.json           settings, checks and headline counts
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np

import nate_eval_settings as settings
import nate_statistics as st

ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = ROOT.parent

# Main's config, read as plain Python (no Isaac Sim).
sys.path.insert(0, str(PROJECT_ROOT / "drone_code"))

import path_sac_config  # noqa: E402


RUN = settings.EVAL
STATS = settings.STATISTICS
BASELINE = STATS["baseline"]

NAME = RUN["name"]
TITLE = RUN["title"]

# Main's evaluation: its routes plus Dijkstra, its wind profiles by mean speed,
# its seeds.
ROUTES = list(path_sac_config.EVAL_SCENARIOS) + ["dijkstra"]
SPEEDS = {name: tuple(profile["mean_speed_range"])
          for name, profile in path_sac_config.EVAL_WIND_PROFILES.items()}
WINDS = sorted(SPEEDS, key=lambda name: SPEEDS[name][::-1])
SEEDS = list(path_sac_config.EVAL_SEEDS)
WIND_GROUPS = {
    name: [w for w in WINDS if low <= SPEEDS[w][0] and SPEEDS[w][1] <= high]
    for name, (low, high) in STATS["wind_groups"].items()
}

if BASELINE is None:
    TAG = "vs_pid"
    BASE_LABEL, MODEL_LABEL = "PID only", settings.controller_label()
else:
    if BASELINE == NAME:
        raise SystemExit("The baseline is the model itself; choose another.")

    TAG = f"vs_{BASELINE}"
    BASE_LABEL, MODEL_LABEL = settings.MODELS[BASELINE]["title"], TITLE

OUTPUT = ROOT / "data" / f"{NAME}_comparison" / "07_statistics" / f"{TAG}_v1"
FIGURES = ROOT / "figures" / f"{NAME}_comparison" / "07_statistics" / TAG

ROUTE_LABELS = dict(hover="Hover", straight="Straight", turns="Turns",
                    altitude="Altitude", circle="Circle",
                    figure_eight="Figure eight", dijkstra="Dijkstra")

BLUE, ORANGE = "#0072B2", "#D55E00"


class SetupError(SystemExit):
    """The data or a model is not main's current setup."""


def results_of(run):
    """Experiment 01's results.json of one model, or None if it has none."""
    path = (ROOT / "data" / f"{run['name']}_comparison" / "01_overall_performance"
            / "full_v1" / "results.json")

    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def flights_of(run, results):
    """(PID-only rows, model rows) of one model's experiment 01."""
    if results is None:
        raise SetupError(f"No experiment 01 results for {run['name']}.")

    flights = results["flights"]
    controller = settings.controller_name(run)
    pid = [f for f in flights if f["controller"] == "pid_only"]
    model = [f for f in flights if f["controller"] == controller]

    if len(pid) + len(model) != len(flights):
        raise SetupError(f"Unexpected controllers in {run['name']}'s experiment 01")

    for flight in pid:
        if flight["residual_norm"] != 0 or flight["residual_change"] != 0:
            raise SetupError(f"A PID-only flight with a correction in {run['name']}'s experiment 01")

    return pid, model


def key(flight):
    return flight["scenario"], flight["wind_profile"], int(flight["seed"])


def contract_problem(run):
    """Why the model does not belong to main's current setup, or None: its
    flight contract against main's settings for its own run, policy and
    training."""
    model = run["model"] and PROJECT_ROOT / run["model"]
    active = path_sac_config.TRAIN_RUN

    try:
        if run["algorithm"] == "tdmpc":
            import path_tdmpc_config as tdmpc

            tdmpc.activate(run["run_name"])
            model = model or PROJECT_ROOT / tdmpc.RUN_DIR / run["run_name"] / "final_model.pt"
            return tdmpc.incompatibility(model, run_name=run["run_name"], check_training=True)

        # Training settings are the active run's: make it this one.
        path_sac_config.TRAIN_RUN = run["run_name"]
        model = model or PROJECT_ROOT / path_sac_config.RUN_DIR / run["run_name"] / "final_model.zip"
        return path_sac_config.incompatibility(model, check_training=True, run_name=run["run_name"])
    finally:
        path_sac_config.TRAIN_RUN = active


def check_flights(run, results):
    """Experiment 01 of one model: main's routes x winds x seeds, with every
    flight's mean wind inside its profile's range. Returns its PID-only
    flights by key."""
    name = run["name"]
    pid, model = flights_of(run, results)
    grid = sorted((r, w, s) for r in ROUTES for w in WINDS for s in SEEDS)

    for rows, label in ((pid, "PID-only"), (model, "model")):
        if sorted(map(key, rows)) != grid:
            raise SetupError(f"{name}'s {label} flights are not main's routes x wind profiles x seeds.")

    for flight in pid + model:
        speed = flight.get("wind_speed")
        low, high = SPEEDS[flight["wind_profile"]]

        if speed is not None and not low - 1e-6 <= speed <= high + 1e-6:
            raise SetupError(f"{name}: a {flight['wind_profile']} flight has mean wind "
                             f"{speed:.2f} m/s, outside main's {low}-{high} m/s.")

    return {key(f): f for f in pid}


def same_flight(a, b):
    return (all(a[f] == b[f] for f in ("wind_seed", "decisions", "failed", "completed"))
            and all(abs(a[f] - b[f]) <= 1e-9 for f in st.METRICS))


def check_setup(runs):
    """The setup checks in this file's notes. runs: the models compared."""
    checks = {}

    for run in runs:
        problem = contract_problem(run)

        if problem:
            raise SetupError(f"{run['name']} does not belong to main's current setup:\n{problem}")

        checks[run["name"]] = "contract matches main's settings for " + run["run_name"]

    # PID-only flights depend only on the setup, so every evaluated model's
    # must be the same flights.
    pid = {}

    for name, run in settings.MODELS.items():
        results = results_of(run)

        if results is not None or run in runs:
            pid[name] = check_flights(run, results)

    first = next(iter(pid))

    for name, flights in pid.items():
        for k, flight in flights.items():
            if not same_flight(flight, pid[first][k]):
                raise SetupError(
                    f"PID-only flight {k} differs between {name} and {first}: their "
                    "experiment 01 runs were not flown with the same setup.")

    checks["pid_only_flights_identical_across"] = list(pid)
    checks["grid_and_wind_speeds"] = "main's routes x wind profiles x seeds; winds in range"
    return checks

def load_pairs():
    runs = [RUN] + ([] if BASELINE is None else [settings.MODELS[BASELINE]])
    checks = dict(setup=check_setup(runs), baseline=BASELINE or "pid_only")

    pid, model = flights_of(RUN, results_of(RUN))
    baseline = pid if BASELINE is None else flights_of(runs[1], results_of(runs[1]))[1]

    pairs = st.pair_flights(baseline, model)
    checks.update(model_flights=len(model), pairs=len(pairs), seeds=SEEDS,
                  wind_groups=WIND_GROUPS,
                  pairing_fields_verified=["scenario", "wind_profile", "seed", "wind_seed",
                                           "wind_speed", "route_seconds"])
    return pairs, checks


def by_condition(pairs):
    for route in ROUTES:
        for wind in WINDS:
            yield route, wind, sorted(
                (p for p in pairs if p["scenario"] == route and p["wind_profile"] == wind),
                key=lambda p: p["seed"])


def family(*parts):
    """The Holm family of a condition-level row."""
    if STATS["family"] == "wind_profile":
        return ":".join(parts)

    if STATS["family"] == "all":
        return ":".join(parts[:-1]) or "all"

    raise SystemExit(f"Unknown STATISTICS['family']: {STATS['family']!r}")


def survived(pair):
    return (not pair["baseline"]["failed"] and not pair["model"]["failed"]
            and pair["baseline"]["decisions"] == pair["model"]["decisions"])


def continuous_table(pairs, metrics, name, subset=False):
    rows = []

    for metric in metrics:
        for route, wind, group in by_condition(pairs):
            total = len(group)

            if subset:
                group = [p for p in group if survived(p)]

            row = dict(scenario=route, wind_profile=wind, metric=metric,
                       unit=st.UNITS[metric], eligible_pairs=total,
                       excluded_pairs=total - len(group),
                       population=("both_nonfailed_equal_decisions" if subset
                                   else "all_pairs"))
            row.update(st.effect_statistics(
                [p["baseline"][metric] for p in group],
                [p["model"][metric] for p in group],
                STATS, f"{name}:{metric}:{route}:{wind}"))
            rows.append(row)

    st.adjust(rows, lambda r: family(name, r["metric"], r["wind_profile"]), STATS)
    return rows


def outcome_table(pairs):
    rows = []

    for outcome in st.OUTCOMES:
        for route, wind, group in by_condition(pairs):
            row = dict(scenario=route, wind_profile=wind, outcome=outcome,
                       favorable_direction="positive" if outcome == "completed" else "negative")
            row.update(st.binary_statistics(
                [p["baseline"][outcome] for p in group],
                [p["model"][outcome] for p in group],
                STATS["confidence_level"]))
            rows.append(row)

    st.adjust(rows, lambda r: family("outcome", r["outcome"], r["wind_profile"]),
              STATS, tests=("mcnemar",))
    return rows


def benchmarks():
    """Seed-block benchmarks: name -> which pairs."""
    result = {
        "all_flights": lambda p: True,
        "open_air": lambda p: p["scenario"] != "dijkstra",
        "dijkstra": lambda p: p["scenario"] == "dijkstra",
    }

    for wind in WINDS:
        result[wind] = lambda p, w=wind: p["wind_profile"] == w

    for name, winds in WIND_GROUPS.items():
        result[name] = lambda p, ws=tuple(winds): p["wind_profile"] in ws

    return result


def overview_tables(pairs):
    rows, values = [], []

    for name, select in benchmarks().items():
        chosen = [p for p in pairs if select(p)]
        seeds, baseline, model = st.seed_blocks(chosen)

        for seed, a, b in zip(seeds, baseline, model):
            values.append(dict(benchmark=name, seed=seed,
                               cases=sum(p["seed"] == seed for p in chosen),
                               baseline_mean_rmse=a, model_mean_rmse=b,
                               difference=b - a))

        row = dict(benchmark=name, metric="mean_of_flight_position_rmse", unit="m",
                   paired_cases=len(chosen), resampling_units=len(seeds),
                   failures_baseline=sum(bool(p["baseline"]["failed"]) for p in chosen),
                   failures_model=sum(bool(p["model"]["failed"]) for p in chosen),
                   model_wins=sum(p["model"][st.PRIMARY] < p["baseline"][st.PRIMARY] for p in chosen))
        row.update(st.effect_statistics(baseline, model, STATS, "seed_blocks:" + name))
        rows.append(row)

    st.adjust(rows, lambda r: "seed_block_overview", STATS)
    return rows, values


def diagnostic_tables(pairs):
    lengths, effort = [], []

    for route, wind, group in by_condition(pairs):
        lengths.append(dict(
            scenario=route, wind_profile=wind, pairs=len(group),
            different_decision_counts=sum(p["baseline"]["decisions"] != p["model"]["decisions"] for p in group),
            either_failed=sum(bool(p["baseline"]["failed"] or p["model"]["failed"]) for p in group),
            both_failed=sum(bool(p["baseline"]["failed"] and p["model"]["failed"]) for p in group),
            both_nonfailed_equal_decisions=sum(survived(p) for p in group),
            model_failed_with_zero_correction=sum(
                bool(p["model"]["failed"]) and p["model"]["residual_norm"] == 0 for p in group),
        ))

        for side in ("baseline", "model"):
            rows = [p[side] for p in group]
            effort.append(dict(
                scenario=route, wind_profile=wind, controller=side, flights=len(rows),
                mean_residual_norm=float(np.mean([r["residual_norm"] for r in rows])),
                mean_residual_change=float(np.mean([r["residual_change"] for r in rows])),
                mean_saturation_rate=float(np.mean([r["saturation_rate"] for r in rows])),
            ))

    return lengths, effort


def pair_table(pairs):
    fields = st.METRICS + st.OUTCOMES + ("decisions", "completion_time", "failure_reason",
                                         "residual_norm", "residual_change")
    rows = []

    for pair in pairs:
        row = dict(scenario=pair["scenario"], wind_profile=pair["wind_profile"],
                   seed=pair["seed"], wind_seed=pair["wind_seed"],
                   wind_speed=pair["model"].get("wind_speed"),
                   route_seconds=pair["model"]["route_seconds"])

        for side in ("baseline", "model"):
            row.update({f"{side}_{k}": pair[side].get(k) for k in fields})

        for metric in st.METRICS:
            row[metric + "_difference"] = pair["model"][metric] - pair["baseline"][metric]

        row["sensitivity_eligible"] = survived(pair)
        rows.append(row)

    return rows


def write_csv(path, rows):
    fields = list(dict.fromkeys(k for row in rows for k in row))

    with open(path, "x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


# ---------------------------------------------------------------- figures

def make_figures(context):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import TwoSlopeNorm
    from matplotlib.lines import Line2D

    plt.rcParams.update({"font.size": 10, "axes.spines.top": False,
                         "axes.spines.right": False, "savefig.facecolor": "white"})
    FIGURES.mkdir(parents=True)
    pairs = context["pairs"]
    seeds = context["checks"]["seeds"]
    versus = f"{MODEL_LABEL} − {BASE_LABEL}"
    heading = f"{TITLE} vs {BASE_LABEL}"

    def save(fig, name):
        fig.savefig(FIGURES / f"{name}.png", dpi=220, bbox_inches="tight", pad_inches=.2)
        plt.close(fig)
        print(f"Saved: {FIGURES / name}.png")

    def forest(rows, title, name, metric_label, note, filled_if_significant=True):
        fig, axes = plt.subplots(2, 4, figsize=(18, 10), sharey=True, layout="constrained")

        for ax, wind in zip(axes.flat, WINDS):
            for y, route in enumerate(ROUTES):
                row = next(r for r in rows if r["scenario"] == route and r["wind_profile"] == wind)

                if row["mean_difference"] is None:
                    ax.text(.5, y, "no pairs", transform=ax.get_yaxis_transform(),
                            ha="center", va="center", color="gray")
                    continue

                mean = row["mean_difference"]
                low, high = row["mean_difference_ci_low"], row["mean_difference_ci_high"]
                color = BLUE if mean < 0 else ORANGE

                if low is not None:
                    ax.plot([low, high], [y, y], color=color, linewidth=2)

                filled = row["wilcoxon_reject_holm"] or not filled_if_significant
                ax.scatter([mean], [y], edgecolor=color, facecolor=color if filled else "white",
                           s=36, zorder=3)
                ax.annotate(f"{row['model_lower']}/{row['n_pairs']}", (mean, y), xytext=(4, 6),
                            textcoords="offset points", fontsize=7)

            ax.axvline(0, color="black", linestyle="--", linewidth=1)
            ax.set_title(wind)
            ax.set_xlabel(f"{metric_label} difference")
            ax.grid(axis="x", alpha=.2)
            ax.margins(x=.2, y=.1)
            ax.set_yticks(range(len(ROUTES)), [ROUTE_LABELS.get(r, r) for r in ROUTES])

        axes[0, 0].invert_yaxis()
        fig.suptitle(f"{title}: {versus}\n{heading}; {note}", fontsize=13)

        if filled_if_significant:
            handles = [
                Line2D([], [], marker="o", linestyle="", color="#333333",
                       label=f"Holm-adjusted Wilcoxon p ≤ {STATS['alpha']}"),
                Line2D([], [], marker="o", linestyle="", markerfacecolor="white",
                       color="#333333", label="not significant"),
                Line2D([], [], color=BLUE, label=f"favors {MODEL_LABEL}"),
                Line2D([], [], color=ORANGE, label=f"favors {BASE_LABEL}"),
            ]
            fig.legend(handles=handles, loc="outside lower center", ncol=4, frameon=False)

        save(fig, name)

    interval_note = (f"{len(seeds)} paired seeds; pointwise 95% BCa intervals; "
                     "label = model wins / pairs")

    forest(context["primary"], "Position RMSE", "01_rmse_effects", "RMSE [m]", interval_note)

    # Every pair's difference.
    fig, ax = plt.subplots(figsize=(11, 16), layout="constrained")
    index = {(p["scenario"], p["wind_profile"], p["seed"]): p for p in pairs}
    labels = [(r, w) for r in ROUTES for w in WINDS]
    matrix = np.array([[index[(r, w, s)]["model"][st.PRIMARY] - index[(r, w, s)]["baseline"][st.PRIMARY]
                        for s in seeds] for r, w in labels])
    scale = float(np.max(abs(matrix))) or 1.0
    image = ax.imshow(matrix, cmap="RdBu_r", norm=TwoSlopeNorm(0, vmin=-scale, vmax=scale), aspect="auto")

    for y, (r, w) in enumerate(labels):
        for x, s in enumerate(seeds):
            p = index[(r, w, s)]

            if p["baseline"]["failed"] or p["model"]["failed"]:
                ax.text(x, y, "×", ha="center", va="center", fontsize=11)

    ax.set_xticks(range(len(seeds)), [str(s) for s in seeds], rotation=45, ha="right")
    ax.set_yticks(range(len(labels)), [f"{ROUTE_LABELS.get(r, r)} / {w}" for r, w in labels], fontsize=7)
    ax.set(xlabel="Seed", title=f"Per-flight position RMSE difference ({versus})\n"
                                f"{heading}; blue favors the model; × = a failure in either flight")
    fig.colorbar(image, ax=ax, label="RMSE difference [m]", shrink=.5)
    save(fig, "02_seed_differences")

    # Paired scatter.
    fig, axes = plt.subplots(2, 4, figsize=(18, 9.5), layout="constrained")

    for ax, wind in zip(axes.flat, WINDS):
        group = [p for p in pairs if p["wind_profile"] == wind]
        top = max(max(p[s][st.PRIMARY] for s in ("baseline", "model")) for p in group) * 1.07
        ax.plot([0, top], [0, top], "--", color="gray", linewidth=1)

        for p in group:
            color, marker = (ORANGE, "^") if p["scenario"] == "dijkstra" else (BLUE, "o")
            failed = p["baseline"]["failed"] or p["model"]["failed"]
            ax.scatter(p["baseline"][st.PRIMARY], p["model"][st.PRIMARY], marker=marker,
                       facecolors="none" if failed else color, edgecolors=color, s=26, alpha=.8)

        ax.set(xlim=(0, top), ylim=(0, top), xlabel=f"{BASE_LABEL} RMSE [m]",
               ylabel=f"{MODEL_LABEL} RMSE [m]", title=wind)
        ax.set_aspect("equal", adjustable="box")

    axes[0, 0].legend(handles=[
        Line2D([], [], color=BLUE, marker="o", linestyle="", label="Open-air route"),
        Line2D([], [], color=ORANGE, marker="^", linestyle="", label="Dijkstra"),
        Line2D([], [], color="gray", marker="o", markerfacecolor="none", linestyle="",
               label="Either flight failed"),
    ], loc="upper left", fontsize=8)
    fig.suptitle(f"Position RMSE by paired flight: {heading}\nBelow the diagonal favors the model",
                 fontsize=13)
    save(fig, "03_paired_scatter")

    # Completion and failure counts.
    fig, axes = plt.subplots(2, 2, figsize=(16, 9), layout="constrained")

    for y, outcome in enumerate(("completed", "failed")):
        for x, (side, label) in enumerate((("baseline", BASE_LABEL), ("model", MODEL_LABEL))):
            ax = axes[y, x]
            counts = np.array([[sum(bool(p[side][outcome]) for p in pairs
                                    if p["scenario"] == r and p["wind_profile"] == w)
                                for w in WINDS] for r in ROUTES])
            ax.imshow(counts / len(seeds), vmin=0, vmax=1, aspect="auto",
                      cmap="Greens" if outcome == "completed" else "Reds")

            for i in range(len(ROUTES)):
                for j in range(len(WINDS)):
                    ax.text(j, i, f"{counts[i, j]}", ha="center", va="center",
                            color="white" if counts[i, j] > .6 * len(seeds) else "black")

            ax.set_xticks(range(len(WINDS)), WINDS, rotation=30, ha="right")
            ax.set_yticks(range(len(ROUTES)), [ROUTE_LABELS.get(r, r) for r in ROUTES])
            ax.set_title(f"{label}: {outcome} (of {len(seeds)})")

    fig.suptitle(f"Completion and failure by condition: {heading}", fontsize=13)
    save(fig, "04_outcomes")

    # Seed-block benchmarks.
    overview = context["overview"]
    fig, ax = plt.subplots(figsize=(11, 7), layout="constrained")

    for y, row in enumerate(overview):
        color = BLUE if row["mean_difference"] < 0 else ORANGE

        if row["mean_difference_ci_low"] is not None:
            ax.plot([row["mean_difference_ci_low"], row["mean_difference_ci_high"]], [y, y],
                    linewidth=2, color=color)

        ax.scatter(row["mean_difference"], y, color=color,
                   facecolor=color if row["wilcoxon_reject_holm"] else "white", zorder=3)

    ax.set_yticks(range(len(overview)),
                  [f"{r['benchmark']} ({r['paired_cases']} flights)" for r in overview])
    ax.invert_yaxis()
    ax.axvline(0, color="black", linestyle="--")
    ax.set(xlabel=f"Mean position RMSE difference [m] ({versus})",
           title=f"Benchmarks over {len(seeds)} seed blocks: {heading}\n"
                 "Pointwise 95% BCa intervals; filled = Holm-adjusted Wilcoxon significant")
    ax.grid(axis="x", alpha=.2)
    save(fig, "05_seed_block_overview")

    forest(context["sensitivity"], "Position RMSE, surviving equal-length pairs",
           "06_rmse_sensitivity", "RMSE [m]",
           "pairs where neither failed and both flew equally long")

    for number, (metric, label) in enumerate((
            ("cross_track_rmse", "Cross-track RMSE"),
            ("max_deviation", "Max position error"),
            ("cross_track_max", "Max cross-track error")), start=7):
        forest([r for r in context["secondary"] if r["metric"] == metric], label,
               f"{number:02d}_{metric}", f"{label} [m]", interval_note)

    # Motor saturation.
    fig, axes = plt.subplots(1, 2, figsize=(16, 5.5), layout="constrained")

    for ax, (side, label) in zip(axes, (("baseline", BASE_LABEL), ("model", MODEL_LABEL))):
        values = np.array([[np.mean([p[side]["saturation_rate"] for p in pairs
                                     if p["scenario"] == r and p["wind_profile"] == w])
                            for w in WINDS] for r in ROUTES])
        ax.imshow(values, vmin=0, vmax=max(.05, float(values.max())), cmap="Greys", aspect="auto")

        for i in range(len(ROUTES)):
            for j in range(len(WINDS)):
                ax.text(j, i, f"{100 * values[i, j]:.1f}%", ha="center", va="center", fontsize=8)

        ax.set_xticks(range(len(WINDS)), WINDS, rotation=30, ha="right")
        ax.set_yticks(range(len(ROUTES)), [ROUTE_LABELS.get(r, r) for r in ROUTES])
        ax.set_title(label)

    fig.suptitle(f"Motor saturation (mean share of saturated physics steps): {heading}", fontsize=13)
    save(fig, "10_saturation")


def main():
    if OUTPUT.exists() or FIGURES.exists():
        raise FileExistsError(f"Results already exist: {OUTPUT if OUTPUT.exists() else FIGURES}")

    pairs, checks = load_pairs()
    primary = continuous_table(pairs, [st.PRIMARY], "primary")
    secondary = continuous_table(pairs, st.SECONDARY, "secondary")
    sensitivity = continuous_table(pairs, [st.PRIMARY], "sensitivity", subset=True)
    outcomes = outcome_table(pairs)
    overview, seed_values = overview_tables(pairs)
    lengths, effort = diagnostic_tables(pairs)

    OUTPUT.mkdir(parents=True)
    tables = {
        "primary_rmse.csv": primary, "secondary_metrics.csv": secondary,
        "sensitivity_rmse.csv": sensitivity, "paired_outcomes.csv": outcomes,
        "seed_block_overview.csv": overview, "seed_block_values.csv": seed_values,
        "paired_flights.csv": pair_table(pairs), "observed_lengths.csv": lengths,
        "control_effort.csv": effort,
    }

    for name, rows in tables.items():
        write_csv(OUTPUT / name, rows)

    def count(rows, key):
        return sum(bool(r[key]) for r in rows)

    summary = dict(
        model=NAME, baseline=BASELINE or "pid_only", settings=STATS, checks=checks,
        conditions=len(primary),
        primary=dict(
            model_lower_mean=sum(r["mean_difference"] < 0 for r in primary),
            wilcoxon_holm=count(primary, "wilcoxon_reject_holm"),
            sign_holm=count(primary, "sign_test_reject_holm"),
            wilcoxon_holm_all=count(primary, "wilcoxon_reject_holm_all"),
            by_wind={w: dict(
                model_lower_mean=sum(r["mean_difference"] < 0 for r in primary if r["wind_profile"] == w),
                wilcoxon_holm=sum(bool(r["wilcoxon_reject_holm"]) for r in primary if r["wind_profile"] == w),
            ) for w in WINDS},
        ),
        secondary={m: dict(
            model_lower_mean=sum(r["metric"] == m and r["mean_difference"] < 0 for r in secondary),
            wilcoxon_holm=sum(r["metric"] == m and bool(r["wilcoxon_reject_holm"]) for r in secondary),
        ) for m in st.SECONDARY},
        outcomes={o: dict(
            baseline=sum(bool(p["baseline"][o]) for p in pairs),
            model=sum(bool(p["model"][o]) for p in pairs),
            mcnemar_holm=sum(r["outcome"] == o and bool(r["mcnemar_reject_holm"]) for r in outcomes),
        ) for o in st.OUTCOMES},
        overview=overview,
        note=("Exploratory; intervals are pointwise and concern this model over "
              "environment seeds, not training variation."),
    )
    (OUTPUT / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Saved tables in {OUTPUT}")

    make_figures(dict(pairs=pairs, checks=checks, primary=primary, secondary=secondary,
                      sensitivity=sensitivity, overview=overview))

    print(f"\n{TITLE} vs {BASE_LABEL}: {len(pairs)} pairs, {len(primary)} conditions")
    print(f"  lower mean RMSE in {summary['primary']['model_lower_mean']} conditions; "
          f"Holm-significant (Wilcoxon, {STATS['family']}): {summary['primary']['wilcoxon_holm']}")

    for row in overview:
        ci = (f"[{row['mean_difference_ci_low']:+.4f}, {row['mean_difference_ci_high']:+.4f}]"
              if row["mean_difference_ci_low"] is not None else "")
        print(f"  {row['benchmark']:20} {row['mean_difference']:+.4f} m {ci:24} "
              f"p_holm={row['wilcoxon_p_holm']:.4f}  wins {row['model_wins']}/{row['paired_cases']}")


if __name__ == "__main__":
    main()
