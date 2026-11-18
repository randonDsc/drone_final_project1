"""Compare validated, matched original/adapted wind-event evaluations.

Usage: python -B drone_code/compare_wind_checkpoints.py COMPARISON_FOLDER
Expects hover/straight/waypoints_{original,adapted} evaluation folders.
"""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
from summarize_wind_events import analyze


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def compare(root):
    pairs = []
    hashes = {}
    for route in ("hover", "straight", "waypoints"):
        folders = [root / f"{route}_{label}" for label in ("original", "adapted")]
        for folder in folders:
            analyze(folder)
        manifests = [read_json(folder / "manifest.json") for folder in folders]
        for key in ("seeds", "scenarios", "duration_s", "wind_profile", "mean_wind_scenarios", "route", "contract", "sampling_hz"):
            if manifests[0][key] != manifests[1][key]:
                raise ValueError(f"Unmatched {route} manifest: {key}")
        source_snapshots = [{p.name: p.read_bytes() for p in (folder / "source").glob("*.py")} for folder in folders]
        if not source_snapshots[0] or source_snapshots[0] != source_snapshots[1]:
            raise ValueError("Evaluation source snapshots differ or are missing")
        for label, manifest in zip(("original", "adapted"), manifests):
            previous = hashes.setdefault(label, manifest["model_sha256"])
            if previous != manifest["model_sha256"]:
                raise ValueError("Checkpoint changed between routes")
        for seed in manifests[0]["seeds"]:
            if read_json(folders[0] / f"reference_{seed}.json") != read_json(folders[1] / f"reference_{seed}.json"):
                raise ValueError("Reference trajectories differ")
        flights = [{(f["scenario"], f["seed"], f["controller"]): f for f in read_json(folder / "flights.json")} for folder in folders]
        if flights[0].keys() != flights[1].keys():
            raise ValueError("Flight grids differ")
        for (scenario, seed, mode), original in flights[0].items():
            adapted = flights[1][(scenario, seed, mode)]
            filename = f"{scenario}_{seed}_{mode}.csv"
            traces = []
            for folder in folders:
                with (folder / filename).open(encoding="utf-8") as handle:
                    traces.append(list(csv.DictReader(handle)))
            if mode == "pid_only":
                if original != adapted or traces[0] != traces[1]:
                    raise ValueError(f"Repeated PID baseline differs: {route}/{scenario}/{seed}")
                continue
            for key in ("wind_seed", "heading_rad", "event_s", "route", "reference_speed_at_event_m_s", "route_duration_s"):
                if original[key] != adapted[key]:
                    raise ValueError(f"Unmatched flight: {key}")
            for a, b in zip(*traces):
                for key in ("time_s", "target_x_m", "target_y_m", "target_z_m", "mean_wind_x_m_s", "mean_wind_y_m_s", "mean_wind_z_m_s"):
                    if a[key] != b[key]:
                        raise ValueError(f"Unmatched trajectory input: {key}")
            row = dict(route=route, scenario=scenario, seed=seed)
            for key in ("position_rmse_m", "post_event_peak_m", "failed", "recovered", "recovery_time_s"):
                row[f"original_{key}"] = original[key]
                row[f"adapted_{key}"] = adapted[key]
            row["adapted_minus_original_rmse_m"] = (adapted["position_rmse_m"] - original["position_rmse_m"] if original["position_rmse_m"] is not None and adapted["position_rmse_m"] is not None else None)
            pairs.append(row)
    if hashes["original"] == hashes["adapted"]:
        raise ValueError("Both evaluations used the same checkpoint")
    with (root / "checkpoint_pairs.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(pairs[0]))
        writer.writeheader()
        writer.writerows(pairs)
    groups = []
    rng = np.random.default_rng(20261116)
    for route in ("all", "hover", "straight", "waypoints"):
        for scenario in ("all", "control", "turn90", "turn180", "speed_up", "speed_down"):
            group = [p for p in pairs if (route == "all" or p["route"] == route) and (scenario == "all" or p["scenario"] == scenario)]
            valid = [p for p in group if p["adapted_minus_original_rmse_m"] is not None and not p["original_failed"] and not p["adapted_failed"]]
            result = dict(route=route, scenario=scenario, pairs=len(group), successful_pairs=len(valid), original_failures=sum(p["original_failed"] for p in group), adapted_failures=sum(p["adapted_failed"] for p in group))
            if valid:
                # Resample seed clusters: conditions using a shared seed are not independent.
                seeds = sorted({p["seed"] for p in valid})
                clusters = np.array([np.mean([p["adapted_minus_original_rmse_m"] for p in valid if p["seed"] == seed]) for seed in seeds])
                boot = rng.choice(clusters, size=(50000, len(seeds)), replace=True).mean(axis=1)
                result.update(original_rmse_m=float(np.mean([p["original_position_rmse_m"] for p in valid])), adapted_rmse_m=float(np.mean([p["adapted_position_rmse_m"] for p in valid])), mean_delta_m=float(clusters.mean()), seed_cluster_ci95_m=np.quantile(boot, [.025, .975]).tolist(), seed_count=len(seeds), adapted_lower_count=sum(p["adapted_minus_original_rmse_m"] < 0 for p in valid))
            groups.append(result)
    report = dict(model_sha256=hashes, pairing="Same seeds, references, mean wind, timing, contracts; repeated PID traces match exactly", limitations="Five environment seeds, one checkpoint per model; descriptive bootstrap intervals, no multiple-comparison correction. Fixed 20-second segments; control is steady mean wind, not full original training distribution. Failed pairs excluded from RMSE and counted separately.", groups=groups)
    (root / "checkpoint_comparison.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(14, 4), sharey=True)
    for ax, route in zip(axes, ("hover", "straight", "waypoints")):
        subset = [g for g in groups if g["route"] == route and g["scenario"] != "all"]
        x = np.arange(len(subset))
        ax.bar(x - .18, [g.get("original_rmse_m", np.nan) for g in subset], .36, label="Original SAC")
        ax.bar(x + .18, [g.get("adapted_rmse_m", np.nan) for g in subset], .36, label="Adapted SAC")
        ax.set_xticks(x, [g["scenario"] for g in subset], rotation=35)
        ax.set_title(route)
        ax.set_ylabel("Mean flight RMSE (m), successful pairs")
        ax.legend()
    fig.suptitle("Matched checkpoint comparison — five environment seeds per condition")
    fig.tight_layout()
    fig.savefig(root / "checkpoint_comparison.png", dpi=160)
    plt.close(fig)
    # Overlay each checkpoint on the same event-relative time axis.
    routes = ("hover", "straight", "waypoints")
    scenarios = read_json(root / "hover_original/manifest.json")["scenarios"]
    fig, axes = plt.subplots(len(routes), len(scenarios), figsize=(4 * len(scenarios), 9), squeeze=False)
    for row_index, route in enumerate(routes):
        for col_index, scenario in enumerate(scenarios):
            ax = axes[row_index, col_index]
            for label, color in (("original", "#2455a4"), ("adapted", "#d76524")):
                folder = root / f"{route}_{label}"
                selected = [f for f in read_json(folder / "flights.json") if f["controller"] == "pid_sac" and f["scenario"] == scenario]
                traces = []
                for flight in selected:
                    with (folder / f"{scenario}_{flight['seed']}_pid_sac.csv").open(encoding="utf-8") as handle:
                        records = list(csv.DictReader(handle))
                    times = np.array([float(r["time_s"]) - flight["event_s"] for r in records])
                    errors = np.array([float(r["error_m"]) if r["error_m"] else np.nan for r in records])
                    ax.plot(times, errors, color=color, alpha=.18, linewidth=.7)
                    traces.append((times, errors))
                if selected and not any(f["failed"] for f in selected):
                    grid = np.linspace(max(t[0] for t, _ in traces), min(t[-1] for t, _ in traces), 200)
                    ax.plot(grid, np.mean([np.interp(grid, t, e) for t, e in traces], axis=0), color=color, label=label)
                else:
                    ax.plot([], [], color=color, label=label + " (individual flights)")
            ax.axvline(0, color="black", linestyle="--", linewidth=.8)
            ax.axhline(.1, color="gray", linestyle=":", linewidth=.8)
            ax.set(title=f"{route}: {scenario}", xlabel="Seconds relative to wind event", ylabel="Position error (m)")
            ax.legend(fontsize=8)
            ax.grid(alpha=.2)
    fig.suptitle("Original vs adapted SAC — thin lines: individual seeds; thick lines: means; dotted line: 0.1 m")
    fig.tight_layout(rect=(0, 0, 1, .96))
    fig.savefig(root / "checkpoint_error_over_time.png", dpi=160)
    plt.close(fig)
    controller_table = []
    for route in (*routes, "all"):
        selected_routes = routes if route == "all" else (route,)
        means = []
        for label, mode in (("original", "pid_only"), ("original", "pid_sac"), ("adapted", "pid_sac")):
            flights = [f for name in selected_routes for f in read_json(root / f"{name}_{label}/flights.json") if f["controller"] == mode]
            means.append(float(np.mean([f["position_rmse_m"] for f in flights if f["position_rmse_m"] is not None])))
        controller_table.append(dict(route=route, pid_rmse_m=means[0], original_sac_rmse_m=means[1], adapted_sac_rmse_m=means[2], adapted_reduction_percent=100 * (1-means[2]/means[1])))
    with (root / "controller_rmse_comparison.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(controller_table[0]))
        writer.writeheader()
        writer.writerows(controller_table)
    overall = groups[0]
    lines = ["# Original versus adapted SAC: matched wind-event evaluation", "",
             "This report compares frozen flight1 (original) and flight3 (adapted) checkpoints on identical environment seeds and wind schedules.", "",
             "## Scope", "",
             "Three routes: hover, straight flight and waypoints. Five wind conditions: steady mean wind (control), 90-degree and 180-degree wind turns, wind increase from 2 to 6 m/s, and wind decrease from 6 to 2 m/s.", "",
             "Each condition uses five environment seeds and a 20-second observation window: 75 SAC pairs and 150 repeated PID verification flights (300 flights total). These are wind changes, not abrupt changes in commanded drone speed. Waypoints include route turns, but the gust is not necessarily synchronized to a corner.", "",
             "## Overall tracking result", ""]
    if overall.get("original_rmse_m"):
        reduction = 100 * (1 - overall["adapted_rmse_m"] / overall["original_rmse_m"])
        lines.append(f"Mean flight RMSE: original {overall['original_rmse_m']:.5f} m; adapted {overall['adapted_rmse_m']:.5f} m ({reduction:.2f}% reduction). Adapted has lower RMSE in {overall['adapted_lower_count']}/{overall['successful_pairs']} successful matched pairs.")
    lines += ["", "## Results by route and wind condition", "",
              "| Route | Wind condition | Original RMSE (m) | Adapted RMSE (m) | Reduction | Adapted lower / successful pairs |",
              "|---|---|---:|---:|---:|---:|"]
    for g in groups:
        if g["route"] == "all" or g["scenario"] == "all" or not g.get("original_rmse_m"):
            continue
        reduction = 100 * (1 - g["adapted_rmse_m"] / g["original_rmse_m"])
        lines.append(f"| {g['route']} | {g['scenario']} | {g['original_rmse_m']:.5f} | {g['adapted_rmse_m']:.5f} | {reduction:.1f}% | {g['adapted_lower_count']}/{g['successful_pairs']} |")
    lines += ["", "## Recovery and failures", "",
              "Recovery means remaining below 0.1 m for one second after the post-event peak, within the recorded window. It is not identical to flight success. A late peak can leave insufficient follow-up, even when tracking error is small.", "",
              "| Route | Original failures | Adapted failures | Original recovered | Adapted recovered | Original mean peak (m) | Adapted mean peak (m) |",
              "|---|---:|---:|---:|---:|---:|---:|"]
    for route in routes:
        selected = [p for p in pairs if p["route"] == route]
        counts = [sum(p[f"{label}_{metric}"] for p in selected) for metric in ("failed", "recovered") for label in ("original", "adapted")]
        peaks = [np.mean([p[f"{label}_post_event_peak_m"] for p in selected if p[f"{label}_post_event_peak_m"] is not None]) for label in ("original", "adapted")]
        lines.append(f"| {route} | {counts[0]} | {counts[1]} | {counts[2]}/{len(selected)} | {counts[3]}/{len(selected)} | {peaks[0]:.5f} | {peaks[1]:.5f} |")
    lines += ["", "## Figures", "", "![Average tracking error](checkpoint_comparison.png)", "",
              "![Event-aligned error traces](checkpoint_error_over_time.png)", "",
              "Thin lines show individual environment seeds; thick lines show their mean on the common time interval. Time zero marks the wind event (a nominal event time in the unchanged control case).", "",
              "## Interpretation and limitations", "", report["limitations"], "",
              "Lower RMSE alone does not establish better recovery or robustness. The control case retains gusts and steady mean wind; it does not cover the whole original training distribution. The five seeds are reused across conditions, so the aggregate confidence interval resamples seed clusters. Confidence intervals and all paired differences are in checkpoint_comparison.json and checkpoint_pairs.csv.", "",
              "## Checkpoint identity", "", f"Original SHA256: `{hashes['original']}`", "", f"Adapted SHA256: `{hashes['adapted']}`", "",
              "## Reproduce this report", "", "From the group repository:", "", "```powershell",
              f"& C:\\isaacsim\\python.bat -B drone_code/compare_wind_checkpoints.py {root.as_posix()}", "```", ""]
    table_lines = ["## PID, original SAC and adapted SAC", "", "Mean finite flight RMSE in meters. See failure counts below.", "",
                   "| Route | PID | Original PID + SAC | Adapted PID + SAC | Adapted reduction |", "|---|---:|---:|---:|---:|"]
    for row in controller_table:
        table_lines.append(f"| {row['route']} | {row['pid_rmse_m']:.5f} | {row['original_sac_rmse_m']:.5f} | {row['adapted_sac_rmse_m']:.5f} | {row['adapted_reduction_percent']:.1f}% |")
    table_lines.append("")
    index = lines.index("## Results by route and wind condition")
    lines[index:index] = table_lines
    (root / "checkpoint_report.md").write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps(groups[0], indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    compare(parser.parse_args().folder)
