"""Run every experiment for every model in nate_eval_settings.MODELS.

    python Evaluation_Nate_New/run_all_models.py                 # all models
    python Evaluation_Nate_New/run_all_models.py sac_cbp_plan    # some models
    python Evaluation_Nate_New/run_all_models.py --dry-run       # list only

Run it with ordinary Python (it needs pandas and matplotlib for the analysis);
the flights themselves run in Isaac Sim's python.bat, one experiment at a time.
Finished experiments (their results.json exists) are skipped, so it can be
started again at any time. An experiment this script started but did not finish
(a crash, a closed window) has its partial folders removed and runs again.

After a model's flights are done, its analysis and figures are made. Logs and
the progress file are in runs/evaluation_logs/.
"""
import json
import os
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import nate_eval_settings as settings


EVAL_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = EVAL_DIR.parent
ISAAC_PYTHON = r"C:\isaacsim\python.bat"
LOG_DIR = PROJECT_ROOT / "runs" / "evaluation_logs"
STATE_FILE = LOG_DIR / "progress.json"

# (key, script, environment, summary folder, per-flight folder)
# Folders are relative to data/<name>_comparison/ and data/<name>_<wind>/.
EXPERIMENTS = [
    ("01_full", "eval_path_sac.py", {},
     "01_overall_performance/full_v1", None),
    ("02_timeseries", "eval_timeseries.py", {},
     "02_position_error_over_time/timeseries_summary_v1",
     "02_position_error_over_time/timeseries_10seeds_v1"),
    ("03_gust", "eval_gust_recovery.py", {"NATE_GUST_SPEED": "2.0"},
     "03_gust_recovery/gust_summary_v1", "03_gust_recovery/gust_10seeds_v1"),
    ("03_no_gust", "eval_gust_recovery.py", {"NATE_GUST_SPEED": "0"},
     "03_gust_recovery/no_gust_summary_v1", "03_gust_recovery/no_gust_10seeds_v1"),
    ("04_sharp_turn", "eval_sharp_turn_recovery.py", {},
     "04_sharp_turn_recovery/summary_v1",
     "04_sharp_turn_recovery/timeseries_10seeds_v1"),
] + [
    (f"05_{direction}", "eval_wind_direction.py",
     {"NATE_WIND_DIRECTION": direction},
     f"05_wind_direction/{direction}/summary_v1",
     f"05_wind_direction/{direction}/timeseries_10seeds_v1")
    for direction in ("headwind", "tailwind", "crosswind")
] + [
    ("06_correction", "eval_sac_correction.py",
     {"NATE_WIND_DIRECTION": "crosswind"},
     "06_sac_correction/crosswind/summary_v1",
     "06_sac_correction/crosswind/timeseries_10seeds_v1"),
]

ANALYSIS = (
    "plot_new_sac_comparison.py",
    "plot_timeseries.py",
    "analyze_gust_recovery.py",
    "analyze_sharp_turn_recovery.py",
    "analyze_wind_direction.py",
    "analyze_sac_correction.py",
    "analyze_statistics.py",
)


def log(message):
    line = f"[{datetime.now():%m-%d %H:%M:%S}] {message}"
    print(line, flush=True)

    with open(LOG_DIR / "run_all_models.log", "a", encoding="utf-8") as stream:
        stream.write(line + "\n")


LOCK_DIR = LOG_DIR / "locks"


def pid_alive(pid):
    """Whether a Windows process with this id is still running."""
    import ctypes

    handle = ctypes.windll.kernel32.OpenProcess(0x1000, False, int(pid))

    if not handle:
        return False

    code = ctypes.c_ulong()
    ctypes.windll.kernel32.GetExitCodeProcess(handle, ctypes.byref(code))
    ctypes.windll.kernel32.CloseHandle(handle)
    return code.value == 259  # STILL_ACTIVE


def acquire(name, pid=None):
    """Claim a job or the progress file for this process. Several runners can
    share one queue: each skips what another one holds. A lock whose process
    has died is taken over."""
    LOCK_DIR.mkdir(parents=True, exist_ok=True)
    path = LOCK_DIR / f"{name}.lock"

    while True:
        try:
            fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            try:
                holder = int(path.read_text().strip() or 0)
            except (OSError, ValueError):
                holder = 0

            if holder and pid_alive(holder):
                return False

            path.unlink(missing_ok=True)
            continue

        with os.fdopen(fd, "w") as stream:
            stream.write(str(pid or os.getpid()))

        return True


def release(name):
    (LOCK_DIR / f"{name}.lock").unlink(missing_ok=True)


def update_state(change=None):
    """Read progress.json, apply change, write it back, under a lock, so
    several runners never overwrite each other's progress."""
    while not acquire("progress"):
        time.sleep(0.2)

    try:
        state = (
            json.loads(STATE_FILE.read_text(encoding="utf-8"))
            if STATE_FILE.exists()
            else {"started": [], "finished": {}, "analyzed": []}
        )

        if change is not None:
            change(state)
            STATE_FILE.write_text(json.dumps(state, indent=2), encoding="utf-8")

        return state
    finally:
        release("progress")


def load_state():
    return update_state()


def folders(name, summary, per_flight):
    data = EVAL_DIR / "data"
    result = [data / f"{name}_comparison" / summary]

    if per_flight is not None:
        result += [data / f"{name}_{wind}" / per_flight for wind in settings.WINDS]

    return result


def is_done(name, summary):
    return (EVAL_DIR / "data" / f"{name}_comparison" / summary / "results.json").is_file()


def run_experiment(model, name, key, script, environment, summary, per_flight):
    job = f"{model}/{key}"
    state = load_state()

    if job in state["started"]:
        # Ours and unfinished: clear what it left so it can start again.
        for folder in folders(name, summary, per_flight):
            if folder.exists():
                log(f"  removing partial {folder.relative_to(EVAL_DIR)}")
                shutil.rmtree(folder)
    else:
        leftover = [f for f in folders(name, summary, per_flight) if f.exists()]

        if leftover:
            raise SystemExit(
                f"{job}: {leftover[0]} exists without results.json and was not "
                "started by this script. Check it and delete it by hand."
            )

    update_state(lambda s: s["started"].append(job))

    log_file = LOG_DIR / f"{name}_{key}.log"
    log(f"  {key}: {script} {environment or ''} -> {log_file.name}")
    start = time.time()

    with open(log_file, "w", encoding="utf-8") as stream:
        result = subprocess.run(
            ["cmd", "/c", ISAAC_PYTHON, str(EVAL_DIR / script)],
            cwd=PROJECT_ROOT,
            env={**os.environ, settings.MODEL_VARIABLE: model, **environment},
            stdout=stream,
            stderr=subprocess.STDOUT,
        )

    minutes = (time.time() - start) / 60

    if result.returncode != 0 or not is_done(name, summary):
        raise SystemExit(
            f"{job} failed after {minutes:.0f} min (exit {result.returncode}); "
            f"see {log_file}. Run this script again to retry it."
        )

    def finish(s):
        if job in s["started"]:
            s["started"].remove(job)

        s["finished"][job] = round(minutes, 1)

    update_state(finish)
    log(f"  {key}: done in {minutes:.0f} min")


def run_analysis(model, name):
    if model in load_state()["analyzed"] or not acquire(f"{model}__analysis"):
        return

    try:
        analyze(model, name)
    finally:
        release(f"{model}__analysis")


def analyze(model, name):

    for script in ANALYSIS:
        log_file = LOG_DIR / f"{name}_analysis_{Path(script).stem}.log"

        with open(log_file, "w", encoding="utf-8") as stream:
            result = subprocess.run(
                [sys.executable, str(EVAL_DIR / script)],
                cwd=PROJECT_ROOT,
                env={**os.environ, settings.MODEL_VARIABLE: model,
                     "MPLBACKEND": "Agg"},
                stdout=stream,
                stderr=subprocess.STDOUT,
            )

        text = log_file.read_text(encoding="utf-8", errors="replace")

        if result.returncode == 0:
            log(f"  analysis {script}: ok")
        elif "exist" in text.splitlines()[-1].lower():
            # The analysis scripts never overwrite; earlier results stay.
            log(f"  analysis {script}: results already there, kept")
        else:
            log(f"  analysis {script}: FAILED, see {log_file.name}")

    update_state(lambda s: s["analyzed"].append(model))


def main():
    arguments = [a for a in sys.argv[1:] if not a.startswith("--")]
    dry_run = "--dry-run" in sys.argv
    models = arguments or list(settings.MODELS)

    for model in models:
        if model not in settings.MODELS:
            raise SystemExit(f"Unknown model {model!r}; choose from {', '.join(settings.MODELS)}")

    LOG_DIR.mkdir(parents=True, exist_ok=True)

    if arguments:
        # Models named on the command line: one after another, in that order.
        todo = [
            (model, settings.MODELS[model]["name"], *experiment)
            for model in models
            for experiment in EXPERIMENTS
            if not is_done(settings.MODELS[model]["name"], experiment[3])
        ]
    else:
        # Everything: SAC models first (fast), then TD-MPC2 (its planner is
        # slow); within each, experiment by experiment.
        todo = [
            (model, settings.MODELS[model]["name"], *experiment)
            for slow in (False, True)
            for experiment in EXPERIMENTS
            for model in models
            if (settings.MODELS[model]["algorithm"] == "tdmpc") == slow
            and not is_done(settings.MODELS[model]["name"], experiment[3])
        ]

    log(f"{len(todo)} experiment runs to do for {len(models)} models")

    for model, name, key, script, environment, summary, per_flight in todo:
        if dry_run:
            print(f"  would run {model}/{key}")
            continue

        # Another runner may have done or claimed it since the list was made.
        if is_done(name, summary):
            continue

        job = f"{model}__{key}"

        if not acquire(job):
            log(f"{model}/{key}: being run by another runner, skipped")
            continue

        try:
            log(f"{model}:")
            run_experiment(model, name, key, script, environment, summary, per_flight)
        finally:
            release(job)

    if dry_run:
        return

    for model in models:
        name = settings.MODELS[model]["name"]

        if all(is_done(name, experiment[3]) for experiment in EXPERIMENTS):
            log(f"{model}: analysis")
            run_analysis(model, name)

    log("all done")


if __name__ == "__main__":
    main()
