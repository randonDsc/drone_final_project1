"""Train and evaluate every reward-weight variant, one after another.

    /c/isaacsim/python.bat drone_code/sweep_path_sac.py

Takes no arguments: variants are in path_sac_config.PATH_SWEEP. Each is a separately
trained model in runs/flight_sac/<base_run_name>_<variant>/. A variant that already
has a final model is only evaluated again. To train them anew, set a new
base_run_name. Each variant is evaluated by Evaluation_Nate_New/eval_path_sac.py
into Evaluation_Nate_New/data/<base_run_name>_<variant>_comparison/; one that
already has those results is skipped.
"""
import os
import subprocess
import sys
from pathlib import Path

import path_sac_config


folder = Path(__file__).resolve().parent
project_dir = folder.parent
evaluation = project_dir / "Evaluation_Nate_New" / "eval_path_sac.py"
sweep = path_sac_config.PATH_SWEEP

for variant in sweep["variants"]:
    run_dir = (
        project_dir
        / path_sac_config.RUN_DIR
        / f"{sweep['base_run_name']}_{variant}"
    )

    environment = {
        **os.environ,
        path_sac_config.SWEEP_VARIANT_VARIABLE: variant,
    }

    results = (
        project_dir / "Evaluation_Nate_New" / "data"
        / f"{sweep['base_run_name']}_{variant}_comparison"
        / "01_overall_performance" / "full_v1" / "results.json"
    )
    scripts = []

    if not (run_dir / "final_model.zip").is_file():
        scripts.append(folder / "train_path_sac.py")

    if not results.is_file():
        scripts.append(evaluation)

    for script in scripts:
        print(f"Sweep {variant}: {script.name}", flush=True)

        result = subprocess.run(
            [sys.executable, str(script)],
            env=environment,
        )

        if result.returncode != 0:
            raise SystemExit(f"Sweep stopped: {script.name} failed for {variant}.")

print("Sweep finished.", flush=True)
