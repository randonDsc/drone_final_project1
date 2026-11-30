# Colin: training and evaluation notes

Detailed experiment notes, reproduction commands, and evaluation procedures.
Run all commands from the **repository root**, not from this `docs` folder.

**Current setup:** see [retraining with the new PID and wind](#colin-retraining-with-the-november-19-pid-and-wind-update).
The earlier sections preserve the history of the old PID experiments. Their
flight1/flight3 checkpoints and legacy adaptation commands require the matching
older code; they should not be used as current training instructions.

[Back to the main README](../README.md)

## Colin: task 2 wind-change evaluation

`drone_code/eval_wind_events.py` evaluates the existing **path-SAC** controller
while hovering: unchanged wind, 90/180-degree turns, and speed steps (2 to 6 m/s
and 6 to 2 m/s). Events occur at 5 seconds in a 20-second flight; gusts continue.
This is an evaluation experiment, not new training.

From PowerShell in the repository, verify PID first:

```powershell
& C:\isaacsim\python.bat -B drone_code/eval_wind_events.py --pid-only --seeds 410000 --output runs/wind_events/pid_check
```

For paired evaluation, obtain the group's path model and matching
`flight_contract.json` in its run folder, then run:

```powershell
& C:\isaacsim\python.bat -B drone_code/eval_wind_events.py --model runs/flight_sac/flight1/final_model.zip --seeds 410000 410001 410002 --output runs/wind_events/paired_check
```

Use a new output folder each time; existing results are never overwritten.
Add `--gui` to watch, or `--scenarios turn90` for one scenario. Outputs include
`manifest.json`, source snapshots, per-flight `flights.json`, and trajectory CSVs.
Recovery means error below 0.1 m for one continuous second after the largest
post-event error, sampled at 10 Hz. Missing recovery is null, not zero. Failed
flights remain flagged. These hover tests do not establish moving-route or
hardware performance; extend to routes after verifying this controlled test.

Pure regression checks (no simulator launch):

```powershell
& C:\isaacsim\python.bat -B -m unittest discover -s drone_code/tests -p test_wind_events.py -v
```


Task-2 startup avoids creating a temporary empty scene before loading the drone.
The published baseline remains in `runs/flight_sac/flight1/`; Colin's evaluation
outputs go under `runs/flight_sac/flight3/evaluation/`. This does **not** create a
new trained flight3 model. Flight4 and flight5 remain available for later runs.

Reproduce the paired three-seed pilot (use a fresh output folder):

```powershell
& C:\isaacsim\python.bat -u -B drone_code/eval_wind_events.py --seeds 410000 410001 410002 --output runs/flight_sac/flight3/evaluation/wind_events_baseline_02
& C:\isaacsim\python.bat -B drone_code/summarize_wind_events.py runs/flight_sac/flight3/evaluation/wind_events_baseline_02 --plot
```

The summary validates CSV timing, mean-wind schedules and recorded metrics before
writing `summary.csv`, `paired.csv`, and `error_over_time.png`. Negative paired
RMSE differences favor SAC. The plot shows individual flights and across-seed
means (no mean for groups with failures). Recovery is the conservative post-peak
measure above; `stayed_below_threshold` separately counts flights that never
exceeded 0.1 m after the event. Three seeds are a pilot, not a significance claim.


### New seeds and moving trajectories

The original pilot used seeds 410000-410002. The next batch uses 410003-410007;
repeated scenarios or controller runs do not create additional independent seeds.
Run hover first, then straight and waypoint routes (one simulator at a time):

```powershell
& C:\isaacsim\python.bat -u -B drone_code/eval_wind_events.py --seeds 410003 410004 410005 410006 410007 --output runs/flight_sac/flight3/evaluation/hover_new_seeds_02
& C:\isaacsim\python.bat -u -B drone_code/eval_wind_events.py --route straight --seeds 410003 410004 410005 410006 410007 --output runs/flight_sac/flight3/evaluation/straight_new_seeds_02
& C:\isaacsim\python.bat -u -B drone_code/eval_wind_events.py --route waypoints --seeds 410003 410004 410005 410006 410007 --output runs/flight_sac/flight3/evaluation/waypoints_new_seeds_02
```

Each command runs 50 flights: five seeds, five wind scenarios, two controllers.
These are 20-second observation windows; some routes finish and hold their final
position within that window, while longer routes may be truncated. They are not
full-route completion tests. Moving-route events occur 35% into the available
motion, with at least two seconds of follow-up, and must have reference speed
above 0.05 m/s. `--event-s` can override that timing if the target is moving then.
Hover retains its fixed 5-second event. Wind direction is world-relative.

The CSVs now include actual/target XYZ and reference speed. `reference_<seed>.json`
records path geometry, timing and event speed. The same source/model/PID are used
for both controllers. Summarize any completed folder using
`drone_code/summarize_wind_events.py <folder> --plot` as above. Plots are aligned
to event time (zero), and tables separately report moving-only RMSE so endpoint
hovering does not hide tracking error. Keep hover and each route type separate.


### Colin: mixed-wind SAC adaptation

`train_path_sac.py --wind-adaptation` continues the existing path SAC model and
matching replay buffer, preserving its PID, observations, rewards and learning
settings. Half the episodes are eligible for a random abrupt direction/speed
change; the remaining episodes retain original wind. Short episodes under four
seconds keep original wind. This is adaptation training, not evidence of an
improvement or a forgetting-prevention guarantee. The wind mixture is recorded
in `flight_contract.json` and per-launch configuration snapshots.

Initial 1,000-step pipeline pilot (only if flight3 has no model yet):

```powershell
& C:\isaacsim\python.bat -u -B drone_code/train_path_sac.py --wind-adaptation --additional-steps 1000 --run-name flight3 --resume-model C:\Users\colin\Downloads\runs\runs\flight_sac\flight1\final_model.zip
```

Continue flight3 after its pilot has finished; additional steps are beyond the
loaded checkpoint, not the lifetime total:

```powershell
& C:\isaacsim\python.bat -u -B drone_code/train_path_sac.py --wind-adaptation --additional-steps 10000 --run-name flight3 --resume-model runs/flight_sac/flight3/final_model.zip
```

A matching replay buffer is required. Ctrl+C is handled by the trainer and saves
`interrupted_model.zip` plus `interrupted_replay_buffer.pkl`; resume from that
model if it is newer. The trainer refuses to resume an older checkpoint over
newer results. Models and buffers are checkpointed every 500 decisions; two
checkpoint buffers are retained. Source flight1 is never overwritten. Training
logs are in `flight3/logs` and `flight3/tensorboard`; outputs remain git-ignored.
Evaluate the adapted model on separate seeds and original wind/route conditions
before claiming that more training improved performance.


For a training run started in the background, request a graceful stop from another
PowerShell terminal in this repository:

```powershell
New-Item -ItemType File runs/flight_sac/flight3/STOP_TRAINING
```

The trainer notices this on its next decision, ends learning and saves the final
model and replay buffer. Wait for the save message before closing processes.
Remove the marker only when you are ready to resume. A saved checkpoint after a
short pilot does not imply better performance; compare against the original model.

### Reusable model evaluation pipeline

Supply one or more compatible **path-SAC** checkpoints. Every model receives the
same suite, seeds and routes; PID is repeated to verify reproducibility. The first
model is the baseline for model-to-model comparisons. Hover SAC and PPO need their
own adapters and are not accepted by this pipeline.

Preview the standard suite (no simulation or output creation):

```powershell
& C:\isaacsim\python.bat -B drone_code/run_evaluation_suite.py --model original=runs/flight_sac/flight1/final_model.zip --model adapted=runs/flight_sac/flight3/final_model.zip --dry-run
```

Remove `--dry-run` to execute. The standard suite runs three routes, five wind
conditions and five fixed seeds: **150 flights per model**, including PID checks.
Outputs get a unique timestamp under `runs/benchmarks/`; checkpoints and contracts
are copied there so later training cannot change an experiment in progress.

For a quick pipeline check, add
`--suite drone_code/evaluation_suites/wind_smoke.json` (four flights per model).
This one-seed smoke test is not evidence of performance improvement.

The terminal prints each active batch and its log path. `status.json` records the
current batch. Each simulator shutdown is the end of that batch, not necessarily
the whole pipeline. After interruption, resume with the printed output folder:

```powershell
& C:\isaacsim\python.bat -B drone_code/run_evaluation_suite.py --resume runs/benchmarks/OUTPUT_FOLDER
```

Completed batches are validated and skipped; incomplete batches are preserved
under an interrupted name and rerun. Resume refuses changed source code or frozen
models. Use `--resume OUTPUT_FOLDER --report-only` to regenerate reports without
simulating, once all batches are complete.

Final outputs: `comparison.png`, `metrics.csv`, `paired_models.csv`,
`comparisons.csv` and `report.json`. Negative paired RMSE differences favor the
candidate over the first model. Inspect failures and recovery alongside RMSE;
bootstrap intervals are descriptive and per condition, with no multiple-test
adjustment. These are fixed-duration segments, not full-route completion tests.
To change routes, seeds or supported wind scenarios, copy and edit a suite JSON.
New event types still require implementation in the wind generator and validator.

### Colin: retraining with the November 19 PID and wind update

The default is now `colin_sac_new_pid_v1`: fresh standard SAC, actor/critics
`[256, 256]`, no continual backpropagation, new tuned PID and thrust envelope,
and the upstream 10–22 m/s swinging-wind curriculum. Old flight1/flight3
checkpoints remain unchanged and are incompatible with the new PID. The older
`--wind-adaptation` commands above describe the archived pre-merge workflow;
this trainer now uses named presets instead.

```powershell
# Initial learning pilot; this passes the 5,000-step SAC warm-up.
& C:\isaacsim\python.bat -u -B drone_code/train_path_sac.py --train-run colin_sac_new_pid_v1 --steps 5500

# After the pilot completes: resume to 1.5 million total steps.
& C:\isaacsim\python.bat -u -B drone_code/train_path_sac.py --train-run colin_sac_new_pid_v1 --resume --steps 1500000
```

Do not run both commands concurrently. Models, buffers and logs are in
`runs/flight_sac/colin_sac_new_pid_v1/`. A `STOP_TRAINING` file in that run folder
requests a graceful save and stop; remove it before resuming. Checkpoints save
every 10,000 steps. The policy contract now includes thrust-envelope settings.
Explicit wind-event tests remain available, but their legacy 2–6 m/s mean steps
are not a benchmark of the full new training wind range. New checkpoints require
new benchmark folders; retain old reports as results of the old controller.

## Live comparison camera and flight traces

Use a saved checkpoint from the new PID run. GUI evaluations still run PID first,
then SAC with the same wind/seed; they do not simulate two drones simultaneously.
`--compare-trace` overlays the recorded PID path in orange during the SAC flight.
The planned route is green; the live flown trace is blue to red by error, with a
yellow reference marker. This spatial overlay is not a time-synchronized replay.

```powershell
$model = "runs/flight_sac/colin_sac_new_pid_v1/checkpoints/flight_sac_80000_steps.zip"
$stamp = Get-Date -Format "yyyyMMdd_HHmmss"
& C:\isaacsim\python.bat -u -B drone_code/eval_wind_events.py `
  --model $model --route waypoints --scenarios turn180 speed_up --seeds 460000 `
  --gui --camera follow --camera-distance 5 --view-speed 1 --compare-trace `
  --output "runs/benchmarks/watch_$stamp"
```

`--camera follow` keeps the drone centered from an elevated diagonal angle.
`--camera route` uses a fixed overview sized to the complete reference path;
`--camera manual` leaves viewport control to you. Camera distance is in meters.
`--view-speed 1` limits playback to real time, `.5` to half speed, and `0` removes
pacing. It cannot accelerate a slow simulation. Rendering may compete with
training for GPU resources. No MP4 is saved automatically; use a screen recorder
for video. CSVs retain actual/target XYZ for quantitative comparisons.

These event tests still use the moderate legacy wind steps. Evaluate the new
10–22 m/s swinging-wind profiles separately before claiming training-range
robustness, and distinguish wind speed changes from commanded flight speed.

## Controlled SAC entropy experiment (November 30)

Similar training-error curves do not establish incorrect SAC. Wind and route
curricula change together; compare checkpoints on fixed conditions. Alpha weights
entropy in the objective and is not entropy itself. It need not decrease
monotonically. The completed Colin run's logged alpha fell to about 0.000278 and
later reached about 0.004744; this alone does not establish exploration collapse.

Two isolated fresh presets retain PID, observations, rewards, wind curriculum,
network, and seed 730001. `colin_sac_entropy_control` uses target entropy -4;
`colin_sac_entropy_target2` changes only that target to -2, requesting higher
normalized-action differential entropy. Neither uses CBP or an entropy floor.
Existing default presets and checkpoints are unchanged.

Start with learning-enabled 5,500-step pilots, sequentially:

```powershell
& C:\isaacsim\python.bat -u -B drone_code/train_path_sac.py --train-run colin_sac_entropy_control --steps 5500
& C:\isaacsim\python.bat -u -B drone_code/train_path_sac.py --train-run colin_sac_entropy_target2 --steps 5500
```

After checking both pilots, use each command with `--resume --steps 100000` for
an equal-budget initial screen. This only covers the first curriculum stage.
Continue both to the same later milestones to assess harder conditions; do not
compare a 100k candidate against a 1.5M control as evidence of a tuning effect.
Independent training seeds are required before generalizing a promising result.

At checkpoint intervals, training now logs sampled replay-state policy entropy,
target entropy, their difference, pre-squash Gaussian standard deviation and the
fraction of sampled normalized actions near their bounds. NumPy/Torch RNG state
is restored after probing. Entropy can be negative for continuous distributions;
action-boundary fraction differs from physical motor saturation. These fields
appear at the next normal SB3 logger flush. No historical entropy values can be
reconstructed from alpha alone.

Plot a run without starting the simulator (choose an unused output directory):

```powershell
& C:\isaacsim\python.bat -B drone_code/plot_sac_diagnostics.py runs/flight_sac/colin_sac_new_pid_v1 --output runs/diagnostics/colin_new_plot
```

A completed historical audit is in `runs/diagnostics/colin_entropy_audit_20261130`.
The plotter stitches resumed CSV logs, removing superseded tails, and marks
observed stage changes. Training position error is not fixed-task evaluation RMSE.

At matched budgets, compare both models using `run_evaluation_suite.py` with two
`--model NAME=PATH` arguments. Evaluate deterministic tracking, failures and
recovery on matched seeds. The existing suite covers moderate wind events only;
stronger curriculum-range evaluation is still needed. Do not tune toward a desired
curve shape or claim improvement before these evaluations.

References: https://spinningup.openai.com/en/latest/algorithms/sac.html and
https://stable-baselines3.readthedocs.io/en/master/modules/sac.html.
