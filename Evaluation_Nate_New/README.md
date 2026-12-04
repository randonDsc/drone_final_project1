# Drone Flight Evaluation — Nate

**DSC 180A Capstone | D17 Drone Control | Quarter 1**

## 1. Project Overview

This evaluation module investigates the performance of a PID controller with and without Soft Actor-Critic (SAC) residual correction in Isaac Sim.

The main objective is to understand whether SAC improves drone stability, tracking accuracy, and disturbance recovery under different wind conditions.

The evaluation focuses on five research questions:

- Does SAC reduce trajectory tracking errors?
- How does SAC affect recovery after a sudden wind gust?
- How does SAC perform around sharp turns?
- How does performance change under headwind, tailwind, and crosswind?
- How does SAC interact with the PID controller's integral terms?

All evaluation scripts are maintained separately from the original drone implementation.

This is the team's main evaluation. It replaced `drone_code/eval_path_sac.py` and
`drone_code/eval_path_tdmpc.py`: experiment 01 below is that full evaluation.

## How to Evaluate a Model

Everything is driven by one file, `nate_eval_settings.py`:

1. **Choose the model.** Edit `EVAL`: `name` (folder prefix), `title` (figure titles),
   `algorithm` (`"sac"`, `"tdmpc"`, or `"ppo"` for a stable-baselines3 PPO model checked
   against the `ppo_contract.json` next to it, such as Claire's), `run_name` (its `TRAIN_RUNS` entry, which sets the
   model's observation and residual limits) and `model` (a file, or `None` for the run's
   final model). `EXAMPLES` has ready entries for cbp_plan and a TD-MPC2 run.
2. **Fly the experiments**, from the project root with Isaac Sim's Python:

   ```powershell
   & C:\isaacsim\python.bat Evaluation_Nate_New\eval_path_sac.py             # 01 full evaluation
   & C:\isaacsim\python.bat Evaluation_Nate_New\eval_timeseries.py           # 02
   $env:NATE_GUST_SPEED = "2.0"; & C:\isaacsim\python.bat Evaluation_Nate_New\eval_gust_recovery.py
   $env:NATE_GUST_SPEED = "0";   & C:\isaacsim\python.bat Evaluation_Nate_New\eval_gust_recovery.py   # 03 control
   & C:\isaacsim\python.bat Evaluation_Nate_New\eval_sharp_turn_recovery.py  # 04
   foreach ($d in "headwind", "tailwind", "crosswind") {
       $env:NATE_WIND_DIRECTION = $d; & C:\isaacsim\python.bat Evaluation_Nate_New\eval_wind_direction.py   # 05
   }
   $env:NATE_WIND_DIRECTION = "crosswind"
   & C:\isaacsim\python.bat Evaluation_Nate_New\eval_sac_correction.py       # 06
   ```

3. **Make the figures and metrics** with plain Python: `plot_new_sac_comparison.py`,
   `plot_timeseries.py`, `analyze_gust_recovery.py`, `analyze_sharp_turn_recovery.py`,
   `analyze_wind_direction.py`, `analyze_sac_correction.py`.

Results go to `data/<name>_comparison/`, `data/<name>_old_wind/`, `data/<name>_new_wind/`
and `figures/<name>_*/`, so each model keeps its own folders. An experiment never
overwrites results: delete its folder to run it again. Experiments 02-06 fly the two
profiles in `WINDS`; experiment 01 flies every profile. `nate_common.py` holds what the
eval scripts share (model loading, environment, folders).

## 2. Model and Experimental Configuration

### SAC Model

- Model: New SAC Flight1
- Policy: Soft Actor-Critic
- Simulator: NVIDIA Isaac Sim
- Controllers: PID-only and PID+SAC
- Evaluation seeds: 300000–300009
- Physics frequency: 120 Hz
- SAC decision frequency: 10 Hz
- Rotor correction fraction: 0.1 when these results were produced; main now uses 0.11 (a looser startup check only, it does not change the model or its limits)

### Residual Correction Limits

| Component | Limit |
|---|---:|
| Thrust | 3.0 N |
| Roll torque | 0.3 N·m |
| Pitch torque | 0.3 N·m |
| Yaw torque | 0.1 N·m |

### Wind Conditions

| Condition | Configuration | Mean Wind Speed |
|---|---|---|
| Old Wind | training_range | 2–7 m/s |
| New Wind | gusty_top | 18–22 m/s |

Old Wind and New Wind refer to evaluation wind profiles, not different SAC models. All experiments in this folder use New SAC Flight1 when SAC is enabled.

Historical Old SAC experiments are maintained separately.

## 3. Evaluation Progress

| Experiment | Formal Flights | Status |
|---|---:|---|
| Overall Performance | 240 | Completed |
| Position Error Over Time | 40 | Completed |
| Gust Recovery | 80 | Completed |
| Sharp Turn Recovery | 40 | Completed |
| Wind Direction Analysis | 120 | Completed |
| SAC Correction and PID Integral | 40 | Completed |
| **Total** | **560** | **Completed** |

The evaluation produced:

- 560 formal flight runs
- 387 original and derived data files in the data directory
- 43 evaluation figures
- 18 Python scripts
- 15 selected CSV files for statistical analysis and team handoff

Repeated diagnostic runs are included in the flight count but should not be treated as independent experimental observations.

## 4. Directory Structure

```text
Evaluation_Nate_New/
│
├── README.md
│
├── data/
│   ├── new_sac_flight1_old_wind/
│   ├── new_sac_flight1_new_wind/
│   └── new_sac_flight1_comparison/
│
├── figures/
│   ├── new_sac_flight1_old_wind/
│   ├── new_sac_flight1_new_wind/
│   └── new_sac_flight1_comparison/
│
├── handoff_alan_v1/
│
├── nate_eval_settings.py
├── nate_common.py
├── eval_path_sac.py
├── eval_timeseries.py
├── eval_gust_recovery.py
├── eval_sharp_turn_recovery.py
├── eval_wind_direction.py
├── eval_sac_correction.py
│
├── export_timeseries.py
├── export_gust_timeseries.py
├── export_turn_timeseries.py
├── export_wind_timeseries.py
├── export_correction_timeseries.py
│
├── plot_new_sac_comparison.py
├── plot_timeseries.py
├── analyze_gust_recovery.py
├── analyze_sharp_turn_recovery.py
├── analyze_wind_direction.py
└── analyze_sac_correction.py
```

### Main Directories

| Directory | Description |
|---|---|
| data/ | Original simulation outputs, time-series records, and derived evaluation metrics |
| figures/ | Generated plots and visual comparisons |
| handoff_alan_v1/ | Selected seed-level and aggregated CSV files for statistical analysis |
| new_sac_flight1_old_wind/ | New SAC Flight1 evaluation under Old Wind |
| new_sac_flight1_new_wind/ | New SAC Flight1 evaluation under New Wind |
| new_sac_flight1_comparison/ | Combined results and comparisons across wind conditions |

## 5. Experiment Subdirectories

The data and figures directories are organized according to the following experiment categories. Not every category exists in every parent directory.

### 00_smoke_test

Initial validation runs used to confirm model loading, simulator compatibility, and the evaluation pipeline.

Smoke-test results are excluded from the 560 formal flight count.

### 01_overall_performance

The full evaluation of one model (`eval_path_sac.py`): six open-scene flight scenarios
(hover, straight, turns, altitude, circle, figure eight) and the Dijkstra route in the
warehouse, each in every wind profile of `path_sac_config.EVAL_WIND_PROFILES` (8), on ten
seeds: 560 flights per controller. Results go to
`data/<name>_comparison/01_overall_performance/full_v1/`.

New SAC Flight1's results here are the earlier, smaller version: the six open-scene
scenarios in Old Wind and New Wind only (120 flights per wind condition), in
`data/new_sac_flight1_old_wind/` and `data/new_sac_flight1_new_wind/`
`.../01_overall_performance/official_10seeds_v1/`. `plot_new_sac_comparison.py` reads
`full_v1` when it exists and these folders otherwise.

Important files:

| File | Description |
|---|---|
| flights.csv | Individual flight results |
| summary.csv | Aggregated performance metrics |
| flights_open.json | Open-scene flight records |
| results.json | Evaluation results in JSON format |

### 02_position_error_over_time

Evaluates position tracking error throughout hover flights.

Time-series data are recorded at the SAC decision frequency.

The experiment includes individual seed comparisons and mean position error curves across ten seeds.

Standard deviation bands describe variation across seeds rather than confidence intervals.

### 03_gust_recovery

Evaluates the response to a controlled additional wind gust.

Experimental settings:

- Additional wind: +2 m/s in the global X direction
- Gust start: 2.0 seconds
- Gust end: 2.5 seconds
- Matched no-added-gust control flights
- Fixed background mean wind direction
- Background turbulence retained

The additional error is defined as the absolute difference between the scalar position errors of the gust flight and its matched control flight.

It is not the spatial distance between the two drone trajectories.

Recovery is evaluated using a 0.01 m additional-error threshold.

Important analysis files include:

- paired_timeseries.csv
- recovery_metrics.csv
- all_recovery_metrics.csv
- recovery_summary.csv

### 04_sharp_turn_recovery

Evaluates tracking performance around the sharpest reference trajectory turn.

The turn event is selected using the maximum geometric curvature of the reference path.

All flights are aligned to the selected event at time zero.

Analysis settings:

- Pre-turn window: −2 to 0 seconds
- Post-turn window: 0 to 5 seconds
- Peak error window: 0 to 2 seconds
- Recovery threshold: 0.1 m
- Minimum sustained recovery duration: 1 second

The analysis uses linear interpolation to align flights on a common time grid without extrapolation.

Important analysis files include:

- aligned_timeseries.csv
- turn_recovery_metrics.csv
- all_turn_metrics.csv
- turn_recovery_summary.csv

### 05_wind_direction

Evaluates straight-line flight under three controlled mean wind directions:

| Direction | Angle Relative to Reference Flight Direction |
|---|---:|
| Headwind | 180 degrees |
| Tailwind | 0 degrees |
| Crosswind | 90 degrees |

The sampled mean wind speed is preserved across matched experiments. Mean wind rotation and OU direction swing are disabled, while background turbulence remains active.

Each direction contains 40 flights across the two wind conditions.

Important analysis files include:

- wind_direction_summary.csv
- wind_direction_seed_metrics.csv
- wind_direction_paired_metrics.csv
- wind_direction_comparison.csv

### 06_sac_correction

Investigates how SAC residual correction interacts with the PID controller.

The experiment focuses on crosswind and records:

- Normalized SAC action magnitude
- Thrust correction
- Roll, pitch, and yaw torque corrections
- Horizontal PID integral
- Vertical PID integral
- Attitude PID integral
- Horizontal integral projected against the mean wind direction
- SAC torque and PID attitude integral correlations

Important analysis files include:

- sac_correction_seed_metrics.csv
- sac_correction_summary.csv
- sac_pid_torque_correlations.csv

### 07_statistics

Alan's paired statistics (ported from branch `alan/mujoco`, `analysis/`), run on experiment 01's flights. No new flights: `analyze_statistics.py` pairs each model flight with the baseline's flight on the same route, wind and seed (PID only by default, or another model) and gives, per route × wind:

- the mean paired difference with a pointwise 95% BCa bootstrap interval
- two-sided Wilcoxon signed-rank and exact sign tests, Holm-adjusted per wind (7 routes) and, as a sensitivity column, over all 56 conditions
- exact McNemar tests for completion, failure and collision
- the same RMSE comparison over pairs where neither flight failed and both were equally long
- seed-block benchmarks (all flights, open air, Dijkstra, each wind, light and strong wind), which average within each seed and resample the 10 seeds

Before any statistics, the script checks that everything is main's current setup and stops otherwise:
- Each model's flight contract must match main's settings for its run, both the policy (PID gains, residual limits) and the training (wind curriculum, reward, failure limits).
- The routes, wind profiles and seeds must be main's, and every flight's mean wind must lie inside its profile's range.
- Every PID-only flight must be identical across all evaluated models. PID-only flights depend only on the setup, not on the model, so data flown with an older PID or wind would differ.

Settings are `STATISTICS` in `nate_eval_settings.py`; set `NATE_STATS_BASELINE=pid` or a model name to change the baseline for one command. Results: `data/<name>_comparison/07_statistics/vs_<baseline>_v1/`, figures in `figures/<name>_comparison/07_statistics/vs_<baseline>/`. Methods: `nate_statistics.py`. Tests: `drone_code/tests/test_statistics.py`.

With 10 seeds, the smallest possible exact p is 2/2^10 = 0.00195. So a single Holm family over all 56 conditions (threshold 0.05/56 = 0.00089) can never reject anything, and the 13 seed-block benchmarks can at best reach a Holm-adjusted p of 0.025.

## 6. Python Script Reference

### Evaluation Scripts

| Script | Purpose |
|---|---|
| eval_path_sac.py | The full evaluation: every scenario, wind profile and the Dijkstra route |
| eval_timeseries.py | Records position error and residual action over time |
| eval_gust_recovery.py | Runs matched gust and no-added-gust experiments |
| eval_sharp_turn_recovery.py | Records tracking performance around sharp turns |
| eval_wind_direction.py | Evaluates headwind, tailwind, and crosswind |
| eval_sac_correction.py | Records SAC corrections and PID integral terms |

### Data Export Scripts

| Script | Purpose |
|---|---|
| export_timeseries.py | Exports basic flight time-series data |
| export_gust_timeseries.py | Exports gust-related time-series data |
| export_turn_timeseries.py | Exports turn-event and relative-time data |
| export_wind_timeseries.py | Exports wind speed, direction, and angle data |
| export_correction_timeseries.py | Exports SAC correction and PID integral data |

### Analysis and Visualization Scripts

| Script | Purpose |
|---|---|
| plot_new_sac_comparison.py | Generates overall performance comparison figures |
| plot_timeseries.py | Generates individual and averaged position error curves |
| analyze_gust_recovery.py | Calculates additional error and gust recovery metrics |
| analyze_sharp_turn_recovery.py | Calculates turn-event tracking and recovery metrics |
| analyze_wind_direction.py | Compares performance across wind directions |
| analyze_sac_correction.py | Analyzes SAC correction magnitude and PID integral relationships |
| analyze_statistics.py | Paired statistics on experiment 01 (Alan's methods; see 07_statistics) |

### Configuration

| Script | Purpose |
|---|---|
| nate_eval_settings.py | What is evaluated: the model (`EVAL`) and the two winds of experiments 02-06 (`WINDS`) and the statistics settings (`STATISTICS`). Everything else (PID, residual limits, wind profiles, seeds) comes from main's `drone_code/path_sac_config.py` |
| nate_common.py | Shared by the eval scripts: loads and checks the model, builds the environment with the run's observation and limits, and names the output folders |

## 7. Evaluation Metrics

| Metric | Definition |
|---|---|
| Position Error | Euclidean distance between actual and reference position |
| Position RMSE | Root mean square of position errors during a flight |
| Peak Error | Maximum position error within the specified observation window |
| Additional Gust Error | Absolute difference between matched gust and control scalar position errors |
| Completion Rate | Proportion of flights satisfying the configured completion criteria |
| Failure Rate | Proportion of flights terminated by a failure condition |
| Recovery Time | Time from the detected peak until sustained recovery |
| SAC Action Norm | Magnitude of the normalized SAC action vector |
| PID XY Integral Norm | Magnitude of the horizontal PID integral contribution |
| Against-wind Integral | Horizontal PID integral projected opposite the mean wind direction |

Completion and failure are separate outcomes. A flight that does not fail may still fail to satisfy the completion criteria.

Recovery requires remaining below the specified threshold through the analysis observation window, with at least one second of sustained recovery.

## 8. Main Experimental Results

### 8.1 Overall Performance

Under Old Wind, PID-only generally provides better tracking accuracy.

Under New Wind, PID+SAC reduces position RMSE across all six evaluated open-scene scenarios. The average reduction across the six scenarios is approximately 37%.

### 8.2 Hover Position Error

| Wind Condition | PID-only RMSE | PID+SAC RMSE | Effect of SAC |
|---|---:|---:|---|
| Old Wind | 0.046 m | 0.067 m | 45.7% increase |
| New Wind | 0.662 m | 0.457 m | 31.0% reduction |

SAC improves hover tracking under strong wind but introduces additional tracking error under weak wind.

### 8.3 Gust Recovery

| Wind Condition | PID-only Peak Additional Error | PID+SAC Peak Additional Error | Reduction |
|---|---:|---:|---:|
| Old Wind | 0.0191 m | 0.0109 m | 43.0% |
| New Wind | 0.0777 m | 0.0530 m | 31.8% |

Under New Wind, eight SAC-assisted flights achieved sustained gust recovery compared with five PID-only flights.

### 8.4 Sharp Turn Recovery

| Wind Condition | PID-only Peak Error | PID+SAC Peak Error | Effect of SAC |
|---|---:|---:|---|
| Old Wind | 0.0421 m | 0.0867 m | 106.1% increase |
| New Wind | 0.7548 m | 0.4196 m | 44.4% reduction |

Although SAC reduces sharp turn tracking error under strong wind, neither controller achieves the sustained 0.1 m recovery threshold within the selected observation window.

### 8.5 Wind Direction Analysis

| Wind Condition | Direction | PID-only RMSE | PID+SAC RMSE | Effect of SAC |
|---|---|---:|---:|---|
| Old Wind | Headwind | 0.0388 | 0.0743 | 91.7% increase |
| Old Wind | Tailwind | 0.0294 | 0.0654 | 123.0% increase |
| Old Wind | Crosswind | 0.0333 | 0.0674 | 102.2% increase |
| New Wind | Headwind | 0.5749 | 0.3868 | 32.7% reduction |
| New Wind | Tailwind | 0.8035 | 0.4742 | 41.0% reduction |
| New Wind | Crosswind | 0.6344 | 0.3803 | 40.1% reduction |

All RMSE values are measured in meters.

Under New Wind, SAC reduces the observed failure count from four to zero across the 30 matched wind direction experiments.

However, the SAC-assisted completion rate remains 20%.

### 8.6 SAC Correction and PID Integral

| Metric | Old Wind PID | Old Wind SAC | New Wind PID | New Wind SAC |
|---|---:|---:|---:|---:|
| Mean SAC Action Norm | 0 | 0.858 | 0 | 1.130 |
| Horizontal PID Integral | 0.245 | 0.426 | 3.245 | 3.082 |
| Against-wind Integral | 0.235 | 0.073 | 3.201 | 3.039 |
| Absolute Height Integral | 0.043 | 1.621 | 0.309 | 1.021 |

Under strong wind, SAC uses larger normalized correction actions and slightly reduces the average horizontal PID integral contribution.

Under weak wind, SAC increases the horizontal integral contribution.

SAC yaw torque correction and PID yaw integral show negative average correlations of approximately −0.282 under Old Wind and −0.243 under New Wind.

These findings suggest possible interaction and compensation between the two controllers, but do not establish a causal mechanism.

## 9. Figure Reference

| Figure Number | Content |
|---|---|
| 01–06 | Overall performance, RMSE, and flight outcomes |
| 07–09 | Position error over time |
| 10–12 | Gust recovery and peak additional error |
| 13–15 | Sharp turn recovery |
| 16–19 | Wind direction comparisons |
| 20–23 | SAC correction and PID integral analysis |
| 24 | SAC action magnitude versus mean wind speed |

Recommended figures for the final report:

- Figure 09: Mean position error with standard deviation
- Figure 11: Mean additional gust error
- Figure 12: Peak additional gust error
- Figure 14: Event-aligned sharp turn error
- Figure 16: RMSE by wind direction
- Figure 18: Completion and failure rates
- Figure 22: Paired PID integral comparison
- Figure 24: SAC action magnitude versus wind speed

## 10. Reproduction Guide

### Requirements

- Compatible NVIDIA Isaac Sim installation
- Original team drone_code directory
- Python environment with NumPy, Pandas, and Matplotlib
- Compatible Stable-Baselines3 installation
- New SAC Flight1 model and flight contract

### Expected Model Location

The evaluation configuration currently expects the run's final model (`"model": None`):

```text
runs/
└── flight_sac/
    └── flight1/
        ├── final_model.zip
        └── flight_contract.json
```

The model directory is relative to the project root and is separate from Evaluation_Nate_New. `runs/` is not in git, so download it first.

The trained model is available from the team's Hugging Face repository:

https://huggingface.co/capstone2026d17A/Iris_drone_residual_correction_SAC

Use the Flight1 model and its corresponding contract. Model-specific settings must match the saved policy contract.

### Running Evaluation Scripts

Run the scripts from the project root using the Isaac Sim Python launcher.

Example:

```powershell
& "<Isaac Sim installation>\python.bat" `
    "Evaluation_Nate_New\eval_timeseries.py"
```

Gust experiments use the environment variable NATE_GUST_SPEED.

Wind direction experiments use NATE_WIND_DIRECTION with headwind, tailwind, or crosswind.

The SAC correction experiment was evaluated using crosswind.

### Running Analysis Scripts

Analysis scripts can be executed using a standard Python environment with the required analysis packages.

Example:

```powershell
python Evaluation_Nate_New/analyze_wind_direction.py
```

Existing results are already included in the data and figures directories. Running the simulation is not necessary to inspect the completed experiments.

To evaluate another model, follow "How to Evaluate a Model" above: only `nate_eval_settings.py` changes. Existing results are never overwritten.

## 11. Statistical Analysis Handoff

The statistics now run in the pipeline: see 07_statistics above. The original handoff is kept below.

The handoff_alan_v1 directory contains 15 selected CSV files, including individual flight records, paired seed-level metrics, and aggregated summaries.

It is intended to support:

- Paired controller comparisons
- Confidence interval estimation
- Wilcoxon signed-rank tests
- Effect size estimation
- Failure and completion analysis

Match observations by seed, scenario, wind condition, and applicable experimental condition.

Repeated diagnostic flights should not be counted as independent observations.

See the README inside handoff_alan_v1 for further details.

## 12. Limitations

- Evaluation is limited to simulation.
- Only ten evaluation seeds are used.
- The current evaluation focuses on New SAC Flight1.
- Strong-wind completion rates remain low despite improvements in tracking accuracy.
- Some failed flights have shorter observation periods.
- Recovery time averages include recovered flights only.
- Gust recovery measures differences in scalar tracking error rather than spatial displacement between trajectories.
- Sharp turn experiments do not include a matched no-turn control.
- Wind direction experiments use fixed mean wind directions and one crosswind orientation.
- SAC correction diagnostics are limited to crosswind.
- Two separate wind speed ranges do not establish a continuous relationship between wind speed and SAC action magnitude.
- Roll and pitch integral correlations are undefined when the corresponding integral terms are constant.
- Correlation does not establish causation.
- Statistical significance testing is not included in the current evaluation conclusions.

## 13. Conclusion

The evaluation demonstrates that SAC residual correction is particularly useful under strong wind disturbances.

Across multiple flight scenarios, gust events, sharp turns, and wind directions, SAC reduces tracking error under strong wind. However, under weak wind, the baseline PID controller generally provides better tracking accuracy.

The controller diagnostics suggest that SAC changes the distribution of corrective effort within the combined control system.

Future work should investigate adaptive residual correction, additional SAC models, dynamic wind direction changes, statistical significance, and improved strong-wind completion rates.

---

**Author:** Nate

**Course:** DSC 180A

**Domain:** D17 — Drone Control

**Project Phase:** Quarter 1 Evaluation

**Status:** Core individual evaluation completed.