# Improving Flying Stability of Traditional PID Controller Under Adverse Weather Condition using Residual Reinforcement Learning

Po-Chen Lin, Cheng-I Lin, Colin Tran, Haoshuo Bi, and Claire Tu · UCSD DSC 180A Capstone · Advised by Tauhidur Rahman

## Notes for reading the GitHub repo

Our project uses sensors, Isaac Sim, and drones, and most of us had never worked with any of them before. So in the
first few weeks we each worked on our own, in parallel, until everyone understood how the pieces work and how to use
Isaac Sim. Only later did we combine everything into one training and evaluation pipeline on `main`. The other
branches hold each member's earlier approach, so GitHub's contribution counts do not show who did what.

Full repository with all branches: https://github.com/randonDsc/drone_final_project1

---

## 1. Overview

A quadrotor flown by a classic cascaded **PID controller** drifts and overshoots in strong, gusting wind. We keep the
PID controller unchanged and train a reinforcement-learning policy to add a small, bounded **residual** correction on
top of it:

```
u = u_PID + Δu,     Δu = a ⊙ limits,   a ∈ [-1, 1]^4
```

`u` is the 4-value command `[total thrust, roll torque, pitch torque, yaw torque]`. The PID runs at 120 Hz. The policy
decides at 10 Hz, and each correction is held for 12 physics steps. An action of 0 is pure PID.

Everything runs in **NVIDIA Isaac Sim 6.1 (PhysX)**, with our own motor, wind, and drag model on top:

```
USD scene → occupancy grid → 3D Dijkstra path → timed reference (p, v, a)
         → PID controller (+ learned residual) → motor mixer → rotor forces
         → gusting, swinging wind + drag at 10 points → PhysX rigid-body physics
```

The four controllers in the report:

| Controller | Learner | What is different | Trained by |
| --- | --- | --- | --- |
| **PID only** | none | pole-placement cascaded PID with thrust envelope (the baseline) | — |
| **flight1** | SAC | the base residual setup: 128-value observation, limits 3 N / 0.3 / 0.3 / 0.1 N·m | `train_path_sac.py` |
| **flight1_entfloor_dist_rp** | SAC | flight1 plus an entropy floor (α ≥ 0.003), a disturbance-force observation (140 values), roll and pitch limits raised to 0.45 N·m, yaw cut to 0.05 N·m, and 2M steps | `train_path_sac.py` |
| **tdmpc_plan** (1.6M checkpoint) | TD-MPC2 | model-based planner (MPPI) on entfloor_dist_rp's task, plus Dijkstra routes in training | `train_path_tdmpc.py` |
| **ppo_newpid_s0_1p5m** | PPO | Claire's residual PPO, with her own smaller limits | `train_path_ppo.py` (trained on her branch `claire/drone-simulation`) |

All learners use the same environment, reward, failure limits, and wind curriculum (10 → 22 m/s mean wind).

---

## 2. Results to expect

Experiment 01 of the evaluation (`Evaluation_Nate_New/eval_path_sac.py`): 7 routes (hover, straight, turns,
altitude, circle, figure-eight, and a Dijkstra route through the warehouse) × 10 fixed seeds per wind profile. Every
controller flies the same routes, starts, and wind on each seed. Means over the 70 flights per wind:

| Controller | Light wind `training_range` (2–7 m/s): RMSE / completed / failed | Strong wind `gusty_top` (18–22 m/s): RMSE / completed / failed |
| --- | --- | --- |
| PID only | 0.042 m / 100% / 0% | 0.637 m / 0% / 21% |
| PID + SAC flight1 | 0.085 m / 100% / 0% | 0.421 m / 4% / 10% |
| PID + SAC entfloor_dist_rp | 0.089 m / 100% / 0% | **0.384 m** / **13%** / 11% |
| PID + TD-MPC2 (tdmpc_plan, 1.6M) | 0.087 m / 100% / 0% | **0.384 m** / 10% / 11% |
| PID + PPO (Claire) | 0.047 m / 100% / 0% | 0.549 m / 0% / 16% |

In light wind the PID alone is already accurate, and the residual adds a little error. In strong wind every learned
residual reduces the error and the failures, and the larger-limit models help most. The other experiments (02–07:
error over time, gust and sharp-turn recovery, wind direction, residual vs. PID integrals, paired statistics) are
described in [`Evaluation_Nate_New/README.md`](Evaluation_Nate_New/README.md).

> Isaac Sim's GPU physics is not bit-for-bit deterministic across machines. Expect small differences in the numbers;
> the trends should match.

---

## 3. Software dependencies

| Item | Version used |
| --- | --- |
| OS | Windows 11 Pro |
| GPU | NVIDIA RTX GPU supported by Isaac Sim |
| Simulator | **NVIDIA Isaac Sim 6.1.0**, standalone install at `C:\isaacsim` ([download](https://docs.isaacsim.omniverse.nvidia.com/)) |
| Simulation Python | **3.12**, bundled with Isaac Sim (`C:\isaacsim\python.bat`). Adds stable-baselines3 2.9.0, gymnasium 1.4.0 and tensorboard; torch 2.11.0 + CUDA 12.8 and numpy 2.3.1 come with Isaac Sim |
| Analysis Python | a normal Python 3.12 with numpy 2.5.3, pandas 3.0.5, scipy 1.18.1, matplotlib 3.10.0 (Isaac Sim's Python has no pandas), and huggingface_hub for the `hf` download command |

Isaac Sim brings its own Python, so there is no conda environment or Docker image: the RL packages are installed into
Isaac Sim's Python, and the analysis packages into any other Python 3.12 (a venv or conda environment works too).

```powershell
# 1. Get the code
git clone https://github.com/randonDsc/drone_final_project1
cd drone_final_project1

# 2. RL packages into Isaac Sim's Python
& C:\isaacsim\python.bat -m pip install stable-baselines3==2.9.0 gymnasium==1.4.0 tensorboard

# 3. Analysis and download packages into your normal Python
python -m pip install numpy==2.5.3 pandas==3.0.5 scipy==1.18.1 matplotlib==3.10.0 huggingface_hub
```

If Isaac Sim is installed somewhere else, replace `C:\isaacsim` in the commands, and in `ISAAC_PYTHON` at the top of
`Evaluation_Nate_New/run_all_models.py`.

**Run every command from the project root.** None of the scripts take command-line arguments (except
`run_all_models.py`); they read their settings from the config files described in Section 7.

---

## 4. Data: access and storage

The project has no external dataset: every flight is generated in the simulator. What you need is the simulation
assets, which are in git, and our trained models, which are on Hugging Face. Everything the scripts produce is written
inside the project folder and is not in git.

| Data | Where to get it | Where it is stored |
| --- | --- | --- |
| Drone and scenes (Iris quadrotor, warehouse, forest) | in git | `sim_asset/`, `sim_scene/` |
| NVIDIA assets referenced by the scenes (e.g. the LiDAR model) | downloaded by Isaac Sim from NVIDIA's asset server on first run (needs internet) | Isaac Sim's cache |
| Pre-planned Dijkstra training routes | in git | `drone_code/route_bank.json` |
| SAC and TD-MPC2 models (flight1, flight1_entfloor_dist_rp, tdmpc_plan) | Hugging Face: [capstone2026d17A/Iris_drone_residual_correction_SAC](https://huggingface.co/capstone2026d17A/Iris_drone_residual_correction_SAC) | `runs/` |
| Claire's PPO model | Hugging Face: [capstone2026d17A/claire-drone-residual-ppo](https://huggingface.co/capstone2026d17A/claire-drone-residual-ppo) | `models/` |
| Models you train | made by the training scripts (Section 6) | `runs/flight_sac/`, `runs/flight_tdmpc/`, `runs/flight_ppo/` |
| Evaluation flights, statistics and figures | made by the evaluation (Section 5) | `Evaluation_Nate_New/data/`, `Evaluation_Nate_New/figures/` |

Download the four models of the report (about 0.1 GB) with the normal Python's `hf` command:

```powershell
hf download capstone2026d17A/Iris_drone_residual_correction_SAC --include "runs/flight_sac/flight1/*" --include "runs/flight_sac/flight1_entfloor_dist_rp/*" --include "runs/flight_tdmpc/tdmpc_plan/tdmpc_contract.json" --include "runs/flight_tdmpc/tdmpc_plan/checkpoints/tdmpc_1600000_steps.pt" --local-dir .
hf download capstone2026d17A/claire-drone-residual-ppo --include "new_pid/residual_ppo_newpid_s0_1p5m/ppo_*" --local-dir models
```

After the download you should have:

```
drone_final_project1/
├── runs/
│   ├── flight_sac/
│   │   ├── flight1/
│   │   │   ├── final_model.zip
│   │   │   └── flight_contract.json
│   │   └── flight1_entfloor_dist_rp/
│   │       ├── final_model.zip
│   │       └── flight_contract.json
│   └── flight_tdmpc/
│       └── tdmpc_plan/
│           ├── tdmpc_contract.json
│           └── checkpoints/tdmpc_1600000_steps.pt
└── models/
    └── new_pid/residual_ppo_newpid_s0_1p5m/
        ├── ppo_v2_newpid_s0_1p5m.zip
        └── ppo_contract.json
```

Keep each contract `.json` next to its model. The scripts compare it with the current settings and refuse to load a
model trained under different PID gains, residual limits, observation, reward, or wind.

---
## 5. Reproduce the results (evaluation only)

This re-flies the evaluation with our trained models. No training is needed.

### 5.1 Quick look (optional, opens the Isaac Sim window)

```powershell
& C:\isaacsim\python.bat drone_code\watch_path_sac.py      # PID vs PID + flight1 on one route, settings: PATH_WATCH
& C:\isaacsim\python.bat drone_code\navigate_path_sac.py   # several controllers on the warehouse Dijkstra route, settings: PATH_NAV
```

Both settings blocks are in `drone_code/path_sac_config.py`. Every model listed there must be downloaded; remove the
ones you don't have from the lists.

### 5.2 Fly all experiments for the four report models

```powershell
python Evaluation_Nate_New\run_all_models.py new_sac_flight1 sac_entfloor_dist_rp tdmpc_plan_1600k ppo_claire_newpid
```

Run it with your normal Python. For each model it starts Isaac Sim (headless) once per experiment, 01 → 06, then runs
the analysis scripts and the paired statistics (07) for that model. The model names are the keys of `MODELS` in
`Evaluation_Nate_New/nate_eval_settings.py`.

- **Time:** a few hours per model; TD-MPC2 is the slowest (about 6 h), because it plans at every decision.
- **Stopping and resuming:** finished experiments are skipped, so just run the same command again. An experiment the
  script started but did not finish is deleted and flown again.
- **Output:** flights, summaries and statistics go to `Evaluation_Nate_New/data/<name>_*/`, figures to
  `Evaluation_Nate_New/figures/<name>_*/` (not in git).
- **Never overwrites:** existing result folders are kept and skipped. Delete `Evaluation_Nate_New/data/<name>_*` and
  `figures/<name>_*` to fly a model again.
- `--dry-run` lists what it would run. Logs: `runs/evaluation_logs/`.

To run one experiment by hand instead, pick the model with `NATE_EVAL_MODEL`:

```powershell
$env:NATE_EVAL_MODEL = "sac_entfloor_dist_rp"
& C:\isaacsim\python.bat Evaluation_Nate_New\eval_path_sac.py    # 01; see Evaluation_Nate_New/README.md for 02-06
```

### 5.3 Make the report figures

```powershell
python Evaluation_Nate_New\plot_report_figures.py
```

It reads the four models' saved results (`REPORT` in `nate_eval_settings.py`) and writes 13 figures to
`Evaluation_Nate_New/figures/report/`: RMSE and outcomes per wind, hover error over time, gust and sharp-turn
recovery, wind direction, residual vs. wind speed and PID integrals, and the statistics against PID and against
flight1. It first checks that the PID-only flights are identical across all four models. Delete the folder to redraw.

### 5.4 Check the numbers

The table in Section 2 comes from each model's
`Evaluation_Nate_New/data/<name>_comparison/01_overall_performance/full_v1/flights.csv`:

```powershell
python -c "import pandas as pd; f=pd.read_csv('Evaluation_Nate_New/data/sac_entfloor_dist_rp_comparison/01_overall_performance/full_v1/flights.csv'); f=f[f.wind_profile.isin(['training_range','gusty_top'])]; print(f.groupby(['controller','wind_profile'])[['position_rmse','completed','failed']].mean())"
```

`summary.csv` in the same folder breaks it down by route and wind profile (8 profiles, including
`unseen_gusts`, `outside_range`, `strong_range`, `beyond_strong`, `steady_direction`, and `beyond_gusty`). The paired
tests are in `data/<name>_comparison/07_statistics/vs_pid_v1/`.

---

## 6. Reproduce the results (train from scratch)

Each model is one entry in a `TRAIN_RUNS` table. Nothing else needs editing.

| Model | Config file | Set | Steps | Our wall time |
| --- | --- | --- | --- | --- |
| flight1 | `drone_code/path_sac_config.py` | `TRAIN_RUN = "flight1"`, `RESUME = None` | 1.5M | about 33 h |
| flight1_entfloor_dist_rp | `drone_code/path_sac_config.py` | `TRAIN_RUN = "flight1_entfloor_dist_rp"`, `RESUME = None` | 2.0M | about 44 h |
| tdmpc_plan | `drone_code/path_tdmpc_config.py` | `TRAIN_RUN = "tdmpc_plan"`, `RESUME = None` | stopped at 1.63M; the report uses the 1.6M checkpoint | about 3.5 days |
| PPO (Claire's) | `drone_code/path_ppo_config.py` | `TRAIN_RUN = "ppo_newpid_s0_1p5m"`, `RESUME = None` | 1.5M | about 9 h (CPU) |

```powershell
& C:\isaacsim\python.bat drone_code\train_path_sac.py     # SAC runs
& C:\isaacsim\python.bat drone_code\train_path_tdmpc.py   # TD-MPC2 runs
& C:\isaacsim\python.bat drone_code\train_path_ppo.py     # PPO runs
```

- Output goes to `runs/flight_sac/<run>/`, `runs/flight_tdmpc/<run>/` or `runs/flight_ppo/<run>/`:
  `final_model.zip` / `.pt`, the contract, checkpoints every 50,000 steps (SAC and TD-MPC2 also keep the 2 newest
  replay buffers, about 0.5 GB each), `logs/progress_*.csv`, and TensorBoard logs
  (`& C:\isaacsim\python.bat -m tensorboard.main --logdir runs/flight_sac`).
- **Stop with Ctrl+C** in the terminal, which saves `interrupted_model`. Closing the window loses everything since
  the last checkpoint. For PPO, creating an empty file named `STOP` in the run folder does the same and always works.
- **PPO:** the setup (residual limits, curriculum) is Claire's `claire_ppo_newpid_s0_1p5m` entry in
  `path_sac_config.py`; the PPO hyperparameters and 512×512 networks are in `path_ppo_config.py`. Every rollout also
  logs the share of dormant neurons per layer (`cbp/*`). `ppo_newpid_cbp_s0_1p5m` is the same run with Continual
  Backprop. To evaluate a PPO you trained, add a `MODELS` entry like `ppo_claire_newpid` in
  `nate_eval_settings.py` with `model = "runs/flight_ppo/<run>/final_model.zip"`.
- **Resume:** set `RESUME = "latest"` and run again; set it back to `None` afterwards. A run folder that already
  holds a model refuses a fresh start, so delete or rename our downloaded copy first if you want to train it again.
- **TD-MPC2:** training does not stop by itself at 1.6M. Stop it after `checkpoints/tdmpc_1600000_steps.pt` is
  written; the evaluation entry `tdmpc_plan_1600k` points at that file.
- Then evaluate as in Section 5. Because training is not deterministic, a retrained model will not match ours exactly.

The wind curriculum (`CURRICULA["base"]` in `path_sac_config.py`) moves through four stages by training step:

| Stage | Steps | Mean wind | Turbulence intensity | Routes |
| --- | --- | --- | --- | --- |
| `short_slow` | 0–150k | 10–14 m/s | 0.10–0.20 | hover, straight, altitude, waypoints |
| `turns` | 150k–400k | 12–17 m/s | 0.15–0.20 | + circles |
| `climbs_loops` | 400k–800k | 14–20 m/s | 0.15–0.25 | + figure-eights |
| `full` | 800k– | 16–22 m/s | 0.15–0.25 | all |

tdmpc_plan uses `base_planned`, the same stages plus Dijkstra routes from `drone_code/route_bank.json`.

---

## 7. Configuration reference

| Script | Settings |
| --- | --- |
| `train_path_sac.py`, `navigate_path_sac.py`, `watch_path_sac.py` | `drone_code/path_sac_config.py`: `TRAIN_RUNS`, `TRAIN_RUN`, `RESUME`, `PATH_NAV`, `PATH_WATCH` |
| `train_path_tdmpc.py` | `drone_code/path_tdmpc_config.py`: `TRAIN_RUNS`, `TRAIN_RUN`, `RESUME`, `TDMPC` |
| `train_path_ppo.py` | `drone_code/path_ppo_config.py`: `TRAIN_RUNS`, `TRAIN_RUN`, `RESUME`, `PPO`, `POLICY_KWARGS` |
| `Evaluation_Nate_New/*` | `Evaluation_Nate_New/nate_eval_settings.py`: `EVAL`, `MODELS`, `WINDS`, `STATISTICS`, `REPORT` |
| `motor_physics.py` (PID-only warehouse demo) | `drone_code/sim_config.py` |

Every value has a comment with its meaning and unit. The most important shared settings:

| Setting | Value | Where |
| --- | --- | --- |
| Rates | physics and PID 120 Hz, policy 10 Hz | `PHYSICS_RATE_HZ`, `RL_RATE_HZ` |
| PID gains (pole placement) | height kp 20.78, ki 10.94, kd 9.48; xy 5.36 / 1.6 / 3.8; roll/pitch kp 3.275, kd 0.524; yaw kp 0.748, ki 0.34, kd 0.34 | `sim_config.PID` |
| Default residual limits | thrust 3 N, roll 0.3, pitch 0.3, yaw 0.1 N·m (per-run overrides in `TRAIN_RUNS`) | `RESIDUAL_LIMITS` |
| Observation | 4 stacked frames of 32 values = 128 (140 with the disturbance force) | `HISTORY_LENGTH`, `OBSERVATION_SCALES` |
| Reward | Huber tracking costs (position, speed, direction, attitude, rate) + action, smoothness, saturation and unsafe-state costs; r = −0.1·min(cost, 10), failure −100 | `REWARD` |
| Failure | 3 m from the reference, below 0.5 m, tilt > 60°, rate > 6 rad/s, or 0.5 s without control authority | `FAILURE` |
| Completion | within 0.15 m and 0.2 m/s of the end for 0.5 s | `COMPLETION` |
| Evaluation seeds | 300000–300009 | `EVAL_SEEDS` |
| Evaluation winds | 8 profiles; experiments 02–06 use `training_range` (2–7 m/s) and `gusty_top` (18–22 m/s) | `EVAL_WIND_PROFILES`, `nate_eval_settings.WINDS` |

> **Changing any observation, residual, PID, reward, or wind setting makes existing models incompatible.** The
> scripts refuse to load a mismatched model instead of flying it wrong. Restore the setting or train a new model.

### Unit tests

```powershell
cd drone_code
& C:\isaacsim\python.bat -m unittest discover -s tests
```

---

## 8. Directory structure

```
drone_final_project1/
├── README.md                   ← this file
├── AI_USE.md                   ← full log of AI-assisted prompts
├── drone_code/                 ← simulation, controllers, RL environments, training
│   ├── sim_config.py           PID gains, motors, wind, grid map
│   ├── path_sac_config.py      task, reward, curriculum, SAC runs, evaluation winds
│   ├── path_tdmpc_config.py    TD-MPC2 runs and hyperparameters
│   ├── path_ppo_config.py      PPO runs and hyperparameters (Claire's residual PPO)
│   ├── drone_sim.py, motor.py, thrust_envelope.py, wind.py, controller.py   physics and PID
│   ├── mapping.py, grid_map.py, navigation.py, path_reference.py, path_navigation.py   Dijkstra routes
│   ├── path_sac_env.py, path_sac_policy.py, path_tdmpc_agent.py, model_contract.py      RL
│   ├── ppo_continual_backprop.py  Continual Backprop and dormant-unit logging for PPO
│   ├── train_path_sac.py, train_path_tdmpc.py, train_path_ppo.py, navigate_path_sac.py, watch_path_sac.py  entry points
│   ├── route_bank.json         pre-planned Dijkstra routes for training
│   ├── tests/                  unit tests
│   └── CONTROL.md, PATH_SAC.md, TRAINING_RUNS.md, …   design notes
├── Evaluation_Nate_New/        ← the evaluation (experiments 01–07) and report figures
│   ├── data/, figures/         ← (not in git) evaluation results, made by Section 5
├── sim_asset/, sim_scene/      ← drone and scene USD files (warehouse, forest)
├── models/                     ← (not in git) Claire's PPO model, downloaded in Section 4
└── runs/                       ← (not in git) downloaded or trained models, logs, evaluation logs
```

Older experiments are still in the code: hover SAC (`train_hover_sac.py`, `eval_hover_sac.py`, settings in
`run_config.py`) and hover PPO with IMU state estimation (`train_hover_ppo.py`, see `drone_code/HOVER_PPO.md`). They
are not part of the report.

---

## 9. AI Usage

### Haoshuo Bi
AI contribution: I used ChatGPT to help understand Isaac Lab, troubleshoot simulation errors, and modify Python scripts for drone sensors, wind disturbances, navigation, and CSV data logging. ChatGPT also helped me understand the simulation results and organize the experimental data.

Human Contribution:
I installed and configured Isaac Lab on Windows, modified and tested the drone simulation scripts, collected RGB, Depth, LiDAR, and IMU data, and compared drone behavior under 0 N and 0.1 N external forces. I also tested 2 m, 10 m, and 100 m navigation and verified the results using terminal outputs and CSV files.
### Colin Tran
I used ChatGPT and Codex to assist with understanding Isaac Lab, troubleshooting simulation errors, and developing drone control algorithms. AI also helped me explore different approaches, interpret training results, and improve hovering stability through interactive testing and evaluation.
### Cheng-I Lin
AI contribution: I used ChatGPT to first understand how to install Isaac Sim on my MacBook, which is not possible since I need Linux to run the simulation platform. Therefore, I switched to the MacBook friendly platform MuJoCo, which is another physics based simulator. Using AI, I learned how to navigate through the codes of certain example GitHub repositories to create testing experiments of drone flights, such as generating wind forces, incorporating camera, and capturing sensory data. 

Human Contribution: Given the outline of the coding structure, I experimented with the simulation and looked at the resulting outputs, debugging sensor readings (camera orientations), testing motor failures during certain simulated runs, and implementing different values to test wind conditions to see how results vary.

### Claire Tu
I used AI in helping set up issac sim, giving me a overall quick implementaion methods for different theories. I used AI To assist me on coding which includes de-bugging, adding features to a section and explaining how they work. I also used AI to research about the topic and further understand the key ideas that will be useful in future research and deepen current understanding.
### Po-Chen Lin
AI contribution: I use ChatGPT to learn to install Isaac Sim and Isaac lab, learn about reinforcemnet learning, learn the physics, explain the approach of the paper we want to copy, and explain the raw data of the sensors. I also used it to discuss the possible approach to actually implement things like wind and navigation algorithm. Then, from the method I discussed with ChatGPT, I used Claude to do the actual implementation. I also used Claude to discuss the results and to help write the LaTeX for the report.

Human Contribution: Giving the idea such as implementation of wind, alternate reward function, reduce the size of lidar data and other sensor data, construct the tested scene for Isaac sim, tested the result, debugged the code, and verify whether the approach is applicable with ChatGPT.


The full log of AI-assisted prompts of everyone is in [`AI_USE.md`](AI_USE.md).

---

## 10. License

See [`LICENSE`](LICENSE).
