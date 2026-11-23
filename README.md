# Drone flight under environmental disturbances

UC San Diego Data Science capstone: a MuJoCo framework for training and
evaluating residual SAC control under wind disturbances. The `alan/mujoco`
branch runs the Skydio X2 through the existing physics, navigation, recording,
and evaluation infrastructure. Its shared flight controller and training
settings follow the Isaac Sim revision at `bc51a08`.

The `analysis/` directory contains the earlier experiment's data, statistical
analysis, figures, and reports. Those results describe the earlier controller
and policy. New training and evaluation records belong in separate run folders.

## Installation

Use Python 3.11 or newer:

```sh
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[rl,plot,test]'
python -m mujoco_drone inspect
```

The licensed Skydio X2 MJCF, meshes, textures, and warehouse collision manifest
are included. SAC uses CPU PyTorch. The MuJoCo runtime requires neither Isaac
Sim nor an external model checkout. Camera capture requires macOS graphics
access; headless control and training do not.

## Check training setup without flying

```sh
python -m mujoco_drone train --config configs/sac_train.json \
  --train-run flight6_cbp --check-only --output mujoco_output/training_preflight
```

This command compiles the model, checks all 21 stage/route combinations, samples
the training wind, constructs SAC, predicts an action, and verifies checkpoint
save/load. It writes `run.json` and `preflight.json`. Physics integration,
training decisions, and gradient updates remain zero. Temporary untrained
checkpoints are removed after verification.

The `flight6_nocbp` preset checks the same network architecture and curriculum
with continual backpropagation disabled:

```sh
python -m mujoco_drone train --config configs/sac_train.json \
  --train-run flight6_nocbp --check-only --output mujoco_output/nocbp_preflight
```

Use a new output directory for every command. Existing run directories are
protected from overwriting.

## Controller and vehicle

`isaac_pid` is the controller used throughout the current workflow. It tracks a
position/velocity/acceleration reference through the updated PID and a shared
thrust envelope. Horizontal gains match the upstream settings. Height gains
scale with the compiled vehicle mass; attitude gains use the X2 body-axis
inertia and the upstream pole-placement response rates. The effective gains
are saved in every policy contract and flight protocol.

| Setting | MuJoCo configuration |
| --- | --- |
| Vehicle mass | 1.325 kg |
| Rotor control | Four direct thrust actuators, 0–13 N each |
| Controller/physics rate | 120 Hz |
| SAC decision rate | 10 Hz; correction held for 12 physics steps |
| Maximum requested tilt | 45° |
| Planning clearance tilt | 10°, recorded separately from the control limit |
| Position-loop thrust budget | 80% of available thrust |
| Vertical acceleration limits | −5 to +4 m/s² |
| Maximum requested XY/Z speed | 29/19 m/s, further shaped by the thrust envelope |

The mixer adjusts collective thrust to preserve requested torques when the
full wrench would exceed rotor limits. It reports whether those torques remain
feasible. MuJoCo's allocation matrix already describes torque about the centre
of mass, so the mixer applies no additional COM shift.

The observation contains four 32-value frames, giving 128 inputs. The four
actions are normalized corrections to thrust and roll/pitch/yaw torque. The
X2's allocation requires a uniform reduction of the upstream residual bounds;
the effective limits and per-rotor correction budget are recorded. Controller
and policy feedback use ground-truth body-origin states.

## Training

The default preset is `flight6_cbp`: actor hidden layers `[64, 128, 256, 64]`,
critic hidden layers `[128, 256, 256, 128]`, and continual backpropagation.
`flight6_nocbp` uses the same architecture without neuron replacement.

| Stage | Decision interval | Mean wind (m/s) | Turbulence intensity | Heading standard deviation |
| --- | --- | --- | --- | --- |
| short_slow | 0–150,000 | 10–14 | 0.10–0.20 | 5–15° |
| turns | 150,000–400,000 | 12–17 | 0.15–0.20 | 10–20° |
| climbs_loops | 400,000–800,000 | 14–20 | 0.15–0.25 | 10–25° |
| full | 800,000 onward | 16–22 | 0.15–0.25 | 10–25° |

All stages use wind. Shared gust standard deviation scales with mean wind
speed. An independent Ornstein–Uhlenbeck process varies the mean heading;
its standard deviation is not a hard angular bound. Routes progress from
short motions to turns, climbs, circles, and figure-eight paths. The shared
`TimedReference` sampler supplies training trajectories.

After validating flight behaviour, start a full training run:

```sh
python -m mujoco_drone train --config configs/sac_train.json \
  --train-run flight6_cbp --steps 1500000 --seed 0 \
  --checkpoint-interval 50000 --output mujoco_output/flight6_cbp_seed0
```

A shorter `--steps` value checks actual drone training execution. Such a run
provides pipeline evidence; convergence and controller improvement require
independent evaluation. `--learning-starts` and `--buffer-size` override the
upstream settings and are recorded as changes to the training configuration.

Each run records:

- `run.json`: environment, effective training settings, curriculum, reward,
  failure rules, versions, source hashes, and upstream revision.
- `episodes.csv.monitor.csv` and `progress.csv`: episode outcomes, tracking
  costs, saturation, losses, and continual-backpropagation statistics.
- `checkpoints/sac_<steps>.zip`, matching `.replay.pkl`, and `.contract.json`.
- `final_model.*` and `training_result.json` on completion.
- `interrupted_model.*` or `crashed_model.*` when training stops during learning.

The replay buffer holds 500,000 transitions by default, about 0.52 GB. Every
checkpoint retains its matching replay buffer; reserve disk space for long
runs. Runtime outputs under `mujoco_output/` are ignored by Git and should be
archived separately when sharing trained models.

Resume into a new output directory:

```sh
python -m mujoco_drone train --config configs/sac_train.json \
  --train-run flight6_cbp --resume mujoco_output/flight6_cbp_seed0/interrupted_model.zip \
  --steps 200000 --output mujoco_output/flight6_cbp_continue
```

`--steps` always means additional decisions. Resume requires matching model and
replay-buffer hashes and identical environment, training settings, and guarded
source files. RNG streams restart deterministically; continual-backpropagation
neuron ages and utilities restart as in the upstream implementation. Resume is
not a bitwise replay of uninterrupted training. Contract version 3 guards the
updated PID, thrust envelope, mixer, dynamics, and observation interface.

## Flight evaluation

```sh
python -m mujoco_drone run --config configs/hover_calm.json --output mujoco_output/hover
python -m mujoco_drone run --task straight --wind gusty_10 --seed 300000 \
  --output mujoco_output/straight_gusty
python -m mujoco_drone suite --config configs/isaac_path_evaluation.json \
  --winds training_range unseen_gusts outside_range strong_range beyond_strong \
    steady_direction gusty_top beyond_gusty \
  --seeds 300000 300001 300002 300003 300004 300005 300006 300007 300008 300009 \
  --model mujoco_output/flight6_cbp_seed0/final_model.zip --output mujoco_output/paired
python -m mujoco_drone plot mujoco_output/paired
```

With `--model`, each suite condition runs updated PID alone and updated PID plus
SAC using the same route, initial state, and prescribed wind realization.
Aerodynamic forces depend on the executed trajectory and can differ between
controllers. Checkpoints are validated before use.

Supported tasks are hover, straight flight, altitude changes, waypoints, circle,
figure eight, and Dijkstra navigation. The `isaac_path` protocol samples the
shared source route distributions. The `controlled` protocol uses analytic
references configured by task inputs.

The eight evaluation profiles retain their upstream names. `training_range`
(2–7 m/s) and `outside_range` (8–10 m/s) refer to the earlier experiment's
training distribution. `gusty_top` samples the current upper training winds
(18–22 m/s); `beyond_gusty` samples 22–25 m/s. Navigation also accepts `fixed_4`,
`gusty_10`, and `gusty_15`. Calm, constant, finite gust, periodic, turbulence,
and randomized weather remain available for controlled experiments.

Each flight saves metadata, the reference, full-rate `flight.csv`, and summary
metrics. Logs include truth, ideal IMU readings, wind and drag at sample points,
requested/delivered motor thrust, PID commands, integrals, SAC corrections,
thrust-envelope limits, and control-authority loss. Optional RGB/depth frames
are captured with `--capture-camera`. The accelerometer reports specific force
in sensor axes; depth is metric optical-axis depth.

Position RMSE measures time-indexed 3D tracking error. Cross-track measurements
use distance to the geometric route. Completion requires survival through the
scheduled horizon and a final 0.5 s dwell within 0.15 m at speed ≤0.2 m/s.
Failure limits are tracking error >3 m, height <0.5 m, tilt >60°, angular speed
>6 rad/s, collision, invalid state, or continuous loss of torque authority
>0.5 s. Navigation uses a 1 m tracking limit and a validated launch exception.

## Dijkstra navigation

```sh
python -m mujoco_drone plan --scene warehouse --output mujoco_output/warehouse_plan
python -m mujoco_drone navigate --config configs/warehouse_dijkstra_isaac_timed.json \
  --wind gusty_10 --seed 300000 --output mujoco_output/warehouse
python -m mujoco_drone plot mujoco_output/warehouse
```

The existing 26-neighbour Dijkstra planner uses the known static collision map,
checks corner cutting, shortens visible segments, and validates upward launch.
The packaged warehouse contains 3,491 collision boxes and one ground plane.
`plan` saves the route without flying. `--scene blocks` selects a smaller course.

The default navigation preset uses `isaac_timed`: collision-checked rounded
corners and the updated thrust-aware speed profile. Warehouse requests are
2 m/s, 1.2 m/s² tangential/lateral acceleration, and 1.2 m/s vertical speed.
The existing `quintic_stops` and `isaac_waypoints` reference modes remain
available. SAC stays disabled during the launch departure. Clearance uses the
10° planning envelope plus a 0.15 m reserve; exceeding that tilt is logged.

The MuJoCo scene presets remain `open`, `blocks`, `warehouse`, and `custom`.
The optional upstream forest scene has no packaged MuJoCo collision manifest.
The planner uses a static map and does not perform online replanning or
camera-based obstacle avoidance.

## Verification and research records

```sh
python -m pytest tests_mujoco/test_training_setup.py -q
PYTHONPATH=drone_code python -m pytest drone_code/tests/test_thrust_envelope.py \
  drone_code/tests/test_failure_limits.py drone_code/tests/test_wind_swing.py \
  drone_code/tests/test_continual_backprop.py -q
```

The training-setup tests prohibit `mujoco.mj_step`. Gradient-update and resume
tests use explicitly synthetic transitions. The complete `tests_mujoco` suite
also contains flight experiments and should be run when flight validation is
scheduled. Graphics tests require `MUJOCO_TEST_RENDER=1`.

The recorded setup verification passed 26 training-integration checks and 29
static component checks. Both presets passed all 21 curriculum combinations
and checkpoint round trips with the default 500,000-transition buffer.
The shared source suite passed 211 tests, skipped one archived-model check,
and retained three failures reproduced on the previous revision: the guided
waypoint's 1 cm clearance expectation, an IMU-bias drift threshold, and a wind
test that hard-codes 10 m/s while the demo config specifies 1.5 m/s. Their
assertions remain intact. Logs, configurations, and source hashes are saved in
[`results/2026-11-22/training_preflight/`](results/2026-11-22/training_preflight/verification.json).

Dated results under `results/`, the earlier measured reports under `docs/`, and
`analysis/` describe their recorded controller versions. The current upgrade's
preflight records report software readiness, with zero drone-training decisions;
they do not establish flight stability, convergence, or SAC improvement.

The source Iris and MuJoCo X2 have different mass, inertia, rotor authority, and
yaw reaction coefficients. Results should identify the vehicle and controller
version. The model assets retain their Apache-2.0 licence and provenance in
`mujoco_drone/models/skydio_x2/`.
