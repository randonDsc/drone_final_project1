# Residual PPO models trained with the OLD PID

Two PPO policies from the residual-PPO study, trained in Isaac Sim against the PID that was on `main` at
commit `61d2722`. **They belong to the old PID and do not work with the current one** (see "Compatibility").

| Folder | What the policy does | Decisions trained | final_model.zip sha256 |
|---|---|---|---|
| `ppo_s0_1p5m/` | **PID + PPO residual**: adds a bounded correction to the PID's thrust and torques | 1,501,184 | `6b9e1993…4756234` |
| `ppo_direct_s0_1p5m/` | **PPO only (direct)**: commands velocity + yaw into the PID's inner loop | 1,501,184 | `94e5ea55…09e2ad5100` |

Each folder has the SB3 model (`final_model.zip`) and the contract it was trained under (`ppo_contract.json`).
`SHA256SUMS.txt` lists all four files; check them with `sha256sum -c SHA256SUMS.txt` in this folder.

## The old PID (what these models expect)

| Loop | kp | ki | kd | Notes |
|---|---|---|---|---|
| xy position | 0.6 | 0.15 | 1.2 | integral limit 1.2, zone 2.0 m |
| height | 10 | 3 | 5 | integral limit 3.0, zone 0.5 m |
| attitude (roll, pitch, yaw) | 0.2, 0.2, 0.1 | 0, 0, 0.02 | 0.05, 0.05, 0.05 | integral limit 0.02, zone 0.35 rad |

Horizontal acceleration demand is capped at **1.5 m/s²** inside the PID. The exact values are in each
`ppo_contract.json` under `policy.pid`.

## Compatibility with the current `main`

The current `main` (pole-placement PID, from `bc51a08`) refuses both models, as intended:

* As stored, they have no `flight_contract.json`, so `path_sac_config.incompatibility()` rejects them as
  "not a flight model from train_path_sac.py".
* Even with the contract renamed to `flight_contract.json`, it reports `policy.pid` as different (and, for the
  direct model, also `policy.arm` and `policy.action_mapping`).

To fly them, use the old PID gains above and the 1.5 m/s² cap (for example the code at `61d2722`).
Retraining is needed for the new PID.

## Interface

* **Rates:** physics and PID at 120 Hz; one policy decision every 12 physics steps (10 Hz), action held in between.
* **Observation:** 128 float32 values = 32 signals × the last 4 decisions (oldest first; at an episode start the
  first frame is repeated 4 times). Every value is clipped to ±10. The 32 signals of one frame, in order:

| Index | Signal | Divided by |
|---|---|---|
| 0–2 | position error, reference − drone (world frame, m) | 1.0 |
| 3–5 | velocity error, reference − drone (world, m/s) | 1.0 |
| 6–8 | reference velocity (world, m/s) | 2.0 |
| 9–11 | reference acceleration (world, m/s²) | 1.0 |
| 12–14 | body x axis in world coordinates (rotation matrix column 0) | 1 |
| 15–17 | body y axis in world coordinates (column 1) | 1 |
| 18–20 | attitude error versus the PID's desired attitude (rad) | 0.35 |
| 21–23 | angular velocity in the body frame (rad/s) | 2.0 |
| 24 | PID collective thrust minus hover thrust (N) | 5.0 |
| 25–27 | PID roll, pitch, yaw torques (N·m) | 0.1 |
| 28–31 | previous action | 1 |

  World frame is z-up (Isaac Sim). For the direct model, signals 18–20 and 24–27 come from the velocity-driven
  inner loop instead of the position PID.

* **Action:** 4 values in [−1, 1].
  * Residual model: `[thrust, roll torque, pitch torque, yaw torque]`, scaled by
    `[0.8 N, 0.05 N·m, 0.03 N·m, 0.02 N·m]` and **added** to the PID's output. An action of 0 gives pure PID.
  * Direct model: `[vx, vy, vz, yaw]`. The first three are a world-frame velocity command scaled by
    `[3.0, 3.0, 1.5] m/s`; the last is a yaw angle of π·a₃ rad. The command enters the same old PID through target
    substitution: xy target = position + 2·v, height target = z + 0.5·v_z (2 = kd/kp of the xy loop, 0.5 of
    height), so the 1.5 m/s² cap still applies.

The full observation and reward code is on branch `claire/drone-simulation`, folder `residual_ppo/`
(`path_sac_policy.py` is a byte-for-byte copy from `61d2722`; the direct arm is in `direct_control/direct_env.py`).

## How to load

Trained with Stable-Baselines3 **2.7.0**, PyTorch 2.14.1 (CPU), gymnasium 1.2.3, NumPy 2.3.1, Python 3.12.

```python
from stable_baselines3 import PPO

model = PPO.load("models/residual_ppo_oldpid/ppo_s0_1p5m/final_model.zip", device="cpu")
action, _ = model.predict(observation, deterministic=True)   # observation: float32, shape (128,)
```

Use `deterministic=True` for evaluation. Loading under a newer SB3 (for example 2.9.0) has not been tested.

## Training, in brief

PPO (SB3 MlpPolicy, ReLU), budget 1.5M decisions (1,501,184 actually trained, 733 rollouts of 2,048), seed 0,
on a 4-stage wind curriculum up to 7 m/s mean wind (0–2, 0–4, 1–6, 2–7 m/s). Networks:

* Residual model: actor 256 × 256, critic 256 × 256.
* Direct model: actor 64 → 128 → 256 → 64, critic 128 → 256 → 256 → 128. Per-run settings (reward, curriculum, PPO hyperparameters) are in each
`ppo_contract.json` under `training`.
