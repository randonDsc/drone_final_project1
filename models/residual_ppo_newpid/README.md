# Residual PPO model trained with the NEW PID

**Not yet evaluated: eval-v2 pending. Simulation only. Single training seed.**

One PPO policy from the residual-PPO study. It was trained in Isaac Sim against the team's **new** pole-placement PID
from `main` at commit `f0ea730`. No results on evaluation seeds exist for it yet. The pre-registered test is amendment
A12 in `residual_ppo/docs/milestone10_newpid_plan.md`, section 6.

> **These are NOT the old-PID models.** The models in `models/residual_ppo_oldpid/` were trained against the old PID
> (`61d2722`, 1.5 m/s² acceleration cap). Old-PID and new-PID models refuse each other's controller (see
> "Compatibility").

| Folder | Model | sha256 |
|---|---|---|
| `ppo_newpid_s0_1p5m/` | `ppo_v2_newpid_s0_1p5m.zip` (SB3 PPO) | `7ea4598b…f8ecae9` |
| `ppo_newpid_s0_1p5m/` | `ppo_contract.json` (the settings it was trained under) | `10819525…8a6bdb` |

`SHA256SUMS.txt` has the full hashes. To check them, run `sha256sum -c SHA256SUMS.txt` in this folder. The model is a
renamed, byte-identical copy of `residual_ppo/runs/ppo_newpid/ppo_newpid_s0_1p5m/final_model.zip`.

## What the model is

**PID + PPO residual.** At every decision the policy adds a bounded correction to the PID's collective thrust and
body torques. An action of 0 gives pure PID.

| Setting | Value |
|---|---|
| PID | team pole-placement PID, `main` `f0ea730`: xy 5.36 / 1.6 / 3.8, height 20.78 / 10.94 / 9.48, attitude kp 3.275 / 3.275 / 0.748, kd 0.524 / 0.524 / 0.34 (thrust envelope + desaturating mixer). Exact values: `ppo_contract.json` → `policy.pid` |
| Residual limits (action ±1) | **2.0134 N** thrust, **0.0665 / 0.0650 / 0.0327 N·m** roll / pitch / yaw torque |
| Rotor budget | our rotor-correction fraction **0.04** (team default 0.02); worst rotor correction 0.8637 N ≤ budget 0.9527 N |
| Network | actor 512 × 512, critic 512 × 512, ReLU (659,977 parameters) |
| Continual Backprop | **off** (same code at replacement rate 0; nothing replaced) |
| PPO | n_steps 2048, batch 256, 10 epochs, lr 3e-4, gamma 0.99, GAE λ 0.95, clip 0.2, ent_coef 0.001, target_kl 0.02, log_std_init −1, no VecNormalize |
| Training | **1,501,184 decisions** (733 rollouts × 2,048), **seed 0**, one launch, 8.74 h wall clock (CPU torch) |
| Wind curriculum | team curriculum `base`: mean wind 10–14 → 12–17 → 14–20 → 16–22 m/s over the stages short_slow / turns / climbs_loops / full (switch at 150k / 400k / 800k decisions) |
| Code | branch `claire/drone-simulation`, commit **`6e28ca1`**; run audit `audit_ppo_run.py --arm newpid` 81/81 PASS |

The limits are 50 % of the new PID's 95th-percentile |PID − hover| in training wind. They are larger than the team's
defaults (0.8 N / 0.05 / 0.03 / 0.02 N·m), so they pass the rotor budget only with the fraction 0.04. Both are set in
our code (`residual_ppo/config/newpid_ppo_config.py`), not in the team's `path_sac_config.py`. The reasons and the
expected (small) effect are in A12.

## Interface

* **Rates:** physics and PID at 120 Hz; one policy decision every 12 physics steps (10 Hz), action held in between.
* **Input: 128 float32 values** = 32 signals × the last 4 decisions, oldest first. The layout and scales are the
  same as in `models/residual_ppo_oldpid/README.md` (position / velocity error, reference velocity and acceleration,
  body axes, attitude error, angular velocity, PID thrust and torques, previous action; clipped to ±10). Here the
  PID signals come from the new PID.
* **Output: 4 values** in [−1, 1]: `[thrust, roll torque, pitch torque, yaw torque]`. They are multiplied by the
  limits above and **added** to the PID's output.

## How to load

Trained with Stable-Baselines3 **2.7.0**, PyTorch 2.14.1 (CPU), gymnasium 1.2.3, NumPy 2.3.1, Python 3.12
(Isaac Sim 6.2.0). Plain `PPO.load` works; you do not need the Continual Backprop code to fly it.

```python
from stable_baselines3 import PPO

model = PPO.load("models/residual_ppo_newpid/ppo_newpid_s0_1p5m/ppo_v2_newpid_s0_1p5m.zip", device="cpu")
action, _ = model.predict(observation, deterministic=True)   # observation: float32, shape (128,)
```

To fly it, the environment must use **these limits**, not the team defaults. Build it the way the trainer does:
`residual_ppo/training/ppo_setup.make_arm_env(app, "newpid")`. That call sets the limits and re-checks the rotor
budget. The Continual Backprop state file (`final_model_cbp.pt`) is not included, because it is only needed to
resume training.

## Compatibility

Each model's `ppo_contract.json` records what it expects. The contract checks refuse a mismatch:

| Model | Check | Result |
|---|---|---|
| this model | team `path_sac_config.incompatibility()` on `main` (`f0ea730`) | refused: no `flight_contract.json`; if renamed, `policy.residual_limits` and `policy.rotor_correction_fraction` differ |
| this model | eval-v1 `pid_ppo` adapter (old protocol) | refused (`residual_limits`, `rotor_correction_fraction`) |
| old-PID residual model | the new-PID contract (`newpid_ppo_config.policy_contract()`) | differs in `pid`, `residual_limits`, `rotor_correction_fraction` |
| old-PID models | team `incompatibility()` on `main` | refused: `policy.pid` (direct model also `arm`, `action_mapping`) |

So a new-PID model cannot be flown with the old PID, and an old-PID model cannot be flown with the new PID.
