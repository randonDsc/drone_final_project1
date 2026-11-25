# Milestone 10 (part D): residual PPO on the new PID: design, A12 draft, eval-v2 outline

Status: **DECIDED (Claire, 2026-11-25); code committed (074ea3b); A12 final (section 6); nothing trained yet.**
Design written 2026-11-25 at HEAD fd6d97a; decisions folded in the same day (section 8). Branch
`claire/drone-simulation`. Team source: main **f0ea730** (drone_code == bc51a08).
Labels: **Confirmed** (ran or read the code), **Inference**, **Proposed**, **Decided** = Claire's choice.

## 0. What exists now (Confirmed)

| Commit | What |
|---|---|
| tag `oldpid-m9` → 3bbb50f | last old-PID state; eval-v1, M1–M9 reproduce there (pushed) |
| f52ca58 | merge of origin/main f0ea730 |
| 15175ae | shared modules synced to f0ea730 (20 modules) |
| e4ad3ce | part C: PID-only validation flights with the new PID |
| fd6d97a | the 13 known test failures fixed; tests 111 OK, 6 skipped, both interpreters |
| edaca6d | `continual_backprop.py` synced (21 modules, checks 25/25), `training/ppo_cbp.py`, `tests/test_ppo_cbp.py` |
| 074ea3b | the `newpid` arm: limits override (c) + our rotor budget, 512×512, CBP switch, trainer / audit / launcher wiring, `tools/check_newpid_env.py`; tests 132 OK, 6 skipped, both interpreters |
| this commit | this document with A12 final |

Part C evidence: `results/newpid/pid_validation/summary.{json,txt}` (validation seeds only; per-step npz files on
disk, sha256 in summary.json).

## 1. Residual limits (Po: larger caps; Claire's notes 1–2)

### 1.1 Measured basis (Confirmed, part C)
|PID − hover|, training wind pooled (the 4 `base` stage winds, 10 seeds × 6 routes each, 448,416 physics steps):

| axis | p50 | p95 | p99 |
|---|---|---|---|
| thrust [N] | 0.665 | **4.027** | 5.88 |
| roll torque [N m] | 0.031 | **0.1331** | 0.211 |
| pitch torque [N m] | 0.030 | **0.1299** | 0.203 |
| yaw torque [N m] | 0.016 | **0.0653** | 0.093 |

### 1.2 The team's budget check (Confirmed: `PathCore.check_residual_budget`, unpatched, in Isaac)
Budget = `ROTOR_CORRECTION_FRACTION` 0.02 × 1.5 × m g = **0.4764 N per rotor**; max rotor thrust 7.07 N; hover
3.97 N per rotor; COM offset (0.00054, −0.00017, 0.0017) m. The worst-rotor bound is linear in the limits, so each
option below is the exact maximum, then re-checked by the team function.

| option | thrust [N] | roll | pitch | yaw [N m] | worst rotor [N] | × budget | % of max rotor | check |
|---|---|---|---|---|---|---|---|---|
| today | 0.8 | 0.05 | 0.03 | 0.02 | 0.4068 | 0.854 | 5.8 % | PASS |
| **(a)** thrust 0.8, torques 39.9 % of p95 | 0.8 | 0.0531 | 0.0518 | 0.0261 | 0.4763 | 1.000 | 6.7 % | PASS |
| **(b)** uniform 27.5 % of p95 | 1.1074 | 0.0366 ↓ | 0.0357 | 0.0180 ↓ | 0.4749 | 0.997 | 6.7 % | PASS |
| **(c)** 50 % of p95 | 2.0134 | 0.0665 | 0.0650 | 0.0327 | 0.8635 | 1.813 | 12.2 % | REFUSED at 0.02 |

- (a) is the largest common torque share that passes (exact 0.3991; at 0.399 the margin is 6e-5 N). Change vs today:
  thrust 0, roll +6 %, pitch +73 %, yaw +30 %.
- (b) largest uniform share (exact 0.2758). **Roll (0.05 → 0.0366) and yaw (0.02 → 0.0180) shrink below today's
  limits**; thrust +38 %, pitch +19 %.
- (c) needs **ROTOR_CORRECTION_FRACTION ≥ 0.03625** (e.g. 0.037 → budget 0.881 N). Not edited, not patched; if
  chosen, Po changes it on main and we sync.
- The check log line for each option is in the session record (`budget_check2.json`, scratchpad).

### 1.3 Does the residual go around the envelope? (Confirmed from the code; quantities Inference)
Path of the correction, every physics step:
1. `PathCore.apply_action`: `action = clip(a, −1, 1)`; `correction = action × limits` (the only clip of the residual itself).
2. `PathCore.step`: `command = pid.read(...)` — all PID logic, including the thrust envelope (`limit_velocity`,
   vertical limits, `horizontal_limit` = min(thrust-budget, tilt-cap) acceleration) and the 45° tilt cap — then
   **`final = command + correction`**, then `sim.step_command(state, *final)`.
3. `DroneSim.mix_motor_commands` → `thrust_envelope.mix`: torque kept first; total thrust gives way so every rotor fits
   in [0, 7.07 N]; only if the torque alone cannot fit does it clip rotors (`torque_fits` False → `lost_authority`
   after 0.5 s).
4. `MotorModel.calculate` clips speeds to [0, max_speed] (equivalent to the rotor limit, redundant after `mix`).

So yes: the residual is added **after** the envelope and the tilt cap and is limited only by its own ±limits and the
mixer. **Nothing else clips it.** The PID integrators are frozen when the mixer saturates (`self.saturated`), which
the residual can cause; that is anti-windup, not a clip.

But it cannot buy much **sustained** horizontal authority, because the PID reacts to what the residual does:
- In beyond_gusty, the horizontal limit binds on 41 % of steps (part C). At hover it is min(9.96 budget, 9.81 tilt):
  the **tilt cap (45°) binds** (Confirmed from `horizontal_limit`).
- A residual torque τ tilts the drone past the PID's desired attitude. Roll and pitch have P-D only (ki 0), so the
  steady offset is τ / kp_att, with kp_att = 3.275 N m/rad (was 0.2). The PID tilt-compensates its own thrust
  (`vertical_force / cos tilt`, clipped only at 100 % of motor thrust), so height is held and the residual thrust is
  cancelled by the height loop in steady state.

| limits | extra tilt roll / pitch | horizontal gain at the 45° cap |
|---|---|---|
| old PID (kp 0.2), old limits | 14.3° / 8.6° | +2.67 m/s² at the old 1.5 m/s² cap (+178 %) |
| new PID, today | 0.87° / 0.52° | +0.30 m/s² (+3.1 %) |
| (a) | 0.93° / 0.91° | +0.32 m/s² (+3.3 %) |
| (b) | 0.64° / 0.62° | +0.22 m/s² (+2.3 %) |
| (c) | 1.16° / 1.14° | +0.41 m/s² (+4.1 %) |

- **Conclusion (Inference, quasi-static):** with the new PID the residual's sustained authority comes from torque,
  scaled by 1 / kp_att, and is a few percent at the cap. A larger **thrust** limit adds none there. This is
  consistent with the old result: there, the residual torque could nearly triple the 1.5 m/s² cap, which may
  explain part of M7's large outside_range gain (analysis note (a)).
- What this analysis does not cover: transient action (acting within one decision on gusts, faster than the PID's
  loops). That is where a residual can still help. Only training shows how much.

**Decided (Claire, 2026-11-25): option (c), in OUR code only.**
- `config/newpid_ppo_config.py`: `RESIDUAL_LIMITS` = 2.0134 N / 0.0665 / 0.0650 / 0.0327 N m and our own
  `ROTOR_CORRECTION_FRACTION = 0.04` (team 0.02; (c) needs ≥ 0.03625). Neither `drone_code/` nor the synced copies are
  edited, and the team constants are not monkeypatched (tested: they still read 0.8 / 0.05 / 0.03 / 0.02 and 0.02).
- `PathCore.__init__` runs the team check on the team limits (passes, 0.4068 N). The env factory
  (`ppo_setup.make_arm_env(app, "newpid")`) then sets `core.limits` to ours and re-runs the check with our fraction
  (`newpid_budget`, reusing `path_sac_policy.rotor_correction_bound` unchanged). It logs the worst-rotor bound vs the
  budget at startup and refuses if over.
- Isaac check (`tools/check_newpid_env.py`, Confirmed 2026-11-25, 6/6 PASS): worst rotor **0.8637 N ≤ budget
  0.9527 N** (×0.907; 12.2 % of the 7.07 N rotor limit). Zero action under the team limits and under ours sends
  bit-identical commands over 360 physics steps. A unit action on each axis adds exactly that axis' limit to the
  first sent command.
- Other readers of the constants (grep, Confirmed):
  - `core.limits` is used only by `PathCore.apply_action`. Reward terms use the normalized action.
  - The team `policy_contract()` is replaced in ours: our `residual_limits` plus a `rotor_correction_fraction` key.
    So the frozen `pid_ppo` adapter refuses newpid models (tested), and so does `path_sac_config.incompatibility`
    (no `flight_contract.json`).
  - The PID-only records (`newpid_pid_validation.py`, `isaac_env_smoke.py`, `zero_residual_check.py`) keep the team
    values. They fly no residual.
  - eval-v2 must take the limits from the model's contract (section 7).

## 2. Network (Po: larger; Claire's note 3: 512-512 approved in principle)

Benchmark (Confirmed; Isaac python, torch 2.14.1+cpu, SB3 2.7.0, no SimulationApp; one full update = 10 epochs × 8
minibatches = 80 optimizer steps, KL stop off = worst case; `config/ppo_config.py` settings):

| net (pi = vf) | actor + critic params | update [s / rollout] | predict [ms / decision] |
|---|---|---|---|
| 256×256 (M6) | 99,848 + 99,073 = 198,921 | 0.178 (M3 in situ: 0.19) | 0.097 |
| 512×512 | 330,760 + 329,217 = 659,977 | 0.26–0.34 (two runs) | 0.11 |
| team CBP net (pi 64-128-256-64 / vf 128-256-256-128) | 214,665 | 0.245 | 0.118 |

Cost of 512×512 per rollout ≈ 0.34 + 2048 × 0.11 ms ≈ 0.57 s, about **1.3 % of a 42.7 s rollout** (≤ 0.4 % for the
update alone): ~7 min over 733 rollouts. **Decided (A12): 512×512 actor and critic, ReLU, every arm** (residual,
residual + CBP, end-to-end), other P1–P6 settings unchanged.

## 3. Continual Backprop for PPO (Po: on/off switch; Claire's note 4)

### 3.1 Reuse (Confirmed)
`continual_backprop.py` (team, blob 0a089bae) is synced unedited (manifest key added, checks 25/25).
`training/ppo_cbp.py` imports its `hidden_layers` and `Layer` (`Layer.reset` uses `_zero_adam_state`); only the
SAC-specific parts are replaced (`ContinualBackprop.__init__`: actor + twin critics + target critics;
`ContinualBackpropSAC`). `ContinualBackpropPPO(PPO)` attaches one team `Layer` per hidden layer of
`mlp_extractor.policy_net` (read by `action_net`) and `value_net` (read by `value_net`), `mirror=None` (no target
network), one optimizer.
- **When:** once per rollout, after `PPO.train()`, with `updates` = optimizer steps actually taken (a step hook
  counts them; KL early stop makes it < 80). Replacing between rollouts keeps PPO on-policy.
- **Off = same code, replacement_rate 0.0**: tested bit-identical to plain PPO (parameters and state after two
  updates). On: tested that replaced units have zero outgoing weights and zero Adam moments, ages reset, and the
  count = int(rate × units × steps).
- **Resume:** `model.save` excludes the layer set (the zip loads with plain `PPO.load`); `state_dict()` /
  `load_state_dict()` keep utility, age, pending, replaced. They are saved as `<model stem>_cbp.pt` next to every
  saved model (074ea3b) and restored on resume; the resume is refused without it.
- Team-module properties, kept as written: replaced units are drawn with PyTorch's default `nn.Linear` init, not
  SB3's orthogonal init. When adjacent tracked layers replace in the same step, the later layer's reset redraws
  whole incoming rows, refilling columns the earlier layer had just zeroed (rare at real rates).

### 3.2 Rate (Claire's arithmetic, corrected where needed)
Rates are per optimizer step. M6 (256×256, same PPO settings) took **10,305 steps in 733 rollouts = 14.06 per rollout**
(KL early stop in 97 % of rollouts), not 80:

| rate | units per 512-unit layer per rollout | replacements per unit over the run |
|---|---|---|
| 1e-4 (team value) | 0.72 (4.1 only at 80 steps) | **1.0** |
| **1e-3 (Proposed)** | 7.2 (1.4 % of the layer) | 10.3 |
| 1.45e-2 (= team SAC per unit of experience) | 104 (20 % per rollout) | 149 |

- The team's SAC plan (`flight6_cbp`, not trained yet) at 1e-4 × ~1,495,000 updates replaces each unit about
  **150 times**, not ~15.
- **Proposed for A12: replacement_rate 1e-3, maturity 50 steps (≈ 3.6 rollouts), decay 0.99 per step, bias
  correction on** (team values except the rate).
  - At 1e-4 CBP would replace each unit about once. A null result there would say nothing about CBP.
  - At 1.45e-2 every rollout would redraw a fifth of every layer, a large perturbation for an on-policy method.
  - 1e-3 gives ~10 renewals per unit, and the replacement count is logged every rollout so the dose is measured,
    not assumed.
- **Decided (Claire, 2026-11-25): 1e-3.**

### 3.3 Dormant units, every run (Claire's note 5)
Per layer, every rollout (rollouts CSV + SB3 logger), from mean |activation| over that rollout's training minibatches:
- `silent_share`: the share of units with mean |activation| == 0 (the team's statistic). This is τ = 0.
- `dormant_share_0.025` and `dormant_share_0.1`: score_i = mean|h_i| / mean_j mean|h_j| ≤ τ, the τ-dormant score of
  Sokar et al. 2023.
- Also `replaced_now`, `replaced_total` and `cbp_updates`. The trainer refuses to continue if `cbp_updates` differs
  from the counted gradient steps.

**Decided (Claire, 2026-11-25):**
- **τ = 0 (the silent share) is the pre-registered dormant measure**, as in Sokar et al.'s own analysis.
- τ 0.025 and 0.1 are logged as **descriptive extras only**.

No-CBP runs use rate 0.0: the same code, nothing replaced.

## 4. Curriculum, budget, wall time

- Curriculum: team **`base`** = `path_sac_config.CURRICULA["base"]` (Confirmed): short_slow < 150k (10–14 m/s,
  turbulence 0.10–0.20, swing 5–15°), turns < 400k (12–17), climbs_loops < 800k (14–20), full (16–22, turbulence
  0.15–0.25, swing 10–25°, 0.3–0.8 s); no calm. `ppo_config.curriculum()` refuses if the team's `TRAIN_RUN` ever
  selects another curriculum (fd6d97a).
- Budget: 1.5M decisions = 733 rollouts = 1,501,184 decisions; PPO settings unchanged (target_kl 0.02, ent 0.001).
- Wall time (Inference): rollout ≈ 2048 / 48 decisions/s (part C, new physics, incl. resets) = 42.7 s + 0.57 s
  (512 update + inference) ≈ 43.3 s → **733 × 43.3 s ≈ 8.8 h** per run (M6: 8.51 h at 256×256).
  - To finish before 08:00, launch by **22:45 at the latest**; 22:30 recommended (smoke test ~10 min earlier the
    same evening).
  - One run per night (Decided): night 1 (2026-11-25) `ppo_newpid_s0_1p5m` (residual, (c), 512×512, CBP off,
    seed 0, 1.5M); night 2 `ppo_newpid_cbp_s0_1p5m` (the same with CBP 1e-3). End-to-end (part E) after its design is
    approved.
- Run ids (Decided): `ppo_newpid_s0_1p5m`, `ppo_newpid_cbp_s0_1p5m`; smoke `smoke_newpid_s0_<n>` /
  `smoke_newpid_cbp_s0_<n>`. Folder `runs/ppo_newpid/<id>/`. CBP is a property of the run id and part of the training
  contract, so the two runs can never resume into each other.

## 5. Code (written, 074ea3b; Confirmed by tests and the Isaac check)
1. `config/newpid_ppo_config.py`, `config/newpid_experiment_config.py` (section 1 decision, 512×512, CBP_OFF /
   CBP_ON, run ids). The M6 / M8 configs are unchanged.
2. `training/ppo_setup.py`: arm `newpid` (env factory applies the override; `ContinualBackpropPPO` build / load).
   `training/train_path_ppo.py --arm newpid`: CBP state saved next to every model, restored on resume (refused
   without it). The rollouts CSV gets `cbp_updates` plus 5 columns per layer. `run_meta` records the limits
   override, the budget record and the parameter counts per launch.
3. `tools/audit_ppo_run.py --arm newpid` checks:
   - `pid_ppo` refuses every model;
   - the contract carries our limits and fraction;
   - each model's CBP state matches its settings, rollouts and optimizer steps;
   - each launch logged the override and passed the budget;
   - `cbp_updates` == gradient steps in every row.
4. `tools/launch_ppo_run.ps1 -Arm newpid`; `tools/check_newpid_env.py` (Isaac gate).
5. Still to do: stage-boundary smoke runs for the new curriculum if wanted (M5c style), and the eval-v2 runner
   before any eval (section 7).

## 6. A12 (FINAL; Claire, 2026-11-25; committed on top of 074ea3b and pushed BEFORE any training)

A12 continues the amendment list A1–A11 of `residual_vs_direct_prespec.md` (section 10). It is recorded in this
document and made public by the push of the commit that adds it. That push comes before the first training run on
the new PID (`ppo_newpid_s0_1p5m`) and before any eval-seed flight with the new physics.

**A12: the new team PID; the residual question restated.**

- **What changes:**
  - **Baseline PID** = team main f0ea730: pole-placement gains (xy 5.36 / 1.6 / 3.8, height 20.78 / 10.94 / 9.48,
    attitude kp 3.275 / 3.275 / 0.748, kd 0.524 / 0.524 / 0.34, yaw ki 0.34), thrust envelope (usable 80 %),
    desaturating mixer, failure rules (tilt 60°, no speed limit, lost_authority 0.5 s), reward soft tilt 35°.
  - **Residual limits** = option (c): 50 % of the PID's training-wind p95 of |PID − hover| per axis (part C, e4ad3ce,
    validation seeds only), rounded to 4 decimals: **2.0134 N thrust, 0.0665 / 0.0650 / 0.0327 N m roll / pitch /
    yaw**. They are set in our code (`config/newpid_ppo_config.py`), not in the team's.
  - **Rotor budget**: our `ROTOR_CORRECTION_FRACTION` = **0.04** (team 0.02) with the team's bound function. The
    worst rotor is 0.8637 N against a 0.9527 N budget (Confirmed in Isaac, 074ea3b). The limits and the fraction are
    in `ppo_contract.json`, so anything expecting the team's limits refuses these models.
  - **Curriculum** = `CURRICULA["base"]` (10–22 m/s; no stage below 10 m/s).
  - **Budget and settings**: 1.5M decisions (733 rollouts). PPO settings P1–P6 unchanged (seed 0, target_kl 0.02,
    ent_coef 0.001) except the network: **512×512 actor and critic, ReLU, for every arm**.
  - **CBP arm** (`ppo_newpid_cbp_s0_1p5m`): same seed, replacement_rate **1e-3 per optimizer step**, maturity 50,
    decay 0.99, bias correction on; CBP once per rollout with the optimizer steps actually taken. The no-CBP arm
    (`ppo_newpid_s0_1p5m`) runs the same code at rate 0.
  - **Dormant units**, logged per layer every rollout in every run. **Pre-registered measure: τ = 0**, the silent
    share (mean |activation| == 0), as in Sokar et al.'s own analysis. τ 0.025 and 0.1 are **descriptive extras
    only**.

- **Expected effect, stated before training: small.**
  - The new PID's attitude loop is stiff (kp 3.275 N m/rad, was 0.2). Roll and pitch have no integral term, so a
    sustained residual torque tilts the drone by only τ / kp_att.
  - Under (c) that is about **1.16° / 1.14°**, worth about **+0.41 m/s² (+4 %) where the 45° tilt cap binds**. The
    tilt cap is the binding part of the horizontal limit at hover.
  - The PID compensates its own thrust for tilt and holds height. So **the thrust residual adds no sustained
    horizontal authority**.
  - Any gain must therefore come from **fast gust rejection**: acting within a decision, faster than the PID's
    loops (section 1.3, quasi-static analysis, Inference).

- **Pre-registered question N1:** does PID + PPO residual (`ppo_newpid_s0_1p5m`, final model, no checkpoint
  selection) still improve on the tuned PID?
  - **Primary profile `gusty_top`** (the top of the training wind), eval seeds **300000–300029**, 6 route types,
    route stage full: 180 paired flights, 30 wind realizations.
  - Statistic: the paired RMSE difference (residual − PID) with a **seed-level (cluster) bootstrap 95 % CI**. Whole
    seeds are resampled with their 6 routes.
  - **N1 holds** if the CI lies entirely below 0 **and** the residual has **no more failures** than PID (count of
    180).
  - **N1 is falsified** if the CI lies entirely above 0, or if the residual fails more often with a seed-level exact
    sign test p < 0.05.
  - Otherwise **inconclusive**.
  - E5 rules 2 and 3 carry over: RMSE is never reported alone when there are failures, and completion is reported.
  - McNemar is reported as in v1, labelled as assuming independent flights.

- **Pre-registered light-wind check H** (the new curriculum never trains below 10 m/s, so light wind must be
  checked):
  - Profiles **training_range** and **unseen_gusts**, same seeds and statistic as N1.
  - **No harm** if the upper end of the seed-level bootstrap 95 % CI of (residual − PID) is **≤ +0.02 m** in both
    profiles and the residual has no more failures.
  - **Harm** if the CI lies entirely above +0.02 m in either profile.
  - Otherwise inconclusive.

- **Secondary, no prediction:** beyond_gusty; strong_range, beyond_strong; outside_range; still_air (reported
  prominently, analysis note (b)).

- **N2 (CBP), descriptive only:** one training seed per arm, so a CBP − no-CBP difference is one training run each.
  It is reported with the same paired evaluation statistics and the dormant shares, but **not tested as an effect of
  CBP**: evaluation randomness is not training randomness.

- **When it was made:**
  - After part C (new PID, validation seeds 400000–400009 only; Claire and Claude have seen those numbers, incl. that
    the new PID alone beats the old PID + PPO in every old profile).
  - Before any eval-seed flight with the new physics, before any model on the new PID, and before any training run.
  - The old-PID results (M6–M9) were also seen; they use other physics and other limits.

- **Why:**
  - The team replaced the PID.
  - The old residual's main mechanism (torque authority past a 1.5 m/s² cap with kp_att 0.2) largely disappears with
    kp_att 3.275 (section 1.3).
  - So whether a residual still helps is an open question, and the test must be fixed before results exist.
  - Not part of A12 or of these runs: the follow-up if N1 is null (section 9).

## 7. eval-v2 outline (Proposed; frozen and hashed before any eval-seed flight)

- **New frozen files:**
  - `evaluation/eval_protocol_v2.py`: profile definitions written as LITERALS, checked at freeze time against the
    team config. eval-v1 derived them at import, which is why its lists drift on f0ea730.
  - A v2 runner: the PID diagnostics read `pid.pid.limits` right after `read()`, as in part C; no three-argument
    `acceleration_capped`.
  - Stats code: v1's plus a seed-cluster bootstrap and the seed-level sign test (A12 N1 and H).
  - A newpid adapter that builds the env through `ppo_setup.make_arm_env(app, "newpid")`, so the model flies with the
    limits its contract records. It refuses a model whose contract differs from `newpid_ppo_config.policy_contract()`.
  - Its own expected hash, code blob IDs, and a refusal if `SHARED_MANIFEST.source_commit` ≠ f0ea730.
- **Same as v1:**
  - eval seeds 300000–300029 (still unseen), validation seeds 400000–400009;
  - 6 route types, route stage full;
  - paired design with a realization guard;
  - `--check0`;
  - completion and the E5 rules.
- **Profiles:**
  - gusty_top (primary, if N1 as proposed);
  - beyond_gusty;
  - strong_range, beyond_strong;
  - training_range, unseen_gusts, outside_range;
  - still_air.
  - Optional: `stage_full` (the exact last training stage).
- **Statistics, new:**
  - Wind is drawn per seed and shared by its 6 routes. Part C: every gusty_top / stage_full / climbs_loops failure
    is seed 400001, in all 6 routes. So the 180 flights per profile are 30 wind realizations, not 180 independent
    pairs.
  - v2 adds a **seed-cluster bootstrap** (resample seeds with their 6 routes) for RMSE differences.
  - It adds a seed-level failure test, e.g. an exact sign test on per-seed failure counts, next to McNemar, which
    is kept as in v1 but labelled as assuming independent flights.
- **Diagnostics:**
  - envelope cap shares (xy / vertical / speed);
  - mixer saturation;
  - torque-not-fit share;
  - residual norm and clip share;
  - dormant shares from training (not evaluation).
- **Comparators:**
  - PID (new);
  - PID + PPO residual 512;
  - PID + PPO residual 512 + CBP;
  - end-to-end PPO (part E, its own adapter);
  - team SAC on the new PID if one exists, descriptive only (as in M7).

## 8. Decisions (Claire, 2026-11-25)
1. Limits: option (c), 50 % of training-wind p95, in our code only, with our fraction 0.04 (section 1).
2. CBP rate 1e-3 (section 3.2). Dormant: τ = 0 pre-registered, τ 0.025 / 0.1 descriptive (section 3.3).
3. N1 on gusty_top, eval seeds 300000–300029, seed-level bootstrap, no more failures. Light-wind harm margin +0.02 m
   on training_range and unseen_gusts (A12 check H).
4. A12 states the small expected effect (section 6). The follow-up if N1 is null goes in this plan, not in A12
   (section 9).
5. Order: CBP code + sync committed (edaca6d) → override with tests (074ea3b) → this document with A12 → privacy scan
   and push before any training → tonight `ppo_newpid_s0_1p5m`, launched by Claire from her Start-menu window after
   a pre-launch gate. Tomorrow night `ppo_newpid_cbp_s0_1p5m`. Part E after its design is approved.

## 9. Follow-up if N1 is null (Proposed; NOT part of A12, not these runs)
If N1 is inconclusive or falsified, the quasi-static argument (section 1.3) says why: a torque/thrust residual on top
of a stiff attitude loop is mostly cancelled by the PID. The next design would put the residual **on the PID's
attitude or acceleration setpoint** instead of its torque. That is, the residual would correct the desired
tilt / acceleration before the attitude loop, so the PID tracks it instead of fighting it. The envelope and tilt cap
would then apply to the corrected setpoint, which keeps the safety limits.

It would need:
- its own limits basis (setpoint units, sized from part C's setpoint distribution);
- an env change in our code (a PathCore subclass that adds the correction to `desired` / the acceleration command;
  no shared edit);
- its own prespec amendment before training.
