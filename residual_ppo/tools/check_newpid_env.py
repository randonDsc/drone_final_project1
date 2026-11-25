"""M10 gate (Isaac half): the newpid limits override on the REAL env, built exactly as the trainer builds it.

    # Directory: <repo root>
    & "<Isaac Sim>\\python.bat" residual_ppo\\tools\\check_newpid_env.py

Checks (one PASS/FAIL line each, then RESULT: PASS / RESULT: FAIL; writes results/m10/check_newpid_env.json):
  N1  ppo_setup.make_arm_env(app, "newpid"): core.limits == config/newpid_ppo_config.limits_array(); the budget
      record says ok, fraction 0.04, worst rotor <= budget (logged at startup, as in a training run)
  N2  the team module constants are unchanged (RESIDUAL_LIMITS, ROTOR_CORRECTION_FRACTION) and the shared files
      still match the manifest (preflight checks line)
  N3  mass 1.6186144 kg, HESAI 0 kg
  N4  zero action == exact PID command: the same training-type seed flown with zero action under the TEAM limits and
      under OUR limits sends bit-identical commands to the motors on every physics step (and identical observations)
  N5  a unit action on one axis at the first decision changes the first sent command by exactly that axis' limit
      (ours), within 1e-12 relative (float addition), and nothing else

Seed 12345 is a training-type seed (not an eval/validation seed); resets take no options (training resets).
"""
import json
import sys
from pathlib import Path

RESIDUAL_DIR = Path(__file__).resolve().parents[1]
REPO_DIR = RESIDUAL_DIR.parent
sys.path.insert(0, str(RESIDUAL_DIR))
sys.path.insert(1, str(RESIDUAL_DIR / "evaluation"))
sys.path.insert(2, str(RESIDUAL_DIR / "training"))

import numpy as np  # noqa: E402

import run_common as rc  # noqa: E402

SEED = 12345
DECISIONS = 30
EXPECTED_MASS = 1.6186144
OUT = RESIDUAL_DIR / "results" / "m10" / "check_newpid_env.json"


def say(msg=""):
    print(f"[M10.check] {msg}", flush=True)


def main():
    check_line = rc.preflight(say)
    from config import experiment_config, newpid_ppo_config as npc

    if SEED in experiment_config.forbidden_reset_seeds():
        raise SystemExit(f"seed {SEED} is an eval/validation seed")
    from isaacsim import SimulationApp

    app = SimulationApp({"headless": True})
    results, record = [], {"seed": SEED, "decisions": DECISIONS, "checks_line": check_line}

    def check(name, ok, detail=""):
        results.append(bool(ok))
        record.setdefault("checks", []).append({"name": name, "pass": bool(ok), "detail": detail})
        say(f"{'PASS' if ok else 'FAIL'}  {name}" + (f": {detail}" if detail else ""))

    try:
        import hover_task
        import path_sac_config
        import ppo_setup

        env = ppo_setup.make_arm_env(app, "newpid", log=say)
        core, sim = env.core, env.sim
        ours, team = npc.limits_array(), hover_task.residual_limits_array(path_sac_config.RESIDUAL_LIMITS)
        lo = env.limits_override
        record["limits_override"] = lo
        check("N1 override applied + budget", np.array_equal(core.limits, ours) and lo["ok"] and lo["fraction"] == 0.04
              and lo["worst_N"] <= lo["budget_N"],
              f"core.limits {core.limits.tolist()}; worst {lo['worst_N']:.4f} N <= budget {lo['budget_N']:.4f} N "
              f"(x{lo['worst_over_budget']:.3f}); team limits {lo['team_limits']}")
        check("N2 team constants unchanged + manifest", path_sac_config.RESIDUAL_LIMITS ==
              {"thrust": 0.8, "roll_torque": 0.05, "pitch_torque": 0.03, "yaw_torque": 0.02}
              and path_sac_config.ROTOR_CORRECTION_FRACTION == 0.02 and "FAIL" not in check_line, check_line)
        hesai = rc.hesai_report(sim)
        record["total_mass_kg"], record["hesai"] = float(sim.total_mass), hesai
        check("N3 mass + HESAI", abs(sim.total_mass - EXPECTED_MASS) < 1e-6
              and hesai["hesai_mass_contribution_kg"] == 0, f"mass {sim.total_mass:.7f}, HESAI "
              f"{hesai['hesai_mass_contribution_kg']}")

        sent = []
        original = sim.step_command

        def recorded(state, total_thrust, roll, pitch, yaw, render=True):
            sent.append((float(total_thrust), float(roll), float(pitch), float(yaw)))
            return original(state, total_thrust, roll, pitch, yaw, render=render)

        sim.step_command = recorded
        env.set_training_step(0)

        def fly(limits, first_action, decisions):
            core.limits = np.array(limits, dtype=float)
            sent.clear()
            obs, _ = env.reset(seed=SEED)
            observations = [obs.copy()]
            for k in range(decisions):
                action = first_action if k == 0 else np.zeros(4, np.float32)
                obs, _, terminated, truncated, _ = env.step(action)
                observations.append(obs.copy())
                if terminated or truncated:
                    break
            return np.array(sent), np.array(observations)

        zero = np.zeros(4, np.float32)
        a_cmd, a_obs = fly(team, zero, DECISIONS)
        b_cmd, b_obs = fly(ours, zero, DECISIONS)
        same = a_cmd.shape == b_cmd.shape and np.array_equal(a_cmd, b_cmd) and np.array_equal(a_obs, b_obs)
        record["zero_action"] = {"physics_steps": int(len(a_cmd)), "max_abs_command_diff":
                                 float(np.max(np.abs(a_cmd - b_cmd))) if a_cmd.shape == b_cmd.shape else None}
        check("N4 zero action: team limits vs ours, bit-identical commands + observations", same,
              f"{len(a_cmd)} vs {len(b_cmd)} physics steps, {len(a_obs)} observations")

        unit = []
        for i in range(4):
            e = np.zeros(4, np.float32)
            e[i] = 1.0
            cmd, _ = fly(ours, e, 1)
            d = cmd[0] - a_cmd[0]
            expected = np.zeros(4)
            expected[i] = ours[i]
            err = np.abs(d - expected)
            tol = 1e-12 * np.maximum(1.0, np.abs(a_cmd[0]))
            unit.append({"axis": i, "diff": d.tolist(), "expected": expected.tolist(), "ok": bool(np.all(err <= tol))})
        record["unit_actions"] = unit
        check("N5 unit action per axis adds exactly our limit at the first physics step", all(u["ok"] for u in unit),
              "; ".join(f"axis {u['axis']}: {np.round(u['diff'], 6).tolist()}" for u in unit))
        core.limits = ours.copy()
        sim.step_command = original
        check("limits restored", np.array_equal(core.limits, ours))
    finally:
        ok = bool(results) and all(results)
        record.update(result="PASS" if ok else "FAIL", git=rc.git_info(), isaac_sim=rc.isaac_version())
        OUT.parent.mkdir(parents=True, exist_ok=True)
        OUT.write_text(json.dumps(record, indent=2, default=str) + "\n", encoding="utf-8")
        say(f"written: {OUT.relative_to(REPO_DIR).as_posix()}")
        say(f"{sum(results)}/{len(results)} checks passed")
        say("RESULT: PASS" if ok else "RESULT: FAIL")
        app.close()


if __name__ == "__main__":
    main()
