r"""Part C (new PID, team main f0ea730): PID-only flights on the VALIDATION seeds. DESCRIPTIVE, NOT eval-v1/eval-v2.

    # Directory: <repo root>\residual_ppo
    & <isaac>\python.bat evaluation\newpid_pid_validation.py fly --profiles training_range,unseen_gusts
    & <venv>\python.exe evaluation\newpid_pid_validation.py summarize

Why a separate script: eval-v1's frozen runner cannot fly this physics (run_protocol.py:143 calls the old
three-argument ReferencePID.acceleration_capped) and must not be edited (protocol v2). This script imports the frozen
eval_protocol_v1 only for its constants (validation seeds, scenarios, route stage) and never its profile lists.

Seeds: validation 400000-400009 only (asserted disjoint from the eval seeds, which stay unseen until eval-v2 is
pre-registered). 6 route types (eval_protocol_v1.SCENARIOS), route stage "full". Controller: zero residual action.

Profiles: the team's EVAL_WIND_PROFILES names given with --profiles, plus "stage_<name>" = the wind of each stage of
path_sac_config.curriculum() (the new training wind, 10-22 m/s), registered IN MEMORY only (no shared edit).

Logged per flight: the trace metrics (path_sac_policy.PathTrace.metrics, as eval-v1), realization fields, and the
shares of physics steps on which the thrust envelope capped xy / vertical / speed and the mixer could not fit torque.
Logged per physics step (for part D): the PID command = final - correction (correction is exactly 0 here), as
|thrust - hover thrust| and |roll|, |pitch|, |yaw| torque. Logged per decision: the newest observation frame (32
features), to count how often each feature sits on the +-OBSERVATION_CLIP clip with the current OBSERVATION_SCALES.

Outputs: results/newpid/pid_validation/ flights_<profile>.csv, steps_<profile>.npz, run_<profile>.json, and
(summarize) summary.json, summary.txt, comparison.csv. Isaac success = "RESULT: DONE" in the log AND the files.
"""
import argparse
import csv
import hashlib
import importlib.util
import json
import sys
import time
from pathlib import Path

RESIDUAL_DIR = Path(__file__).resolve().parents[1]
REPO_DIR = RESIDUAL_DIR.parent
sys.path.insert(0, str(RESIDUAL_DIR / "evaluation"))
sys.path.insert(0, str(RESIDUAL_DIR))

import numpy as np  # noqa: E402

OUT_DIR = RESIDUAL_DIR / "results" / "newpid" / "pid_validation"
OLD_PID = RESIDUAL_DIR / "results" / "eval" / "eval-v1" / "pid_validation" / "flights.csv"
OLD_PPO = RESIDUAL_DIR / "results" / "eval" / "eval-v1" / "ppo_validation" / "ppo_final" / "flights.csv"
EXTRA_SHARED = ("thrust_envelope", "trace_view")      # new at f0ea730; frozen run_common.SHARED lists only 18
EXPECTED_SOURCE = "f0ea730172f6fb19240557b9a056a9e5e79b55b6"
EXPECTED_MASS = 1.6186144
FEATURES = (["pos_err_x", "pos_err_y", "pos_err_z", "vel_err_x", "vel_err_y", "vel_err_z",
             "ref_vel_x", "ref_vel_y", "ref_vel_z", "ref_acc_x", "ref_acc_y", "ref_acc_z",
             "R0_x", "R0_y", "R0_z", "R1_x", "R1_y", "R1_z", "att_err_roll", "att_err_pitch", "att_err_yaw",
             "rate_x", "rate_y", "rate_z", "pid_thrust", "pid_torque_roll", "pid_torque_pitch", "pid_torque_yaw",
             "prev_action_0", "prev_action_1", "prev_action_2", "prev_action_3"])
AXES = ("thrust_offset", "roll_torque", "pitch_torque", "yaw_torque")
PERCENTILES = (50, 95, 99)
REQUESTED = ("training_range", "unseen_gusts", "outside_range", "strong_range", "beyond_strong",
             "gusty_top", "beyond_gusty")
OLD_PROFILES = ("training_range", "unseen_gusts", "outside_range", "strong_range", "beyond_strong")


def say(msg=""):
    print(f"[newpid.C] {msg}", flush=True)


# ---------------------------------------------------------------- fly (Isaac)

class StepLog:
    """Wraps ONE env's sim.step_command (instance attribute; no file edit) and records each physics step."""

    def __init__(self, env):
        self.env, self.active = env, False
        self.cmd, self.flags = [], []
        sim, core = env.sim, env.core
        self.pid = core.pid
        original = sim.step_command
        original_read = core.pid.read
        self.read_limits = {}

        # PathCore.step calls pid.read (the lead-target command it sends) and then pid.integrate, whose second
        # PIDController.update overwrites .limits. So the envelope flags of the SENT command are taken right
        # after read(); the last read() before step_command is the step's own (observe() reads earlier).
        def read(state, sample, saturated):
            out = original_read(state, sample, saturated)
            self.read_limits = dict(core.pid.pid.limits or {})
            return out

        core.pid.read = read

        def recorded(state, total_thrust, roll, pitch, yaw, render=True):
            out = original(state, total_thrust, roll, pitch, yaw, render=render)
            if self.active:
                pid_cmd = np.array([total_thrust, roll, pitch, yaw], dtype=float) - core.correction
                lim = self.read_limits
                self.cmd.append(pid_cmd)
                self.flags.append((bool(lim.get("xy_capped", False)), bool(lim.get("vertical_capped", False)),
                                   bool(lim.get("speed_capped", False)), not bool(getattr(sim, "torque_fits", True)),
                                   bool(out[1])))
            return out

        sim.step_command = recorded


def fly_one(env, steplog, route_stage, route_type, scenario, profile, seed):
    if env.core.pid is not steplog.pid:
        raise RuntimeError("env.core.pid was replaced; the read() wrapper would be lost")
    observation, info = env.reset(seed=seed, options={
        "route_stage": route_stage, "route_type": route_type, "wind_profile": profile})
    initial_obs_sha256 = hashlib.sha256(np.ascontiguousarray(observation).tobytes()).hexdigest()
    n0 = len(steplog.cmd)
    frames = [observation[-32:].copy()]
    steplog.active = True
    zero = np.zeros(4, dtype=np.float32)
    reason = None
    try:
        while True:
            observation, _, terminated, truncated, step_info = env.step(zero)
            frames.append(observation[-32:].copy())
            reason = step_info["failure_reason"]
            if terminated or truncated:
                break
    finally:
        steplog.active = False
    if float(np.max(np.abs(env.core.correction))) != 0.0:
        raise RuntimeError("correction is not zero in a PID-only flight")
    flags = np.array(steplog.flags[n0:], dtype=bool).reshape(-1, 5)
    row = {
        "scenario": scenario, "wind_profile": profile, "seed": int(seed), "route_type": route_type,
        "wind_speed": float(np.linalg.norm(info["wind_mean"])), "wind_seed": info["wind_seed"],
        "route_seconds": info["route_seconds"], "max_decisions": int(env.max_decisions),
        **env.trace.metrics(env.core.reference.path, reason, reason == "too_low", env.core.completion),
        "physics_steps": int(len(flags)),
        "xy_capped_frac": float(flags[:, 0].mean()) if len(flags) else 0.0,
        "vertical_capped_frac": float(flags[:, 1].mean()) if len(flags) else 0.0,
        "speed_capped_frac": float(flags[:, 2].mean()) if len(flags) else 0.0,
        "torque_not_fit_frac": float(flags[:, 3].mean()) if len(flags) else 0.0,
        "mixer_saturated_frac": float(flags[:, 4].mean()) if len(flags) else 0.0,
        "initial_obs_sha256": initial_obs_sha256,
        "wind_mean": [float(v) for v in info["wind_mean"]],
    }
    return row, np.array(frames, dtype=np.float32)


def write_csv(path, rows):
    keys = list(rows[0])
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: (json.dumps(v) if isinstance(v, list) else v) for k, v in r.items()})


def mode_fly(args):
    import run_common as rc                     # frozen helper, used read-only

    checks_line = rc.preflight(say)
    for name in EXTRA_SHARED:
        origin = getattr(importlib.util.find_spec(name), "origin", None)
        if not rc.in_residual(origin):
            raise SystemExit(f"{name} resolves outside residual_ppo: {origin}")
    say(f"import paths: {', '.join(EXTRA_SHARED)} also resolve inside residual_ppo")
    manifest = json.loads((RESIDUAL_DIR / "SHARED_MANIFEST.json").read_text(encoding="utf-8"))
    if manifest["source_commit"] != EXPECTED_SOURCE:
        raise SystemExit(f"manifest source {manifest['source_commit']} != {EXPECTED_SOURCE} (new PID)")

    t_start = time.perf_counter()
    from isaacsim import SimulationApp

    app = SimulationApp({"headless": True})
    env = None
    try:
        import eval_protocol_v1 as protocol     # frozen; constants only
        import path_sac_config
        import path_sac_env
        import sim_config

        seeds = tuple(protocol.VALIDATION_SEEDS)
        if seeds != tuple(range(400_000, 400_010)) or set(seeds) & set(protocol.EVAL_SEEDS):
            raise SystemExit("validation seeds are not 400000-400009 or overlap the eval seeds")
        scenarios = dict(protocol.SCENARIOS)
        registry = path_sac_config.EVAL_WIND_PROFILES
        stage_profiles = {}
        for stage in path_sac_config.curriculum():
            name = f"stage_{stage['name']}"
            if name in registry:
                raise SystemExit(f"{name} already exists in EVAL_WIND_PROFILES")
            registry[name] = json.loads(json.dumps(stage["wind"]))   # in memory only
            stage_profiles[name] = registry[name]
        profiles = tuple(args.profiles.split(","))
        unknown = [p for p in profiles if p not in registry]
        if unknown:
            raise SystemExit(f"unknown profiles {unknown}; known: {sorted(registry)}")

        env = path_sac_env.make_path_sac_env(app)
        mass = float(env.sim.total_mass)
        hesai = rc.hesai_report(env.sim)
        say(f"total_mass_kg {mass:.7f} (expected {EXPECTED_MASS}); HESAI {hesai.get('hesai_mass_contribution_kg')} kg")
        if abs(mass - EXPECTED_MASS) > 1e-6:
            raise SystemExit("total mass differs from every earlier run")
        hover = float(env.core.hover_thrust)
        steplog = StepLog(env)
        OUT_DIR.mkdir(parents=True, exist_ok=True)

        for profile in profiles:
            out_csv = OUT_DIR / f"flights_{profile}.csv"
            if out_csv.exists() and not args.overwrite:
                raise SystemExit(f"{out_csv.name} exists (use --overwrite)")
            steplog.cmd.clear(), steplog.flags.clear()
            rows, frames, owners_steps, owners_frames = [], [], [], []
            t0 = time.perf_counter()
            for scenario, route_type in scenarios.items():
                for seed in seeds:
                    n0 = len(steplog.cmd)
                    row, f = fly_one(env, steplog, protocol.ROUTE_STAGE, route_type, scenario, profile, seed)
                    owners_steps.append(np.full(len(steplog.cmd) - n0, len(rows), dtype=np.int16))
                    owners_frames.append(np.full(len(f), len(rows), dtype=np.int16))
                    rows.append(row)
                    frames.append(f)
                    say(f"{profile:<18} {scenario:<13} {seed} rmse {row['position_rmse']:.3f} "
                        f"maxdev {row['max_deviation']:.3f} {row['failure_reason'] or 'ok'}"
                        f"{' settled' if row['completed'] else ''} steps {row['physics_steps']}")
            cmd = np.array(steplog.cmd, dtype=float).reshape(-1, 4)
            flags = np.array(steplog.flags, dtype=bool).reshape(-1, 5)
            obs = np.concatenate(frames)
            if not (np.all(np.isfinite(cmd)) and np.all(np.isfinite(obs))):
                raise RuntimeError("non-finite PID command or observation")
            write_csv(out_csv, rows)
            np.savez_compressed(
                OUT_DIR / f"steps_{profile}.npz",
                abs_cmd=np.abs(np.column_stack([cmd[:, 0] - hover, cmd[:, 1:]])).astype(np.float32),
                signed_cmd=np.column_stack([cmd[:, 0] - hover, cmd[:, 1:]]).astype(np.float32),
                flags=flags, step_flight=np.concatenate(owners_steps),
                obs_newest=obs, obs_flight=np.concatenate(owners_frames))
            meta = {
                "profile": profile, "profile_definition": registry[profile],
                "profile_source": "path_sac_config.curriculum() stage wind (in memory)" if profile in stage_profiles
                else "path_sac_config.EVAL_WIND_PROFILES",
                "seeds": list(seeds), "scenarios": scenarios, "route_stage": protocol.ROUTE_STAGE,
                "flights": len(rows), "physics_steps": int(len(cmd)), "decision_frames": int(len(obs)),
                "wall_s": time.perf_counter() - t0, "hover_thrust_N": hover, "total_mass_kg": mass,
                "hesai": hesai, "checks": checks_line, "manifest_source_commit": manifest["source_commit"],
                "git": rc.git_info(), "isaac_version": rc.isaac_version(),
                "python": sys.version.split()[0], "numpy": np.__version__,
                "pid_gains": sim_config.PID, "thrust_envelope": sim_config.THRUST_ENVELOPE,
                "failure": path_sac_config.FAILURE, "residual_limits": path_sac_config.RESIDUAL_LIMITS,
                "observation_scales": path_sac_config.OBSERVATION_SCALES,
                "observation_clip": path_sac_config.OBSERVATION_CLIP,
                "outside_residual_modules": rc.loaded_outside_residual(),
            }
            (OUT_DIR / f"run_{profile}.json").write_text(json.dumps(meta, indent=2, default=str), encoding="utf-8")
            say(f"{profile}: {len(rows)} flights, {len(cmd)} physics steps, {meta['wall_s']:.0f} s -> {out_csv.name}")
        if rc.loaded_outside_residual():
            raise SystemExit(f"modules loaded outside residual_ppo: {rc.loaded_outside_residual()}")
        say(f"total wall {time.perf_counter() - t_start:.0f} s")
        print("RESULT: DONE", flush=True)
    finally:
        if env is not None:
            env.close()
        app.close()


# ---------------------------------------------------------------- summarize (any interpreter)

def read_csv(path):
    with open(path, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def as_bool(x):
    return str(x) == "True"


def profile_block(rows):
    rmse = [float(r["position_rmse"]) for r in rows]
    ok = [float(r["position_rmse"]) for r in rows if not as_bool(r["failed"])]
    reasons = {}
    for r in rows:
        if as_bool(r["failed"]):
            reasons[r["failure_reason"]] = reasons.get(r["failure_reason"], 0) + 1
    return {
        "flights": len(rows),
        "mean_rmse_all": float(np.mean(rmse)),
        "mean_rmse_not_failed": float(np.mean(ok)) if ok else None,
        "mean_max_deviation_all": float(np.mean([float(r["max_deviation"]) for r in rows])),
        "failures": sum(as_bool(r["failed"]) for r in rows), "failure_reasons": reasons,
        "settled": sum(as_bool(r["completed"]) for r in rows),
    }


def mode_summarize(args):
    sys.path.insert(0, str(RESIDUAL_DIR))
    import path_sac_config

    scales = path_sac_config.OBSERVATION_SCALES
    clip = float(path_sac_config.OBSERVATION_CLIP)
    files = sorted(OUT_DIR.glob("flights_*.csv"))
    profiles = [f.stem[len("flights_"):] for f in files]
    old_pid = read_csv(OLD_PID)
    old_ppo = read_csv(OLD_PPO)
    summary = {"note": "DESCRIPTIVE. New PID (f0ea730: pole-placement gains, thrust envelope, desaturating mixer, "
                       "new failure rules incl. lost_authority, gusty swinging wind keys) vs OLD records flown at "
                       "61d2722/6c6e549-era code (old PID, fixed caps, clipping mixer, old failure rules). Same "
                       "validation seeds and profile definitions where names match; physics, mixer and failure "
                       "rules differ, so differences are NOT controller-only effects.",
               "profiles": {}, "actuators": {}, "observation_clip": {}, "realization_match": {}}
    pooled_abs, pooled_names = [], []
    for profile, f in zip(profiles, files):
        rows = read_csv(f)
        block = {"new_pid": profile_block(rows)}
        caps = {k: float(np.mean([float(r[k]) for r in rows])) for k in
                ("xy_capped_frac", "vertical_capped_frac", "speed_capped_frac", "torque_not_fit_frac",
                 "mixer_saturated_frac")}
        block["new_pid"]["mean_step_fractions"] = caps
        if profile in OLD_PROFILES:
            for label, old in (("old_pid", old_pid), ("old_pid_ppo_final", old_ppo)):
                sub = [r for r in old if r["wind_profile"] == profile]
                block[label] = profile_block(sub)
            index = {(r["scenario"], r["seed"]): r for r in old_pid if r["wind_profile"] == profile}
            same = {k: 0 for k in ("wind_seed", "wind_speed", "route_seconds", "max_decisions")}
            for r in rows:
                o = index[(r["scenario"], r["seed"])]
                same["wind_seed"] += int(r["wind_seed"] == o["wind_seed"])
                same["wind_speed"] += int(float(r["wind_speed"]) == float(o["wind_speed"]))
                same["route_seconds"] += int(float(r["route_seconds"]) == float(o["route_seconds"]))
                same["max_decisions"] += int(int(r["max_decisions"]) == int(o["max_decisions"]))
            summary["realization_match"][profile] = {k: f"{v}/{len(rows)}" for k, v in same.items()}
        summary["profiles"][profile] = block

        d = np.load(OUT_DIR / f"steps_{profile}.npz")
        a = d["abs_cmd"].astype(float)
        summary["actuators"][profile] = {
            ax: {**{f"p{q}": float(np.percentile(a[:, i], q)) for q in PERCENTILES}, "max": float(a[:, i].max())}
            for i, ax in enumerate(AXES)}
        summary["actuators"][profile]["physics_steps"] = int(len(a))
        if profile.startswith("stage_"):
            pooled_abs.append(a), pooled_names.append(profile)
        o = np.abs(d["obs_newest"].astype(float))
        hits = (o >= clip - 1e-6).mean(axis=0)
        summary["observation_clip"][profile] = {
            "decision_frames": int(len(o)),
            "clip_fraction": {n: float(h) for n, h in zip(FEATURES, hits)},
            "p99_abs": {n: float(v) for n, v in zip(FEATURES, np.percentile(o, 99, axis=0))},
        }
    if pooled_abs:
        a = np.concatenate(pooled_abs)
        summary["actuators"]["training_wind_pooled"] = {
            "profiles": pooled_names, "physics_steps": int(len(a)),
            **{ax: {**{f"p{q}": float(np.percentile(a[:, i], q)) for q in PERCENTILES}, "max": float(a[:, i].max())}
               for i, ax in enumerate(AXES)}}
    # What the current scales mean: feature value 10 = this many physical units.
    summary["scale_at_clip"] = {"pid_thrust_N": clip * scales["pid_thrust"], "pid_torque_Nm": clip * scales["pid_torque"],
                                "attitude_error_rad": clip * scales["attitude_error"],
                                "rate_rad_s": clip * scales["angular_velocity"]}
    summary["residual_limits"] = path_sac_config.RESIDUAL_LIMITS
    # The per-step .npz files stay on disk, out of git (size); their hashes let the percentiles above be re-checked.
    summary["npz_sha256"] = {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                             for p in sorted(OUT_DIR.glob("steps_*.npz"))}
    (OUT_DIR / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    lines = [summary["note"], ""]
    hdr = f"{'profile':<20}{'controller':<20}{'RMSE all':>9}{'RMSE ok':>9}{'maxdev':>8}{'fail':>6}{'settled':>8}  reasons"
    lines.append(hdr)
    comp = []
    for profile in profiles:
        for label, b in summary["profiles"][profile].items():
            ok = "-" if b["mean_rmse_not_failed"] is None else f"{b['mean_rmse_not_failed']:.3f}"
            lines.append(f"{profile:<20}{label:<20}{b['mean_rmse_all']:>9.3f}{ok:>9}{b['mean_max_deviation_all']:>8.3f}"
                         f"{b['failures']:>4}/{b['flights']:<3}{b['settled']:>4}/{b['flights']:<3} {b['failure_reasons'] or ''}")
            comp.append({"profile": profile, "controller": label, **{k: v for k, v in b.items()
                                                                       if k not in ("failure_reasons", "mean_step_fractions")},
                         "failure_reasons": json.dumps(b["failure_reasons"])})
    lines += ["", "Realizations vs old PID records (same seed): " + json.dumps(summary["realization_match"]), "",
              f"{'actuators |PID - hover|':<24}" + "".join(f"{ax:>34}" for ax in AXES),
              f"{'':<24}" + "".join(f"{'p50 / p95 / p99 / max':>34}" for _ in AXES)]
    for name, blk in summary["actuators"].items():
        lines.append(f"{name:<24}" + "".join(
            f"{blk[ax]['p50']:>8.4f}{blk[ax]['p95']:>8.4f}{blk[ax]['p99']:>8.4f}{blk[ax]['max']:>10.4f}" for ax in AXES))
    lines += ["", f"observation features on the +-{clip:g} clip (share of decisions; only features > 0 anywhere):"]
    any_hit = [n for n in FEATURES if any(summary["observation_clip"][p]["clip_fraction"][n] > 0 for p in profiles)]
    lines.append(f"{'profile':<20}" + "".join(f"{n:>18}" for n in any_hit))
    for p in profiles:
        lines.append(f"{p:<20}" + "".join(f"{summary['observation_clip'][p]['clip_fraction'][n]:>18.4f}" for n in any_hit))
    (OUT_DIR / "summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    write_csv(OUT_DIR / "comparison.csv", comp)
    print("\n".join(lines))
    print("written: summary.json, summary.txt, comparison.csv")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="mode", required=True)
    f = sub.add_parser("fly")
    f.add_argument("--profiles", required=True, help="comma list; stage_<name> = curriculum stage wind")
    f.add_argument("--overwrite", action="store_true")
    sub.add_parser("summarize")
    args = ap.parse_args()
    mode_fly(args) if args.mode == "fly" else mode_summarize(args)


if __name__ == "__main__":
    main()
