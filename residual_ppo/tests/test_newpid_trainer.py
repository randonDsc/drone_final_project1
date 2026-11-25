"""M10: the training script's newpid / CBP path (rollouts CSV columns, CBP state next to every saved model, resume
state), driven by the REAL TrainingCallback and RunFiles.save_model on a dummy env. No Isaac.

Small n_steps / net for speed; CBP on with maturity 0 so replacements happen. The Isaac half is the smoke run.

Run from residual_ppo:  python -m unittest tests.test_newpid_trainer
"""
import csv
import json
import sys
import tempfile
import types
import unittest
from pathlib import Path

import numpy as np

RESIDUAL_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RESIDUAL_DIR))
sys.path.insert(1, str(RESIDUAL_DIR / "evaluation"))
sys.path.insert(2, str(RESIDUAL_DIR / "training"))

try:
    import torch
    import gymnasium as gym
    from stable_baselines3.common.logger import configure
    from stable_baselines3.common.vec_env import DummyVecEnv
    HAVE_TORCH = True
except ImportError:                                   # pragma: no cover
    HAVE_TORCH = False

N_STEPS = 128
SETTINGS = {"replacement_rate": 0.01, "maturity": 0, "decay": 0.99, "bias_correction": True}

if HAVE_TORCH:
    class FakePathEnv(gym.Env):
        """The info keys TrainingCallback reads from PathSacEnv.step; episodes of 50 decisions."""
        observation_space = gym.spaces.Box(-10, 10, (128,), np.float32)
        action_space = gym.spaces.Box(-1, 1, (4,), np.float32)

        def __init__(self):
            self.t, self.rng, self.training_step = 0, np.random.default_rng(0), 0

        def set_training_step(self, n):
            self.training_step = n

        def reset(self, seed=None, options=None):
            self.t = 0
            return self.rng.normal(size=128).astype(np.float32), {}

        def step(self, a):
            self.t += 1
            done = self.t >= 50
            info = {"stage": "short_slow", "costs": {"position": 0.1}, "position_error": 0.05,
                    "residual_norm": float(np.linalg.norm(a)), "saturated_steps": 0, "physics_steps": 12,
                    "failure_reason": None, "completed": True, "route_type": "straight"}
            return self.rng.normal(size=128).astype(np.float32), -0.1, False, done, info


@unittest.skipUnless(HAVE_TORCH, "torch / SB3 not installed")
class TrainerCbpPath(unittest.TestCase):
    def test_csv_columns_sidecars_and_resume_state(self):
        import ppo_cbp
        import ppo_setup
        import run_files as rf
        import train_path_ppo as tp
        from config import newpid_experiment_config as nec
        from config import newpid_ppo_config as npc

        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp) / "run"
            settings = {**nec.run_settings("smoke_newpid_cbp_s0_1"), "checkpoint_interval": 192, "cbp": SETTINGS}
            ctx = {"args": types.SimpleNamespace(arm="newpid", run_id="smoke_newpid_cbp_s0_1", mode="fresh",
                                                 inject_nan_at=None),
                   "settings": settings, "run_dir": run, "ckpt_dir": run / "checkpoints", "contract": {},
                   "forbidden": frozenset(), "check_line": "test", "ec": nec, "ppo_config": npc,
                   "git_blocking": [], "source": None, "state": None, "counters": rf.new_counters(),
                   "stage_stats": {}, "reseed": None, "start_timesteps": 0}
            files = tp.RunFiles(ctx)
            for d in (files.run_dir, files.ckpt_dir, files.log_dir):
                d.mkdir(parents=True, exist_ok=True)
            files.launch = 1
            env = FakePathEnv()
            model = ppo_cbp.ContinualBackpropPPO(
                "MlpPolicy", DummyVecEnv([lambda: env]), n_steps=N_STEPS, batch_size=64, n_epochs=4, seed=0,
                target_kl=None, device="cpu", verbose=0,
                policy_kwargs={"net_arch": {"pi": [64, 64], "vf": [64, 64]}, "activation_fn": torch.nn.ReLU})
            layers = model.attach_layers(SETTINGS, npc.DORMANT_TAUS_DESCRIPTIVE)
            model.set_logger(configure(None, [""]))
            grad = ppo_setup.count_gradient_steps(model.policy.optimizer)
            callback = tp.make_callback(ctx, files, env, grad, lambda m: None, layer_set=layers)
            model.learn(4 * N_STEPS, callback=callback)
            final = run / "final_model.zip"
            files.save_model(model, final, "final", ctx["counters"], ctx["stage_stats"])

            with open(files.log_dir / f"rollouts_{files.stamp}.csv", newline="", encoding="utf-8") as fh:
                rows = list(csv.DictReader(fh))
            self.assertEqual(len(rows), 4)
            self.assertEqual(list(rows[0])[-len(tp.cbp_columns(layers)):], tp.cbp_columns(layers))
            self.assertTrue(all(r["cbp_updates"] == r["gradient_steps"] == str(4 * N_STEPS // 64) for r in rows))
            self.assertGreater(sum(int(r[f"{l.name}_replaced_now"]) for r in rows for l in layers.layers), 0)
            for r in rows:
                for l in layers.layers:
                    self.assertTrue(0.0 <= float(r[f"{l.name}_silent_share"]) <= 1.0)

            ckpts = sorted((run / "checkpoints").glob("ppo_*_steps.zip"))
            self.assertEqual([q.name for q in ckpts], ["ppo_192_steps.zip", "ppo_384_steps.zip"])
            for m in [*ckpts, final]:      # the audit's CBP-state check
                cs = torch.load(str(nec.cbp_state_path(m)), weights_only=True)
                st = json.loads(rf.state_path(m).read_text(encoding="utf-8"))["counters"]
                self.assertEqual(cs["settings"], SETTINGS)
                self.assertEqual((cs["rollouts"], cs["optimizer_steps"]), (st["rollouts"], st["gradient_steps"]), m)
            self.assertEqual(rf.leftover_partials(run), [])

            # resume from the 384 checkpoint: weights and CBP state come back together
            q = run / "checkpoints" / "ppo_384_steps.zip"
            cs = torch.load(str(nec.cbp_state_path(q)), weights_only=True)
            again = ppo_setup.load_model(q, DummyVecEnv([FakePathEnv]), cbp=SETTINGS, cbp_state=cs)
            for name, saved in cs["layers"].items():
                layer = next(l for l in again.layer_set.layers if l.name == name)
                self.assertTrue(torch.equal(layer.utility, saved["utility"]))
                self.assertEqual(layer.replaced, saved["replaced"])
            self.assertEqual(again.layer_set.optimizer_steps, 2 * (4 * N_STEPS // 64))


if __name__ == "__main__":
    unittest.main()
