"""M10 newpid arm: residual-limits override, our rotor budget, contracts, run ids, CBP wiring. No Isaac.

The Isaac half (the override on the real PathCore, zero action == the PID command sent to the motors, bit-exact) is
tools/check_newpid_env.py.

Run from residual_ppo:  python -m unittest tests.test_newpid_override
"""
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

import controllers  # noqa: E402
import hover_task  # noqa: E402
import path_sac_config  # noqa: E402
import path_sac_policy  # noqa: E402
from config import newpid_experiment_config as nec  # noqa: E402
from config import newpid_ppo_config as npc  # noqa: E402

try:
    import torch  # noqa: F401
    import stable_baselines3  # noqa: F401
    HAVE_TORCH = True
except ImportError:                                   # pragma: no cover
    HAVE_TORCH = False

# Geometry measured in Isaac on the new-PID scene (2026-11-25, PathCore's own inputs: sim.allocation_matrix and
# read_total_com_in_body_frame), the same values the team check used in part D. Mass = M1.5 total mass.
ALLOCATION = np.array([[1.0, 1.0, 1.0, 1.0],
                       [-0.20671639, 0.21875414, 0.20257577, -0.2223458],
                       [-0.13798545, 0.12511168, -0.138, 0.1241536],
                       [-0.06, -0.06, 0.06, 0.06]])
COM = np.array([0.0005432561130693792, -0.00016615863996259205, 0.0016967754028195392])
MASS = 1.6186144
TEAM_LIMITS = {"thrust": 0.8, "roll_torque": 0.05, "pitch_torque": 0.03, "yaw_torque": 0.02}


def stub_core(mass=MASS):
    sim = types.SimpleNamespace(allocation_matrix=ALLOCATION, total_mass=mass, max_rotor_thrust=7.0664)
    return types.SimpleNamespace(sim=sim, limits=hover_task.residual_limits_array(path_sac_config.RESIDUAL_LIMITS),
                                 action=np.zeros(4, np.float32), previous_action=np.zeros(4, np.float32),
                                 correction=np.zeros(4))


class Limits(unittest.TestCase):
    def test_option_c_values_and_order(self):
        self.assertEqual(npc.limits_array().tolist(), [2.0134, 0.0665, 0.0650, 0.0327])
        self.assertEqual(npc.ROTOR_CORRECTION_FRACTION, 0.04)
        p95 = [4.026828646659851, 0.13305671513080597, 0.12992315366864204, 0.06531431339681149]   # part C
        np.testing.assert_allclose(npc.limits_array(), np.round(0.5 * np.array(p95), 4), rtol=0, atol=0)

    def test_team_module_constants_untouched(self):
        self.assertEqual(path_sac_config.RESIDUAL_LIMITS, TEAM_LIMITS)
        self.assertEqual(path_sac_config.ROTOR_CORRECTION_FRACTION, 0.02)

    def test_budget_passes_at_004_and_fails_at_002(self):
        ours = npc.newpid_budget(ALLOCATION, COM, MASS)
        self.assertTrue(ours["ok"])
        self.assertAlmostEqual(ours["budget_N"], 0.04 * 1.5 * MASS * 9.81, places=12)
        self.assertAlmostEqual(ours["worst_N"], 0.8635, places=3)
        team_fraction = npc.newpid_budget(ALLOCATION, COM, MASS, fraction=0.02)
        self.assertFalse(team_fraction["ok"])
        # the team limits at the team fraction reproduce the team check (0.4068 N <= 0.4764 N)
        team = npc.newpid_budget(ALLOCATION, COM, MASS, limits=hover_task.residual_limits_array(TEAM_LIMITS),
                                 fraction=0.02)
        self.assertTrue(team["ok"])
        self.assertAlmostEqual(team["worst_N"], 0.40684, places=4)
        # the smallest passing fraction is the part D figure (>= 0.03625)
        self.assertAlmostEqual(ours["worst_N"] / (1.5 * MASS * 9.81), 0.03625, places=4)

    def test_bound_is_the_team_function(self):
        bound = path_sac_policy.rotor_correction_bound(ALLOCATION, npc.limits_array(), COM)
        self.assertEqual(npc.newpid_budget(ALLOCATION, COM, MASS)["worst_rotor_bound_N"], bound.tolist())

    def test_apply_limits_replaces_core_limits_and_logs(self):
        core, lines = stub_core(), []
        record = npc.apply_limits(core, log=lines.append, com_offset=COM)
        self.assertTrue(np.array_equal(core.limits, npc.limits_array()))
        self.assertEqual(record["team_limits"], [0.8, 0.05, 0.03, 0.02])
        self.assertEqual(record["fraction"], 0.04)
        self.assertEqual(len(lines), 1)
        self.assertIn("worst / budget", lines[0])

    def test_apply_limits_refuses_when_over_budget(self):
        core = stub_core(mass=0.5)        # budget 0.04 * 1.5 * 0.5 * 9.81 = 0.29 N < 0.86 N
        before = core.limits.copy()
        with self.assertRaises(npc.BudgetRefused):
            npc.apply_limits(core, log=lambda m: None, com_offset=COM)
        self.assertTrue(np.array_equal(core.limits, before))           # nothing replaced


class ZeroAction(unittest.TestCase):
    """PathCore.apply_action (team code) on our limits: correction = clip(a) * limits; zero -> exactly 0."""

    def setUp(self):
        self.core = stub_core()
        npc.apply_limits(self.core, log=lambda m: None, com_offset=COM)

    def test_zero_action_gives_an_exactly_zero_correction(self):
        path_sac_policy.PathCore.apply_action(self.core, np.zeros(4, np.float32))
        self.assertTrue(np.array_equal(self.core.correction, np.zeros(4)))
        command = np.array([15.878, -0.0123, 0.0456, 1e-9])
        final = command + self.core.correction                        # PathCore.step: final = command + correction
        self.assertTrue(np.array_equal(final, command))

    def test_unit_actions_give_the_limits_and_are_clipped(self):
        for i in range(4):
            a = np.zeros(4, np.float32)
            a[i] = 3.0                                                   # clipped to +1
            path_sac_policy.PathCore.apply_action(self.core, a)
            expected = np.zeros(4)
            expected[i] = npc.limits_array()[i]
            self.assertTrue(np.array_equal(self.core.correction, expected), i)


class Contracts(unittest.TestCase):
    def test_policy_group_differs_only_in_limits_and_fraction(self):
        team = json.loads(json.dumps(path_sac_config.policy_contract()))
        ours = json.loads(json.dumps(npc.policy_contract()))
        self.assertEqual(sorted(k for k in set(team) | set(ours) if team.get(k) != ours.get(k)),
                         ["residual_limits", "rotor_correction_fraction"])
        self.assertEqual(ours["residual_limits"], {"thrust": 2.0134, "roll_torque": 0.0665, "pitch_torque": 0.065,
                                                   "yaw_torque": 0.0327})

    def test_frozen_pid_ppo_adapter_refuses_a_newpid_model(self):
        with tempfile.TemporaryDirectory() as tmp:
            model = Path(tmp) / "final_model.zip"
            model.write_bytes(b"not a zip: the refusal happens before SB3 reads it")
            settings = nec.run_settings("ppo_newpid_s0_1p5m")
            (Path(tmp) / controllers.PPO_CONTRACT_FILE).write_text(json.dumps(nec.run_contract(settings)),
                                                                   encoding="utf-8")
            with self.assertRaisesRegex(controllers.ControllerRefused, "residual_limits"):
                controllers.check_ppo_contract(model)

    def test_training_contract_records_net_and_cbp(self):
        off = nec.run_contract(nec.run_settings("ppo_newpid_s0_1p5m"))
        on = nec.run_contract(nec.run_settings("ppo_newpid_cbp_s0_1p5m"))
        self.assertEqual(off["policy"], on["policy"])
        self.assertEqual(off["training"]["policy_kwargs"]["net_arch"], {"pi": [512, 512], "vf": [512, 512]})
        self.assertEqual(off["training"]["continual_backprop"]["replacement_rate"], 0.0)
        self.assertEqual(on["training"]["continual_backprop"]["replacement_rate"], 1e-3)
        self.assertEqual(on["training"]["continual_backprop"]["dormant_tau_primary"], 0.0)
        diff = sorted(k for k in off["training"] if off["training"][k] != on["training"][k])
        self.assertEqual(diff, ["continual_backprop"])
        self.assertEqual(off["training"]["ppo"], __import__("config.ppo_config").ppo_config.PPO)


class RunIds(unittest.TestCase):
    def test_ids_folders_and_cbp_switch(self):
        self.assertEqual(nec.run_settings("ppo_newpid_s0_1p5m")["cbp"], npc.CBP_OFF)
        self.assertEqual(nec.run_settings("ppo_newpid_cbp_s0_1p5m")["cbp"], npc.CBP_ON)
        s = nec.run_settings("smoke_newpid_s0_3")
        self.assertTrue(s["smoke"])
        self.assertEqual((s["total_decisions"], s["cbp"]), (10_240, npc.CBP_OFF))
        self.assertEqual(nec.run_settings("smoke_newpid_cbp_s0_1")["cbp"], npc.CBP_ON)
        for bad in ("ppo_s0_1p5m", "smoke_ppo_s0_1", "ppo_newpid_s1_1p5m", "smoke_newpid_s0_x"):
            with self.assertRaises(ValueError):
                nec.run_settings(bad)
        with self.assertRaises(ValueError):
            nec.run_settings("ppo_newpid_s0_1p5m", curriculum_offset=10)
        self.assertEqual(nec.run_dir("ppo_newpid_s0_1p5m"), RESIDUAL_DIR / "runs" / "ppo_newpid" / "ppo_newpid_s0_1p5m")
        self.assertEqual(nec.cbp_state_path(Path("a/final_model.zip")).name, "final_model_cbp.pt")


@unittest.skipUnless(HAVE_TORCH, "torch / SB3 not installed")
class ModelWiring(unittest.TestCase):
    def _venv(self):
        import gymnasium as gym
        from stable_baselines3.common.vec_env import DummyVecEnv

        class Dummy(gym.Env):
            observation_space = gym.spaces.Box(-10, 10, (128,), np.float32)
            action_space = gym.spaces.Box(-1, 1, (4,), np.float32)

            def reset(self, seed=None, options=None):
                return np.zeros(128, np.float32), {}

            def step(self, a):
                return np.zeros(128, np.float32), 0.0, False, False, {}

        return DummyVecEnv([Dummy])

    def test_build_model_512_with_layers_and_sidecar_round_trip(self):
        import torch

        import ppo_cbp
        import ppo_setup
        import run_files as rf
        import train_path_ppo

        model = ppo_setup.build_model(self._venv(), npc, cbp=npc.CBP_OFF)
        self.assertIsInstance(model, ppo_cbp.ContinualBackpropPPO)
        self.assertEqual(ppo_setup.parameter_counts(model)["total"], 659_977)
        layers = model.layer_set
        self.assertEqual([l.name for l in layers.layers], ["actor_0", "actor_1", "critic_0", "critic_1"])
        self.assertEqual(layers.taus, (0.025, 0.1))
        cols = train_path_ppo.cbp_columns(layers)
        self.assertEqual(len(cols), 1 + 4 * 5)
        self.assertIn("actor_0_silent_share", cols)
        self.assertEqual(train_path_ppo.cbp_columns(None), [])
        self.assertEqual(ppo_setup.build_model(self._venv(), __import__("config.ppo_config").ppo_config).__class__
                         .__name__, "PPO")
        layers.layers[0].pending, layers.layers[0].replaced = 0.25, 3
        with tempfile.TemporaryDirectory() as tmp:
            zip_path = Path(tmp) / "ppo_4096_steps.zip"
            rf.atomic_save_model(model, zip_path)
            rf.atomic_torch_save(layers.state_dict(), nec.cbp_state_path(zip_path))
            self.assertEqual(rf.leftover_partials(tmp), [])
            state = torch.load(str(nec.cbp_state_path(zip_path)), weights_only=True)
            again = ppo_setup.load_model(zip_path, self._venv(), cbp=npc.CBP_OFF, cbp_state=state)
        self.assertEqual((again.layer_set.layers[0].pending, again.layer_set.layers[0].replaced), (0.25, 3))
        self.assertEqual(again.layer_set.settings, npc.CBP_OFF)


if __name__ == "__main__":
    unittest.main()
