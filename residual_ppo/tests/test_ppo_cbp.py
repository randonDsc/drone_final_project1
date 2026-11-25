"""training/ppo_cbp.py: Continual Backprop + dormant-unit logging for SB3 PPO. No Isaac (torch + SB3 only).

Run from residual_ppo:  python -m unittest tests.test_ppo_cbp
"""
import sys
import tempfile
import unittest
from pathlib import Path

RESIDUAL_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RESIDUAL_DIR))

try:
    import torch
    import gymnasium as gym
    import numpy as np
    from stable_baselines3 import PPO
    from stable_baselines3.common.logger import configure
    from stable_baselines3.common.vec_env import DummyVecEnv

    HAVE_TORCH = True
except ImportError:                                   # pragma: no cover
    HAVE_TORCH = False

ON = {"replacement_rate": 0.05, "maturity": 0, "decay": 0.99, "bias_correction": True}


if HAVE_TORCH:
    from training import ppo_cbp

    class Dummy(gym.Env):
        observation_space = gym.spaces.Box(-10, 10, (128,), np.float32)
        action_space = gym.spaces.Box(-1, 1, (4,), np.float32)

        def reset(self, seed=None, options=None):
            return np.zeros(128, np.float32), {}

        def step(self, a):
            return np.zeros(128, np.float32), 0.0, False, False, {}


def build(cls, arch=(64, 64), target_kl=0.02, n_steps=256):
    model = cls("MlpPolicy", DummyVecEnv([Dummy]), n_steps=n_steps, batch_size=64, n_epochs=10, seed=0,
                target_kl=target_kl, device="cpu", verbose=0,
                policy_kwargs={"net_arch": {"pi": list(arch), "vf": list(arch)}, "activation_fn": torch.nn.ReLU,
                               "log_std_init": -1.0})
    model.set_logger(configure(None, [""]))
    return model


def fill(model, seed=1):
    """Deterministic rollout buffer from the model's own policy (same seed -> same data for identical models)."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    buf = model.rollout_buffer
    buf.reset()
    for _ in range(model.n_steps):
        obs = rng.normal(0, 1, (1, 128)).astype(np.float32)
        with torch.no_grad():
            action, value, log_prob = model.policy(torch.as_tensor(obs))
        buf.add(obs, action.numpy(), np.array([rng.normal()]), np.array([False]), value, log_prob)
    buf.compute_returns_and_advantage(last_values=value, dones=np.array([False]))


@unittest.skipUnless(HAVE_TORCH, "torch / SB3 not installed")
class LayerDiscovery(unittest.TestCase):
    def test_512_512_has_four_tracked_layers_read_by_the_right_heads(self):
        model = build(ppo_cbp.ContinualBackpropPPO, arch=(512, 512))
        layers = model.attach_layers(ppo_cbp.OFF).layers
        self.assertEqual([l.name for l in layers], ["actor_0", "actor_1", "critic_0", "critic_1"])
        self.assertTrue(all(l.incoming.out_features == 512 for l in layers))
        by = {l.name: l for l in layers}
        self.assertIs(by["actor_1"].outgoing[0], model.policy.action_net)
        self.assertIs(by["critic_1"].outgoing[0], model.policy.value_net)
        self.assertIs(by["actor_0"].outgoing[0], by["actor_1"].incoming)

    def test_settings_must_be_complete(self):
        model = build(ppo_cbp.ContinualBackpropPPO)
        with self.assertRaises(ValueError):
            model.attach_layers({"replacement_rate": 0.0})


@unittest.skipUnless(HAVE_TORCH, "torch / SB3 not installed")
class OffSwitch(unittest.TestCase):
    def test_off_is_bit_identical_to_plain_ppo(self):
        """CBP off (rate 0) only observes: same parameters and optimizer state as plain PPO after two updates."""
        plain = build(PPO)
        logged = build(ppo_cbp.ContinualBackpropPPO)
        logged.attach_layers(ppo_cbp.OFF)
        for rollout in range(2):
            fill(plain, seed=10 + rollout), fill(logged, seed=10 + rollout)
            for model in (plain, logged):          # SB3 shuffles minibatches with numpy's global RNG
                np.random.seed(100 + rollout), torch.manual_seed(100 + rollout)
                model.train()
        a, b = plain.policy.state_dict(), logged.policy.state_dict()
        self.assertEqual(set(a), set(b))
        for key in a:
            self.assertTrue(torch.equal(a[key], b[key]), key)
        self.assertEqual(sum(l.replaced for l in logged.layer_set.layers), 0)
        self.assertGreater(logged.layer_set.last["updates"], 0)


@unittest.skipUnless(HAVE_TORCH, "torch / SB3 not installed")
class GradientSteps(unittest.TestCase):
    def test_counts_the_optimizer_steps_actually_taken(self):
        model = build(ppo_cbp.ContinualBackpropPPO, target_kl=1e-6)      # forces the KL early stop
        model.attach_layers(ppo_cbp.OFF)
        seen = {"n": 0}
        model.policy.optimizer.register_step_post_hook(lambda opt, a, k: seen.__setitem__("n", seen["n"] + 1))
        fill(model)
        model.train()
        full = model.n_epochs * model.n_steps // model.batch_size
        self.assertEqual(model.layer_set.last["updates"], seen["n"])
        self.assertLess(seen["n"], full)
        self.assertEqual(int(model.layer_set.layers[0].age[0]), seen["n"])   # maturity counts real steps


@unittest.skipUnless(HAVE_TORCH, "torch / SB3 not installed")
class Replacement(unittest.TestCase):
    def test_replaced_units_have_zero_outgoing_weights_and_adam_moments(self):
        # actor_1 is read by action_net, which CBP never redraws. (When adjacent tracked layers replace units in the
        # same step, the team Layer.reset of the later layer redraws whole incoming rows, refilling columns the
        # earlier layer had zeroed; a property of the team module, rare at real rates, not tested here.)
        model = build(ppo_cbp.ContinualBackpropPPO, target_kl=None)          # all 40 steps
        settings = {"replacement_rate": 0.002, "maturity": 0, "decay": 0.99, "bias_correction": True}
        layer_set = model.attach_layers(settings)
        fill(model)
        model.train()
        steps = layer_set.last["updates"]
        actor_1 = layer_set.layers[1]
        now = layer_set.last["actor_1"]["replaced_now"]
        self.assertEqual(now, int(0.002 * 64 * steps))                         # pending -> whole units
        nxt = model.policy.action_net.weight
        zero_cols = torch.nonzero((nxt == 0).all(dim=0)).flatten()
        self.assertEqual(len(zero_cols), now)
        state = model.policy.optimizer.state[nxt]
        self.assertTrue(bool((state["exp_avg"][:, zero_cols] == 0).all()))
        self.assertTrue(bool((state["exp_avg_sq"][:, zero_cols] == 0).all()))
        self.assertTrue(bool((actor_1.age[zero_cols] == 0).all()))
        self.assertTrue(bool((actor_1.age[actor_1.age != 0] == steps).all()))


@unittest.skipUnless(HAVE_TORCH, "torch / SB3 not installed")
class DormantShares(unittest.TestCase):
    def test_dead_units_are_counted_silent_and_dormant(self):
        model = build(ppo_cbp.ContinualBackpropPPO)
        layer_set = model.attach_layers(ppo_cbp.OFF)
        with torch.no_grad():
            layer_set.layers[0].incoming.bias[:16] = -1e4                  # 16 of 64 actor_0 units always off
        fill(model)
        layer_set.recording(True)
        with torch.no_grad():
            model.policy.evaluate_actions(torch.randn(256, 128), torch.zeros(256, 4))
        layer_set.recording(False)
        layer_set.step(0)
        row = layer_set.last["actor_0"]
        self.assertGreaterEqual(row["silent_share"], 16 / 64)
        self.assertGreaterEqual(row["dormant_share_0.025"], row["silent_share"])
        self.assertGreaterEqual(row["dormant_share_0.1"], row["dormant_share_0.025"])
        flat = layer_set.flat_statistics()
        self.assertIn("cbp/actor_0/silent_share", flat)
        self.assertIn("cbp/critic_1/dormant_share_0.1", flat)


@unittest.skipUnless(HAVE_TORCH, "torch / SB3 not installed")
class SaveAndResume(unittest.TestCase):
    def test_state_round_trip_and_plain_ppo_load(self):
        model = build(ppo_cbp.ContinualBackpropPPO)
        layer_set = model.attach_layers(ON)
        fill(model)
        model.train()
        state = layer_set.state_dict()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "m.zip"
            model.save(path)
            plain = PPO.load(path, device="cpu")                            # loads without the CBP class
            self.assertIsInstance(plain, PPO)
            again = ppo_cbp.ContinualBackpropPPO.load(path, device="cpu")
        fresh = again.attach_layers(ON)
        fresh.load_state_dict(state)
        for a, b in zip(layer_set.layers, fresh.layers):
            self.assertTrue(torch.equal(a.utility, b.utility))
            self.assertTrue(torch.equal(a.age, b.age))
            self.assertEqual((a.pending, a.replaced), (b.pending, b.replaced))
        other = again.attach_layers(ppo_cbp.OFF)
        with self.assertRaises(ValueError):
            other.load_state_dict(state)                                     # settings differ


if __name__ == "__main__":
    unittest.main()
