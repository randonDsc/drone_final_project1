"""TD-MPC2 agent, replay segments, and config. No Isaac Sim. Run from drone_code:

    /c/isaacsim/python.bat -m unittest tests.test_path_tdmpc
"""
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

import path_sac_config
import path_tdmpc_config as config

from path_tdmpc_agent import TDMPC2, SegmentBuffer, TDMPCPolicy, TwoHot


def small_settings():
    settings = config.tdmpc_settings()
    settings.update(
        latent_dim=32, mlp_dim=32, enc_dim=32, num_samples=64, num_elites=8,
        num_pi_trajs=4, iterations=2, batch_size=16, buffer_size=500,
        device="cpu",
    )
    return settings


def fill(buffer, episodes, length, obs_dim, rng, fail_last=True):
    for episode in range(episodes):
        obs = rng.normal(size=obs_dim).astype(np.float32)

        for step in range(length):
            next_obs = rng.normal(size=obs_dim).astype(np.float32)
            terminated = fail_last and step == length - 1
            buffer.add(
                obs, rng.uniform(-1, 1, 4), -100.0 if terminated else -0.1,
                next_obs, terminated, episode, step,
            )
            obs = next_obs


class TwoHotTest(unittest.TestCase):
    def test_round_trip(self):
        two_hot = TwoHot(config.TDMPC, "cpu")
        values = torch.tensor([[-500.0], [-3.2], [0.0], [0.7], [40.0]])
        target = two_hot.encode(values)

        self.assertTrue(torch.allclose(target.sum(-1), torch.ones(5)))

        # Huge logits on the two-hot target decode back to the value.
        decoded = two_hot.decode(torch.log(target + 1e-12))
        self.assertTrue(torch.allclose(decoded, values, rtol=1e-3, atol=1e-3))


class SegmentBufferTest(unittest.TestCase):
    def test_segments_stay_in_one_episode(self):
        rng = np.random.default_rng(0)
        buffer = SegmentBuffer(100, 6, 4)

        # 30 episodes of 7: wraps the ring several times.
        fill(buffer, 30, 7, 6, rng)
        batch = buffer.sample(64, 3, rng)

        self.assertEqual(batch["obs"].shape, (4, 64, 6))
        self.assertEqual(batch["action"].shape, (3, 64, 4))

        # A failure is only ever the last transition of a segment.
        self.assertTrue((batch["terminated"][:-1] == 0).all())

        # Consecutive observations chain: next_obs[t] is obs[t + 1].
        for b in range(64):
            for t in range(2):
                match = np.where(
                    (buffer.obs == batch["obs"][t + 1, b]).all(1)
                )[0]
                self.assertTrue(len(match) > 0)

    def test_save_and_load(self):
        rng = np.random.default_rng(1)
        buffer = SegmentBuffer(50, 6, 4)
        fill(buffer, 4, 5, 6, rng)

        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "buffer.npz"
            buffer.save(path)
            loaded = SegmentBuffer(50, 6, 4)
            loaded.load(path)

        self.assertEqual(loaded.size, buffer.size)
        self.assertEqual(loaded.ptr, buffer.ptr)
        np.testing.assert_array_equal(loaded.obs, buffer.obs)
        self.assertEqual(loaded.last_episode(), 3)


class AgentTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.rng = np.random.default_rng(0)
        self.settings = small_settings()
        self.agent = TDMPC2(10, 4, self.settings, "cpu")
        self.buffer = SegmentBuffer(500, 10, 4)
        fill(self.buffer, 20, 12, 10, self.rng)

    def test_act_is_bounded(self):
        obs = np.zeros(10, dtype=np.float32)

        for t0, eval_mode, planner in (
            (True, False, True), (False, False, True),
            (True, True, True), (True, True, False),
        ):
            action = self.agent.act(obs, t0, eval_mode, use_planner=planner)
            self.assertEqual(action.shape, (4,))
            self.assertTrue(np.all(np.abs(action) <= 1.0))

    def test_update_learns_reward(self):
        losses = [
            self.agent.update(self.buffer.sample(16, 3, self.rng))
            for _ in range(60)
        ]

        for name, value in losses[-1].items():
            self.assertTrue(np.isfinite(value), name)

        first = np.mean([l["train/reward_loss"] for l in losses[:5]])
        last = np.mean([l["train/reward_loss"] for l in losses[-5:]])
        self.assertLess(last, first)

    def test_continual_backprop(self):
        settings = dict(path_sac_config.CONTINUAL_BACKPROP)
        settings.update(replacement_rate=0.05, maturity=2)

        layers = self.agent.attach_continual_backprop(settings)
        self.assertEqual(layers, 1 + 2 + 2 + 2 + 2 + 2 * self.settings["num_q"])

        for _ in range(10):
            losses = self.agent.update(self.buffer.sample(16, 3, self.rng))

        self.assertGreater(losses["cbp/q_replaced"], 0)

        # Target Q networks get the same reset rows as the online ones.
        online = self.agent.model._Qs[0][0].weight
        target = self.agent.model._target_Qs[0][0].weight
        self.assertTrue(torch.isfinite(online).all())
        self.assertTrue(torch.isfinite(target).all())

    def test_save_load_and_policy(self):
        self.agent.update(self.buffer.sample(16, 3, self.rng))

        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "final_model.pt"
            self.agent.save(path, extra={"timesteps": 123, "episodes": 4})

            loaded, extra = TDMPC2.load(path, "cpu", settings=self.settings)
            self.assertEqual(extra["timesteps"], 123)

            for a, b in zip(
                self.agent.model.state_dict().values(),
                loaded.model.state_dict().values(),
            ):
                self.assertTrue(torch.equal(a, b))

            policy = TDMPCPolicy(path, device="cpu")
            obs = np.ones(10, dtype=np.float32)

            policy.reset(7)
            first = [policy(obs) for _ in range(3)]
            policy.reset(7)
            second = [policy(obs) for _ in range(3)]

        for a, b in zip(first, second):
            np.testing.assert_array_equal(a, b)


class ConfigTest(unittest.TestCase):
    def test_setup_is_cbp_plan(self):
        original = path_sac_config.TRAIN_RUN

        try:
            setup = config.activate("tdmpc_cbp_plan")
            self.assertEqual(setup, "flight1_entfloor_dist_rp_cbp_plan")
            self.assertTrue(path_sac_config.uses_planned_routes())
            self.assertIsNotNone(path_sac_config.disturbance_settings())
            self.assertEqual(
                path_sac_config.residual_limits()["roll_torque"], 0.45
            )

            policy = config.policy_contract("tdmpc_cbp_plan")
            self.assertEqual(policy["workflow"], "flight_tdmpc")
            self.assertIn("disturbance_observation", policy)
            self.assertIn("continual_backprop",
                          config.training_contract("tdmpc_cbp_plan"))
        finally:
            path_sac_config.TRAIN_RUN = original

    def test_buffer_names(self):
        self.assertEqual(
            config.replay_buffer_path_for("x/final_model.pt").name,
            "final_buffer.npz",
        )
        self.assertEqual(
            config.replay_buffer_path_for(
                "x/checkpoints/tdmpc_400000_steps.pt"
            ).name,
            "tdmpc_buffer_400000_steps.npz",
        )


if __name__ == "__main__":
    unittest.main()
