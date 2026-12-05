"""PPO workflow: path_ppo_config reproduces Claire's trained model's settings,
and ppo_continual_backprop matches plain PPO at replacement rate 0.

Run from drone_code/ with Isaac Sim's Python (it has torch and SB3):

    /c/isaacsim/python.bat -m unittest tests.test_path_ppo
"""
import json
import unittest
from pathlib import Path

import numpy as np

import path_ppo_config as config
import path_sac_config

PROJECT = Path(__file__).resolve().parents[2]
CLAIRE = PROJECT / "models/residual_ppo_newpid/ppo_newpid_s0_1p5m"
RUN = "ppo_newpid_s0_1p5m"


def plain(value):
    return json.loads(json.dumps(value))


class ClaireContractTest(unittest.TestCase):
    """Training ppo_newpid_s0_1p5m here gives the settings her model has."""

    def setUp(self):
        self.saved_run = path_sac_config.TRAIN_RUN
        config.activate(RUN)
        self.saved = json.loads((CLAIRE / config.CONTRACT_FILE).read_text(encoding="utf-8"))

    def tearDown(self):
        path_sac_config.TRAIN_RUN = self.saved_run

    def test_policy_contract_matches(self):
        self.assertEqual(self.saved["policy"], plain(config.policy_contract(RUN)))

    def test_training_settings_match(self):
        ours = plain(config.training_contract(RUN))
        theirs = self.saved["training"]

        for name in ("ppo", "policy", "policy_kwargs", "total_decisions",
                     "reward", "failure", "episode", "curriculum",
                     "continual_backprop"):
            with self.subTest(name=name):
                self.assertEqual(theirs[name], ours[name])

    def test_her_model_passes_the_evaluation_check(self):
        model = CLAIRE / "ppo_v2_newpid_s0_1p5m.zip"
        setup = config.setup_name(RUN)

        self.assertIsNone(path_sac_config.incompatibility(model, run_name=setup))

    def test_every_run_has_a_valid_setup(self):
        for name in config.TRAIN_RUNS:
            with self.subTest(run=name):
                setup = config.setup_name(name)
                self.assertEqual(
                    path_sac_config.TRAIN_RUNS[setup].get("algorithm"), "ppo"
                )

    def test_gamma_matches_the_failure_penalty(self):
        self.assertEqual(config.PPO["gamma"], path_sac_config.SAC["gamma"])

    def test_resume_seed_avoids_evaluation_seeds(self):
        for steps in (0, 299_999, 300_000, 300_005, 1_000_000):
            self.assertNotIn(config.resume_seed(steps), path_sac_config.EVAL_SEEDS)


class ToyEnv:
    """A tiny continuous-control environment: push the state toward zero."""

    def __new__(cls):
        import gymnasium as gym

        class Env(gym.Env):
            observation_space = gym.spaces.Box(-10, 10, (6,), np.float32)
            action_space = gym.spaces.Box(-1, 1, (2,), np.float32)

            def reset(self, *, seed=None, options=None):
                super().reset(seed=seed)
                self.state = self.np_random.uniform(-1, 1, 6).astype(np.float32)
                self.steps = 0
                return self.state, {}

            def step(self, action):
                self.state[:2] += 0.1 * action
                self.steps += 1
                reward = -float(np.square(self.state).sum())
                return self.state.copy(), reward, False, self.steps >= 20, {}

        return Env()


def toy_model(cls, settings=None, seed=3):
    from stable_baselines3.common.vec_env import DummyVecEnv
    import torch

    model = cls(
        "MlpPolicy", DummyVecEnv([ToyEnv]), n_steps=64, batch_size=32,
        n_epochs=2, seed=seed, device="cpu", verbose=0,
        policy_kwargs={"net_arch": {"pi": [16, 16], "vf": [16, 16]},
                       "activation_fn": torch.nn.ReLU},
    )

    if settings is not None:
        model.attach_layers(settings, config.DORMANT_TAUS)

    return model


class ContinualBackpropPPOTest(unittest.TestCase):

    def test_rate_zero_trains_exactly_as_plain_ppo(self):
        import torch
        from stable_baselines3 import PPO
        from ppo_continual_backprop import ContinualBackpropPPO

        settings = {**config.CONTINUAL_BACKPROP, "replacement_rate": 0.0}

        # One after the other: action sampling uses torch's global generator,
        # which each model seeds when it is built.
        plain_model = toy_model(PPO)
        plain_model.learn(256)
        logged = toy_model(ContinualBackpropPPO, settings)
        logged.learn(256)

        for a, b in zip(plain_model.policy.parameters(), logged.policy.parameters()):
            self.assertTrue(torch.equal(a, b))

        self.assertEqual(logged.layer_set.rollouts, 4)
        self.assertEqual(len(logged.layer_set.layers), 4)
        self.assertIn("silent_share", logged.layer_set.last["actor_0"])

    def test_positive_rate_replaces_and_state_round_trips(self):
        from ppo_continual_backprop import ContinualBackpropPPO

        settings = {**config.CONTINUAL_BACKPROP, "replacement_rate": 0.05,
                    "maturity": 1}
        model = toy_model(ContinualBackpropPPO, settings)
        model.learn(256)

        replaced = sum(layer.replaced for layer in model.layer_set.layers)
        self.assertGreater(replaced, 0)

        state = model.layer_set.state_dict()
        other = toy_model(ContinualBackpropPPO, settings, seed=4)
        other.layer_set.load_state_dict(state)

        self.assertEqual(other.layer_set.optimizer_steps, model.layer_set.optimizer_steps)
        self.assertEqual(
            [layer.replaced for layer in other.layer_set.layers],
            [layer.replaced for layer in model.layer_set.layers],
        )


if __name__ == "__main__":
    unittest.main()
