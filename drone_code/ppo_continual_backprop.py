"""Continual Backprop and dormant-unit logging for stable-baselines3 PPO.

Ported from Claire's residual_ppo/training/ppo_cbp.py. It reuses
continual_backprop.py's hidden_layers and Layer unchanged; only the SAC-specific
parts are replaced:

  * Layers: SB3 PPO with net_arch {"pi": [...], "vf": [...]} has two separate
    MLPs, policy.mlp_extractor.policy_net (read by action_net) and value_net
    (read by value_net). One optimizer for both and no target network, so
    mirror=None.
  * When: step(updates) runs once per rollout, after PPO.train(), with updates
    = the optimizer steps train() actually took (target_kl can stop early).
    SAC steps after every update. Replacing between rollouts keeps PPO
    on-policy: the next rollout is collected with the network trained on it.
  * Rates (replacement_rate, maturity, decay) are per optimizer step, as in
    continual_backprop.py.

Replacement rate 0 is the same code with nothing replaced: the forward hooks
record |activation| only inside train(), and the parameters stay identical to
plain PPO. Every run logs, per layer, after each rollout:

  silent_share       share of units with mean |activation| == 0 (dead ReLU)
  dormant_share_<t>  share with mean|h_i| / mean_j(mean|h_j|) <= t
                     (the tau-dormant score of Sokar et al. 2023)

A model saved by ContinualBackpropPPO loads with plain PPO.load: the layer set
is not in the zip. Save layer_set.state_dict() next to it to resume.
"""
import torch
from stable_baselines3 import PPO

from continual_backprop import Layer, hidden_layers


class PPOLayers:
    """Every hidden layer of a PPO policy's actor and critic, plus a counter of
    optimizer steps."""

    def __init__(self, model, settings, dormant_taus):
        missing = {"replacement_rate", "maturity", "decay", "bias_correction"} - set(settings)

        if missing:
            raise ValueError(f"Continual Backprop settings miss {sorted(missing)}.")

        self.settings = dict(settings)
        self.taus = tuple(dormant_taus)
        policy = model.policy
        self.layers = []

        for group, net, heads in (
            ("actor", policy.mlp_extractor.policy_net, (policy.action_net,)),
            ("critic", policy.mlp_extractor.value_net, (policy.value_net,)),
        ):
            for number, (incoming, activation, outgoing) in enumerate(
                hidden_layers(net, heads=heads)
            ):
                self.layers.append(Layer(
                    f"{group}_{number}", incoming, activation, outgoing,
                    policy.optimizer, mirror=None,
                ))

        if not self.layers:
            raise ValueError("The PPO policy has no hidden layers.")

        self.optimizer_steps = 0
        self.rollouts = 0
        self.last = {}
        policy.optimizer.register_step_post_hook(self._count)

    def _count(self, optimizer, args, kwargs):
        self.optimizer_steps += 1

    def recording(self, on):
        for layer in self.layers:
            layer.recording = on

    def step(self, updates):
        """Advance every layer by `updates` optimizer steps; returns how many
        neurons were replaced now."""
        before = {layer.name: layer.replaced for layer in self.layers}
        replaced = sum(layer.step(int(updates), self.settings) for layer in self.layers)
        self.rollouts += 1
        self.last = self.statistics(updates, before)

        return replaced

    def statistics(self, updates, before):
        """Per-layer shares from the last train() call."""
        out = {"updates": int(updates)}

        for layer in self.layers:
            mean = layer.mean_activation.detach().double()
            layer_mean = float(mean.mean())
            row = {"silent_share": float((mean == 0).double().mean())}

            for tau in self.taus:
                score = mean / layer_mean if layer_mean > 0 else torch.zeros_like(mean)
                row[f"dormant_share_{tau:g}"] = float((score <= tau).double().mean())

            row["replaced_now"] = int(layer.replaced - before[layer.name])
            row["replaced_total"] = int(layer.replaced)
            out[layer.name] = row

        return out

    def log_values(self):
        """`last` as flat cbp/<layer>/<statistic> keys for the SB3 logger."""
        values = {"cbp/updates": self.last.get("updates", 0)}

        for name, row in self.last.items():
            if isinstance(row, dict):
                for key, value in row.items():
                    values[f"cbp/{name}/{key}"] = value

        return values

    def state_dict(self):
        """What model.save() does not keep: utility, age, pending, replaced."""
        return {
            "settings": dict(self.settings),
            "optimizer_steps": self.optimizer_steps,
            "rollouts": self.rollouts,
            "layers": {
                layer.name: {
                    "utility": layer.utility.clone(),
                    "age": layer.age.clone(),
                    "pending": layer.pending,
                    "replaced": layer.replaced,
                }
                for layer in self.layers
            },
        }

    def load_state_dict(self, state):
        if state["settings"] != self.settings:
            raise ValueError(
                f"Continual Backprop settings differ: saved {state['settings']}, "
                f"now {self.settings}."
            )

        names = {layer.name for layer in self.layers}

        if set(state["layers"]) != names:
            raise ValueError(
                f"Layers differ: saved {sorted(state['layers'])}, now {sorted(names)}."
            )

        for layer in self.layers:
            saved = state["layers"][layer.name]
            layer.utility.copy_(saved["utility"])
            layer.age.copy_(saved["age"])
            layer.pending = float(saved["pending"])
            layer.replaced = int(saved["replaced"])

        self.optimizer_steps = int(state["optimizer_steps"])
        self.rollouts = int(state["rollouts"])


class ContinualBackpropPPO(PPO):
    """PPO that runs PPOLayers.step after every train() call. Without
    attach_layers it trains exactly as PPO."""

    layer_set = None

    def attach_layers(self, settings, dormant_taus):
        self.layer_set = PPOLayers(self, settings, dormant_taus)
        return self.layer_set

    def _excluded_save_params(self):
        return super()._excluded_save_params() + ["layer_set"]

    def train(self):
        layers = self.layer_set

        if layers is None:
            return super().train()

        start = layers.optimizer_steps
        layers.recording(True)

        try:
            super().train()
        finally:
            layers.recording(False)

        layers.step(layers.optimizer_steps - start)

        for key, value in layers.log_values().items():
            self.logger.record(key, value)
