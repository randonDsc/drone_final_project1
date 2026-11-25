"""Continual Backprop (CBP) and dormant-unit logging for SB3 PPO.

Po Chen's CBP request is an on/off switch: the same seed, trained with and without CBP. Claire (2026-11-25) asked
that every run, CBP or not, log the share of dormant units per layer at every rollout.

The team module `continual_backprop.py` is reused verbatim (it is synced from team main f0ea730 and never edited):
`hidden_layers`, `Layer` and, through `Layer.reset`, `_zero_adam_state`. Only the SAC-specific parts are replaced
here. Those are `ContinualBackprop.__init__` (SAC actor, twin critics, target critics) and `ContinualBackpropSAC`.

How PPO differs from the team's SAC use:
  * Layers: SB3 PPO with net_arch {"pi": [...], "vf": [...]} keeps two separate MLPs,
    policy.mlp_extractor.policy_net (read by action_net) and value_net (read by value_net). There is one optimizer
    for both and no target network, so mirror=None.
  * When: `step(updates)` runs ONCE per rollout, after `PPO.train()`, with updates = the optimizer steps that
    train() actually took. The KL early stop makes that fewer than n_epochs * n_steps / batch_size = 80. SAC calls it
    after every single update (train_freq 1, gradient_steps 1). Running it between rollouts keeps PPO on-policy: the
    next rollout is collected with the network that will be trained on it.
  * Rate units: replacement_rate, maturity and decay are per optimizer step, as in the team module. PPO takes far
    fewer steps than SAC for the same 1.5M decisions (residual run M6: 10,305 vs ~1,495,000). The same numbers
    therefore act much less often per unit of experience; see docs/milestone10_newpid_plan.md.
  * Re-initialisation: `Layer.reset` draws replaced units with PyTorch's nn.Linear default (kaiming_uniform,
    a=sqrt(5)), while SB3 PPO initialises orthogonally. This is kept as the team wrote it and documented.

CBP off = the same code with replacement_rate 0.0. The forward hooks record |activation| only inside train(), the
utilities are updated, nothing is replaced, and the parameters stay bit-identical to plain PPO (tested).

Dormant shares, per layer, from the mean |activation| over the training minibatches of the last train() call:
  silent_share     = share of units whose mean |activation| == 0 (the team's statistic, a dead ReLU unit)
  dormant_share_t  = share of units with mean|h_i| / mean_j(mean|h_j|) <= t, for t in DORMANT_TAUS
                     (the "tau-dormant" score of Sokar et al. 2023; the thresholds are pre-registered in A12)

Needs torch and SB3 (import after torch, as every training script here does).
"""
import torch
from stable_baselines3 import PPO

import continual_backprop as team_cbp

DORMANT_TAUS = (0.025, 0.1)
OFF = {"replacement_rate": 0.0, "maturity": 50, "decay": 0.99, "bias_correction": True}


class PPOLayers:
    """Every hidden layer of a PPO policy's actor and critic, as team `Layer`s, plus a gradient-step counter."""

    def __init__(self, model, settings, dormant_taus=DORMANT_TAUS):
        missing = {"replacement_rate", "maturity", "decay", "bias_correction"} - set(settings)
        if missing:
            raise ValueError(f"CBP settings miss {sorted(missing)}")
        self.settings = dict(settings)
        self.taus = tuple(dormant_taus)
        policy = model.policy                       # features extractor = Flatten (no parameters, nothing to track)
        self.layers = []
        for group, net, heads in (("actor", policy.mlp_extractor.policy_net, (policy.action_net,)),
                                  ("critic", policy.mlp_extractor.value_net, (policy.value_net,))):
            for number, (incoming, activation, outgoing) in enumerate(team_cbp.hidden_layers(net, heads=heads)):
                self.layers.append(team_cbp.Layer(f"{group}_{number}", incoming, activation, outgoing,
                                                  policy.optimizer, mirror=None))
        if not self.layers:
            raise ValueError("no hidden layers found")
        self.optimizer = policy.optimizer
        self.optimizer_steps = 0
        self._hook = policy.optimizer.register_step_post_hook(self._count)
        self.rollouts = 0
        self.last = {}

    def _count(self, optimizer, args, kwargs):
        self.optimizer_steps += 1

    @property
    def enabled(self):
        return self.settings["replacement_rate"] > 0.0

    def recording(self, on):
        for layer in self.layers:
            layer.recording = on

    def step(self, updates):
        """Advance every layer by `updates` optimizer steps; returns the number of units replaced now."""
        before = {layer.name: layer.replaced for layer in self.layers}
        replaced = sum(layer.step(int(updates), self.settings) for layer in self.layers)
        self.rollouts += 1
        self.last = self.layer_statistics(updates, before)
        return replaced

    def layer_statistics(self, updates, before=None):
        """Per-layer statistics from the last train() call (mean |activation| over its minibatches)."""
        out = {"updates": int(updates)}
        for layer in self.layers:
            m = layer.mean_activation.detach().double()
            units = int(m.numel())
            mean_all = float(m.mean())
            row = {"units": units, "silent_share": float((m == 0).double().mean())}
            for tau in self.taus:
                score = m / mean_all if mean_all > 0 else torch.zeros_like(m)
                row[f"dormant_share_{tau:g}"] = float((score <= tau).double().mean())
            row["replaced_total"] = int(layer.replaced)
            row["replaced_now"] = int(layer.replaced - (before or {}).get(layer.name, layer.replaced))
            out[layer.name] = row
        return out

    def flat_statistics(self):
        """`last` as flat 'cbp/<layer>/<stat>' keys, for the SB3 logger and the rollouts CSV."""
        flat = {"cbp/updates": self.last.get("updates", 0)}
        for name, row in self.last.items():
            if isinstance(row, dict):
                for key, value in row.items():
                    flat[f"cbp/{name}/{key}"] = value
        return flat

    def state_dict(self):
        """CBP state that model.save() does not keep (utility, age, pending, replaced). Save next to checkpoints."""
        return {"settings": dict(self.settings), "optimizer_steps": self.optimizer_steps, "rollouts": self.rollouts,
                "layers": {l.name: {"utility": l.utility.clone(), "age": l.age.clone(), "pending": l.pending,
                                    "replaced": l.replaced} for l in self.layers}}

    def load_state_dict(self, state):
        if state["settings"] != self.settings:
            raise ValueError(f"CBP settings differ: saved {state['settings']} vs {self.settings}")
        names = {l.name for l in self.layers}
        if set(state["layers"]) != names:
            raise ValueError(f"CBP layers differ: saved {sorted(state['layers'])} vs {sorted(names)}")
        for l in self.layers:
            s = state["layers"][l.name]
            if s["utility"].shape != l.utility.shape:
                raise ValueError(f"{l.name}: saved {tuple(s['utility'].shape)} units vs {tuple(l.utility.shape)}")
            l.utility.copy_(s["utility"]), l.age.copy_(s["age"])
            l.pending, l.replaced = float(s["pending"]), int(s["replaced"])
        self.optimizer_steps, self.rollouts = int(state["optimizer_steps"]), int(state["rollouts"])


class ContinualBackpropPPO(PPO):
    """PPO that runs PPOLayers.step after every train() call. Without attach_layers it trains exactly as PPO does.

    A model saved by this class loads with plain PPO.load (the layer set is excluded from the zip)."""

    layer_set = None

    def attach_layers(self, settings, dormant_taus=DORMANT_TAUS):
        """settings = CBP settings; replacement_rate 0.0 (OFF) = dormant logging only, no replacement."""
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
        for key, value in layers.flat_statistics().items():
            self.logger.record(key, value)
