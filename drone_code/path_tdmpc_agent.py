"""TD-MPC2: a self-contained PyTorch version for the path residual task.

Hansen, Su, Wang, "TD-MPC2: Scalable, Robust World Models for Continuous
Control", ICLR 2024; follows the authors' reference code (github.com/nicklashansen/
tdmpc2), including its episodic variant with a termination head. Written here
rather than installed, because the reference code needs hydra, tensordict, and
torchrl, which Isaac Sim's Python does not have. Settings are in
path_tdmpc_config.TDMPC.

    encoder     z = h(o)                      SimNorm latent
    dynamics    z' = d(z, a)                  SimNorm latent
    reward      r = R(z, a)                   two-hot logits, symlog space
    terminate   p(done | z')                  logit
    value       Q_i(z, a), i = 1..num_q       two-hot logits, target copies
    policy      a ~ pi(z)                     tanh Gaussian prior

Acting plans with MPPI over horizon steps in latent space, seeded with policy
rollouts and warm-started from the previous decision's plan. Training samples
segments of horizon + 1 observations from one episode. Differences from the
reference code: Q networks are a ModuleList rather than vmapped, nothing is
torch.compiled, and in eval mode the planner returns its highest-weighted elite
instead of sampling one.

Continual Backprop (attach_continual_backprop) reuses continual_backprop.Layer
on every hidden layer of the encoder, dynamics, reward, termination, Q, and
policy networks. Those layers end in LayerNorm, so a reset neuron's fresh
incoming weights also shift its layer's normalization slightly; the outgoing
weights are zeroed as usual.

Import torch only through this module, after Isaac Sim has started.
"""
import copy
import math

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn


# ---------- Layers ----------


class SimNorm(nn.Module):
    """Softmax over groups of dim values."""

    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        shape = x.shape
        x = x.view(*shape[:-1], -1, self.dim)
        return F.softmax(x, dim=-1).view(*shape)


class NormedLinear(nn.Linear):
    """Linear, optional dropout, LayerNorm, activation (Mish by default)."""

    def __init__(self, in_features, out_features, dropout=0.0, act=None):
        super().__init__(in_features, out_features)
        self.ln = nn.LayerNorm(out_features)
        self.act = act if act is not None else nn.Mish()
        self.dropout = nn.Dropout(dropout) if dropout else None

    def forward(self, x):
        x = super().forward(x)

        if self.dropout is not None:
            x = self.dropout(x)

        return self.act(self.ln(x))


def mlp(in_dim, hidden, out_dim, final=None, dropout=0.0):
    """NormedLinear hidden layers; a plain Linear output, or a NormedLinear
    with activation final (SimNorm for latents)."""
    dims = [in_dim, *hidden]
    layers = [
        NormedLinear(dims[i], dims[i + 1], dropout=dropout if i == 0 else 0.0)
        for i in range(len(hidden))
    ]

    if final is None:
        layers.append(nn.Linear(dims[-1], out_dim))
    else:
        layers.append(NormedLinear(dims[-1], out_dim, act=final))

    return nn.Sequential(*layers)


def init_weights(module):
    if isinstance(module, nn.Linear):
        nn.init.trunc_normal_(module.weight, std=0.02)

        if module.bias is not None:
            nn.init.zeros_(module.bias)


def hidden_layers(sequential):
    """(incoming Linear, activation, outgoing Linears) per hidden layer, for
    continual_backprop.Layer."""
    modules = list(sequential)

    return [
        (module, module.act, [modules[index + 1]])
        for index, module in enumerate(modules[:-1])
    ]


# ---------- Two-hot regression in symlog space ----------


def symlog(x):
    return torch.sign(x) * torch.log1p(torch.abs(x))


def symexp(x):
    return torch.sign(x) * (torch.exp(torch.abs(x)) - 1.0)


class TwoHot:
    def __init__(self, settings, device):
        self.vmin = settings["vmin"]
        self.vmax = settings["vmax"]
        self.bins = settings["num_bins"]
        self.bin_size = (self.vmax - self.vmin) / (self.bins - 1)
        self.support = torch.linspace(
            self.vmin, self.vmax, self.bins, device=device
        )

    def encode(self, x):
        """(..., 1) scalars -> (..., bins) soft two-hot targets."""
        shape = x.shape[:-1]
        x = torch.clamp(symlog(x), self.vmin, self.vmax).reshape(-1)
        position = (x - self.vmin) / self.bin_size
        index = torch.floor(position).long().clamp(max=self.bins - 1)
        offset = (position - index).unsqueeze(-1)

        target = torch.zeros(x.shape[0], self.bins, device=x.device)
        target.scatter_(1, index.unsqueeze(1), 1.0 - offset)
        target.scatter_add_(
            1, (index.unsqueeze(1) + 1).clamp(max=self.bins - 1), offset
        )

        return target.view(*shape, self.bins)

    def decode(self, logits):
        """(..., bins) logits -> (..., 1) scalars."""
        probabilities = F.softmax(logits, dim=-1)
        value = (probabilities * self.support).sum(-1, keepdim=True)
        return symexp(value)

    def cross_entropy(self, logits, target):
        """(..., bins) logits and (..., 1) targets -> (..., 1) loss."""
        log_probabilities = F.log_softmax(logits, dim=-1)
        return -(self.encode(target) * log_probabilities).sum(-1, keepdim=True)


class RunningScale:
    """Running 5-95 percentile range of Q, at least 1; scales the policy loss."""

    def __init__(self, tau, device):
        self.tau = tau
        self.value = torch.ones(1, device=device)

    def update(self, q):
        flat = q.detach().reshape(-1).float()
        low, high = torch.quantile(
            flat, torch.tensor([0.05, 0.95], device=flat.device)
        )
        self.value.lerp_(torch.clamp(high - low, min=1.0).reshape(1), self.tau)

    def __call__(self, x):
        return x / self.value


# ---------- World model ----------


class WorldModel(nn.Module):
    def __init__(self, obs_dim, action_dim, settings):
        super().__init__()
        s = settings
        latent = s["latent_dim"]
        hidden = [s["mlp_dim"], s["mlp_dim"]]

        self.action_dim = action_dim
        self.num_q = s["num_q"]
        self.log_std_min = s["log_std_min"]
        self.log_std_dif = s["log_std_max"] - s["log_std_min"]

        self._encoder = mlp(
            obs_dim, [s["enc_dim"]] * (s["num_enc_layers"] - 1), latent,
            final=SimNorm(s["simnorm_dim"]),
        )
        self._dynamics = mlp(
            latent + action_dim, hidden, latent,
            final=SimNorm(s["simnorm_dim"]),
        )
        self._reward = mlp(latent + action_dim, hidden, s["num_bins"])
        self._termination = mlp(latent, hidden, 1)
        self._pi = mlp(latent, hidden, 2 * action_dim)
        self._Qs = nn.ModuleList([
            mlp(latent + action_dim, hidden, s["num_bins"], dropout=s["dropout"])
            for _ in range(self.num_q)
        ])

        self.apply(init_weights)

        # Rewards and values start at zero, as in the reference code.
        for head in (self._reward, *self._Qs):
            nn.init.zeros_(head[-1].weight)

        self._target_Qs = copy.deepcopy(self._Qs).requires_grad_(False)

    def world_parameters(self):
        """Everything the main optimizer trains, encoder excluded."""
        for module in (self._dynamics, self._reward, self._termination, self._Qs):
            yield from module.parameters()

    @torch.no_grad()
    def soft_update_target(self, tau):
        for target, online in zip(
            self._target_Qs.parameters(), self._Qs.parameters()
        ):
            target.lerp_(online, tau)

    def encode(self, obs):
        return self._encoder(obs)

    def next(self, z, a):
        return self._dynamics(torch.cat([z, a], dim=-1))

    def reward(self, z, a):
        return self._reward(torch.cat([z, a], dim=-1))

    def termination(self, z):
        """Logit of the episode ending (failing) in latent z."""
        return self._termination(z)

    def pi(self, z):
        mean, log_std = self._pi(z).chunk(2, dim=-1)
        log_std = self.log_std_min + 0.5 * self.log_std_dif * (
            torch.tanh(log_std) + 1.0
        )
        eps = torch.randn_like(mean)

        # Gaussian log-probability before the squash, summed over actions.
        log_prob = (
            -0.5 * eps.pow(2) - log_std - 0.5 * math.log(2.0 * math.pi)
        ).sum(-1, keepdim=True)

        action = torch.tanh(mean + eps * log_std.exp())

        return action, {
            "mean": torch.tanh(mean),
            "log_std": log_std,
            # The reference code's scaled entropy: the pre-squash entropy
            # estimate times the action size.
            "scaled_entropy": -log_prob * self.action_dim,
        }

    def Q(self, z, a, two_hot, return_type="min", target=False):
        """"all": every network's logits, (num_q, ..., bins). "min"/"avg": two
        random networks' values, (..., 1)."""
        za = torch.cat([z, a], dim=-1)
        networks = self._target_Qs if target else self._Qs

        if return_type == "all":
            return torch.stack([network(za) for network in networks])

        first, second = torch.randperm(self.num_q, device="cpu")[:2].tolist()
        q1 = two_hot.decode(networks[first](za))
        q2 = two_hot.decode(networks[second](za))

        return torch.min(q1, q2) if return_type == "min" else (q1 + q2) / 2.0


# ---------- Agent ----------


class TDMPC2:
    def __init__(self, obs_dim, action_dim, settings, device):
        self.settings = dict(settings)
        self.obs_dim = int(obs_dim)
        self.action_dim = int(action_dim)
        self.device = torch.device(device)

        s = self.settings
        self.model = WorldModel(obs_dim, action_dim, s).to(self.device)
        self.model.eval()
        self.two_hot = TwoHot(s, self.device)

        self.optim = torch.optim.Adam([
            {
                "params": self.model._encoder.parameters(),
                "lr": s["lr"] * s["enc_lr_scale"],
            },
            {"params": list(self.model.world_parameters())},
        ], lr=s["lr"])
        self.pi_optim = torch.optim.Adam(
            self.model._pi.parameters(), lr=s["lr"], eps=1e-5
        )
        self.scale = RunningScale(s["tau"], self.device)

        self.prev_mean = torch.zeros(
            s["horizon"], action_dim, device=self.device
        )
        self.continual_backprop = None
        self.updates = 0

    # ----- Continual Backprop -----

    def attach_continual_backprop(self, settings):
        from continual_backprop import Layer

        model = self.model
        layers = []

        for name, network in (
            ("encoder", model._encoder),
            ("dynamics", model._dynamics),
            ("reward", model._reward),
            ("termination", model._termination),
        ):
            for number, (incoming, activation, outgoing) in enumerate(
                hidden_layers(network)
            ):
                layers.append(Layer(
                    f"{name}_{number}", incoming, activation, outgoing,
                    self.optim, mirror=None,
                ))

        for number, (incoming, activation, outgoing) in enumerate(
            hidden_layers(model._pi)
        ):
            layers.append(Layer(
                f"pi_{number}", incoming, activation, outgoing,
                self.pi_optim, mirror=None,
            ))

        for q_number, (online, target) in enumerate(
            zip(model._Qs, model._target_Qs)
        ):
            target_layers = hidden_layers(target)

            for number, (incoming, activation, outgoing) in enumerate(
                hidden_layers(online)
            ):
                target_incoming, _, target_outgoing = target_layers[number]
                layers.append(Layer(
                    f"q{q_number}_{number}", incoming, activation, outgoing,
                    self.optim, mirror=(target_incoming, target_outgoing),
                ))

        self.continual_backprop = {
            "settings": dict(settings),
            "layers": layers,
        }

        return len(layers)

    def _cbp_recording(self, on):
        if self.continual_backprop is not None:
            for layer in self.continual_backprop["layers"]:
                layer.recording = on

    def _cbp_step(self):
        cbp = self.continual_backprop

        if cbp is None:
            return {}

        for layer in cbp["layers"]:
            layer.step(1, cbp["settings"])

        result = {}

        for group in ("encoder", "dynamics", "reward", "termination", "pi", "q"):
            layers = [l for l in cbp["layers"] if l.name.startswith(group)]
            units = sum(len(l.mean_activation) for l in layers)
            silent = sum(int((l.mean_activation == 0).sum()) for l in layers)
            result[f"cbp/{group}_replaced"] = sum(l.replaced for l in layers)
            result[f"cbp/{group}_silent_share"] = silent / max(units, 1)

        return result

    # ----- Acting -----

    @torch.no_grad()
    def act(self, obs, t0, eval_mode, use_planner=True):
        """One decision. t0: the episode's first decision (resets the plan)."""
        obs = torch.as_tensor(
            np.asarray(obs, dtype=np.float32), device=self.device
        ).unsqueeze(0)

        if use_planner:
            action = self._plan(obs, t0, eval_mode)
        else:
            action, info = self.model.pi(self.model.encode(obs))
            action = info["mean"] if eval_mode else action
            action = action[0]

        return action.clamp(-1.0, 1.0).cpu().numpy().astype(np.float32)

    @torch.no_grad()
    def _estimate_value(self, z, actions):
        s = self.settings
        model = self.model
        G = 0.0
        discount = 1.0
        terminated = torch.zeros(z.shape[0], 1, device=z.device)

        for t in range(s["horizon"]):
            reward = self.two_hot.decode(model.reward(z, actions[t]))
            z = model.next(z, actions[t])
            G = G + discount * (1.0 - terminated) * reward
            discount = discount * s["discount"]
            terminated = torch.clip(
                terminated + (model.termination(z) > 0).float(), max=1.0
            )

        action, _ = model.pi(z)

        return G + discount * (1.0 - terminated) * model.Q(
            z, action, self.two_hot, return_type="avg"
        )

    @torch.no_grad()
    def _plan(self, obs, t0, eval_mode):
        s = self.settings
        model = self.model
        H, A = s["horizon"], self.action_dim
        n_pi, n = s["num_pi_trajs"], s["num_samples"]

        z = model.encode(obs)

        pi_actions = torch.empty(H, n_pi, A, device=self.device)
        _z = z.repeat(n_pi, 1)

        for t in range(H):
            pi_actions[t] = model.pi(_z)[0]

            if t < H - 1:
                _z = model.next(_z, pi_actions[t])

        z = z.repeat(n, 1)
        mean = torch.zeros(H, A, device=self.device)
        std = torch.full((H, A), s["max_std"], device=self.device)

        if not t0:
            mean[:-1] = self.prev_mean[1:]

        actions = torch.empty(H, n, A, device=self.device)
        actions[:, :n_pi] = pi_actions

        for _ in range(s["iterations"]):
            noise = torch.randn(H, n - n_pi, A, device=self.device)
            actions[:, n_pi:] = (
                mean.unsqueeze(1) + std.unsqueeze(1) * noise
            ).clamp(-1.0, 1.0)

            value = self._estimate_value(z, actions).nan_to_num(0.0)
            elite = torch.topk(value.squeeze(1), s["num_elites"], dim=0).indices
            elite_value = value[elite]
            elite_actions = actions[:, elite]

            max_value = elite_value.max(0).values
            score = torch.exp(s["temperature"] * (elite_value - max_value))
            score = score / score.sum(0)

            mean = (score.unsqueeze(0) * elite_actions).sum(1) / (
                score.sum(0) + 1e-9
            )
            std = torch.sqrt(
                (score.unsqueeze(0) * (elite_actions - mean.unsqueeze(1)) ** 2)
                .sum(1) / (score.sum(0) + 1e-9)
            ).clamp(s["min_std"], s["max_std"])

        weights = score.squeeze(1)
        chosen = (
            int(torch.argmax(weights))
            if eval_mode
            else int(torch.multinomial(weights, 1))
        )
        action = elite_actions[0, chosen]

        if not eval_mode:
            action = action + std[0] * torch.randn(A, device=self.device)

        self.prev_mean.copy_(mean)

        return action

    # ----- Training -----

    def _td_target(self, next_z, reward, terminated):
        action, _ = self.model.pi(next_z)
        return reward + self.settings["discount"] * (1.0 - terminated) * (
            self.model.Q(next_z, action, self.two_hot, "min", target=True)
        )

    def update(self, batch):
        """One gradient update from SegmentBuffer.sample(); returns losses."""
        s = self.settings
        model = self.model
        device = self.device

        obs = torch.as_tensor(batch["obs"], device=device)
        action = torch.as_tensor(batch["action"], device=device)
        reward = torch.as_tensor(batch["reward"], device=device)
        terminated = torch.as_tensor(batch["terminated"], device=device)
        H = action.shape[0]

        self._cbp_recording(True)

        try:
            with torch.no_grad():
                next_z = model.encode(obs[1:])
                td_targets = self._td_target(next_z, reward, terminated)

            model.train()

            z = model.encode(obs[0])
            zs = [z]
            consistency_loss = 0.0

            for t in range(H):
                z = model.next(z, action[t])
                consistency_loss = consistency_loss + F.mse_loss(
                    z, next_z[t]
                ) * s["rho"] ** t
                zs.append(z)

            zs = torch.stack(zs)
            _zs = zs[:-1]

            qs = model.Q(_zs, action, self.two_hot, return_type="all")
            reward_preds = model.reward(_zs, action)
            termination_logits = model.termination(zs[1:])

            reward_loss = 0.0
            value_loss = 0.0

            for t in range(H):
                weight = s["rho"] ** t
                reward_loss = reward_loss + self.two_hot.cross_entropy(
                    reward_preds[t], reward[t]
                ).mean() * weight

                for q in range(model.num_q):
                    value_loss = value_loss + self.two_hot.cross_entropy(
                        qs[q, t], td_targets[t]
                    ).mean() * weight

            consistency_loss = consistency_loss / H
            reward_loss = reward_loss / H
            value_loss = value_loss / (H * model.num_q)
            termination_loss = F.binary_cross_entropy_with_logits(
                termination_logits, terminated
            )

            total_loss = (
                s["consistency_coef"] * consistency_loss
                + s["reward_coef"] * reward_loss
                + s["termination_coef"] * termination_loss
                + s["value_coef"] * value_loss
            )

            total_loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(
                model.parameters(), s["grad_clip_norm"]
            )
            self.optim.step()
            self.optim.zero_grad(set_to_none=True)

            pi_info = self._update_pi(zs.detach())

            model.soft_update_target(s["tau"])

        finally:
            model.eval()
            self._cbp_recording(False)

        self.updates += 1

        result = {
            "train/consistency_loss": float(consistency_loss.detach()),
            "train/reward_loss": float(reward_loss.detach()),
            "train/value_loss": float(value_loss.detach()),
            "train/termination_loss": float(termination_loss.detach()),
            "train/total_loss": float(total_loss.detach()),
            "train/grad_norm": float(grad_norm.detach()),
            **pi_info,
        }
        result.update(self._cbp_step())

        return result

    def _update_pi(self, zs):
        s = self.settings
        model = self.model

        # Q's parameters are held fixed; gradients reach the policy through
        # the action only.
        model._Qs.requires_grad_(False)

        try:
            action, info = model.pi(zs)
            qs = model.Q(zs, action, self.two_hot, return_type="avg")
        finally:
            model._Qs.requires_grad_(True)

        self.scale.update(qs[0])
        qs = self.scale(qs)

        rho = torch.pow(
            s["rho"], torch.arange(len(qs), device=self.device, dtype=qs.dtype)
        )
        pi_loss = (
            -(s["entropy_coef"] * info["scaled_entropy"] + qs).mean(dim=(1, 2))
            * rho
        ).mean()

        pi_loss.backward()
        torch.nn.utils.clip_grad_norm_(
            model._pi.parameters(), s["grad_clip_norm"]
        )
        self.pi_optim.step()
        self.pi_optim.zero_grad(set_to_none=True)
        self.optim.zero_grad(set_to_none=True)

        return {
            "train/pi_loss": float(pi_loss.detach()),
            "train/pi_entropy": float(info["scaled_entropy"].mean().detach()),
            "train/pi_log_std": float(info["log_std"].mean().detach()),
            "train/q_scale": float(self.scale.value),
        }

    # ----- Saving -----

    def save(self, path, extra=None):
        torch.save({
            "obs_dim": self.obs_dim,
            "action_dim": self.action_dim,
            "settings": self.settings,
            "model": self.model.state_dict(),
            "optim": self.optim.state_dict(),
            "pi_optim": self.pi_optim.state_dict(),
            "scale": self.scale.value.cpu(),
            "updates": self.updates,
            "extra": extra or {},
        }, str(path))

    @classmethod
    def load(cls, path, device, settings=None):
        """A saved agent with its optimizers; returns (agent, extra).
        settings: refuse a model whose saved settings differ, or None."""
        data = torch.load(str(path), map_location=device, weights_only=False)

        if settings is not None and dict(settings) != data["settings"]:
            raise ValueError(
                f"{path} was trained with different TD-MPC2 settings."
            )

        agent = cls(data["obs_dim"], data["action_dim"], data["settings"], device)
        agent.model.load_state_dict(data["model"])
        agent.optim.load_state_dict(data["optim"])
        agent.pi_optim.load_state_dict(data["pi_optim"])
        agent.scale.value.copy_(data["scale"].to(agent.device))
        agent.updates = data["updates"]

        return agent, data["extra"]


def resolve_device(name):
    if name == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"

    return name


# ---------- Replay ----------


class SegmentBuffer:
    """Transitions in a ring, sampled as segments of one episode.

    A segment of horizon transitions starting at i is valid when all of them
    share i's episode and follow on step by step, so it never crosses an
    episode boundary or the write position. A failure can only be an
    episode's last transition, so it only ever ends a segment.
    """

    def __init__(self, capacity, obs_dim, action_dim):
        self.capacity = int(capacity)
        self.obs = np.zeros((capacity, obs_dim), dtype=np.float32)
        self.next_obs = np.zeros((capacity, obs_dim), dtype=np.float32)
        self.action = np.zeros((capacity, action_dim), dtype=np.float32)
        self.reward = np.zeros(capacity, dtype=np.float32)
        self.terminated = np.zeros(capacity, dtype=np.float32)
        self.episode = np.full(capacity, -1, dtype=np.int64)
        self.step = np.zeros(capacity, dtype=np.int64)
        self.ptr = 0
        self.size = 0

    def add(self, obs, action, reward, next_obs, terminated, episode, step):
        i = self.ptr
        self.obs[i] = obs
        self.action[i] = action
        self.reward[i] = reward
        self.next_obs[i] = next_obs
        self.terminated[i] = float(terminated)
        self.episode[i] = episode
        self.step[i] = step
        self.ptr = (i + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size, horizon, rng):
        offsets = np.arange(horizon)
        chosen = []
        found = 0

        for _ in range(100):
            starts = rng.integers(0, self.size, size=2 * batch_size)
            index = (starts[:, None] + offsets) % self.capacity
            episode = self.episode[index]
            step = self.step[index]
            valid = (
                (episode[:, 0] >= 0)
                & (episode == episode[:, :1]).all(1)
                & (step == step[:, :1] + offsets).all(1)
            )
            chosen.append(index[valid])
            found += int(valid.sum())

            if found >= batch_size:
                break
        else:
            raise RuntimeError("Too few complete segments in the replay buffer.")

        index = np.concatenate(chosen)[:batch_size]

        obs = np.concatenate([
            self.obs[index[:, 0]][None],
            self.next_obs[index].transpose(1, 0, 2),
        ])

        return {
            "obs": obs,                                          # (H+1, B, O)
            "action": self.action[index].transpose(1, 0, 2),     # (H, B, A)
            "reward": self.reward[index].T[..., None],           # (H, B, 1)
            "terminated": self.terminated[index].T[..., None],   # (H, B, 1)
        }

    def save(self, path):
        n = self.size

        with open(path, "wb") as file:
            np.savez(
                file,
                obs=self.obs[:n], next_obs=self.next_obs[:n],
                action=self.action[:n], reward=self.reward[:n],
                terminated=self.terminated[:n], episode=self.episode[:n],
                step=self.step[:n], ptr=self.ptr, size=n,
                capacity=self.capacity,
            )

    def load(self, path):
        data = np.load(str(path))

        if int(data["capacity"]) != self.capacity:
            raise ValueError(
                f"{path} holds a buffer of {int(data['capacity'])}, "
                f"not {self.capacity}."
            )

        n = int(data["size"])

        for name in ("obs", "next_obs", "action", "reward", "terminated",
                     "episode", "step"):
            getattr(self, name)[:n] = data[name]

        self.size = n
        self.ptr = int(data["ptr"])

    def last_episode(self):
        """The highest episode number stored, or -1."""
        return int(self.episode[:self.size].max()) if self.size else -1


# ---------- Flying a trained model ----------


class TDMPCPolicy:
    """A frozen TD-MPC2 controller: observation -> action, no learning.

    Call reset(seed) before each flight: it restarts the plan's warm start and
    seeds the planner's sampling, so a flight is reproducible.
    """

    def __init__(self, model_path, use_planner=True, device="auto"):
        self.agent, self.extra = TDMPC2.load(model_path, resolve_device(device))
        self.use_planner = use_planner
        self.t0 = True

    def reset(self, seed=None):
        if seed is not None:
            torch.manual_seed(int(seed))

        self.t0 = True

    def __call__(self, observation):
        action = self.agent.act(
            observation, t0=self.t0, eval_mode=True,
            use_planner=self.use_planner,
        )
        self.t0 = False

        return action
