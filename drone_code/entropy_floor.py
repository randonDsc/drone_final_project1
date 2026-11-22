"""SAC whose automatic entropy coefficient cannot fall below a floor.

SAC tunes its coefficient alpha so the policy's entropy stays near target_entropy.
When the reward per decision is small, alpha can fall far enough that exploration
nearly stops. This keeps the automatic tuning but clamps log(alpha) to at least
log(ent_coef_min) after every gradient update, so the next update uses at least
the floor. Without a floor it trains exactly as ContinualBackpropSAC, which is
plain SAC unless Continual Backprop is attached.
"""
import math

import torch

from continual_backprop import ContinualBackpropSAC


class EntropyFloorSAC(ContinualBackpropSAC):
    ent_coef_min = None

    def set_entropy_floor(self, value):
        """Clamp the automatic coefficient to at least value; None removes it."""
        if value is not None:
            if getattr(self, "log_ent_coef", None) is None:
                raise ValueError(
                    'An entropy floor needs ent_coef "auto"; a fixed '
                    "coefficient has nothing to clamp."
                )

            if not value > 0:
                raise ValueError(f"ent_coef_min must be positive: {value}")

            value = float(value)

        self.ent_coef_min = value
        self._clamp_entropy()

    def _clamp_entropy(self):
        if self.ent_coef_min is None:
            return

        with torch.no_grad():
            self.log_ent_coef.clamp_(min=math.log(self.ent_coef_min))

    def train(self, gradient_steps, batch_size=64):
        if self.ent_coef_min is None:
            return super().train(gradient_steps, batch_size)

        # One update at a time, so each one starts from a clamped coefficient.
        for _ in range(gradient_steps):
            super().train(1, batch_size)
            self._clamp_entropy()
