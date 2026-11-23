"""Current reference PID, with pole-placement gains for the compiled X2."""
from copy import deepcopy

import numpy as np

from drone_code import sim_config
from drone_code.path_sac_policy import ReferencePID


def controller_gains(sim):
    """Keep the upstream response rates using X2 mass and body-axis inertia.

    Height outputs force, so its gains and integral limit scale with mass.
    Horizontal gains already output acceleration and need no mass conversion.
    Roll/pitch use w=10, zeta=.8; yaw uses w=3, zeta=.8, r=.2.
    The diagonal approximation follows the upstream independent-axis design.
    """
    gains = deepcopy(sim_config.PID)
    for name in ("kp", "ki", "kd", "integral_limit"):
        gains["height"][name] *= sim.total_mass / 1.62
    inertia = np.diag(np.asarray(sim.audit()["inertia_body_kg_m2"]))
    gains["attitude"]["kp"] = (inertia * [100.0, 100.0, 11.88]).tolist()
    gains["attitude"]["ki"] = (inertia * [0.0, 0.0, 5.4]).tolist()
    gains["attitude"]["kd"] = (inertia * [16.0, 16.0, 5.4]).tolist()
    return gains


def make_controller(sim):
    return ReferencePID(sim.base_target(), sim.total_mass, gains=controller_gains(sim))
