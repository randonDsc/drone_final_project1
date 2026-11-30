"""Read-only SAC exploration probes that preserve NumPy and Torch RNG state."""
import numpy as np
import torch


def record_policy_diagnostics(model, logger, batch_size=256):
    if model.replay_buffer is None or model.replay_buffer.size() == 0:
        return
    numpy_state = np.random.get_state()
    devices = list(range(torch.cuda.device_count())) if torch.cuda.is_available() else []
    try:
        with torch.random.fork_rng(devices=devices), torch.no_grad():
            batch = model.replay_buffer.sample(batch_size, env=model._vec_normalize_env)
            actions, log_prob = model.actor.action_log_prob(batch.observations)
            _, log_std, _ = model.actor.get_action_dist_params(batch.observations)
            entropy = float(-log_prob.mean().item())
            logger.record('diagnostics/policy_entropy_estimate', entropy)
            logger.record('diagnostics/target_entropy', float(model.target_entropy))
            logger.record('diagnostics/entropy_minus_target', entropy - float(model.target_entropy))
            logger.record('diagnostics/gaussian_std_mean', float(log_std.exp().mean().item()))
            logger.record('diagnostics/action_boundary_fraction', float((actions.abs() > .95).float().mean().item()))
    finally:
        np.random.set_state(numpy_state)
