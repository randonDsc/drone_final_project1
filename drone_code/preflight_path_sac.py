"""Short PID-only simulator preflight for the new controller and wind setup."""
import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    from isaacsim import SimulationApp
    app = SimulationApp({'headless': True, 'create_new_stage': False})
    env = None
    records = []
    try:
        import numpy as np
        import path_sac_config as cfg
        from path_sac_env import make_path_sac_env
        cfg.EVAL_WIND_PROFILES['preflight_calm'] = dict(no_wind_probability=1.0, mean_speed_range=(0, 0), gust_scale_range=(0, 0), direction_rate_range=(0, 0))
        cfg.EVAL_WIND_PROFILES['preflight_initial'] = dict(cfg.curriculum()[0]['wind'])
        env = make_path_sac_env(app, render_sim=False)
        for route in ('hover', 'straight'):
            for profile in ('preflight_calm', 'preflight_initial', 'gusty_top'):
                observation, _ = env.reset(seed=450000, options=dict(route_stage='full', route_type=route, wind_profile=profile, **({'hover_seconds':10} if route == 'hover' else {})))
                env.max_decisions = 100
                errors = []
                while True:
                    observation, _, terminated, truncated, info = env.step(np.zeros(4, dtype=np.float32))
                    errors.append(float(info['position_error']))
                    if not np.isfinite(observation).all():
                        raise RuntimeError('Nonfinite preflight observation')
                    if terminated or truncated:
                        break
                row = dict(route=route, profile=profile, seed=450000, steps=len(errors), rmse_m=float(np.sqrt(np.mean(np.square(errors)))), failure=info['failure_reason'])
                records.append(row)
                print(row, flush=True)
                (args.output/'results.json').write_text(json.dumps(records, indent=2), encoding='utf-8')
        if any(r['failure'] for r in records):
            raise RuntimeError('PID preflight failure; inspect results before training')
        (args.output/'passed.json').write_text(json.dumps(dict(passed=True, scope='Six 10-second PID flights; one seed, not a robustness benchmark')), encoding='utf-8')
    finally:
        if env is not None:
            env.close()
        app.close()


if __name__ == '__main__':
    main()
