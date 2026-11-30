"""Plot SAC training diagnostics without starting Isaac Sim.

Usage: python drone_code/plot_sac_diagnostics.py RUN_DIRECTORY --output NEW_DIRECTORY
Resume logs are stitched at each newer launch's first recorded step, discarding
abandoned old-log tails. These are training measurements, not fixed-task RMSE.
"""
import argparse
import csv
import json
import math
from pathlib import Path


def load_rows(run):
    rows = []
    sources = sorted((run / 'logs').glob('progress_*.csv'))
    for source in sources:
        with source.open(newline='', encoding='utf-8') as handle:
            incoming = []
            for row in csv.DictReader(handle):
                try:
                    step = int(float(row['time/total_timesteps']))
                except (KeyError, ValueError):
                    continue
                incoming.append((step, row))
        if incoming:
            rows = [item for item in rows if item[0] < incoming[0][0]]
            rows.extend(incoming)
    if not rows:
        raise ValueError(f'No training rows found in {run / "logs"}')
    return sorted(dict(rows).items()), sources


def series(rows, key):
    result = []
    for step, row in rows:
        try:
            value = float(row.get(key, ''))
        except (ValueError, TypeError):
            continue
        if math.isfinite(value):
            result.append((step, value))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    rows, sources = load_rows(args.run)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    metrics = [
        ('train/ent_coef', 'Entropy coefficient alpha (not policy entropy)', True),
        ('flight/position_error', 'Training position error (m; changing tasks)', False),
        ('train/critic_loss', 'Critic loss', False),
        ('train/actor_loss', 'Actor loss (not a performance score)', False),
        ('flight/residual_norm', 'Residual action norm', False),
        ('flight/saturation_rate', 'Actuator saturation rate', False),
    ]
    if series(rows, 'diagnostics/policy_entropy_estimate'):
        metrics.extend([
            ('diagnostics/policy_entropy_estimate', 'Sampled policy differential entropy', False),
            ('diagnostics/entropy_minus_target', 'Estimated entropy minus target', False),
        ])
    changes = []
    previous = None
    for step, row in rows:
        stage = row.get('flight/stage')
        if stage and stage != previous:
            changes.append({'step': step, 'stage': stage})
            previous = stage
    fig, axes = plt.subplots(len(metrics) // 2, 2, figsize=(13, 3.3 * (len(metrics) // 2)))
    stats = {}
    for ax, (key, title, logscale) in zip(axes.flat, metrics):
        values = series(rows, key)
        if values:
            xs, ys = zip(*values)
            ax.plot(xs, ys, linewidth=.7)
            if logscale and min(ys) > 0:
                ax.set_yscale('log')
            stats[key] = dict(first=ys[0], last=ys[-1], minimum=min(ys), maximum=max(ys))
        else:
            ax.text(.5, .5, 'Not logged', transform=ax.transAxes, ha='center')
        for change in changes[1:]:
            ax.axvline(change['step'], color='gray', linestyle='--', alpha=.5)
        ax.set(title=title, xlabel='Training steps')
        ax.grid(alpha=.2)
    fig.suptitle('SAC diagnostics: dashed lines mark observed curriculum transitions')
    fig.tight_layout()
    args.output.mkdir(parents=True, exist_ok=False)
    fig.savefig(args.output / 'sac_diagnostics.png', dpi=150)
    plt.close(fig)
    report = dict(run=str(args.run.resolve()), sources=[str(p) for p in sources],
                  first_step=rows[0][0], last_step=rows[-1][0], stage_changes=changes,
                  metrics=stats, limitations=[
                      'Alpha is not measured policy entropy; low alpha alone does not prove collapse.',
                      'Training error mixes changing routes, wind and stochastic actions.',
                      'Resume RNG streams can differ; use fresh matched runs and held-out evaluation.',
                      'Multiple independent training seeds are needed for a robust tuning conclusion.'])
    (args.output / 'diagnostics.json').write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
