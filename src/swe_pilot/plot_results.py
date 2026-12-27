"""Create a visual summary of saved local experiment runs."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def plot(paths, destination):
    runs = [json.loads((path / 'run.json').read_text(encoding='utf-8')) for path in paths]
    if not runs:
        raise ValueError('At least one run is required')
    fig, axes = plt.subplots(1, 3, figsize=(15, 5.4), facecolor='#f5f7fb')
    colors = {'single': '#285aa8', 'multi': '#d26c39'}
    labels = [f"{run['workflow'].title()}\n{path.name}\n{run.get('status', 'unknown')}"
              for run, path in zip(runs, paths)]
    x = list(range(len(runs)))
    palette = [colors.get(run['workflow'], '#667085') for run in runs]
    status_labels = []
    durations = []
    tokens = []
    for run in runs:
        status = run.get('evaluation', {}).get('status')
        status_labels.append(status or 'no evaluation')
        durations.append(run.get('elapsed_seconds', 0))
        values = [role.get('usage', {}).get('total_tokens') for role in run.get('roles', [])]
        tokens.append(sum(value for value in values if isinstance(value, (int, float)))
                      if values and all(isinstance(value, (int, float)) for value in values) else None)

    for ax in axes:
        ax.set_facecolor('white')
        ax.spines[['top', 'right', 'left']].set_visible(False)
        ax.spines['bottom'].set_color('#d5dce7')
        ax.tick_params(axis='both', length=0, colors='#536176', labelsize=9)
        ax.grid(axis='y', color='#e8edf4', linewidth=0.8)
        ax.set_axisbelow(True)
        ax.set_xticks(x, labels)

    axes[0].set_title('Patch and test outcome', loc='left', weight='bold', color='#18263d')
    axes[0].set_xlim(-0.5, len(runs) - 0.5)
    axes[0].set_ylim(0, 1)
    axes[0].set_yticks([])
    axes[0].grid(False)
    for index, (run, status, color) in enumerate(zip(runs, status_labels, palette)):
        axes[0].text(index, 0.58, status.replace('_', ' ').upper(), ha='center', va='center',
                     fontsize=10, weight='bold', color=color,
                     bbox={'boxstyle': 'round,pad=0.6', 'facecolor': '#f0f3f8', 'edgecolor': 'none'})
        passed = run.get('evaluation', {}).get('tests_passed')
        detail = 'Tests passed' if passed is True else 'Tests failed' if passed is False else 'Tests not run'
        axes[0].text(index, 0.39, detail, ha='center', va='center', fontsize=9, color='#536176')

    bars = axes[1].bar(x, durations, color=palette, width=0.55)
    axes[1].set_title('Recorded duration', loc='left', weight='bold', color='#18263d')
    axes[1].set_ylabel('Seconds')
    axes[1].bar_label(bars, labels=[f'{v:.1f}s' for v in durations], padding=4, fontsize=9)
    axes[1].set_ylim(0, max(durations + [1]) * 1.25)

    bars = axes[2].bar(x, [v if v is not None else 0 for v in tokens], color=palette, width=0.55)
    axes[2].set_title('Model token usage', loc='left', weight='bold', color='#18263d')
    axes[2].set_ylabel('Input + output tokens')
    axes[2].bar_label(bars, labels=[f'{v:,}' if v is not None else 'unavailable' for v in tokens], padding=4, fontsize=9)
    axes[2].set_ylim(0, max([v or 0 for v in tokens] + [1]) * 1.25)

    fig.suptitle('Coding workflow experiment', x=0.07, y=0.96, ha='left', fontsize=19,
                 weight='bold', color='#18263d')
    tasks = {run['instance_id'] for run in runs}
    models = {run['model'] for run in runs}
    subtitle = (f"{next(iter(tasks))}  |  {next(iter(models))}"
                if len(tasks) == 1 and len(models) == 1
                else 'Different tasks or models shown • these runs are not directly comparable')
    fig.text(0.07, 0.895, subtitle,
             color='#536176', fontsize=10)
    fig.text(0.07, 0.025, 'Local adapted evaluation. Each bar is one run. '
             'Legacy duration is model time only; newer runs use end-to-end time.', color='#536176', fontsize=9)
    fig.subplots_adjust(left=0.07, right=0.97, top=0.80, bottom=0.20, wspace=0.35)
    destination.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(destination, dpi=180, facecolor=fig.get_facecolor())
    plt.close(fig)


def plot_roles(path, destination):
    run = json.loads((path / 'run.json').read_text(encoding='utf-8'))
    roles = run.get('roles', [])
    if not roles:
        raise ValueError('Run has no role records')
    labels = [role['role'].replace('_', ' ').title() for role in roles]
    durations = [role.get('elapsed_seconds', 0) for role in roles]
    tokens = [role.get('usage', {}).get('total_tokens') for role in roles]
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.5), facecolor='#f5f7fb')
    for ax, values, title, unit in zip(axes, (durations, tokens),
                                       ('Time by role', 'Tokens by role'), ('s', '')):
        ax.set_facecolor('white')
        bars = ax.barh(labels, [value or 0 for value in values], color='#d26c39', height=0.58)
        ax.invert_yaxis()
        ax.set_title(title, loc='left', weight='bold', color='#18263d')
        ax.grid(axis='x', color='#e8edf4')
        ax.set_axisbelow(True)
        ax.spines[['top', 'right', 'left']].set_visible(False)
        ax.tick_params(length=0, colors='#536176')
        ax.bar_label(bars, labels=[f'{value:,.1f}{unit}' if unit and value is not None
                                   else f'{value:,}' if value is not None else 'unavailable'
                                   for value in values], padding=4)
        ax.set_xlim(0, max([value or 0 for value in values] + [1]) * 1.3)
    fig.suptitle('Four-role run breakdown', x=0.12, y=0.96, ha='left', fontsize=18,
                 weight='bold', color='#18263d')
    fig.text(0.12, 0.89, f"{run['instance_id']}  |  {run['model']}", color='#536176', fontsize=9)
    fig.text(0.12, 0.04, 'Model calls only. Evaluation and other overhead are excluded from role times.',
             color='#536176', fontsize=9)
    fig.subplots_adjust(left=0.12, right=0.96, top=0.79, bottom=0.15, wspace=0.38)
    destination.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(destination, dpi=180, facecolor=fig.get_facecolor())
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('runs', type=Path, nargs='+')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--role-output', type=Path,
                        help='Also plot role metrics for the final supplied run')
    args = parser.parse_args()
    plot(args.runs, args.output)
    if args.role_output:
        plot_roles(args.runs[-1], args.role_output)
    print(f'Saved {args.output}')


if __name__ == '__main__':
    main()
