"""Summarize one comparable run per workflow and task."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
from statistics import mean

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def summarize(paths):
    groups = defaultdict(list)
    models = set()
    repair_settings = set()
    patch_formats = set()
    completion_budgets = set()
    pipeline_versions = set()
    for path in paths:
        run = json.loads((path / 'run.json').read_text(encoding='utf-8'))
        run['_shared_prompt'] = (path / 'task.prompt.txt').read_text(encoding='utf-8')
        groups[run['workflow']].append(run)
        models.add(run['model'])
        repair_settings.add(run.get('repair_once', False))
        patch_formats.add(run.get('patch_format', 'diff'))
        completion_budgets.add(run.get('completion_budget'))
        pipeline_versions.add(run.get('pipeline_sha256'))
    if (set(groups) != {'single', 'multi'} or len(models) != 1 or len(repair_settings) != 1
            or len(patch_formats) != 1 or len(completion_budgets) != 1 or len(pipeline_versions) != 1):
        raise ValueError('Runs must use the same model, pipeline, repair setting, patch format and completion budget')
    tasks = []
    for runs in groups.values():
        ids = [run['instance_id'] for run in runs]
        if len(ids) != len(set(ids)):
            raise ValueError('Supply at most one run per task and workflow')
        tasks.append(set(ids))
    if tasks[0] != tasks[1]:
        raise ValueError('Workflows must cover the same tasks, including failed attempts')
    for single in groups['single']:
        multi = next(run for run in groups['multi'] if run['instance_id'] == single['instance_id'])
        if any(single[field] != multi[field] for field in ('base_commit', 'source_files', '_shared_prompt')):
            raise ValueError(f"Task context differs for {single['instance_id']}")
        single_tests = single.get('evaluation', {}).get('test_targets')
        multi_tests = multi.get('evaluation', {}).get('test_targets')
        if single_tests is not None and multi_tests is not None and single_tests != multi_tests:
            raise ValueError(f"Test targets differ for {single['instance_id']}")
    result = {}
    for workflow, runs in groups.items():
        evaluated = [run for run in runs if run.get('status') == 'completed'
                     and run.get('evaluation', {}).get('status') in
                     ('passed', 'test_failed', 'invalid_patch', 'patch_did_not_apply', 'candidate_syntax_error')]
        durations = [run['elapsed_seconds'] for run in evaluated]
        token_totals = []
        prompt_totals = []
        completion_totals = []
        for run in evaluated:
            tokens = [role.get('usage', {}).get('total_tokens') for role in run.get('roles', [])]
            if tokens and all(isinstance(value, (int, float)) for value in tokens):
                token_totals.append(sum(tokens))
            prompt = [role.get('usage', {}).get('prompt_tokens') for role in run.get('roles', [])]
            completion = [role.get('usage', {}).get('completion_tokens') for role in run.get('roles', [])]
            if (prompt and all(isinstance(value, (int, float)) for value in prompt)
                    and all(isinstance(value, (int, float)) for value in completion)):
                prompt_totals.append(sum(prompt))
                completion_totals.append(sum(completion))
        result[workflow] = {
            'attempted': len(runs), 'evaluated': len(evaluated),
            'passed': sum(run['evaluation']['status'] == 'passed' for run in evaluated),
            'excluded': len(runs) - len(evaluated),
            'mean_seconds': mean(durations) if durations else None,
            'mean_tokens': mean(token_totals) if len(token_totals) == len(evaluated) and token_totals else None,
            'mean_prompt_tokens': mean(prompt_totals) if len(prompt_totals) == len(evaluated) and prompt_totals else None,
            'mean_completion_tokens': mean(completion_totals) if len(completion_totals) == len(evaluated) and completion_totals else None,
        }
    return result, models.pop()


def plot_summary(paths, destination):
    summary, model = summarize(paths)
    names = ['single', 'multi']
    rows = [summary[name] for name in names]
    fig, axes = plt.subplots(1, 3, figsize=(15, 5.4), facecolor='#f5f7fb')
    values = [[100 * row['passed'] / row['evaluated'] if row['evaluated'] else 0 for row in rows],
              [row['mean_seconds'] or 0 for row in rows],
              [row['mean_tokens'] or 0 for row in rows]]
    titles = ['Local task success', 'Mean duration', 'Mean tokens']
    stack_tokens = (any(row['mean_tokens'] is not None for row in rows)
                    and all(row['mean_tokens'] is None or
                            (row['mean_prompt_tokens'] is not None and
                             abs(row['mean_tokens'] - row['mean_prompt_tokens'] - row['mean_completion_tokens']) < 0.001)
                            for row in rows))
    for index, (ax, data, title) in enumerate(zip(axes, values, titles)):
        ax.set_facecolor('white')
        if index == 2 and stack_tokens:
            prompt = [row['mean_prompt_tokens'] or 0 for row in rows]
            completion = [row['mean_completion_tokens'] or 0 for row in rows]
            ax.bar(['Single', 'Four-role'], prompt, color='#285aa8', width=0.55, label='Input')
            bars = ax.bar(['Single', 'Four-role'], completion, bottom=prompt, color='#d26c39',
                          width=0.55, label='Completion')
            ax.legend(frameon=False, fontsize=9, loc='upper left')
        else:
            bars = ax.bar(['Single', 'Four-role'], data, color=['#285aa8', '#d26c39'], width=0.55)
        ax.set_title(title, loc='left', weight='bold', color='#18263d')
        ax.grid(axis='y', color='#e8edf4')
        ax.set_axisbelow(True)
        ax.spines[['top', 'right', 'left']].set_visible(False)
        ax.tick_params(length=0, colors='#536176')
        if index == 0:
            labels = [f"{r['passed']}/{r['evaluated']} passed\n{r['excluded']} excluded"
                      if r['evaluated'] else f"No result\n{r['excluded']} excluded" for r in rows]
            ax.set_ylim(0, 112)
            ax.set_yticks([0, 25, 50, 75, 100])
            ax.set_ylabel('Percent')
        elif index == 1:
            labels = [f"{r['mean_seconds']:.1f}s" if r['mean_seconds'] is not None else 'unavailable' for r in rows]
            ax.set_ylim(0, max(data + [1]) * 1.25)
            ax.set_ylabel('Seconds per completed run')
        else:
            labels = [f"{r['mean_tokens']:,.0f}" if r['mean_tokens'] is not None else 'unavailable' for r in rows]
            ax.set_ylim(0, max(data + [1]) * 1.25)
            ax.set_ylabel('Tokens per completed run')
        if index == 2 and stack_tokens:
            for bar, value, label in zip(bars, data, labels):
                ax.annotate(label, (bar.get_x() + bar.get_width() / 2, value),
                            xytext=(0, 6), textcoords='offset points', ha='center', fontsize=9)
        else:
            ax.bar_label(bars, labels=labels, padding=6, fontsize=9)
    fig.suptitle('Local SWE-bench development runs', x=0.07, y=0.96, ha='left', fontsize=19,
                 weight='bold', color='#18263d')
    fig.text(0.07, 0.895, f'{model}  |  {rows[0]["attempted"]} tasks per workflow', color='#536176', fontsize=10)
    fig.text(0.07, 0.025, 'Invalid patches count as unsuccessful. Provider and setup errors are excluded and shown. '
             'Local adapted evaluation; small sample.', color='#536176', fontsize=9)
    fig.subplots_adjust(left=0.07, right=0.97, top=0.80, bottom=0.16, wspace=0.35)
    destination.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(destination, dpi=180, facecolor=fig.get_facecolor())
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('runs', type=Path, nargs='+')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    try:
        plot_summary(args.runs, args.output)
    except (OSError, ValueError, KeyError) as exc:
        parser.exit(1, f'Cannot summarize: {exc}\n')
    print(f'Saved {args.output}')


if __name__ == '__main__':
    main()
