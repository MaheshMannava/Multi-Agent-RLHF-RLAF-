"""Save an explicitly supplied preference between two real candidate patches."""

import argparse
import json
from pathlib import Path


def create_preference(left, right, winner, source, rationale, output):
    runs = [json.loads((path / 'run.json').read_text(encoding='utf-8')) for path in (left, right)]
    for field in ('instance_id', 'base_commit', 'source_files'):
        if runs[0][field] != runs[1][field]:
            raise ValueError(f'Runs do not match on {field}')
    patches = [(path / 'patch.diff').read_text(encoding='utf-8') for path in (left, right)]
    if not all(patch.strip() for patch in patches):
        raise ValueError('Both candidate patches must be nonempty')
    if patches[0] == patches[1]:
        raise ValueError('Candidate patches are identical')
    prompts = [(path / 'task.prompt.txt').read_text(encoding='utf-8') for path in (left, right)]
    if prompts[0] != prompts[1]:
        raise ValueError('Runs do not have the same task prompt')
    proposals = []
    for path, run, patch in zip((left, right), runs, patches):
        if run.get('patch_format', 'diff') == 'edits-json':
            role = 'coder_retry' if len(run.get('attempts', [])) > 1 else 'coder'
            proposals.append((path / f'{role}.response.txt').read_text(encoding='utf-8'))
        else:
            proposals.append(patch)
    chosen = 0 if winner == 'left' else 1
    record = {
        'instance_id': runs[0]['instance_id'], 'base_commit': runs[0]['base_commit'],
        'source_files': runs[0]['source_files'], 'label_source': source, 'rationale': rationale,
        'chosen_run': str((left, right)[chosen]), 'rejected_run': str((left, right)[1 - chosen]),
        'prompt': prompts[0], 'chosen': proposals[chosen], 'rejected': proposals[1 - chosen],
        'chosen_patch': patches[chosen], 'rejected_patch': patches[1 - chosen],
    }
    with output.open('x', encoding='utf-8') as stream:
        json.dump(record, stream, indent=2)
        stream.write('\n')
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--left', type=Path, required=True)
    parser.add_argument('--right', type=Path, required=True)
    parser.add_argument('--winner', choices=['left', 'right'], required=True)
    parser.add_argument('--source', choices=['human', 'ai'], required=True)
    parser.add_argument('--rationale', required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    try:
        create_preference(args.left, args.right, args.winner, args.source, args.rationale, args.output)
    except (OSError, ValueError, KeyError) as exc:
        parser.exit(1, f'Preference not saved: {exc}\n')
    print(f'Saved preference to {args.output}')


if __name__ == '__main__':
    main()
