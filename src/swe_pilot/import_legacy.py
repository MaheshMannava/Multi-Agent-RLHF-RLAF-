"""Convert the tracked single-request pilot result into the chart's run format."""

import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    proposal = json.loads((args.source / 'proposal.json').read_text(encoding='utf-8'))
    evaluation = json.loads((args.source / 'evaluation.json').read_text(encoding='utf-8'))
    args.output.mkdir(parents=True, exist_ok=False)
    run = {
        'schema_version': 1, 'instance_id': proposal['instance_id'],
        'base_commit': evaluation['base_commit'], 'workflow': 'single', 'model': proposal['model'],
        'source_files': proposal['source_files'], 'status': 'completed',
        'elapsed_seconds': proposal['elapsed_seconds'], 'duration_scope': 'model request only',
        'roles': [{'role': 'coder', 'usage': proposal['usage']}], 'evaluation': evaluation,
        'source': str(args.source), 'legacy': True,
    }
    (args.output / 'run.json').write_text(json.dumps(run, indent=2) + '\n', encoding='utf-8')
    print(f'Saved {args.output / "run.json"}')


if __name__ == '__main__':
    main()
