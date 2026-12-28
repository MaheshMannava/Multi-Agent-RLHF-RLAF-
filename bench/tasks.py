"""Freeze the development cohort and keep test data in the ignored run directory."""
import json
from pathlib import Path
from datasets import Dataset

REPOS = {'marshmallow-code/marshmallow','pvlib/pvlib-python','pydicom/pydicom','pylint-dev/astroid'}


def export():
    cache = Path.home()/'.cache/huggingface/datasets/SWE-bench___swe-bench_lite'
    source, = cache.glob('*/*/*/*dev*.arrow')
    rows = [{k: row[k] for k in ('instance_id','repo','base_commit','problem_statement',
            'patch','test_patch','FAIL_TO_PASS','PASS_TO_PASS')}
            for row in Dataset.from_file(str(source)) if row['repo'] in REPOS]
    assert len(rows) == len({r['instance_id'] for r in rows}) == 17
    with Path('runs/repair01/tasks.json').open('x') as stream:
        json.dump(rows,stream)


if __name__ == '__main__':
    export()
