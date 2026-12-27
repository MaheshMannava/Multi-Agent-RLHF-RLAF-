import json
import tempfile
import unittest
from pathlib import Path

from swe_pilot.plot_summary import summarize


class SummaryTests(unittest.TestCase):
    def test_distinguishes_invalid_patch_from_provider_failure(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            paths = []
            for workflow in ('single', 'multi'):
                for task, status in (('one', 'invalid_patch'), ('two', 'error')):
                    output = root / f'{workflow}-{task}'
                    output.mkdir()
                    run = {'instance_id': task, 'base_commit': task, 'source_files': ['src/a.py'],
                           'workflow': workflow, 'model': 'model:free', 'status': 'completed' if status != 'error' else 'failed',
                           'elapsed_seconds': 2, 'roles': [{'usage': {'total_tokens': 12}}]}
                    if status != 'error':
                        run['evaluation'] = {'status': status}
                    (output / 'run.json').write_text(json.dumps(run))
                    (output / 'task.prompt.txt').write_text(task)
                    paths.append(output)
            result, _ = summarize(paths)
            self.assertEqual(result['single']['passed'], 0)
            self.assertEqual(result['single']['evaluated'], 1)
            self.assertEqual(result['single']['excluded'], 1)
            self.assertEqual(result['multi']['mean_tokens'], 12)
            changed = paths[-1] / 'run.json'
            run = json.loads(changed.read_text())
            run['completion_budget'] = 100
            changed.write_text(json.dumps(run))
            with self.assertRaisesRegex(ValueError, 'completion budget'):
                summarize(paths)


if __name__ == '__main__':
    unittest.main()
