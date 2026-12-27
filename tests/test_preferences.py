import json
import tempfile
import unittest
from pathlib import Path

from swe_pilot.preferences import create_preference


class PreferenceTests(unittest.TestCase):
    def test_saves_actual_selection_and_rejects_mismatched_tasks(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            left, right = root / 'left', root / 'right'
            run = {'instance_id': 'issue', 'base_commit': 'abc', 'source_files': ['source.py']}
            for path, patch in ((left, 'first patch'), (right, 'second patch')):
                path.mkdir()
                (path / 'run.json').write_text(json.dumps(run))
                (path / 'patch.diff').write_text(patch)
                (path / 'task.prompt.txt').write_text('shared prompt')
            result = create_preference(left, right, 'right', 'human', 'fixes the issue', root / 'label.json')
            self.assertEqual(result['chosen'], 'second patch')
            self.assertEqual(result['rejected'], 'first patch')
            self.assertEqual(result['label_source'], 'human')
            (right / 'task.prompt.txt').write_text('different context')
            with self.assertRaisesRegex(ValueError, 'same task prompt'):
                create_preference(left, right, 'right', 'human', 'reason', root / 'other.json')

    def test_structured_proposals_match_prompt_format(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            left, right = root / 'left', root / 'right'
            run = {'instance_id': 'issue', 'base_commit': 'abc', 'source_files': ['src/a.py'],
                   'patch_format': 'edits-json'}
            for path, patch, response in ((left, 'first diff', '{"first":1}'),
                                           (right, 'second diff', '{"second":2}')):
                path.mkdir()
                (path / 'run.json').write_text(json.dumps(run))
                (path / 'patch.diff').write_text(patch)
                (path / 'coder.response.txt').write_text(response)
                (path / 'task.prompt.txt').write_text('request JSON edits')
            record = create_preference(left, right, 'right', 'ai', 'reason', root / 'label.json')
            self.assertEqual(record['chosen'], '{"second":2}')
            self.assertEqual(record['chosen_patch'], 'second diff')


if __name__ == '__main__':
    unittest.main()
