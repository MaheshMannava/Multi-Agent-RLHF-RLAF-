import tempfile
import unittest
from pathlib import Path

from swe_pilot.discovery import discover_source_files


class DiscoveryTests(unittest.TestCase):
    def test_uses_public_issue_and_excludes_reference_and_tests(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / 'src').mkdir()
            (root / 'tests').mkdir()
            (root / 'src' / 'important.py').write_text('def handle_value():\n    pass\n')
            (root / 'src' / 'other.py').write_text('def unrelated():\n    pass\n')
            (root / 'tests' / 'important.py').write_text('handle_value\n')
            task = {'instance_id': 'x', 'repo': 'org/repo', 'base_commit': 'abc',
                    'problem_statement': 'File "/package/important.py", line 1, in handle_value',
                    'patch': 'src/other.py'}
            selected = discover_source_files(task, root, max_files=1)
            self.assertEqual([item['path'] for item in selected], ['src/important.py'])
            self.assertGreater(selected[0]['score'], 0)

    def test_respects_size_limit(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / 'src').mkdir()
            (root / 'src' / 'code.py').write_text('def handle_value(): pass\n')
            task = {'instance_id': 'x', 'repo': 'org/repo', 'base_commit': 'abc',
                    'problem_statement': 'handle_value'}
            with self.assertRaisesRegex(ValueError, 'No source files'):
                discover_source_files(task, root, max_bytes=1)


if __name__ == '__main__':
    unittest.main()
