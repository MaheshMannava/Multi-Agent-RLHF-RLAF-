import json
import subprocess
import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path

from swe_pilot.edits import edits_to_patch
from swe_pilot.workflow import run_workflow


class EditTests(unittest.TestCase):
    def test_exact_replacement_produces_applicable_patch(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / 'src').mkdir()
            (root / 'src/code.py').write_text('def value():\n    return 1\n')
            proposal = json.dumps({'edits': [{'path': 'src/code.py', 'old': '    return 1\n',
                                              'new': '    return 2\n'}]})
            patch = edits_to_patch(proposal, root, ['src/code.py'])
            patch_file = root / 'candidate.diff'
            patch_file.write_text(patch)
            subprocess.run(['git', 'apply', '--check', str(patch_file)], cwd=root, check=True)
            subprocess.run(['git', 'apply', str(patch_file)], cwd=root, check=True)
            self.assertEqual((root / 'src/code.py').read_text(), 'def value():\n    return 2\n')

    def test_rejects_ambiguous_or_unprovided_edits(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / 'src').mkdir()
            (root / 'src/code.py').write_text('same\nsame\n')
            proposal = {'edits': [{'path': 'src/code.py', 'old': 'same', 'new': 'other'}]}
            with self.assertRaisesRegex(ValueError, 'exactly once'):
                edits_to_patch(json.dumps(proposal), root, ['src/code.py'])
            proposal['edits'][0]['path'] = 'src/other.py'
            with self.assertRaisesRegex(ValueError, 'provided source'):
                edits_to_patch(json.dumps(proposal), root, ['src/code.py'])

    @patch('swe_pilot.workflow.evaluate')
    def test_workflow_sends_generated_diff_to_evaluator(self, evaluate):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            repo = root / 'repo'
            repo.mkdir()
            (repo / 'src').mkdir()
            (repo / 'src/code.py').write_text('value = 1\n')
            subprocess.run(['git', 'init', '-q', str(repo)], check=True)
            subprocess.run(['git', '-C', str(repo), 'config', 'user.email', 'test@example.invalid'], check=True)
            subprocess.run(['git', '-C', str(repo), 'config', 'user.name', 'Test'], check=True)
            subprocess.run(['git', '-C', str(repo), 'add', '.'], check=True)
            subprocess.run(['git', '-C', str(repo), 'commit', '-qm', 'fixture'], check=True)
            commit = subprocess.check_output(['git', '-C', str(repo), 'rev-parse', 'HEAD'], text=True).strip()
            task = {'instance_id': 'fixture', 'repo': 'org/repo', 'base_commit': commit,
                    'problem_statement': 'Change the value'}
            proposal = json.dumps({'edits': [{'path': 'src/code.py', 'old': 'value = 1', 'new': 'value = 2'}]})

            def fake_evaluate(repository, candidate, test_patch, python, output, base_commit, targets):
                self.assertIn('+value = 2', candidate.read_text())
                return {'status': 'passed'}

            evaluate.side_effect = fake_evaluate
            result = run_workflow(task, repo, ['src/code.py'], 'example:free', 'single', root / 'run',
                                  root / 'test.patch', Path('/usr/bin/true'),
                                  lambda prompt, model: (proposal, {}, 'stop'), patch_format='edits-json')
            self.assertEqual(result['evaluation']['status'], 'passed')
            self.assertIsNone(result['attempts'][0]['format_error'])


if __name__ == '__main__':
    unittest.main()
