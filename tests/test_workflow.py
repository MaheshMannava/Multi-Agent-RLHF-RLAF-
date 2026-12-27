import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from swe_pilot.workflow import run_workflow


class WorkflowTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.repo = self.root / 'repo'
        self.repo.mkdir()
        subprocess.run(['git', 'init', '-q', str(self.repo)], check=True)
        subprocess.run(['git', '-C', str(self.repo), 'config', 'user.email', 'test@example.invalid'], check=True)
        subprocess.run(['git', '-C', str(self.repo), 'config', 'user.name', 'Test'], check=True)
        (self.repo / 'source.py').write_text('value = 1\n')
        subprocess.run(['git', '-C', str(self.repo), 'add', '.'], check=True)
        subprocess.run(['git', '-C', str(self.repo), 'commit', '-qm', 'fixture'], check=True)
        commit = subprocess.check_output(['git', '-C', str(self.repo), 'rev-parse', 'HEAD'], text=True).strip()
        self.task = {'instance_id': 'fixture', 'repo': 'org/repo', 'base_commit': commit,
                     'problem_statement': 'Fix the issue', 'patch': 'hidden answer'}

    @patch('swe_pilot.workflow.evaluate')
    def test_multi_runs_roles_in_order_and_saves_evaluation(self, evaluate):
        def fake_evaluate(repo, candidate, test_patch, python, output, commit, test_targets):
            output.mkdir()
            (output / 'test-output.txt').write_text('tests passed')
            return {'status': 'passed', 'tests_passed': True}
        evaluate.side_effect = fake_evaluate
        prompts = []
        responses = iter(['plan', 'investigation', 'patch contents', 'review'])

        def request(prompt, model):
            prompts.append(prompt)
            return next(responses), {'total_tokens': 10}, 'stop'

        result = run_workflow(self.task, self.repo, ['source.py'], 'example:free', 'multi',
                              self.root / 'run', self.root / 'tests.patch', Path('/usr/bin/true'), request)
        self.assertEqual([r['role'] for r in result['roles']], ['coordinator', 'investigator', 'coder', 'reviewer'])
        self.assertEqual(result['evaluation']['status'], 'passed')
        self.assertIn('investigation', prompts[2])
        self.assertIn('tests passed', prompts[3])
        self.assertTrue(all('hidden answer' not in prompt for prompt in prompts))
        self.assertTrue((self.root / 'run' / 'run.json').exists())

    def test_failure_is_saved_for_diagnosis(self):
        def request(prompt, model):
            raise ValueError('provider unavailable')

        output = self.root / 'run'
        with self.assertRaisesRegex(ValueError, 'provider unavailable'):
            run_workflow(self.task, self.repo, ['source.py'], 'example:free', 'single',
                         output, self.root / 'tests.patch', Path('/usr/bin/true'), request)
        import json
        run = json.loads((output / 'run.json').read_text())
        self.assertEqual(run['status'], 'failed')
        self.assertEqual(run['roles'][0]['status'], 'failed')

    @patch('swe_pilot.workflow.evaluate')
    def test_repair_retains_original_patch_and_uses_diagnostic(self, evaluate):
        statuses = iter(['invalid_patch', 'passed'])

        def fake_evaluate(repo, candidate, test_patch, python, output, commit, test_targets):
            output.mkdir()
            (output / 'test-output.txt').write_text('bad hunk header')
            return {'status': next(statuses)}
        evaluate.side_effect = fake_evaluate
        responses = iter(['bad patch', 'repaired patch'])
        prompts = []

        def request(prompt, model):
            prompts.append(prompt)
            return next(responses), {}, 'stop'

        output = self.root / 'repair'
        result = run_workflow(self.task, self.repo, ['source.py'], 'example:free', 'single',
                              output, self.root / 'tests.patch', Path('/usr/bin/true'), request,
                              repair_once=True)
        self.assertEqual([attempt['status'] for attempt in result['attempts']], ['invalid_patch', 'passed'])
        self.assertEqual((output / 'patch.initial.diff').read_text(), 'bad patch')
        self.assertEqual((output / 'patch.diff').read_text(), 'repaired patch')
        self.assertIn('bad hunk header', prompts[1])

    def test_completion_budget_requires_provider_usage_and_records_failure(self):
        def request(prompt, model):
            return 'patch', {'completion_tokens': 11}, 'stop'

        output = self.root / 'budget'
        with self.assertRaisesRegex(ValueError, 'exceeded the per-call completion limit'):
            run_workflow(self.task, self.repo, ['source.py'], 'example:free', 'single', output,
                         self.root / 'tests.patch', Path('/usr/bin/true'), request, completion_budget=10)
        import json
        run = json.loads((output / 'run.json').read_text())
        self.assertEqual(run['status'], 'failed')
        self.assertEqual(run['roles'][0]['usage']['completion_tokens'], 11)

    @patch('swe_pilot.workflow.evaluate')
    def test_multi_distributes_completion_budget_across_four_calls(self, evaluate):
        def fake_evaluate(repo, candidate, test_patch, python, output, commit, test_targets):
            output.mkdir()
            (output / 'test-output.txt').write_text('ok')
            return {'status': 'passed', 'tests_passed': True}
        evaluate.side_effect = fake_evaluate
        result = run_workflow(self.task, self.repo, ['source.py'], 'example:free', 'multi',
                              self.root / 'budgeted', self.root / 'tests.patch', Path('/usr/bin/true'),
                              lambda prompt, model: ('response', {'completion_tokens': 4}, 'stop'),
                              completion_budget=16)
        self.assertEqual(result['completion_limit_per_call'], 4)
        self.assertEqual(sum(role['usage']['completion_tokens'] for role in result['roles']), 16)


if __name__ == '__main__':
    unittest.main()
