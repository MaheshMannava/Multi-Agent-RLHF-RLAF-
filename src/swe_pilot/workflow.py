"""Run a single-request or four-role coding workflow on the local pilot task."""

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import time
import urllib.error

from .controller import build_prompt, propose
from .data import public_task
from .evaluate import evaluate
from .edits import edits_to_patch
from .discovery import discover_source_files


def timestamp():
    return datetime.now(timezone.utc).isoformat()


def strip_fence(text):
    lines = text.splitlines()
    if len(lines) > 1 and lines[0].startswith('```') and lines[-1].strip() == '```':
        return '\n'.join(lines[1:-1]) + '\n'
    return text


def run_workflow(task, repository, source_files, model, workflow, output,
                 test_patch, python, request, repair_once=False, test_targets=None,
                 patch_format='diff', completion_budget=None, discovery=None):
    """Save each model response and an evaluation, including partial failures."""
    task = public_task(task)
    repository = repository.resolve()
    head = subprocess.check_output(['git', '-C', str(repository), 'rev-parse', 'HEAD'], text=True).strip()
    dirty = subprocess.check_output(['git', '-C', str(repository), 'status', '--porcelain'], text=True).strip()
    if head != task['base_commit'] or dirty:
        raise ValueError('Repository must be clean and checked out at the task base commit')
    prompt = build_prompt(task, repository, source_files)
    context = 'Issue:\n' + prompt.split('\n\nIssue:\n', 1)[1]
    if patch_format == 'edits-json':
        prompt = ('Fix the issue using exact text replacements. Return ONLY a JSON object with an '
                  '"edits" array. Each edit must have "path", "old", and "new" strings. '
                  'The path must be one of the supplied src/ files. Copy old text exactly, including '
                  'indentation and newlines, and make it long enough to occur exactly once in the file. '
                  'Use JSON escapes for newlines. Preserve all code not needing a change.\n\n' + context)
    elif patch_format != 'diff':
        raise ValueError(f'Unknown patch format: {patch_format}')
    max_calls = (1 if workflow == 'single' else 4) + int(repair_once)
    if completion_budget is not None and completion_budget < max_calls:
        raise ValueError('Completion budget must allow at least one token per possible call')
    per_call_limit = completion_budget // max_calls if completion_budget is not None else None
    output.mkdir(parents=True, exist_ok=False)
    (output / 'task.prompt.txt').write_text(prompt, encoding='utf-8')
    started = time.monotonic()
    package = Path(__file__).parent
    digest = hashlib.sha256()
    for name in ('workflow.py', 'controller.py', 'edits.py', 'evaluate.py', 'discovery.py'):
        digest.update(name.encode('utf-8'))
        digest.update((package / name).read_bytes())
    result = {
        'schema_version': 1, 'instance_id': task['instance_id'], 'base_commit': head,
        'workflow': workflow, 'model': model, 'source_files': source_files,
        'repair_once': repair_once, 'patch_format': patch_format,
        'completion_budget': completion_budget, 'completion_limit_per_call': per_call_limit,
        'discovery': discovery,
        'pipeline_sha256': digest.hexdigest(),
        'started_at': timestamp(), 'status': 'running', 'roles': [],
    }

    def save():
        temporary = output / 'run.json.tmp'
        temporary.write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
        temporary.replace(output / 'run.json')

    def call(role, content):
        role_result = {'role': role, 'started_at': timestamp(), 'status': 'running'}
        result['roles'].append(role_result)
        (output / f'{role}.prompt.txt').write_text(content, encoding='utf-8')
        save()
        role_started = time.monotonic()
        try:
            response, usage, finish_reason = request(content, model)
            role_result.update(usage=usage, finish_reason=finish_reason)
            (output / f'{role}.response.txt').write_text(response, encoding='utf-8')
            if per_call_limit is not None:
                tokens = usage.get('completion_tokens')
                if not isinstance(tokens, int) or isinstance(tokens, bool) or tokens < 0:
                    raise ValueError(f'{role} did not report completion token usage')
                if tokens > per_call_limit:
                    raise ValueError(f'{role} exceeded the per-call completion limit')
            if not response.strip():
                raise ValueError(f'{role} returned an empty response')
            role_result['status'] = 'completed'
            return response
        except (Exception, KeyboardInterrupt) as exc:
            role_result.update(status='failed', error=str(exc))
            raise
        finally:
            role_result['finished_at'] = timestamp()
            role_result['elapsed_seconds'] = round(time.monotonic() - role_started, 3)
            save()

    def make_patch(response):
        if patch_format == 'diff':
            return strip_fence(response), None
        try:
            return edits_to_patch(strip_fence(response), repository, source_files), None
        except ValueError as exc:
            return 'Invalid structured edit response; see model response.\n', str(exc)

    try:
        if workflow == 'single':
            proposal = call('coder', prompt)
        elif workflow == 'multi':
            plan = call('coordinator', 'Plan a concise approach to this coding issue. Do not write a patch.\n\n' + context)
            investigation = call('investigator', 'Identify the relevant code and likely cause. Do not write a patch.\n\n'
                                 + context + '\n\nCoordinator plan:\n' + plan)
            proposal = call('coder', prompt + '\n\nCoordinator plan:\n' + plan
                         + '\n\nInvestigation:\n' + investigation)
        else:
            raise ValueError(f'Unknown workflow: {workflow}')
        patch, format_error = make_patch(proposal)
        (output / 'patch.diff').write_text(patch, encoding='utf-8')
        evaluation = evaluate(repository, output / 'patch.diff', test_patch, python,
                              output / 'evaluation', task['base_commit'], test_targets)
        result['evaluation'] = evaluation
        result['attempts'] = [{'patch': 'patch.diff', 'evaluation': 'evaluation', 'status': evaluation['status'],
                               'format_error': format_error}]
        save()
        if repair_once and evaluation['status'] in ('invalid_patch', 'patch_did_not_apply', 'candidate_syntax_error', 'test_failed'):
            (output / 'patch.initial.diff').write_text(patch, encoding='utf-8')
            result['attempts'][0]['patch'] = 'patch.initial.diff'
            feedback = (output / 'evaluation' / 'test-output.txt').read_text(encoding='utf-8')
            diagnostic = format_error or feedback[-12000:]
            revised = call('coder_retry', prompt + '\n\nThe previous proposal was rejected. '
                           'Correct it using the diagnostic below, following the requested output format.\n\n'
                           + 'Previous proposal:\n' + proposal + '\n\nDiagnostic:\n' + diagnostic)
            patch, format_error = make_patch(revised)
            (output / 'patch.diff').write_text(patch, encoding='utf-8')
            evaluation = evaluate(repository, output / 'patch.diff', test_patch, python,
                                  output / 'evaluation-retry', task['base_commit'], test_targets)
            result['evaluation'] = evaluation
            result['attempts'].append({'patch': 'patch.diff', 'evaluation': 'evaluation-retry',
                                       'status': evaluation['status'], 'format_error': format_error})
            save()
        if workflow == 'multi':
            evaluation_dir = result['attempts'][-1]['evaluation']
            test_output = (output / evaluation_dir / 'test-output.txt').read_text(encoding='utf-8')
            call('reviewer', 'Review the patch and test result for this issue. Explain remaining concerns briefly.\n\n'
                 + context + '\n\nProposed patch:\n' + patch
                 + '\n\nEvaluation status: ' + evaluation['status']
                 + '\n\nTest output:\n' + test_output[-12000:])
        result['status'] = 'completed'
    except (Exception, KeyboardInterrupt) as exc:
        result['status'] = 'failed'
        result['error'] = str(exc)
        raise
    finally:
        result['finished_at'] = timestamp()
        result['elapsed_seconds'] = round(time.monotonic() - started, 3)
        save()
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--task', required=True, type=Path)
    parser.add_argument('--repository', required=True, type=Path)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--file', action='append')
    source.add_argument('--discover', action='store_true', help='Select source files from issue text')
    parser.add_argument('--discovery-max-files', type=int, default=3)
    parser.add_argument('--discovery-max-bytes', type=int, default=180000)
    parser.add_argument('--model', required=True)
    parser.add_argument('--workflow', required=True, choices=['single', 'multi'])
    parser.add_argument('--test-patch', required=True, type=Path)
    parser.add_argument('--python', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--repair-once', action='store_true', help='Allow one patch repair using evaluator feedback')
    parser.add_argument('--test-target', action='append', help='Pytest path under test/ or tests/; repeat for multiple targets')
    parser.add_argument('--patch-format', choices=['diff', 'edits-json'], default='diff')
    parser.add_argument('--completion-budget', type=int,
                        help='Maximum aggregate completion tokens, split evenly across possible model calls')
    args = parser.parse_args()
    if not args.model.endswith(':free'):
        parser.error('Only explicit OpenRouter free model IDs ending in :free are allowed')
    max_calls = (1 if args.workflow == 'single' else 4) + int(args.repair_once)
    if args.completion_budget is not None and args.completion_budget < max_calls:
        parser.error('Completion budget must allow at least one token per possible call')
    max_tokens = args.completion_budget // max_calls if args.completion_budget is not None else 6000
    key = os.environ.get('OPENROUTER_API_KEY')
    if not key:
        parser.error('OPENROUTER_API_KEY is not set')
    try:
        task = json.loads(args.task.read_text(encoding='utf-8'))
        discovery = (discover_source_files(task, args.repository, args.discovery_max_files,
                                           args.discovery_max_bytes) if args.discover else None)
        files = [item['path'] for item in discovery] if discovery else args.file
        def request(prompt, model):
            def timed_out(signum, frame):
                raise TimeoutError('Model request exceeded 120 seconds')

            previous = signal.signal(signal.SIGALRM, timed_out)
            signal.setitimer(signal.ITIMER_REAL, 120)
            try:
                return propose(prompt, model, key, max_tokens=max_tokens)
            finally:
                signal.setitimer(signal.ITIMER_REAL, 0)
                signal.signal(signal.SIGALRM, previous)

        result = run_workflow(task, args.repository, files, args.model, args.workflow,
                              args.output, args.test_patch, args.python, request, args.repair_once,
                              args.test_target, args.patch_format, args.completion_budget, discovery)
    except (OSError, ValueError, subprocess.CalledProcessError, urllib.error.URLError) as exc:
        parser.exit(1, f'Run failed: {exc}\n')
    print(json.dumps({'status': result['status'], 'evaluation': result['evaluation']['status'],
                      'output': str(args.output)}, indent=2))
    return 0 if result['evaluation']['status'] == 'passed' else 1


if __name__ == '__main__':
    raise SystemExit(main())
