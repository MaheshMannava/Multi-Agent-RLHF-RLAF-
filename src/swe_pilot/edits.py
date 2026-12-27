"""Convert explicit exact-match source edits into a unified patch."""

import difflib
import json
from pathlib import Path


def edits_to_patch(response, repository, source_files):
    """Validate edits against the supplied files and return a deterministic diff."""
    try:
        proposal = json.loads(response)
    except json.JSONDecodeError as exc:
        raise ValueError(f'Invalid edit JSON: {exc.msg}') from exc
    if not isinstance(proposal, dict) or not isinstance(proposal.get('edits'), list) or not proposal['edits']:
        raise ValueError('Expected an object with a nonempty edits array')

    root = Path(repository).resolve()
    originals = {}
    edited = {}
    for edit in proposal['edits']:
        if not isinstance(edit, dict):
            raise ValueError('Each edit must be an object')
        name, old, new = edit.get('path'), edit.get('old'), edit.get('new')
        if not isinstance(name, str) or name not in source_files or not name.startswith('src/'):
            raise ValueError('Each edit path must be a provided source file under src/')
        if not isinstance(old, str) or not old or not isinstance(new, str) or old == new:
            raise ValueError('Each edit needs a nonempty old string and a different new string')
        path = (root / name).resolve()
        if not path.is_relative_to(root) or not path.is_file():
            raise ValueError(f'Invalid source path: {name}')
        if name not in originals:
            with path.open(encoding='utf-8', newline='') as stream:
                originals[name] = stream.read()
            if not originals[name].endswith('\n'):
                raise ValueError(f'Source file must end with a newline: {name}')
            edited[name] = originals[name]
        if edited[name].count(old) != 1:
            raise ValueError(f'Old text must occur exactly once in {name}')
        edited[name] = edited[name].replace(old, new, 1)
        if not edited[name].endswith('\n'):
            raise ValueError(f'Edited file must end with a newline: {name}')

    patch = ''.join(''.join(difflib.unified_diff(
        originals[name].splitlines(keepends=True), edited[name].splitlines(keepends=True),
        fromfile=f'a/{name}', tofile=f'b/{name}')) for name in sorted(originals))
    if not patch:
        raise ValueError('Edits did not produce a change')
    return patch
