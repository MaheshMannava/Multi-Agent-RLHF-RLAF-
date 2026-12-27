"""Select bounded source context from an issue without using benchmark answers."""

from collections import Counter
from pathlib import Path
import re

from .data import public_task


def discover_source_files(task, repository, max_files=3, max_bytes=180_000):
    """Rank Python files using traceback filenames and issue identifiers."""
    issue = public_task(task)['problem_statement']
    if max_files < 1 or max_bytes < 1:
        raise ValueError('Discovery limits must be positive')
    root = Path(repository).resolve()
    src = root / 'src'
    if not src.is_dir() or not src.resolve().is_relative_to(root):
        raise ValueError('Repository does not have a src/ directory')
    traceback_names = Counter(Path(name).name for name in re.findall(r'File ["\']([^"\']+\.py)["\']', issue))
    identifiers = set(re.findall(r'\b[A-Za-z_][A-Za-z_0-9]{3,}\b', issue))
    identifiers = {word for word in identifiers if '_' in word or any(c.isupper() for c in word[1:])}
    ranked = []
    for path in sorted(src.rglob('*.py')):
        resolved = path.resolve()
        if not resolved.is_relative_to(src.resolve()) or not path.is_file():
            continue
        try:
            size = path.stat().st_size
            if size > max_bytes:
                continue
            text = path.read_text(encoding='utf-8')
        except (OSError, UnicodeError):
            continue
        hits = sum(1 for identifier in identifiers if re.search(r'\b' + re.escape(identifier) + r'\b', text))
        score = traceback_names[path.name] * 20 + hits
        if score:
            ranked.append((score, path.relative_to(root).as_posix(), size))
    ranked.sort(key=lambda item: (-item[0], item[1]))
    selected = []
    total = 0
    for score, name, size in ranked:
        if total + size <= max_bytes:
            selected.append({'path': name, 'score': score, 'bytes': size})
            total += size
            if len(selected) == max_files:
                break
    if not selected:
        raise ValueError('No source files matched the issue within the discovery limits')
    return selected
