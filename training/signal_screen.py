"""Post-hoc static screen for repeated methods and exception handlers. No imports of candidates."""
import argparse
import ast
from collections import Counter
import json
from pathlib import Path
import subprocess
import tempfile

from bench.context import source


def repeats(code):
    counts = Counter()
    for node in ast.walk(ast.parse(code)):
        if isinstance(node, ast.ClassDef):
            names = Counter(f.name for f in node.body if isinstance(f, (ast.FunctionDef, ast.AsyncFunctionDef)))
            for name, n in names.items():
                if n > 1:
                    counts[("method",node.name,name)] += n-1
        elif isinstance(node, ast.Try):
            types = Counter(ast.dump(h.type) for h in node.handlers if h.type)
            for name, n in types.items():
                if n > 1:
                    counts[("handler",name)] += n-1
    return counts


def screen(root):
    rows = json.loads((root/"rows.json").read_text())
    distinct = {r["check"]:r for r in rows if r["patch"]}
    totals = Counter()
    sources = {}
    for r in distinct.values():
        uid = r["uid"]
        if uid not in sources:
            name, _, _, lines = source(uid)
            code = "".join(lines)
            sources[uid] = (name, code, repeats(code))
        name, code, original = sources[uid]
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/name
            path.parent.mkdir(parents=True)
            path.write_text(code)
            subprocess.run(["git","apply","--whitespace=nowarn","-"],cwd=folder,
                           input=r["patch"],text=True,check=True)
            new = repeats(path.read_text()) - original
        if new:
            totals["flagged"] += 1
            totals["passing_flagged"] += int(r["result"]["status"] == "passed")
            totals.update({k[0] for k in new})
    return dict(distinct=len(distinct), **totals)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("root",type=Path)
    print(json.dumps(screen(cli.parse_args().root),indent=2))
