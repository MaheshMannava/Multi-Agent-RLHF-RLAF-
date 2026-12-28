"""Convert one numbered replacement into a diff without executing model code."""
import ast
import difflib
import json
from collections import Counter
from .context import ROOT, REGIONS, source


def decode(text, snapshot):
    name, first, last, lines = snapshot
    text = text.strip()
    if text.startswith(("```json\n", "```\n")) and text.endswith("```"):
        text = text.split("\n", 1)[1][:-3]
    try:
        obj = json.loads(text)
    except (ValueError, RecursionError):
        return "", "json"
    if not isinstance(obj,dict) or set(obj) != {"start","end","lines"}:
        return "", "schema"
    a,b,content = obj["start"],obj["end"],obj["lines"]
    if type(a) is not int or type(b) is not int or not first <= a <= b <= last:
        return "", "bounds"
    if not isinstance(content,list) or not all(isinstance(x,str) and "\n" not in x
                                              and "\r" not in x for x in content):
        return "", "lines"
    after = lines[:a-1] + [x+"\n" for x in content] + lines[b:]
    if after == lines:
        return "", "unchanged"
    try:
        ast.parse("".join(after), filename=name, feature_version=(3,9))
    except (ValueError, SyntaxError, RecursionError):
        return "", "syntax"
    return "".join(difflib.unified_diff(lines,after,"a/"+name,"b/"+name)), "valid"


def convert():
    run = json.loads((ROOT/"generations.json").read_text())
    snapshots = {r["instance_id"]:source(r["instance_id"])
                 for r in json.loads((ROOT/"inputs.json").read_text())}
    expected = {f"{uid}-{arm}-{seed}" for uid in snapshots
                for arm in ("single","multi") for seed in (11,23,37)}
    rows = []
    for record in run["attempts"]:
        uid, arm, seed = (record[k] for k in ("instance_id","workflow","seed"))
        key = f"{uid}-{arm}-{seed}"
        if key != record["id"] or key not in expected:
            raise ValueError("Unexpected attempt")
        expected.remove(key)
        calls = record["calls"]
        roles = ["single_coder"] if arm=="single" else ["planner","investigator","team_coder","reviewer"]
        if [c["role"] for c in calls] != roles:
            raise ValueError("Unexpected roles")
        text, = [c["text"] for c in calls if c["role"].endswith("_coder")]
        patch, reason = decode(text, snapshots[uid])
        usage = {k:sum(c[k] for c in calls) for k in ("input_tokens","output_tokens")}
        if usage["output_tokens"]>1024:
            raise ValueError("Exceeded budget")
        rows.append(dict(instance_id=uid, id=key, workflow=arm, seed=seed,
                         patch=patch, validation=reason, **usage))
    if expected or len(snapshots)!=len(REGIONS):
        raise ValueError("Incomplete cohort")
    with (ROOT/"candidates.json").open("x") as stream:
        json.dump(rows,stream)
    print(Counter(r["validation"] for r in rows))
    print("Distinct nonempty issue-diff pairs:", len({(r["instance_id"],r["patch"]) for r in rows if r["patch"]}))


if __name__ == "__main__":
    convert()
