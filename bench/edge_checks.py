"""Retrospective stress tests for the three distinct PPO pilot passes."""
import argparse
import hashlib
import json
from pathlib import Path

from bench.context import ROOT

MARSH = "marshmallow-code__marshmallow-1343"
PV = "pvlib__pvlib-python-1154"
EXTRA = {
    MARSH: '''from marshmallow import Schema, fields, validates


def test_bound_field_value():
    seen = []

    class Sample(Schema):
        count = fields.Integer()

        @validates("count")
        def record(self, value):
            seen.append(value)

    schema = Sample()
    assert schema.validate({"count": "37"}) == {}
    assert schema.validate({"count": "0"}) == {}
    assert schema.validate({}) == {}
    assert seen == [37, 0]
''',
    PV: '''import numpy as np
from pvlib.irradiance import reindl


def test_zero_ghi_strict():
    with np.errstate(divide="raise", invalid="raise"):
        result = reindl(40, 180, np.array([0., 100.]), np.array([0., 0.]),
                        np.array([0., 100.]), 1367., np.array([95., 30.]), 180.)
    np.testing.assert_allclose(result, [0., 50. * (1 + np.cos(np.deg2rad(40)))])
''',
}


def supplement(task):
    """Attach evaluator-only tests without altering the saved benchmark patch."""
    lines = EXTRA[task["instance_id"]].splitlines()
    extra = ("diff --git a/test_extra.py b/test_extra.py\nnew file mode 100644\n"
             "--- /dev/null\n+++ b/test_extra.py\n"
             f"@@ -0,0 +1,{len(lines)} @@\n" + "".join(f"+{s}\n" for s in lines))
    return dict(repo=task["repo"], test_patch=task["test_patch"].rstrip("\n")+"\n"+extra,
                FAIL_TO_PASS=[*task["FAIL_TO_PASS"], "test_extra.py"])


def read(path):
    return json.loads(path.read_text())


def passes():
    pools = {k: set() for k in ("training", "coder", "team")}
    root = Path("runs/repo-ppo02")
    for arm in read(root / "manifest.json")["arms"]:
        data = read(root / f"{arm}.json")
        groups = dict(training=[r for b in data["training"] for r in b["rows"]],
                      **data["evaluation"])
        for group, rows in groups.items():
            for row in rows:
                if row["result"]["status"] == "passed":
                    if row["uid"] != (MARSH if group == "training" else PV) or not row["patch"]:
                        raise ValueError("Unexpected passing candidate")
                    pools[group].add(row["patch"])
    if any(len(pool) != 1 for pool in pools.values()) or pools["coder"] == pools["team"]:
        raise ValueError("Expected exactly three distinct passing edits")
    return {k: next(iter(v)) for k, v in pools.items()}


def jobs():
    tasks = {r["instance_id"]: r for r in read(ROOT / "tasks.json")}
    controls = read(ROOT / "controls.json")
    patches = passes()
    for uid, groups in [(MARSH, ["training"]), (PV, ["coder", "team"])]:
        task = tasks[uid]
        checks = {"base": "", "reference": task["patch"], **{g: patches[g] for g in groups}}
        for label, patch in checks.items():
            kind = "candidate" if label in groups else label
            yield (uid, label), (uid, controls[uid]["archive_sha256"], supplement(task), patch, kind)


def outcome(raw, control):
    if raw["status"] != "evaluated" or raw["code"] not in (0, 1):
        raise ValueError("Unusable evaluation")
    tests = raw["tests"]
    original = set(control["target"] + control["preserved"])
    extra = [t for t in tests if t.startswith("test_extra::")]
    if len(extra) != 1 or original - set(tests):
        raise ValueError("Unexpected test coverage")
    if set(tests.values()) - {"pass", "failure", "skipped"} or raw["code"] != int("failure" in tests.values()):
        raise ValueError("Inconsistent test outcomes")
    if any(tests[t] == "skipped" for t in original.union(extra)):
        raise ValueError("Required test skipped")
    return dict(original_required_passed=sum(tests[t] == "pass" for t in original),
                original_required_total=len(original), supplemental=tests[extra[0]],
                other_failures=sum(tests[t] == "failure" for t in set(tests) - original - set(extra)),
                skipped=sum(s == "skipped" for s in tests.values()))


def main(folder, launch):
    if Path("runs").resolve() not in folder.resolve().parents:
        raise ValueError("Use a new folder under runs/")
    checks = dict(jobs())
    if launch:
        from bench.evaluate import app, isolated
        folder.mkdir(parents=True, exist_ok=False)
        with app.run():
            for (uid, label), result in zip(checks, isolated.starmap(list(checks.values())), strict=True):
                (folder / f"{uid}-{label}.json").write_text(json.dumps(result))
                print(uid, label, result["status"], result.get("code"), flush=True)
        (folder / "inputs.json").write_text(json.dumps(fingerprints(checks)))
    if read(folder / "inputs.json") != fingerprints(checks):
        raise ValueError("Inputs changed")
    controls = read(ROOT / "controls.json")
    results = {}
    for uid, label in checks:
        raw = read(folder / f"{uid}-{label}.json")
        row = outcome(raw, controls[uid])
        if label == "base" and any(raw["tests"][t] != "failure" for t in controls[uid]["target"]):
            raise ValueError("Base did not reproduce the original failure")
        if row["original_required_total"] - row["original_required_passed"] != int(label == "base"):
            raise ValueError("Original result did not reproduce")
        if label == "reference" and row["supplemental"] != "pass":
            raise ValueError("Reference failed supplemental test")
        results.setdefault(uid, {})[label] = row
    (folder / "summary.json").write_text(json.dumps(results, indent=2)+"\n")
    print(results)


def fingerprints(checks):
    return {f"{uid}-{label}": hashlib.sha256(json.dumps(args, sort_keys=True).encode()).hexdigest()
            for (uid, label), args in checks.items()}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("--launch", action="store_true", help="Run seven paid Modal CPU checks")
    args = cli.parse_args()
    main(args.folder, args.launch)
