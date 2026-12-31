"""Post-hoc stress test for the pydicom 1413 training pass, excluded from rewards."""
import argparse
import json
from pathlib import Path

from bench.context import ROOT
from training.signal import digest

UID = "pydicom__pydicom-1413"
TEST = r'''from pydicom.dataelem import DataElement


def test_multivalue_code_string():
    element = DataElement(0x00080008, "CS", r"ORIGINAL\PRIMARY")
    assert element.VM == 2
    assert list(element.value) == ["ORIGINAL", "PRIMARY"]
'''


def jobs(root):
    task = next(t for t in json.loads((ROOT/"tasks.json").read_text()) if t["instance_id"] == UID)
    control = json.loads((ROOT/"controls.json").read_text())[UID]
    diff = ("diff --git a/test_extra.py b/test_extra.py\nnew file mode 100644\n"
            "--- /dev/null\n+++ b/test_extra.py\n"
            f"@@ -0,0 +1,{len(TEST.splitlines())} @@\n" + "".join("+"+s+"\n" for s in TEST.splitlines()))
    spec = dict(repo=task["repo"],test_patch=task["test_patch"].rstrip("\n")+"\n"+diff,
                FAIL_TO_PASS=task["FAIL_TO_PASS"]+["test_extra.py"])
    patch, = [r["patch"] for r in json.loads((root/"19-3.json").read_text())["rows"]
              if r["uid"]==UID and r["result"]["status"]=="passed"]
    return [(UID, control["archive_sha256"], spec, p, label)
            for label,p in [("base",""),("reference",task["patch"]),("candidate",patch)]]


def run(root,launch):
    if Path("runs").resolve() not in root.resolve().parents:
        raise ValueError("Use private run path")
    inputs = jobs(root)
    path = root/"multivalue.json"
    signature = digest(json.dumps(inputs,sort_keys=True))
    if launch:
        from bench.evaluate import app, isolated
        if path.exists():
            raise FileExistsError(path)
        with app.run():
            results = list(isolated.starmap(inputs))
        with path.open("x") as f:
            json.dump(dict(signature=signature,results=results),f)
    data = json.loads(path.read_text())
    if data["signature"] != signature:
        raise ValueError("Inputs changed")
    c = json.loads((ROOT/"controls.json").read_text())[UID]
    out = {}
    for job,result in zip(inputs,data["results"],strict=True):
        if result.get("status")!="evaluated" or result["code"] not in (0,1):
            raise ValueError("Unusable check")
        tests = result["tests"]
        extra = tests["test_extra::test_multivalue_code_string"]
        if extra not in ("pass","failure") or "error" in tests.values():
            raise ValueError("Missing or errored supplemental check")
        out[job[-1]] = dict(targets_passed=sum(tests.get(t)=="pass" for t in c["target"]),
                            lost=sum(tests.get(t)!="pass" for t in c["preserved"]), extra=extra)
    return out


if __name__ == "__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("root",type=Path)
    cli.add_argument("--launch",action="store_true")
    args=cli.parse_args()
    print(json.dumps(run(args.root,args.launch),indent=2))
