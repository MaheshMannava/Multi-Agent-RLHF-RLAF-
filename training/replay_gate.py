"""Counterfactual replay of the duplication rule on saved frozen samples."""
import argparse
import json
from pathlib import Path

from training.multiseed import gate, policy
from training.signal import decode
from training.signal_report import metrics


def replay(root):
    cases, _, sources = policy.prepare()
    batches, _ = policy.split(cases)
    rows = json.loads((root/"rows.json").read_text())
    plan = json.loads((root/"manifest.json").read_text())
    expected = [(u,s) for b in batches for u in b for s in plan["seeds"]]
    if [(r["uid"],r["seed"]) for r in rows] != expected:
        raise ValueError("Unexpected cohort")
    new, flagged = [], []
    for r in rows:
        source = sources[r["uid"]]
        patch, status = decode(r,source)
        if (patch,status) != (r["patch"],r["validation"]):
            raise ValueError("Old decode changed")
        candidate,reason = gate(dict(r,complete=r["finish"]=="stop"),source)
        if reason == "repeated":
            flagged.append(r)
            new.append(dict(r,patch="",result={"status":"invalid"}))
        elif (candidate,reason) != (patch,status):
            raise ValueError("Unexpected change outside structural gate")
        else:
            new.append(r)
    return dict(original=metrics(rows),screened=metrics(new),flagged=metrics(flagged))


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("root",type=Path)
    print(json.dumps(replay(cli.parse_args().root),indent=2))
