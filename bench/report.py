"""Join blinded selections to independent regression outcomes and publish aggregates."""
import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path
from statistics import mean

ARMS = ("single", "multi")
METHODS = ("frozen", "supervised", "reward_model", "human", "ai", "combined")


def assess(rows, outcome, ranking, valid):
    # An infrastructure failure must never become a failed patch or an easy negative.
    states = {r["id"]:outcome[r["id"]]["status"] for r in rows}
    if not set(states.values()) <= {"passed","invalid","failed","excluded"}:
        raise ValueError("Unrecognized evaluation")
    usable = valid and "excluded" not in states.values()
    distinct = {}
    for r in sorted(rows, key=lambda r:r["id"]):
        if not r["patch"]:
            if states[r["id"]] == "passed":
                raise ValueError("Empty passing candidate")
            continue
        rep = distinct.setdefault(r["patch"],r["id"])
        if states[rep] != states[r["id"]]:
            raise ValueError("Inconsistent duplicate outcomes")
    winners = {k for k,s in states.items() if s=="passed"}
    count = len(distinct)
    n = len(set(distinct.values()) & winners)
    row = dict(usable=int(usable),distinct=count,distinct_pass=n if usable else None)
    for arm in ARMS:
        group = [r for r in rows if r["workflow"]==arm]
        if sorted(r["seed"] for r in group)!=[11,23,37]:
            raise ValueError("Expected three samples per arm")
        row[arm+"_valid"] = sum(bool(r["patch"]) for r in group)
        row[arm+"_pass"] = sum(r["id"] in winners for r in group) if usable else None
        for k in ("input_tokens","output_tokens"):
            row[arm+"_"+k] = sum(r[k] for r in group)
    ranked = bool(ranking["frozen"])
    row.update(ranked=int(ranked and count>=2), eligible=int(usable and ranked and count>=2 and n>0),
               mixed=int(usable and ranked and 0<n<count))
    row["uniform"] = n/count if usable and count else None
    for method in METHODS:
        ids = ranking[method]
        if not set(ids)<=set(distinct.values()) or len(ids)!=((1 if method=="frozen" else 5) if ranked else 0):
            raise ValueError("Unmatched selections")
        row[method] = mean(i in winners for i in ids) if usable and ranked else None
    return row


def aggregate(rows):
    usable = [r for r in rows if r["usable"]]
    result = dict(issues=len(rows), usable=len(usable), distinct=sum(r["distinct"] for r in rows),
                  solvable=sum(r["distinct_pass"]>0 for r in usable))
    for arm in ARMS:
        result[arm] = dict(attempts=3*len(rows),evaluated_denominator=3*len(usable),
                           valid=sum(r[arm+"_valid"] for r in rows),
                           passed=sum(r[arm+"_pass"] for r in usable),
                           solved=sum(r[arm+"_pass"]>0 for r in usable),
                           input_tokens=sum(r[arm+"_input_tokens"] for r in rows),
                           output_tokens=sum(r[arm+"_output_tokens"] for r in rows))
    for key in ("eligible","mixed"):
        subset = [r for r in rows if r[key]]
        result[key] = dict(n=len(subset), **{k:mean(r[k] for r in subset) if subset else None
                                            for k in ("uniform",)+METHODS})
    return result


def report(root, out):
    def read(name):
        return json.loads((root/(name+".json")).read_text())
    rows, controls = [], read("controls")
    ranks, outcomes, candidates = read("rankings"), read("outcomes"), read("candidates")
    gen = read("generations")
    snapshots = read("snapshots")
    tasks = read("tasks")
    if len(tasks)!=17 or len(candidates)!=102 or len({r["id"] for r in candidates})!=102:
        raise ValueError("Incomplete study")
    for task in tasks:
        uid = task["instance_id"]
        control = controls[uid]
        if snapshots[uid]!=control["archive_sha256"]:
            raise ValueError("Snapshot mismatch")
        group = [r for r in candidates if r["instance_id"]==uid]
        row = assess(group,outcomes,ranks[uid],control["status"]=="valid")
        rows.append(dict(issue=uid,commit=task["base_commit"],sha256=snapshots[uid],
                         control=control["status"],target=len(control["target"]),
                         preserved=len(control["preserved"]), **row))
    summary = aggregate(rows)
    summary.update(model=gen["model"],revision=gen["revision"],stage_seconds=gen["stage_seconds"],
                   edits={a:dict(Counter(r["validation"] for r in candidates if r["workflow"]==a)) for a in ARMS})
    summary["inputs"] = {p.name:hashlib.sha256(p.read_bytes()).hexdigest()
                         for p in sorted(root.glob("*.json"))}
    out.mkdir(exist_ok=False,parents=True)
    with (out/"issues.csv").open("w",newline="") as stream:
        writer = csv.DictWriter(stream,fieldnames=list(rows[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    (out/"summary.json").write_text(json.dumps(summary,indent=2)+"\n")
    print({k:v for k,v in summary.items() if k!="inputs"})


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("root",type=Path)
    cli.add_argument("out",type=Path)
    args = cli.parse_args()
    report(args.root,args.out)
