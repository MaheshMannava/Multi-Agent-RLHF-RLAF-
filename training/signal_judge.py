"""Replay both frozen preference signals on distinct training diffs, blinded to tests."""
import argparse
import json
import gzip
import math
from pathlib import Path

import numpy as np

from training.signal import digest, policy


def score(votes, rows):
    stats = {}
    for name, idx in (("human_proxy", 2), ("ai", 3)):
        correct = reversed_count = ties = 0
        for vote in votes:
            i, j = vote[:2]
            a, b = [rows[k]["result"]["status"] for k in (i,j)]
            if {a,b} != {"passed","failed"}:
                continue
            margin = vote[idx] * (1 if a == "passed" else -1)
            if not math.isfinite(margin):
                raise ValueError("Nonfinite preference")
            correct += margin > 0
            reversed_count += margin < 0
            ties += margin == 0
        stats[name] = dict(prefer_pass=correct, prefer_failure=reversed_count, ties=ties)
    return stats


def run(root, launch):
    if Path("runs").resolve() not in root.resolve().parents:
        raise ValueError("Use a private run directory")
    cases, _, _ = policy.prepare()
    batches, _ = policy.split(cases)
    allowed = {u for batch in batches for u in batch}
    pool = {}
    for r in json.loads((root/"rows.json").read_text()):
        if r["uid"] not in allowed:
            raise ValueError("Unexpected issue")
        if r["patch"]:
            pool.setdefault((r["uid"],r["patch"]),r)
    rows = list(pool.values())
    jobs = policy.comparisons(rows,cases)
    payload = [dict(id=digest(json.dumps([issue,a,b])), context=issue, options=[a,b])
               for _,_,issue,a,b in jobs]
    cache = root/"judge-features.json.gz"
    if not cache.exists():
        if not launch:
            raise ValueError("Use --launch to start paid scoring")
        from training.modal_features import app, extract
        with app.run():
            result = extract.remote(gzip.compress(json.dumps(payload).encode()))
        with cache.open("xb") as f:
            f.write(result)
    data = json.loads(gzip.decompress(cache.read_bytes()))
    records = data["records"]
    if set(records) != {r["id"] for r in payload}:
        raise ValueError("Unexpected feature cache")
    with np.load("runs/expanded01/logistic.npz") as archive:
        heads = archive["reward_model"]
    if heads.shape != (5,1536) or not np.isfinite(heads).all():
        raise ValueError("Bad preference weights")
    votes = []
    consistent = mixed_consistent = raw_ties = 0
    for job,item in zip(jobs,payload,strict=True):
        rec = records[item["id"]]
        diff = np.subtract(rec["hidden0"],rec["hidden1"])
        human = float(heads.mean(0) @ diff) / max(float(np.linalg.norm(diff)),1e-8)
        ai = (rec["judge0"]-rec["judge1"])/2
        product = rec["judge0"] * rec["judge1"]
        consistent += int(product < 0)
        raw_ties += int(product == 0)
        if rows[job[0]]["result"]["status"] != rows[job[1]]["result"]["status"]:
            mixed_consistent += int(product < 0)
        votes.append((*job[:2],human,ai))
    mixed = {rows[i]["uid"] for i,j,_,_ in votes
             if rows[i]["result"]["status"] != rows[j]["result"]["status"]}
    issues = {u:score([v for v in votes if rows[v[0]]["uid"] == u],rows) for u in sorted(mixed)}
    return dict(pairs=len(jobs), **score(votes,rows), mixed_issues=issues,
                ai_order_consistent=consistent, ai_order_ties=raw_ties,
                ai_mixed_order_consistent=mixed_consistent, metadata=data["metadata"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("--launch", action="store_true")
    args = cli.parse_args()
    print(json.dumps(run(args.root,args.launch),indent=2))
