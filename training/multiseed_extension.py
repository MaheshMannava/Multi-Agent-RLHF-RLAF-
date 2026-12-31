"""Append verified non-Lite dev batches, then freeze every policy before scoring."""
from functools import partial
from pathlib import Path
import json
from training.multiseed import generate, round_trip, score, write
from training.signal import digest


def disjoint(original, extra, fresh):
    if not extra or not fresh or original.intersection(extra) or set(fresh).intersection(original.union(extra)):
        raise ValueError("Empty or overlapping cohorts")


def evaluate(root):
    from bench import fresh
    cases, tests, _ = fresh.prepare()
    plan = json.loads((root/"extension.json").read_text())
    if list(cases) != plan["evaluation"] or any(tests[u][0] != plan["snapshots"][u] for u in cases):
        raise ValueError("Evaluation changed")
    groups = json.loads((root/"predictions.json").read_text())
    score(root,[r for rows in groups.values() for r in rows],tests,fresh.score)
    write(root/"evaluation.json",groups)


def finish(root,workers,step,original):
    from bench import expand, fresh
    extra = expand.prepare()
    cases, tests, sources = fresh.prepare()
    disjoint(original,extra[0],cases)
    ids = sorted(extra[0])
    batches = [ids[i:i+3] for i in range(0,len(ids),3)]
    write(root/"extension.json",dict(train=batches,evaluation=list(cases),
          hashes={p:digest(Path(p).read_text()) for p in ("training/multiseed_extension.py","bench/fresh.py","bench/expand.py")},
          snapshots={u:test[0] for u,test in {**extra[1],**tests}.items()},
          prompts={u:digest(case["prompt"]) for u,case in {**extra[0],**cases}.items()}))
    for batch in batches:
        round_trip(root,workers,step,batch,extra,partial(fresh.score,root=expand.ROOT))
        step += 1
    predictions = {s:[] for s in [0,*workers]}
    for start in range(0,len(cases),3):
        chunk = list(cases)[start:start+3]
        # Evaluate the frozen backbone by disabling the first worker's adapter.
        base = generate({0:next(iter(workers.values()))},step,chunk,cases,sources,True)
        trained = generate(workers,step,chunk,cases,sources,True)
        for s,rows in {**base,**trained}.items():
            predictions[s].extend(rows)
        print("Frozen predictions",chunk,flush=True)
    write(root/"predictions.json",predictions)
    evaluate(root)
