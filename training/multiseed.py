"""Parallel on-policy runs with structural screens and execution rewards."""
import argparse
import json
import textwrap
from pathlib import Path
from statistics import mean
from training import repair_policy as policy
from training.signal import digest
from training.signal_screen import repeats
from bench.edge_checks import MARSH, supplement

SEEDS = (19,43,71)
N = 8


def prompt(case):
    return case["prompt"] + (
        "\nOnly the marked block will be removed. Everything after </EDIT> already exists and will remain. "
        "Provide the complete minimal replacement as a single Python code block. "
        "Do not copy neighboring lines, redefine existing methods, or repeat exception handlers. "
        "Keep assignments needed by later code. Preserve relative indentation. Close the fence immediately.")


def gate(row, source):
    if not row["complete"]:
        return "", "incomplete"
    patch, status = policy.replacement(row["text"], source)
    if not patch:
        return patch, status
    _, a, b, lines = source
    indent = lines[a-1][:len(lines[a-1])-len(lines[a-1].lstrip())]
    content = textwrap.indent(textwrap.dedent(row["text"].strip("\r\n")),indent)
    after = lines[:a-1]+[x+"\n" for x in content.splitlines()]+lines[b:]
    if repeats("".join(after)) - repeats("".join(lines)):
        return "", "repeated"
    return patch, status


def reward(result):
    if result["status"] == "invalid":
        return -1.
    if result["status"] == "passed":
        return 1.
    if result["status"] != "failed":
        raise ValueError("Unusable evaluation")
    return -.5 if result["regressions"] or result["code"] != 1 else 0.


def write(path, data):
    with path.open("x") as f:
        json.dump(data,f,allow_nan=False)


def score(root, rows, tests, runner):
    from bench.evaluate import classify
    jobs = {}
    cache = root/"checks"
    for row in rows:
        uid, patch = row["uid"],row["patch"]
        if not patch:
            row["result"] = dict(status="invalid")
            continue
        sha, spec, control = tests[uid]
        if uid == MARSH:
            spec = supplement(dict(instance_id=uid,**spec))
        key = digest(json.dumps([uid,sha,spec,patch],sort_keys=True))
        row["check"] = key
        if not (cache/key).exists():
            jobs[key] = (uid,sha,spec,patch,"candidate")
    print(len(jobs),"isolated jobs",flush=True)
    if jobs:
        for key,raw in zip(jobs,runner(list(jobs.values())),strict=True):
            if raw.get("status") != "evaluated" or raw.get("code") not in (0,1,2):
                raise RuntimeError((key,raw.get("reason"),raw.get("detail")))
            write(cache/key,raw)
    for row in rows:
        if row["patch"]:
            uid = row["uid"]
            raw = json.loads((cache/row["check"]).read_text())
            control = tests[uid][2]
            if uid == MARSH:
                control = dict(control,preserved=control["preserved"]+["test_extra::test_bound_field_value"])
            row["result"] = classify(control,raw)
        row["reward"] = reward(row["result"])


def generate(workers, step, ids, cases, sources, evaluation=False):
    keys = [u for u in ids for _ in range(N)]
    prompts = [prompt(cases[u]) for u in keys]
    calls = {s:w.sample.spawn(step,prompts,901 if evaluation else s*100+step,s==0)
             for s,w in workers.items()}
    groups = {}
    for s,call in calls.items():
        rows = call.get()
        for i,(r,u) in enumerate(zip(rows,keys,strict=True)):
            patch, validation = gate(r,sources[u])
            r.update(uid=u,sample=i%N,patch=patch,validation=validation)
        groups[s] = rows
    return groups


def round_trip(root, workers, step, ids, data, runner):
    cases, tests, sources = data
    print("Batch",step,ids,flush=True)
    groups = generate(workers,step,ids,cases,sources)
    write(root/f"batch-{step}.json",groups)
    score(root,[r for rows in groups.values() for r in rows],tests,runner)
    calls = {}
    for seed,rows in groups.items():
        avg = mean(r["reward"] for r in rows)
        batch = [(r["prompt_ids"],r["tokens"],r["reward"]-avg) for r in rows]
        calls[seed] = workers[seed].train.spawn(step,batch)
    for seed,call in calls.items():
        history, adapter = call.get()
        dest = root/f"{seed}-{step}"
        dest.with_suffix(".safetensors").write_bytes(adapter)
        rows = groups[seed]
        write(dest.with_suffix(".json"), dict(rows=rows,history=history))
        print(seed,sum(bool(r["patch"]) for r in rows),sum(r["reward"]==1 for r in rows),
              history[-1],flush=True)


def run(root):
    from bench import evaluate
    from training.multiseed_gpu import app, Policy
    if Path("runs").resolve() not in root.resolve().parents:
        raise ValueError("Private folder required")
    original = policy.prepare()
    batches, reserved = policy.split(original[0])
    root.mkdir(parents=True)
    (root/"checks").mkdir()
    write(root/"plan.json",dict(seeds=SEEDS,samples=N,train=batches,reserved=reserved,
          hashes={p:digest(Path(p).read_text()) for p in ("training/multiseed.py","training/multiseed_gpu.py",
          "training/repair_policy.py","bench/evaluate.py","bench/edge_checks.py","training/signal_screen.py")}))
    with app.run():
        workers = {s:Policy(seed=s) for s in SEEDS}
        with evaluate.app.run():
            for step,ids in enumerate(batches):
                round_trip(root,workers,step,ids,original,evaluate.isolated.starmap)
        from training.multiseed_extension import finish
        finish(root,workers,len(batches),set(original[0]))


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("root",type=Path)
    run(cli.parse_args().root)
