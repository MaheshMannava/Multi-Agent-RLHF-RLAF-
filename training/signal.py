"""Training-only frozen rollout pilot with cached isolated candidate checks."""
import argparse
import hashlib
import json
from pathlib import Path

from training import repair_policy as policy

SEEDS = (101, 103, 107, 109, 113, 127, 131, 137)
BUDGET = 512


def digest(data):
    return hashlib.sha256(data.encode()).hexdigest()


def cached(path, compute):
    if not path.exists():
        data = compute()
        with path.open("x") as f:
            json.dump(data, f, allow_nan=False)
    return json.loads(path.read_text())


def decode(row, source):
    if row["finish"] != "stop":
        return "", "incomplete"
    return policy.replacement(row["text"], source)


def run(root):
    from bench import evaluate
    from training.signal_gpu import sample, app, REVIEWER, REVISIONS
    if not root.resolve().is_relative_to(Path("runs").resolve()) or root.resolve() == Path("runs").resolve():
        raise ValueError("Use a dedicated runs/ subdirectory")
    cases, tests, sources = policy.prepare()
    batches, _ = policy.split(cases)
    inputs = {u: cases[u]["prompt"] for batch in batches for u in batch}
    manifest = dict(seeds=list(SEEDS), budget=BUDGET, inputs=digest(json.dumps(inputs)),
                    snapshots={u: tests[u][0] for u in inputs},
                    hashes={p:digest(Path(p).read_text()) for p in (
                        "training/signal_gpu.py", "training/signal.py", "training/repair_policy.py",
                        "bench/evaluate.py", "bench/patches.py", "bench/generate.py",
                        "runs/repair01/controls.json", "runs/repair01/tasks.json")})
    root.mkdir(parents=True, exist_ok=True)
    if cached(root/"manifest.json", lambda: manifest) != manifest:
        raise ValueError("Experiment changed. Use a fresh directory.")

    def generate():
        with app.run():
            return sample.remote(inputs, SEEDS, BUDGET)

    data = cached(root/"generations.json", generate)
    rows = data["rows"]
    if (data["model"], data["revision"]) != (REVIEWER, REVISIONS[REVIEWER]):
        raise ValueError("Unexpected model")
    if [(r["uid"],r["seed"]) for r in rows] != [(u,s) for u in inputs for s in SEEDS]:
        raise ValueError("Incorrect training cohort")
    checks = root/"checks"
    checks.mkdir(exist_ok=True)
    jobs = {}
    for r in rows:
        u = r["uid"]
        patch, reason = decode(r, sources[u])
        r.update(patch=patch, validation=reason)
        if not patch:
            r["result"] = dict(status="invalid")
            continue
        sha, spec, _ = tests[u]
        key = digest(u+"\0"+patch)
        r["check"] = key
        if not (checks/(key+".json")).exists():
            jobs[key] = (u, sha, spec, patch, "candidate")
    print(len(jobs), "new distinct checks", flush=True)
    if jobs:
        with evaluate.app.run():
            for key, result in zip(jobs, evaluate.isolated.starmap(list(jobs.values())), strict=True):
                if result.get("status") != "evaluated" or result["code"] not in (0,1,2):
                    raise RuntimeError((key,result.get("reason"),result.get("detail")))
                cached(checks/(key+".json"), lambda: result)
                print("Scored",key[:8],flush=True)
    for r in rows:
        if r["patch"]:
            result = json.loads((checks/(r["check"]+".json")).read_text())
            r["result"] = evaluate.classify(tests[r["uid"]][2], result)
    if cached(root/"rows.json", lambda: rows) != rows:
        raise ValueError("Saved rows disagree with replay")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    run(parser.parse_args().root)
