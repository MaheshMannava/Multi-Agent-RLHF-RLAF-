"""Run the repository PPO pilot. Uses paid Modal A100 and isolated CPU jobs."""
import argparse
import hashlib
import json
import time
from pathlib import Path
from statistics import mean

import modal
import numpy as np

from bench import evaluate
from training import repair_policy as policy
from training.repair_gpu import app, Coder


def write(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, allow_nan=False)+"\n")
    tmp.replace(path)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(root, prepare_only=False):
    if not root.resolve().is_relative_to(Path("runs").resolve()) or root.resolve() == Path("runs").resolve():
        raise ValueError("Use a dedicated ignored run folder")
    cases, tests, sources = policy.prepare()
    train, validation = policy.split(cases)
    weights = Path("runs/expanded01/logistic.npz")
    with np.load(weights) as z:
        heads = z["reward_model"]
    if heads.shape != (5,1536) or not np.isfinite(heads).all():
        raise ValueError("Invalid reward model")
    manifest = dict(train=train, validation=validation, arms=["frozen", *policy.ARMS],
                    seed=policy.SEED, samples=policy.SAMPLES, updates=policy.UPDATES,
                    lr=policy.LR, clip=policy.CLIP, beta=policy.BETA, budget=policy.BUDGET,
                    snapshots={uid:t[0] for uid,t in tests.items()},
                    hashes={str(p):digest(p) for p in [weights,policy.ROOT/"tasks.json",
                            policy.ROOT/"controls.json",Path(__file__).relative_to(Path.cwd()),
                            Path("bench/evaluate.py"),Path("training/repair_gpu.py"),
                            Path("training/repair_policy.py")]})
    print("Training batches",train,"Validation",validation,flush=True)
    if prepare_only:
        return
    root.mkdir(parents=True,exist_ok=True)
    path = root/"manifest.json"
    if path.exists() and json.loads(path.read_text()) != manifest:
        raise ValueError("Changed experiment. Choose a fresh directory.")
    write(path,manifest)
    cache = root/"checks"
    cache.mkdir(exist_ok=True)

    def score(rows):
        jobs = {}
        for r in rows:
            uid, patch = r["uid"], r["patch"]
            if not patch:
                r["result"] = dict(status="invalid",reason=r["validation"])
                continue
            sha, spec, _ = tests[uid]
            key = hashlib.sha256((uid+"\0"+patch).encode()).hexdigest()
            r["check"] = key
            if not (cache/(key+".json")).exists():
                jobs[key] = (uid,sha,spec,patch,"candidate")
        print(len(jobs),"new isolated checks",flush=True)
        if jobs:
            for key, raw in zip(jobs,evaluate.isolated.starmap(list(jobs.values())),strict=True):
                if raw["status"] != "evaluated" or raw["code"] not in (0,1,2):
                    raise RuntimeError((key,raw.get("reason"),raw.get("tail","")[-350:]))
                write(cache/(key+".json"),raw)
        for r in rows:
            if r["patch"]:
                raw = json.loads((cache/(r["check"]+".json")).read_text())
                r["result"] = evaluate.classify(tests[r["uid"]][2],raw)

    def sample(ids, state, seed, team=False):
        keys = [u for u in ids for _ in range(policy.SAMPLES)]
        prompts = [cases[u]["prompt"] for u in keys]
        if team:
            prompts = [p+"\nCoordinator: "+notes[u]["plan"]+"\nInvestigator: "+notes[u]["investigation"]
                       for u,p in zip(keys,prompts,strict=True)]
        rows = worker.generate.remote(state,prompts,seed,team)
        for i,(r,u) in enumerate(zip(rows,keys,strict=True)):
            patch, reason = policy.replacement(r["text"], sources[u])
            r.update(uid=u, patch=patch, validation=reason, sample=i%policy.SAMPLES)
        return rows

    start = time.monotonic()
    pending = [arm for arm in manifest["arms"] if not (root/(arm+".json")).exists()]
    with modal.enable_output(), evaluate.app.run():
        if pending:
            with app.run():
                worker = Coder()
                notes = None
                for arm in pending:
                    print("Starting",arm,flush=True)
                    meta = worker.reset.remote(arm,heads.tolist())
                    if notes is None:
                        note_file = root/"notes.json"
                        if not note_file.exists():
                            notes = dict(zip(validation,worker.notes.remote(
                                [cases[u]["prompt"] for u in validation]),strict=True))
                            write(note_file,notes)
                        notes = json.loads(note_file.read_text())
                    log = []
                    for step,ids in enumerate(train if arm!="frozen" else []):
                        state = (arm,step)
                        rows = sample(ids,state,700+step)
                        pairs = policy.comparisons(rows,cases)
                        votes = worker.judge.remote(pairs) if pairs else []
                        score(rows)
                        policy.feedback(rows,votes)
                        rewards = [r["rewards"][arm] for r in rows]
                        batch = [(r["prompt_ids"],r["tokens"],v-mean(rewards))
                                 for r,v in zip(rows,rewards,strict=True)]
                        history = worker.update.remote(state,batch)
                        log.append(dict(rows=rows,votes=votes,history=history))
                        write(root/(arm+"-progress.json"),log)
                        print(arm,step+1,round(mean(rewards),4),history[-1],flush=True)
                    state = (arm,len(log))
                    if log:
                        data = worker.checkpoint.remote(state)
                        (root/(arm+".safetensors")).write_bytes(data)
                        meta["adapter_sha256"] = hashlib.sha256(data).hexdigest()
                    evaluation = {k:sample(validation,state,901,k=="team") for k in ("coder","team")}
                    write(root/(arm+".json"),dict(meta=meta,training=log,evaluation=evaluation))
                    print("Saved",arm,round(time.monotonic()-start,1),flush=True)
        # All evaluation generations and adapters are frozen before any validation scoring.
        records = {k:json.loads((root/(k+".json")).read_text()) for k in manifest["arms"]}
        score([r for data in records.values() for rows in data["evaluation"].values() for r in rows])
        for k,data in records.items():
            write(root/(k+".json"),data)
        write(root/"finished.json",dict(seconds=time.monotonic()-start,
                                       unique_checks=len(list(cache.glob("*.json")))))
    print("Complete",root,flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("root",type=Path)
    cli.add_argument("--prepare-only",action="store_true")
    args=cli.parse_args()
    run(args.root,args.prepare_only)
