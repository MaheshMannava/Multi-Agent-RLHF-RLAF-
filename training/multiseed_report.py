"""Verify saved multiseed records and produce aggregate-only results offline."""
import argparse
import hashlib
import json
import math
from pathlib import Path
from statistics import mean

from training.multiseed import N, SEEDS, gate, policy, score
from training.multiseed_extension import disjoint
from training.repair_report import verify_adapter, require
from training.signal import digest
from training.signal_report import metrics


def stats(rows):
    from collections import Counter
    return dict(**metrics(rows),validation=dict(Counter(r["validation"] for r in rows)),
                input_tokens=sum(len(r["prompt_ids"]) for r in rows),
                output_tokens=sum(len(r["tokens"]) for r in rows))


def audit_rows(root,rows,ids,data):
    keys = [(u,i) for u in ids for i in range(N)]
    require([(r["uid"],r["sample"]) for r in rows] == keys,"Cohort changed")
    copies = []
    for row in rows:
        require(0 < len(row["tokens"]) <= 256 and row["prompt_ids"],"Invalid tokens")
        patch, status = gate(row,data[2][row["uid"]])
        require((patch,status)==(row["patch"],row["validation"]),"Decoder mismatch")
        copies.append(dict(uid=row["uid"],patch=patch))
    def offline(jobs):
        raise ValueError("Missing CPU record")
    score(root,copies,data[1],offline)
    for r,copy in zip(rows,copies,strict=True):
        require(all(r[k]==v for k,v in copy.items()),"Test outcome or reward changed")


def audit(root):
    from safetensors.numpy import load_file
    from bench import fresh, expand
    def read(name):
        return json.loads((root/(name+".json")).read_text())
    plan, ext = read("plan"),read("extension")
    for p,sha in {**plan["hashes"],**ext["hashes"]}.items():
        require(digest(Path(p).read_text())==sha,"Pipeline changed "+p)
    initial,extra,held = policy.prepare(),expand.prepare(),fresh.prepare()
    disjoint(set(initial[0]),extra[0],held[0])
    require(policy.split(initial[0])==(plan["train"],plan["reserved"]),"Changed split")
    require(sum(ext["train"],[])==sorted(extra[0]) and ext["evaluation"]==list(held[0]),"Changed cohort")
    for data in (extra,held):
        for u,c in data[0].items():
            require(ext["snapshots"][u]==data[1][u][0] and ext["prompts"][u]==digest(c["prompt"]),"Input changed")
    batches = plan["train"] + ext["train"]
    hashes,training,pooled = set(),{},[]
    for seed in SEEDS:
        rows, steps, curves = [],[],[]
        for step, ids in enumerate(batches):
            entry = read(f"{seed}-{step}")
            group,history = entry["rows"],entry["history"]
            audit_rows(root,group,ids,initial if step < len(plan["train"]) else extra)
            require(len(history)==policy.UPDATES and history[0]["clip_fraction"]==0 and
                    abs(history[0]["policy_loss"])<1e-5,"Invalid first PPO update")
            for h in history:
                require(all(map(math.isfinite,h.values())) and h["kl"]>=-1e-5 and
                        0<=h["clip_fraction"]<=1,"Invalid optimizer diagnostics")
            curves.append(dict(batch=step+1,mean_reward=mean(r["reward"] for r in group),**stats(group)))
            rows.extend(group)
            steps.extend(history)
        path = root/f"{seed}-{len(batches)-1}.safetensors"
        hashes.add(hashlib.sha256(path.read_bytes()).digest())
        delta = verify_adapter(load_file(str(path)),1089536)
        pooled.extend(rows)
        training[seed] = dict(**stats(rows),steps=len(steps),adapter_delta_norm=delta,
            mean_reward=mean(r["reward"] for r in rows),max_kl=max(h["kl"] for h in steps),
            history=steps,batches=curves)
    require(len(hashes)==len(SEEDS),"Repeated adapter")
    predictions, outcomes = read("predictions"),read("evaluation")
    evaluation = {}
    base = outcomes["0"]
    for seed in (0,*SEEDS):
        rows = outcomes[str(seed)]
        audit_rows(root,rows,ext["evaluation"],held)
        for raw,r,b in zip(predictions[str(seed)],rows,base,strict=True):
            require(all(r[k]==v for k,v in raw.items()) and r["prompt_ids"]==b["prompt_ids"],
                    "Unmatched evaluation")
        evaluation[seed] = dict(**stats(rows),changed=sum(r["tokens"]!=b["tokens"] for r,b in zip(rows,base)),
            by_issue={u:metrics([r for r in rows if r["uid"]==u]) for u in held[0]})
    counts = [json.loads(f.read_text())["seconds"] for f in (root/"checks").iterdir()]
    return dict(cpu_checks=len(counts), summed_test_seconds=round(sum(counts),3),train=batches, evaluation_ids=ext["evaluation"],seeds=SEEDS,samples=N,
                training=training,pooled_training=stats(pooled),evaluation=evaluation)


if __name__ == "__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("root",type=Path)
    args=cli.parse_args()
    summary=audit(args.root)
    with (args.root/"summary.json").open("w") as f:
        json.dump(summary,f,indent=2,allow_nan=False)
        f.write("\n")
