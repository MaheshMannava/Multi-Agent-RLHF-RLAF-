"""Audit the private pilot records before writing aggregate-only research artifacts."""
import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path
from statistics import mean

import numpy as np

from training import repair_policy as policy


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def metrics(rows):
    attempts = len(rows)
    passing = [r for r in rows if r["result"]["status"] == "passed"]
    return dict(attempts=attempts, valid=sum(bool(r["patch"]) for r in rows),
                passed=len(passing), solved=len({r["uid"] for r in passing}),
                distinct=len({(r["uid"],r["patch"]) for r in rows if r["patch"]}),
                tokens=sum(len(r["tokens"]) for r in rows),
                validation=dict(Counter(r["validation"] for r in rows)))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def coverage(log):
    compared, comparable_issues, mixed = 0, set(), 0
    for batch in log:
        rows = batch["rows"]
        participants = set()
        for i,j,_,_ in batch["votes"]:
            participants.update([i,j])
            comparable_issues.add(rows[i]["uid"])
            mixed += (rows[i]["result"]["status"]=="passed") != (rows[j]["result"]["status"]=="passed")
        compared += len(participants)
    return dict(compared=compared, issues_with_comparisons=len(comparable_issues),
                pass_fail_pairs=mixed)


def within_valid_share(log, arm):
    """Within-valid fraction of total batch-centered squared advantage."""
    def centered_sum(rows):
        if not rows:
            return 0.
        x = [r["rewards"][arm] for r in rows]
        center = mean(x)
        return sum((v-center)**2 for v in x)

    total = sum(centered_sum(b["rows"]) for b in log)
    within = sum(centered_sum([r for r in b["rows"] if r["patch"]]) for b in log)
    return within/total if total else None


def verify_adapter(weights, trainable):
    """Check all Qwen 1.5B query/value projections and their effective LoRA deltas."""
    require(len(weights)==112 and sum(x.size for x in weights.values())==trainable,
            "Incomplete adapter")
    squared_norm = 0.
    for layer in range(28):
        for proj, width in (("q_proj",1536),("v_proj",256)):
            prefix = f"base_model.model.model.layers.{layer}.self_attn.{proj}.lora_"
            a, b = (weights[prefix+suffix+".weight"].astype(np.float64) for suffix in "AB")
            require(a.shape==(8,1536) and b.shape==(width,8), "Unexpected adapter shape")
            # ||(alpha / rank) B A||_F^2 via small Gram matrices.
            delta = 4 * np.trace((b.T @ b) @ (a @ a.T))
            require(np.isfinite(delta) and delta>0,"Unchanged or nonfinite adapter projection")
            squared_norm += delta
    return float(np.sqrt(squared_norm))


def audit(root):
    from safetensors.numpy import load_file
    from bench.evaluate import classify, validate

    def read(name):
        return json.loads((root/(name+".json")).read_text())
    m = read("manifest")
    done = read("finished")
    for p,sha in m["hashes"].items():
        require(digest(Path(p)) == sha, "Input changed: "+p)
    cases, tests, sources = policy.prepare()
    train, val = policy.split(cases)
    require((train,val)==(m["train"],m["validation"]), "Split changed")
    require(m["arms"] == ["frozen",*policy.ARMS], "Missing condition")
    require(set(read("notes"))==set(val), "Unmatched team context")
    for task in json.loads((policy.ROOT/"tasks.json").read_text()):
        uid = task["instance_id"]
        sha, _, control = tests[uid]
        raw = []
        for kind,patch in (("base",""),("reference",task["patch"])):
            path = policy.ROOT/("eval-"+control["version"])/(uid+"-"+kind+".json")
            record = json.loads(path.read_text())
            require(record["archive_sha256"]==sha==m["snapshots"][uid] and
                    record["patch_sha256"]==hashlib.sha256(patch.encode()).hexdigest(), "Bad control hash")
            raw.append(record)
        check = validate(task,*raw)
        require(all(control[k]==v for k,v in check.items()), "Control no longer valid")
    keys = set()

    def verify(rows, ids):
        require([(r["uid"],r["sample"]) for r in rows]==[(u,j) for u in ids
                for j in range(m["samples"])], "Missing or out-of-split attempt")
        for r in rows:
            u = r["uid"]
            require(0<len(r["tokens"])<=m["budget"],"Output budget")
            patch, reason = policy.replacement(r["text"],sources[u])
            require((patch,reason)==(r["patch"],r["validation"]), "Edit mismatch")
            if patch:
                key = hashlib.sha256((u+"\0"+patch).encode()).hexdigest()
                keys.add(key)
                require(key==r["check"], "Wrong test record")
                result = classify(tests[u][2], read("checks/"+key))
                require(result["status"] in ("passed","failed"), "Unusable evaluation")
            else:
                result = dict(status="invalid",reason=reason)
            require(result==r["result"], "Outcome mismatch")

    summary, curves, issues = {}, [], []
    adapters = set()
    common_prompts, baseline_rows = {}, {}
    pooled = {"training":[], "evaluation":[]}
    for arm in m["arms"]:
        run = read(arm)
        log = run["training"]
        info = run["meta"].copy()
        if arm == "frozen":
            require(not log,"Frozen model updated")
            baseline = info
        else:
            path = root/(arm+".safetensors")
            require(digest(path)==info.pop("adapter_sha256"),"Adapter hash mismatch")
            require(info==baseline and len(log)==len(train),"Unmatched training")
            update_norm = verify_adapter(load_file(str(path)),info["trainable"])
            adapters.add(digest(path))
        summary[arm] = {}
        for idx,batch in enumerate(log):
            rows, votes = batch["rows"], batch["votes"]
            verify(rows,train[idx])
            pairs = policy.comparisons(rows,cases)
            require([(x[0],x[1]) for x in votes]==[(x[0],x[1]) for x in pairs],"Wrong preferences")
            stored = [r["rewards"] for r in rows]
            policy.feedback(rows,votes)
            require(stored==[r["rewards"] for r in rows],"Reward mismatch")
            scores = [r["rewards"][arm] for r in rows]
            require(len(batch["history"])==m["updates"],"Missing optimizer step")
            for j,h in enumerate(batch["history"]):
                require(np.isfinite(list(h.values())).all() and h["kl"]>=-1e-5 and
                        0<=h["clip_fraction"]<=1,"Bad PPO diagnostics")
                if j==0:
                    require(h["clip_fraction"]==0 and abs(h["policy_loss"])<1e-5,"Stale policy")
                curves.append(dict(arm=arm,batch=idx+1,step=idx*m["updates"]+j+1,
                                   reward=mean(scores),pairs=len(votes),**h))
        if log:
            rows = [r for b in log for r in b["rows"]]
            pooled["training"].extend(rows)
            summary[arm]["training"] = dict(**metrics(rows),**coverage(log),adapter_delta_norm=update_norm,
                                             within_valid_share=within_valid_share(log,arm),
                                             pairs=sum(len(b["votes"]) for b in log),
                                             mean_reward=mean(r["rewards"][arm] for r in rows))
        for mode in ("coder","team"):
            rows = run["evaluation"][mode]
            verify(rows,val)
            prompts = [r["prompt_ids"] for r in rows]
            require(common_prompts.setdefault(mode,prompts)==prompts,"Unequal evaluation prompts")
            require(all(("review" in r)==(mode=="team") for r in rows),"Reviewer missing")
            pooled["evaluation"].extend(rows)
            base = baseline_rows.setdefault(mode,rows)
            summary[arm][mode] = dict(**metrics(rows),
                changed_responses=sum(a["tokens"]!=b["tokens"] for a,b in zip(base,rows,strict=True)),
                new_passing_diffs=len({r["check"] for r in rows if r["result"]["status"]=="passed"} -
                                      {r["check"] for r in base if r["result"]["status"]=="passed"}))
            for uid in val:
                group = [r for r in rows if r["uid"]==uid]
                stat = metrics(group)
                issues.append(dict(arm=arm,workflow=mode,issue=uid,attempts=len(group),
                                   valid=stat["valid"],passed=stat["passed"]))
    require(len(adapters)==4, "Duplicate adapters")
    require(len(keys)==done["unique_checks"],"Unmatched cached checks")
    settings = {k:v for k,v in m.items() if k not in ("hashes","snapshots")}
    totals = {k:dict(**metrics(rows),distinct_passes=len({r["check"] for r in rows
              if r["result"]["status"]=="passed"})) for k,rows in pooled.items()}
    return dict(settings=settings,model=baseline,unique_checks=len(keys),pooled=totals,
                results=summary), curves, issues


def export(root, out):
    summary, curves, issues = audit(root)
    out.mkdir(exist_ok=False,parents=True)
    (out/"summary.json").write_text(json.dumps(summary,indent=2,allow_nan=False)+"\n")
    for name,rows in (("training",curves),("validation",issues)):
        with (out/(name+".csv")).open("w",newline="") as f:
            writer = csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    print(summary["unique_checks"],"unique checks verified")
    for k,v in summary["results"].items():
        print(k,[(mode,r["valid"],r["passed"],r["solved"]) for mode,r in v.items()])


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("root",type=Path)
    parser.add_argument("out",type=Path)
    args=parser.parse_args()
    export(args.root,args.out)
