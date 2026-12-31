"""Compare final PPO adapters with the frozen coder on the same evaluation issues."""
import argparse
import json
from pathlib import Path
import numpy as np


def compare(summary):
    ids = summary["evaluation_ids"]
    seeds = summary["seeds"]
    if not seeds or not ids or len(set(ids)) != len(ids):
        raise ValueError("Missing or repeated evaluation issues")
    outcomes = {int(k):v for k,v in summary["evaluation"].items()}
    if set(outcomes) != {0,*seeds}:
        raise ValueError("Missing or extra policies")
    values = []
    for s in [0,*seeds]:
        rows = outcomes[s]["by_issue"]
        if set(rows) != set(ids) or any(r["attempts"] != summary["samples"] or
                     not 0 <= r["passed"] <= r["attempts"] for r in rows.values()):
            raise ValueError("Unmatched attempts")
        values.append([rows[u]["passed"] for u in ids])
    hits = np.asarray(values)
    draws = np.random.default_rng(582).integers(len(ids),size=(10000,len(ids)))
    result = {}
    for name, x in (("issue_coverage", (hits>0).astype(float)), ("attempt_rate", hits/summary["samples"])):
        delta = x[1:].mean(axis=0)-x[0]
        result[name] = dict(frozen=float(x[0].mean()), trained_seed_mean=float(x[1:].mean()),
                            change=float(delta.mean()), change_by_seed=(x[1:]-x[0]).mean(axis=1).tolist(),
                            issue_bootstrap_95=np.quantile(delta[draws].mean(axis=1),[.025,.975]).tolist(),
                            nonzero_issue_differences=int(np.count_nonzero(delta)))
    return result


if __name__ == "__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("summary",type=Path)
    print(json.dumps(compare(json.loads(cli.parse_args().summary.read_text())),indent=2))
