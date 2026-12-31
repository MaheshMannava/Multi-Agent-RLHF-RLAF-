"""Aggregate the frozen pilot without exposing completions or pair decisions."""
import argparse
import json
from collections import Counter
from pathlib import Path


def metrics(rows):
    outcomes = {}
    for r in rows:
        patch = r["patch"]
        status = r["result"]["status"]
        if not patch and status == "invalid":
            continue
        key = (r["uid"], patch)
        if (not patch or status not in {"passed", "failed"} or
                outcomes.setdefault(key, status) != status):
            raise ValueError("Missing, excluded or inconsistent patch outcome")
    counts = Counter(u for u, _ in outcomes)
    passed = Counter(u for (u, _), state in outcomes.items() if state == "passed")
    return dict(attempts=len(rows), valid=sum(bool(r["patch"]) for r in rows),
                distinct=len(outcomes), passed=sum(r["result"]["status"] == "passed" for r in rows),
                distinct_passes=sum(passed.values()), solved=len(passed),
                pairs=sum(n*(n-1)//2 for n in counts.values()),
                mixed_pairs=sum(passed[u]*(n-passed[u]) for u,n in counts.items()),
                mixed_issues=sum(0 < passed[u] < n for u,n in counts.items()))


def summarize(root):
    def read(name):
        return json.loads((root/(name+".json")).read_text())
    data, manifest, rows = read("generations"), read("manifest"), read("rows")
    expected = [(u,s) for u in manifest["snapshots"] for s in manifest["seeds"]]
    if [(r["uid"], r["seed"]) for r in rows] != expected or any(
            any(r[k] != v for k,v in orig.items()) or not 0 <= r["output_tokens"] <= manifest["budget"]
            for orig,r in zip(data["rows"], rows, strict=True)):
        raise ValueError("Incomplete or inconsistent generation records")
    checks = {r["check"] for r in rows if r["patch"]}
    seconds = sum(read("checks/"+key)["seconds"] for key in checks)
    return dict(model=data["model"], revision=data["revision"], seeds=manifest["seeds"],
                budget=manifest["budget"], generation_seconds=data["seconds"],
                summed_check_seconds=round(seconds,3),
                input_tokens=sum(r["input_tokens"] for r in rows),
                output_tokens=sum(r["output_tokens"] for r in rows),
                validation=dict(Counter(r["validation"] for r in rows)),
                overall=metrics(rows),
                issues={u: metrics([r for r in rows if r["uid"] == u]) for u in manifest["snapshots"]})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    print(json.dumps(summarize(parser.parse_args().root), indent=2, allow_nan=False))
