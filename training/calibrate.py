"""Offline, issue-held-out confidence calibration against explicit patch reviews."""
import argparse
from collections import Counter, defaultdict
import gzip
import json
import math
from pathlib import Path
from statistics import mean

from training import patch_review
from training.signal import digest, policy


def align(items, cases, records):
    """The form shuffles A/B independently of the frozen judge cache."""
    predictions, used = {}, set()
    for item in items:
        issue = cases[item["uid"]]["issue"]
        a, b = item["A"], item["B"]
        keys = [(digest(json.dumps([issue, x, y])), sign)
                for x, y, sign in ((a, b, 1), (b, a, -1))]
        matches = [(k, sign) for k, sign in keys if k in records]
        if len(matches) != 1 or matches[0][0] in used:
            raise ValueError("Missing, ambiguous or reused judge record")
        key, orientation = matches[0]
        used.add(key)
        x, y = records[key]["judge0"], records[key]["judge1"]
        if not all(math.isfinite(v) for v in (x, y, x-y)):
            raise ValueError("Nonfinite judge score")
        # sigmoid(orientation * (x-y)/2) in the displayed order.
        predictions[item["id"]] = 0.5 + 0.5 * math.tanh(orientation * (x-y) / 4)
    if used != set(records):
        raise ValueError("Unexpected extra judge records")
    return predictions


def checked_reviews(items, files):
    """Reconstruct validated submissions and compare every stored field."""
    reviews = []
    for path in files:
        records = json.loads(path.read_text())
        if not isinstance(records, list) or not records:
            raise ValueError("Empty or malformed human review")
        data = dict(packet=records[0]["packet"], reviewer=path.stem[len("human-"):],
                    responses=[{k:r[k] for k in ("id", "choice", "reason")} for r in records])
        if patch_review.validate(items, data) != records:
            raise ValueError("Review metadata or patch content changed")
        reviews.extend(records)
    return reviews


def fit(groups):
    # Brier-optimal shrinkage toward an uninformative probability of 0.5.
    numerator = sum(mean((p-.5)*(y-.5) for p,y in group) for group in groups)
    denominator = sum(mean((p-.5)**2 for p,y in group) for group in groups)
    return min(1., max(0., numerator / denominator)) if denominator else 0.


def evaluate(items, predictions, reviews):
    votes = defaultdict(list)
    counts = Counter(r["choice"] for r in reviews)
    for r in reviews:
        if r["choice"] in ("A", "B"):
            votes[r["id"]].append(int(r["choice"] == "A"))
    groups = defaultdict(list)
    for item in items:
        k = item["id"]
        if k in votes:
            groups[item["uid"]].append((predictions[k], mean(votes[k])))
    report = dict(pairs=len(items), issues=len({i["uid"] for i in items}),
                  reviewers=len({r["reviewer"] for r in reviews}),
                  unreviewed_pairs=len(items)-len({r["id"] for r in reviews}),
                  strict_ratings=counts["A"]+counts["B"], ties=counts["tie"],
                  abstentions=counts["abstain"], strict_pairs=len(votes),
                  strict_issues=len(groups))
    if len(groups) < 2:
        return dict(report, status="awaiting_strict_ratings_across_issues")

    def brier(group, factor):
        # Average loss against individual binary votes, including split decisions.
        def loss(p, y):
            q = .5 + factor*(p-.5)
            return y*(1-q)**2 + (1-y)*q**2
        return mean(loss(p,y) for p,y in group)

    held_out = []
    for uid, group in groups.items():
        factor = fit([g for key,g in groups.items() if key != uid])
        held_out.append(brier(group, factor))
    agreement = mean(mean(y if p > .5 else 1-y if p < .5 else .5 for p,y in g)
                     for g in groups.values())
    return dict(report, status="leave_one_issue_out", raw_agreement=agreement,
                raw_brier=mean(brier(g,1.) for g in groups.values()),
                calibrated_brier=mean(held_out), full_data_factor=fit(groups.values()))


def run(root):
    if Path("runs").resolve() not in root.resolve().parents:
        raise ValueError("Use an ignored run directory")
    tasks = json.loads((policy.ROOT/"tasks.json").read_text())
    items = patch_review.pairs(tasks, json.loads((root/"rows.json").read_text()))
    if not items:
        raise ValueError("No comparisons to calibrate")
    cases, _, _ = policy.prepare()
    with gzip.open(root/"judge-features.json.gz", "rt") as stream:
        cache = json.load(stream)
    predictions = align(items, cases, cache["records"])
    reviews = checked_reviews(items, sorted(root.glob("human-*.json")))
    return evaluate(items, predictions, reviews)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    print(json.dumps(run(args.root), indent=2, allow_nan=False))
