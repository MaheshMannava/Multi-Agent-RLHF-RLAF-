"""Matched supervised comparison, order audit, and patch transfer check."""
import argparse
import gzip
import json
from pathlib import Path

import numpy as np

from training.reviewer_ppo import (BATCH, EPOCHS, PASSES, LR, SEEDS, accuracy, load,
                                   paired_comparison, sigmoid)


def logistic(x, base, y, seed):
    """Pairwise logistic likelihood. Base may be zero or frozen review log odds."""
    rng = np.random.default_rng(seed)
    w = np.zeros(x.shape[1])
    m, v, steps = np.zeros_like(w), np.zeros_like(w), 0
    for _ in range(PASSES):
        order = rng.permutation(len(x))
        for start in range(0, len(x), BATCH):
            idx = order[start:start+BATCH]
            batch = x[idx]
            for _ in range(EPOCHS):
                p = sigmoid(base[idx] + batch @ w)
                g = batch.T @ ((1 + y[idx])/2 - p) / len(idx)
                steps += 1
                m = .9*m + .1*g
                v = .999*v + .001*g*g
                w += LR * m/(1-.9**steps)/(np.sqrt(v/(1-.999**steps))+1e-8)
    return w


def audit(scores, labels):
    first, second = np.array(scores).T
    return dict(n=len(labels), order_consistent=int(sum(first*second < 0)),
                raw_tie=int(sum(first*second == 0)), reversed_choice=int(sum(first*second > 0)),
                original=float(accuracy(first, labels).mean()),
                swapped=float(accuracy(-second, labels).mean()),
                balanced=float(accuracy(first-second, labels).mean()),
                balanced_ties=int(sum(first == second)))


def compare(root):
    x, base, human, ai, train, _, _, _, ids = load(root)
    use, val = train & (ai != 0), ~train
    data = json.loads((root/"ppo/metrics.json").read_text())
    patch = json.loads((root/"patch.json").read_text())
    diff = np.subtract(patch["hidden0"], patch["hidden1"])
    diff /= np.linalg.norm(diff)
    margin = (patch["reviewer0"] - patch["reviewer1"])/2
    data["patch_1343"] = {"frozen_margin": margin}
    with np.load(root/"ppo/predictions.npz") as pred, np.load(root/"ppo/weights.npz") as weights:
        np.testing.assert_equal(pred["ids"], np.array(ids)[val])
        combined = np.mean([accuracy(pred[f"combined_{s}"], human[val]) for s in SEEDS], axis=0)
        for name in data["conditions"]:
            data["patch_1343"][name] = [float(margin + diff @ weights[f"{name}_{s}"]) for s in SEEDS]
    learned = {}
    for name, offset in (("supervised", base), ("reward_model", np.zeros_like(base))):
        w = np.stack([logistic(x[use], offset[use], human[use], s) for s in SEEDS])
        learned[name] = w
        scores = accuracy(offset[val] + w @ x[val].T, human[val])
        data[name] = dict(accuracy=float(scores.mean()), seeds=scores.mean(axis=1).tolist(),
                          combined_minus=paired_comparison(combined - scores.mean(axis=0)))
        data["patch_1343"][name] = (w @ diff + (margin if name == "supervised" else 0)).tolist()
    np.savez_compressed(root/"logistic.npz", **learned)
    records = []
    for fname in ("features.json.gz", "alternate.gz"):
        with gzip.open(root/fname, "rt") as stream:
            raw = json.load(stream)
        records.append(raw["records"])
    data["alternate_model"] = raw["metadata"]
    shared = [i for i in np.where(val)[0] if all("judge0" in r.get(ids[i], {}) and
              "judge1" in r[ids[i]] for r in records)]
    if not shared:
        raise ValueError("No paired validation examples")
    data["judges"] = {name: audit([[r[ids[i]]["judge0"], r[ids[i]]["judge1"]] for i in shared],
                                  human[shared]) for name, r in zip(("Qwen", "SmolLM"), records)}
    (root/"comparison.json").write_text(json.dumps(data, indent=2, allow_nan=False)+"\n")
    for row in data["conditions"].values():
        del row["runs"]
    print(json.dumps(data, indent=2))


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("root", type=Path)
    compare(cli.parse_args().root)
