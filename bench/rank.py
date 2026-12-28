"""Blind issue-level patch selection. No evaluator files or outcomes are read here."""
from __future__ import annotations

import argparse
import gzip
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np

from training.reviewer_ppo import CONDITIONS, SEEDS


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


def prepare(tasks, candidates):
    """Build stripped GPU payloads. Keep identities and generation metadata local."""
    issues = {t["instance_id"]: t["problem_statement"] for t in tasks}
    if len(issues) != len(tasks):
        raise ValueError("Expected distinct issues")
    groups = {uid: {} for uid in issues}
    seen = set()
    for row in candidates:
        key, patch, uid = row["id"], row["patch"], row["instance_id"]
        if key in seen or uid not in issues:
            raise ValueError("Duplicate candidate or unknown issue")
        seen.add(key)
        if patch.strip():
            groups[uid].setdefault(patch, []).append(key)
    details, jobs = {}, []
    for uid, group in groups.items():
        patches = sorted(group, key=digest)
        reps = [min(group[p]) for p in patches]
        pairs = []
        for i, j in itertools.combinations(range(len(patches)), 2):
            item = {"context": issues[uid], "options": [patches[i], patches[j]]}
            pair_id = digest(json.dumps(item, sort_keys=True))
            jobs.append(dict(id=pair_id, **item))
            pairs.append((pair_id, i, j))
        details[uid] = dict(representatives=reps, pairs=pairs,
                            aliases={min(group[p]): sorted(group[p]) for p in patches})
    return details, jobs


def heads(path):
    with np.load(path/"logistic.npz") as logit, np.load(path/"ppo/weights.npz") as ppo:
        out = {k: logit[k] for k in ("supervised", "reward_model")}
        for k in CONDITIONS:
            out[k] = np.stack([ppo[f"{k}_{seed}"] for seed in SEEDS])
    if any(w.shape != (len(SEEDS), 1536) or not np.isfinite(w).all() for w in out.values()):
        raise ValueError("Unexpected reviewer weights")
    return out


def margins(record, weights):
    """Match the feature and logit transformations from training.compare."""
    base = (record["reviewer0"] - record["reviewer1"]) / 2
    x = np.subtract(record["hidden0"], record["hidden1"], dtype=float)
    x /= max(float(np.linalg.norm(x)), 1e-8)
    scores = {"frozen": np.array([base])}
    for name, w in weights.items():
        scores[name] = w @ x + (0 if name == "reward_model" else base)
    if not all(np.isfinite(row).all() for row in scores.values()):
        raise ValueError("Invalid margin")
    return scores


def select(group, records, weights):
    reps = group["representatives"]
    counts = {"frozen": 1, **{k: len(w) for k, w in weights.items()}}
    empty = {k: [] for k in counts}
    if not reps:
        return empty, {"status": "no_patch"}
    votes = {k: np.zeros((n, len(reps))) for k, n in counts.items()}
    for pair_id, i, j in group["pairs"]:
        record = records[pair_id]
        if record.get("over_limit"):
            return empty, {"status": "length_excluded"}
        for name, score in margins(record, weights).items():
            wins = (np.sign(score) + 1) / 2
            votes[name][:, i] += wins
            votes[name][:, j] += 1 - wins
    # reps are sorted by patch digest, so argmax chooses the smallest hash on ties.
    winners = {k: [reps[idx] for idx in v.argmax(axis=1)] for k, v in votes.items()}
    return winners, dict(status="ranked" if len(reps) > 1 else "singleton",
                         votes={k: v.tolist() for k, v in votes.items()})


def write_json(path, data):
    with path.open("x") as fp:
        json.dump(data, fp, indent=2, allow_nan=False)
        fp.write("\n")


def main(root, trained):
    if not root.resolve().is_relative_to(Path("runs").resolve()):
        raise ValueError("Write only under runs/")
    groups, jobs = prepare(json.loads((root/"tasks.json").read_text()),
                           json.loads((root/"candidates.json").read_text()))
    w = heads(trained)
    cache = root/"rank-features.json.gz"
    if cache.exists():
        payload = json.loads(gzip.decompress(cache.read_bytes()))
    elif jobs:
        from bench.rank_gpu import app, extract
        with app.run():
            result = extract.remote(gzip.compress(json.dumps(jobs).encode()))
        with cache.open("xb") as fp:
            fp.write(result)
        payload = json.loads(gzip.decompress(result))
    else:
        payload = dict(metadata={}, records={})
    records = payload["records"]
    if set(records) != {j["id"] for j in jobs}:
        raise ValueError("Cache does not match patch pairs")
    ranking = {}
    for uid, group in groups.items():
        ranking[uid], report = select(group, records, w)
        group.update(report)
    checksums = {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                 for p in (trained/"logistic.npz", trained/"ppo/weights.npz", root/"candidates.json")}
    meta = dict(payload["metadata"], weights_and_candidates=checksums, seeds=SEEDS)
    write_json(root/"rank-details.json", dict(metadata=meta, issues=groups))
    write_json(root/"rankings.json", ranking)
    print(len(jobs), "pair comparisons", meta)
    print({k: len(v["representatives"]) for k, v in groups.items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("--trained", type=Path, default=Path("runs/expanded01"))
    args = parser.parse_args()
    main(args.root, args.trained)
