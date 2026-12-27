"""One-step clipped PPO on a frozen coding model's pairwise review features.

Action 0 selects A. A frozen reference supplies order-balanced A-vs-B log odds.
The zero-initialized linear residual changes only the reviewer decision.
"""
import argparse
import gzip
import json
from pathlib import Path

import numpy as np

SEEDS = (11, 23, 37, 51, 79)
CONDITIONS = ("human", "ai", "combined")
PASSES, BATCH, EPOCHS, CLIP, LR, KL = 12, 32, 4, 0.2, 0.015, 0.05


def sigmoid(x):
    return 1 / (1 + np.exp(-np.clip(x, -30, 30)))


def clipped_gradient(p, p_old, take_a, advantage):
    """Derivative of the clipped surrogate w.r.t. current Bernoulli logits."""
    ratio = np.where(take_a, p / p_old, (1 - p) / (1 - p_old))
    blocked = ((advantage > 0) & (ratio > 1 + CLIP)) | ((advantage < 0) & (ratio < 1 - CLIP))
    return np.where(blocked, 0., ratio * advantage * (take_a - p)), blocked.mean()


def load(root):
    manifest = json.loads((root / "manifest.json").read_text())
    with gzip.open(root / "features.json.gz", "rt") as data:
        raw = json.load(data)
    if set(raw["records"]) != set(manifest):
        raise ValueError("Mismatched records and manifest")
    rows, excluded = [], {"train": 0, "validation": 0}
    for uid, info in manifest.items():
        r = raw["records"][uid]
        if not all(k + str(i) in r for k in ("reviewer", "judge", "hidden") for i in (0, 1)):
            excluded[info["split"]] += 1
            continue
        rows.append((uid, info, r))
    base = np.array([(r["reviewer0"] - r["reviewer1"]) / 2 for _, _, r in rows])
    teacher = np.array([(r["judge0"] - r["judge1"]) / 2 for _, _, r in rows])
    stable = np.array([r["judge0"] * r["judge1"] < 0 for _, _, r in rows])
    human = np.array([1 - 2 * info["human"] for _, info, _ in rows])
    train = np.array([info["split"] == "train" for _, info, _ in rows])
    x = np.array([np.subtract(r["hidden0"], r["hidden1"]) for _, _, r in rows])
    x /= np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-8)
    if not all(np.isfinite(arr).all() for arr in (base, teacher, x)):
        raise ValueError("Nonfinite features")
    return x, base, human, np.sign(teacher), train, stable, excluded, raw["metadata"], [r[0] for r in rows]


def fit(x, base, target, seed):
    """On-policy bandit rollouts. One terminal reward, no bootstrap.

    A scalar value baseline fits mean terminal return via an exponential moving
    average. The actor uses Adam ascent on the PPO surrogate minus exact KL.
    """
    rng = np.random.default_rng(seed)
    w = np.zeros(x.shape[1])
    m, v, value, step = np.zeros_like(w), np.zeros_like(w), 0., 0
    history = []
    for epoch in range(PASSES):
        order = rng.permutation(len(x))
        rewards, clips = [], []
        for start in range(0, len(order), BATCH):
            idx = order[start:start+BATCH]
            xb, ref = x[idx], base[idx]
            p_old = sigmoid(ref + xb @ w)
            take_a = rng.random(len(idx)) < p_old
            reward = np.where(take_a, target[idx], -target[idx])
            advantage = reward - value
            value += 0.1 * advantage.mean()
            rewards.extend(reward.tolist())
            for _ in range(EPOCHS):
                delta = xb @ w
                p = sigmoid(ref + delta)
                grad, clip = clipped_gradient(p, p_old, take_a, advantage)
                g = xb.T @ (grad - KL * delta * p * (1 - p)) / len(idx)
                clips.append(clip)
                step += 1
                m = .9 * m + .1 * g
                v = .999 * v + .001 * g**2
                w += LR * (m / (1 - .9**step)) / (np.sqrt(v / (1 - .999**step)) + 1e-8)
        logits = base + x @ w
        divergence = sigmoid(logits) * (logits - base) - np.logaddexp(0, logits) + np.logaddexp(0, base)
        history.append(dict(epoch=epoch+1, reward=float(np.mean(rewards)), kl=float(divergence.mean()),
                            clipped=float(np.mean(clips)), value=float(value)))
    return w, history


def accuracy(logits, human):
    return (1 + np.sign(logits) * human) / 2


def paired_comparison(diff):
    rng = np.random.default_rng(61)
    boot = rng.choice(diff, size=(5000, len(diff))).mean(axis=1)
    return dict(delta=float(diff.mean()), paired_prompt_ci95=np.quantile(boot, [.025, .975]).tolist())


def run(root, output):
    x, base, human, ai, train, stable, excluded, meta, ids = load(root)
    val = ~train
    use = train & (ai != 0)
    if use.sum() < BATCH or val.sum() < 10:
        raise ValueError("Insufficient usable examples")
    output.mkdir(exist_ok=False, parents=True)
    baseline = accuracy(base[val], human[val])
    out = dict(metadata=meta, excluded=excluded, training=int(use.sum()), validation=int(val.sum()),
               ai_ties_train=int(sum(train & (ai == 0))), ai_order_consistency=float(stable[val].mean()),
               ai_human_agreement=float(accuracy(ai[val], human[val]).mean()),
               baseline=float(baseline.mean()), conditions={},
               settings=dict(seeds=SEEDS, passes=PASSES, batch=BATCH, updates_per_batch=EPOCHS,
                             clip=CLIP, learning_rate=LR, kl_weight=KL))
    targets = {"human": human, "ai": ai, "combined": (ai + human) / 2}
    weights, agreement = {}, {}
    predictions = {"ids": np.array(ids)[val], "baseline": base[val], "human_labels": human[val],
                   "ai_labels": ai[val]}
    for condition in CONDITIONS:
        target = targets[condition]
        runs, scores = [], []
        for seed in SEEDS:
            w, history = fit(x[use], base[use], target[use], seed)
            name = f"{condition}_{seed}"
            weights[name] = w
            predictions[name] = base[val] + x[val] @ w
            score = accuracy(predictions[name], human[val])
            scores.append(score)
            runs.append(dict(seed=seed, history=history, accuracy=float(score.mean())))
        agreement[condition] = np.mean(scores, axis=0)
        out["conditions"][condition] = dict(accuracy=float(np.mean(scores)), runs=runs,
            **paired_comparison(agreement[condition] - baseline))
    out["combined_minus"] = {
        key: paired_comparison(agreement["combined"] - agreement[key]) for key in ("human", "ai")
    }
    np.savez_compressed(output / "weights.npz", **weights)
    np.savez_compressed(output / "predictions.npz", **predictions)
    (output / "metrics.json").write_text(json.dumps(out, indent=2, allow_nan=False) + "\n")
    for result in out["conditions"].values():
        del result["runs"]
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    run(args.root, args.output)
