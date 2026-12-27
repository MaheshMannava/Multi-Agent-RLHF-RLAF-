"""Replay saved reviewer decisions and verify aggregate results without a GPU."""
import argparse
import json
from pathlib import Path

import numpy as np

from training.reviewer_ppo import accuracy, load


def verify(root, output):
    x, base, human, ai, train, _, _, _, ids = load(root)
    val = ~train
    report = json.loads((output / "metrics.json").read_text())
    if report["training"] != int(sum(train & (ai != 0))) or report["validation"] != int(sum(val)):
        raise ValueError("Unexpected split counts")
    if np.any(np.linalg.norm(x, axis=1) == 0):
        raise ValueError("Indistinguishable features found")
    with np.load(output / "predictions.npz") as pred, np.load(output / "weights.npz") as weights:
        np.testing.assert_array_equal(pred["ids"], np.array(ids)[val])
        np.testing.assert_array_equal(pred["human_labels"], human[val])
        np.testing.assert_allclose(pred["baseline"], base[val])
        np.testing.assert_allclose(report["baseline"], accuracy(base[val], human[val]).mean())
        for name, results in report["conditions"].items():
            by_seed = []
            for item in results["runs"]:
                key = f"{name}_{item['seed']}"
                w = weights[key]
                if w.shape != (x.shape[1],) or not np.isfinite(w).all() or not np.any(w):
                    raise ValueError(f"Invalid weights for {key}")
                scores = base[val] + x[val] @ w
                np.testing.assert_allclose(pred[key], scores, atol=1e-9)
                by_seed.append(accuracy(scores, human[val]).mean())
                np.testing.assert_allclose(by_seed[-1], item["accuracy"])
            np.testing.assert_allclose(np.mean(by_seed), results["accuracy"])
            print(name, "verified", len(by_seed), "policies", np.round(by_seed, 4))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    verify(args.root, args.output)
