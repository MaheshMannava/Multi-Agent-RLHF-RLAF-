"""Synthetic checks for the one-step reviewer. No network or model weights."""
from contextlib import redirect_stdout
import gzip
import io
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from training.reviewer_data import prepare
from training.reviewer_ppo import accuracy, clipped_gradient, fit, run


class ReviewerTest(unittest.TestCase):
    def test_surrogate_clips_only_when_improvement_exceeds_bound(self):
        g, fraction = clipped_gradient(np.array([.8, .8, .8, .8]),
                                       np.full(4, .5), np.array([True, False, True, False]),
                                       np.array([1., -1., -1., 1.]))
        np.testing.assert_allclose(g, [0, 0, -.32, -.32])
        self.assertEqual(fraction, .5)

    def test_tie_scores_half_and_swapping_is_invariant(self):
        logits = np.array([0., .5, -.5])
        targets = np.ones(3)
        np.testing.assert_equal(accuracy(logits, targets), [.5, 1, 0])
        np.testing.assert_equal(accuracy(logits, targets), accuracy(-logits, -targets))

    def test_learns_synthetic_sign_with_reproducible_sampling(self):
        x = np.tile([1., -1.], 64).reshape(-1, 1)
        args = (x, np.zeros(len(x)), x[:, 0], 11)
        w, history = fit(*args)
        self.assertGreater(w[0], 0)
        np.testing.assert_equal(w, fit(*args)[0])
        self.assertGreater(history[-1]["kl"], 0)
        zero, _ = fit(x, args[1], args[1], 11)
        np.testing.assert_equal(zero, np.zeros_like(w))

    def test_blinding_and_overlap(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            def save(split, name, prompt):
                record = dict(prompt=[dict(role="user", content=prompt)], dataset_split=split,
                              chosen=[dict(content="yes")], rejected=[dict(content="no")])
                (root / name).write_text((json.dumps(record) + "\n") * 2)
            save("validation", "python-validation-labelled.jsonl", "val")
            save("train", "python-train-heldout.jsonl", "train")
            rows, labels = prepare(root)
            self.assertEqual(len(rows), 2)
            for row in rows:
                self.assertEqual(set(row), {"id", "context", "options"})
                self.assertEqual(row["options"][labels[row["id"]]["human"]], "yes")
            save("train", "python-train-heldout.jsonl", "val")
            with self.assertRaisesRegex(ValueError, "Shared prompt"):
                prepare(root)

    def test_validation_labels_cannot_change_training(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            records, labels = {}, {}
            for i in range(48):
                labels[str(i)] = dict(human=i % 2, split="train" if i < 32 else "validation")
                sign = 1 - 2 * (i % 2)
                records[str(i)] = dict(reviewer0=.1 * sign, reviewer1=-.1 * sign,
                                       judge0=sign, judge1=-sign,
                                       hidden0=[sign, 1.], hidden1=[-sign, 1.])
            with gzip.open(root / "features.json.gz", "wt") as f:
                json.dump(dict(records=records, metadata={}), f)
            for trial in ("first", "flipped"):
                (root / "manifest.json").write_text(json.dumps(labels))
                with redirect_stdout(io.StringIO()):
                    run(root, root / trial)
                for info in labels.values():
                    if info["split"] == "validation":
                        info["human"] = 1 - info["human"]
            with np.load(root / "first/weights.npz") as a, np.load(root / "flipped/weights.npz") as b:
                self.assertEqual(len(a.files), 15)
                for key in a.files:
                    np.testing.assert_array_equal(a[key], b[key])
