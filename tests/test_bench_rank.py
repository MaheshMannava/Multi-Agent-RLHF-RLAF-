"""Blinding and scoring invariants checked without a GPU."""
import unittest

import numpy as np

from bench.rank import margins, prepare, select


class RankTests(unittest.TestCase):
    def setUp(self):
        self.tasks = [{"instance_id": "one", "problem_statement": "fix this",
                       "test_patch": "private", "patch": "private"}]
        self.weights = {"reward_model": np.array([[-1, 0], [1, 0]]),
                        "human": np.array([[-1, 0], [1, 0]])}
        self.record = {"reviewer0": 6, "reviewer1": 2, "hidden0": [4, 0], "hidden1": [0, 0]}

    def groups(self, patches):
        return prepare(self.tasks, [dict(instance_id="one", id=str(i), patch=p, status="private")
                                    for i,p in enumerate(patches)])

    def test_blinding_and_deduplication(self):
        groups, jobs = self.groups(["abc", "", "def", "abc"])
        self.assertEqual(len(jobs), 1)
        self.assertEqual(set(jobs[0]), {"id", "context", "options"})
        self.assertEqual(set(jobs[0]["options"]), {"abc", "def"})
        self.assertNotIn("private", repr(jobs))
        self.assertEqual(groups["one"]["aliases"]["0"], ["0", "3"])
        self.assertEqual(self.groups(["def", "abc"])[1], jobs)

    def test_no_candidates_and_singletons(self):
        groups, _ = self.groups([""])
        selected, report = select(groups["one"], {}, self.weights)
        self.assertEqual(report["status"], "no_patch")
        self.assertFalse(any(selected.values()))
        groups, _ = self.groups(["abc", "abc"])
        selected, report = select(groups["one"], {}, self.weights)
        self.assertEqual(report["status"], "singleton")
        self.assertEqual(selected["human"], ["0", "0"])

    def test_reversing_order_negates_every_margin(self):
        score = margins(self.record, self.weights)
        flipped = {k[:-1]+str(1-int(k[-1])):v for k,v in self.record.items()}
        reverse = margins(flipped, self.weights)
        for method in score:
            np.testing.assert_array_equal(score[method], -reverse[method])
        np.testing.assert_array_equal(score["human"], [1, 3])
        np.testing.assert_array_equal(score["reward_model"], [-1, 1])

    def test_cycle_tiebreak_and_overflow(self):
        groups, jobs = self.groups(["a", "b", "c"])
        group = groups["one"]
        records = {j["id"]: self.record.copy() for j in jobs}
        records[jobs[1]["id"]]["reviewer0"] = -6
        selected, report = select(group, records, self.weights)
        self.assertEqual(report["votes"]["frozen"], [[1., 1., 1.]])
        self.assertEqual(selected["frozen"], group["representatives"][:1])
        records[jobs[0]["id"]]["over_limit"] = True
        self.assertEqual(select(group, records, self.weights)[1]["status"], "length_excluded")
