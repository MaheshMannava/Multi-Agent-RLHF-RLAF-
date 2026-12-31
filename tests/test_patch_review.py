"""Synthetic examples only. No generated human labels are saved."""
import unittest

from training.patch_review import digest, pairs, render, validate
from training.repair_policy import split


class PatchReviewTests(unittest.TestCase):
    def setUp(self):
        ids = [str(i) for i in range(17)]
        self.tasks = [dict(instance_id=i, problem_statement="Issue <script>unsafe()</script>",
                           patch="private-reference") for i in ids]
        train, val = split(ids)
        self.reserved = val[0]
        a, b = train[0][:2]
        self.rows = [dict(uid=uid, patch=patch, result=dict(status=status), model="private-model")
                     for uid, patch, status in [(a, "one", "passed"), (a, "two", "failed"),
                                                 (a, "one", "passed"), (a, "", "invalid"),
                                                 (b, "three", "failed"), (b, "four", "failed")]]
        self.items = pairs(self.tasks, self.rows)
        self.answer = dict(id=self.items[0]["id"], choice="A", reason="Handles zero")
        self.data = dict(packet=digest(self.items), reviewer="test", responses=[self.answer])

    def test_blinded_deduplicated_and_escaped(self):
        self.assertEqual(len(self.items), 2)
        self.assertEqual({frozenset((p["A"], p["B"])) for p in self.items},
                         {frozenset(("one", "two")), frozenset(("three", "four"))})
        page = render(self.items)
        self.assertIn("&lt;script&gt;", page)
        for hidden in ("private-model", "private-reference", "<script>unsafe", "passed", "failed"):
            self.assertNotIn(hidden, page)
        for row in self.rows:
            if row["patch"]:
                row["result"]["status"] = "failed"
        self.assertEqual(page, render(pairs(self.tasks, reversed(self.rows))))

    def test_excluded_and_reserved(self):
        self.rows[0]["result"]["status"] = "excluded"
        with self.assertRaises(ValueError):
            pairs(self.tasks, self.rows)
        self.rows[1]["uid"] = self.reserved
        with self.assertRaisesRegex(ValueError, "training issues"):
            pairs(self.tasks, self.rows[1:])
        with self.assertRaises(ValueError):
            render([])

    def test_partial_response_and_no_inferred_preferences(self):
        for choice in ("A", "B", "tie", "abstain"):
            self.answer["choice"] = choice
            record, = validate(self.items, self.data)
            self.assertEqual(record["choice"], choice)
            self.assertEqual(record["A"], self.items[0]["A"])
            self.assertEqual(record["label_source"], "human")
            self.assertNotIn("result", record)

    def test_invalid_responses(self):
        for change in (dict(reviewer="../x"), dict(packet="unknown"), dict(responses=[]),
                       dict(responses=[self.answer, self.answer]), dict(label_source="ai")):
            with self.subTest(change=change), self.assertRaises(ValueError):
                validate(self.items, {**self.data, **change})
        for change in (dict(choice=""), dict(choice="passed"), dict(reason=" "), dict(id="bad"),
                       dict(A="replacement")):
            with self.subTest(change=change), self.assertRaises(ValueError):
                validate(self.items, dict(self.data, responses=[dict(self.answer, **change)]))
