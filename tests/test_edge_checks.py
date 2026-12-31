import unittest

from bench.edge_checks import MARSH, PV, outcome, supplement


class EdgeChecks(unittest.TestCase):
    def test_evaluator_only(self):
        for uid in (MARSH, PV):
            task = dict(instance_id=uid, repo="repo", test_patch="original\n",
                        patch="private", FAIL_TO_PASS=["original.py::test_a"])
            augmented = supplement(task)
            self.assertEqual(task["FAIL_TO_PASS"], ["original.py::test_a"])
            self.assertEqual(augmented["FAIL_TO_PASS"][-1], "test_extra.py")
            self.assertTrue(augmented["test_patch"].startswith("original\ndiff --git"))
            self.assertNotIn("patch", augmented)

    def setUp(self):
        self.control = dict(target=["target"], preserved=["existing"])
        self.raw = dict(status="evaluated", code=1,
                        tests={"target": "pass", "existing": "pass", "test_extra::test_a": "failure",
                               "optional": "skipped", "unrelated": "failure"})

    def test_separate_outcomes(self):
        row = outcome(self.raw, self.control)
        self.assertEqual(row["original_required_passed"], 2)
        self.assertEqual(row["other_failures"], 1)
        self.assertEqual(row["skipped"], 1)
        self.assertEqual(row["supplemental"], "failure")

    def test_incomplete_check(self):
        for name in ("target", "existing", "test_extra::test_a"):
            for state in ("error", "skipped", None):
                tests = self.raw["tests"].copy()
                if state:
                    tests[name] = state
                else:
                    tests.pop(name)
                with self.assertRaises(ValueError):
                    outcome(dict(self.raw, tests=tests), self.control)

    def test_unusable_record(self):
        for change in (dict(status="excluded"), dict(code=0), dict(code=2)):
            with self.assertRaises(ValueError):
                outcome(dict(self.raw, **change), self.control)
