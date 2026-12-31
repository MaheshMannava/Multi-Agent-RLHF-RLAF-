"""Synthetic control selection checks. No model, network or evaluation required."""
import unittest

from bench import expand, fresh
from bench.expand_data import POOL


class ExpansionTests(unittest.TestCase):
    def setUp(self):
        self.controls = {uid:dict(status="valid", target=["x"], preserved=["y"], base_failures=1,
                                  reference_failures=0) for uid in POOL}

    def test_development_disjointness_and_windows(self):
        self.assertFalse(set(POOL).intersection(fresh.WINDOWS))
        self.assertTrue(set(expand.CANDIDATES).issubset(POOL))
        for name,a,b in expand.CANDIDATES.values():
            self.assertTrue(name.endswith(".py") and 1 <= a <= b)

    def test_priority_and_exclusion(self):
        ids = list(expand.CANDIDATES)
        self.controls[ids[0]]["status"] = "excluded"
        self.assertEqual(expand.choose(self.controls), tuple(ids[1:13]))
        self.assertEqual(expand.choose(dict(reversed(list(self.controls.items())))), tuple(ids[1:13]))
        for uid in ids[11:]:
            self.controls[uid]["status"] = "excluded"
        with self.assertRaises(ValueError):
            expand.choose(self.controls)

    def test_no_control_details_in_report(self):
        report = expand.summary(self.controls)
        self.assertEqual(report["training"],12)
        self.assertEqual(report["screened"],len(POOL))
        self.assertNotIn("target", report["issues"][POOL[0]])
        self.assertEqual(report["issues"][POOL[0]]["preserved"],1)
