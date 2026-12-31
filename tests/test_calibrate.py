"""Synthetic calibration tests. No human responses are generated for the pilot."""
import json
import tempfile
import unittest
from pathlib import Path

from training import calibrate, patch_review


class CalibrationTests(unittest.TestCase):
    def setUp(self):
        self.items = [dict(id=str(i), uid=uid, issue=uid, A="x", B="y")
                      for i,uid in enumerate(("one", "one", "two"))]
        self.scores = {"0": .9, "1": .9, "2": .9}

    def test_order_alignment_and_cache_coverage(self):
        cases = {"one":dict(issue="excerpt")}
        key = calibrate.digest(json.dumps(["excerpt", "x", "y"]))
        cache = {key:dict(judge0=2., judge1=-1.)}
        item = self.items[0]
        p = calibrate.align([item], cases, cache)["0"]
        q = calibrate.align([dict(item, A="y", B="x")], cases, cache)["0"]
        self.assertGreater(p, .5)
        self.assertAlmostEqual(p+q, 1.)
        reverse = calibrate.digest(json.dumps(["excerpt", "y", "x"]))
        for bad in ({}, dict(cache,extra={}), {key:cache[key],reverse:cache[key]},
                    {key:dict(judge0=1., judge1=float("nan"))}):
            with self.assertRaises(ValueError):
                calibrate.align([item], cases, bad)

    def test_revalidate_exact_contents(self):
        data = dict(packet=patch_review.digest(self.items), reviewer="fixture",
                    responses=[dict(id="0",choice="A",reason="fixture")])
        records = patch_review.validate(self.items,data)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"human-fixture.json"
            path.write_text(json.dumps(records))
            self.assertEqual(calibrate.checked_reviews(self.items,[path]),records)
            for changed in [dict(A="other"), dict(label_source="ai"), dict(reviewer="copy")]:
                path.write_text(json.dumps([dict(records[0], **changed)]))
                with self.assertRaises(ValueError):
                    calibrate.checked_reviews(self.items,[path])

    def test_missing_or_partial_ratings(self):
        for choices in ("", "AB", "AA", ("tie", "abstain", "A")):
            reviews = [dict(id=str(i),choice=c,reviewer="r") for i,c in enumerate(choices)]
            result = calibrate.evaluate(self.items,self.scores,reviews)
            self.assertNotIn("calibrated_brier",result)
            self.assertNotIn("full_data_factor",result)
            self.assertEqual(result["unreviewed_pairs"], 3-len(choices))
        self.assertEqual((result["ties"],result["abstentions"],result["strict_ratings"]),(1,1,1))

    def test_held_out_issue_is_never_used_for_fit(self):
        reviews = [dict(id=str(i),choice=c,reviewer="r") for i,c in enumerate("AAB")]
        result = calibrate.evaluate(self.items,self.scores,reviews)
        # One issue fully agrees, the other fully disagrees. Cross-fit factors are 0 and 1.
        self.assertAlmostEqual(result["raw_agreement"],.5)
        self.assertAlmostEqual(result["raw_brier"],(.01+.81)/2)
        self.assertAlmostEqual(result["calibrated_brier"],(.25+.81)/2)
        self.assertAlmostEqual(result["full_data_factor"],0.)

    def test_multiple_reviewers_average_votes_per_pair(self):
        reviews = [dict(id="0",choice="A",reviewer="a"),dict(id="0",choice="B",reviewer="b"),
                   dict(id="1",choice="A",reviewer="a"),dict(id="2",choice="A",reviewer="a")]
        result = calibrate.evaluate(self.items,self.scores,reviews)
        self.assertEqual(result["strict_pairs"],3)
        self.assertAlmostEqual(result["raw_agreement"],.875)
        self.assertAlmostEqual(result["raw_brier"],(.41+.01)/4+.01/2)
        self.assertEqual(calibrate.fit([[(.5,1.)]]),0.)
        self.assertAlmostEqual(calibrate.fit([[(.9,.7)]]),.5)
