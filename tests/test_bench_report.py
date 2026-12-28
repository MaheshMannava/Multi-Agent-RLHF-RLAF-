import unittest

from bench.report import ARMS, METHODS, aggregate, assess


class Denominators(unittest.TestCase):
    def setUp(self):
        self.rows = [dict(id=f"{arm}{s}", workflow=arm, seed=s, input_tokens=5,
                          output_tokens=7, patch="good" if s==11 else "bad")
                     for arm in ARMS for s in [11,23,37]]
        self.out = {r["id"]:dict(status="passed" if r["patch"]=="good" else "failed")
                    for r in self.rows}
        self.ranks = {k:["multi11"] if k=="frozen" else ["multi11"]*3+["multi23"]*2
                      for k in METHODS}

    def test_duplicates_and_issue_averages(self):
        result = assess(self.rows,self.out,self.ranks,True)
        self.assertEqual(result["distinct"],2)
        self.assertEqual(result["uniform"],.5)
        self.assertEqual(result["human"],.6)
        totals = aggregate([result,assess(self.rows,self.out,self.ranks,False)])
        self.assertEqual(totals["mixed"]["n"],1)
        self.assertEqual(totals["single"]["evaluated_denominator"],3)
        self.assertEqual(totals["single"]["passed"],1)

    def test_no_passing_and_all_passing(self):
        for state,eligible in [("failed",0),("passed",1)]:
            out = {k:dict(status=state) for k in self.out}
            result = assess(self.rows,out,self.ranks,True)
            self.assertEqual(result["eligible"],eligible)
            self.assertEqual(result["mixed"],0)

    def test_duplicate_disagreement(self):
        self.out["multi11"]["status"]="failed"
        with self.assertRaises(ValueError):
            assess(self.rows,self.out,self.ranks,True)
