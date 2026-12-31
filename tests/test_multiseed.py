import unittest
from training.multiseed import gate, reward
from training.multiseed_extension import disjoint


class MultiSeedTests(unittest.TestCase):
    def test_reject_repeated_neighbor(self):
        src = ("a.py",2,3,["class A:\n","    def f(self):\n","        return 1\n",
                            "    def g(self):\n","        return 2\n"])
        text = "def f(self):\n    return 2"
        self.assertEqual(gate(dict(complete=True,text=text),src)[1],"valid")
        self.assertEqual(gate(dict(complete=True,text=text+"\ndef g(self): pass"),src),("","repeated"))
        self.assertEqual(gate(dict(complete=False,text=text),src),("","incomplete"))

    def test_handler(self):
        src = ("a.py",1,2,["try:\n","    x = 1\n","except Exception:\n","    pass\n"])
        r = dict(complete=True,text="try:\n    x = 2\nexcept Exception:\n    pass")
        self.assertEqual(gate(r,src),("","repeated"))

    def test_reward_boundaries(self):
        self.assertEqual(reward(dict(status="passed")),1)
        self.assertEqual(reward(dict(status="invalid")),-1)
        self.assertEqual(reward(dict(status="failed",regressions=0,code=1)),0)
        for n,code in ((1,1),(0,2)):
            self.assertEqual(reward(dict(status="failed",regressions=n,code=code)),-.5)
        with self.assertRaises(ValueError):
            reward(dict(status="excluded"))

    def test_separate(self):
        disjoint({"a"},{"b"},{"c"})
        for extra,fresh in [({"a"},{"c"}),({"b"},{"b"}),({"b"},{"a"}),(set(),{"c"})]:
            with self.assertRaises(ValueError):
                disjoint({"a"},extra,fresh)


class PairedTests(unittest.TestCase):
    def test_issue_pairing(self):
        from training.paired_eval import compare
        def arm(a,b):
            return dict(by_issue=dict(b=dict(attempts=2,passed=b),a=dict(attempts=2,passed=a)))
        summary = dict(evaluation_ids=["a","b"],seeds=[19,43],samples=2,
                       evaluation={0:arm(1,0),19:arm(2,1),43:arm(0,1)})
        result = compare(summary)
        self.assertEqual(result["issue_coverage"]["change"],.25)
        self.assertEqual(result["issue_coverage"]["change_by_seed"],[.5,0])
        self.assertEqual(result["attempt_rate"]["change"],.25)
        del summary["evaluation"][43]["by_issue"]["a"]
        with self.assertRaises(ValueError):
            compare(summary)
