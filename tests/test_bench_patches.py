import json
import unittest
from bench.patches import decode


class ReplacementTests(unittest.TestCase):
    def setUp(self):
        self.src = ("pkg/module.py",2,3,["def fn(x):\n","    y = x\n","    return y\n"])

    def test_inclusive_and_fence(self):
        text = json.dumps(dict(start=2,end=3,lines=["    return x+1"]))
        diff, status = decode("```json\n"+text+"\n```",self.src)
        self.assertEqual(status, "valid")
        self.assertIn("-    return y\n+    return x+1",diff)

    def test_reject_before_evaluation(self):
        for a,b,lines,reason in [(1,3,[],"bounds"),(True,2,[],"bounds"),(2,3,[],"syntax"),
                                 (2,2,["    y = x"],"unchanged"),(2,3,["x\ny"],"lines")]:
            with self.subTest(reason=reason):
                self.assertEqual(decode(json.dumps(dict(start=a,end=b,lines=lines)),self.src),("",reason))
        self.assertEqual(decode("{}",self.src),("","schema"))
        self.assertEqual(decode("no",self.src),("","json"))
