import unittest
from training.signal import decode
from training.signal_report import metrics


def row(uid, patch, status):
    return dict(uid=uid, patch=patch, result=dict(status=status))


class SignalTests(unittest.TestCase):
    def test_truncated_but_parseable_is_invalid(self):
        src = ("a.py",2,2,["def f():\n","    return 1\n"])
        self.assertEqual(decode(dict(text="return 2",finish="length"),src), ("","incomplete"))
        self.assertEqual(decode(dict(text="return 2",finish="stop"),src)[1], "valid")
        self.assertEqual(decode(dict(text="return 1",finish="stop"),src)[1], "unchanged")

    def test_pairs_are_distinct_within_issue(self):
        rows = [row("a","x","passed")]*2 + [row("a","y","failed"),row("a","z","failed"),
                                             row("b","x","failed"), row("b","","invalid")]
        self.assertEqual(metrics(rows),dict(attempts=6,valid=5,distinct=4,passed=2,
                         distinct_passes=1,solved=1,pairs=3,mixed_pairs=2,mixed_issues=1))

    def test_bad_scores_abort(self):
        for bad in [row("a","x","failed"),row("a","y","excluded"),row("a","","passed")]:
            with self.assertRaises(ValueError):
                metrics([row("a","x","passed"),bad])

    def test_margin_orientation_and_ties(self):
        from training.signal_judge import score
        rows = [row("x","a","failed"),row("x","b","passed"),row("x","c","failed")]
        votes = [(0,1,-1,0),(1,2,1,-1),(0,2,1,1)]
        self.assertEqual(score(votes,rows),dict(
            human_proxy=dict(prefer_pass=2,prefer_failure=0,ties=0),
            ai=dict(prefer_pass=0,prefer_failure=1,ties=1)))

    def test_repeated_definition_screen(self):
        from training.signal_screen import repeats
        before = "class X:\n    def f(self): pass\n"
        after = before + "    def f(self): pass\n"
        self.assertEqual(repeats(after)-repeats(before), {("method","X","f"):1})
        handler = "except ValueError:\n    pass\n"
        self.assertEqual(sum(repeats("try:\n    pass\n"+handler*2).values()),1)
        self.assertFalse(repeats(("try:\n    pass\n"+handler)*2))
