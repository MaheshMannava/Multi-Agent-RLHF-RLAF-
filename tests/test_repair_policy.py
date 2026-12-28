import unittest

from training.repair_policy import comparisons, feedback, objective, replacement, split


class RepositoryPPO(unittest.TestCase):
    def test_issue_holdout(self):
        ids = list(range(17))
        train, validation = split(ids)
        self.assertEqual(split(reversed(ids)), (train, validation))
        self.assertEqual([len(batch) for batch in train], [3]*4)
        self.assertEqual(sorted(sum(train, []) + validation), ids)
        with self.assertRaises(ValueError):
            split([0]*17)

    def test_edit_scope(self):
        snapshot = ("a.py", 2, 2, ["def f(x):\n", "    return x\n", "\n"])
        diff, status = replacement("```python\nif x:\n    return 1\nreturn 0\n```", snapshot)
        self.assertEqual(status, "valid")
        self.assertIn("+        return 1", diff)
        self.assertEqual(replacement("return x", snapshot)[1], "unchanged")
        self.assertEqual(replacement("if:", snapshot)[1], "syntax")
        self.assertEqual(replacement("<EDIT>", snapshot)[1], "format")

    def test_comparisons_and_reward(self):
        rows = [dict(uid=u, patch=p, result=dict(status=s,code=1,regressions=0))
                for u,p,s in [("a","X","passed"), ("a","Y","failed"),
                              ("a","","invalid"), ("b","Z","passed")]]
        self.assertEqual(comparisons(rows, {"a":{"issue":"title"}}), [(0,1,"title","X","Y")])
        feedback(rows, [(0,1,1.,-1.)])
        a,b,c,d = [r["rewards"] for r in rows]
        self.assertGreater(a["human"],0.)
        self.assertEqual(a["human"],-b["human"])
        self.assertAlmostEqual(a["combined"],1/3)
        self.assertEqual(c["combined"],-1.)
        self.assertEqual(d["ai"],0.)
        with self.assertRaises(ValueError):
            feedback([dict(result=dict(status="excluded"))], [])

    def test_ppo_surrogate(self):
        try:
            import torch
        except ImportError:
            self.skipTest("Requires PyTorch")
        x = torch.zeros((2,2),requires_grad=True)
        old = x.detach().log_softmax(-1)
        actions = torch.tensor([0,1])
        loss, stats = objective(x, old[:,0], old, actions, 1.)
        self.assertEqual(stats.tolist(),[-1.,0.,0.])
        loss.backward()
        self.assertLess(x.grad[0,0],0)
        self.assertLess(x.grad[1,1],0)
        new = torch.tensor([[6.,0.],[0.,6.]])
        _, stats = objective(new,old[:,0],old,actions,1.)
        self.assertAlmostEqual(stats[0].item(),-1.2,places=5)
        self.assertGreater(stats[1].item(),0)
        self.assertEqual(stats[2].item(),1.)
        _, stats = objective(-new,old[:,0],old,actions,-1.)
        self.assertAlmostEqual(stats[0].item(),.8,places=5)

    def test_repeated_node_cannot_pass(self):
        import tempfile
        from unittest.mock import patch
        try:
            import modal
        except ImportError:
            self.skipTest("Requires Modal client")
        # Skip local image setup. The parser test uses only the synthetic XML below.
        with patch.object(modal, "is_local", return_value=False):
            from bench.evaluate import classify, summarize
        with tempfile.TemporaryFile() as f:
            f.write(b'<testsuite><testcase name="a"/><testcase name="a"><error/></testcase>'
                    b'<testcase name="b"/></testsuite>')
            f.seek(0)
            tests = summarize(f)
        self.assertEqual(tests["::a"],"error")
        result = classify(dict(target=["::b"],preserved=[],status="valid"),
                          dict(code=1,tests=tests,status="evaluated"))
        self.assertEqual(result["status"],"failed")

    def test_report_denominators(self):
        from training.repair_report import metrics
        rows = [dict(uid=u,patch=p,result=dict(status=s),validation=v,tokens=[1,2])
                for u,p,s,v in [("a","X","passed","valid"),("a","X","passed","valid"),
                                ("b","","invalid","syntax"),("b","X","failed","valid")]]
        stats=metrics(rows)
        self.assertEqual([stats[k] for k in ("attempts","valid","distinct","passed","solved")],
                         [4,3,2,2,1])

    def test_preference_coverage(self):
        from training.repair_report import coverage
        rows=[dict(uid="x",result=dict(status=s)) for s in ("passed","failed","failed")]
        log=[dict(rows=rows,votes=[(0,1,1.,1.),(0,2,1.,1.),(1,2,0.,0.)])]
        self.assertEqual(coverage(log),dict(compared=3,issues_with_comparisons=1,pass_fail_pairs=2))

    def test_adapter_checks(self):
        import numpy as np
        from training.repair_report import verify_adapter
        weights={}
        for layer in range(28):
            for proj,width in (("q_proj",1536),("v_proj",256)):
                prefix=f"base_model.model.model.layers.{layer}.self_attn.{proj}.lora_"
                weights[prefix+"A.weight"]=np.ones((8,1536),dtype=np.float32)
                weights[prefix+"B.weight"]=np.ones((width,8),dtype=np.float32)
        self.assertAlmostEqual(verify_adapter(weights,1089536),16*np.sqrt(28*1792*1536))
        weights[prefix+"B.weight"].fill(0.)
        with self.assertRaises(ValueError):
            verify_adapter(weights,1089536)

    def test_advantage_decomposition(self):
        from training.repair_report import within_valid_share
        rows = [dict(patch=p, rewards=dict(test=r)) for p,r in [("",-1),("A",1),("B",0)]]
        self.assertEqual(within_valid_share([dict(rows=rows)], "test"),.25)
        self.assertIsNone(within_valid_share([dict(rows=rows[:1])], "test"))
