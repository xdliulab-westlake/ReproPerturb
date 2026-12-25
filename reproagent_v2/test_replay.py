"""Run with python -m unittest -v in this directory."""
import unittest
import numpy as np
from replay import Cache, Session, profile, pair_diagnostics, state_similarity
from benchmark import run, prepare, ranks


class ReplayTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cache = Cache()
        cls.plan = prepare(cls.cache)

    def test_signed_scores(self):
        scores = profile()
        self.assertEqual(len(scores),34)
        self.assertEqual(sum(map(len,scores.factors)),24)
        self.assertAlmostEqual(scores.loc[("wnt","-"),"mean"],3.350735745)
        self.assertAlmostEqual(scores.loc[("wnt","+"),"mean"],2.414855804)
        self.assertRaises(ValueError,profile,"missing")

    def test_budget_atomic(self):
        s = Session(self.cache, 2, 42)
        a,b,c = list(s.catalog)[:3]
        for batch in [[],[a,a],[a,b,c],[a,"missing"]]:
            self.assertRaises(ValueError,s.query,batch,"test")
        self.assertEqual(s.left,2)
        result = s.query([a],"test")
        self.assertEqual(set(result[a]),{43,44,45})
        self.assertFalse({"ensemble_rank","recipe_id","observed","sample_id"} & result[a][43].keys())
        self.assertRaises(ValueError,s.query,[a],"test")
        s.query([b],"test")
        self.assertEqual(s.left,0)
        self.assertRaises(ValueError,s.query,[c],"test")

    def test_missing_pair(self):
        s = Session(self.cache,2,3)
        keys = [k for k,v in s.catalog.items() if len(v)==1 and v[0] in s.pair]
        s.query(keys[:1],"first")
        self.assertEqual(s.audit()["unpaired"], [keys])
        s.query(keys[1:],"mate")
        self.assertEqual(s.audit()["unpaired"], [])

    def test_branch_and_seed(self):
        samples = [run(self.cache,self.plan,5,m) for m in ("paired_rule","paired_static","paired_shuffled")]
        for rows,log in samples:
            self.assertEqual(rows[0], dict(samples[0][0][0],method=rows[0]["method"]))
            self.assertEqual(log[0],samples[0][1][0])
            self.assertEqual(len({k for t in log for k in t["feedback"]}),16)
            self.assertEqual(rows[-1]["seed_evals"],48)
        self.assertEqual(samples[0], run(self.cache,self.plan,5,"paired_rule"))

    def test_metric_guard_and_ties(self):
        self.assertRaises(ValueError,state_similarity,np.zeros((1,2)),[0,1],np.ones(2))
        np.testing.assert_equal(ranks([2,3,3]),[3,1.5,1.5])

    def test_all_pairs(self):
        df = pair_diagnostics(self.cache)
        self.assertEqual(len(df),108)
        self.assertEqual((df.background_size==2).sum(),25)
        self.assertEqual((df.proportion*df.cosine<0).sum(),21)


if __name__ == "__main__":
    unittest.main()

