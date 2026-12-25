import unittest
import numpy as np
from guard import consensus, prepare_last_batch, finalize
from panel import known, unknown
from run import ROOT, rows


class TestPanel(unittest.TestCase):
    def test_direction_magnitude_does_not_promote_a_path(self):
        q = np.array([[[2., 1.], [-4., 3.]]])
        self.assertEqual(np.argwhere(known(q, [1])).tolist(), [[0, 0, 0]])
        self.assertEqual(np.argwhere(known(q, [1], False)).tolist(), [[0, 1, 1]])

    def test_unknown_uses_no_k(self):
        z = np.zeros((2, 17, 2))
        z[0, 0] = (1., 2.)
        self.assertEqual(unknown(z, np.zeros((2, 17)), 0, .8).sum((1, 2)).tolist(), [1, 0])

    def test_no_feasible(self):
        with self.assertRaises(ValueError):
            prepare_last_batch([], ['a'], {'a': (1,)}, set())
        with self.assertRaises(ValueError):
            finalize({'a': 1}, {'b'}, list)

    def test_coverage(self):
        pool = {'a': [1], 'b': [2], 'c': [2, 3], 'd': [1, 4]}
        self.assertEqual(prepare_last_batch(['a'], ['b'], pool, {'c','d'}), ['c'])
        self.assertEqual(prepare_last_batch(['c'], ['a','b'], pool, {'c'}), ['a','b'])
        self.assertEqual(finalize({'a': 1, 'b': 2}, {'b'}, list), ['b'])

    def test_disagreement(self):
        profiles = rows(ROOT.parent/'downstream_075/inputs/rankings.csv')
        self.assertEqual(len(consensus(profiles)), 6)
        profiles[0]['direction'] = '-' if profiles[0]['direction'] == '+' else '+'
        with self.assertRaises(ValueError):
            consensus(profiles)

    def test_replay_regression(self):
        r = rows(ROOT/'results/panel_summary.csv')
        for mode, expected in [('known', [4, 5, 4]), ('unknown', [3, 2, 2])]:
            self.assertEqual([int(x['classes6']) for x in r
                              if x['mode'] == mode and x['method'] == 'revised'], expected)
        g = rows(ROOT/'results/guard.csv')
        self.assertEqual([int(x['coverage']) for x in g if x['method'] == 'guard'], [6]*3)
        self.assertTrue(all(int(x['budget']) == 16 for x in g))
        self.assertEqual([int(x['signed_hits6']) for x in rows(ROOT/'results/upstream.csv')], [6]*3)


if __name__ == '__main__':
    unittest.main()
