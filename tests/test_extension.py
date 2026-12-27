import unittest

import numpy as np

from training.compare import audit, logistic


class ExtensionTest(unittest.TestCase):
    def test_position_bias_and_ties(self):
        result = audit([(1,-1), (1,1), (0,1)], np.array([1,1,-1]))
        self.assertEqual(result["order_consistent"], 1)
        self.assertEqual(result["raw_tie"], 1)
        self.assertEqual(result["reversed_choice"], 1)
        self.assertEqual(result["balanced_ties"], 1)
        self.assertAlmostEqual(result["balanced"], 2.5/3)

    def test_reward_model_swapped_options(self):
        x = np.array([[1.,0.], [-1.,0.]])
        w = logistic(x, np.zeros(2), np.array([1.,-1.]), 23)
        self.assertGreater(w[0], 0.)
        self.assertEqual(w[1], 0.)
        np.testing.assert_allclose(w, logistic(-x, np.zeros(2), np.array([-1.,1.]), 23))
