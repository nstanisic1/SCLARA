"""Checks local-mode acceptance in crossed sensitivity fits."""

import unittest
import numpy as np
from scipy.optimize import brentq
from analysis.model import LabelMixture
from analysis.fit_medieval_comparison import conditional_mode_diagnostics, reweight_models


class WeightedModes(unittest.TestCase):
    def test_stationary_saddle_is_rejected(self):
        counts = np.r_[np.ones(100, int), np.full(10, 2, int)]
        x = np.vstack([np.column_stack([np.ones(100), np.zeros(100)]),
                       np.tile([[1., -3.], [1., 3.]], (10, 1))])
        y = np.r_[np.zeros(100, int), np.ones(10, int)]
        model = LabelMixture(x, y, counts, [2., 1.], 2)
        point = np.array([brentq(lambda a: model.evaluate(np.array([a, 0.]))[1][0],
                                 -10, 0, xtol=1e-14), 0.])
        diagnostic = conditional_mode_diagnostics(model, point)
        self.assertLess(diagnostic['maximum_absolute_gradient'], 1e-5)
        self.assertLess(diagnostic['minimum_curvature'], 0)
        self.assertFalse(diagnostic['accepted'])
        with self.assertRaisesRegex(ValueError, 'attempts=399'):
            reweight_models(LabelMixture, y, counts, 2, [1, 0],
                            np.zeros(len(y), int), np.zeros(len(y), int),
                            {'direct': (x, [2., 1.], ['direct'])}, {'direct': point})

    def test_finite_minimum_and_nonfinite_point(self):
        model = LabelMixture(np.ones((4, 1)), np.array([0, 0, 1, 1]),
                             np.ones(4, int), [2.], 2)
        accepted = conditional_mode_diagnostics(model, np.zeros(1))
        self.assertTrue(accepted['accepted'])
        self.assertGreater(accepted['minimum_curvature'], 0)
        self.assertFalse(conditional_mode_diagnostics(model, [np.nan])['accepted'])


if __name__ == '__main__':
    unittest.main()
