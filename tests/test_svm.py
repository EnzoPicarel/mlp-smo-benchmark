import unittest

import numpy as np

from svm import fit_svm, linear, polynomial


class SVMTests(unittest.TestCase):
    def test_linear_margin(self):
        features = np.array([[-2.], [-1.], [1.], [2.]])
        labels = np.array([-1, -1, 1, 1])
        model = fit_svm(features, labels, linear)
        self.assertTrue(model.converged)
        np.testing.assert_array_equal(model.support, [1, 2])
        np.testing.assert_allclose(model.decision_function(features), features[:, 0])
        self.assertAlmostEqual(model.coefficients.sum(), 0)

    def test_xor_needs_polynomial_features(self):
        features = np.array([[-1., -1.], [-1., 1.], [1., -1.], [1., 1.]])
        labels = np.array([-1, 1, 1, -1])
        model = fit_svm(features, labels, polynomial)
        self.assertTrue(model.converged)
        np.testing.assert_array_equal(np.sign(model.decision_function(features)), labels)
        self.assertFalse(fit_svm(features, labels, linear, max_updates=50).converged)

    def test_box_constraint_for_conflicting_points(self):
        features = np.zeros((2, 1))
        labels = np.array([-1, 1])
        self.assertFalse(fit_svm(features, labels, linear).converged)
        model = fit_svm(features, labels, linear, C=1)
        self.assertTrue(model.converged)
        np.testing.assert_allclose(model.coefficients, [-1, 1])
