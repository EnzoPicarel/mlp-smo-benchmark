import unittest

import numpy as np

from mlp import forward, gradients, mlp_train


class MLPTests(unittest.TestCase):
    def test_one_step(self):
        features = np.array([2., -1.])
        weights = (np.zeros((1, 3)), np.zeros(2))
        np.testing.assert_allclose(forward(features, weights)[1], 0.5)
        updated = tuple(weight - derivative for weight, derivative in
                        zip(weights, gradients(features, 0.9, weights)))
        np.testing.assert_array_equal(updated[0], weights[0])
        np.testing.assert_allclose(updated[1], [0.1, 0.05])
        np.testing.assert_allclose(forward(features, updated)[1],
                                   1 / (1 + np.exp(-0.125)))

    def test_gradients(self):
        rng = np.random.default_rng(41)
        features = rng.normal(size=2)
        weights = (rng.normal(size=(3, 3)), rng.normal(size=4))
        target = 0.9
        epsilon = 1e-5
        largest_error = 0.
        for weight, derivative in zip(weights, gradients(features, target, weights)):
            for index in np.ndindex(weight.shape):
                original = weight[index]
                weight[index] = original + epsilon
                plus = 0.5 * (forward(features, weights)[1] - target) ** 2
                weight[index] = original - epsilon
                minus = 0.5 * (forward(features, weights)[1] - target) ** 2
                weight[index] = original
                numeric = (plus - minus) / (2 * epsilon)
                relative = abs(numeric - derivative[index]) / max(
                    abs(numeric) + abs(derivative[index]), 1e-12
                )
                largest_error = max(largest_error, relative)
        self.assertLess(largest_error, 1e-6)

    def test_training_reduces_loss_and_repeats(self):
        features = np.array([[-2., 0.], [-1., 0.], [1., 0.], [2., 0.]])
        labels = np.array([-1, -1, 1, 1])
        weights, history = mlp_train(features, labels, 3, 0.5, 0.5, 200, 42)
        _, repeat_history = mlp_train(features, labels, 3, 0.5, 0.5, 200, 42)
        np.testing.assert_array_equal(history, repeat_history)
        self.assertLess(history[-1], history[0])
        np.testing.assert_array_equal(
            np.where(forward(features, weights)[1] > 0.5, 1, -1), labels
        )
