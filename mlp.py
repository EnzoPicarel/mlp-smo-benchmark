"""Single-hidden-layer sigmoid network trained with stochastic momentum."""

import numpy as np


def sigmoid(values):
    return np.exp(-np.logaddexp(0, -values))


def forward(features, weights):
    hidden_weights, output_weights = weights
    hidden = sigmoid(features @ hidden_weights[:, 1:].T + hidden_weights[:, 0])
    output = sigmoid(hidden @ output_weights[1:] + output_weights[0])
    return hidden, output


def gradients(features, target, weights):
    """Return gradients of half squared error for one example."""
    hidden, output = forward(features, weights)
    output_delta = (output - target) * output * (1 - output)
    hidden_delta = output_delta * weights[1][1:] * hidden * (1 - hidden)
    return (
        np.outer(hidden_delta, np.r_[1, features]),
        output_delta * np.r_[1, hidden],
    )


def mlp_train(X, y, H, eta, alpha, epochs, seed, *, observe=None):
    """Return bias-first weights and the mean training loss after each epoch."""
    rng = np.random.default_rng(seed)
    weights = (rng.uniform(-0.5, 0.5, (H, X.shape[1] + 1)),
               rng.uniform(-0.5, 0.5, H + 1))
    velocity = tuple(np.zeros_like(weight) for weight in weights)
    targets = np.where(y == 1, 0.9, 0.1)
    history = np.empty(epochs)

    for epoch in range(epochs):
        for index in rng.permutation(len(X)):
            gradient = gradients(X[index], targets[index], weights)
            for weight, step, derivative in zip(weights, velocity, gradient):
                step *= alpha
                step -= eta * derivative
                weight += step
        _, output = forward(X, weights)
        history[epoch] = np.mean(0.5 * (output - targets) ** 2)
        if observe is not None:
            observe(epoch + 1, weights)
    return weights, history
