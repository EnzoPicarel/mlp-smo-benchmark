"""Visualize the learned three-dimensional representation of concentric rings."""

import json

from matplotlib.figure import Figure
import numpy as np

from comparison import metrics
from datasets import csv_splits, generated_splits
from mlp import forward, mlp_train
from svm import fit_svm, polynomial


def quadratic_features(features):
    """Explicit feature map for the degree-two kernel (1 + x·z)^2."""
    x, y = features.T
    root_two = np.sqrt(2)
    return np.column_stack((np.ones_like(x), root_two * x, root_two * y,
                            x ** 2, root_two * x * y, y ** 2))


def plot_hidden_space(hidden, labels, output_weights, path):
    figure = Figure(figsize=(7, 6), layout="constrained")
    axis = figure.add_subplot(projection="3d")
    for label, color in [(-1, "#b2182b"), (1, "#2166ac")]:
        axis.scatter(*hidden[labels == label].T, c=color, label=str(label), s=20)

    bias, *normal = output_weights
    normal = np.asarray(normal)
    solved = int(np.argmax(np.abs(normal)))
    if normal[solved] != 0:
        first, second = [index for index in range(3) if index != solved]
        a, b = np.meshgrid(np.linspace(0, 1, 81), np.linspace(0, 1, 81))
        c = -(bias + normal[first] * a + normal[second] * b) / normal[solved]
        plane = [None, None, None]
        plane[first], plane[second] = a, b
        plane[solved] = np.where((c >= 0) & (c <= 1), c, np.nan)
        axis.plot_surface(*plane, color="#555555", alpha=0.23, shade=False)
    axis.set(xlim=(0, 1), ylim=(0, 1), zlim=(0, 1), xlabel="Hidden activation 1",
             ylabel="Hidden activation 2", zlabel="Hidden activation 3",
             title="Rings in the learned feature space")
    axis.legend(title="Class")
    figure.savefig(path, dpi=170)


def run_hidden_space(seed, data_dir, output):
    splits = (generated_splits("rings", seed) if data_dir is None
              else csv_splits(data_dir, "rings", seed))
    train, test = splits[0], splits[-1]
    weights, _ = mlp_train(*train, 3, 0.3, 0.3, 3000, seed)
    hidden, train_scores = forward(train[0], weights)
    test_scores = forward(test[0], weights)[1]
    kernel_model = fit_svm(*train, polynomial)
    feature_weights = kernel_model.coefficients @ quadratic_features(kernel_model.vectors)
    fixed_scores = quadratic_features(test[0]) @ feature_weights + kernel_model.intercept
    np.testing.assert_allclose(fixed_scores, kernel_model.decision_function(test[0]),
                               atol=1e-10)
    output.mkdir(parents=True)
    plot_hidden_space(hidden, train[1], weights[1], output / "hidden-feature-space.png")
    result = {
        "seed": seed, "epochs": 3000, "hidden_units": 3,
        "plane": {"bias": float(weights[1][0]), "normal": weights[1][1:].tolist()},
        "train": metrics(train_scores, train[1], 0.5),
        "test": metrics(test_scores, test[1], 0.5),
        "fixed_quadratic_test": metrics(fixed_scores, test[1], 0),
        "fixed_quadratic_converged": kernel_model.converged,
    }
    (output / "hidden-feature-space.json").write_text(json.dumps(result, indent=2) + "\n")
    print(f"Wrote hidden feature space to {output}")
