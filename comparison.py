"""Compare classifiers on the same inputs and decision grid."""

import json
from time import perf_counter

from matplotlib.figure import Figure
import numpy as np

from datasets import csv_splits, generated_splits
from mlp import forward, mlp_train
from svm import fit_svm, linear, polynomial


def metrics(scores, labels, threshold):
    actual = labels == 1
    predicted = scores > threshold
    matrix = np.bincount(2 * actual + predicted, minlength=4).reshape(2, 2)
    return {"accuracy": float(np.mean(actual == predicted)),
            "confusion_matrix": matrix.tolist()}


def compare_dataset(splits, name, seed, output, overlap):
    features, labels = splits[0]
    test_features, test_labels = splits[-1]
    lower, upper = features.min(axis=0) - 0.5, features.max(axis=0) + 0.5
    xx, yy = np.meshgrid(*[np.linspace(a, b, 200) for a, b in zip(lower, upper)])
    grid = np.column_stack((xx.ravel(), yy.ravel()))

    mlp_runs = []
    for run_seed in range(seed, seed + 5):
        started = perf_counter()
        weights, _ = mlp_train(features, labels, 8, 0.3, 0.3, 500, run_seed)
        seconds = perf_counter() - started
        mlp_runs.append({"seed": run_seed, "training_seconds": seconds,
                         **metrics(forward(test_features, weights)[1], test_labels, 0.5)})
        if run_seed == seed:
            surface = forward(grid, weights)[1].reshape(xx.shape)
            weight_count = sum(weight.size for weight in weights)

    accuracies = [run["accuracy"] for run in mlp_runs]
    result = {"MLP": {"weight_count": weight_count, "epochs": 500,
                      "accuracy_mean": float(np.mean(accuracies)),
                      "accuracy_std": float(np.std(accuracies)),
                      "runs": mlp_runs}}
    models = [("Polynomial SMO (C=1)", polynomial, 1)] if overlap else [
        ("Linear SMO", linear, None), ("Polynomial SMO", polynomial, None)
    ]
    figure = Figure(figsize=(4.5 * (1 + len(models)), 4.3), layout="constrained")
    mlp_axis, *svm_axes = figure.subplots(1, 1 + len(models))
    filled = mlp_axis.contourf(xx, yy, surface, levels=np.linspace(0, 1, 17),
                               cmap="RdBu")
    mlp_axis.contour(xx, yy, surface, levels=[0.5], colors="black")
    figure.colorbar(filled, ax=mlp_axis, label="MLP output")
    mlp_axis.set_title(f"MLP (seed {seed})")
    for axis, (title, kernel, cap) in zip(svm_axes, models):
        started = perf_counter()
        fitted = fit_svm(features, labels, kernel, C=cap)
        seconds = perf_counter() - started
        result[title] = {
            **metrics(fitted.decision_function(test_features), test_labels, 0),
            "converged": fitted.converged, "kkt_gap": fitted.kkt_gap,
            "iterations": fitted.iterations, "support_vectors": len(fitted.support),
            "training_seconds": seconds,
        }
        scores = fitted.decision_function(grid).reshape(xx.shape)
        limit = max(float(np.max(np.abs(scores))), 1.)
        filled = axis.contourf(xx, yy, scores, levels=np.linspace(-limit, limit, 17),
                               cmap="RdBu")
        axis.contour(xx, yy, scores, levels=[-1, 0, 1], colors="black",
                     linestyles=["dashed", "solid", "dashed"])
        axis.scatter(*features[fitted.support].T, facecolors="none",
                     edgecolors="black", s=54, linewidths=0.8, zorder=4)
        figure.colorbar(filled, ax=axis, label="SVM decision value")
        axis.set_title(title if fitted.converged else f"{title} (not converged)")

    for axis in [mlp_axis, *svm_axes]:
        for label, color in [(-1, "#b2182b"), (1, "#2166ac")]:
            axis.scatter(*features[labels == label].T, c=color,
                         edgecolors="white", s=22, linewidths=0.45, zorder=3)
        axis.set(xlim=(lower[0], upper[0]), ylim=(lower[1], upper[1]),
                 xlabel="Standardized feature 1", ylabel="Standardized feature 2",
                 aspect="equal")
    figure.savefig(output / f"{name}-surfaces.png", dpi=150)
    return result


def run_comparison(seed, data_dir, output):
    output.mkdir(parents=True, exist_ok=False)
    if data_dir is None:
        datasets = [(name, generated_splits(name, seed), name == "overlap")
                    for name in ("xor", "rings", "overlap")]
    else:
        datasets = [
            (name, csv_splits(data_dir, name, seed), name == "iris_versicolor_virginica")
            for name in ("iris_setosa_versicolor", "xor", "rings", "iris_versicolor_virginica")
        ]
    results = {name: compare_dataset(splits, name, seed, output, overlap)
               for name, splits, overlap in datasets}
    report = {"seed": seed, "label_order": [-1, 1], "datasets": results}
    (output / "comparison.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"Wrote model comparison to {output}")
