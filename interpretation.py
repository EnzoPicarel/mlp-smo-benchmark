"""Inspect model capacity, extrapolation, and irrelevant features."""

from functools import partial
import json
from time import perf_counter

from matplotlib.figure import Figure
import numpy as np

from comparison import metrics
from datasets import csv_splits, generated_splits, scale_partitions
from hidden_space import quadratic_features
from mlp import forward, mlp_train
from svm import fit_svm, polynomial


def make_grid(features, expansion=1):
    lower, upper = features.min(axis=0), features.max(axis=0)
    middle = (lower + upper) / 2
    half_width = expansion * ((upper - lower) / 2 + 0.25)
    xx, yy = np.meshgrid(*(np.linspace(m - h, m + h, 180)
                           for m, h in zip(middle, half_width)))
    return xx, yy, np.column_stack((xx.ravel(), yy.ravel()))


def surface(axis, mesh, train, values, threshold, title):
    xx, yy, _ = mesh
    features, labels = train
    if threshold == 0.5:
        levels = np.linspace(0, 1, 17)
    else:
        limit = max(float(np.max(np.abs(values))), 1.)
        levels = np.linspace(-limit, limit, 17)
    contour = axis.contourf(xx, yy, values.reshape(xx.shape), levels=levels, cmap="RdBu")
    axis.contour(xx, yy, values.reshape(xx.shape), levels=[threshold], colors="black")
    axis.scatter(*features.T, c=np.where(labels == 1, "#2166ac", "#b2182b"),
                 edgecolors="white", linewidths=0.4, s=18)
    axis.set(title=title, xlabel="Standardized feature 1", ylabel="Standardized feature 2",
             aspect="equal", xlim=(xx.min(), xx.max()), ylim=(yy.min(), yy.max()))
    return contour


def fit_pair(train, test, seed):
    started = perf_counter()
    weights, _ = mlp_train(*train, 8, 0.3, 0.3, 500, seed)
    mlp_seconds = perf_counter() - started
    started = perf_counter()
    svm = fit_svm(*train, polynomial)
    svm_seconds = perf_counter() - started
    return weights, svm, {
        "MLP": {"epochs": 500, "training_seconds": mlp_seconds,
                **metrics(forward(test[0], weights)[1], test[1], 0.5)},
        "Polynomial SMO": {"iterations": svm.iterations, "converged": svm.converged,
                           "training_seconds": svm_seconds, "support_vectors": len(svm.support),
                           "kkt_gap": svm.kkt_gap,
                           **metrics(svm.decision_function(test[0]), test[1], 0)},
    }


def plot_extrapolation(name, train, weights, svm, path):
    figure = Figure(figsize=(10, 8), layout="constrained")
    axes = figure.subplots(2, 2)
    for row, expansion in zip(axes, (1, 3)):
        mesh = make_grid(train[0], expansion)
        grid = mesh[2]
        mlp_scores = forward(grid, weights)[1]
        for axis, scores, threshold, title in [
            (row[0], mlp_scores, 0.5, "MLP"), (row[1], svm.decision_function(grid), 0, "Quadratic SMO")
        ]:
            suffix = "local view" if expansion == 1 else "expanded view"
            filled = surface(axis, mesh, train, scores, threshold, f"{title}, {suffix}")
            figure.colorbar(filled, ax=axis)
        if expansion == 1:
            xx, yy, _ = mesh
            for bias, x_weight, y_weight in weights[0]:
                row[0].contour(xx, yy, bias + x_weight * xx + y_weight * yy,
                               levels=[0], colors="#333333", linestyles="dotted",
                               linewidths=0.9)
    figure.suptitle(f"{name.title()} decision surfaces")
    figure.savefig(path, dpi=150)

    coefficients = svm.coefficients @ quadratic_features(svm.vectors)
    bias, x, y, xx, xy, yy = coefficients
    return dict(constant=float(bias + svm.intercept), x=float(np.sqrt(2) * x),
                y=float(np.sqrt(2) * y), x_squared=float(xx),
                xy=float(np.sqrt(2) * xy), y_squared=float(yy))


def rings_capacity(train, test, seed, path):
    figure = Figure(figsize=(15, 8), layout="constrained")
    axes = figure.subplots(2, 4)
    mesh = make_grid(train[0])
    result = {}
    for width, axis in zip((2, 3, 4, 16), axes[0]):
        weights, _ = mlp_train(*train, width, 0.3, 0.3, 3000, seed)
        surface(axis, mesh, train, forward(mesh[2], weights)[1], 0.5, f"MLP, width {width}")
        result[f"mlp_{width}"] = {
            "train": metrics(forward(train[0], weights)[1], train[1], 0.5),
            "test": metrics(forward(test[0], weights)[1], test[1], 0.5),
        }
    for degree, axis in zip((1, 2, 3, 4), axes[1]):
        svm = fit_svm(*train, partial(polynomial, degree=degree))
        suffix = "" if svm.converged else " (not converged)"
        surface(axis, mesh, train, svm.decision_function(mesh[2]), 0, f"Degree {degree}{suffix}")
        result[f"svm_{degree}"] = {
            "converged": svm.converged,
            "train": metrics(svm.decision_function(train[0]), train[1], 0),
            "test": metrics(svm.decision_function(test[0]), test[1], 0),
        }
    figure.savefig(path, dpi=150)
    return result


def noise_experiment(train, test, seed, path):
    rng = np.random.default_rng(seed)
    noisy = scale_partitions(*[
        (np.column_stack((features, rng.uniform(-1, 1, (len(labels), 8)))), labels)
        for features, labels in (train, test)
    ])
    weights, svm, result = fit_pair(*noisy, seed)
    figure = Figure(figsize=(10, 8), layout="constrained")
    axes = figure.subplots(2, 2)
    projected_train = noisy[0][0][:, :2], noisy[0][1]
    mesh = make_grid(projected_train[0])
    points = np.column_stack((mesh[2], np.zeros((len(mesh[2]), 8))))
    noisy_test, labels = noisy[1]
    for column, name, threshold, scores, held_out in [
        (0, "MLP", 0.5, forward(points, weights)[1], forward(noisy_test, weights)[1]),
        (1, "Quadratic SMO", 0, svm.decision_function(points), svm.decision_function(noisy_test)),
    ]:
        surface(axes[0, column], mesh, projected_train, scores, threshold, f"{name}, zero-noise slice")
        edges = np.histogram_bin_edges(held_out, bins=18)
        for label, color in [(-1, "#b2182b"), (1, "#2166ac")]:
            axes[1, column].hist(held_out[labels == label], bins=edges, color=color,
                                 alpha=0.55, label=str(label))
        axes[1, column].axvline(threshold, color="black", linestyle="dashed")
        axes[1, column].set(xlabel="Test decision score", ylabel="Count")
        axes[1, column].legend(title="Class")
    figure.savefig(path, dpi=150)
    return result


def run_interpretation(seed, data_dir, output):
    output.mkdir(parents=True)
    results = {"seed": seed, "datasets": {}}
    for name in ("xor", "rings"):
        splits = (generated_splits(name, seed) if data_dir is None
                  else csv_splits(data_dir, name, seed))
        train, test = splits[0], splits[-1]
        weights, svm, values = fit_pair(train, test, seed)
        values["quadratic_boundary"] = plot_extrapolation(
            name, train, weights, svm, output / f"{name}-extrapolation.png"
        )
        if name == "rings":
            values["capacity"] = rings_capacity(train, test, seed, output / "rings-capacity.png")
            values["eight_noise_features"] = noise_experiment(
                train, test, seed + 2, output / "rings-noise.png"
            )
            values["noise_seed"] = seed + 2
        results["datasets"][name] = values
    (output / "interpretation.json").write_text(json.dumps(results, indent=2) + "\n")
    print(f"Wrote interpretation results to {output}")
