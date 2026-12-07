"""Run capacity and validation-checkpoint experiments."""

import json

from matplotlib.figure import Figure
import numpy as np

from datasets import csv_splits, generated_splits
from mlp import forward, mlp_train


def evaluate(split, weights):
    features, labels = split
    _, outputs = forward(features, weights)
    wrong = (outputs > 0.5) != (labels == 1)
    targets = np.where(labels == 1, 0.9, 0.1)
    return outputs, wrong, float(np.mean(0.5 * (outputs - targets) ** 2))


def test_metrics(split, weights):
    _, wrong, loss = evaluate(split, weights)
    actual = split[1] == 1
    predicted = actual ^ wrong
    confusion = np.bincount(2 * actual + predicted, minlength=4).reshape(2, 2)
    return {"accuracy": float(1 - wrong.mean()), "loss": loss,
            "confusion_matrix": confusion.tolist()}


def capacity_study(splits, seed, directory):
    train, test = splits[0], splits[-1]
    figure = Figure(figsize=(9, 6), layout="constrained")
    results = {}
    for width, axis in zip((2, 4, 8, 16), figure.subplots(2, 2).flat):
        errors = []

        def observe(epoch, weights):
            errors.append([evaluate(split, weights)[1].mean() for split in (train, test)])

        weights, _ = mlp_train(*train, width, 0.3, 0.3, 1000, seed, observe=observe)
        axis.plot(range(1, 1001), errors, label=["Train", "Test"])
        axis.set(title=f"{width} hidden units", xlabel="Epoch", ylabel="Misclassification rate",
                 ylim=(0, 1))
        axis.legend()
        results[str(width)] = test_metrics(test, weights)
    figure.savefig(directory / "xor-capacity.png", dpi=150)

    repeat = {str(seed): results["2"]}
    for run_seed in range(seed + 1, seed + 5):
        weights, _ = mlp_train(*train, 2, 0.3, 0.3, 1000, run_seed)
        repeat[str(run_seed)] = test_metrics(test, weights)
    return {"widths": results, "width_2_runs": repeat,
            "width_2_at_least_95_percent": sum(run["accuracy"] >= 0.95 for run in repeat.values())}


def early_stopping_study(splits, seed, directory):
    train, validation, test = splits
    validation_loss = []
    best_loss = float("inf")
    best_epoch = 0
    best_weights = None

    def observe(epoch, weights):
        nonlocal best_loss, best_epoch, best_weights
        loss = evaluate(validation, weights)[2]
        validation_loss.append(loss)
        if loss < best_loss:
            best_loss, best_epoch = loss, epoch
            best_weights = tuple(weight.copy() for weight in weights)

    final, train_loss = mlp_train(*train, 16, 0.3, 0.3, 3000, seed, observe=observe)
    epochs = range(1, len(train_loss) + 1)
    figure = Figure(figsize=(8, 4), layout="constrained")
    axis = figure.subplots()
    axis.plot(epochs, train_loss, label="Train")
    axis.plot(epochs, validation_loss, label="Validation")
    axis.scatter(best_epoch, best_loss, label=f"Best validation epoch ({best_epoch})", zorder=3)
    axis.set(xlabel="Epoch", ylabel="Mean half squared error")
    axis.legend()
    figure.savefig(directory / "validation-loss.png", dpi=150)
    return {"best_epoch": best_epoch, "best_validation_loss": best_loss,
            "final_validation_loss": validation_loss[-1],
            "best_checkpoint": test_metrics(test, best_weights),
            "final_checkpoint": test_metrics(test, final)}


def run_training_study(seed, data_dir, output):
    output.mkdir(parents=True, exist_ok=False)
    if data_dir is None:
        xor = generated_splits("xor", seed)
        overlap = generated_splits("overlap", seed)
    else:
        xor = csv_splits(data_dir, "xor", seed)
        overlap = csv_splits(data_dir, "iris_versicolor_virginica", seed)
    results = {
        "seed": seed, "data": "generated" if data_dir is None else "local_csv",
        "label_order": [-1, 1], "learning_rate": 0.3, "momentum": 0.3,
        "xor_epochs": 1000, "overlap_epochs": 3000,
        "xor": capacity_study(xor, seed, output),
        "overlap": early_stopping_study(overlap, seed, output),
    }
    (output / "training-study.json").write_text(json.dumps(results, indent=2) + "\n")
    print(f"Wrote training study to {output}")
