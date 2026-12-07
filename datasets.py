"""Deterministic binary datasets and shared feature preprocessing."""

import numpy as np


def generated_data(name, seed, per_class=100):
    rng = np.random.default_rng(seed)
    labels = np.repeat([-1, 1], per_class)
    if name == "xor":
        magnitude = rng.uniform(0.25, 1.5, (len(labels), 2))
        first_sign = rng.choice([-1, 1], len(labels))
        signs = np.column_stack((first_sign, -labels * first_sign))
        return magnitude * signs, labels
    if name == "rings":
        angles = rng.uniform(0, 2 * np.pi, len(labels))
        radius = np.where(labels == -1, 0.55, 1.25)
        radius += rng.uniform(-0.12, 0.12, len(labels))
        return radius[:, None] * np.column_stack((np.cos(angles), np.sin(angles))), labels
    if name == "overlap":
        features = rng.normal(size=(len(labels), 2))
        features[:, 0] += 0.65 * labels
        return features, labels
    raise ValueError(f"Unknown generated dataset: {name}")


def stratified_indices(labels, seed):
    """Return disjoint training, validation, and test indices."""
    rng = np.random.default_rng(seed)
    parts = [[], [], []]
    for label in np.unique(labels):
        indices = rng.permutation(np.flatnonzero(labels == label))
        train_end = len(indices) * 3 // 5
        validation_end = len(indices) * 4 // 5
        for part, chunk in zip(parts, np.split(indices, [train_end, validation_end])):
            part.extend(chunk)
    return tuple(rng.permutation(part) for part in parts)


def standardize(train, *held_out):
    """Apply the feature transform fitted on the training partition."""
    mean = train.mean(axis=0)
    scale = train.std(axis=0)
    scale = np.where(scale == 0, 1, scale)
    return tuple((features - mean) / scale for features in (train, *held_out))


def generated_splits(name, seed):
    features, labels = generated_data(name, seed)
    indices = stratified_indices(labels, seed + 1)
    transformed = standardize(*(features[index] for index in indices))
    return tuple((x, labels[index]) for x, index in zip(transformed, indices))


def load_csv(path):
    """Read numeric features followed by a binary y column."""
    with open(path, encoding="utf-8") as source:
        header = source.readline().strip().split(",")
        if len(header) < 2 or header[-1] != "y":
            raise ValueError(f"{path}: expected feature columns followed by y")
        data = np.loadtxt(source, delimiter=",", ndmin=2)
    if data.shape[1] != len(header) or not np.isfinite(data).all():
        raise ValueError(f"{path}: invalid numeric data or column count")
    if not np.isin(data[:, -1], [-1, 1]).all():
        raise ValueError(f"{path}: labels must be -1 or 1")
    return data[:, :-1], data[:, -1].astype(int)


def scale_partitions(*partitions):
    features = standardize(*(x for x, _ in partitions))
    return tuple((x, y) for x, (_, y) in zip(features, partitions))


def csv_splits(directory, name, seed):
    """Preserve supplied train/test files or split a single unsplit CSV."""
    unsplit = directory / f"{name}.csv"
    if unsplit.exists():
        features, labels = load_csv(unsplit)
        indices = stratified_indices(labels, seed)
        return scale_partitions(*((features[i], labels[i]) for i in indices))
    return scale_partitions(
        load_csv(directory / f"{name}_train.csv"),
        load_csv(directory / f"{name}_test.csv"),
    )
