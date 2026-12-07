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
