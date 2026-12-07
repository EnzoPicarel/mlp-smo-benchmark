"""Run the generated-data benchmark on CPU."""

import argparse

import numpy as np

from datasets import generated_splits
from mlp import forward, mlp_train


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["quick"])
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    for name in ("xor", "rings"):
        splits = generated_splits(name, args.seed)
        train, validation, test = (len(y) for _, y in splits)
        train_x, train_y = splits[0]
        test_x, test_y = splits[2]
        weights, history = mlp_train(train_x, train_y, 8, 0.5, 0.5, 250, args.seed)
        labels = np.where(forward(test_x, weights)[1] > 0.5, 1, -1)
        accuracy = np.mean(labels == test_y)
        print(f"{name}: seed={args.seed}, train={train}, validation={validation}, test={test}")
        print(f"  MLP: final training loss={history[-1]:.6f}, test accuracy={accuracy:.1%}")


if __name__ == "__main__":
    main()
