"""Run the generated-data benchmark on CPU."""

import argparse
from pathlib import Path

import numpy as np

from datasets import csv_splits, generated_splits
from mlp import forward, mlp_train


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["quick", "training-study", "compare", "hidden-space", "interpret"])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.mode == "training-study":
        from training_study import run_training_study

        run_training_study(args.seed, args.data_dir, args.output or Path("runs/training-study"))
        return
    if args.mode == "compare":
        from comparison import run_comparison

        run_comparison(args.seed, args.data_dir, args.output or Path("runs/comparison"))
        return
    if args.mode == "hidden-space":
        from hidden_space import run_hidden_space

        run_hidden_space(args.seed, args.data_dir, args.output or Path("runs/hidden-space"))
        return
    if args.mode == "interpret":
        from interpretation import run_interpretation

        run_interpretation(args.seed, args.data_dir, args.output or Path("runs/interpretation"))
        return
    for name in ("xor", "rings"):
        splits = (csv_splits(args.data_dir, name, args.seed) if args.data_dir
                  else generated_splits(name, args.seed))
        train, test = len(splits[0][1]), len(splits[-1][1])
        validation = len(splits[1][1]) if len(splits) == 3 else 0
        train_x, train_y = splits[0]
        test_x, test_y = splits[-1]
        weights, history = mlp_train(train_x, train_y, 8, 0.5, 0.5, 250, args.seed)
        labels = np.where(forward(test_x, weights)[1] > 0.5, 1, -1)
        accuracy = np.mean(labels == test_y)
        print(f"{name}: seed={args.seed}, train={train}, validation={validation}, test={test}")
        print(f"  MLP: final training loss={history[-1]:.6f}, test accuracy={accuracy:.1%}")


if __name__ == "__main__":
    main()
