"""Run the generated-data benchmark on CPU."""

import argparse

from datasets import generated_splits


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["quick"])
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    for name in ("xor", "rings"):
        splits = generated_splits(name, args.seed)
        train, validation, test = (len(y) for _, y in splits)
        print(f"{name}: seed={args.seed}, train={train}, validation={validation}, test={test}")


if __name__ == "__main__":
    main()
