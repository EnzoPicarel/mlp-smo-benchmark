<div align="center">
  <h3>MLP vs. SMO Benchmark</h3>

  <p>
    A comparison of <strong>NumPy backpropagation</strong> and
    <strong>kernel SVMs</strong> through decision surfaces and repeatable experiments.
    <br />
    <a href="#-getting-started"><strong>Quick Start »</strong></a>
  </p>

  <p>
    <img alt="Python" src="https://img.shields.io/badge/Python-3776AB?style=flat&amp;logo=python&amp;logoColor=white">
    <img alt="NumPy" src="https://img.shields.io/badge/NumPy-013243?style=flat&amp;logo=numpy&amp;logoColor=white">
    <img alt="Matplotlib" src="https://img.shields.io/badge/Matplotlib-087F8C?style=flat">
  </p>
</div>

## 🔍 About The Project

This benchmark is designed to compare a multilayer perceptron with linear and
polynomial support vector machines on binary classification problems. XOR and
concentric rings make the differences in decision boundaries visible. An
overlapping dataset provides a comparison of early stopping and soft margins.

## 🛠 Built With

- **Python and NumPy** for model training and evaluation.
- **Matplotlib** for decision surfaces and learning curves.

## 📐 Architecture

- **Data preparation** uses fixed seeds and training-set scaling shared across models.
- **MLP training** uses sigmoid units and stochastic backpropagation with momentum.
- **SVM training** uses sequential minimal optimization (SMO) for hard-margin comparisons and records convergence.
- **Evaluation** measures test accuracy, training time, model size, and variability across seeds.

<!-- Add a file tree after the entry points and output directories are implemented. -->

## 🚀 Getting Started

The CPU quick run generates XOR and rings data locally, trains an MLP on
each dataset, and reports split sizes, final training loss, and test
accuracy. Use `--seed` to repeat it with a different seed.

```sh
git clone https://github.com/EnzoPicarel/mlp-smo-benchmark.git
cd mlp-smo-benchmark
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python main.py quick
```

## ⚡ Execution

Pass `--data-dir /path/to/csvs` to the quick run to use local XOR and rings
data. Provide `xor_train.csv` and `xor_test.csv`, and the corresponding
`rings` files, to preserve an existing split. A single `xor.csv` or
`rings.csv` instead uses a seeded stratified split. Each CSV has a header
with numeric feature columns followed by `y` (−1 or 1).

```sh
python main.py training-study --output runs/training-study
```

The training study writes XOR learning curves, a validation-loss plot, and a
JSON report with test confusion matrices. For the local CSV version, supply
the XOR data and an unsplit `iris_versicolor_virginica.csv` via `--data-dir`.
Compare the MLP with linear and polynomial hard-margin SVMs, and with a
soft-margin polynomial SVM on overlapping data:

```sh
python main.py compare --output runs/comparison
```

The comparison writes decision-surface figures and a JSON report with
accuracy, confusion matrices, training time, and model sizes. Add
`--data-dir` to run on local CSVs, including train/test
`iris_setosa_versicolor` files.

Plot the three learned sigmoid activations for rings and the output
unit's separating plane:

```sh
python main.py hidden-space --output runs/hidden-space
```

The plane is linear in the hidden activations. The MLP learns the feature
map from the labels, while the degree-two SVM uses a fixed map of linear
and quadratic monomials and learns the separator. With two sigmoid units
in two-dimensional input space, a line along which one activation stays
fixed makes the output logit monotone along that line. A positive region
through a point on that line therefore extends to infinity in at least
one direction. The same argument applies to the negative region, ruling
out a bounded inner class region for ideal concentric rings.

Inspect hidden-unit lines, quadratic boundaries, rings capacity, and the
effect of adding eight irrelevant features:

```sh
python main.py interpret --output runs/interpretation
```

The interpretation report includes the quadratic coefficients and the
test results with and without extra features. The zero-noise slice holds
those features at their training means. The histograms show scores for
the actual held-out examples.

Choose a fresh output directory for each run.

## 📊 Results

<!-- Add a measured comparison table and a representative decision-surface
figure. Document the split, seed count, and units used in the table. -->

## 🧪 Tests

Run the one-step, finite-difference, and deterministic training checks:

```sh
python -m unittest discover -s tests -v
```

## 👥 Author

- **Enzo Picarel**
