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

This benchmark compares a multilayer perceptron with linear and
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

```text
├── main.py                  # Command-line entry point
├── datasets.py              # Generated data, CSV inputs, splits, and scaling
├── mlp.py, svm.py           # Model training and inference
├── training_study.py        # Capacity across seeds and early stopping
├── comparison.py            # Shared-grid plots and test metrics
├── hidden_space.py          # Three-dimensional hidden activations
├── interpretation.py        # Extrapolation and irrelevant-feature experiments
├── figures/                 # Representative generated-data figure
└── tests/                   # Backpropagation and SMO checks
```

## 🚀 Getting Started

The documented runs were verified with Python 3.12. The CPU quick run generates XOR and rings data locally, trains an MLP on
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

| Generated dataset | MLP test accuracy (mean ± SD) | Linear hard-margin SMO | Quadratic SMO |
| --- | ---: | ---: | ---: |
| XOR | 100.0% ± 0.0 pp | 42.5% (unconverged) | 100.0% (hard margin) |
| Rings | 100.0% ± 0.0 pp | 45.0% (unconverged) | 100.0% (hard margin) |
| Overlapping clusters | 73.0% ± 1.0 pp | — | 72.5% (soft margin, C = 1) |

Each row uses 120 training, 40 validation, and 40 test examples generated
with data seed 42. The MLP standard deviation is in percentage points
across initialization and shuffle seeds 42–46 on the same split. The linear
hard-margin solver reached the 5,000-update cap on XOR and rings. Its
reported accuracy describes the last iterate.

![Decision surfaces on generated rings for an MLP, linear SMO, and quadratic SMO](figures/rings-surfaces.png)

The MLP and quadratic SVM form closed boundaries around the inner ring.
Contours show the MLP threshold of 0.5 and the SVM boundaries at zero.
Dashed SVM contours mark decision values of ±1. Circles indicate support
vectors for the converged model and nonzero dual coefficients for the
unconverged iterate.

## 🧪 Tests

Run the backpropagation, deterministic training, and SMO convergence checks:

```sh
python -m unittest discover -s tests -v
```

## 👥 Author

- **Enzo Picarel**
