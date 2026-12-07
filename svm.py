"""Kernel SVMs fitted by sequential minimal optimization."""

from dataclasses import dataclass

import numpy as np


def linear(a, b):
    return a @ b.T


def polynomial(a, b, degree=2):
    return (1 + a @ b.T) ** degree


@dataclass
class SVM:
    vectors: np.ndarray
    coefficients: np.ndarray
    intercept: float
    kernel: object
    support: np.ndarray
    iterations: int
    kkt_gap: float
    converged: bool

    def decision_function(self, features):
        return self.kernel(features, self.vectors) @ self.coefficients + self.intercept


def fit_svm(features, labels, kernel, *, tolerance=1e-3, max_updates=5000, C=None):
    """Optimize the dual using pair updates that preserve its equality constraint."""
    gram = kernel(features, features)
    beta = np.zeros(len(labels))  # Signed dual coefficients, y_i * alpha_i.
    cap = np.inf if C is None else C
    lower = np.where(labels == 1, 0., -cap)
    upper = np.where(labels == 1, cap, 0.)
    updates = 0
    while True:
        # Recompute the gradient so the reported KKT gap uses the final coefficients.
        gradient = labels - gram @ beta
        increase = upper - beta
        decrease = beta - lower
        i = np.argmax(np.where(increase > 1e-10, gradient, -np.inf))
        j = np.argmin(np.where(decrease > 1e-10, gradient, np.inf))
        gap = float(gradient[i] - gradient[j])
        if gap <= tolerance or updates == max_updates:
            break

        curvature = gram[i, i] + gram[j, j] - 2 * gram[i, j]
        bound = min(increase[i], decrease[j])
        step = min(gap / curvature, bound) if curvature > 1e-12 else bound
        if not np.isfinite(step):
            break  # The dual is unbounded along this direction.
        beta[i] += step
        beta[j] -= step
        updates += 1

    support = np.flatnonzero(np.abs(beta) > 1e-10)
    intercept = float((gradient[i] + gradient[j]) / 2)
    return SVM(features[support], beta[support], intercept, kernel, support,
               updates, gap, gap <= tolerance)
