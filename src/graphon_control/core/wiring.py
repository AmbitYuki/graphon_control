"""Sparse random wiring and the degree-accuracy law (Theorem 2)."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import svds


def zeta(n: int, degree, c: float = 1.0):
    """zeta_n(D) = sqrt(2 (c+1) ln(2n) / D) + 4 (c+1) ln(2n) / (3 D)."""
    degree = np.asarray(degree, dtype=np.float64)
    log_term = (c + 1.0) * np.log(2.0 * n)
    return np.sqrt(2.0 * log_term / degree) + 4.0 * log_term / (3.0 * degree)


def failure_probability(n: int, layers: int, c: float = 1.0) -> float:
    return float(layers * n ** (-c))


def min_degree(n: int, target: float, constant: float = 1.0, c: float = 1.0) -> Optional[int]:
    """Smallest integer D <= n with constant * zeta_n(D) <= target; None if only dense wiring qualifies."""
    if constant * zeta(n, n, c) > target:
        return None
    lo, hi = 1, n
    while lo < hi:
        mid = (lo + hi) // 2
        if constant * zeta(n, mid, c) <= target:
            hi = mid
        else:
            lo = mid + 1
    return lo


@dataclass
class SparseWiring:
    """Sampled adjacency with E[A] = W; entries carry weight sgn(W)/rho."""

    matrix: sp.csr_matrix
    degree: float
    n: int

    def to_dense(self) -> np.ndarray:
        return self.matrix.toarray()

    @property
    def edges(self) -> int:
        return int(self.matrix.nnz)

    def apply(self, h: np.ndarray) -> np.ndarray:
        return self.matrix @ h / self.n


def sample_wiring(w: np.ndarray, degree: float, rng: np.random.Generator) -> SparseWiring:
    """Edge (i,j) present with probability rho |W_ij|, rho = D/n, with weight sgn(W_ij)/rho."""
    n = w.shape[-1]
    rho = min(1.0, degree / n)
    keep = rng.random(w.shape) < rho * np.abs(w)
    values = np.where(keep, np.sign(w) / rho, 0.0)
    return SparseWiring(sp.csr_matrix(values), float(degree), n)


def sample_dense_wiring(w: np.ndarray, degree: float, rng: np.random.Generator) -> np.ndarray:
    n = w.shape[-1]
    rho = min(1.0, degree / n)
    keep = rng.random(w.shape) < rho * np.abs(w)
    return np.where(keep, np.sign(w) / rho, 0.0)


def operator_error(w: np.ndarray, a) -> float:
    """(1/n) || A - W ||_2 of the centred wiring matrix."""
    z = (a.toarray() if sp.issparse(a) else a) - w
    n = w.shape[-1]
    if n <= 512:
        return float(np.linalg.norm(z, 2) / n)
    return float(svds(z, k=1, return_singular_vectors=False)[0] / n)


def calibrated_constant(errors: np.ndarray, n: int, degrees: np.ndarray, c: float = 1.0, quantile: float = 1.0) -> float:
    """Constant chat with chat * zeta_n(D) >= observed error at the given quantile over validation draws."""
    ratios = np.asarray(errors) / zeta(n, np.asarray(degrees), c)
    return float(np.quantile(ratios, quantile))
