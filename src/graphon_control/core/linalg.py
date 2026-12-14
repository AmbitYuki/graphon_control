"""Spectral quantities used by the certificates."""
from __future__ import annotations

from typing import Tuple

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import splu


def spectral_norm(a: np.ndarray, iters: int = 50, exact: bool = True) -> float:
    if exact or min(a.shape) <= 256:
        return float(np.linalg.norm(a, 2))
    rng = np.random.default_rng(0)
    v = rng.normal(size=a.shape[1])
    for _ in range(iters):
        v = a.T @ (a @ v)
        v /= np.linalg.norm(v) + 1e-300
    return float(np.linalg.norm(a @ v))


def smin(z: complex, m: np.ndarray) -> float:
    return float(np.linalg.svd(z * np.eye(m.shape[0]) - m, compute_uv=False)[-1])


def smin_with_vectors(z: complex, m: np.ndarray) -> Tuple[float, np.ndarray, np.ndarray]:
    u, s, vh = np.linalg.svd(z * np.eye(m.shape[0]) - m)
    return float(s[-1]), u[:, -1], vh[-1].conj()


def smin_gradient(z: complex, m: np.ndarray) -> Tuple[float, np.ndarray]:
    """sigma_min(zI - M) and its gradient with respect to the real matrix M: -Re(conj(u) v^T)."""
    s, u, v = smin_with_vectors(z, m)
    return s, -np.real(np.outer(u.conj(), v))


def contour_points(theta: float, count: int) -> np.ndarray:
    return theta * np.exp(2j * np.pi * np.arange(count) / count)


def contour_smin(m: np.ndarray, theta: float, count: int) -> Tuple[float, complex]:
    best, arg = np.inf, theta
    for z in contour_points(theta, count):
        s = smin(z, m)
        if s < best:
            best, arg = s, z
    return float(best), arg


def smin_inverse_iteration(z: complex, m: sp.spmatrix, iters: int = 60, seed: int = 0) -> float:
    """sigma_min(zI - M) = 1 / ||(zI - M)^{-1}||_2 by power iteration on the sparse LU factors."""
    n = m.shape[0]
    a = (z * sp.identity(n, dtype=complex, format="csc") - m).tocsc()
    lu_a = splu(a)
    lu_ah = splu(a.conj().T.tocsc())
    rng = np.random.default_rng(seed)
    v = rng.normal(size=n) + 1j * rng.normal(size=n)
    v /= np.linalg.norm(v)
    est = 0.0
    for _ in range(iters):
        w = lu_a.solve(v)
        w = lu_ah.solve(w)
        est = np.linalg.norm(w)
        v = w / est
    return float(1.0 / np.sqrt(est))


def block_circulant_symbols(first_block_row: np.ndarray, ks: np.ndarray) -> np.ndarray:
    """Symbols sum_j B_j exp(-2 pi i k j / n) of a block-circulant matrix with blocks B_0..B_{n-1}."""
    n = first_block_row.shape[0]
    phase = np.exp(-2j * np.pi * np.outer(ks, np.arange(n)) / n)
    return np.einsum("kj,jab->kab", phase, first_block_row)
