"""Physical coupling kernels K and learned graphon kernels W (Eq. kernel)."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np

from ..nn import ops
from .roles import RoleSpace


@dataclass(frozen=True)
class CouplingKernel:
    """Radial coupling K(x,y) = profile(d(x,y)) with K(x,x)=1 and explicit Lipschitz constant."""

    kind: str
    width: float

    @property
    def k_max(self) -> float:
        return 1.0

    @property
    def lipschitz(self) -> float:
        if self.kind == "exponential":
            return 1.0 / self.width
        if self.kind == "hat":
            return 1.0 / self.width
        if self.kind == "gaussian":
            return float(np.exp(-0.5) / self.width)
        if self.kind == "cosine":
            return float(np.pi / (2.0 * self.width))
        raise ValueError(self.kind)

    def profile(self, d: np.ndarray) -> np.ndarray:
        w = self.width
        if self.kind == "exponential":
            return np.exp(-d / w)
        if self.kind == "hat":
            return np.maximum(0.0, 1.0 - d / w)
        if self.kind == "gaussian":
            return np.exp(-0.5 * (d / w) ** 2)
        if self.kind == "cosine":
            return np.where(d < w, 0.5 * (1.0 + np.cos(np.pi * np.minimum(d, w) / w)), 0.0)
        raise ValueError(self.kind)

    def matrix(self, space: RoleSpace, x: np.ndarray, y: np.ndarray = None) -> np.ndarray:
        y = x if y is None else y
        return self.profile(space.pairwise_distance(x, y))


def pairwise_embedding_distance(ex, ey, eps: float = 1e-12):
    """||e(x_i) - e(y_j)|| for batched embeddings of shape (..., n, q_e) and (..., m, q_e)."""
    sq_x = ops.sum_(ex * ex, axis=-1, keepdims=True)
    sq_y = ops.swapaxes(ops.sum_(ey * ey, axis=-1, keepdims=True), -1, -2)
    cross = ex @ ops.swapaxes(ey, -1, -2)
    d2 = sq_x + sq_y - cross * 2.0
    return ops.sqrt(ops.maximum(d2, 0.0) + eps)


def radial_kernel(ex, ey, tau, amplitude):
    """W(x,y) = a (1 - ||e(x)-e(y)|| / tau)_+ ; tau, amplitude broadcast over the batch axis."""
    dist = pairwise_embedding_distance(ex, ey)
    return amplitude * ops.relu(1.0 - dist / tau)


def lowrank_kernel(ux, uy, lam):
    """W(x,y) = sum_k lam_k u_k(x) u_k(y) for factors of shape (..., n, r)."""
    return (ux * lam) @ ops.swapaxes(uy, -1, -2)


def kernel_lipschitz_bound(embedding_lipschitz: float, tau: float, amplitude: float = 1.0) -> float:
    return abs(amplitude) * embedding_lipschitz / tau
