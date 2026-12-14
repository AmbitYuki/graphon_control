"""Latent role spaces (Omega, d, mu) with cell-centred grids and nested refinements."""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

import numpy as np


@dataclass(frozen=True)
class RoleSpace:
    """Unit cube [0,1]^q with Lebesgue measure; coordinates may wrap around."""

    q: int
    periodic: bool = False
    name: str = "cube"

    def pairwise_distance(self, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        diff = np.abs(a[:, None, :] - b[None, :, :])
        if self.periodic:
            diff = np.minimum(diff, 1.0 - diff)
        return np.sqrt((diff ** 2).sum(axis=-1))

    def grid_side(self, n: int) -> int:
        m = int(round(n ** (1.0 / self.q)))
        if m ** self.q != n:
            raise ValueError(f"n={n} is not a perfect {self.q}-th power")
        return m

    def is_grid_size(self, n: int) -> bool:
        m = int(round(n ** (1.0 / self.q)))
        return m ** self.q == n

    def axis_centres(self, n: int) -> np.ndarray:
        m = self.grid_side(n)
        return (np.arange(m) + 0.5) / m

    def grid(self, n: int) -> np.ndarray:
        axes = [self.axis_centres(n)] * self.q
        mesh = np.meshgrid(*axes, indexing="ij")
        return np.stack([g.ravel() for g in mesh], axis=-1)

    def cell_diameter(self, n: int) -> float:
        """Placement error eta_n of a cell-centred grid: sqrt(q) n^{-1/q}."""
        return float(np.sqrt(self.q) * n ** (-1.0 / self.q))

    def level_sizes(self, n0: int, ratio: int, levels: int) -> List[int]:
        sizes = [n0 * ratio ** l for l in range(levels + 1)]
        for n in sizes:
            self.grid_side(n)
        return sizes

    def ratio_for_factor(self, s: int = 2) -> int:
        return s ** self.q

    def parent_index(self, n_fine: int, n_coarse: int) -> np.ndarray:
        """Index of the coarse cell containing every fine cell of nested cell-centred grids."""
        mf, mc = self.grid_side(n_fine), self.grid_side(n_coarse)
        if mf % mc != 0:
            raise ValueError("grids are not nested")
        r = mf // mc
        idx = np.indices((mf,) * self.q).reshape(self.q, -1) // r
        flat = np.zeros(idx.shape[1], dtype=int)
        for axis in range(self.q):
            flat = flat * mc + idx[axis]
        return flat

    def sample(self, n: int, rng: np.random.Generator) -> np.ndarray:
        return rng.random((n, self.q))


def interval() -> RoleSpace:
    return RoleSpace(1, False, "interval")


def torus(q: int = 1) -> RoleSpace:
    return RoleSpace(q, True, f"torus{q}")


def cube(q: int) -> RoleSpace:
    return RoleSpace(q, False, f"cube{q}")


def make_space(spec: str) -> RoleSpace:
    kind, _, dim = spec.partition(":")
    q = int(dim) if dim else 1
    if kind == "interval":
        return interval()
    if kind == "torus":
        return torus(q)
    if kind == "cube":
        return cube(q)
    raise ValueError(f"unknown role space '{spec}'")
