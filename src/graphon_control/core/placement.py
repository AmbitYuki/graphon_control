"""Equitable placements of n modules in a role space (Assumption 2)."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from .roles import RoleSpace


@dataclass
class Placement:
    space: RoleSpace
    coords: np.ndarray
    kind: str
    eta: float
    equitable: bool = True
    cell_of: Optional[np.ndarray] = None

    @property
    def n(self) -> int:
        return self.coords.shape[0]

    def distances(self, other: Optional["Placement"] = None) -> np.ndarray:
        other = self if other is None else other
        return self.space.pairwise_distance(self.coords, other.coords)


def _axis_positions(m: int, kind: str, amp: float, rng: Optional[np.random.Generator]) -> np.ndarray:
    i = np.arange(m)
    if kind == "centered":
        offset = 0.5 * np.ones(m)
    elif kind == "left":
        offset = np.zeros(m)
    elif kind == "warped":
        offset = 0.5 + amp * np.sin(2 * np.pi * i / max(m, 1))
    elif kind == "jittered":
        offset = rng.uniform(0.02, 0.98, size=m)
    else:
        raise ValueError(kind)
    return (i + offset) / m


def grid_placement(space: RoleSpace, n: int, kind: str = "centered", amp: float = 0.45,
                   rng: Optional[np.random.Generator] = None) -> Placement:
    """Placement with one module per cell of the uniform grid, position inside the cell set by ``kind``."""
    m = space.grid_side(n)
    if kind == "jittered":
        rng = rng if rng is not None else np.random.default_rng(0)
        pos = np.stack([_axis_positions(m, kind, amp, rng) for _ in range(space.q)], axis=0)
        mesh = np.meshgrid(*[np.arange(m)] * space.q, indexing="ij")
        coords = np.stack([pos[a][mesh[a].ravel()] for a in range(space.q)], axis=-1)
        cell = np.stack([mesh[a].ravel() for a in range(space.q)], axis=-1)
    else:
        axis = _axis_positions(m, kind, amp, None)
        mesh = np.meshgrid(*[np.arange(m)] * space.q, indexing="ij")
        coords = np.stack([axis[mesh[a].ravel()] for a in range(space.q)], axis=-1)
        cell = np.stack([mesh[a].ravel() for a in range(space.q)], axis=-1)
    return Placement(space, coords, kind, space.cell_diameter(n), True, cell)


def random_placement(space: RoleSpace, n: int, rng: np.random.Generator) -> Placement:
    """i.i.d. uniform positions; not equitable, eta is the matching radius of a sorted assignment."""
    coords = space.sample(n, rng)
    if space.q == 1:
        order = np.sort(coords[:, 0])
        targets = (np.arange(n) + 0.5) / n
        eta = float(np.max(np.abs(order - targets)) * 2.0)
    else:
        eta = float(np.sqrt(space.q) * (np.log(n + 1) / n) ** (1.0 / space.q))
    return Placement(space, coords, "iid", eta, False, None)


def make_placement(space: RoleSpace, n: int, kind: str = "centered", rng: Optional[np.random.Generator] = None,
                   amp: float = 0.45) -> Placement:
    if kind == "iid":
        return random_placement(space, n, rng if rng is not None else np.random.default_rng(0))
    return grid_placement(space, n, kind, amp, rng)


def nested_placements(space: RoleSpace, sizes, kind: str = "centered") -> list:
    return [grid_placement(space, n, kind) for n in sizes]
