"""Variants that violate the assumptions of the theory (appendix: behaviour beyond the assumptions)."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional

import numpy as np

from ..core.morphology import Instance
from ..core.placement import Placement, make_placement
from ..core.roles import RoleSpace
from .base import ModularPlant


class HybridContactPlant(ModularPlant):
    """Adds Coulomb friction on the velocity-like states, which is not Lipschitz at zero velocity."""

    def __init__(self, spec, friction: float = 0.02, velocity_rows=None):
        super().__init__(spec)
        self.friction = friction
        self.rows = list(range(self.d_s)) if velocity_rows is None else list(velocity_rows)

    def local_dynamics(self, s, a, xi):
        out = super().local_dynamics(s, a, xi)
        out[..., self.rows] -= self.friction * np.sign(s[..., self.rows])
        return out


class NearestNeighbourPlant(ModularPlant):
    """Bounded-degree coupling: each module couples to its k nearest neighbours; no graphon limit."""

    def __init__(self, spec, neighbours: int = 2):
        super().__init__(spec)
        self.neighbours = neighbours

    def coupling_matrix(self, coords: np.ndarray) -> np.ndarray:
        n = coords.shape[0]
        d = self.space.pairwise_distance(coords, coords)
        order = np.argsort(d, axis=1)[:, 1:self.neighbours + 1]
        k = np.zeros((n, n))
        rows = np.repeat(np.arange(n), order.shape[1])
        k[rows, order.ravel()] = n / (2.0 * self.neighbours)
        return k


def per_module_noise(sigma: float, seed: int = 0) -> Callable[[int, np.ndarray], np.ndarray]:
    rng = np.random.default_rng(seed)

    def fn(t: int, s: np.ndarray) -> np.ndarray:
        return sigma * rng.normal(size=s.shape)

    return fn


def random_instance(plant: ModularPlant, morph, n: int, rng: np.random.Generator) -> Instance:
    """Instance with i.i.d. uniform module positions (not equitable)."""
    placement = make_placement(plant.space, n, "iid", rng)
    return morph.instantiate(placement)
