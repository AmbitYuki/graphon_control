"""Random Lipschitz fields for the morphology xi and the initial profile s_0."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

from .roles import RoleSpace


class RandomFourierField:
    """f(x) = m + sum_k a_k cos(2 pi w_k . x + phi_k) with certified sup-norm and Lipschitz bounds."""

    def __init__(self, space: RoleSpace, out_dim: int, rng: np.random.Generator, n_modes: int = 4,
                 max_freq: int = 2, lipschitz: float = 1.0, bound: float = 1.0, homogeneous: bool = False):
        self.space, self.out_dim = space, out_dim
        self.homogeneous = homogeneous
        q = space.q
        freqs = rng.integers(-max_freq, max_freq + 1, size=(n_modes, q))
        freqs[~np.any(freqs != 0, axis=1)] = 1
        self.freqs = freqs.astype(np.float64)
        self.phases = rng.uniform(0, 2 * np.pi, size=n_modes)
        amps = rng.normal(size=(n_modes, out_dim))
        amps /= np.linalg.norm(amps, axis=1, keepdims=True) + 1e-12
        slope = 2 * np.pi * np.linalg.norm(self.freqs, axis=1)
        weights = rng.uniform(0.5, 1.0, size=n_modes)
        weights /= weights.sum()
        scale = np.minimum(lipschitz * weights / np.maximum(slope, 1e-12), bound * weights)
        self.amps = amps * scale[:, None]
        self.mean = rng.uniform(-0.25, 0.25, size=out_dim) * bound
        if homogeneous:
            self.amps *= 0.0
        self.lipschitz = float(np.sum(np.linalg.norm(self.amps, axis=1) * slope))
        self.sup = float(np.linalg.norm(self.mean) + np.sum(np.linalg.norm(self.amps, axis=1)))

    def __call__(self, coords: np.ndarray) -> np.ndarray:
        arg = 2 * np.pi * coords @ self.freqs.T + self.phases
        return self.mean + np.cos(arg) @ self.amps


@dataclass
class Instance:
    """A finite instance: module coordinates with morphology and initial state."""

    coords: np.ndarray
    xi: np.ndarray
    s0: np.ndarray
    eta: float
    placement_kind: str = "centered"

    @property
    def n(self) -> int:
        return self.coords.shape[0]


@dataclass
class Morphology:
    space: RoleSpace
    xi_field: RandomFourierField
    s0_field: RandomFourierField

    @property
    def L_xi(self) -> float:
        return self.xi_field.lipschitz

    @property
    def L_0(self) -> float:
        return self.s0_field.lipschitz

    def instantiate(self, placement) -> Instance:
        coords = placement.coords
        return Instance(coords, self.xi_field(coords), self.s0_field(coords), placement.eta, placement.kind)


@dataclass
class MorphologyFamily:
    """Distribution over morphologies; every draw is a Lipschitz field with fixed constants."""

    space: RoleSpace
    xi_dim: int
    state_dim: int
    xi_lipschitz: float = 1.0
    xi_bound: float = 1.0
    s0_lipschitz: float = 1.0
    s0_bound: float = 0.8
    n_modes: int = 4
    homogeneous: bool = False

    def sample(self, rng: np.random.Generator) -> Morphology:
        xi = RandomFourierField(self.space, self.xi_dim, rng, self.n_modes, 2, self.xi_lipschitz, self.xi_bound,
                                self.homogeneous)
        s0 = RandomFourierField(self.space, self.state_dim, rng, self.n_modes, 2, self.s0_lipschitz, self.s0_bound,
                                False)
        return Morphology(self.space, xi, s0)
