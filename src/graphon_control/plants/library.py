"""The five benchmark plants (Table envs); constants are calibrated to the tabulated values."""
from __future__ import annotations

from typing import Callable, Dict, Tuple

import numpy as np

from ..core.kernels import CouplingKernel
from ..core.morphology import MorphologyFamily
from ..core.roles import cube, interval, torus
from .base import ModularPlant, PlantSpec


def _normalise(m: np.ndarray, target: float) -> np.ndarray:
    return m * (target / np.linalg.norm(m, 2))


def _oscillator(k: float, c: float) -> np.ndarray:
    return np.array([[0.0, 1.0], [-k, -c]])


def _block_diag(*blocks: np.ndarray) -> np.ndarray:
    n = sum(b.shape[0] for b in blocks)
    out = np.zeros((n, n))
    i = 0
    for b in blocks:
        out[i:i + b.shape[0], i:i + b.shape[0]] = b
        i += b.shape[0]
    return out


def _perturbation_family(rng: np.random.Generator, count: int, shape: Tuple[int, int], norm: float) -> np.ndarray:
    return np.stack([_normalise(rng.normal(size=shape), norm) for _ in range(count)])


def _assemble(name, space, d_s, d_a, xi_dim, delta, horizon, kernel, a_unit, b_unit, phi_rows, gamma_rows,
              targets, sizes, family_kwargs, seed, level_ratio, s_max=3.0, a_max=1.0, cost_diag=None, rho=0.5, cost_scale=10.0):
    l_s, l_a, kg = targets
    rng = np.random.default_rng(seed)
    a0 = _normalise(a_unit, 0.85 * l_s)
    b0 = _normalise(b_unit, 0.85 * l_a)
    a_xi = _perturbation_family(rng, xi_dim, a0.shape, 0.15 * l_s / np.sqrt(xi_dim))
    b_xi = _perturbation_family(rng, xi_dim, b0.shape, 0.15 * l_a / np.sqrt(xi_dim))
    phi = np.zeros((len(phi_rows), d_s))
    for i, j in enumerate(phi_rows):
        phi[i, j] = 1.0
    gamma = np.zeros((d_s, len(gamma_rows)))
    for i, j in enumerate(gamma_rows):
        gamma[j, i] = 1.0
    gamma = gamma * (kg / (np.linalg.norm(gamma, 2) * np.linalg.norm(phi, 2) * kernel.k_max))
    cost_diag = cost_scale * (np.ones(d_s) if cost_diag is None else np.asarray(cost_diag, float))
    family = MorphologyFamily(space, xi_dim, d_s, xi_lipschitz=1.0, xi_bound=1.0 / np.sqrt(xi_dim),
                              s0_lipschitz=1.0, s0_bound=0.8 / np.sqrt(d_s), **family_kwargs)
    train, interp, extrap = sizes
    return PlantSpec(name, space, d_s, d_a, xi_dim, delta, horizon, s_max, a_max, kernel, a0, a_xi, b0, b_xi, phi,
                     gamma, np.diag(cost_diag), rho, family, train, interp, extrap, level_ratio)


def myriapod() -> PlantSpec:
    a = _block_diag(_oscillator(1.0, 0.6), _oscillator(1.2, 0.5), _oscillator(0.5, 0.5))
    b = np.zeros((6, 2))
    b[1, 0], b[3, 1], b[5, 0] = 1.0, 1.0, 0.2
    return _assemble("myriapod", interval(), 6, 2, 2, 0.025, 400, CouplingKernel("exponential", 0.2), a, b,
                     phi_rows=[0, 2], gamma_rows=[1, 3], targets=(0.08, 0.05, 0.04),
                     sizes=((8, 16, 32), (12, 24), (64, 128, 256, 512)), family_kwargs={}, seed=11, level_ratio=2,
                     cost_diag=[1, 1, 0.2, 0.2, 0.5, 0.1])


def softarm() -> PlantSpec:
    a = _block_diag(_oscillator(0.8, 0.7), _oscillator(0.6, 0.6))
    b = np.zeros((4, 1))
    b[1, 0], b[3, 0] = 1.0, 0.3
    return _assemble("softarm", interval(), 4, 1, 2, 0.05, 200, CouplingKernel("hat", 0.3), a, b,
                     phi_rows=[0], gamma_rows=[1], targets=(0.10, 0.04, 0.06),
                     sizes=((8, 16, 32), (12, 24), (64, 128, 256, 512)), family_kwargs={}, seed=12, level_ratio=2,
                     cost_diag=[1, 0.2, 0.5, 0.1])


def formation() -> PlantSpec:
    a = _block_diag(_oscillator(0.7, 0.6), _oscillator(0.7, 0.6))
    perm = [0, 2, 1, 3]
    a = a[np.ix_(perm, perm)]
    b = np.zeros((4, 2))
    b[2, 0], b[3, 1] = 1.0, 1.0
    return _assemble("formation", cube(2), 4, 2, 2, 0.05, 300, CouplingKernel("gaussian", 0.15), a, b,
                     phi_rows=[0, 1], gamma_rows=[2, 3], targets=(0.03, 0.035, 0.015),
                     sizes=((16, 36, 64), (25, 49), (144, 256, 576, 1024)), family_kwargs={}, seed=13, level_ratio=4,
                     cost_diag=[1, 1, 0.2, 0.2])


def formation3d() -> PlantSpec:
    a = np.zeros((6, 6))
    for ax in range(3):
        a[ax, 3 + ax] = 1.0
        a[3 + ax, ax] = -0.7
        a[3 + ax, 3 + ax] = -0.6
    b = np.zeros((6, 3))
    for ax in range(3):
        b[3 + ax, ax] = 1.0
    return _assemble("formation3d", cube(3), 6, 3, 2, 0.05, 200, CouplingKernel("gaussian", 0.2), a, b,
                     phi_rows=[0, 1, 2], gamma_rows=[3, 4, 5], targets=(0.03, 0.035, 0.015),
                     sizes=((27, 64, 125), (), ()), family_kwargs={}, seed=14, level_ratio=8,
                     cost_diag=[1, 1, 1, 0.2, 0.2, 0.2])


def platoon() -> PlantSpec:
    a = _oscillator(0.4, 0.7)
    b = np.array([[0.0], [1.0]])
    return _assemble("platoon", torus(1), 2, 1, 1, 0.1, 500, CouplingKernel("cosine", 0.25), a, b,
                     phi_rows=[0], gamma_rows=[1], targets=(0.02, 0.03, 0.01),
                     sizes=((8, 16, 32), (), (4, 64, 128, 256, 512)), family_kwargs={"homogeneous": True}, seed=15,
                     level_ratio=2, cost_diag=[1.0, 0.3])


REGISTRY: Dict[str, Callable[[], PlantSpec]] = {
    "myriapod": myriapod, "softarm": softarm, "formation": formation, "formation3d": formation3d, "platoon": platoon,
}


def make_plant(name: str, horizon: int = None, authority: float = 1.0) -> ModularPlant:
    """Instantiate a benchmark plant; ``authority`` scales the actuation matrices (1.0 gives the tabulated constants)."""
    spec = REGISTRY[name]()
    if horizon is not None:
        spec.horizon = horizon
    if authority != 1.0:
        spec.B0 = spec.B0 * authority
        spec.B_xi = spec.B_xi * authority
    return ModularPlant(spec)
