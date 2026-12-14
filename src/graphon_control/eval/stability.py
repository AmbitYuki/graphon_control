"""Stability diagnostics: perturbation decay, spectral radius, reference-size certificates (Tables stab, ref)."""
from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Sequence

import numpy as np

from ..core.morphology import Morphology
from ..core.placement import grid_placement
from ..plants.base import ModularPlant
from ..plants.sim import one_step_map
from ..policies.graphon import BoundPolicy, GraphonNetwork
from ..rl.certificate import CertificateComputer, CertificateConfig, finite_difference_jacobian, solve_operating_point
from ..theory.stability import certified_sizes, omega, smallest_certified_size


def perturbation_decay(plant: ModularPlant, factory: Callable, morph: Morphology, n: int, relative: float = 0.1,
                       decay_fraction: Optional[float] = None, steps: Optional[int] = None, seed: int = 0,
                       s_star: Optional[np.ndarray] = None) -> Dict[str, float]:
    """Perturb the operating point by a relative amount; stable if the deviation falls below ``decay_fraction`` of
    its initial size without any module reaching the state bound.

    The default threshold is max(0.05, 1.05 rho_open^steps): 5% for fast plants and, for slow plants, decay at least
    as fast as the open-loop plant up to 5% slack.
    """
    inst = morph.instantiate(grid_placement(plant.space, n, "centered"))
    policy = factory(inst)
    f = one_step_map(plant, policy, inst)
    d = plant.d_s
    if s_star is None:
        s_star = solve_operating_point(f, np.zeros(n * d), 20, 1e-9)
    rng = np.random.default_rng(seed)
    dev = rng.normal(size=s_star.shape)
    dev *= relative * max(np.linalg.norm(s_star), 1.0) / np.linalg.norm(dev)
    s = s_star + dev
    steps = plant.horizon if steps is None else steps
    if decay_fraction is None:
        decay_fraction = max(0.05, 1.05 * plant.spec.open_loop_radius() ** steps)
    initial = np.linalg.norm(dev)
    saturated = False
    for _ in range(steps):
        s = f(s)
        if np.max(np.linalg.norm(s.reshape(n, d), axis=1)) >= 0.98 * plant.spec.s_max:
            saturated = True
    final = np.linalg.norm(s - s_star)
    return {"stable": float(final <= decay_fraction * initial and not saturated), "ratio": float(final / initial),
            "saturated": float(saturated)}


def stable_fraction(plant: ModularPlant, factory_for: Callable[[Morphology], Callable], morphs: Sequence[Morphology],
                    n: int, **kw) -> float:
    return float(np.mean([perturbation_decay(plant, factory_for(m), m, n, **kw)["stable"] for m in morphs]))


def spectral_radius(plant: ModularPlant, network: GraphonNetwork, theta: np.ndarray, morph: Morphology, n: int) -> float:
    inst = morph.instantiate(grid_placement(plant.space, n, "centered"))
    policy = BoundPolicy(network, network.layout.unflatten(theta), inst)
    f = one_step_map(plant, policy, inst)
    s_star = solve_operating_point(f, np.zeros(n * plant.d_s), 20, 1e-9)
    jac = finite_difference_jacobian(f, s_star, 1e-6)
    return float(np.max(np.abs(np.linalg.eigvals(jac))))


@dataclass
class ReferenceRow:
    n_ref: int
    r_hat: float
    omega_ref: float
    lower: float
    first_certified: Optional[int]
    num_certified: int
    seconds: float


def reference_size_study(plant: ModularPlant, network: GraphonNetwork, theta: np.ndarray, morph: Morphology,
                         n_refs: Sequence[int], deploy_sizes: Sequence[int], decay: float, contour_points: int = 64,
                         seed: int = 0) -> List[ReferenceRow]:
    rows = []
    eta = plant.space.cell_diameter
    for n_ref in n_refs:
        comp = CertificateComputer(plant, network, CertificateConfig(n_ref=n_ref, theta=decay,
                                                                     contour_points=contour_points))
        t = time.perf_counter()
        res = comp.compute(theta, morph, with_gradient=False, rng=np.random.default_rng(seed))
        dt = time.perf_counter() - t
        cert = res.certificate
        rows.append(ReferenceRow(n_ref, cert.r_hat, cert.omega_ref, cert.r_lower,
                                 smallest_certified_size(cert, list(deploy_sizes), eta),
                                 len(certified_sizes(cert, deploy_sizes, eta)), dt))
    return rows
