"""Algorithm 3: instantiate a trained graphon policy on a new morphology, optionally with sparse wiring."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np

from ..core.morphology import Instance
from ..core.wiring import min_degree, sample_wiring, zeta
from ..plants.base import ModularPlant
from ..policies.graphon import BoundPolicy, GraphonNetwork
from ..theory.constants import TransferConstants
from ..theory.stability import Certificate, omega


@dataclass
class DeploymentReport:
    n: int
    eta: float
    omega_n: Optional[float]
    certified: Optional[bool]
    degree: Optional[int]
    density: Optional[float]
    edges: Optional[int]
    zeta_value: Optional[float]
    warnings: List[str] = field(default_factory=list)


class Deployer:
    def __init__(self, plant: ModularPlant, network: GraphonNetwork, theta: np.ndarray,
                 certificate: Optional[Certificate] = None, constants: Optional[TransferConstants] = None):
        self.plant, self.network, self.theta = plant, network, theta
        self.certificate, self.constants = certificate, constants
        self.params = network.layout.unflatten(theta)

    def dense(self, inst: Instance) -> BoundPolicy:
        return BoundPolicy(self.network, self.params, inst)

    def select_degree(self, n: int, eps_w: float, c: float = 1.0, constant: Optional[float] = None) -> Optional[int]:
        const = constant if constant is not None else (self.constants.C_H_zeta if self.constants else 1.0)
        return min_degree(n, eps_w, const, c)

    def deploy(self, inst: Instance, eps_w: Optional[float] = None, c: float = 1.0,
               rng: Optional[np.random.Generator] = None, degree: Optional[int] = None,
               constant: Optional[float] = None):
        rng = np.random.default_rng(0) if rng is None else rng
        n = inst.n
        eta = self.plant.space.cell_diameter(n)
        warnings: List[str] = []
        om, certified = None, None
        if self.certificate is not None:
            om = omega(self.certificate.L_P, self.certificate.L_Q, eta)
            certified = self.certificate.certifies(om)
            if not certified:
                warnings.append(f"size n={n} is not covered by the stability certificate "
                                f"(omega_n + omega_ref = {om + self.certificate.omega_ref:.3g} >= r_hat = "
                                f"{self.certificate.r_hat:.3g})")
        if eps_w is None and degree is None:
            return self.dense(inst), DeploymentReport(n, eta, om, certified, None, None, None, None, warnings)
        d = degree if degree is not None else self.select_degree(n, eps_w, c, constant)
        if d is None:
            warnings.append("target wiring accuracy requires dense wiring")
            return self.dense(inst), DeploymentReport(n, eta, om, certified, n, 1.0, None, None, warnings)
        dense_policy = self.dense(inst)
        wirings = [sample_wiring(np.asarray(w)[0], d, rng) for w in dense_policy.prepared.W]
        policy = BoundPolicy(self.network, self.params, inst, wirings)
        edges = int(sum(w.edges for w in wirings))
        return policy, DeploymentReport(n, eta, om, certified, int(d), d / n, edges, float(zeta(n, d, c)), warnings)
