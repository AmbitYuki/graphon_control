"""Kernel-coupled modular plant (Eq. plant) with batched simulation and Lipschitz constants."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from ..core.kernels import CouplingKernel
from ..core.morphology import Instance, MorphologyFamily
from ..core.roles import RoleSpace
from ..nn import ops


@dataclass
class PlantConstants:
    """Constants of Assumption 1 for a plant and a morphology family."""

    L_F_s: float
    L_F_a: float
    L_F_xi: float
    L_G: float
    G_max: float
    k_max: float
    L_K: float
    L_ell: float
    L_ell_xi: float
    L_xi: float
    L_0: float
    S_max: float

    def as_dict(self):
        return dict(self.__dict__)


@dataclass
class PlantSpec:
    name: str
    space: RoleSpace
    d_s: int
    d_a: int
    xi_dim: int
    delta: float
    horizon: int
    s_max: float
    a_max: float
    kernel: CouplingKernel
    A0: np.ndarray
    A_xi: np.ndarray
    B0: np.ndarray
    B_xi: np.ndarray
    phi_matrix: np.ndarray
    gamma: np.ndarray
    cost_q: np.ndarray
    cost_rho: float
    family: MorphologyFamily
    training_sizes: tuple = ()
    interp_sizes: tuple = ()
    extrap_sizes: tuple = ()
    level_ratio: int = 2

    @property
    def tau(self) -> float:
        return self.delta * self.horizon

    def open_loop_radius(self) -> float:
        """Spectral radius of the local one-step matrix I + Delta A_0 at xi = 0."""
        return float(np.max(np.abs(np.linalg.eigvals(np.eye(self.d_s) + self.delta * self.A0))))

    def certificate_defaults(self, margin_fraction: float = 0.5, floor_fraction: float = 0.5) -> dict:
        """Contour radius theta and margin r_min relative to the open-loop contraction 1 - rho.

        theta lies between rho and 1; r_min is a fraction of the open-loop resolvent margin theta - rho.
        """
        rho = self.open_loop_radius()
        theta = 1.0 - margin_fraction * (1.0 - rho)
        return {"theta": float(theta), "r_min": float(floor_fraction * (theta - rho)), "rho_open": rho}


class ModularPlant:
    def __init__(self, spec: PlantSpec):
        self.spec = spec
        self.space = spec.space
        self.d_s, self.d_a, self.p = spec.d_s, spec.d_a, spec.xi_dim
        self.delta, self.horizon = spec.delta, spec.horizon

    def coupling_matrix(self, coords: np.ndarray) -> np.ndarray:
        return self.spec.kernel.matrix(self.space, coords)

    def project(self, s: np.ndarray) -> np.ndarray:
        norm = np.linalg.norm(s, axis=-1, keepdims=True)
        return s * np.minimum(1.0, self.spec.s_max / np.maximum(norm, 1e-12))

    def local_dynamics(self, s: np.ndarray, a: np.ndarray, xi: np.ndarray) -> np.ndarray:
        sp = self.spec
        out = s @ sp.A0.T + a @ sp.B0.T
        for k in range(self.p):
            w = xi[..., k:k + 1]
            out = out + w * (s @ sp.A_xi[k].T + a @ sp.B_xi[k].T)
        return out

    def coupling(self, s: np.ndarray, kmat: np.ndarray) -> np.ndarray:
        sp = self.spec
        n = s.shape[-2]
        phi = np.tanh(s @ sp.phi_matrix.T)
        agg = (kmat @ phi) / n
        row = kmat.sum(axis=-1, keepdims=True) / n
        return (agg - phi * row) @ sp.gamma.T

    def step(self, s: np.ndarray, a: np.ndarray, xi: np.ndarray, kmat: np.ndarray) -> np.ndarray:
        a = np.clip(a, -self.spec.a_max, self.spec.a_max)
        incr = self.local_dynamics(s, a, xi) + self.coupling(s, kmat)
        return self.project(s + self.delta * incr)

    def step_tensor(self, s: np.ndarray, a, xi: np.ndarray, kmat: np.ndarray):
        """One step with a differentiable action; the plant is affine in the (clipped) action."""
        sp = self.spec
        a = ops.clip(a, -sp.a_max, sp.a_max)
        passive = self.local_dynamics(s, np.zeros(s.shape[:-1] + (self.d_a,)), xi) + self.coupling(s, kmat)
        active = a @ sp.B0.T
        for k in range(self.p):
            active = active + (a @ sp.B_xi[k].T) * xi[..., k:k + 1]
        raw = s + self.delta * (passive + active * 1.0)
        norm = np.linalg.norm(ops.value(raw), axis=-1, keepdims=True)
        return raw * np.minimum(1.0, sp.s_max / np.maximum(norm, 1e-12))

    def reward(self, s: np.ndarray, a: np.ndarray) -> np.ndarray:
        a = np.clip(a, -self.spec.a_max, self.spec.a_max)
        quad = np.einsum("...i,ij,...j->...", s, self.spec.cost_q, s)
        return np.exp(-(quad + self.spec.cost_rho * (a * a).sum(axis=-1)))

    def constants(self, family: Optional[MorphologyFamily] = None) -> PlantConstants:
        sp = self.spec
        fam = family or sp.family
        xi_norm = fam.xi_bound * np.sqrt(sp.xi_dim)
        a_norm = [np.linalg.norm(m, 2) for m in sp.A_xi]
        b_norm = [np.linalg.norm(m, 2) for m in sp.B_xi]
        l_s = np.linalg.norm(sp.A0, 2) + xi_norm * np.sqrt(np.sum(np.square(a_norm)))
        l_a = np.linalg.norm(sp.B0, 2) + xi_norm * np.sqrt(np.sum(np.square(b_norm)))
        l_xi = float(np.sqrt(sum((an * sp.s_max + bn * sp.a_max) ** 2 for an, bn in zip(a_norm, b_norm))))
        l_g = float(np.linalg.norm(sp.gamma, 2) * np.linalg.norm(sp.phi_matrix, 2))
        g_max = float(np.linalg.norm(sp.gamma, 2) * 2.0 * np.sqrt(sp.phi_matrix.shape[0]))
        q_norm = float(np.linalg.norm(sp.cost_q, 2))
        l_ell = float(max(np.sqrt(2.0 * q_norm / np.e), np.sqrt(2.0 * sp.cost_rho / np.e)))
        return PlantConstants(
            L_F_s=float(l_s), L_F_a=float(l_a), L_F_xi=l_xi, L_G=l_g, G_max=g_max, k_max=sp.kernel.k_max,
            L_K=sp.kernel.lipschitz, L_ell=l_ell, L_ell_xi=0.0, L_xi=fam.xi_lipschitz * np.sqrt(sp.xi_dim),
            L_0=fam.s0_lipschitz * np.sqrt(sp.d_s), S_max=sp.s_max)
