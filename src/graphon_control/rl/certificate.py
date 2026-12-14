"""Algorithm 2: stability radius of a finite reference loop, certified lower bound and gradient in Theta."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np

from ..core import linalg
from ..core.morphology import Instance, Morphology
from ..core.placement import grid_placement
from ..nn import ops
from ..nn.tensor import Tensor
from ..plants.base import ModularPlant
from ..plants.sim import one_step_map
from ..policies.graphon import BoundPolicy, GraphonNetwork
from ..theory.stability import Certificate, omega


@dataclass
class CertificateResult:
    certificate: Certificate
    gradient: Optional[np.ndarray]
    operating_point: np.ndarray
    jacobian: np.ndarray
    local_blocks: np.ndarray
    minimiser: str
    contour_values: np.ndarray


@dataclass
class CertificateConfig:
    n_ref: int = 16
    theta: float = 0.98
    contour_points: int = 64
    pairs: int = 256
    fd_eps: float = 1e-6
    newton_iters: int = 30
    newton_tol: float = 1e-10


def solve_operating_point(f, s_init: np.ndarray, iters: int = 30, tol: float = 1e-10, eps: float = 1e-6) -> np.ndarray:
    """Fixed point of the closed-loop map by damped Newton iteration with finite-difference Jacobians."""
    s = s_init.copy()
    dim = s.size
    for _ in range(iters):
        r = f(s) - s
        if np.linalg.norm(r) < tol:
            break
        jac = finite_difference_jacobian(f, s, eps)
        try:
            step = np.linalg.solve(jac - np.eye(dim), -r)
        except np.linalg.LinAlgError:
            step = np.linalg.lstsq(jac - np.eye(dim), -r, rcond=None)[0]
        scale, base = 1.0, np.linalg.norm(r)
        for _ in range(8):
            cand = s + scale * step
            if np.linalg.norm(f(cand) - cand) < base:
                break
            scale *= 0.5
        s = s + scale * step
    return s


def finite_difference_jacobian(f, s: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    dim = s.size
    jac = np.zeros((dim, dim))
    for j in range(dim):
        e = np.zeros(dim)
        e[j] = eps
        jac[:, j] = (f(s + e) - f(s - e)) / (2 * eps)
    return jac


class CertificateComputer:
    def __init__(self, plant: ModularPlant, network: GraphonNetwork, config: CertificateConfig):
        self.plant, self.network, self.cfg = plant, network, config

    def reference_instance(self, morph: Morphology) -> Instance:
        return morph.instantiate(grid_placement(self.plant.space, self.cfg.n_ref, "centered"))

    def _local_blocks(self, params, inst: Instance, s_star: np.ndarray) -> np.ndarray:
        n, d = inst.n, self.plant.d_s
        zero_w = [np.zeros((1, n, n)) for _ in range(self.network.spec.layers)]
        policy = BoundPolicy(self.network, params, inst, zero_w)
        kzero = np.zeros((n, n))
        xi = inst.xi[None]
        s = s_star.reshape(1, n, d)
        eps = self.cfg.fd_eps
        blocks = np.zeros((n, d, d))
        for k in range(d):
            sp, sm = s.copy(), s.copy()
            sp[..., k] += eps
            sm[..., k] -= eps
            fp = self.plant.step(sp, policy.act(sp), xi, kzero)[0]
            fm = self.plant.step(sm, policy.act(sm), xi, kzero)[0]
            blocks[:, :, k] = (fp - fm) / (2 * eps)
        return blocks

    def _lipschitz_estimates(self, jac: np.ndarray, blocks: np.ndarray, inst: Instance,
                             rng: np.random.Generator) -> Tuple[float, float]:
        n, d = inst.n, self.plant.d_s
        dist = self.plant.space.pairwise_distance(inst.coords, inst.coords)
        lp = 0.0
        for i in range(n):
            for j in range(i + 1, n):
                lp = max(lp, np.linalg.norm(blocks[i] - blocks[j], 2) / max(dist[i, j], 1e-12))
        m4 = jac.reshape(n, d, n, d).transpose(0, 2, 1, 3)
        q = n * m4
        lq = 0.0
        for _ in range(self.cfg.pairs):
            i, j, a, b = rng.integers(0, n, size=4)
            if i == j or a == b:
                continue
            den = dist[i, a] + dist[j, b]
            if den > 1e-12:
                lq = max(lq, np.linalg.norm(q[i, j] - q[a, b], 2) / den)
        return float(lp), float(lq)

    def _contour_radii(self, jac: np.ndarray, blocks: np.ndarray):
        theta, pts = self.cfg.theta, self.cfg.contour_points
        zs = linalg.contour_points(theta, pts)
        glob = np.array([linalg.smin(z, jac) for z in zs])
        eye = np.eye(blocks.shape[-1])
        loc = np.empty((pts, blocks.shape[0]))
        for m, z in enumerate(zs):
            mats = z * eye[None] - blocks
            loc[m] = np.linalg.svd(mats, compute_uv=False)[:, -1]
        return zs, glob, loc

    def _gradient(self, theta_vec: np.ndarray, inst: Instance, s_star: np.ndarray, G: np.ndarray, local: bool,
                  module: int = 0) -> np.ndarray:
        """Gradient of <G, M(Theta)> (global) or of <G, P_module(Theta)> (local) by differentiating through the
        central-difference Jacobian columns of the closed loop."""
        net, plant = self.network, self.plant
        n, d = inst.n, plant.d_s
        eps = max(self.cfg.fd_eps, 1e-5)
        tensors = net.layout.to_tensors(net.layout.unflatten(theta_vec), True)
        kmat = np.zeros((n, n)) if local else plant.coupling_matrix(inst.coords)
        wirings = [np.zeros((1, n, n)) for _ in range(net.spec.layers)] if local else None
        prep = net.prepare(tensors, inst.xi, inst.coords, wirings)
        xi = inst.xi[None]
        s = s_star.reshape(1, n, d)
        if local:
            cols = d
            pert = np.repeat(s, 2 * cols, axis=0)
            for k in range(cols):
                pert[2 * k, :, k] += eps
                pert[2 * k + 1, :, k] -= eps
        else:
            cols = n * d
            pert = np.repeat(s, 2 * cols, axis=0)
            for j in range(cols):
                i, k = divmod(j, d)
                pert[2 * j, i, k] += eps
                pert[2 * j + 1, i, k] -= eps
        a = net.forward(prep, pert)
        out = plant.step_tensor(pert, a, xi, kmat)
        diff = (out[0::2] - out[1::2]) * (1.0 / (2 * eps))
        if local:
            weights = np.zeros((cols, n, d))
            for k in range(cols):
                weights[k, module, :] = G[:, k]
            phi = (diff * weights).sum()
        else:
            weights = np.zeros((cols, n, d))
            for j in range(cols):
                weights[j] = G[:, j].reshape(n, d)
            phi = (diff * weights).sum()
        phi.backward()
        return net.layout.gradient_vector(tensors)

    def compute(self, theta_vec: np.ndarray, morph: Morphology, with_gradient: bool = True,
                s_star: Optional[np.ndarray] = None, rng: Optional[np.random.Generator] = None) -> CertificateResult:
        rng = np.random.default_rng(0) if rng is None else rng
        inst = self.reference_instance(morph)
        params = self.network.layout.unflatten(theta_vec)
        policy = BoundPolicy(self.network, params, inst)
        f = one_step_map(self.plant, policy, inst)
        if s_star is None:
            s_star = solve_operating_point(f, np.zeros(inst.n * self.plant.d_s), self.cfg.newton_iters,
                                           self.cfg.newton_tol, self.cfg.fd_eps)
        jac = finite_difference_jacobian(f, s_star, self.cfg.fd_eps)
        blocks = self._local_blocks(params, inst, s_star)
        lp, lq = self._lipschitz_estimates(jac, blocks, inst, rng)
        zs, glob, loc = self._contour_radii(jac, blocks)
        r_glob, r_loc = float(glob.min()), float(loc.min())
        m_star = int(np.argmin(glob))
        eta = self.plant.space.cell_diameter(inst.n)
        cert = Certificate(min(r_glob, r_loc), r_glob, r_loc, omega(lp, lq, eta), inst.n, self.cfg.theta, lp, lq,
                           complex(zs[m_star]))
        grad, which = None, "global" if r_glob <= r_loc else "local"
        if with_gradient:
            if which == "global":
                z = zs[m_star]
                _, G = linalg.smin_gradient(z, jac)
                grad = self._gradient(theta_vec, inst, s_star, G, local=False)
            else:
                m_loc, i_loc = np.unravel_index(np.argmin(loc), loc.shape)
                z = zs[m_loc]
                _, G = linalg.smin_gradient(z, blocks[i_loc])
                grad = self._gradient(theta_vec, inst, s_star, G, local=True, module=int(i_loc))
        return CertificateResult(cert, grad, s_star, jac, blocks, which, glob)


def fourier_certificate(plant: ModularPlant, network: GraphonNetwork, theta_vec: np.ndarray, morph: Morphology,
                        theta: float = 0.98, contour_points: int = 64, n_fine: int = 256, modes: int = 32,
                        fd_eps: float = 1e-6) -> Tuple[float, np.ndarray]:
    """Radius from Fourier symbols for translation-invariant loops on a ring (Corollary 1).

    The closed loop of a regular ring is block circulant, so its first block column gives all symbols.
    """
    from ..theory.stability import fourier_radius

    inst = morph.instantiate(grid_placement(plant.space, n_fine, "centered"))
    params = network.layout.unflatten(theta_vec)
    policy = BoundPolicy(network, params, inst)
    f = one_step_map(plant, policy, inst)
    d = plant.d_s
    s_star = solve_operating_point(f, np.zeros(inst.n * d), 20, 1e-10, fd_eps)
    cols = np.zeros((inst.n * d, d))
    for k in range(d):
        e = np.zeros(inst.n * d)
        e[k] = fd_eps
        cols[:, k] = (f(s_star + e) - f(s_star - e)) / (2 * fd_eps)
    blocks = cols.reshape(inst.n, d, d)
    ks = np.concatenate([np.arange(modes + 1), [inst.n // 2]])
    symbols = linalg.block_circulant_symbols(blocks, ks)
    radius = fourier_radius(symbols, theta, contour_points)
    return float(radius), symbols
