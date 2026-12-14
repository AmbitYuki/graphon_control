"""Scale-uniform stability (Theorem 3, Corollary 1, Proposition 1): resolvent radii, certificates, symbols."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Sequence

import numpy as np

from ..core import linalg


@dataclass
class Certificate:
    r_hat: float
    r_glob: float
    r_loc: float
    omega_ref: float
    n_ref: int
    theta: float
    L_P: float = 0.0
    L_Q: float = 0.0
    arg_z: complex = 0.0

    @property
    def r_lower(self) -> float:
        """Certified lower bound on r_theta(L): r_hat - omega_{n_ref}."""
        return self.r_hat - self.omega_ref

    def certifies(self, omega_n: float) -> bool:
        return omega_n + self.omega_ref < self.r_hat

    def power_bound(self, t, omega_n: float):
        gap = self.r_hat - self.omega_ref - omega_n
        if gap <= 0:
            return np.full(np.shape(t), np.inf)
        return self.theta ** (np.asarray(t) + 1) / gap


def omega(L_P: float, L_Q: float, eta: float) -> float:
    return float((L_P + 2.0 * L_Q) * eta)


def certified_sizes(cert: Certificate, sizes: Sequence[int], eta_of_n) -> List[int]:
    return [n for n in sizes if cert.certifies(omega(cert.L_P, cert.L_Q, eta_of_n(n)))]


def smallest_certified_size(cert: Certificate, sizes: Sequence[int], eta_of_n) -> Optional[int]:
    """n_1: the smallest size from which every larger size in the list is certified."""
    flags = [cert.certifies(omega(cert.L_P, cert.L_Q, eta_of_n(n))) for n in sizes]
    for i in range(len(sizes)):
        if all(flags[i:]):
            return sizes[i]
    return None


def contour_radius(m: np.ndarray, theta: float, points: int):
    value, arg = linalg.contour_smin(m, theta, points)
    return value, arg


def block_radius(blocks: Sequence[np.ndarray], theta: float, points: int) -> float:
    return float(min(linalg.contour_smin(b, theta, points)[0] for b in blocks))


def fourier_radius(symbols: np.ndarray, theta: float, points: int, include_limit: Optional[np.ndarray] = None) -> float:
    """r_theta = inf_k min_{|z|=theta} sigma_min(zI - L_hat(k)) over the supplied modes (and the k -> infinity limit)."""
    blocks = list(symbols)
    if include_limit is not None:
        blocks.append(include_limit)
    return block_radius(blocks, theta, points)


def power_norms(m: np.ndarray, steps: int) -> np.ndarray:
    out, cur = np.zeros(steps + 1), np.eye(m.shape[0])
    for t in range(steps + 1):
        out[t] = np.linalg.norm(cur, 2)
        cur = m @ cur
    return out


def symbol_power_norms(symbols: np.ndarray, steps: int) -> np.ndarray:
    """||L_n^t|| of a block-circulant operator is the maximum over its Fourier blocks."""
    cur = [np.eye(s.shape[0], dtype=complex) for s in symbols]
    out = np.zeros(steps + 1)
    for t in range(steps + 1):
        out[t] = max(np.linalg.norm(c, 2) for c in cur)
        cur = [s @ c for s, c in zip(symbols, cur)]
    return out
