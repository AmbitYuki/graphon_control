"""Closed-loop return transfer (Theorem 1) and sparse-wiring accuracy (Theorem 2) as computable bounds."""
from __future__ import annotations

from typing import Optional, Sequence

import numpy as np

from ..core.wiring import zeta
from .constants import TransferConstants


def placement_bound(consts: TransferConstants, eta: float, contractive: bool = False) -> float:
    c = consts.C_H_con if (contractive and consts.C_H_con is not None) else consts.C_H
    return float(c * eta)


def two_size_bound(consts: TransferConstants, eta_n: float, eta_m: float) -> float:
    """|J_n - J_m| <= C_H (eta_n + eta_m)."""
    return float(consts.C_H * (eta_n + eta_m))


def sparse_bound(consts: TransferConstants, eta: float, n: int, degree: float, c: float = 1.0) -> Optional[float]:
    z = float(zeta(n, degree, c))
    if z > 1.0:
        return None
    return float(consts.C_H_plus * eta + consts.C_H_zeta * z)


def wiring_term(consts: TransferConstants, n: int, degree: float, c: float = 1.0) -> float:
    return float(consts.C_H_zeta * zeta(n, degree, c))


def fit_loglog_slope(sizes: Sequence[float], values: Sequence[float]):
    """OLS slope of log value on log n with its standard error; returns (slope, stderr, intercept)."""
    x, y = np.log(np.asarray(sizes, float)), np.log(np.asarray(values, float))
    a = np.vstack([x, np.ones_like(x)]).T
    coef, res, _, _ = np.linalg.lstsq(a, y, rcond=None)
    dof = max(len(x) - 2, 1)
    resid = y - a @ coef
    s2 = float(resid @ resid) / dof
    cov = s2 * np.linalg.inv(a.T @ a)
    return float(coef[0]), float(np.sqrt(cov[0, 0])), float(coef[1])


def predicted_slope(q: int) -> float:
    """Exponent of the placement gap in n for a grid placement: eta_n ~ n^{-1/q}."""
    return -1.0 / q


def tightness(bound: float, observed: float) -> float:
    return float(bound / max(observed, 1e-300))
