"""Bias, variance and cost of the coupled multilevel gradient (Proposition 3)."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence, Tuple

import numpy as np


@dataclass
class CostExponents:
    single_level: float
    multilevel: float
    log_power: int

    @property
    def speedup(self) -> float:
        return self.single_level - self.multilevel


def cost_exponents(alpha: float, gamma: float) -> CostExponents:
    """Exponents e with cost ~ eps^{-e}: eta_n ~ n^{-alpha}, rollout cost ~ n^gamma."""
    single = 2.0 + gamma / alpha
    if 2 * alpha > gamma:
        return CostExponents(single, 2.0, 0)
    if np.isclose(2 * alpha, gamma):
        return CostExponents(single, 2.0, 2)
    return CostExponents(single, 2.0 + (gamma - 2 * alpha) / alpha, 0)


def grid_exponents(q: int, gamma: float = 2.0) -> CostExponents:
    return cost_exponents(1.0 / q, gamma)


def variance_bound(p: int, sigma: float, C_bar: float, eta_l: float, eta_lm1: float) -> float:
    return float((p * C_bar / sigma) ** 2 * (eta_l + eta_lm1) ** 2)


def bias_bound(p: int, sigma: float, C_bar: float, eta_top: float) -> float:
    return float(p / sigma * C_bar * eta_top)


def optimal_allocation(variances: Sequence[float], costs: Sequence[float], mse_target: float) -> np.ndarray:
    """N_l = ceil(2 eps^-2 sqrt(V_l / c_l) sum_k sqrt(V_k c_k)) for a variance budget eps^2 / 2."""
    v, c = np.asarray(variances, float), np.asarray(costs, float)
    total = np.sum(np.sqrt(v * c))
    return np.maximum(1, np.ceil(2.0 / mse_target * np.sqrt(v / c) * total)).astype(int)


def allocation_for_budget(variances: Sequence[float], costs: Sequence[float], budget: float) -> np.ndarray:
    v, c = np.asarray(variances, float), np.asarray(costs, float)
    w = np.sqrt(v / c)
    scale = budget / np.sum(w * c)
    return np.maximum(1, np.round(w * scale)).astype(int)


def multilevel_cost(variances: Sequence[float], costs: Sequence[float], mse_target: float) -> float:
    v, c = np.asarray(variances, float), np.asarray(costs, float)
    return float(2.0 / mse_target * np.sum(np.sqrt(v * c)) ** 2)


def single_level_cost(variance: float, cost: float, mse_target: float) -> float:
    return float(2.0 * variance * cost / mse_target)


def fit_decay_rate(sizes: Sequence[float], values: Sequence[float]) -> Tuple[float, float]:
    """Slope of log value against log n and its standard error."""
    x, y = np.log(np.asarray(sizes, float)), np.log(np.asarray(values, float))
    coef = np.polyfit(x, y, 1)
    resid = y - np.polyval(coef, x)
    dof = max(len(x) - 2, 1)
    se = np.sqrt(resid @ resid / dof / max(np.sum((x - x.mean()) ** 2), 1e-300))
    return float(coef[0]), float(se)
