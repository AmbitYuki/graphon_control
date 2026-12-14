"""Level statistics and cost exponents of the multilevel estimator (Tables levels, mlmc-grid, mlmc-exp)."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence

import numpy as np

from ..core.placement import grid_placement
from ..plants.base import ModularPlant
from ..policies.graphon import GraphonNetwork
from ..rl.evaluator import ReturnEvaluator
from ..rl.mlmc import MLMCConfig, MultilevelGradient
from ..theory import multilevel as ml


@dataclass
class LevelStudy:
    sizes: List[int]
    bias: np.ndarray
    variance: np.ndarray
    unc_variance: np.ndarray
    cost: np.ndarray
    alpha_hat: float
    alpha_se: float
    beta_hat: float
    beta_se: float


def level_study(plant: ModularPlant, network: GraphonNetwork, theta: np.ndarray, levels: int, n0: int = 8,
                samples: int = 64, sigma: float = 0.05, seed: int = 0, horizon: Optional[int] = None,
                ratio: Optional[int] = None) -> LevelStudy:
    ratio = plant.spec.level_ratio if ratio is None else ratio
    rng = np.random.default_rng(seed)
    ev = ReturnEvaluator(plant, network, horizon)
    cfg = MLMCConfig(n0=n0, ratio=ratio, max_levels=levels, samples=(samples,) * (levels + 1), sigma=sigma,
                     morphs_per_level=4)
    est = MultilevelGradient(ev, plant.spec.family, plant.space, cfg, rng)
    stats = [est.level_term(theta, l, samples) for l in range(levels + 1)]
    sizes = est.sizes
    unc = MultilevelGradient(ev, plant.spec.family, plant.space,
                             MLMCConfig(n0=n0, ratio=ratio, max_levels=levels, samples=(samples,) * (levels + 1),
                                        sigma=sigma, morphs_per_level=4, coupled=False), rng)
    unc_stats = [unc.level_term(theta, l, samples) for l in range(levels + 1)]
    variance = np.array([s.variance for s in stats])
    bias = np.array([s.delta_abs for s in stats])
    unc_var = np.array([s.variance for s in unc_stats])
    cost = np.array([s.cost for s in stats])
    sel = slice(1, None)
    alpha, a_se = ml.fit_decay_rate(sizes[sel], np.maximum(bias[sel], 1e-300))
    beta, b_se = ml.fit_decay_rate(sizes[sel], np.maximum(variance[sel], 1e-300))
    return LevelStudy(list(sizes), bias, variance, unc_var, cost, -alpha, a_se, -beta, b_se)


def cost_curves(study: LevelStudy, epsilons: Sequence[float], eta_levels: Sequence[float], p: int,
                sigma: float) -> Dict[str, np.ndarray]:
    """Cost to reach mean-squared error eps^2 at a single level and with the multilevel estimator."""
    single, multi = [], []
    d = np.asarray(study.bias, float)
    bias_bound = np.empty_like(d)
    bias_bound[:-1] = d[1:]
    bias_bound[-1] = d[-1] * (study.sizes[-2] / study.sizes[-1]) ** study.alpha_hat
    for eps in epsilons:
        ok = [l for l, b in enumerate(bias_bound) if b <= eps / np.sqrt(2)]
        l = ok[0] if ok else len(bias_bound) - 1
        single.append(ml.single_level_cost(study.unc_variance[l], study.cost[l], eps ** 2))
        multi.append(ml.multilevel_cost(study.variance[:l + 1], study.cost[:l + 1], eps ** 2))
    return {"single": np.array(single), "multi": np.array(multi)}


def fit_cost_exponent(epsilons: Sequence[float], costs: Sequence[float]) -> float:
    slope, _ = ml.fit_decay_rate(1.0 / np.asarray(epsilons), np.asarray(costs))
    return slope
