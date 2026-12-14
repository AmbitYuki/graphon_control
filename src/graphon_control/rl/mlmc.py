"""Coupled multilevel antithetic gradient estimator (Eq. gl, Proposition 3)."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from ..core.morphology import Instance, Morphology, MorphologyFamily
from ..core.placement import grid_placement
from ..core.roles import RoleSpace
from ..theory import multilevel as ml
from .evaluator import ReturnEvaluator


@dataclass
class MLMCConfig:
    n0: int = 8
    ratio: int = 2
    max_levels: int = 2
    samples: Tuple[int, ...] = (256, 64, 16)
    sigma: float = 0.05
    morphs_per_level: int = 4
    coupled: bool = True
    placement: str = "centered"


@dataclass
class LevelStats:
    level: int
    n: int
    samples: int
    mean: np.ndarray
    variance: float
    cost: float
    delta_abs: float


@dataclass
class GradientEstimate:
    gradient: np.ndarray
    levels: List[LevelStats]
    returns_finest: float
    module_steps: float

    @property
    def variances(self) -> np.ndarray:
        return np.array([s.variance for s in self.levels])

    @property
    def costs(self) -> np.ndarray:
        return np.array([s.cost for s in self.levels])

    def total_variance(self) -> float:
        return float(sum(s.variance / max(s.samples, 1) for s in self.levels))


class MultilevelGradient:
    def __init__(self, evaluator: ReturnEvaluator, family: MorphologyFamily, space: RoleSpace, config: MLMCConfig,
                 rng: np.random.Generator):
        self.evaluator, self.family, self.space = evaluator, family, space
        self.cfg, self.rng = config, rng
        self.sizes = space.level_sizes(config.n0, config.ratio, config.max_levels)

    def eta(self, n: int) -> float:
        return self.space.cell_diameter(n)

    def _instances(self, morph: Morphology, level: int):
        pl = lambda n: grid_placement(self.space, n, self.cfg.placement)
        top = morph.instantiate(pl(self.sizes[level]))
        low = morph.instantiate(pl(self.sizes[level - 1])) if level > 0 else None
        return top, low

    def level_term(self, theta: np.ndarray, level: int, count: int) -> LevelStats:
        p, sigma = theta.size, self.cfg.sigma
        groups = max(1, min(self.cfg.morphs_per_level, count))
        sizes = np.full(groups, count // groups)
        sizes[: count % groups] += 1
        terms, deltas, finest = [], [], []
        for g in range(groups):
            m = int(sizes[g])
            if m == 0:
                continue
            morph = self.family.sample(self.rng)
            top, low = self._instances(morph, level)
            u = self.rng.normal(size=(m, p))
            u /= np.linalg.norm(u, axis=1, keepdims=True)
            plus, minus = theta + sigma * u, theta - sigma * u
            both = np.concatenate([plus, minus])
            j_top = self.evaluator.returns(both, top)
            if level > 0:
                if self.cfg.coupled:
                    j_low = self.evaluator.returns(both, low)
                else:
                    u2 = self.rng.normal(size=(m, p))
                    u2 /= np.linalg.norm(u2, axis=1, keepdims=True)
                    j_low = self.evaluator.returns(np.concatenate([theta + sigma * u2, theta - sigma * u2]), low)
                delta = j_top - j_low
            else:
                delta = j_top
            finest.append(j_top[:m].mean())
            d_plus, d_minus = delta[:m], delta[m:]
            terms.append(p / (2.0 * sigma) * u * (d_plus - d_minus)[:, None])
            deltas.append(np.abs(delta))
        g = np.concatenate(terms, axis=0)
        n = self.sizes[level]
        cost = 2.0 * self.evaluator.level_cost(n) + (2.0 * self.evaluator.level_cost(self.sizes[level - 1]) if level > 0 else 0.0)
        var = float(np.mean(np.sum((g - g.mean(axis=0)) ** 2, axis=1))) if g.shape[0] > 1 else float("nan")
        return LevelStats(level, n, g.shape[0], g.mean(axis=0), var, cost, float(np.concatenate(deltas).mean()))

    def estimate(self, theta: np.ndarray, lmax: Optional[int] = None,
                 samples: Optional[Sequence[int]] = None) -> GradientEstimate:
        lmax = self.cfg.max_levels if lmax is None else lmax
        samples = self.cfg.samples if samples is None else samples
        before = self.evaluator.module_steps
        stats = [self.level_term(theta, l, int(samples[min(l, len(samples) - 1)])) for l in range(lmax + 1)]
        grad = np.sum([s.mean for s in stats], axis=0)
        return GradientEstimate(grad, stats, float(stats[0].delta_abs), self.evaluator.module_steps - before)

    def reallocate(self, est: GradientEstimate, budget: Optional[float] = None) -> Tuple[int, ...]:
        v = np.maximum(np.nan_to_num(est.variances, nan=1.0), 1e-12)
        budget = float(np.sum([s.samples * s.cost for s in est.levels])) if budget is None else budget
        return tuple(int(x) for x in ml.allocation_for_budget(v, est.costs, budget))

    def bias_bound(self, theta_dim: int, c_hat: float, lmax: int) -> float:
        return ml.bias_bound(theta_dim, self.cfg.sigma, c_hat, self.eta(self.sizes[lmax]))

    def empirical_constant(self, est: GradientEstimate) -> float:
        """C_hat from level differences: |delta_l| <= C (eta_{n_l} + eta_{n_{l-1}})."""
        vals = []
        for s in est.levels[1:]:
            vals.append(s.delta_abs / (self.eta(s.n) + self.eta(self.sizes[s.level - 1])))
        return float(max(vals)) if vals else 0.0

    def needs_refinement(self, est: GradientEstimate, c_hat: float, tau_b: float, lmax: int,
                         max_levels: Optional[int] = None) -> bool:
        cap = self.cfg.max_levels if max_levels is None else max_levels
        if lmax >= cap:
            return False
        bound = self.bias_bound(est.gradient.size, c_hat, lmax)
        return bool(bound > tau_b * np.linalg.norm(est.gradient))
