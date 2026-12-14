"""Evaluation protocol: shared resampled morphologies, per-size returns and normalised scores."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Sequence

import numpy as np

from ..core.morphology import Instance, Morphology
from ..core.placement import grid_placement
from ..plants.base import ModularPlant
from ..plants.sim import rollout

PolicyFactory = Callable[[Instance], object]


@dataclass
class EvalConfig:
    n_morphs: int = 20
    horizon: Optional[int] = None
    placement: str = "centered"
    seed: int = 0


def sample_morphologies(plant: ModularPlant, count: int, seed: int) -> List[Morphology]:
    rng = np.random.default_rng(seed)
    return [plant.spec.family.sample(rng) for _ in range(count)]


def returns_at_size(plant: ModularPlant, factory: PolicyFactory, morphs: Sequence[Morphology], n: int,
                    cfg: EvalConfig) -> np.ndarray:
    placement = grid_placement(plant.space, n, cfg.placement)
    out = np.empty(len(morphs))
    for i, morph in enumerate(morphs):
        inst = morph.instantiate(placement)
        out[i] = rollout(plant, factory(inst), inst, horizon=cfg.horizon).returns[0]
    return out


def evaluate_sizes(plant: ModularPlant, factory: PolicyFactory, sizes: Sequence[int], cfg: EvalConfig,
                   morphs: Optional[Sequence[Morphology]] = None) -> Dict[int, np.ndarray]:
    morphs = morphs if morphs is not None else sample_morphologies(plant, cfg.n_morphs, cfg.seed)
    return {n: returns_at_size(plant, factory, morphs, n, cfg) for n in sizes}


def normalised(returns: Dict[int, np.ndarray], reference: Dict[int, float]) -> Dict[int, np.ndarray]:
    return {n: 100.0 * r / reference[n] for n, r in returns.items()}
