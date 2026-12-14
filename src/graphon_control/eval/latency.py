"""Inference latency of dense and sparse graphon policies as a function of n (Table latency)."""
from __future__ import annotations

from typing import Dict, Optional, Sequence

import numpy as np

from ..core.morphology import Morphology
from ..core.placement import grid_placement
from ..core.wiring import sample_wiring
from ..plants.base import ModularPlant
from ..policies.graphon import BoundPolicy, GraphonNetwork
from ..utils.timing import benchmark


def step_latency(plant: ModularPlant, network: GraphonNetwork, theta: np.ndarray, morph: Morphology, n: int,
                 degree: Optional[int] = None, repeats: int = 10) -> Dict[str, float]:
    inst = morph.instantiate(grid_placement(plant.space, n, "centered"))
    params = network.layout.unflatten(theta)
    dense = BoundPolicy(network, params, inst)
    policy = dense
    if degree is not None:
        rng = np.random.default_rng(0)
        policy = BoundPolicy(network, params, inst, [sample_wiring(np.asarray(w)[0], degree, rng) for w in dense.prepared.W])
    s = inst.s0[None].copy()
    stats = benchmark(lambda: policy.act(s), repeats=repeats, warmup=2)
    return {k: v * 1e3 for k, v in stats.items()}


def latency_table(plant: ModularPlant, network: GraphonNetwork, theta: np.ndarray, morph: Morphology,
                  sizes: Sequence[int], degrees: Sequence[int], repeats: int = 10) -> Dict[str, Dict[int, float]]:
    table: Dict[str, Dict[int, float]] = {"dense": {}}
    for d in degrees:
        table[f"D={d}"] = {}
    for n in sizes:
        table["dense"][n] = step_latency(plant, network, theta, morph, n, None, repeats)["median"]
        for d in degrees:
            if d <= n:
                table[f"D={d}"][n] = step_latency(plant, network, theta, morph, n, d, repeats)["median"]
    return table
