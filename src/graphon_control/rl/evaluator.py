"""Batched evaluation of returns J_n(Theta) for many parameter vectors on one instance."""
from __future__ import annotations

from typing import Optional, Sequence

import numpy as np

from ..core.morphology import Instance
from ..plants.base import ModularPlant
from ..plants.sim import rollout
from ..policies.graphon import BoundPolicy, GraphonNetwork


class ReturnEvaluator:
    def __init__(self, plant: ModularPlant, network: GraphonNetwork, horizon: Optional[int] = None,
                 max_batch: int = 64):
        self.plant, self.network = plant, network
        self.horizon = plant.horizon if horizon is None else horizon
        self.max_batch = max_batch
        self.module_steps = 0.0

    def returns(self, thetas: np.ndarray, inst: Instance, wirings: Optional[Sequence[object]] = None,
                noise_fn=None, plant: Optional[ModularPlant] = None) -> np.ndarray:
        plant = plant or self.plant
        thetas = np.atleast_2d(thetas)
        kmat = plant.coupling_matrix(inst.coords)
        out = np.empty(thetas.shape[0])
        for a in range(0, thetas.shape[0], self.max_batch):
            chunk = thetas[a:a + self.max_batch]
            params = self.network.layout.unflatten_batch(chunk)
            policy = BoundPolicy(self.network, params, inst, wirings)
            out[a:a + chunk.shape[0]] = rollout(plant, policy, inst, batch=chunk.shape[0], kmat=kmat,
                                                horizon=self.horizon, noise_fn=noise_fn).returns
        self.module_steps += thetas.shape[0] * self.horizon * inst.n * inst.n
        return out

    def level_cost(self, n: int) -> float:
        return float(self.horizon * n * n)
