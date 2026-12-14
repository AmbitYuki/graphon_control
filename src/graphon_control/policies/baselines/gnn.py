"""Shared-GNN message passing (NerveNet-style) with optional spectral normalisation."""
from __future__ import annotations

import numpy as np

from ...nn import MLP, Linear, Module, Tensor, as_tensor
from ..actor import Obs
from .common import ModuleActor, knn_adjacency


class GNNLayer(Module):
    def __init__(self, dim: int, rng: np.random.Generator, cap):
        self.self_lin = Linear(dim, dim, rng, spectral_cap=cap)
        self.msg_lin = Linear(dim, dim, rng, bias=False, spectral_cap=cap)

    def forward(self, h, adj):
        return (self.self_lin(h) + (adj @ self.msg_lin(h))).tanh()


class SharedGNN(ModuleActor):
    def __init__(self, d_s: int, d_a: int, desc_dim: int, hidden: int, layers: int, rng: np.random.Generator,
                 neighbours: int = 8, spectral: bool = False, periodic: bool = False):
        super().__init__(d_s, d_a, desc_dim)
        cap = 1.0 if spectral else None
        self.embed = Linear(d_s + desc_dim, hidden, rng, spectral_cap=cap)
        self.layers = [GNNLayer(hidden, rng, cap) for _ in range(layers)]
        self.out = Linear(hidden, d_a, rng, spectral_cap=cap)
        self.small_init(self.out)
        self.neighbours, self.periodic = neighbours, periodic

    def mean(self, obs: Obs):
        adj = knn_adjacency(obs.coords, self.neighbours, self.periodic)
        h = self.embed(np.concatenate([obs.s, obs.desc], axis=-1)).tanh()
        for layer in self.layers:
            h = layer(h, adj)
        return self.out(h)
