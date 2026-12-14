from __future__ import annotations

import numpy as np

from ..actor import Actor, ActorCritic, DeepSetsCritic, GraphonActor
from .gnn import SharedGNN
from .transformers import SWAT, URMA, AnyMorph, MetaMorph, ModuMorph

BASELINES = ("shared_gnn", "shared_gnn_sn", "metamorph", "swat", "anymorph", "modumorph", "urma")


def build_actor(name: str, d_s: int, d_a: int, desc_dim: int, rng: np.random.Generator, hidden: int = 64,
                depth: int = 3, heads: int = 4, periodic: bool = False) -> Actor:
    if name == "shared_gnn":
        return SharedGNN(d_s, d_a, desc_dim, hidden, depth, rng, periodic=periodic)
    if name == "shared_gnn_sn":
        return SharedGNN(d_s, d_a, desc_dim, hidden, depth, rng, spectral=True, periodic=periodic)
    if name == "metamorph":
        return MetaMorph(d_s, d_a, desc_dim, hidden, heads, depth, rng)
    if name == "swat":
        return SWAT(d_s, d_a, desc_dim, hidden, heads, depth, rng, periodic=periodic)
    if name == "anymorph":
        return AnyMorph(d_s, d_a, desc_dim, hidden, heads, depth, rng)
    if name == "modumorph":
        return ModuMorph(d_s, d_a, desc_dim, hidden, heads, depth, rng, periodic=periodic)
    if name == "urma":
        return URMA(d_s, d_a, desc_dim, hidden, heads, depth, rng)
    raise KeyError(name)


def build_actor_critic(name: str, d_s: int, d_a: int, desc_dim: int, rng: np.random.Generator, hidden: int = 64,
                       depth: int = 3, heads: int = 4, periodic: bool = False, critic_hidden: int = 64) -> ActorCritic:
    actor = build_actor(name, d_s, d_a, desc_dim, rng, hidden, depth, heads, periodic)
    critic = DeepSetsCritic(d_s + desc_dim, critic_hidden, rng)
    return ActorCritic(actor, critic, d_a)
