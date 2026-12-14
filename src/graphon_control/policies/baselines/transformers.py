"""Transformer-based morphology-generalist policies: MetaMorph, SWAT, AnyMorph, ModuMorph, URMA."""
from __future__ import annotations

import numpy as np

from ...nn import MLP, LayerNorm, Linear, Module, MultiHeadAttention, Parameter, Tensor, TransformerBlock, as_tensor
from ...nn import functional as F
from ...nn import ops
from ..actor import Obs
from .common import ModuleActor, distance_buckets, knn_adjacency, sinusoidal_encoding


class MetaMorph(ModuleActor):
    """Plain transformer over module tokens that carry state and morphological context."""

    def __init__(self, d_s, d_a, desc_dim, dim, heads, depth, rng, ff_mult: int = 2):
        super().__init__(d_s, d_a, desc_dim)
        self.embed = Linear(d_s + desc_dim, dim, rng)
        self.blocks = [TransformerBlock(dim, heads, ff_mult * dim, rng) for _ in range(depth)]
        self.norm = LayerNorm(dim)
        self.out = Linear(dim, d_a, rng)
        self.small_init(self.out)

    def mean(self, obs: Obs):
        h = self.embed(np.concatenate([obs.s, obs.desc], axis=-1))
        for b in self.blocks:
            h = b(h)
        return self.out(self.norm(h))


class SWAT(ModuleActor):
    """Structure-aware transformer: distance-bucket attention biases and positional encodings."""

    def __init__(self, d_s, d_a, desc_dim, dim, heads, depth, rng, buckets: int = 8, periodic: bool = False,
                 ff_mult: int = 2):
        super().__init__(d_s, d_a, desc_dim)
        self.dim, self.heads, self.buckets, self.periodic = dim, heads, buckets, periodic
        self.embed = Linear(d_s + desc_dim, dim, rng)
        self.blocks = [TransformerBlock(dim, heads, ff_mult * dim, rng) for _ in range(depth)]
        self.bias_tables = [Parameter(np.zeros((heads, buckets))) for _ in range(depth)]
        self.norm = LayerNorm(dim)
        self.out = Linear(dim, d_a, rng)
        self.small_init(self.out)

    def mean(self, obs: Obs):
        h = self.embed(np.concatenate([obs.s, obs.desc], axis=-1)) + sinusoidal_encoding(obs.coords, self.dim) * 0.1
        idx = distance_buckets(obs.coords, self.buckets, periodic=self.periodic)
        for block, table in zip(self.blocks, self.bias_tables):
            bias = table[:, idx].swapaxes(0, 1)
            h = block(h, score_bias=bias)
        return self.out(self.norm(h))


class AnyMorph(ModuleActor):
    """State transformer with a morphology encoder; actions are decoded from state and morphology embeddings."""

    def __init__(self, d_s, d_a, desc_dim, dim, heads, depth, rng, ff_mult: int = 2):
        super().__init__(d_s, d_a, desc_dim)
        self.state_embed = Linear(d_s, dim, rng)
        self.morph_enc = MLP([desc_dim, dim, dim], rng, activation="tanh")
        self.blocks = [TransformerBlock(dim, heads, ff_mult * dim, rng) for _ in range(depth)]
        self.norm = LayerNorm(dim)
        self.dec = MLP([2 * dim, dim, d_a], rng, activation="tanh")
        self.small_init(self.dec.linears[-1])

    def mean(self, obs: Obs):
        m = self.morph_enc(obs.desc)
        h = self.state_embed(obs.s) + m
        for b in self.blocks:
            h = b(h)
        return self.dec(ops.concat([self.norm(h), m], axis=-1))


class ModuMorph(ModuleActor):
    """Hypernetwork-style FiLM modulation of each block by the morphology embedding, plus adjacency bias."""

    def __init__(self, d_s, d_a, desc_dim, dim, heads, depth, rng, neighbours: int = 4, periodic: bool = False,
                 ff_mult: int = 2):
        super().__init__(d_s, d_a, desc_dim)
        self.dim, self.neighbours, self.periodic = dim, neighbours, periodic
        self.embed = Linear(d_s + desc_dim, dim, rng)
        self.morph_enc = MLP([desc_dim, dim, dim], rng, activation="tanh")
        self.blocks = [TransformerBlock(dim, heads, ff_mult * dim, rng) for _ in range(depth)]
        self.film = [Linear(dim, 2 * dim, rng, gain=0.1) for _ in range(depth)]
        self.adj_bias = [Parameter(np.zeros((heads, 1, 1))) for _ in range(depth)]
        self.norm = LayerNorm(dim)
        self.out = Linear(dim, d_a, rng)
        self.small_init(self.out)

    def mean(self, obs: Obs):
        m = self.morph_enc(obs.desc)
        adj = (knn_adjacency(obs.coords, self.neighbours, self.periodic) > 0).astype(np.float64)
        h = self.embed(np.concatenate([obs.s, obs.desc], axis=-1))
        for block, film, ab in zip(self.blocks, self.film, self.adj_bias):
            g = film(m)
            scale, shift = g[..., :self.dim], g[..., self.dim:]
            bias = ab * adj[:, None, :, :]
            h = block(h * (scale + 1.0) + shift, score_bias=bias)
        return self.out(self.norm(h))


class URMA(ModuleActor):
    """Universal morphology architecture: per-module encoders, attention pooling, shared core, conditioned decoder."""

    def __init__(self, d_s, d_a, desc_dim, dim, heads, depth, rng):
        super().__init__(d_s, d_a, desc_dim)
        self.desc_enc = MLP([desc_dim, dim], rng, activation="tanh")
        self.mod_enc = MLP([d_s + dim, dim, dim], rng, activation="tanh")
        self.key = Linear(dim, dim, rng)
        self.query = Parameter(rng.normal(0, 0.3, size=(1, 1, dim)))
        self.core = MLP([dim] + [dim] * depth + [dim], rng, activation="tanh")
        self.dec = MLP([2 * dim, dim, d_a], rng, activation="tanh")
        self.small_init(self.dec.linears[-1])
        self.dim = dim

    def mean(self, obs: Obs):
        e = self.desc_enc(obs.desc)
        z = self.mod_enc(ops.concat([obs.s, e], axis=-1))
        scores = (self.key(e) * self.query).sum(axis=-1, keepdims=True) * (1.0 / np.sqrt(self.dim))
        w = F.softmax(scores, axis=-2)
        g = (w * z).sum(axis=-2, keepdims=True)
        core = self.core(g)
        broadcast = core + z * 0.0
        return self.dec(ops.concat([broadcast, e], axis=-1))
