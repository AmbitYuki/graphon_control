"""Shared pieces of the baseline architectures."""
from __future__ import annotations

from typing import Optional

import numpy as np

from ...nn import MLP, Linear, Module, Parameter, Tensor, as_tensor, ops
from ..actor import Actor, Obs


def knn_adjacency(coords: np.ndarray, k: int, periodic: bool = False) -> np.ndarray:
    """Row-normalised k-nearest-neighbour adjacency for batched coordinates (E, n, q)."""
    diff = np.abs(coords[:, :, None, :] - coords[:, None, :, :])
    if periodic:
        diff = np.minimum(diff, 1.0 - diff)
    d = np.sqrt((diff ** 2).sum(-1))
    e, n, _ = d.shape
    k = min(k, n - 1)
    order = np.argsort(d, axis=-1)[:, :, 1:k + 1]
    adj = np.zeros_like(d)
    np.put_along_axis(adj, order, 1.0 / max(k, 1), axis=-1)
    return adj


def distance_buckets(coords: np.ndarray, buckets: int, scale: float = 0.5, periodic: bool = False) -> np.ndarray:
    diff = np.abs(coords[:, :, None, :] - coords[:, None, :, :])
    if periodic:
        diff = np.minimum(diff, 1.0 - diff)
    d = np.sqrt((diff ** 2).sum(-1))
    return np.minimum((d / scale * buckets).astype(int), buckets - 1)


def sinusoidal_encoding(coords: np.ndarray, dim: int) -> np.ndarray:
    """Fixed sinusoidal features of the first role coordinate (traversal-style positional encoding)."""
    pos = coords[..., :1]
    freqs = 2.0 ** np.arange(dim // 2)
    ang = np.pi * pos * freqs
    return np.concatenate([np.sin(ang), np.cos(ang)], axis=-1)[..., :dim]


class ModuleActor(Actor):
    """Base class: tokens -> per-module action means; the final layer is initialised small."""

    def __init__(self, d_s: int, d_a: int, desc_dim: int):
        self.d_s, self.d_a, self.desc_dim = d_s, d_a, desc_dim

    @staticmethod
    def small_init(linear: Linear, scale: float = 0.01) -> None:
        linear.weight.data *= scale
