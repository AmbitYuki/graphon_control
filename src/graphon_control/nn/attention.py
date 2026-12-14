"""Multi-head attention and transformer blocks with optional additive score biases."""
from __future__ import annotations

from typing import Optional

import numpy as np

from . import functional as F
from .modules import LayerNorm, Linear, Module
from .tensor import Parameter, Tensor, as_tensor


class MultiHeadAttention(Module):
    def __init__(self, dim: int, heads: int, rng: np.random.Generator):
        assert dim % heads == 0
        self.dim, self.heads, self.dh = dim, heads, dim // heads
        self.wq = Linear(dim, dim, rng)
        self.wk = Linear(dim, dim, rng)
        self.wv = Linear(dim, dim, rng)
        self.wo = Linear(dim, dim, rng)

    def _split(self, x: Tensor) -> Tensor:
        b, n, _ = x.shape
        return x.reshape(b, n, self.heads, self.dh).swapaxes(1, 2)

    def forward(self, x, score_bias: Optional[np.ndarray] = None, key_mask: Optional[np.ndarray] = None):
        x = as_tensor(x)
        b, n, _ = x.shape
        q, k, v = self._split(self.wq(x)), self._split(self.wk(x)), self._split(self.wv(x))
        scores = (q @ k.swapaxes(-1, -2)) * (1.0 / np.sqrt(self.dh))
        if score_bias is not None:
            scores = scores + score_bias
        if key_mask is not None:
            scores = scores + np.where(key_mask[:, None, None, :], 0.0, -1e9)
        attn = F.softmax(scores, axis=-1)
        out = (attn @ v).swapaxes(1, 2).reshape(b, n, self.dim)
        return self.wo(out)


class TransformerBlock(Module):
    def __init__(self, dim: int, heads: int, hidden: int, rng: np.random.Generator):
        self.attn = MultiHeadAttention(dim, heads, rng)
        self.norm1 = LayerNorm(dim)
        self.norm2 = LayerNorm(dim)
        self.ff1 = Linear(dim, hidden, rng)
        self.ff2 = Linear(hidden, dim, rng)

    def forward(self, x, score_bias=None, key_mask=None):
        x = as_tensor(x)
        x = x + self.attn(self.norm1(x), score_bias, key_mask)
        h = F.gelu(self.ff1(self.norm2(x)))
        return x + self.ff2(h)


class TransformerEncoder(Module):
    def __init__(self, dim: int, heads: int, hidden: int, depth: int, rng: np.random.Generator):
        self.blocks = [TransformerBlock(dim, heads, hidden, rng) for _ in range(depth)]
        self.norm = LayerNorm(dim)

    def forward(self, x, score_bias=None, key_mask=None):
        for block in self.blocks:
            x = block(x, score_bias, key_mask)
        return self.norm(x)
