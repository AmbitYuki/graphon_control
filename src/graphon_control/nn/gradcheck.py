"""Finite-difference verification of Tensor gradients."""
from __future__ import annotations

from typing import Callable, Sequence

import numpy as np

from .tensor import Tensor


def numerical_grad(fn: Callable[[Sequence[Tensor]], Tensor], inputs: Sequence[Tensor], index: int,
                   eps: float = 1e-6) -> np.ndarray:
    base = inputs[index].data
    grad = np.zeros_like(base)
    it = np.nditer(base, flags=["multi_index"])
    for _ in it:
        pos = it.multi_index
        orig = base[pos]
        base[pos] = orig + eps
        hi = float(fn(inputs).data.sum())
        base[pos] = orig - eps
        lo = float(fn(inputs).data.sum())
        base[pos] = orig
        grad[pos] = (hi - lo) / (2 * eps)
    return grad


def gradcheck(fn: Callable[[Sequence[Tensor]], Tensor], inputs: Sequence[Tensor], eps: float = 1e-6,
              tol: float = 1e-5) -> float:
    for t in inputs:
        t.grad = None
    out = fn(inputs)
    out.backward(np.ones_like(out.data))
    worst = 0.0
    for i, t in enumerate(inputs):
        if not t.requires_grad:
            continue
        num = numerical_grad(fn, inputs, i, eps)
        err = float(np.max(np.abs(num - t.grad)) / (1.0 + np.max(np.abs(num))))
        worst = max(worst, err)
    if worst > tol:
        raise AssertionError(f"gradient mismatch {worst:.3e}")
    return worst
