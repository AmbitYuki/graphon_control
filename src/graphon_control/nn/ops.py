"""Array-namespace dispatch: the same expression runs on ndarrays and Tensors."""
from __future__ import annotations

from typing import Sequence

import numpy as np

from . import tensor as T
from .tensor import Tensor


def is_tensor(x) -> bool:
    return isinstance(x, Tensor)


def tanh(x):
    return x.tanh() if is_tensor(x) else np.tanh(x)


def relu(x):
    return x.relu() if is_tensor(x) else np.maximum(x, 0.0)


def exp(x):
    return x.exp() if is_tensor(x) else np.exp(x)


def log(x):
    return x.log() if is_tensor(x) else np.log(x)


def sqrt(x):
    return x.sqrt() if is_tensor(x) else np.sqrt(x)


def abs_(x):
    return x.abs() if is_tensor(x) else np.abs(x)


def sum_(x, axis=None, keepdims=False):
    return x.sum(axis=axis, keepdims=keepdims) if is_tensor(x) else np.sum(x, axis=axis, keepdims=keepdims)


def mean(x, axis=None, keepdims=False):
    return x.mean(axis=axis, keepdims=keepdims) if is_tensor(x) else np.mean(x, axis=axis, keepdims=keepdims)


def swapaxes(x, a1, a2):
    return x.swapaxes(a1, a2) if is_tensor(x) else np.swapaxes(x, a1, a2)


def reshape(x, shape):
    return x.reshape(shape) if is_tensor(x) else np.reshape(x, shape)


def concat(xs: Sequence, axis: int = -1):
    if any(is_tensor(x) for x in xs):
        return T.concat(xs, axis=axis)
    return np.concatenate(xs, axis=axis)


def stack(xs: Sequence, axis: int = 0):
    if any(is_tensor(x) for x in xs):
        return T.stack(xs, axis=axis)
    return np.stack(xs, axis=axis)


def clip(x, lo=None, hi=None):
    return x.clip(lo, hi) if is_tensor(x) else np.clip(x, lo, hi)


def maximum(a, b):
    if is_tensor(a):
        return a.maximum(b)
    if is_tensor(b):
        return b.maximum(a)
    return np.maximum(a, b)


def where(cond, a, b):
    if is_tensor(a) or is_tensor(b):
        return T.where(cond, a, b)
    return np.where(cond, a, b)


def spectral_norm(w):
    """Largest singular value over the last two axes."""
    if is_tensor(w):
        return T.spectral_norm(w)
    return np.linalg.norm(w, 2, axis=(-2, -1))


def value(x) -> np.ndarray:
    return x.data if is_tensor(x) else np.asarray(x)
