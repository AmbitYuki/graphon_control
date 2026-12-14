"""Differentiable building blocks shared by all learned policies."""
from __future__ import annotations

import numpy as np

from . import ops
from .tensor import Tensor, as_tensor


def softmax(x, axis: int = -1):
    x = as_tensor(x)
    shifted = x - Tensor(x.data.max(axis=axis, keepdims=True))
    e = shifted.exp()
    return e / e.sum(axis=axis, keepdims=True)


def log_softmax(x, axis: int = -1):
    x = as_tensor(x)
    shifted = x - Tensor(x.data.max(axis=axis, keepdims=True))
    return shifted - shifted.exp().sum(axis=axis, keepdims=True).log()


def layer_norm(x, gain, bias, eps: float = 1e-5):
    x = as_tensor(x)
    mu = x.mean(axis=-1, keepdims=True)
    centred = x - mu
    var = (centred * centred).mean(axis=-1, keepdims=True)
    return centred / (var + eps).sqrt() * gain + bias


def gelu(x):
    x = as_tensor(x)
    inner = (x + (x * x * x) * 0.044715) * np.sqrt(2.0 / np.pi)
    return x * 0.5 * (inner.tanh() + 1.0)


def mse_loss(pred, target):
    d = as_tensor(pred) - as_tensor(target)
    return (d * d).mean()


def gaussian_log_prob(action, mean, log_std):
    """Sum over the last axis of the diagonal Gaussian log-density."""
    action, mean, log_std = as_tensor(action), as_tensor(mean), as_tensor(log_std)
    z = (action - mean) / log_std.exp()
    return (z * z * -0.5 - log_std - 0.5 * np.log(2.0 * np.pi)).sum(axis=-1)


def gaussian_entropy(log_std):
    log_std = as_tensor(log_std)
    return (log_std + 0.5 * np.log(2.0 * np.pi * np.e)).sum(axis=-1)


def dropout_free(x):
    return x


def one_hot(index: np.ndarray, depth: int) -> np.ndarray:
    out = np.zeros(index.shape + (depth,))
    np.put_along_axis(out, index[..., None], 1.0, axis=-1)
    return out
