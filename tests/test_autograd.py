import numpy as np
import pytest

from graphon_control import nn
from graphon_control.nn import Tensor, gradcheck, ops


def rand(*shape, seed=0, grad=True):
    return Tensor(np.random.default_rng(seed).normal(size=shape), requires_grad=grad)


def test_elementwise_and_broadcast():
    a, b = rand(3, 4, seed=1), rand(4, seed=2)
    gradcheck(lambda t: (t[0] * t[1] + t[0] / (t[1] * t[1] + 2.0) - t[1]).tanh(), [a, b])


def test_matmul_batched():
    a, b = rand(2, 3, 4, seed=3), rand(4, 5, seed=4)
    gradcheck(lambda t: t[0] @ t[1], [a, b])
    c, d = rand(2, 3, 4, seed=5), rand(2, 4, 2, seed=6)
    gradcheck(lambda t: t[0] @ t[1], [c, d])


def test_reductions_and_indexing():
    a = rand(3, 4, 5, seed=7)
    gradcheck(lambda t: t[0].sum(axis=1).mean(axis=-1, keepdims=True) * t[0][:, 1:3, 2:].sum(), [a])
    gradcheck(lambda t: t[0][:, [0, 2, 2], :].sum(axis=0), [a])
    gradcheck(lambda t: t[0].max(axis=-1), [a])


def test_unary_ops():
    a = Tensor(np.random.default_rng(8).uniform(0.5, 2.0, size=(3, 3)), requires_grad=True)
    gradcheck(lambda t: t[0].log() + t[0].sqrt() + t[0].exp() * 0.1 + (t[0] ** 3), [a])


def test_concat_stack_where():
    a, b = rand(2, 3, seed=9), rand(2, 2, seed=10)
    gradcheck(lambda t: nn.concat([t[0], t[1]], axis=-1).tanh(), [a, b])
    gradcheck(lambda t: nn.stack([t[0], t[0] * 2.0], axis=0).sum(axis=0), [a])
    mask = np.array([[True, False, True], [False, True, False]])
    gradcheck(lambda t: nn.where(mask, t[0], t[0] * 3.0), [a])


def test_spectral_norm_gradient():
    w = rand(2, 4, 4, seed=11)
    gradcheck(lambda t: nn.spectral_norm(t[0]), [w], tol=1e-4)


def test_softmax_layernorm():
    x = rand(2, 5, 6, seed=12)
    gain, shift = rand(6, seed=13), rand(6, seed=14)
    gradcheck(lambda t: nn.functional.softmax(t[0]) * t[0], [x])
    gradcheck(lambda t: nn.functional.layer_norm(t[0], t[1], t[2]), [x, gain, shift], tol=1e-4)


def test_attention_block_gradients():
    rng = np.random.default_rng(0)
    block = nn.TransformerBlock(8, 2, 16, rng)
    x = rand(2, 5, 8, seed=15)
    params = block.parameters()

    def fn(t):
        return block(t[0]).sum()

    out = fn([x])
    out.backward()
    analytic = params[0].grad.copy()
    eps = 1e-6
    idx = (0, 0)
    base = params[0].data[idx]
    params[0].data[idx] = base + eps
    hi = float(fn([x]).data)
    params[0].data[idx] = base - eps
    lo = float(fn([x]).data)
    params[0].data[idx] = base
    assert abs((hi - lo) / (2 * eps) - analytic[idx]) < 1e-5


def test_ops_dispatch_agree():
    x = np.random.default_rng(0).normal(size=(3, 4))
    for name in ["tanh", "relu", "exp"]:
        assert np.allclose(getattr(ops, name)(Tensor(x)).data, getattr(ops, name)(x))
    assert np.allclose(ops.spectral_norm(Tensor(x)).data, ops.spectral_norm(x))


def test_adam_decreases_quadratic():
    p = nn.Parameter(np.array([3.0, -2.0]))
    opt = nn.Adam([p], lr=0.1)
    for _ in range(200):
        opt.zero_grad()
        (p * p).sum().backward()
        opt.step()
    assert np.linalg.norm(p.data) < 1e-2


def test_no_grad_context():
    a = rand(2, 2, seed=16)
    with nn.no_grad():
        b = a * 2.0
    assert not b.requires_grad
