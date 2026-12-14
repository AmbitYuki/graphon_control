"""Minimal module system: parameter registry, linear layers, normalisation, MLPs."""
from __future__ import annotations

from typing import Callable, Dict, Iterator, List, Optional, Sequence, Tuple

import numpy as np

from . import functional as F
from . import init
from .tensor import Parameter, Tensor, as_tensor, spectral_norm


class Module:
    def named_parameters(self, prefix: str = "") -> Iterator[Tuple[str, Parameter]]:
        for name, value in vars(self).items():
            full = f"{prefix}{name}"
            if isinstance(value, Parameter):
                yield full, value
            elif isinstance(value, Module):
                yield from value.named_parameters(full + ".")
            elif isinstance(value, (list, tuple)):
                for i, item in enumerate(value):
                    if isinstance(item, Module):
                        yield from item.named_parameters(f"{full}.{i}.")
                    elif isinstance(item, Parameter):
                        yield f"{full}.{i}", item
            elif isinstance(value, dict):
                for key, item in value.items():
                    if isinstance(item, Module):
                        yield from item.named_parameters(f"{full}.{key}.")
                    elif isinstance(item, Parameter):
                        yield f"{full}.{key}", item

    def parameters(self) -> List[Parameter]:
        return [p for _, p in self.named_parameters()]

    def zero_grad(self) -> None:
        for p in self.parameters():
            p.grad = None

    def num_parameters(self) -> int:
        return int(sum(p.data.size for p in self.parameters()))

    def state_dict(self) -> Dict[str, np.ndarray]:
        return {name: p.data.copy() for name, p in self.named_parameters()}

    def load_state_dict(self, state: Dict[str, np.ndarray]) -> None:
        for name, p in self.named_parameters():
            p.data[...] = state[name]

    def flat_parameters(self) -> np.ndarray:
        return np.concatenate([p.data.ravel() for p in self.parameters()])

    def load_flat(self, vec: np.ndarray) -> None:
        offset = 0
        for p in self.parameters():
            p.data[...] = vec[offset:offset + p.data.size].reshape(p.data.shape)
            offset += p.data.size

    def __call__(self, *args, **kwargs):
        return self.forward(*args, **kwargs)

    def forward(self, *args, **kwargs):
        raise NotImplementedError


class Linear(Module):
    def __init__(self, fan_in: int, fan_out: int, rng: np.random.Generator, bias: bool = True,
                 gain: float = 1.0, spectral_cap: Optional[float] = None):
        self.weight = Parameter(init.orthogonal(rng, fan_in, fan_out, gain))
        self.bias = Parameter(np.zeros(fan_out)) if bias else None
        self.spectral_cap = spectral_cap

    def effective_weight(self) -> Tensor:
        w = self.weight
        if self.spectral_cap is None:
            return w
        norm = spectral_norm(w)
        return w * (self.spectral_cap / norm.maximum(self.spectral_cap))

    def forward(self, x):
        y = as_tensor(x) @ self.effective_weight()
        return y + self.bias if self.bias is not None else y

    def lipschitz(self) -> float:
        return float(np.linalg.norm(self.effective_weight().data, 2))


class LayerNorm(Module):
    def __init__(self, dim: int, eps: float = 1e-5):
        self.gain = Parameter(np.ones(dim))
        self.shift = Parameter(np.zeros(dim))
        self.eps = eps

    def forward(self, x):
        return F.layer_norm(x, self.gain, self.shift, self.eps)


class Activation(Module):
    def __init__(self, kind: str = "tanh"):
        self.kind = kind

    def forward(self, x):
        x = as_tensor(x)
        if self.kind == "tanh":
            return x.tanh()
        if self.kind == "relu":
            return x.relu()
        if self.kind == "gelu":
            return F.gelu(x)
        if self.kind == "identity":
            return x
        raise ValueError(self.kind)


class Sequential(Module):
    def __init__(self, *layers: Module):
        self.layers = list(layers)

    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        return x


class MLP(Module):
    def __init__(self, sizes: Sequence[int], rng: np.random.Generator, activation: str = "tanh",
                 final_activation: str = "identity", spectral_cap: Optional[float] = None):
        self.linears = [Linear(a, b, rng, spectral_cap=spectral_cap) for a, b in zip(sizes[:-1], sizes[1:])]
        self.act = Activation(activation)
        self.final = Activation(final_activation)

    def forward(self, x):
        for i, lin in enumerate(self.linears):
            x = lin(x)
            x = self.final(x) if i == len(self.linears) - 1 else self.act(x)
        return x

    def lipschitz(self) -> float:
        return float(np.prod([lin.lipschitz() for lin in self.linears]))
