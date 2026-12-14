"""Differentiable penalties of the objective (Eq. objective): operator-norm budget and effective norms."""
from __future__ import annotations

from typing import Dict, Tuple

import numpy as np

from ..nn import ops
from ..nn.tensor import Tensor
from ..policies.graphon import GraphonNetwork, _cap


def layer_norms(network: GraphonNetwork, params: Dict[str, object]):
    sp = network.spec
    on = sp.budget == "spectral"
    out = []
    for l in range(sp.layers):
        u = ops.spectral_norm(_cap(params[f"U{l}"], sp.u_cap, on))
        v = ops.spectral_norm(_cap(params[f"V{l}"], sp.v_cap, on))
        out.append(u + v)
    return out


def budget_penalty(network: GraphonNetwork, theta: np.ndarray, lambda_max: float = None) -> Tuple[float, np.ndarray]:
    """sum_l [Lambda_l(Theta) - Lambda_max]_+ and its (sub)gradient with respect to the flat parameter vector."""
    lam = network.spec.lambda_max if lambda_max is None else lambda_max
    tensors = network.layout.to_tensors(network.layout.unflatten(theta), True)
    total = None
    for norm in layer_norms(network, tensors):
        term = (norm - lam).relu()
        total = term if total is None else total + term
    value = float(total.data.sum())
    total.sum().backward()
    return value, network.layout.gradient_vector(tensors)


def effective_budget(network: GraphonNetwork, theta: np.ndarray) -> np.ndarray:
    params = network.layout.unflatten(theta)
    return np.array([float(n.data.max() if isinstance(n, Tensor) else np.max(n)) for n in layer_norms(network, params)])
