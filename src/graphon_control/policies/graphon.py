"""Graphon policy (Eq. graphon-policy): encoder, L kernel layers, decoder.

A single forward implementation operates on ndarrays (batched evaluation of perturbed parameter vectors) and on
Tensors (policy-gradient and certificate gradients). All parameters carry a leading axis of size 1 or B.
"""
from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

import numpy as np

from ..core import kernels as K
from ..core.wiring import SparseWiring
from ..nn import ops
from .params import ParamLayout


@dataclass
class GraphonSpec:
    d_s: int
    d_a: int
    xi_dim: int
    q: int
    d_h: int = 128
    layers: int = 3
    enc_hidden: int = 64
    dec_hidden: int = 64
    embed_dim: int = 4
    embed_hidden: int = 32
    kernel: str = "radial"
    rank: int = 8
    budget: str = "spectral"
    enc_cap: float = 1.0
    dec_cap: float = 1.0
    u_cap: float = 0.6
    v_cap: float = 0.55
    embed_cap: float = 1.0
    beta_cap: float = 0.5
    lambda_max: float = 1.15
    tau_min: float = 0.05
    tau_max: float = 2.0
    a_max: float = 1.0

    @property
    def d_cond(self) -> int:
        return self.xi_dim + self.q

    @property
    def d_in(self) -> int:
        return self.d_s + self.d_cond


def param_shapes(spec: GraphonSpec) -> "OrderedDict[str, tuple]":
    sh: "OrderedDict[str, tuple]" = OrderedDict()
    sh["enc_w1"] = (spec.d_in, spec.enc_hidden)
    sh["enc_b1"] = (1, spec.enc_hidden)
    sh["enc_w2"] = (spec.enc_hidden, spec.d_h)
    sh["enc_b2"] = (1, spec.d_h)
    for l in range(spec.layers):
        sh[f"U{l}"] = (spec.d_h, spec.d_h)
        sh[f"V{l}"] = (spec.d_h, spec.d_h)
        sh[f"bw{l}"] = (spec.d_cond, spec.d_h)
        sh[f"bb{l}"] = (1, spec.d_h)
        if spec.kernel == "radial":
            sh[f"ew1_{l}"] = (spec.d_cond, spec.embed_hidden)
            sh[f"eb1_{l}"] = (1, spec.embed_hidden)
            sh[f"ew2_{l}"] = (spec.embed_hidden, spec.embed_dim)
            sh[f"logtau{l}"] = (1, 1)
            sh[f"amp{l}"] = (1, 1)
        elif spec.kernel == "lowrank":
            sh[f"fw1_{l}"] = (spec.d_cond, spec.embed_hidden)
            sh[f"fb1_{l}"] = (1, spec.embed_hidden)
            sh[f"fw2_{l}"] = (spec.embed_hidden, spec.rank)
            sh[f"lam{l}"] = (1, spec.rank)
        else:
            raise ValueError(spec.kernel)
    sh["dec_w1"] = (spec.d_h + spec.d_cond, spec.dec_hidden)
    sh["dec_b1"] = (1, spec.dec_hidden)
    sh["dec_w2"] = (spec.dec_hidden, spec.d_a)
    sh["dec_b2"] = (1, spec.d_a)
    return sh


def _orthogonal(rng: np.random.Generator, shape, gain: float) -> np.ndarray:
    a = rng.normal(size=(max(shape), min(shape)))
    q, r = np.linalg.qr(a)
    q = q * np.sign(np.diag(r))
    q = q if shape[0] >= shape[1] else q.T
    return gain * q[: shape[0], : shape[1]]


def init_params(spec: GraphonSpec, rng: np.random.Generator) -> Dict[str, np.ndarray]:
    out: Dict[str, np.ndarray] = {}
    for name, shape in param_shapes(spec).items():
        if name.startswith(("U", "V")) and name[1:].isdigit():
            g = 0.45 if name[0] == "U" else 0.35
            out[name] = _orthogonal(rng, shape, g)
        elif name.startswith(("enc_w", "dec_w", "bw", "ew", "fw")):
            out[name] = _orthogonal(rng, shape, 0.7 if not name.startswith("dec_w2") else 0.3)
        elif name.startswith("logtau"):
            out[name] = np.full(shape, np.log(0.2))
        elif name.startswith("amp"):
            out[name] = np.full(shape, 0.8)
        elif name.startswith("lam"):
            out[name] = rng.normal(0.0, 0.5, size=shape)
        else:
            out[name] = np.zeros(shape)
    return out


def _cap(w, cap: float, enabled: bool):
    if not enabled:
        return w
    norm = ops.spectral_norm(w)
    scale = cap / ops.maximum(norm, cap)
    return w * scale[..., None, None]


@dataclass
class Prepared:
    """Parameter-dependent but state-independent quantities of one instance."""

    spec: GraphonSpec
    n: int
    cond: np.ndarray
    enc_w1: object
    enc_b1: object
    enc_w2: object
    enc_b2: object
    U: List[object]
    V: List[object]
    beta: List[object]
    W: List[object]
    dec_w1: object
    dec_b1: object
    dec_w2: object
    dec_b2: object
    wirings: Optional[Sequence[object]] = None
    tau: List[object] = field(default_factory=list)
    amp: List[object] = field(default_factory=list)


class GraphonNetwork:
    def __init__(self, spec: GraphonSpec):
        self.spec = spec
        self.layout = ParamLayout(param_shapes(spec))

    @property
    def num_parameters(self) -> int:
        return self.layout.size

    def init(self, rng: np.random.Generator) -> np.ndarray:
        return self.layout.flatten(init_params(self.spec, rng))

    def kernel_matrix(self, params, l: int, cond: np.ndarray):
        """W_l(x_i, x_j) on the instance with conditioning inputs ``cond`` of shape (1, n, d_cond)."""
        sp = self.spec
        on = sp.budget == "spectral"
        if sp.kernel == "radial":
            w1 = _cap(params[f"ew1_{l}"], sp.embed_cap, on)
            w2 = _cap(params[f"ew2_{l}"], sp.embed_cap, on)
            e = ops.tanh(cond @ w1 + params[f"eb1_{l}"]) @ w2
            tau = ops.clip(ops.exp(params[f"logtau{l}"]), sp.tau_min, sp.tau_max)
            amp = ops.tanh(params[f"amp{l}"])
            return K.radial_kernel(e, e, tau, amp), tau, amp
        w1 = _cap(params[f"fw1_{l}"], sp.embed_cap, on)
        w2 = _cap(params[f"fw2_{l}"], sp.embed_cap, on)
        u = ops.tanh(ops.tanh(cond @ w1 + params[f"fb1_{l}"]) @ w2)
        lam = ops.tanh(params[f"lam{l}"]) * (1.0 / sp.rank)
        return K.lowrank_kernel(u, u, lam), None, None

    def prepare(self, params, xi: np.ndarray, x: np.ndarray, wirings: Optional[Sequence[object]] = None) -> Prepared:
        sp = self.spec
        on = sp.budget == "spectral"
        cond = np.concatenate([xi, x], axis=-1)
        cond = cond[None] if cond.ndim == 2 else cond
        n = cond.shape[-2]
        U, V, beta, W, taus, amps = [], [], [], [], [], []
        for l in range(sp.layers):
            U.append(_cap(params[f"U{l}"], sp.u_cap, on))
            V.append(_cap(params[f"V{l}"], sp.v_cap, on))
            beta.append(cond @ _cap(params[f"bw{l}"], sp.beta_cap, on) + params[f"bb{l}"])
            if wirings is None or wirings[l] is None:
                w, tau, amp = self.kernel_matrix(params, l, cond)
                W.append(w)
                taus.append(tau)
                amps.append(amp)
            else:
                W.append(wirings[l])
        return Prepared(
            sp, n, cond,
            _cap(params["enc_w1"], sp.enc_cap, on), params["enc_b1"],
            _cap(params["enc_w2"], sp.enc_cap, on), params["enc_b2"],
            U, V, beta, W,
            _cap(params["dec_w1"], sp.dec_cap, on), params["dec_b1"],
            _cap(params["dec_w2"], sp.dec_cap, on), params["dec_b2"],
            wirings, taus, amps)

    @staticmethod
    def _aggregate(w, hv, n: int):
        if isinstance(w, SparseWiring):
            out = np.stack([w.matrix @ hv[b] for b in range(hv.shape[0])])
            return out / n
        if isinstance(w, np.ndarray) and w.ndim == 2 and w.shape[0] == n and getattr(w, "_wiring", False):
            return (w @ hv) / n
        return (w @ hv) / n

    def forward(self, prep: Prepared, s):
        sp = self.spec
        b = s.shape[0]
        cond = np.broadcast_to(prep.cond, (b,) + prep.cond.shape[1:])
        z = ops.concat([s, cond], axis=-1)
        h = ops.tanh(z @ prep.enc_w1 + prep.enc_b1) @ prep.enc_w2 + prep.enc_b2
        for l in range(sp.layers):
            agg = self._aggregate(prep.W[l], h @ prep.V[l], prep.n)
            h = ops.tanh(h @ prep.U[l] + agg + prep.beta[l])
        zd = ops.concat([h, cond], axis=-1)
        out = ops.tanh(zd @ prep.dec_w1 + prep.dec_b1) @ prep.dec_w2 + prep.dec_b2
        return ops.tanh(out * (1.0 / sp.a_max)) * sp.a_max

    def hidden_states(self, prep: Prepared, s):
        sp = self.spec
        b = s.shape[0]
        cond = np.broadcast_to(prep.cond, (b,) + prep.cond.shape[1:])
        h = ops.tanh(ops.concat([s, cond], axis=-1) @ prep.enc_w1 + prep.enc_b1) @ prep.enc_w2 + prep.enc_b2
        states = [h]
        for l in range(sp.layers):
            h = ops.tanh(h @ prep.U[l] + self._aggregate(prep.W[l], h @ prep.V[l], prep.n) + prep.beta[l])
            states.append(h)
        return states


class BoundPolicy:
    """A parameter set bound to an instance; implements the Policy protocol of the simulator."""

    def __init__(self, network: GraphonNetwork, params: Dict[str, np.ndarray], inst, wirings=None):
        self.network = network
        self.prepared = network.prepare(params, inst.xi, inst.coords, wirings)
        self.n = inst.n

    def act(self, s: np.ndarray, t: int = 0) -> np.ndarray:
        return self.network.forward(self.prepared, s)

    def kernel_matrices(self) -> List[np.ndarray]:
        return [np.asarray(w) for w in self.prepared.W if isinstance(w, np.ndarray)]
