"""Actor/critic interface for policies trained by policy gradients."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np

from ..nn import MLP, Module, Parameter, Tensor, no_grad, ops
from ..nn import functional as F
from .graphon import GraphonNetwork


@dataclass
class Obs:
    """Batch of observations: states (E, n, d_s), morphology (E, n, p) and role coordinates (E, n, q)."""

    s: np.ndarray
    xi: np.ndarray
    coords: np.ndarray

    @property
    def desc(self) -> np.ndarray:
        return np.concatenate([self.xi, self.coords], axis=-1)

    def index(self, idx) -> "Obs":
        return Obs(self.s[idx], self.xi[idx], self.coords[idx])


class Actor(Module):
    def mean(self, obs: Obs) -> Tensor:
        raise NotImplementedError


class GraphonActor(Actor):
    """Graphon policy as a Gaussian-policy mean; parameters are Tensors with a leading axis of size one."""

    def __init__(self, network: GraphonNetwork, theta: np.ndarray):
        self.network = network
        raw = network.layout.unflatten(theta)
        self.p = {k: Parameter(v) for k, v in raw.items()}

    def named_parameters(self, prefix: str = ""):
        for k, v in self.p.items():
            yield prefix + k, v

    def mean(self, obs: Obs) -> Tensor:
        prep = self.network.prepare(self.p, obs.xi, obs.coords)
        return self.network.forward(prep, obs.s)

    def theta(self) -> np.ndarray:
        return self.network.layout.flatten({k: v.data[0] for k, v in self.p.items()})


class DeepSetsCritic(Module):
    def __init__(self, in_dim: int, hidden: int, rng: np.random.Generator):
        self.phi = MLP([in_dim, hidden, hidden], rng, activation="tanh")
        self.rho = MLP([hidden, hidden, 1], rng, activation="tanh")

    def forward(self, obs: Obs) -> Tensor:
        x = np.concatenate([obs.s, obs.desc], axis=-1)
        pooled = self.phi(x).mean(axis=-2)
        return self.rho(pooled).reshape(-1)


class ActorCritic(Module):
    def __init__(self, actor: Actor, critic: DeepSetsCritic, d_a: int, init_log_std: float = -0.7):
        self.actor = actor
        self.critic = critic
        self.log_std = Parameter(np.full(d_a, init_log_std))

    def act(self, obs: Obs, rng: np.random.Generator, deterministic: bool = False):
        with no_grad():
            mean = self.actor.mean(obs).data
        if deterministic:
            return mean, None
        std = np.exp(self.log_std.data)
        action = mean + std * rng.normal(size=mean.shape)
        logp = (-0.5 * ((action - mean) / std) ** 2 - self.log_std.data - 0.5 * np.log(2 * np.pi)).sum(axis=-1)
        return action, logp

    def evaluate(self, obs: Obs, action: np.ndarray):
        mean = self.actor.mean(obs)
        logp = F.gaussian_log_prob(action, mean, self.log_std)
        ent = F.gaussian_entropy(self.log_std)
        return logp, ent, self.critic(obs)

    def value(self, obs: Obs) -> np.ndarray:
        with no_grad():
            return self.critic(obs).data
