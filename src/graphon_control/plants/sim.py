"""Batched closed-loop rollouts and returns J_n."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional, Protocol

import numpy as np

from ..core.morphology import Instance
from .base import ModularPlant


class Policy(Protocol):
    def act(self, s: np.ndarray, t: int = 0) -> np.ndarray: ...


@dataclass
class Rollout:
    returns: np.ndarray
    states: Optional[np.ndarray] = None
    actions: Optional[np.ndarray] = None
    rewards: Optional[np.ndarray] = None


def _broadcast_state(s0: np.ndarray, batch: int) -> np.ndarray:
    return np.broadcast_to(s0, (batch,) + s0.shape[-2:]).copy() if s0.ndim == 2 else s0.copy()


def rollout(plant: ModularPlant, policy: Policy, inst: Instance, batch: int = 1, kmat: Optional[np.ndarray] = None,
            horizon: Optional[int] = None, record: bool = False, s_init: Optional[np.ndarray] = None,
            noise_fn: Optional[Callable[[int, np.ndarray], np.ndarray]] = None) -> Rollout:
    """J_n = sum_t (1/n) sum_i ell(s_i^t, a_i^t); batch dimension indexes independent policy copies."""
    horizon = plant.horizon if horizon is None else horizon
    kmat = plant.coupling_matrix(inst.coords) if kmat is None else kmat
    s = _broadcast_state(inst.s0 if s_init is None else s_init, batch)
    xi = inst.xi[None]
    total = np.zeros(batch)
    states, actions, rewards = ([], [], []) if record else (None, None, None)
    for t in range(horizon):
        a = policy.act(s, t)
        r = plant.reward(s, a)
        total += r.mean(axis=-1)
        if record:
            states.append(s.copy())
            actions.append(a.copy())
            rewards.append(r.copy())
        s = plant.step(s, a, xi, kmat)
        if noise_fn is not None:
            s = plant.project(s + noise_fn(t, s))
    if record:
        return Rollout(total, np.stack(states), np.stack(actions), np.stack(rewards))
    return Rollout(total)


def one_step_map(plant: ModularPlant, policy: Policy, inst: Instance, kmat: Optional[np.ndarray] = None):
    """Closed-loop one-step map s -> step(s, pi(s)) on flattened states of shape (n * d_s,)."""
    kmat = plant.coupling_matrix(inst.coords) if kmat is None else kmat
    n, d = inst.n, plant.d_s
    xi = inst.xi[None]

    def f(flat: np.ndarray) -> np.ndarray:
        s = flat.reshape(1, n, d)
        a = policy.act(s, 0)
        return plant.step(s, a, xi, kmat).reshape(-1)

    return f
