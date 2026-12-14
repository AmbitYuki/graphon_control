"""Specialist returns used as normalisers J_spec(n)."""
from __future__ import annotations

import json
import os
from typing import Dict, Optional

import numpy as np

from ..plants.base import ModularPlant
from ..plants.library import make_plant
from ..policies.baselines import build_actor_critic
from ..rl.ppo import ActorPolicy, PPOConfig, PPOTrainer
from .protocol import EvalConfig, evaluate_sizes


class SpecialistBank:
    """J_spec(n) per environment and size; best over specialist seeds, with a ceiling fallback."""

    def __init__(self, path: Optional[str] = None):
        self.path = path
        self.table: Dict[str, Dict[str, float]] = {}
        if path and os.path.exists(path):
            with open(path, "r", encoding="utf-8") as fh:
                self.table = json.load(fh)

    def get(self, env: str, n: int, plant: Optional[ModularPlant] = None) -> float:
        row = self.table.get(env, {})
        if str(n) in row:
            return row[str(n)]
        if plant is None:
            raise KeyError(f"no specialist for {env} at n={n}")
        return float(plant.horizon)

    def put(self, env: str, n: int, value: float) -> None:
        self.table.setdefault(env, {})[str(n)] = float(max(value, self.table.get(env, {}).get(str(n), -np.inf)))

    def save(self) -> None:
        if self.path:
            os.makedirs(os.path.dirname(os.path.abspath(self.path)), exist_ok=True)
            with open(self.path, "w", encoding="utf-8") as fh:
                json.dump(self.table, fh, indent=2)

    def reference(self, env: str, sizes, plant: Optional[ModularPlant] = None) -> Dict[int, float]:
        return {n: self.get(env, n, plant) for n in sizes}


def train_specialist(env: str, n: int, arch: str = "metamorph", budget_iterations: int = 400, seeds: int = 3,
                     hidden: int = 64, depth: int = 2, eval_cfg: Optional[EvalConfig] = None,
                     num_envs: int = 64, rollout_len: int = 64) -> float:
    """Best-of-seeds PPO specialist trained at a single module count."""
    best = -np.inf
    eval_cfg = eval_cfg or EvalConfig(n_morphs=5)
    for seed in range(seeds):
        plant = make_plant(env)
        sp = plant.spec
        rng = np.random.default_rng(seed)
        model = build_actor_critic(arch, sp.d_s, sp.d_a, sp.xi_dim + sp.space.q, rng, hidden=hidden, depth=depth,
                                   periodic=sp.space.periodic)
        PPOTrainer(plant, model, PPOConfig(iterations=budget_iterations, sizes=(n,), seed=seed, num_envs=num_envs,
                                           rollout_len=rollout_len, log_every=0)).train()
        score = evaluate_sizes(plant, lambda inst: ActorPolicy(model, inst), [n], eval_cfg)[n].mean()
        best = max(best, float(score))
    return best
