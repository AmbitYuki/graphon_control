"""Proximal policy optimisation for module-wise Gaussian policies (baselines, specialists, PPO ablation)."""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence

import numpy as np

from ..core.morphology import MorphologyFamily
from ..core.placement import grid_placement
from ..nn import Adam, clip_grad_norm, no_grad
from ..plants.base import ModularPlant
from ..policies.actor import ActorCritic, Obs
from ..utils.logging import MetricLogger


@dataclass
class PPOConfig:
    iterations: int = 200
    num_envs: int = 64
    rollout_len: int = 64
    epochs: int = 10
    minibatch: int = 256
    lr: float = 3e-4
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip: float = 0.2
    entropy_coef: float = 1e-3
    value_coef: float = 0.5
    max_grad_norm: float = 0.5
    normalize_advantage: bool = True
    sizes: Sequence[int] = (8, 16, 32)
    seed: int = 0
    log_every: int = 10
    reward_scale: float = 1.0


class VectorEnv:
    """E independent instances of one module count with their own morphology and initial profile."""

    def __init__(self, plant: ModularPlant, family: MorphologyFamily, n: int, num_envs: int, rng: np.random.Generator):
        self.plant, self.n, self.E = plant, n, num_envs
        placement = grid_placement(plant.space, n, "centered")
        insts = [family.sample(rng).instantiate(placement) for _ in range(num_envs)]
        self.coords = np.stack([i.coords for i in insts])
        self.xi = np.stack([i.xi for i in insts])
        self.s0 = np.stack([i.s0 for i in insts])
        self.kmat = plant.coupling_matrix(placement.coords)
        self.s = self.s0.copy()

    def reset(self) -> Obs:
        self.s = self.s0.copy()
        return self.obs()

    def obs(self) -> Obs:
        return Obs(self.s.copy(), self.xi, self.coords)

    def step(self, action: np.ndarray):
        r = self.plant.reward(self.s, action).mean(axis=-1)
        self.s = self.plant.step(self.s, action, self.xi, self.kmat)
        return self.obs(), r


def compute_gae(rewards: np.ndarray, values: np.ndarray, last_value: np.ndarray, gamma: float, lam: float):
    T = rewards.shape[0]
    adv = np.zeros_like(rewards)
    last = np.zeros_like(last_value)
    for t in reversed(range(T)):
        next_v = last_value if t == T - 1 else values[t + 1]
        delta = rewards[t] + gamma * next_v - values[t]
        last = delta + gamma * lam * last
        adv[t] = last
    return adv, adv + values


class PPOTrainer:
    def __init__(self, plant: ModularPlant, model: ActorCritic, config: PPOConfig, run_dir: Optional[str] = None):
        self.plant, self.model, self.cfg = plant, model, config
        self.rng = np.random.default_rng(config.seed)
        self.opt = Adam(model.parameters(), lr=config.lr)
        self.logger = MetricLogger(run_dir, filename="ppo.jsonl")

    def collect(self, env: VectorEnv):
        cfg = self.cfg
        obs = env.reset()
        buf = {"s": [], "a": [], "logp": [], "v": [], "r": []}
        for _ in range(cfg.rollout_len):
            action, logp = self.model.act(obs, self.rng)
            v = self.model.value(obs)
            buf["s"].append(obs.s)
            buf["a"].append(action)
            buf["logp"].append(logp)
            buf["v"].append(v)
            nxt, r = env.step(action)
            buf["r"].append(r * cfg.reward_scale)
            obs = nxt
        last_v = self.model.value(obs)
        arr = {k: np.stack(v) for k, v in buf.items()}
        adv, ret = compute_gae(arr["r"], arr["v"], last_v, cfg.gamma, cfg.gae_lambda)
        return arr, adv, ret

    def update(self, env: VectorEnv, arr, adv, ret) -> Dict[str, float]:
        cfg = self.cfg
        T, E = adv.shape
        flat = lambda x: x.reshape((T * E,) + x.shape[2:])
        s, a, old_logp = flat(arr["s"]), flat(arr["a"]), flat(arr["logp"])
        advf, retf = flat(adv), flat(ret)
        xi = np.broadcast_to(env.xi[None], (T,) + env.xi.shape).reshape((T * E,) + env.xi.shape[1:])
        coords = np.broadcast_to(env.coords[None], (T,) + env.coords.shape).reshape((T * E,) + env.coords.shape[1:])
        if cfg.normalize_advantage:
            advf = (advf - advf.mean()) / (advf.std() + 1e-8)
        stats = {"policy_loss": 0.0, "value_loss": 0.0, "entropy": 0.0, "approx_kl": 0.0}
        count = 0
        for _ in range(cfg.epochs):
            perm = self.rng.permutation(T * E)
            for start in range(0, T * E, cfg.minibatch):
                idx = perm[start:start + cfg.minibatch]
                obs = Obs(s[idx], xi[idx], coords[idx])
                logp, ent, value = self.model.evaluate(obs, a[idx])
                log_ratio = logp - old_logp[idx]
                ratio = log_ratio.exp()
                adv_t = advf[idx][:, None]
                surr1 = ratio * adv_t
                surr2 = ratio.clip(1 - cfg.clip, 1 + cfg.clip) * adv_t
                policy_loss = -_min(surr1, surr2).mean()
                value_loss = ((value - retf[idx]) * (value - retf[idx])).mean()
                loss = policy_loss + cfg.value_coef * value_loss - cfg.entropy_coef * ent.mean()
                self.opt.zero_grad()
                loss.backward()
                clip_grad_norm(self.model.parameters(), cfg.max_grad_norm)
                self.opt.step()
                stats["policy_loss"] += float(policy_loss.data)
                stats["value_loss"] += float(value_loss.data)
                stats["entropy"] += float(ent.data.mean())
                stats["approx_kl"] += float(((ratio.data - 1) - log_ratio.data).mean())
                count += 1
        return {k: v / max(count, 1) for k, v in stats.items()}

    def train(self, callback: Optional[Callable[[int, Dict[str, float]], None]] = None) -> List[Dict[str, float]]:
        cfg = self.cfg
        history = []
        t0 = time.time()
        for it in range(cfg.iterations):
            n = int(self.rng.choice(cfg.sizes))
            env = VectorEnv(self.plant, self.plant.spec.family, n, cfg.num_envs, self.rng)
            arr, adv, ret = self.collect(env)
            stats = self.update(env, arr, adv, ret)
            stats.update({"iter": it, "n": n, "mean_reward": float(arr["r"].mean()), "wall": time.time() - t0})
            history.append(stats)
            if cfg.log_every and it % cfg.log_every == 0:
                self.logger.log(stats, echo=False)
            if callback:
                callback(it, stats)
        return history


def _min(a, b):
    """Element-wise minimum of two Tensors."""
    return (a + b - (a - b).abs()) * 0.5


class ActorPolicy:
    """Adapter exposing a trained actor through the simulator's Policy protocol."""

    def __init__(self, model: ActorCritic, inst):
        self.model, self.inst = model, inst

    def act(self, s: np.ndarray, t: int = 0) -> np.ndarray:
        b = s.shape[0]
        xi = np.broadcast_to(self.inst.xi[None], (b,) + self.inst.xi.shape)
        coords = np.broadcast_to(self.inst.coords[None], (b,) + self.inst.coords.shape)
        mean, _ = self.model.act(Obs(s, xi, coords), np.random.default_rng(0), deterministic=True)
        return mean
