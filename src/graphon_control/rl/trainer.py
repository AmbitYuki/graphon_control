"""Algorithm 1: certificate-regularised multilevel optimisation of a graphon policy."""
from __future__ import annotations

import json
import os
import time
from dataclasses import asdict, dataclass, field
from typing import Callable, Dict, List, Optional

import numpy as np

from ..core.placement import grid_placement
from ..nn.optim import VectorAdam, cosine_schedule
from ..plants.base import ModularPlant
from ..policies.graphon import GraphonNetwork
from ..utils.io import save_checkpoint
from ..utils.logging import MetricLogger
from .certificate import CertificateComputer, CertificateConfig
from .evaluator import ReturnEvaluator
from .mlmc import GradientEstimate, MLMCConfig, MultilevelGradient
from .regularizers import budget_penalty


@dataclass
class TrainConfig:
    iterations: int = 6000
    lr: float = 2e-3
    lr_floor: float = 0.0
    clip: float = 5.0
    lambda_c: float = 2.0
    lambda_L: float = 0.5
    r_min: Optional[float] = None
    theta_decay: Optional[float] = None
    n_ref: int = 16
    contour_points: int = 64
    tau_b: float = 0.2
    realloc_every: int = 200
    refine: bool = True
    initial_levels: int = 0
    certificate_every: int = 1
    probe_every: int = 10
    probe_samples: int = 8
    log_every: int = 10
    checkpoint_every: int = 500
    seed: int = 0
    horizon: Optional[int] = None
    mlmc: MLMCConfig = field(default_factory=MLMCConfig)

    def to_json(self) -> str:
        return json.dumps(asdict(self), default=float, indent=2)


@dataclass
class TrainResult:
    theta: np.ndarray
    history: List[Dict[str, float]]
    lmax: int
    samples: tuple
    module_steps: float


class CertifiedMultilevelTrainer:
    def __init__(self, plant: ModularPlant, network: GraphonNetwork, config: TrainConfig,
                 run_dir: Optional[str] = None):
        self.plant, self.network, self.cfg = plant, network, config
        self.rng = np.random.default_rng(config.seed)
        defaults = plant.spec.certificate_defaults()
        self.theta_decay = config.theta_decay if config.theta_decay is not None else defaults["theta"]
        self.r_min = config.r_min if config.r_min is not None else defaults["r_min"]
        self.evaluator = ReturnEvaluator(plant, network, config.horizon)
        self.estimator = MultilevelGradient(self.evaluator, plant.spec.family, plant.space, config.mlmc, self.rng)
        self.certifier = CertificateComputer(plant, network, CertificateConfig(
            n_ref=config.n_ref, theta=self.theta_decay, contour_points=config.contour_points))
        self.optimizer = VectorAdam(network.num_parameters, config.lr)
        self.logger = MetricLogger(run_dir)
        self.run_dir = run_dir
        self.theta = network.init(np.random.default_rng(config.seed + 1))
        self.lmax = min(config.initial_levels, config.mlmc.max_levels)
        self.samples = tuple(config.mlmc.samples)

    def penalty_direction(self, theta: np.ndarray) -> Dict[str, object]:
        out: Dict[str, object] = {"r_hat": float("nan"), "dir": np.zeros_like(theta), "active": False}
        if self.cfg.lambda_c > 0:
            morph = self.plant.spec.family.sample(self.rng)
            active_grad = self.cfg.lambda_c > 0
            res = self.certifier.compute(theta, morph, with_gradient=active_grad, rng=self.rng)
            out["r_hat"] = res.certificate.r_hat
            out["omega_ref"] = res.certificate.omega_ref
            if res.certificate.r_hat < self.r_min and res.gradient is not None:
                out["dir"] = self.cfg.lambda_c * res.gradient
                out["active"] = True
        return out

    def probe_constant(self) -> float:
        """C_hat from a small coupled sample of the next level: |delta_{l+1}| / (eta_{l+1} + eta_l)."""
        nxt = self.lmax + 1
        stats = self.estimator.level_term(self.theta, nxt, self.cfg.probe_samples)
        sizes = self.estimator.sizes
        return float(stats.delta_abs / (self.estimator.eta(sizes[nxt]) + self.estimator.eta(sizes[nxt - 1])))

    def step(self, k: int) -> Dict[str, float]:
        cfg = self.cfg
        est = self.estimator.estimate(self.theta, self.lmax, self.samples)
        direction = est.gradient.copy()
        cert = {"r_hat": float("nan"), "active": False}
        if cfg.lambda_c > 0 and k % cfg.certificate_every == 0:
            cert = self.penalty_direction(self.theta)
            direction = direction + cert["dir"]
        pen = 0.0
        if cfg.lambda_L > 0:
            pen, pen_grad = budget_penalty(self.network, self.theta)
            direction = direction - cfg.lambda_L * pen_grad
        norm = float(np.linalg.norm(direction))
        if norm > cfg.clip:
            direction = direction * (cfg.clip / norm)
        lr = cosine_schedule(cfg.lr, k, cfg.iterations, cfg.lr_floor)
        self.theta = self.optimizer.step(self.theta, direction, lr)
        if cfg.refine and self.lmax < cfg.mlmc.max_levels and k % cfg.probe_every == 0:
            c_hat = self.probe_constant()
            if self.estimator.needs_refinement(est, c_hat, cfg.tau_b, self.lmax):
                self.lmax += 1
        if cfg.realloc_every and (k + 1) % cfg.realloc_every == 0 and self.lmax >= 0:
            realloc = self.estimator.reallocate(est)
            pad = tuple(self.samples[len(realloc):])
            self.samples = realloc + pad
        return {
            "iter": k, "return": est.returns_finest, "grad_norm": float(np.linalg.norm(est.gradient)),
            "r_hat": cert["r_hat"], "cert_active": float(cert["active"]), "budget_excess": pen, "lmax": self.lmax,
            "lr": lr, "module_steps": self.evaluator.module_steps, "est_variance": est.total_variance(),
        }

    def train(self, callback: Optional[Callable[[int, Dict[str, float], "CertifiedMultilevelTrainer"], None]] = None,
              iterations: Optional[int] = None) -> TrainResult:
        iterations = self.cfg.iterations if iterations is None else iterations
        history: List[Dict[str, float]] = []
        t0 = time.time()
        for k in range(iterations):
            row = self.step(k)
            row["wall"] = time.time() - t0
            history.append(row)
            if self.cfg.log_every and k % self.cfg.log_every == 0:
                self.logger.log(row)
            if callback is not None:
                callback(k, row, self)
            if self.run_dir and self.cfg.checkpoint_every and (k + 1) % self.cfg.checkpoint_every == 0:
                save_checkpoint(os.path.join(self.run_dir, f"ckpt_{k + 1}.npz"), self.theta, self.cfg, history)
        if self.run_dir:
            save_checkpoint(os.path.join(self.run_dir, "final.npz"), self.theta, self.cfg, history)
        return TrainResult(self.theta.copy(), history, self.lmax, self.samples, self.evaluator.module_steps)
