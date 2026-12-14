"""Ablation variants of the training procedure and of the policy class (Table ablation)."""
from __future__ import annotations

import copy
from dataclasses import dataclass, replace
from typing import Callable, Dict, Optional, Tuple

from ..policies.graphon import GraphonSpec
from ..rl.mlmc import MLMCConfig
from ..rl.trainer import TrainConfig


@dataclass
class Variant:
    name: str
    description: str
    train: TrainConfig
    spec: GraphonSpec
    optimiser: str = "multilevel"


def _with_mlmc(cfg: TrainConfig, **kw) -> TrainConfig:
    return replace(cfg, mlmc=replace(cfg.mlmc, **kw))


def build_variants(base_train: TrainConfig, base_spec: GraphonSpec, largest_training_size: int) -> Dict[str, Variant]:
    full = Variant("full", "Full method", base_train, base_spec)
    out = {"full": full}
    out["no_stability"] = Variant("no_stability", "lambda_c = 0", replace(base_train, lambda_c=0.0), base_spec)
    out["no_budget"] = Variant("no_budget", "lambda_L = 0, no spectral caps", replace(base_train, lambda_L=0.0),
                               replace(base_spec, budget="none"))
    out["no_regularizers"] = Variant("no_regularizers", "both regularizers removed",
                                     replace(base_train, lambda_c=0.0, lambda_L=0.0), replace(base_spec, budget="none"))
    out["single_resolution"] = Variant(
        "single_resolution", "single resolution at the largest training size",
        _with_mlmc(replace(base_train, refine=False, initial_levels=0), n0=largest_training_size, max_levels=0,
                   samples=(base_train.mlmc.samples[0],)), base_spec)
    out["uncoupled"] = Variant("uncoupled", "multilevel with independent perturbations per level",
                               _with_mlmc(base_train, coupled=False), base_spec)
    out["fixed_levels"] = Variant("fixed_levels", "all levels from the start, no refinement rule",
                                  replace(base_train, refine=False, initial_levels=base_train.mlmc.max_levels),
                                  base_spec)
    out["low_rank"] = Variant("low_rank", "rank-8 kernels", base_train, replace(base_spec, kernel="lowrank", rank=8))
    out["ppo"] = Variant("ppo", "graphon policy trained by PPO without regularizers", base_train,
                         replace(base_spec, budget="none"), optimiser="ppo")
    return out
