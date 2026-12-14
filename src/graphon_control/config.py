"""YAML configuration: loading, defaults merging and construction of the experiment objects."""
from __future__ import annotations

import copy
import os
from dataclasses import fields
from typing import Any, Dict, Optional, Tuple

import yaml

from .plants.base import ModularPlant
from .plants.library import make_plant
from .policies.graphon import GraphonNetwork, GraphonSpec
from .rl.mlmc import MLMCConfig
from .rl.ppo import PPOConfig
from .rl.trainer import TrainConfig

DEFAULTS: Dict[str, Any] = {
    "env": "myriapod",
    "seed": 0,
    "horizon": None,
    "output": "runs/default",
    "policy": {"d_h": 128, "layers": 3, "embed_dim": 4, "embed_hidden": 32, "enc_hidden": 64, "dec_hidden": 64,
               "kernel": "radial", "budget": "spectral", "lambda_max": 1.15},
    "train": {"iterations": 6000, "lr": 2.0e-3, "clip": 5.0, "lambda_c": 2.0, "lambda_L": 0.5, "n_ref": 16,
              "contour_points": 64, "tau_b": 0.2, "realloc_every": 200,
              "mlmc": {"n0": 8, "ratio": None, "max_levels": 2, "samples": [256, 64, 16], "sigma": 0.05}},
    "ppo": {"iterations": 200, "num_envs": 256, "rollout_len": 64, "epochs": 10, "minibatch": 1024, "lr": 3.0e-4},
    "eval": {"n_morphs": 20, "seeds": 5},
}


def deep_update(base: Dict[str, Any], new: Dict[str, Any]) -> Dict[str, Any]:
    out = copy.deepcopy(base)
    for k, v in new.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_update(out[k], v)
        else:
            out[k] = v
    return out


def load_config(path: Optional[str] = None, overrides: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    cfg = copy.deepcopy(DEFAULTS)
    if path:
        with open(path, "r", encoding="utf-8") as fh:
            cfg = deep_update(cfg, yaml.safe_load(fh) or {})
    if overrides:
        cfg = deep_update(cfg, overrides)
    return cfg


def parse_overrides(items) -> Dict[str, Any]:
    """Convert ['train.lr=1e-3', 'env=platoon'] into a nested dictionary."""
    out: Dict[str, Any] = {}
    for item in items or []:
        key, _, raw = item.partition("=")
        try:
            value = int(raw)
        except ValueError:
            try:
                value = float(raw)
            except ValueError:
                value = yaml.safe_load(raw)
        node = out
        parts = key.split(".")
        for p in parts[:-1]:
            node = node.setdefault(p, {})
        node[parts[-1]] = value
    return out


def build_plant(cfg: Dict[str, Any]) -> ModularPlant:
    return make_plant(cfg["env"], cfg.get("horizon"))


def build_spec(cfg: Dict[str, Any], plant: ModularPlant) -> GraphonSpec:
    sp = plant.spec
    kwargs = {k: v for k, v in cfg["policy"].items() if k in {f.name for f in fields(GraphonSpec)}}
    return GraphonSpec(d_s=sp.d_s, d_a=sp.d_a, xi_dim=sp.xi_dim, q=sp.space.q, a_max=sp.a_max, **kwargs)


def build_train_config(cfg: Dict[str, Any], plant: ModularPlant) -> TrainConfig:
    t = copy.deepcopy(cfg["train"])
    m = t.pop("mlmc")
    if m.get("ratio") is None:
        m["ratio"] = plant.spec.level_ratio
    m["samples"] = tuple(m["samples"])
    names = {f.name for f in fields(TrainConfig)}
    return TrainConfig(mlmc=MLMCConfig(**m), seed=cfg["seed"], horizon=cfg.get("horizon"),
                       **{k: v for k, v in t.items() if k in names and k not in ("mlmc", "seed", "horizon")})


def build_ppo_config(cfg: Dict[str, Any], plant: ModularPlant) -> PPOConfig:
    p = dict(cfg["ppo"])
    p.setdefault("sizes", tuple(plant.spec.training_sizes))
    p["sizes"] = tuple(p["sizes"])
    p["seed"] = cfg["seed"]
    return PPOConfig(**p)


def build_all(cfg: Dict[str, Any]) -> Tuple[ModularPlant, GraphonNetwork, TrainConfig]:
    plant = build_plant(cfg)
    network = GraphonNetwork(build_spec(cfg, plant))
    return plant, network, build_train_config(cfg, plant)
