"""One-factor-at-a-time sensitivity sweeps (Table sens)."""
from __future__ import annotations

from dataclasses import replace
from typing import Any, Callable, Dict, List, Sequence, Tuple

from ..policies.graphon import GraphonSpec
from ..rl.mlmc import MLMCConfig
from ..rl.trainer import TrainConfig

GRIDS: Dict[str, Sequence[Any]] = {
    "ratio": (2, 4),
    "sigma": (0.02, 0.05, 0.1),
    "n0": (4, 8, 16),
    "lambda_c": (0.0, 0.5, 2.0, 8.0),
    "r_min": (0.5, 1.0, 2.0),
    "tau_init": (0.1, 0.2, 0.4),
}


def apply_override(cfg: TrainConfig, spec: GraphonSpec, key: str, value) -> Tuple[TrainConfig, GraphonSpec, Dict[str, Any]]:
    """Return modified configs; r_min and tau_init are scalings of the default, reported in ``extra``."""
    extra: Dict[str, Any] = {}
    if key == "ratio":
        cfg = replace(cfg, mlmc=replace(cfg.mlmc, ratio=int(value)))
    elif key == "sigma":
        cfg = replace(cfg, mlmc=replace(cfg.mlmc, sigma=float(value)))
    elif key == "n0":
        cfg = replace(cfg, mlmc=replace(cfg.mlmc, n0=int(value)))
    elif key == "lambda_c":
        cfg = replace(cfg, lambda_c=float(value))
    elif key == "r_min":
        extra["r_min_scale"] = float(value)
    elif key == "tau_init":
        extra["tau_init"] = float(value)
    else:
        raise KeyError(key)
    return cfg, spec, extra


def sweep(base_cfg: TrainConfig, base_spec: GraphonSpec, key: str, run: Callable[..., float],
          values: Sequence[Any] = None) -> List[Tuple[Any, float]]:
    values = GRIDS[key] if values is None else values
    out = []
    for v in values:
        cfg, spec, extra = apply_override(base_cfg, base_spec, key, v)
        out.append((v, run(cfg, spec, extra)))
    return out
