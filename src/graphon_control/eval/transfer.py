"""Zero-shot transfer across module counts (Tables transfer, transfer-myr/soft/form)."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence

import numpy as np

from ..plants.base import ModularPlant
from ..utils.stats import compare_methods, mean_std
from .normalization import SpecialistBank
from .protocol import EvalConfig, PolicyFactory, evaluate_sizes, normalised, sample_morphologies


@dataclass
class TransferResult:
    env: str
    sizes: Dict[str, List[int]]
    per_size: Dict[str, Dict[int, np.ndarray]]

    def group_mean(self, method: str, group: str) -> float:
        vals = [self.per_size[method][n].mean() for n in self.sizes[group] if n in self.per_size[method]]
        return float(np.mean(vals)) if vals else float("nan")

    def table(self) -> Dict[str, Dict[str, float]]:
        out = {}
        for m in self.per_size:
            out[m] = {g: self.group_mean(m, g) for g in self.sizes}
            all_sizes = [n for g in self.sizes.values() for n in g]
            out[m]["all"] = float(np.mean([self.per_size[m][n].mean() for n in all_sizes]))
        return out

    def margin_over_best_baseline(self, ours: str) -> Dict[int, float]:
        sizes = sorted({n for per in self.per_size.values() for n in per})
        res = {}
        for n in sizes:
            best = max(self.per_size[m][n].mean() for m in self.per_size if m != ours)
            res[n] = float(self.per_size[ours][n].mean() - best)
        return res

    def significance(self, ours: str, group: str = "extrap") -> Dict[str, Dict[str, float]]:
        scores = {m: np.concatenate([self.per_size[m][n] for n in self.sizes[group]]) for m in self.per_size}
        return compare_methods(scores, ours)


def size_groups(plant: ModularPlant) -> Dict[str, List[int]]:
    sp = plant.spec
    return {"seen": list(sp.training_sizes), "interp": list(sp.interp_sizes), "extrap": list(sp.extrap_sizes)}


def zero_shot_transfer(plant: ModularPlant, methods: Dict[str, PolicyFactory], bank: SpecialistBank,
                       cfg: EvalConfig, sizes: Optional[Dict[str, List[int]]] = None) -> TransferResult:
    sizes = sizes or size_groups(plant)
    all_sizes = [n for g in sizes.values() for n in g]
    morphs = sample_morphologies(plant, cfg.n_morphs, cfg.seed)
    ref = bank.reference(plant.spec.name, all_sizes, plant)
    per_size = {}
    for name, factory in methods.items():
        raw = evaluate_sizes(plant, factory, all_sizes, cfg, morphs)
        per_size[name] = normalised(raw, ref)
    return TransferResult(plant.spec.name, sizes, per_size)
