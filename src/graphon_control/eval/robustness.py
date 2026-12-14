"""Behaviour beyond the assumptions of the theory (Table robust)."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Sequence

import numpy as np

from ..core.morphology import Morphology
from ..core.placement import make_placement
from ..plants.base import ModularPlant
from ..plants.library import REGISTRY
from ..plants.perturbations import HybridContactPlant, NearestNeighbourPlant, per_module_noise
from ..plants.sim import rollout
from ..policies.graphon import BoundPolicy, GraphonNetwork
from ..theory.transfer import fit_loglog_slope


@dataclass
class Setting:
    name: str
    predicted_slope: Optional[float]
    placement: str = "centered"
    build_plant: Optional[Callable[[], ModularPlant]] = None
    noise: Optional[float] = None


def settings(env: str = "myriapod") -> List[Setting]:
    spec = REGISTRY[env]
    q = spec().space.q
    return [
        Setting("assumptions_hold", -1.0 / q),
        Setting("hybrid_contact", -1.0 / q, build_plant=lambda: HybridContactPlant(spec(), friction=0.02)),
        Setting("per_module_noise", -0.5, noise=0.003),
        Setting("iid_placement", -1.0 / q if q == 1 else -0.5, placement="iid"),
        Setting("nearest_neighbour", None, build_plant=lambda: NearestNeighbourPlant(spec(), neighbours=2)),
    ]


def gap_curve(setting: Setting, plant: ModularPlant, network: GraphonNetwork, theta: np.ndarray,
              morphs: Sequence[Morphology], sizes: Sequence[int], ref_size: int, horizon: Optional[int] = None,
              seed: int = 0) -> Dict[str, object]:
    sim_plant = setting.build_plant() if setting.build_plant else plant
    params = network.layout.unflatten(theta)
    rng = np.random.default_rng(seed)

    def ret(n: int, kind: str, m: Morphology) -> float:
        pl = make_placement(plant.space, n, kind, rng)
        inst = m.instantiate(pl)
        noise = per_module_noise(setting.noise, seed + n) if setting.noise else None
        return rollout(sim_plant, BoundPolicy(network, params, inst), inst, horizon=horizon,
                       noise_fn=noise).returns[0]

    ref = np.array([ret(ref_size, "centered", m) for m in morphs])
    gaps = np.array([[abs(ret(n, setting.placement, m) - ref[j]) for j, m in enumerate(morphs)] for n in sizes])
    mean = gaps.mean(axis=1)
    slope, se, _ = fit_loglog_slope(sizes, np.maximum(mean, 1e-300))
    return {"sizes": list(sizes), "gap": mean, "slope": slope, "slope_se": se, "predicted": setting.predicted_slope}


def bound_violations(gaps: Sequence[float], bounds: Sequence[float], sizes: Sequence[int]) -> List[int]:
    return [int(n) for n, g, b in zip(sizes, gaps, bounds) if g > b]
