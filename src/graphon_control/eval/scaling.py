"""Placement and wiring scaling laws (Tables gap, wire, degree)."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence

import numpy as np

from ..core.morphology import Morphology
from ..core.placement import grid_placement, make_placement
from ..core.wiring import calibrated_constant, min_degree, sample_wiring, zeta
from ..plants.base import ModularPlant
from ..plants.sim import rollout
from ..policies.graphon import BoundPolicy, GraphonNetwork
from ..rl.evaluator import ReturnEvaluator
from ..theory.constants import TransferConstants
from ..theory.transfer import fit_loglog_slope


@dataclass
class GapCurve:
    sizes: List[int]
    mean: np.ndarray
    std: np.ndarray
    slope: float
    slope_se: float
    bound: Optional[np.ndarray] = None

    @property
    def tightness(self) -> Optional[np.ndarray]:
        return None if self.bound is None else self.bound / np.maximum(self.mean, 1e-300)


def richardson_limit(values: Dict[int, float], etas: Dict[int, float]) -> float:
    """First-order Richardson extrapolation of J_n to eta -> 0 from the two largest sizes."""
    a, b = sorted(values)[-2:]
    return float((etas[b] * values[a] - etas[a] * values[b]) / (etas[b] - etas[a]))


def reference_returns(plant: ModularPlant, network: GraphonNetwork, theta: np.ndarray, morphs: Sequence[Morphology],
                      ref_size: int, horizon: Optional[int] = None) -> np.ndarray:
    ev = ReturnEvaluator(plant, network, horizon)
    placement = grid_placement(plant.space, ref_size, "centered")
    return np.array([ev.returns(theta, m.instantiate(placement))[0] for m in morphs])


def placement_gap_curve(plant: ModularPlant, network: GraphonNetwork, theta: np.ndarray, morphs: Sequence[Morphology],
                        sizes: Sequence[int], ref_size: int, kind: str = "centered", horizon: Optional[int] = None,
                        constants: Optional[TransferConstants] = None, seed: int = 0) -> GapCurve:
    ev = ReturnEvaluator(plant, network, horizon)
    ref = reference_returns(plant, network, theta, morphs, ref_size, horizon)
    rng = np.random.default_rng(seed)
    gaps = np.zeros((len(sizes), len(morphs)))
    for i, n in enumerate(sizes):
        pl = make_placement(plant.space, n, kind, rng)
        for j, m in enumerate(morphs):
            gaps[i, j] = abs(ev.returns(theta, m.instantiate(pl))[0] - ref[j])
    mean = gaps.mean(1)
    slope, se, _ = fit_loglog_slope(sizes, np.maximum(mean, 1e-300))
    bound = None
    if constants is not None:
        bound = np.array([constants.C_H * plant.space.cell_diameter(n) for n in sizes])
    return GapCurve(list(sizes), mean, gaps.std(1, ddof=1) if gaps.shape[1] > 1 else np.zeros(len(sizes)), slope, se, bound)


def wiring_gap_curve(plant: ModularPlant, network: GraphonNetwork, theta: np.ndarray, morphs: Sequence[Morphology],
                     n: int, degrees: Sequence[int], draws: int = 3, horizon: Optional[int] = None,
                     seed: int = 0, c: float = 1.0) -> Dict[str, object]:
    ev = ReturnEvaluator(plant, network, horizon)
    rng = np.random.default_rng(seed)
    params = network.layout.unflatten(theta)
    placement = grid_placement(plant.space, n, "centered")
    out = np.zeros((len(degrees), len(morphs), draws))
    dense = np.zeros(len(morphs))
    for j, m in enumerate(morphs):
        inst = m.instantiate(placement)
        dense_policy = BoundPolicy(network, params, inst)
        dense[j] = rollout(plant, dense_policy, inst, horizon=horizon).returns[0]
        for i, d in enumerate(degrees):
            for k in range(draws):
                wirings = [sample_wiring(np.asarray(w)[0], d, rng) for w in dense_policy.prepared.W]
                pol = BoundPolicy(network, params, inst, wirings)
                out[i, j, k] = rollout(plant, pol, inst, horizon=horizon).returns[0]
    gaps = np.abs(out - dense[None, :, None]) / np.maximum(dense[None, :, None], 1e-12) * 100.0
    mean = gaps.mean(axis=(1, 2))
    slope, se, _ = fit_loglog_slope(degrees, np.maximum(mean, 1e-300))
    return {"degrees": list(degrees), "gap_percent": gaps, "mean": mean, "slope": slope, "slope_se": se,
            "dense": dense, "zeta": zeta(n, np.asarray(degrees), c)}


@dataclass
class DegreeSelection:
    targets: List[float]
    oracle: List[Optional[int]]
    calibrated: List[Optional[int]]
    certified: List[Optional[int]]
    success: List[Optional[float]]
    constant: float


def degree_selection(plant: ModularPlant, network: GraphonNetwork, theta: np.ndarray, n: int,
                     val_morph: Morphology, test_morphs: Sequence[Morphology], targets_percent: Sequence[float],
                     degrees: Sequence[int], constants: Optional[TransferConstants] = None, draws: int = 3,
                     horizon: Optional[int] = None, seed: int = 0, c: float = 1.0) -> DegreeSelection:
    """Oracle, calibrated (one validation morphology) and certified degrees for wiring-gap targets in percent."""
    val = wiring_gap_curve(plant, network, theta, [val_morph], n, degrees, draws, horizon, seed, c)
    test = wiring_gap_curve(plant, network, theta, test_morphs, n, degrees, draws, horizon, seed + 1, c)
    const = calibrated_constant(val["gap_percent"].max(axis=(1, 2)), n, np.asarray(degrees), c)
    mean_test = test["mean"]
    worst_test = test["gap_percent"].reshape(len(degrees), -1)
    oracle, calibrated, certified, success = [], [], [], []
    for t in targets_percent:
        ok = [d for d, g in zip(degrees, mean_test) if g <= t]
        oracle.append(min(ok) if ok else None)
        dcal = min_degree(n, t, const, c)
        calibrated.append(dcal)
        if dcal is None:
            success.append(None)
        else:
            idx = int(np.argmin(np.abs(np.asarray(degrees) - dcal)))
            per_morph = test["gap_percent"][idx].mean(axis=1)
            success.append(float(np.mean(per_morph <= t)))
        if constants is not None:
            ref = np.maximum(test["dense"].mean(), 1e-12)
            certified.append(min_degree(n, t, constants.C_H_zeta / ref * 100.0, c))
        else:
            certified.append(None)
    return DegreeSelection(list(targets_percent), oracle, calibrated, certified, success, const)
