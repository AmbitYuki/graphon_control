"""Return drift per octave of module count on extrapolated sizes (Table drift)."""
from __future__ import annotations

from typing import Dict, List, Sequence

import numpy as np


def drift_per_octave(scores: Dict[int, float]) -> Dict[str, float]:
    """|Delta score| / log2(n'/n) between consecutive sizes; scores are mean normalised returns."""
    sizes = sorted(scores)
    out = {}
    for a, b in zip(sizes[:-1], sizes[1:]):
        out[f"{a}->{b}"] = float(abs(scores[b] - scores[a]) / np.log2(b / a))
    return out


def mean_drift(per_seed_scores: Sequence[Dict[int, float]]) -> Dict[str, Dict[str, float]]:
    """Mean and std over seeds of the drift of every consecutive pair."""
    drifts = [drift_per_octave(s) for s in per_seed_scores]
    keys = list(drifts[0])
    return {k: {"mean": float(np.mean([d[k] for d in drifts])), "std": float(np.std([d[k] for d in drifts], ddof=1)
                                                                              if len(drifts) > 1 else 0.0)} for k in keys}


def average_over_intervals(table: Dict[str, Dict[str, float]]) -> float:
    return float(np.mean([v["mean"] for v in table.values()]))
