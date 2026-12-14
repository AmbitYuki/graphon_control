"""Statistical tests used in the evaluation protocol (Welch t-test with Holm correction)."""
from __future__ import annotations

from typing import Dict, Sequence, Tuple

import numpy as np
from scipy import stats as sps


def mean_std(x: Sequence[float]) -> Tuple[float, float]:
    x = np.asarray(x, float)
    return float(x.mean()), float(x.std(ddof=1)) if x.size > 1 else 0.0


def welch(a: Sequence[float], b: Sequence[float]) -> Tuple[float, float]:
    t, p = sps.ttest_ind(a, b, equal_var=False)
    return float(t), float(p)


def holm(pvalues: Sequence[float]) -> np.ndarray:
    """Holm-Bonferroni adjusted p-values."""
    p = np.asarray(pvalues, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    m = len(p)
    for rank, idx in enumerate(order):
        running = max(running, (m - rank) * p[idx])
        adj[idx] = min(1.0, running)
    return adj


def bootstrap_ci(x: Sequence[float], level: float = 0.95, draws: int = 2000, seed: int = 0) -> Tuple[float, float]:
    rng = np.random.default_rng(seed)
    x = np.asarray(x, float)
    means = rng.choice(x, size=(draws, x.size), replace=True).mean(axis=1)
    lo, hi = np.quantile(means, [(1 - level) / 2, 1 - (1 - level) / 2])
    return float(lo), float(hi)


def compare_methods(scores: Dict[str, Sequence[float]], reference: str, alpha: float = 0.05) -> Dict[str, Dict[str, float]]:
    names = [k for k in scores if k != reference]
    raw = [welch(scores[reference], scores[k])[1] for k in names]
    adj = holm(raw)
    return {k: {"p_raw": r, "p_holm": float(a), "significant": bool(a < alpha),
                "delta": float(np.mean(scores[reference]) - np.mean(scores[k]))}
            for k, r, a in zip(names, raw, adj)}
